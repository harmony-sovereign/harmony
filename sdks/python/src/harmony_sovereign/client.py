from __future__ import annotations

import asyncio
import base64
import json
import time
import warnings
from collections.abc import AsyncIterator, Iterator, Sequence
from pathlib import Path
from types import TracebackType
from typing import Any
from urllib.parse import quote, urlsplit

import httpx

from .config import (
    DiscoveredGatewayConfig,
    discover_gateway_from_config,
    get_env_var,
    is_loopback_host,
    is_truthy_env,
)
from .errors import (
    AuthenticationError,
    GatewayUnavailableError,
    HarmonySovereignError,
    RateLimitError,
)
from .metrics import parse_prometheus_metrics
from .models import (
    DeepResearchResponse,
    RagDeleteResponse,
    RagDocumentListResponse,
    RagIngestResponse,
    RagQueryResponse,
    ResearchEvent,
    SwarmMetrics,
    SwarmStatus,
    parse_deep_research_response,
    parse_rag_delete_response,
    parse_rag_document_list,
    parse_rag_ingest_response,
    parse_rag_response,
    parse_research_event,
    parse_swarm_status,
)
from .receipts import ReceiptsResource
from .sse import iter_sse_data_async, iter_sse_data_sync

_RETRYABLE_STATUS = {429, 502, 503, 504}


def _extract_error_details(status_code: int, text: str) -> tuple[str, str | None]:
    if not text:
        return (f"HTTP {status_code}", None)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return (text, None)
    if isinstance(parsed, dict):
        err = parsed.get("error")
        if isinstance(err, dict):
            msg = err.get("message")
            code = err.get("code")
            return (
                str(msg) if isinstance(msg, str) else f"HTTP {status_code}",
                str(code) if isinstance(code, str) else None,
            )
    return (text, None)


def _raise_for_error(status_code: int, text: str) -> None:
    message, code = _extract_error_details(status_code, text)
    if status_code in (401, 403):
        raise AuthenticationError(
            message,
            status_code=status_code,
            code=code or "invalid_api_key",
        )
    if status_code == 429:
        raise RateLimitError(
            message,
            status_code=429,
            code=code or "rate_limit_exceeded",
        )
    if status_code >= 500:
        raise GatewayUnavailableError(message, status_code=status_code, code=code)
    raise HarmonySovereignError(message, status_code=status_code, code=code)


def _validate_transport_security(
    base_url: str,
    api_key: str | None,
    allow_insecure_http: bool,
) -> str:
    normalized = base_url.strip().rstrip("/")
    try:
        parsed = urlsplit(normalized)
    except ValueError as exc:
        raise HarmonySovereignError(
            f"Invalid Harmony Sovereign gateway URL: {base_url}",
            code="invalid_gateway_url",
        ) from exc

    scheme = parsed.scheme.lower()
    if not scheme or not parsed.hostname:
        raise HarmonySovereignError(
            f"Invalid Harmony Sovereign gateway URL: {base_url}",
            code="invalid_gateway_url",
        )
    if scheme not in {"http", "https"}:
        raise HarmonySovereignError(
            f'Unsupported gateway URL scheme "{scheme}://"; expected http:// or https://',
            code="invalid_gateway_url",
        )
    if api_key is not None and scheme == "http" and not is_loopback_host(parsed.hostname):
        if not allow_insecure_http:
            raise HarmonySovereignError(
                f'Refusing to send Bearer api_key over cleartext http:// to non-loopback host '
                f'"{parsed.hostname}". Use https:// or pass allow_insecure_http=True '
                f"(or set HARMONY_ALLOW_INSECURE_HTTP=1) to override.",
                code="insecure_http_bearer",
            )
        warnings.warn(
            f'Sending Bearer api_key over cleartext http:// to non-loopback host '
            f'"{parsed.hostname}" because allow_insecure_http is enabled.',
            UserWarning,
            stacklevel=4,
        )
    return normalized


def _resolve_client_connection(
    *,
    base_url: str | None,
    api_key: str | None,
    data_dir: str | Path | None,
    allow_insecure_http: bool | None,
) -> tuple[str, str | None, bool]:
    explicit_url = base_url.strip() if base_url and base_url.strip() else None
    env_url = get_env_var("HARMONY_URL") or get_env_var("HARMONY_GATEWAY_URL")
    discovered = (
        discover_gateway_from_config(data_dir)
        if explicit_url is None and env_url is None
        else DiscoveredGatewayConfig()
    )
    resolved_base_url = (
        explicit_url or env_url or discovered.gateway_url or "http://127.0.0.1:8787"
    )
    explicit_key = api_key.strip() if api_key and api_key.strip() else None
    resolved_api_key = explicit_key or get_env_var("HARMONY_API_KEY") or discovered.api_key
    resolved_allow_insecure = (
        allow_insecure_http
        if allow_insecure_http is not None
        else is_truthy_env("HARMONY_ALLOW_INSECURE_HTTP")
    )
    return (resolved_base_url, resolved_api_key, resolved_allow_insecure)


class _SyncHttpTransport:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str | None,
        allow_insecure_http: bool = False,
        timeout_s: float,
        max_retries: int,
        retry_base_delay_s: float,
        max_connections: int,
        max_keepalive_connections: int,
        keepalive_expiry_s: float,
        http_client: httpx.Client | None,
    ) -> None:
        self.api_key = api_key.strip() if api_key and api_key.strip() else None
        self.base_url = _validate_transport_security(base_url, self.api_key, allow_insecure_http)
        self.max_retries = max(0, max_retries)
        self.retry_base_delay_s = max(0.0, retry_base_delay_s)
        self._owns_client = http_client is None
        limits = httpx.Limits(
            max_connections=max_connections,
            max_keepalive_connections=max_keepalive_connections,
            keepalive_expiry=keepalive_expiry_s,
        )
        self._client = http_client or httpx.Client(timeout=timeout_s, limits=limits)

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def build_headers(self, accept: str = "application/json") -> dict[str, str]:
        headers: dict[str, str] = {"Accept": accept}
        if self.api_key is not None:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        accept: str = "application/json",
    ) -> httpx.Response:
        url = f"{self.base_url}{path}"
        headers = self.build_headers(accept=accept)
        attempt = 0

        while True:
            try:
                response = self._client.request(method, url, headers=headers, json=json_body)
            except httpx.HTTPError as exc:
                if attempt < self.max_retries:
                    time.sleep(self.retry_base_delay_s * (2**attempt))
                    attempt += 1
                    continue
                raise GatewayUnavailableError(
                    f"Failed to reach Harmony Sovereign gateway at {url}: {exc}"
                ) from exc

            if response.is_success:
                return response

            if response.status_code in _RETRYABLE_STATUS and attempt < self.max_retries:
                time.sleep(self.retry_base_delay_s * (2**attempt))
                attempt += 1
                continue

            _raise_for_error(response.status_code, response.text)
            raise AssertionError("unreachable")

    def stream_sse(self, path: str, *, json_body: dict[str, Any]) -> Iterator[str]:
        url = f"{self.base_url}{path}"
        headers = self.build_headers(accept="text/event-stream")
        try:
            with self._client.stream("POST", url, headers=headers, json=json_body) as response:
                if not response.is_success:
                    body_bytes = response.read()
                    _raise_for_error(response.status_code, body_bytes.decode("utf-8", "replace"))
                yield from iter_sse_data_sync(response)
        except httpx.HTTPError as exc:
            raise GatewayUnavailableError(
                f"Failed to stream from Harmony Sovereign gateway at {url}: {exc}"
            ) from exc


class _AsyncHttpTransport:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str | None,
        allow_insecure_http: bool = False,
        timeout_s: float,
        max_retries: int,
        retry_base_delay_s: float,
        max_connections: int,
        max_keepalive_connections: int,
        keepalive_expiry_s: float,
        http_client: httpx.AsyncClient | None,
    ) -> None:
        self.api_key = api_key.strip() if api_key and api_key.strip() else None
        self.base_url = _validate_transport_security(base_url, self.api_key, allow_insecure_http)
        self.max_retries = max(0, max_retries)
        self.retry_base_delay_s = max(0.0, retry_base_delay_s)
        self._owns_client = http_client is None
        limits = httpx.Limits(
            max_connections=max_connections,
            max_keepalive_connections=max_keepalive_connections,
            keepalive_expiry=keepalive_expiry_s,
        )
        self._client = http_client or httpx.AsyncClient(timeout=timeout_s, limits=limits)

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def build_headers(self, accept: str = "application/json") -> dict[str, str]:
        headers: dict[str, str] = {"Accept": accept}
        if self.api_key is not None:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    async def request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        accept: str = "application/json",
    ) -> httpx.Response:
        url = f"{self.base_url}{path}"
        headers = self.build_headers(accept=accept)
        attempt = 0

        while True:
            try:
                response = await self._client.request(
                    method, url, headers=headers, json=json_body
                )
            except httpx.HTTPError as exc:
                if attempt < self.max_retries:
                    await asyncio.sleep(self.retry_base_delay_s * (2**attempt))
                    attempt += 1
                    continue
                raise GatewayUnavailableError(
                    f"Failed to reach Harmony Sovereign gateway at {url}: {exc}"
                ) from exc

            if response.is_success:
                return response

            if response.status_code in _RETRYABLE_STATUS and attempt < self.max_retries:
                await asyncio.sleep(self.retry_base_delay_s * (2**attempt))
                attempt += 1
                continue

            _raise_for_error(response.status_code, response.text)
            raise AssertionError("unreachable")

    async def stream_sse(self, path: str, *, json_body: dict[str, Any]) -> AsyncIterator[str]:
        url = f"{self.base_url}{path}"
        headers = self.build_headers(accept="text/event-stream")
        try:
            async with self._client.stream(
                "POST", url, headers=headers, json=json_body
            ) as response:
                if not response.is_success:
                    body_bytes = await response.aread()
                    _raise_for_error(response.status_code, body_bytes.decode("utf-8", "replace"))
                async for item in iter_sse_data_async(response):
                    yield item
        except httpx.HTTPError as exc:
            raise GatewayUnavailableError(
                f"Failed to stream from Harmony Sovereign gateway at {url}: {exc}"
            ) from exc


class SyncRagResource:
    def __init__(self, transport: _SyncHttpTransport) -> None:
        self._transport = transport

    def query(
        self,
        query: str,
        *,
        top_k: int = 5,
        max_tokens: int | None = None,
        document_ids: Sequence[str] | None = None,
    ) -> RagQueryResponse:
        body: dict[str, Any] = {"query": query, "top_k": top_k}
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        if document_ids:
            body["document_ids"] = list(document_ids)
        resp = self._transport.request("POST", "/v1/rag/query", json_body=body)
        data = resp.json()
        if not isinstance(data, dict):
            raise HarmonySovereignError("Unexpected non-object RAG response")
        return parse_rag_response(data, query, top_k)

    def ingest_document(
        self,
        filename: str,
        content: str | bytes,
        *,
        tags: Sequence[str] | None = None,
    ) -> RagIngestResponse:
        body: dict[str, Any] = {
            "filename": filename,
            "tags": list(tags) if tags is not None else [],
        }
        if isinstance(content, bytes):
            body["content_base64"] = base64.b64encode(content).decode("ascii")
        else:
            body["content"] = content
        resp = self._transport.request("POST", "/v1/rag/documents", json_body=body)
        data = resp.json()
        if not isinstance(data, dict):
            raise HarmonySovereignError("Unexpected non-object document ingest response")
        return parse_rag_ingest_response(data, filename)

    def list_documents(self, *, tag: str | None = None) -> RagDocumentListResponse:
        qs = f"?tag={quote(tag.strip(), safe='')}" if tag and tag.strip() else ""
        resp = self._transport.request("GET", f"/v1/rag/documents{qs}")
        data = resp.json()
        if not isinstance(data, dict):
            raise HarmonySovereignError("Unexpected non-object document list response")
        return parse_rag_document_list(data)

    def delete_document(
        self, document_id: str, *, tag: str | None = None
    ) -> RagDeleteResponse:
        qs = f"?tag={quote(tag.strip(), safe='')}" if tag and tag.strip() else ""
        resp = self._transport.request(
            "DELETE", f"/v1/rag/documents/{quote(document_id, safe='')}{qs}"
        )
        data = resp.json()
        if not isinstance(data, dict):
            raise HarmonySovereignError("Unexpected non-object document delete response")
        return parse_rag_delete_response(data, document_id)


class AsyncRagResource:
    def __init__(self, transport: _AsyncHttpTransport) -> None:
        self._transport = transport

    async def query(
        self,
        query: str,
        *,
        top_k: int = 5,
        max_tokens: int | None = None,
        document_ids: Sequence[str] | None = None,
    ) -> RagQueryResponse:
        body: dict[str, Any] = {"query": query, "top_k": top_k}
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        if document_ids:
            body["document_ids"] = list(document_ids)
        resp = await self._transport.request("POST", "/v1/rag/query", json_body=body)
        data = resp.json()
        if not isinstance(data, dict):
            raise HarmonySovereignError("Unexpected non-object RAG response")
        return parse_rag_response(data, query, top_k)

    async def ingest_document(
        self,
        filename: str,
        content: str | bytes,
        *,
        tags: Sequence[str] | None = None,
    ) -> RagIngestResponse:
        body: dict[str, Any] = {
            "filename": filename,
            "tags": list(tags) if tags is not None else [],
        }
        if isinstance(content, bytes):
            body["content_base64"] = base64.b64encode(content).decode("ascii")
        else:
            body["content"] = content
        resp = await self._transport.request("POST", "/v1/rag/documents", json_body=body)
        data = resp.json()
        if not isinstance(data, dict):
            raise HarmonySovereignError("Unexpected non-object document ingest response")
        return parse_rag_ingest_response(data, filename)

    async def list_documents(self, *, tag: str | None = None) -> RagDocumentListResponse:
        qs = f"?tag={quote(tag.strip(), safe='')}" if tag and tag.strip() else ""
        resp = await self._transport.request("GET", f"/v1/rag/documents{qs}")
        data = resp.json()
        if not isinstance(data, dict):
            raise HarmonySovereignError("Unexpected non-object document list response")
        return parse_rag_document_list(data)

    async def delete_document(
        self, document_id: str, *, tag: str | None = None
    ) -> RagDeleteResponse:
        qs = f"?tag={quote(tag.strip(), safe='')}" if tag and tag.strip() else ""
        resp = await self._transport.request(
            "DELETE", f"/v1/rag/documents/{quote(document_id, safe='')}{qs}"
        )
        data = resp.json()
        if not isinstance(data, dict):
            raise HarmonySovereignError("Unexpected non-object document delete response")
        return parse_rag_delete_response(data, document_id)


class SyncResearchResource:
    def __init__(self, transport: _SyncHttpTransport) -> None:
        self._transport = transport

    def deep(
        self,
        query: str,
        *,
        max_iterations: int = 3,
        context_threshold_chars: int | None = None,
        top_k: int | None = None,
        document_ids: Sequence[str] | None = None,
    ) -> DeepResearchResponse:
        body: dict[str, Any] = {
            "query": query,
            "max_iterations": max_iterations,
            "stream": False,
        }
        if context_threshold_chars is not None:
            body["context_threshold_chars"] = context_threshold_chars
        if top_k is not None:
            body["top_k"] = top_k
        if document_ids:
            body["document_ids"] = list(document_ids)
        resp = self._transport.request("POST", "/v1/research/deep", json_body=body)
        data = resp.json()
        if not isinstance(data, dict):
            raise HarmonySovereignError("Unexpected non-object deep research response")
        return parse_deep_research_response(data, query)

    def deep_stream(
        self,
        query: str,
        *,
        max_iterations: int = 3,
        context_threshold_chars: int | None = None,
        top_k: int | None = None,
        document_ids: Sequence[str] | None = None,
    ) -> Iterator[ResearchEvent]:
        body: dict[str, Any] = {
            "query": query,
            "max_iterations": max_iterations,
            "stream": True,
        }
        if context_threshold_chars is not None:
            body["context_threshold_chars"] = context_threshold_chars
        if top_k is not None:
            body["top_k"] = top_k
        if document_ids:
            body["document_ids"] = list(document_ids)
        for raw_json in self._transport.stream_sse("/v1/research/deep", json_body=body):
            parsed = json.loads(raw_json)
            if not isinstance(parsed, dict):
                raise HarmonySovereignError("Unexpected non-object SSE research event")
            yield parse_research_event(parsed)


class AsyncResearchResource:
    def __init__(self, transport: _AsyncHttpTransport) -> None:
        self._transport = transport

    async def deep(
        self,
        query: str,
        *,
        max_iterations: int = 3,
        context_threshold_chars: int | None = None,
        top_k: int | None = None,
        document_ids: Sequence[str] | None = None,
    ) -> DeepResearchResponse:
        body: dict[str, Any] = {
            "query": query,
            "max_iterations": max_iterations,
            "stream": False,
        }
        if context_threshold_chars is not None:
            body["context_threshold_chars"] = context_threshold_chars
        if top_k is not None:
            body["top_k"] = top_k
        if document_ids:
            body["document_ids"] = list(document_ids)
        resp = await self._transport.request("POST", "/v1/research/deep", json_body=body)
        data = resp.json()
        if not isinstance(data, dict):
            raise HarmonySovereignError("Unexpected non-object deep research response")
        return parse_deep_research_response(data, query)

    async def deep_stream(
        self,
        query: str,
        *,
        max_iterations: int = 3,
        context_threshold_chars: int | None = None,
        top_k: int | None = None,
        document_ids: Sequence[str] | None = None,
    ) -> AsyncIterator[ResearchEvent]:
        body: dict[str, Any] = {
            "query": query,
            "max_iterations": max_iterations,
            "stream": True,
        }
        if context_threshold_chars is not None:
            body["context_threshold_chars"] = context_threshold_chars
        if top_k is not None:
            body["top_k"] = top_k
        if document_ids:
            body["document_ids"] = list(document_ids)
        async for raw_json in self._transport.stream_sse("/v1/research/deep", json_body=body):
            parsed = json.loads(raw_json)
            if not isinstance(parsed, dict):
                raise HarmonySovereignError("Unexpected non-object SSE research event")
            yield parse_research_event(parsed)


class SyncClusterResource:
    def __init__(self, transport: _SyncHttpTransport) -> None:
        self._transport = transport

    def status(self) -> SwarmStatus:
        resp = self._transport.request("GET", "/v1/swarm/status?format=json")
        data = resp.json()
        if not isinstance(data, dict):
            raise HarmonySovereignError("Unexpected non-object cluster status")
        return parse_swarm_status(data)

    def metrics(self) -> SwarmMetrics:
        resp = self._transport.request("GET", "/metrics?format=prom", accept="text/plain")
        return parse_prometheus_metrics(resp.text)

    def wait_until_ready(
        self,
        *,
        min_layer_coverage_pct: float = 100.0,
        timeout_s: float = 30.0,
        poll_interval_s: float = 0.5,
    ) -> SwarmStatus:
        min_ratio = max(0.0, min(100.0, min_layer_coverage_pct)) / 100.0
        deadline = time.monotonic() + timeout_s
        last_err: Exception | None = None

        while time.monotonic() <= deadline:
            try:
                current = self.status()
                if (
                    min_ratio == 0.0 or (current.total_layers or 0) > 0
                ) and current.layer_coverage.coverage_ratio >= min_ratio:
                    return current
            except HarmonySovereignError as exc:
                last_err = exc

            if time.monotonic() + poll_interval_s > deadline:
                break
            time.sleep(poll_interval_s)

        pct = min_ratio * 100
        raise GatewayUnavailableError(
            f"Harmony Sovereign cluster did not reach {pct:.1f}% layer coverage within {timeout_s}s"
        ) from last_err


class AsyncClusterResource:
    def __init__(self, transport: _AsyncHttpTransport) -> None:
        self._transport = transport

    async def status(self) -> SwarmStatus:
        resp = await self._transport.request("GET", "/v1/swarm/status?format=json")
        data = resp.json()
        if not isinstance(data, dict):
            raise HarmonySovereignError("Unexpected non-object cluster status")
        return parse_swarm_status(data)

    async def metrics(self) -> SwarmMetrics:
        resp = await self._transport.request("GET", "/metrics?format=prom", accept="text/plain")
        return parse_prometheus_metrics(resp.text)

    async def wait_until_ready(
        self,
        *,
        min_layer_coverage_pct: float = 100.0,
        timeout_s: float = 30.0,
        poll_interval_s: float = 0.5,
    ) -> SwarmStatus:
        min_ratio = max(0.0, min(100.0, min_layer_coverage_pct)) / 100.0
        deadline = time.monotonic() + timeout_s
        last_err: Exception | None = None

        while time.monotonic() <= deadline:
            try:
                current = await self.status()
                if (
                    min_ratio == 0.0 or (current.total_layers or 0) > 0
                ) and current.layer_coverage.coverage_ratio >= min_ratio:
                    return current
            except HarmonySovereignError as exc:
                last_err = exc

            if time.monotonic() + poll_interval_s > deadline:
                break
            await asyncio.sleep(poll_interval_s)

        pct = min_ratio * 100
        raise GatewayUnavailableError(
            f"Harmony Sovereign cluster did not reach {pct:.1f}% layer coverage within {timeout_s}s"
        ) from last_err


class HarmonySovereignClient:
    """Synchronous Harmony Sovereign client."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        data_dir: str | Path | None = None,
        allow_insecure_http: bool | None = None,
        timeout_s: float = 30.0,
        max_retries: int = 2,
        retry_base_delay_s: float = 0.2,
        max_connections: int = 100,
        max_keepalive_connections: int = 20,
        keepalive_expiry_s: float = 30.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        resolved_base_url, resolved_api_key, resolved_allow_insecure = _resolve_client_connection(
            base_url=base_url,
            api_key=api_key,
            data_dir=data_dir,
            allow_insecure_http=allow_insecure_http,
        )
        self._transport = _SyncHttpTransport(
            base_url=resolved_base_url,
            api_key=resolved_api_key,
            allow_insecure_http=resolved_allow_insecure,
            timeout_s=timeout_s,
            max_retries=max_retries,
            retry_base_delay_s=retry_base_delay_s,
            max_connections=max_connections,
            max_keepalive_connections=max_keepalive_connections,
            keepalive_expiry_s=keepalive_expiry_s,
            http_client=http_client,
        )
        self.base_url = self._transport.base_url
        self.rag = SyncRagResource(self._transport)
        self.research = SyncResearchResource(self._transport)
        self.receipts = ReceiptsResource()
        self.cluster = SyncClusterResource(self._transport)

    def close(self) -> None:
        self._transport.close()

    def __enter__(self) -> HarmonySovereignClient:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()


class AsyncHarmonySovereignClient:
    """Asynchronous Harmony Sovereign client."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        data_dir: str | Path | None = None,
        allow_insecure_http: bool | None = None,
        timeout_s: float = 30.0,
        max_retries: int = 2,
        retry_base_delay_s: float = 0.2,
        max_connections: int = 100,
        max_keepalive_connections: int = 20,
        keepalive_expiry_s: float = 30.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        resolved_base_url, resolved_api_key, resolved_allow_insecure = _resolve_client_connection(
            base_url=base_url,
            api_key=api_key,
            data_dir=data_dir,
            allow_insecure_http=allow_insecure_http,
        )
        self._transport = _AsyncHttpTransport(
            base_url=resolved_base_url,
            api_key=resolved_api_key,
            allow_insecure_http=resolved_allow_insecure,
            timeout_s=timeout_s,
            max_retries=max_retries,
            retry_base_delay_s=retry_base_delay_s,
            max_connections=max_connections,
            max_keepalive_connections=max_keepalive_connections,
            keepalive_expiry_s=keepalive_expiry_s,
            http_client=http_client,
        )
        self.base_url = self._transport.base_url
        self.rag = AsyncRagResource(self._transport)
        self.research = AsyncResearchResource(self._transport)
        self.receipts = ReceiptsResource()
        self.cluster = AsyncClusterResource(self._transport)

    async def aclose(self) -> None:
        await self._transport.aclose()

    async def __aenter__(self) -> AsyncHarmonySovereignClient:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        await self.aclose()
