#!/usr/bin/env python3
"""Testable SSE benchmark parser, live stream timer, and baseline formatter for Harmony."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

HISTORICAL_BASELINES_S: dict[int, float] = {
    1: 27.157,
    2: 18.393,
    3: 14.921,
}
MIN_DECODE_WINDOW_S: float = 0.010
CURL_METRICS_PREFIX: str = "__CURL_METRICS__"


def parse_headers(headers: str | Iterable[str] | Mapping[str, str] | None) -> dict[str, str]:
    """Parse HTTP response headers into a lowercase-keyed dictionary."""
    if headers is None:
        return {}
    if isinstance(headers, Mapping):
        return {str(k).strip().lower(): str(v).strip() for k, v in headers.items()}
    lines = headers.splitlines() if isinstance(headers, str) else headers
    parsed: dict[str, str] = {}
    for raw in lines:
        line = raw.strip()
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        parsed[key.strip().lower()] = val.strip()
    return parsed


def _parse_optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _parse_optional_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _extract_delta_text(obj: Mapping[str, Any]) -> str:
    parts: list[str] = []
    for ch in obj.get("choices") or []:
        if not isinstance(ch, Mapping):
            continue
        delta = ch.get("delta") or ch.get("message") or {}
        if isinstance(delta, Mapping):
            content = delta.get("content")
            if isinstance(content, str) and content:
                parts.append(content)
    return "".join(parts)


def parse_sse_capture(
    lines: Iterable[str],
    *,
    headers: str | Iterable[str] | Mapping[str, str] | None = None,
    header_ttfb_s: float = 0.0,
    first_delta_s: float | None = None,
    total_s: float = 0.0,
    http_code: str = "200",
) -> dict[str, Any]:
    """Parse captured SSE lines and HTTP headers into normalized cold/cached metrics."""
    hdr = parse_headers(headers)
    chunks = 0
    completion_tokens: int | None = None
    telemetry: dict[str, Any] = {}
    stage_hops: int | None = _parse_optional_int(hdr.get("x-harmony-stage-hops"))
    cross_host_hops: int | None = _parse_optional_int(hdr.get("x-harmony-cross-host-hops"))
    wire_quant: str | None = hdr.get("x-harmony-wire-quant")
    content_parts: list[str] = []

    for raw in lines:
        line = raw.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            continue
        try:
            obj = json.loads(data)
        except Exception:
            continue
        if not isinstance(obj, Mapping):
            continue
        chunks += 1
        if "stage_hops" in obj:
            stage_hops = _parse_optional_int(obj["stage_hops"]) or stage_hops
        usage = obj.get("usage")
        if isinstance(usage, Mapping) and "completion_tokens" in usage:
            completion_tokens = _parse_optional_int(usage["completion_tokens"])
        st = obj.get("swarm_telemetry")
        if isinstance(st, Mapping):
            telemetry.update(st)
        delta_text = _extract_delta_text(obj)
        if delta_text:
            content_parts.append(delta_text)
        for ch in obj.get("choices") or []:
            if isinstance(ch, Mapping) and "stage_hops" in ch:
                stage_hops = _parse_optional_int(ch["stage_hops"]) or stage_hops

    tokens = completion_tokens if completion_tokens is not None else chunks
    cache_hdr = hdr.get("x-harmony-cache", "").upper()
    telemetry_cache = str(telemetry.get("cache_hit") or "").lower()
    if cache_hdr in ("HIT", "MISS"):
        cache_status = cache_hdr
    elif telemetry_cache in ("exact", "semantic"):
        cache_status = "HIT"
    else:
        cache_status = "MISS"
    is_cached = cache_status == "HIT" or telemetry_cache in ("exact", "semantic")

    cache_tier = hdr.get("x-harmony-cache-tier") or (telemetry_cache if telemetry_cache else None)
    telemetry_ttft_ms = _parse_optional_float(telemetry.get("ttft_ms"))
    if first_delta_s is not None:
        first_token_ttft_s = max(float(first_delta_s), 0.0)
    elif telemetry_ttft_ms is not None and telemetry_ttft_ms > 0.0:
        first_token_ttft_s = telemetry_ttft_ms / 1000.0
    else:
        first_token_ttft_s = max(float(header_ttfb_s), 0.0)

    total_f = max(float(total_s), 0.0)
    decode_s = max(total_f - first_token_ttft_s, 0.0)
    telemetry_tps = _parse_optional_float(telemetry.get("tokens_per_second"))

    cold_decode_tps: float | None
    if is_cached:
        cold_decode_tps = None
        tps_display = "HIT (cached)"
    elif tokens <= 0:
        cold_decode_tps = 0.0
        tps_display = "0.00"
    elif tokens <= 1 or decode_s < MIN_DECODE_WINDOW_S:
        if telemetry_tps is not None and telemetry_tps > 0.0:
            cold_decode_tps = telemetry_tps
        else:
            cold_decode_tps = tokens / max(total_f, MIN_DECODE_WINDOW_S)
        tps_display = f"{cold_decode_tps:.2f}"
    else:
        cold_decode_tps = tokens / decode_s
        tps_display = f"{cold_decode_tps:.2f}"

    return {
        "http": http_code,
        "cache_status": cache_status,
        "cache_tier": cache_tier,
        "is_cached": is_cached,
        "header_ttfb_s": round(float(header_ttfb_s), 4),
        "first_token_ttft_s": round(first_token_ttft_s, 4),
        "decode_s": round(decode_s, 4),
        "total_s": round(total_f, 4),
        "tokens": tokens,
        "cold_decode_tps": round(cold_decode_tps, 2) if cold_decode_tps is not None else None,
        "tps_display": tps_display,
        "compute_ms": _parse_optional_float(telemetry.get("compute_latency_ms")),
        "network_ms": _parse_optional_float(telemetry.get("network_latency_ms")),
        "stage_hops": _parse_optional_int(telemetry.get("stage_hops")) or stage_hops,
        "cross_host_hops": (
            _parse_optional_int(telemetry.get("cross_host_hops"))
            if telemetry.get("cross_host_hops") is not None
            else cross_host_hops
        ),
        "wire_quant": telemetry.get("wire_quant") or wire_quant,
        "wire_bytes": _parse_optional_int(telemetry.get("wire_bytes")),
        "retransmits": _parse_optional_int(telemetry.get("retransmits")),
        "proposed_draft_tokens": _parse_optional_int(telemetry.get("proposed_draft_tokens")),
        "accepted_draft_tokens": _parse_optional_int(telemetry.get("accepted_draft_tokens")),
        "draft_steps": _parse_optional_int(telemetry.get("draft_steps")),
        "draft_bypassed_steps": _parse_optional_int(telemetry.get("draft_bypassed_steps")),
        "hop_amortization_ratio": _parse_optional_float(telemetry.get("hop_amortization_ratio")),
        "moe_is_active": telemetry.get("moe_is_active") if isinstance(telemetry.get("moe_is_active"), bool) else None,
        "moe_dense_pinned_bytes": _parse_optional_int(telemetry.get("moe_dense_pinned_bytes")),
        "moe_cpu_branch_experts": _parse_optional_int(telemetry.get("moe_cpu_branch_experts")),
        "moe_gpu_branch_experts": _parse_optional_int(telemetry.get("moe_gpu_branch_experts")),
        "moe_remote_expert_hops": _parse_optional_int(telemetry.get("moe_remote_expert_hops")),
        "moe_replicated_hits": _parse_optional_int(telemetry.get("moe_replicated_hits")),
        "moe_branch_imbalance_ms": _parse_optional_float(telemetry.get("moe_branch_imbalance_ms")),
        "moe_migration_bytes": _parse_optional_int(telemetry.get("moe_migration_bytes")),
        "moe_thrash_fallbacks": _parse_optional_int(telemetry.get("moe_thrash_fallbacks")),
        "preview": "".join(content_parts).replace("\n", " ")[:80],
    }


def record_live_sse_stream(
    stream: Iterable[str],
    *,
    body_out_path: Path | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[list[str], float | None, float]:
    """Read an SSE stream line-by-line, timing first non-empty content delta and completion."""
    start = clock()
    first_delta_s: float | None = None
    lines: list[str] = []
    curl_metrics_line: str | None = None

    for raw in stream:
        stripped = raw.rstrip("\r\n")
        if stripped.startswith(CURL_METRICS_PREFIX):
            curl_metrics_line = stripped
            continue
        lines.append(stripped)
        if first_delta_s is None and stripped.startswith("data:"):
            payload_str = stripped[5:].strip()
            if payload_str and payload_str != "[DONE]":
                try:
                    obj = json.loads(payload_str)
                except Exception:
                    obj = None
                if isinstance(obj, Mapping) and _extract_delta_text(obj):
                    first_delta_s = max(clock() - start, 0.0)
        if stripped == "data: [DONE]":
            break

    stream_total_s = max(clock() - start, 0.0)
    if body_out_path is not None:
        body_out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if curl_metrics_line is not None:
        lines.append(curl_metrics_line)
    return lines, first_delta_s, stream_total_s


def parse_baselines_env(spec: str | None) -> dict[int, float]:
    """Parse comma-separated baseline latencies in seconds, defaulting to HISTORICAL_BASELINES_S."""
    if not spec or not spec.strip():
        return dict(HISTORICAL_BASELINES_S)
    parsed: dict[int, float] = {}
    for idx, part in enumerate(spec.split(","), start=1):
        val = _parse_optional_float(part.strip())
        if val is not None and val > 0.0:
            parsed[idx] = val
    return parsed if parsed else dict(HISTORICAL_BASELINES_S)


def build_cache_headers(
    *,
    mode: str = "cold",
    use_nonce: bool = False,
    nonce_value: str | None = None,
) -> dict[str, str]:
    """Build cache-control / bypass headers for cold vs. warm verification runs."""
    if mode == "warm":
        return {}
    headers = {
        "X-Harmony-Cache-Bypass": "1",
        "Cache-Control": "no-cache",
    }
    if use_nonce:
        headers["X-Harmony-Nonce"] = nonce_value or str(int(time.time() * 1_000_000))
    return headers


def build_request_payload(
    *,
    model: str,
    prompt: str,
    max_tokens: int = 128,
    temperature: float = 0.2,
    stream: bool = True,
    use_nonce: bool = False,
    nonce_seed: int | None = None,
) -> dict[str, Any]:
    """Build OpenAI-compatible chat/completions request payload."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": stream,
    }
    if use_nonce:
        payload["seed"] = nonce_seed if nonce_seed is not None else int(time.time() * 1000) % 2_000_000_000
    return payload


def _fmt_opt(val: float | None, decimals: int = 2) -> str:
    return f"{val:.{decimals}f}" if val is not None else "-"


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(max(int(math.ceil((pct / 100.0) * len(ordered))) - 1, 0), len(ordered) - 1)
    return ordered[idx]


def format_baseline_comparison(
    records: Iterable[Mapping[str, Any]],
    baselines: Mapping[int, float] | None = None,
) -> str:
    """Format Cold (MISS) vs. Historical Baselines and Warm Cache (HIT) Markdown tables."""
    ref_baselines = dict(baselines) if baselines is not None else dict(HISTORICAL_BASELINES_S)
    cold_by_prompt: dict[int, list[Mapping[str, Any]]] = {}
    warm_by_prompt: dict[int, list[Mapping[str, Any]]] = {}

    for rec in records:
        prompt_id = int(rec.get("prompt", 0))
        res = rec.get("result") or {}
        if res.get("is_cached"):
            warm_by_prompt.setdefault(prompt_id, []).append(res)
        else:
            cold_by_prompt.setdefault(prompt_id, []).append(res)

    out: list[str] = [
        "### Cold Pipeline Runs (`X-Harmony-Cache: MISS`) vs. Historical Baselines (`27.157s` / `18.393s` / `14.921s`)",
        "| Prompt | Runs | Header TTFB (s) | p50 TTFT (s) | p95 TTFT (s) | Mean Total (s) | Median Total (s) | Baseline (s) | Delta (s) | Speedup (%) | Tokens | Cold Tok/s | Compute/Net (ms) | Wire Bytes | Hops (Cross-Host) | Retransmits | Wire Quant |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---:|---|",
    ]
    for pid in sorted(cold_by_prompt):
        runs = cold_by_prompt[pid]
        totals = [float(r["total_s"]) for r in runs]
        ttfts = [float(r["first_token_ttft_s"]) for r in runs]
        mean_total = statistics.fmean(totals)
        med_total = statistics.median(totals)
        mean_hdr = statistics.fmean(float(r["header_ttfb_s"]) for r in runs)
        p50_ttft = _percentile(ttfts, 50.0)
        p95_ttft = _percentile(ttfts, 95.0)
        mean_toks = round(statistics.fmean(float(r["tokens"]) for r in runs))
        tps_vals = [float(r["cold_decode_tps"]) for r in runs if r.get("cold_decode_tps") is not None]
        tps_str = f"{statistics.fmean(tps_vals):.2f}" if tps_vals else "-"
        base_s = ref_baselines.get(pid)
        if base_s is not None and base_s > 0.0:
            delta_s = mean_total - base_s
            speedup_pct = ((base_s - mean_total) / base_s) * 100.0
            base_str, delta_str, spd_str = f"{base_s:.3f}", f"{delta_s:+.3f}", f"{speedup_pct:+.1f}%"
        else:
            base_str, delta_str, spd_str = "-", "-", "-"
        last = runs[-1]
        comp_net = f"{_fmt_opt(last.get('compute_ms'), 1)} / {_fmt_opt(last.get('network_ms'), 1)}"
        wire_bytes = str(last.get("wire_bytes")) if last.get("wire_bytes") is not None else "-"
        hops = f"{last.get('stage_hops') if last.get('stage_hops') is not None else '-'} ({last.get('cross_host_hops') if last.get('cross_host_hops') is not None else '-'})"
        retx = str(last.get("retransmits")) if last.get("retransmits") is not None else "-"
        wq = str(last.get("wire_quant") or "-")
        out.append(
            f"| {pid} | {len(runs)} | {mean_hdr:.3f} | {p50_ttft:.3f} | {p95_ttft:.3f} | {mean_total:.3f} | "
            f"{med_total:.3f} | {base_str} | {delta_str} | {spd_str} | {mean_toks} | {tps_str} | "
            f"{comp_net} | {wire_bytes} | {hops} | {retx} | {wq} |"
        )

    out.extend(
        [
            "",
            "### Warm Gateway Cache Runs (`X-Harmony-Cache: HIT`)",
            "| Prompt | Runs | Cache Status | Header TTFB (s) | Total (s) | Tokens | Decode | Wire Quant |",
            "|---:|---:|---|---:|---:|---:|---|---|",
        ]
    )
    for pid in sorted(warm_by_prompt):
        runs = warm_by_prompt[pid]
        mean_hdr = statistics.fmean(float(r["header_ttfb_s"]) for r in runs)
        mean_total = statistics.fmean(float(r["total_s"]) for r in runs)
        mean_toks = round(statistics.fmean(float(r["tokens"]) for r in runs))
        last = runs[-1]
        wq = str(last.get("wire_quant") or "-")
        out.append(
            f"| {pid} | {len(runs)} | {last.get('cache_status', 'HIT')} | {mean_hdr:.3f} | "
            f"{mean_total:.3f} | {mean_toks} | HIT (cached) | {wq} |"
        )

    moe_runs = [
        r
        for runs in cold_by_prompt.values()
        for r in runs
        if r.get("moe_is_active") is True
    ]
    if moe_runs:
        last_moe = moe_runs[-1]
        out.extend(
            [
                "",
                "### MoE Telemetry Summary (`moe_is_active: true`)",
                "| Dense Pinned (B) | CPU Experts | GPU Experts | Remote Hops | Replicated Hits | Imbalance (ms) | Migration (B) | Thrash Fallbacks |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|",
                f"| {last_moe.get('moe_dense_pinned_bytes', '-')} | "
                f"{last_moe.get('moe_cpu_branch_experts', '-')} | "
                f"{last_moe.get('moe_gpu_branch_experts', '-')} | "
                f"{last_moe.get('moe_remote_expert_hops', '-')} | "
                f"{last_moe.get('moe_replicated_hits', '-')} | "
                f"{_fmt_opt(last_moe.get('moe_branch_imbalance_ms'), 2)} | "
                f"{last_moe.get('moe_migration_bytes', '-')} | "
                f"{last_moe.get('moe_thrash_fallbacks', '-')} |",
            ]
        )
    return "\n".join(out)


def format_ab_wire_quant_comparison(records: Iterable[Mapping[str, Any]]) -> str:
    """Format A/B comparison across wire_quant modes (fp16 vs. aswt-int8)."""
    by_mode: dict[str, list[Mapping[str, Any]]] = {}
    for rec in records:
        res = rec.get("result") or {}
        if res.get("is_cached"):
            continue
        mode = str(rec.get("wire_quant") or res.get("wire_quant") or "unknown")
        by_mode.setdefault(mode, []).append(res)

    out: list[str] = [
        "### A/B Wire Quantization Summary (`fp16` vs. `aswt-int8`)",
        "| Wire Quant | Runs | p50 TTFT (s) | p95 TTFT (s) | Compute (ms) | Network (ms) | Wire Bytes | Cold Tok/s | Hops (Cross-Host) | Retransmits |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for mode in sorted(by_mode):
        runs = by_mode[mode]
        ttfts = [float(r.get("first_token_ttft_s") or 0.0) for r in runs]
        comp_vals = [float(r["compute_ms"]) for r in runs if r.get("compute_ms") is not None]
        net_vals = [float(r["network_ms"]) for r in runs if r.get("network_ms") is not None]
        wb_vals = [int(r["wire_bytes"]) for r in runs if r.get("wire_bytes") is not None]
        tps_vals = [float(r["cold_decode_tps"]) for r in runs if r.get("cold_decode_tps") is not None]
        retx_vals = [int(r["retransmits"]) for r in runs if r.get("retransmits") is not None]
        last = runs[-1]
        hops = f"{last.get('stage_hops') if last.get('stage_hops') is not None else '-'} ({last.get('cross_host_hops') if last.get('cross_host_hops') is not None else '-'})"
        out.append(
            f"| {mode} | {len(runs)} | {_percentile(ttfts, 50.0):.3f} | {_percentile(ttfts, 95.0):.3f} | "
            f"{_fmt_opt(statistics.fmean(comp_vals) if comp_vals else None, 1)} | "
            f"{_fmt_opt(statistics.fmean(net_vals) if net_vals else None, 1)} | "
            f"{round(statistics.fmean(wb_vals)) if wb_vals else '-'} | "
            f"{_fmt_opt(statistics.fmean(tps_vals) if tps_vals else None, 2)} | "
            f"{hops} | {sum(retx_vals) if retx_vals else '-'} |"
        )
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint supporting --stream-capture, --summarize, and --build-request."""
    parser = argparse.ArgumentParser(description="Harmony SSE benchmark parser")
    parser.add_argument("--stream-capture", action="store_true")
    parser.add_argument("--headers-file", type=Path)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--ab-wire-quant", action="store_true")
    parser.add_argument("--results-file", type=Path)
    parser.add_argument("--baselines", type=str, default=None)
    parser.add_argument("--build-request", action="store_true")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--prompt", type=str, default="")
    parser.add_argument("--mode", choices=("cold", "warm"), default="cold")
    parser.add_argument("--use-nonce", action="store_true")
    parser.add_argument("--nonce-seed", type=int, default=None)
    args = parser.parse_args(argv)

    if args.build_request:
        out = {
            "headers": build_cache_headers(mode=args.mode, use_nonce=args.use_nonce),
            "payload": build_request_payload(
                model=args.model,
                prompt=args.prompt,
                use_nonce=args.use_nonce and args.mode == "cold",
                nonce_seed=args.nonce_seed,
            ),
        }
        print(json.dumps(out))
        return 0

    if args.stream_capture:
        lines, first_delta_s, stream_total_s = record_live_sse_stream(sys.stdin)
        http_code, header_ttfb_s, total_s = "200", 0.0, stream_total_s
        if lines and lines[-1].startswith(CURL_METRICS_PREFIX):
            parts = lines.pop().split()
            if len(parts) >= 4:
                http_code, header_ttfb_s, total_s = parts[1], float(parts[2]), float(parts[3])
        headers_text = (
            args.headers_file.read_text(encoding="utf-8", errors="replace")
            if args.headers_file and args.headers_file.exists()
            else ""
        )
        parsed = parse_sse_capture(
            lines,
            headers=headers_text,
            header_ttfb_s=header_ttfb_s,
            first_delta_s=first_delta_s,
            total_s=total_s,
            http_code=http_code,
        )
        print(json.dumps(parsed))
        return 0

    if args.summarize and args.results_file:
        records = [
            json.loads(line)
            for line in args.results_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        print(format_baseline_comparison(records, parse_baselines_env(args.baselines)))
        if args.ab_wire_quant:
            print("")
            print(format_ab_wire_quant_comparison(records))
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
