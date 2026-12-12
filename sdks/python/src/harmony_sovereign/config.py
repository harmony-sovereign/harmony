from __future__ import annotations

import ipaddress
import json
import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

_PLACEHOLDER_SECRETS = frozenset(
    {
        "your_api_key_here",
        "your-api-key-here",
        "replace_me",
        "replace-me",
        "placeholder",
        "todo",
    }
)


@dataclass(frozen=True, slots=True)
class DiscoveredGatewayConfig:
    """Gateway endpoint and optional Bearer API key discovered from local Harmony config."""

    gateway_url: str | None = None
    api_key: str | None = None


def get_env_var(name: str) -> str | None:
    """Read a trimmed non-empty environment variable."""
    raw = os.environ.get(name)
    if raw is None:
        return None
    trimmed = raw.strip()
    return trimmed if trimmed else None


def is_truthy_env(name: str) -> bool:
    """Return True when environment variable `name` is 1/true/yes (case-insensitive)."""
    val = get_env_var(name)
    return val is not None and val.lower() in {"1", "true", "yes"}


def is_placeholder_secret(raw: str) -> bool:
    """Return True when `raw` is empty/whitespace or a known placeholder value."""
    trimmed = raw.strip()
    if not trimmed:
        return True
    lower = trimmed.lower()
    return (
        lower in _PLACEHOLDER_SECRETS
        or lower.startswith("change-me")
        or lower.startswith("changeme")
    )


def is_loopback_host(host: str) -> bool:
    """Return True when `host` is a loopback hostname or IP (`localhost`, `127.0.0.0/8`, `::1`)."""
    trimmed = host.strip().lower().rstrip(".")
    if not trimmed:
        return False
    if trimmed.startswith("[") and trimmed.endswith("]"):
        trimmed = trimmed[1:-1]
    if trimmed == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(trimmed)
    except ValueError:
        return False
    if ip.is_loopback:
        return True
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return ip.ipv4_mapped.is_loopback
    return False


def normalize_gateway_url(listen_addr: str) -> str:
    """Normalize a configured `http_listen_addr` into a gateway base URL."""
    trimmed = listen_addr.strip().rstrip("/")
    if not trimmed:
        return "http://127.0.0.1:8787"
    with_scheme = (
        trimmed
        if trimmed.startswith("http://") or trimmed.startswith("https://")
        else f"http://{trimmed}"
    )
    try:
        parsed = urlsplit(with_scheme)
        host = parsed.hostname
        if not host:
            raise ValueError("missing host")
        if host in {"0.0.0.0", "::"}:
            host = "127.0.0.1"
        elif ":" in host and not host.startswith("["):
            host = f"[{host}]"
        port_part = f":{parsed.port}" if parsed.port is not None else ""
        return f"{parsed.scheme}://{host}{port_part}"
    except ValueError:
        return (
            with_scheme.replace("://0.0.0.0:", "://127.0.0.1:")
            .replace("://[::]:", "://127.0.0.1:")
        )


def _strip_toml_comment_and_quotes(raw_value: str) -> str:
    in_double = False
    in_single = False
    escaped = False
    end_idx = len(raw_value)
    for idx, ch in enumerate(raw_value):
        if escaped:
            escaped = False
            continue
        if in_double and ch == "\\":
            escaped = True
            continue
        if not in_single and ch == '"':
            in_double = not in_double
            continue
        if not in_double and ch == "'":
            in_single = not in_single
            continue
        if not in_double and not in_single and ch == "#":
            end_idx = idx
            break
    value = raw_value[:end_idx].strip()
    if (value.startswith('"') and value.endswith('"')) or (
        value.startswith("'") and value.endswith("'")
    ):
        return value[1:-1].strip()
    return value


def _parse_swarm_config_toml_internal(raw: str) -> tuple[bool, DiscoveredGatewayConfig]:
    current_section = ""
    role: str | None = None
    http_listen_addr: str | None = None
    api_key: str | None = None

    for line in raw.splitlines():
        trimmed = line.strip()
        if not trimmed or trimmed.startswith("#"):
            continue
        if trimmed.startswith("[") and trimmed.endswith("]"):
            current_section = trimmed[1:-1].strip()
            continue
        if current_section != "":
            continue
        eq_idx = trimmed.find("=")
        if eq_idx == -1:
            continue
        key = trimmed[:eq_idx].strip()
        val = _strip_toml_comment_and_quotes(trimmed[eq_idx + 1 :])
        if key == "role":
            role = val
        elif key == "http_listen_addr":
            http_listen_addr = val
        elif key == "api_key" and not is_placeholder_secret(val):
            api_key = val

    if role == "worker_only" or role not in {"gateway_worker", "gateway_only"}:
        return (False, DiscoveredGatewayConfig())
    gateway_url = normalize_gateway_url(http_listen_addr) if http_listen_addr else None
    return (True, DiscoveredGatewayConfig(gateway_url=gateway_url, api_key=api_key))


def parse_swarm_config_toml(raw: str) -> DiscoveredGatewayConfig:
    """Parse root `config.toml` fields (`role`, `http_listen_addr`, optional `api_key`)."""
    _, cfg = _parse_swarm_config_toml_internal(raw)
    return cfg


def parse_node_profile_api_token(raw: str) -> str | None:
    """Parse `api_token` from `node-profile.json`, ignoring empty or placeholder values."""
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    token = parsed.get("api_token")
    if not isinstance(token, str):
        return None
    trimmed = token.strip()
    if is_placeholder_secret(trimmed):
        return None
    return trimmed


def resolve_root_data_dir(data_dir: str | Path | None = None) -> Path:
    """Resolve root Harmony data directory (`data_dir` -> `HARMONY_DATA_DIR` -> `~/.harmony`)."""
    if data_dir is not None:
        explicit = str(data_dir).strip()
        if explicit:
            return Path(explicit)
    env_dir = get_env_var("HARMONY_DATA_DIR")
    if env_dir is not None:
        return Path(env_dir)
    return Path.home() / ".harmony"


def discover_gateway_from_config(
    data_dir: str | Path | None = None,
) -> DiscoveredGatewayConfig:
    """Discover gateway URL and Bearer token from `<data_dir>/{config.toml,node-profile.json}`."""
    try:
        root_dir = resolve_root_data_dir(data_dir)
    except OSError:
        return DiscoveredGatewayConfig()

    config = DiscoveredGatewayConfig()
    has_config_toml = False
    is_gateway = False
    config_path = root_dir / "config.toml"
    try:
        raw_toml = config_path.read_text(encoding="utf-8")
        has_config_toml = True
        is_gateway, config = _parse_swarm_config_toml_internal(raw_toml)
    except FileNotFoundError:
        pass
    except OSError:
        return DiscoveredGatewayConfig()

    if has_config_toml and not is_gateway:
        return DiscoveredGatewayConfig()

    if config.api_key is None:
        profile_path = root_dir / "node-profile.json"
        try:
            raw_profile = profile_path.read_text(encoding="utf-8")
            profile_token = parse_node_profile_api_token(raw_profile)
            if profile_token is not None:
                config = DiscoveredGatewayConfig(
                    gateway_url=config.gateway_url,
                    api_key=profile_token,
                )
        except OSError:
            pass

    return config

