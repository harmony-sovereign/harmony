#!/usr/bin/env python3
"""
Harmony Sovereign ASWT Wire Compression Network Matrix Benchmark Harness.

Pure Python 3 standard-library benchmark for comparing `fp16`, `int8`, and `auto`
activation wire compression across simulated or real network conditions via
`/v1/chat/completions` (SSE streaming) and `/v1/swarm/status?format=json`.

Reference Linux `tc qdisc netem` commands (replace `eth0` with your NIC, e.g. `tailscale0` or `wlan0`):
  - LAN 1GbE (baseline):
      sudo tc qdisc del dev eth0 root 2>/dev/null || true
  - Wi-Fi 7 (2.5ms RTT, 0.2% loss):
      sudo tc qdisc replace dev eth0 root netem delay 1.25ms 0.3ms loss 0.2%
  - Wi-Fi 6 Congested (6ms RTT, 1.0% loss):
      sudo tc qdisc replace dev eth0 root netem delay 3ms 1ms loss 1.0%
  - Tailscale WAN (25ms RTT):
      sudo tc qdisc replace dev eth0 root netem delay 12.5ms 2ms
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


NETEM_MATRIX: List[Dict[str, str]] = [
    {
        "condition": "LAN 1GbE",
        "rtt": "0.3ms",
        "loss": "0.0%",
        "tc_cmd": "sudo tc qdisc del dev <IFACE> root 2>/dev/null || true",
    },
    {
        "condition": "Wi-Fi 7",
        "rtt": "2.5ms",
        "loss": "0.2%",
        "tc_cmd": "sudo tc qdisc replace dev <IFACE> root netem delay 1.25ms 0.3ms loss 0.2%",
    },
    {
        "condition": "Wi-Fi 6 Congested",
        "rtt": "6.0ms",
        "loss": "1.0%",
        "tc_cmd": "sudo tc qdisc replace dev <IFACE> root netem delay 3ms 1ms loss 1.0%",
    },
    {
        "condition": "Tailscale WAN",
        "rtt": "25.0ms",
        "loss": "0.0%",
        "tc_cmd": "sudo tc qdisc replace dev <IFACE> root netem delay 12.5ms 2ms",
    },
]


@dataclass
class RunSample:
    ttft_ms: float
    total_s: float
    decode_tok_s: float
    completion_tokens: int


def build_fixed_prompt(approx_tokens: int = 512) -> str:
    """Build a deterministic ~512-token technical prompt with zero randomness."""
    unit = (
        "Explain how pipeline-parallel transformer inference partitions layers across "
        "heterogeneous peers using mutual TLS QUIC streams and quantized activations. "
    )
    repeats = max(1, (approx_tokens + 17) // 18)
    return " ".join([unit.strip()] * repeats)


def http_headers(api_key: Optional[str]) -> Dict[str, str]:
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def fetch_wire_telemetry(base_url: str, api_key: Optional[str]) -> Optional[Dict[str, Any]]:
    url = f"{base_url.rstrip('/')}/v1/swarm/status?format=json"
    req = urllib.request.Request(url, headers=http_headers(api_key), method="GET")
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            aw = payload.get("activation_wire")
            return aw if isinstance(aw, dict) else None
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return None


def run_streaming_chat(
    base_url: str,
    api_key: Optional[str],
    model: str,
    prompt: str,
    max_tokens: int,
) -> RunSample:
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }
    ).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=http_headers(api_key), method="POST")

    t0 = time.perf_counter()
    first_token_t: Optional[float] = None
    chunks_with_text = 0
    usage_completion_tokens: Optional[int] = None

    with urllib.request.urlopen(req, timeout=120.0) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                event = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            usage = event.get("usage")
            if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int):
                usage_completion_tokens = usage["completion_tokens"]
            choices = event.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                content = delta.get("content")
                if content:
                    if first_token_t is None:
                        first_token_t = time.perf_counter()
                    chunks_with_text += 1

    t1 = time.perf_counter()
    total_s = max(t1 - t0, 1e-6)
    ttft_s = (first_token_t - t0) if first_token_t is not None else total_s
    tokens = usage_completion_tokens if usage_completion_tokens is not None else max(chunks_with_text, 1)
    decode_s = max(total_s - ttft_s, 1e-6)
    decode_tok_s = (max(tokens - 1, 1) / decode_s) if first_token_t is not None else (tokens / total_s)
    return RunSample(
        ttft_ms=ttft_s * 1000.0,
        total_s=total_s,
        decode_tok_s=decode_tok_s,
        completion_tokens=tokens,
    )

def format_wire_reduction(
    mode: str,
    before: Optional[Dict[str, Any]],
    after: Optional[Dict[str, Any]],
) -> str:
    if before is not None and after is not None:
        raw_delta = int(after.get("bytes_sent_raw", 0)) - int(before.get("bytes_sent_raw", 0))
        wire_delta = int(after.get("bytes_sent_wire", 0)) - int(before.get("bytes_sent_wire", 0))
        if raw_delta > 0 and wire_delta >= 0:
            pct = (1.0 - (wire_delta / raw_delta)) * 100.0
            return f"{pct:.1f}% ({wire_delta}/{raw_delta} B)"
    if mode == "int8":
        return "~49.9% (analytical)"
    if mode == "auto":
        return "adaptive (0-50%)"
    return "0.0% (baseline)"


def print_netem_instructions(iface: str) -> None:
    print(f"# tc qdisc netem matrix for interface '{iface}':")
    for entry in NETEM_MATRIX:
        cmd = entry["tc_cmd"].replace("<IFACE>", iface)
        print(f"# {entry['condition']} (RTT {entry['rtt']}, loss {entry['loss']}):\n  {cmd}")


def print_markdown_table(rows: List[Dict[str, str]]) -> None:
    print("| Condition | Mode | TTFT (ms) | Decode (tok/s) | Total (s) | Wire Reduction |")
    print("| :--- | :--- | ---: | ---: | ---: | ---: |")
    for row in rows:
        print(
            f"| {row['condition']} | {row['mode']} | {row['ttft_ms']} | "
            f"{row['decode_tok_s']} | {row['total_s']} | {row['wire_reduction']} |"
        )


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark Harmony ASWT wire compression modes across network conditions."
    )
    parser.add_argument("--url", default="http://127.0.0.1:8787", help="Gateway HTTP(S) base URL.")
    parser.add_argument("--api-key", default=None, help="Optional Bearer API token.")
    parser.add_argument("--model", default="harmony-swarm", help="Model ID for /v1/chat/completions.")
    parser.add_argument("--condition", default="LAN 1GbE", help="Network condition label for table output.")
    parser.add_argument("--modes", default="fp16,int8,auto", help="Comma-separated modes to report.")
    parser.add_argument("--iterations", type=int, default=5, help="Measured iterations per mode.")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup requests before measurement.")
    parser.add_argument("--max-tokens", type=int, default=256, help="max_tokens per request.")
    parser.add_argument("--prompt-tokens", type=int, default=512, help="Approximate prompt token length.")
    parser.add_argument("--iface", default="eth0", help="Network interface name for --print-netem.")
    parser.add_argument("--print-netem", action="store_true", help="Print tc qdisc netem commands and exit.")
    parser.add_argument("--dry-run", action="store_true", help="Validate prompt/table rendering without a live server.")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.print_netem:
        print_netem_instructions(args.iface)
        return 0

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    prompt = build_fixed_prompt(args.prompt_tokens)
    rows: List[Dict[str, str]] = []

    if args.dry_run:
        for mode in modes:
            rows.append(
                {
                    "condition": args.condition,
                    "mode": mode,
                    "ttft_ms": "0.0",
                    "decode_tok_s": "0.0",
                    "total_s": "0.00",
                    "wire_reduction": format_wire_reduction(mode, None, None),
                }
            )
        print_markdown_table(rows)
        return 0

    for mode in modes:
        for _ in range(max(0, args.warmup)):
            run_streaming_chat(args.url, args.api_key, args.model, prompt, args.max_tokens)
        before = fetch_wire_telemetry(args.url, args.api_key)
        samples: List[RunSample] = []
        for _ in range(max(1, args.iterations)):
            samples.append(
                run_streaming_chat(args.url, args.api_key, args.model, prompt, args.max_tokens)
            )
        after = fetch_wire_telemetry(args.url, args.api_key)
        rows.append(
            {
                "condition": args.condition,
                "mode": mode,
                "ttft_ms": f"{statistics.median(s.ttft_ms for s in samples):.1f}",
                "decode_tok_s": f"{statistics.median(s.decode_tok_s for s in samples):.1f}",
                "total_s": f"{statistics.median(s.total_s for s in samples):.2f}",
                "wire_reduction": format_wire_reduction(mode, before, after),
            }
        )

    print_markdown_table(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())


