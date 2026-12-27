"""Unit tests for verify_harmony_parser.py and verify_harmony.sh."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parent.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from verify_harmony_parser import (  # noqa: E402
    HISTORICAL_BASELINES_S,
    MIN_DECODE_WINDOW_S,
    build_cache_headers,
    build_request_payload,
    format_baseline_comparison,
    main,
    parse_baselines_env,
    parse_headers,
    parse_sse_capture,
    record_live_sse_stream,
)


def _sse_chunk(
    content: str | None = None,
    *,
    usage: dict[str, int] | None = None,
    swarm_telemetry: dict[str, object] | None = None,
    stage_hops: int | None = None,
) -> str:
    payload: dict[str, object] = {}
    if content is not None:
        payload["choices"] = [{"index": 0, "delta": {"content": content}}]
    else:
        payload["choices"] = [{"index": 0, "delta": {}}]
    if usage is not None:
        payload["usage"] = usage
    if swarm_telemetry is not None:
        payload["swarm_telemetry"] = swarm_telemetry
    if stage_hops is not None:
        payload["stage_hops"] = stage_hops
    return f"data: {json.dumps(payload)}"


def test_cached_hit_never_produces_100k_tps_division_by_zero_artifact() -> None:
    lines = [
        _sse_chunk("Hello"),
        _sse_chunk(" world"),
        _sse_chunk(
            None,
            usage={"prompt_tokens": 12, "completion_tokens": 128, "total_tokens": 140},
            swarm_telemetry={
                "cache_hit": "exact",
                "ttft_ms": 1.2,
                "compute_latency_ms": 0.0,
                "network_latency_ms": 0.0,
                "stage_hops": 2,
                "cross_host_hops": 0,
                "wire_quant": "aswt-int8",
                "tokens_per_second": 42.5,
            },
        ),
        "data: [DONE]",
    ]
    headers = (
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "X-Harmony-Cache: HIT\r\n"
        "X-Harmony-Cache-Tier: exact\r\n"
        "X-Harmony-Wire-Quant: aswt-int8\r\n"
    )
    result = parse_sse_capture(
        lines,
        headers=headers,
        header_ttfb_s=0.002,
        first_delta_s=0.002,
        total_s=0.002,
    )
    assert result["is_cached"] is True
    assert result["cache_status"] == "HIT"
    assert result["cache_tier"] == "exact"
    assert result["cold_decode_tps"] is None
    assert result["tps_display"] == "HIT (cached)"
    assert result["tokens"] == 128


def test_cold_miss_uses_first_token_ttft_instead_of_1ms_http_header_ttfb() -> None:
    lines = [
        _sse_chunk(""),
        _sse_chunk("fn"),
        _sse_chunk(" is_sorted"),
        _sse_chunk(
            None,
            usage={"prompt_tokens": 20, "completion_tokens": 40, "total_tokens": 60},
            swarm_telemetry={
                "cache_hit": "none",
                "ttft_ms": 820.0,
                "compute_latency_ms": 1400.0,
                "network_latency_ms": 120.0,
                "stage_hops": 2,
                "cross_host_hops": 0,
                "wire_quant": "aswt-int8",
                "tokens_per_second": 21.0,
            },
        ),
        "data: [DONE]",
    ]
    headers = ["HTTP/1.1 200 OK", "X-Harmony-Cache: MISS"]
    result = parse_sse_capture(
        lines,
        headers=headers,
        header_ttfb_s=0.002,
        first_delta_s=0.820,
        total_s=2.820,
    )
    assert result["is_cached"] is False
    assert result["cache_status"] == "MISS"
    assert result["header_ttfb_s"] == pytest.approx(0.002, abs=1e-6)
    assert result["first_token_ttft_s"] == pytest.approx(0.820, abs=1e-6)
    assert result["decode_s"] == pytest.approx(2.000, abs=1e-6)
    assert result["cold_decode_tps"] == pytest.approx(20.0, abs=0.01)

    fallback_result = parse_sse_capture(
        lines,
        headers=headers,
        header_ttfb_s=0.002,
        first_delta_s=None,
        total_s=2.820,
    )
    assert fallback_result["first_token_ttft_s"] == pytest.approx(0.820, abs=1e-6)
    assert fallback_result["cold_decode_tps"] == pytest.approx(20.0, abs=0.01)

    short_window = parse_sse_capture(
        lines,
        headers=headers,
        header_ttfb_s=0.002,
        first_delta_s=2.819,
        total_s=2.820,
    )
    assert short_window["decode_s"] < MIN_DECODE_WINDOW_S
    assert short_window["cold_decode_tps"] == pytest.approx(21.0, abs=0.01)


def test_extracts_usage_completion_tokens_stage_compute_network_and_wire_quant() -> None:
    lines = [
        "event: message",
        ": keepalive",
        "data: {not-json}",
        _sse_chunk("Two"),
        _sse_chunk(" sentences.", stage_hops=2),
        _sse_chunk(
            None,
            usage={"prompt_tokens": 18, "completion_tokens": 24, "total_tokens": 42},
            swarm_telemetry={
                "cache_hit": "none",
                "ttft_ms": 310.5,
                "compute_latency_ms": 980.25,
                "network_latency_ms": 145.75,
                "stage_hops": 2,
                "cross_host_hops": 1,
                "wire_quant": "aswt-int8",
                "wire_bytes": 4096,
                "tokens_per_second": 22.4,
            },
        ),
        "data: [DONE]",
    ]
    headers = {
        "x-harmony-cache": "MISS",
        "x-harmony-wire-quant": "aswt-int8",
        "x-harmony-stage-hops": "2",
        "x-harmony-cross-host-hops": "1",
    }
    result = parse_sse_capture(
        lines,
        headers=headers,
        header_ttfb_s=0.003,
        first_delta_s=0.310,
        total_s=1.510,
    )
    assert result["tokens"] == 24
    assert result["compute_ms"] == pytest.approx(980.25, abs=1e-4)
    assert result["network_ms"] == pytest.approx(145.75, abs=1e-4)
    assert result["stage_hops"] == 2
    assert result["cross_host_hops"] == 1
    assert result["wire_quant"] == "aswt-int8"
    assert result["wire_bytes"] == 4096
    assert result["preview"] == "Two sentences."


def test_baseline_comparison_computes_exact_deltas_against_27_157_18_393_14_921() -> None:
    assert HISTORICAL_BASELINES_S == {1: 27.157, 2: 18.393, 3: 14.921}
    assert parse_baselines_env("10.0, 20.0, 30.0") == {1: 10.0, 2: 20.0, 3: 30.0}
    assert parse_baselines_env(None) == HISTORICAL_BASELINES_S

    records = [
        {
            "prompt": 1,
            "run": 1,
            "mode": "cold",
            "result": {
                "is_cached": False,
                "cache_status": "MISS",
                "header_ttfb_s": 0.002,
                "first_token_ttft_s": 0.500,
                "total_s": 13.000,
                "tokens": 64,
                "cold_decode_tps": 5.12,
                "tps_display": "5.12",
                "compute_ms": 1100.0,
                "network_ms": 100.0,
                "stage_hops": 2,
                "cross_host_hops": 0,
                "wire_quant": "aswt-int8",
            },
        },
        {
            "prompt": 1,
            "run": 2,
            "mode": "cold",
            "result": {
                "is_cached": False,
                "cache_status": "MISS",
                "header_ttfb_s": 0.002,
                "first_token_ttft_s": 0.520,
                "total_s": 14.157,
                "tokens": 64,
                "cold_decode_tps": 4.69,
                "tps_display": "4.69",
                "compute_ms": 1200.0,
                "network_ms": 110.0,
                "stage_hops": 2,
                "cross_host_hops": 0,
                "wire_quant": "aswt-int8",
            },
        },
        {
            "prompt": 2,
            "run": 1,
            "mode": "cold",
            "result": {
                "is_cached": False,
                "cache_status": "MISS",
                "header_ttfb_s": 0.003,
                "first_token_ttft_s": 0.400,
                "total_s": 9.1965,
                "tokens": 48,
                "cold_decode_tps": 5.46,
                "tps_display": "5.46",
                "compute_ms": 800.0,
                "network_ms": 80.0,
                "stage_hops": 2,
                "cross_host_hops": 0,
                "wire_quant": "aswt-int8",
            },
        },
        {
            "prompt": 3,
            "run": 1,
            "mode": "cold",
            "result": {
                "is_cached": False,
                "cache_status": "MISS",
                "header_ttfb_s": 0.002,
                "first_token_ttft_s": 0.300,
                "total_s": 7.4605,
                "tokens": 32,
                "cold_decode_tps": 4.47,
                "tps_display": "4.47",
                "compute_ms": 600.0,
                "network_ms": 60.0,
                "stage_hops": 2,
                "cross_host_hops": 0,
                "wire_quant": "aswt-int8",
            },
        },
        {
            "prompt": 1,
            "run": 1,
            "mode": "warm",
            "result": {
                "is_cached": True,
                "cache_status": "HIT",
                "header_ttfb_s": 0.002,
                "first_token_ttft_s": 0.002,
                "total_s": 0.004,
                "tokens": 64,
                "cold_decode_tps": None,
                "tps_display": "HIT (cached)",
                "wire_quant": "aswt-int8",
            },
        },
    ]

    md = format_baseline_comparison(records)
    assert "Cold Pipeline Runs (`X-Harmony-Cache: MISS`)" in md
    assert "Warm Gateway Cache Runs (`X-Harmony-Cache: HIT`)" in md
    assert "27.157" in md
    assert "18.393" in md
    assert "14.921" in md
    assert "50.0%" in md
    assert "HIT (cached)" in md
    assert "aswt-int8" in md


def test_nonce_and_cache_bypass_payload_generation_and_shell_syntax_check(
    tmp_path: Path,
) -> None:
    cold_headers = build_cache_headers(mode="cold", use_nonce=True, nonce_value="n-123")
    assert cold_headers["X-Harmony-Cache-Bypass"] == "1"
    assert cold_headers["Cache-Control"] == "no-cache"
    assert cold_headers["X-Harmony-Nonce"] == "n-123"

    warm_headers = build_cache_headers(mode="warm", use_nonce=False)
    assert warm_headers == {}

    cold_payload = build_request_payload(
        model="Qwen/Qwen2.5-Coder-1.5B-Instruct",
        prompt="hello",
        use_nonce=True,
        nonce_seed=4242,
    )
    assert cold_payload["seed"] == 4242
    assert cold_payload["stream"] is True

    warm_payload = build_request_payload(
        model="Qwen/Qwen2.5-Coder-1.5B-Instruct",
        prompt="hello",
        use_nonce=False,
    )
    assert "seed" not in warm_payload

    script_path = SCRIPTS_DIR / "verify_harmony.sh"
    assert script_path.exists(), f"Missing {script_path}"
    bash_check = subprocess.run(
        ["bash", "-n", str(script_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bash_check.returncode == 0, bash_check.stderr

    dry_run = subprocess.run(
        ["bash", str(script_path), "--dry-run"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry_run.returncode == 0, dry_run.stderr
    assert "DRY_RUN" in dry_run.stdout


def test_live_stream_capture_and_cli_modes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    ticks = iter([10.0, 10.45, 11.20])
    stream = io.StringIO(
        "\n".join(
            [
                _sse_chunk(""),
                _sse_chunk("Rust"),
                _sse_chunk(
                    None,
                    usage={"completion_tokens": 10},
                    swarm_telemetry={"cache_hit": "none", "wire_quant": "fp16"},
                ),
                "data: [DONE]",
            ]
        )
        + "\n"
    )
    body_path = tmp_path / "body.sse"
    lines, first_delta_s, stream_total_s = record_live_sse_stream(
        stream,
        body_out_path=body_path,
        clock=lambda: next(ticks),
    )
    assert len(lines) == 4
    assert first_delta_s == pytest.approx(0.45, abs=1e-6)
    assert stream_total_s == pytest.approx(1.20, abs=1e-6)
    assert body_path.exists()

    headers_file = tmp_path / "headers.txt"
    headers_file.write_text("HTTP/1.1 200 OK\r\nX-Harmony-Cache: MISS\r\n", encoding="utf-8")
    stdin_data = (
        _sse_chunk("Hi")
        + "\n"
        + _sse_chunk(None, usage={"completion_tokens": 5}, swarm_telemetry={"wire_quant": "aswt-int8"})
        + "\n"
        + "data: [DONE]\n"
        + "__CURL_METRICS__ 200 0.002 0.502\n"
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO(stdin_data))
    rc = main(["--stream-capture", "--headers-file", str(headers_file)])
    assert rc == 0
    captured = json.loads(capsys.readouterr().out.strip())
    assert captured["http"] == "200"
    assert captured["cache_status"] == "MISS"
    assert captured["tokens"] == 5

    results_file = tmp_path / "results.jsonl"
    results_file.write_text(
        json.dumps({"prompt": 1, "run": 1, "mode": "cold", "result": captured}) + "\n",
        encoding="utf-8",
    )
    rc_sum = main(["--summarize", "--results-file", str(results_file)])
    assert rc_sum == 0
    assert "Cold Pipeline Runs" in capsys.readouterr().out

    rc_req = main(
        [
            "--build-request",
            "--model",
            "test-model",
            "--prompt",
            "hello",
            "--mode",
            "cold",
            "--use-nonce",
        ]
    )
    assert rc_req == 0
    req_json = json.loads(capsys.readouterr().out)
    assert req_json["headers"]["X-Harmony-Cache-Bypass"] == "1"
    assert "seed" in req_json["payload"]
    assert parse_headers(["InvalidLine", "X-Test: val"]) == {"x-test": "val"}


def test_edge_cases_and_error_paths(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert parse_headers(None) == {}
    assert parse_baselines_env("not-a-float, 12.5") == {2: 12.5}
    assert parse_baselines_env("bad") == HISTORICAL_BASELINES_S

    # Non-dict JSON, non-dict choices, invalid numeric fields, zero tokens, fallback to header_ttfb_s
    res_zero = parse_sse_capture(
        [
            'data: "just-a-string"',
            'data: {"choices": ["not-a-dict"]}',
            'data: {"swarm_telemetry": {"ttft_ms": "bad", "tokens_per_second": "nan"}}',
            "data: [DONE]",
        ],
        headers={"X-Harmony-Stage-Hops": "bad"},
        header_ttfb_s=0.125,
        first_delta_s=None,
        total_s=0.500,
    )
    assert res_zero["tokens"] == 2
    assert res_zero["first_token_ttft_s"] == pytest.approx(0.125, abs=1e-6)

    res_empty = parse_sse_capture([], header_ttfb_s=0.1, total_s=0.2)
    assert res_empty["tokens"] == 0
    assert res_empty["cold_decode_tps"] == 0.0

    # Telemetry cache_hit without X-Harmony-Cache header + short decode without telemetry tps
    res_tel_hit = parse_sse_capture(
        [_sse_chunk(None, swarm_telemetry={"cache_hit": "semantic"})],
        headers="",
        header_ttfb_s=0.001,
        first_delta_s=0.001,
        total_s=0.002,
    )
    assert res_tel_hit["is_cached"] is True
    assert res_tel_hit["cache_status"] == "HIT"

    res_short_no_tps = parse_sse_capture(
        [_sse_chunk("x")],
        headers="X-Harmony-Cache: MISS",
        header_ttfb_s=0.001,
        first_delta_s=0.050,
        total_s=0.051,
    )
    assert res_short_no_tps["cold_decode_tps"] == pytest.approx(1.0 / 0.051, abs=0.1)

    # record_live_sse_stream with invalid JSON, non-dict JSON, __CURL_METRICS__, and EOF without [DONE]
    ticks = iter([0.0, 0.25, 0.50])
    lines, first_d, total_d = record_live_sse_stream(
        io.StringIO('data: {bad\ndata: 123\ndata: {"choices": [{"delta": {"content": "ok"}}]}\n__CURL_METRICS__ 200 0.01 0.50\n'),
        clock=lambda: next(ticks),
    )
    assert first_d == pytest.approx(0.25, abs=1e-6)
    assert total_d == pytest.approx(0.50, abs=1e-6)
    assert lines[-1].startswith("__CURL_METRICS__")

    # format_baseline_comparison for prompt without baseline & no cold_decode_tps
    md = format_baseline_comparison(
        [
            {
                "prompt": 99,
                "run": 1,
                "mode": "cold",
                "result": {
                    "is_cached": False,
                    "header_ttfb_s": 0.01,
                    "first_token_ttft_s": 0.10,
                    "total_s": 1.0,
                    "tokens": 0,
                    "cold_decode_tps": None,
                },
            }
        ]
    )
    assert "| 99 |" in md

    # main() with no action flags returns 1
    assert main([]) == 1
    _ = capsys.readouterr()


def test_ab_wire_quant_and_retransmits_reporting(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from scripts.verify_harmony_parser import format_ab_wire_quant_comparison

    parsed = parse_sse_capture(
        [
            _sse_chunk(
                "ok",
                usage={"completion_tokens": 16},
                swarm_telemetry={
                    "cache_hit": "none",
                    "ttft_ms": 120.0,
                    "compute_latency_ms": 80.0,
                    "network_latency_ms": 12.0,
                    "wire_quant": "aswt-int8",
                    "wire_bytes": 4096,
                    "stage_hops": 2,
                    "cross_host_hops": 0,
                    "retransmits": 3,
                },
            ),
            "data: [DONE]",
        ],
        headers="X-Harmony-Cache: MISS",
        header_ttfb_s=0.05,
        first_delta_s=0.12,
        total_s=0.45,
    )
    assert parsed["retransmits"] == 3

    records = [
        {"prompt": 1, "run": 1, "mode": "cold", "wire_quant": "fp16", "result": {**parsed, "wire_quant": "fp16", "wire_bytes": 8192, "retransmits": 5}},
        {"prompt": 1, "run": 2, "mode": "cold", "wire_quant": "aswt-int8", "result": parsed},
    ]
    ab_md = format_ab_wire_quant_comparison(records)
    assert "fp16" in ab_md
    assert "aswt-int8" in ab_md
    assert "p50 TTFT" in ab_md
    assert "Retransmits" in ab_md

    results_file = tmp_path / "results.jsonl"
    results_file.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    rc = main(["--summarize", "--ab-wire-quant", "--results-file", str(results_file)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "A/B Wire Quantization Summary" in out

