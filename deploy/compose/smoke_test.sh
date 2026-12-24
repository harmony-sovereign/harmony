#!/usr/bin/env bash
# Automated smoke test for the Harmony Sovereign Docker Compose stack.
# Validates /healthz, /v1/swarm/status, full total_layers coverage, /metrics, and work_receipts.jsonl.
# Current CLI syntax reminder:
#   worker:  harmony --listen-addr 0.0.0.0:7777 --candle-model /models --tokenizer-path /models/tokenizer.json --layers auto --data-dir /var/lib/harmony contribute
#   gateway: harmony --listen-addr 0.0.0.0:7779 --hf-model Qwen/Qwen2.5-Coder-1.5B-Instruct --hf-revision 2e1fd397ee46e1388853d2af2c993145b0f1098a --data-dir /var/lib/harmony serve --http-listen-addr 0.0.0.0:8000

set -euo pipefail

GATEWAY_URL="${HARMONY_GATEWAY_URL:-http://127.0.0.1:8000}"
RECEIPTS_FILE="${HARMONY_RECEIPTS_PATH:-./data/receipts/work_receipts.jsonl}"
TIMEOUT_SECS="${SMOKE_TIMEOUT_SECS:-60}"
RUN_CHAT_PROBE="${SMOKE_RUN_CHAT:-1}"

AUTH_HEADER=()
API_KEY="${HARMONY_API_KEY:-}"
if [[ -n "${API_KEY}" ]]; then
  AUTH_HEADER=(-H "Authorization: Bearer ${API_KEY}")
fi

echo "[smoke] Waiting up to ${TIMEOUT_SECS}s for gateway liveness & status at ${GATEWAY_URL} ..."
DEADLINE=$((SECONDS + TIMEOUT_SECS))
HEALTH_OK=0
STATUS_JSON=""

while (( SECONDS < DEADLINE )); do
  if (( HEALTH_OK == 0 )) && curl -fsS "${GATEWAY_URL}/healthz" >/dev/null 2>&1; then
    HEALTH_OK=1
  fi
  if STATUS_JSON="$(curl -fsS "${AUTH_HEADER[@]}" "${GATEWAY_URL}/v1/swarm/status?format=json" 2>/dev/null)"; then
    if echo "${STATUS_JSON}" | grep -q '"total_layers":[1-9]' && \
       echo "${STATUS_JSON}" | grep -Eq '"coverage_ratio":1(\.0+)?([,}])'; then
      break
    fi
  fi
  sleep 2
done

if (( HEALTH_OK == 0 )); then
  echo "[smoke] ERROR: /healthz did not return HTTP 200 within ${TIMEOUT_SECS}s" >&2
  exit 1
fi

if [[ -z "${STATUS_JSON}" ]]; then
  echo "[smoke] ERROR: /v1/swarm/status did not return HTTP 200 within ${TIMEOUT_SECS}s" >&2
  exit 1
fi

if ! echo "${STATUS_JSON}" | grep -q '"total_layers":[1-9]'; then
  echo "[smoke] ERROR: total_layers missing or zero in /v1/swarm/status: ${STATUS_JSON}" >&2
  exit 1
fi

if ! echo "${STATUS_JSON}" | grep -Eq '"coverage_ratio":1(\.0+)?([,}])'; then
  echo "[smoke] ERROR: layer_coverage.coverage_ratio < 1.0 in /v1/swarm/status: ${STATUS_JSON}" >&2
  exit 1
fi

echo "[smoke] /healthz & /v1/swarm/status OK (100% total_layers coverage verified)"

METRICS_TEXT="$(curl -fsS "${AUTH_HEADER[@]}" "${GATEWAY_URL}/metrics?format=prom")"
for metric in \
  "harmony_active_peers" \
  "harmony_verified_tokens_total" \
  "harmony_active_kv_sessions" \
  "harmony_tokens_per_second" \
  "harmony_requests_total" \
  "harmony_failovers_total" \
  "harmony_total_layers" \
  "harmony_rag_silos" \
  "harmony_rag_indexed_documents" \
  "harmony_rag_indexed_chunks"; do
  if ! echo "${METRICS_TEXT}" | grep -q "${metric}"; then
    echo "[smoke] ERROR: missing Prometheus metric '${metric}' in /metrics" >&2
    exit 1
  fi
done
echo "[smoke] /metrics OK"

if [[ "${RUN_CHAT_PROBE}" == "1" ]]; then
  curl -fsS "${AUTH_HEADER[@]}" \
    -H "Content-Type: application/json" \
    -d '{"messages":[{"role":"user","content":"ping"}],"max_tokens":4}' \
    "${GATEWAY_URL}/v1/chat/completions" >/dev/null
  sleep 1
fi

if [[ -f "${RECEIPTS_FILE}" && -s "${RECEIPTS_FILE}" ]]; then
  LINE_COUNT=0
  while IFS= read -r line || [[ -n "${line}" ]]; do
    [[ -z "${line// }" ]] && continue
    LINE_COUNT=$((LINE_COUNT + 1))
    for field in '"peer_id":' '"session_id":' '"layer_start":' '"layer_end":' '"verified_tokens":' '"timestamp_ms":' '"signature_hex":"' '"verifying_key_hex":"'; do
      if [[ "${line}" != *"${field}"* ]]; then
        echo "[smoke] ERROR: malformed receipt on line ${LINE_COUNT} of ${RECEIPTS_FILE}: missing ${field}" >&2
        exit 1
      fi
    done
  done < "${RECEIPTS_FILE}"
  echo "[smoke] Verified ${LINE_COUNT} signed receipt line(s) in ${RECEIPTS_FILE}"
else
  echo "[smoke] No receipts file populated yet at ${RECEIPTS_FILE} (skipping file check)"
fi

echo "[smoke] PASS: Harmony Sovereign Compose stack is healthy."
