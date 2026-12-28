#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PARSER_PY="${SCRIPT_DIR}/verify_harmony_parser.py"

GATEWAY_URL="${HARMONY_URL:-https://192.168.0.10:8787}"
API_KEY="${HARMONY_API_KEY:-}"
MODEL="${HARMONY_MODEL:-Qwen/Qwen2.5-Coder-1.5B-Instruct}"
INSECURE="${HARMONY_INSECURE:--k}"
COLD_RUNS="${HARMONY_COLD_RUNS:-${HARMONY_RUNS:-3}}"
WARM_RUNS="${HARMONY_WARM_RUNS:-1}"
CACHE_MODE="${HARMONY_CACHE_MODE:-both}"
USE_NONCE="${HARMONY_USE_NONCE:-0}"
BASELINES="${HARMONY_BASELINES:-27.157,18.393,14.921}"
OFFLOAD_MODE="${HARMONY_OFFLOAD_MODE:-auto}"
MOE_SPLIT_MODE="${HARMONY_MOE_SPLIT_MODE:-auto}"
MOE_CPU_REPACK="${HARMONY_MOE_CPU_REPACK:-auto}"
MOE_EXPERT_REPLICAS="${HARMONY_MOE_EXPERT_REPLICAS:-2}"
AB_WIRE_QUANT=0
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run|--self-test)
      DRY_RUN=1
      shift
      ;;
    --cold-only)
      CACHE_MODE="cold"
      shift
      ;;
    --warm-only)
      CACHE_MODE="warm"
      shift
      ;;
    --nonce)
      USE_NONCE=1
      shift
      ;;
    --ab-wire-quant)
      AB_WIRE_QUANT=1
      shift
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

PROMPTS=(
  "Write a 5-line Rust function that checks if a slice is strictly increasing."
  "Explain half-open layer ranges [start, end) in pipeline parallelism in two sentences."
  "Return the exact kubectl command to check rollout status of deployment/harmony-gateway."
)

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "DRY_RUN gateway=${GATEWAY_URL} model=${MODEL} cache_mode=${CACHE_MODE} cold_runs=${COLD_RUNS} warm_runs=${WARM_RUNS} use_nonce=${USE_NONCE} ab_wire_quant=${AB_WIRE_QUANT} offload_mode=${OFFLOAD_MODE} moe_split_mode=${MOE_SPLIT_MODE} moe_cpu_repack=${MOE_CPU_REPACK} moe_expert_replicas=${MOE_EXPERT_REPLICAS} baselines=${BASELINES}"
  python3 "$PARSER_PY" --build-request --model "$MODEL" --prompt "${PROMPTS[0]}" --mode cold $([[ "$USE_NONCE" == "1" ]] && echo "--use-nonce") >/dev/null
  exit 0
fi

if [[ -z "$API_KEY" ]]; then
  echo "ERROR: Set HARMONY_API_KEY (e.g. export HARMONY_API_KEY=\$(kubectl get secret harmony-cluster -o jsonpath='{.data.api-key}' | base64 -d))" >&2
  exit 1
fi

echo "==> Checking /healthz and /readyz"
curl -sS $INSECURE -w "\nHTTP %{http_code}\n" "${GATEWAY_URL}/healthz"
curl -sSf $INSECURE "${GATEWAY_URL}/readyz"
echo ""

echo "==> Checking /v1/models"
curl -sSf $INSECURE -H "Authorization: Bearer ${API_KEY}" "${GATEWAY_URL}/v1/models" | jq .

RESULTS_FILE=$(mktemp)
trap 'rm -f "$RESULTS_FILE"' EXIT

run_prompt_batch() {
  local mode="$1"
  local count="$2"
  local i prompt r req_json payload nonce_flag=""
  if [[ "$USE_NONCE" == "1" && "$mode" == "cold" ]]; then
    nonce_flag="--use-nonce"
  fi
  for i in "${!PROMPTS[@]}"; do
    prompt="${PROMPTS[$i]}"
    for r in $(seq 1 "$count"); do
      req_json=$(python3 "$PARSER_PY" --build-request --model "$MODEL" --prompt "$prompt" --mode "$mode" --nonce-seed "$(( (i + 1) * 1000 + r ))" $nonce_flag)
      payload=$(jq -c '.payload' <<<"$req_json")
      local -a extra_headers=()
      while IFS= read -r hdr_line; do
        [[ -n "$hdr_line" ]] && extra_headers+=(-H "$hdr_line")
      done < <(jq -r '.headers | to_entries[] | "\(.key): \(.value)"' <<<"$req_json")

      local tmp_headers
      tmp_headers=$(mktemp)
      local parsed
      parsed=$(curl -sS -N $INSECURE \
        -D "$tmp_headers" \
        -H "Authorization: Bearer ${API_KEY}" \
        -H "Content-Type: application/json" \
        "${extra_headers[@]}" \
        -d "$payload" \
        -w "\n__CURL_METRICS__ %{http_code} %{time_starttransfer} %{time_total}\n" \
        "${GATEWAY_URL}/v1/chat/completions" \
        | python3 "$PARSER_PY" --stream-capture --headers-file "$tmp_headers")
      rm -f "$tmp_headers"

      printf '{"prompt":%d,"run":%d,"mode":"%s","result":%s}\n' "$((i + 1))" "$r" "$mode" "$parsed" >> "$RESULTS_FILE"
      echo "[${mode}] Prompt $((i + 1)) run ${r}: ${parsed}"
    done
  done
}

if [[ "$CACHE_MODE" == "both" || "$CACHE_MODE" == "cold" ]]; then
  run_prompt_batch "cold" "$COLD_RUNS"
fi

if [[ "$CACHE_MODE" == "both" || "$CACHE_MODE" == "warm" ]]; then
  # Prime once if warm-only, otherwise cold run already ran or warm run 1 warms & tests cache
  if [[ "$CACHE_MODE" == "warm" ]]; then
    run_prompt_batch "warm" 1 >/dev/null
  fi
  run_prompt_batch "warm" "$WARM_RUNS"
fi

echo ""
if [[ "$AB_WIRE_QUANT" -eq 1 ]]; then
  python3 "$PARSER_PY" --summarize --ab-wire-quant --results-file "$RESULTS_FILE" --baselines "$BASELINES"
else
  python3 "$PARSER_PY" --summarize --results-file "$RESULTS_FILE" --baselines "$BASELINES"
fi
