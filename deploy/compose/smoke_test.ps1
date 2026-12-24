# Automated smoke test for the Harmony Sovereign Docker Compose stack (PowerShell 5.1 / 7+).
# Validates /healthz, /v1/swarm/status, full total_layers coverage, /metrics, and work_receipts.jsonl.
# Current CLI syntax reminder:
#   worker:  harmony --listen-addr 0.0.0.0:7777 --candle-model /models --tokenizer-path /models/tokenizer.json --layers auto --data-dir /var/lib/harmony contribute
#   gateway: harmony --listen-addr 0.0.0.0:7779 --hf-model Qwen/Qwen2.5-Coder-1.5B-Instruct --hf-revision 2e1fd397ee46e1388853d2af2c993145b0f1098a --data-dir /var/lib/harmony serve --http-listen-addr 0.0.0.0:8000

param(
    [string]$GatewayUrl = $(if ($env:HARMONY_GATEWAY_URL) { $env:HARMONY_GATEWAY_URL } else { "http://127.0.0.1:8000" }),
    [string]$ReceiptsPath = $(if ($env:HARMONY_RECEIPTS_PATH) { $env:HARMONY_RECEIPTS_PATH } else { "./data/receipts/work_receipts.jsonl" }),
    [int]$TimeoutSecs = 60,
    [bool]$RunChatProbe = $true
)

$ErrorActionPreference = "Stop"

$Headers = @{}
$ApiKey = $env:HARMONY_API_KEY
if ($ApiKey -and $ApiKey.Trim().Length -gt 0) {
    $Headers["Authorization"] = "Bearer $($ApiKey.Trim())"
}

Write-Host "[smoke] Waiting up to ${TimeoutSecs}s for gateway liveness & status at $GatewayUrl ..."
$Deadline = (Get-Date).AddSeconds($TimeoutSecs)
$HealthOk = $false
$Status = $null

while ((Get-Date) -lt $Deadline) {
    if (-not $HealthOk) {
        try {
            $HealthResp = Invoke-WebRequest -Uri "$GatewayUrl/healthz" -UseBasicParsing -TimeoutSec 5
            if ($HealthResp.StatusCode -eq 200) {
                $HealthOk = $true
            }
        } catch {
            # Retry until deadline
        }
    }
    try {
        $Resp = Invoke-WebRequest -Uri "$GatewayUrl/v1/swarm/status?format=json" -Headers $Headers -UseBasicParsing -TimeoutSec 5
        if ($Resp.StatusCode -eq 200) {
            $Candidate = $Resp.Content | ConvertFrom-Json
            if ($null -ne $Candidate.total_layers -and [int]$Candidate.total_layers -gt 0 -and [double]$Candidate.layer_coverage.coverage_ratio -ge 1.0) {
                $Status = $Candidate
                break
            }
        }
    } catch {
        # Retry until deadline
    }
    Start-Sleep -Seconds 2
}

if (-not $HealthOk) {
    throw "[smoke] ERROR: /healthz did not return HTTP 200 within ${TimeoutSecs}s."
}
if ($null -eq $Status) {
    throw "[smoke] ERROR: /v1/swarm/status did not reach 200 with 100% total_layers coverage within ${TimeoutSecs}s."
}

Write-Host "[smoke] /healthz & /v1/swarm/status OK (total_layers=$($Status.total_layers), coverage_ratio=$($Status.layer_coverage.coverage_ratio))"

$MetricsResp = Invoke-WebRequest -Uri "$GatewayUrl/metrics?format=prom" -Headers $Headers -UseBasicParsing -TimeoutSec 5
if ($MetricsResp.StatusCode -ne 200) {
    throw "[smoke] ERROR: /metrics returned HTTP $($MetricsResp.StatusCode)"
}
$MetricsText = [string]$MetricsResp.Content
foreach ($MetricName in @(
    "harmony_active_peers",
    "harmony_verified_tokens_total",
    "harmony_active_kv_sessions",
    "harmony_tokens_per_second",
    "harmony_requests_total",
    "harmony_failovers_total",
    "harmony_total_layers",
    "harmony_rag_silos",
    "harmony_rag_indexed_documents",
    "harmony_rag_indexed_chunks"
)) {
    if (-not $MetricsText.Contains($MetricName)) {
        throw "[smoke] ERROR: missing Prometheus metric '$MetricName' in /metrics"
    }
}
Write-Host "[smoke] /metrics OK"

if ($RunChatProbe) {
    $ChatHeaders = @{}
    foreach ($Key in $Headers.Keys) { $ChatHeaders[$Key] = $Headers[$Key] }
    $Body = (@{
        messages   = @(@{ role = "user"; content = "ping" })
        max_tokens = 4
    } | ConvertTo-Json -Depth 5 -Compress)
    $ChatResp = Invoke-WebRequest -Uri "$GatewayUrl/v1/chat/completions" -Method Post -Headers $ChatHeaders -ContentType "application/json" -Body $Body -UseBasicParsing -TimeoutSec 15
    if ($ChatResp.StatusCode -ne 200) {
        throw "[smoke] ERROR: /v1/chat/completions returned HTTP $($ChatResp.StatusCode)"
    }
    Start-Sleep -Seconds 1
}

if (Test-Path -LiteralPath $ReceiptsPath) {
    $Lines = Get-Content -LiteralPath $ReceiptsPath | Where-Object { $_.Trim().Length -gt 0 }
    $Count = 0
    foreach ($Line in $Lines) {
        $Count++
        $Receipt = $Line | ConvertFrom-Json
        if ([string]::IsNullOrWhiteSpace($Receipt.peer_id) -or
            $null -eq $Receipt.session_id -or
            $null -eq $Receipt.layer_start -or
            $null -eq $Receipt.layer_end -or
            $null -eq $Receipt.verified_tokens -or
            $null -eq $Receipt.timestamp_ms -or
            $Receipt.signature_hex.Length -ne 128 -or
            $Receipt.verifying_key_hex.Length -ne 64) {
            throw "[smoke] ERROR: invalid work_receipts.jsonl entry on line $Count"
        }
    }
    Write-Host "[smoke] Verified $Count signed receipt line(s) in $ReceiptsPath"
} else {
    Write-Host "[smoke] No receipts file populated yet at $ReceiptsPath (skipping file check)"
}

Write-Host "[smoke] PASS: Harmony Sovereign Compose stack is healthy."
