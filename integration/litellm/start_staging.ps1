$ErrorActionPreference = 'Stop'
$stagingRoot = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
Set-Location -LiteralPath $stagingRoot
$stagingPython = Join-Path $stagingRoot '.venv/Scripts/python.exe'
& powershell -NoProfile -ExecutionPolicy Bypass -File integration/rag_staging/start.ps1
if ($LASTEXITCODE -ne 0) { throw 'Restricted RAG/monitoring startup failed' }
& $stagingPython -m integration.litellm.prepare_staging
if ($LASTEXITCODE -ne 0) { throw 'Synthetic companion preparation failed' }
$databaseExists = & docker compose --env-file .cache/rag-staging/runtime.env -f integration/rag_staging/compose.yaml exec -T postgres psql -U rag_staging -d postgres -tAc "SELECT 1 FROM pg_database WHERE datname='rag_litellm_demo'"
if ($LASTEXITCODE -ne 0) { throw 'Could not inspect staging database' }
if (($databaseExists | Out-String).Trim() -ne '1') {
    & docker compose --env-file .cache/rag-staging/runtime.env -f integration/rag_staging/compose.yaml exec -T postgres createdb -U rag_staging rag_litellm_demo
    if ($LASTEXITCODE -ne 0) { throw 'Could not create synthetic database' }
}
$demoReady = $false
try {
    $status = Invoke-RestMethod -Uri http://127.0.0.1:18802/health/ready -TimeoutSec 3
    if ($status.mode -ne 'synthetic_only') { throw 'Unexpected demo endpoint' }
    $demoReady = $true
} catch {
    if (Get-NetTCPConnection -LocalPort 18802 -State Listen -ErrorAction SilentlyContinue) {
        throw 'Demo port is occupied; inspect it before restarting'
    }
}
if (!$demoReady) {
    $demoProcess = Start-Process -FilePath $stagingPython -ArgumentList '-m','integration.litellm.serve_demo' -WindowStyle Hidden -PassThru `
        -WorkingDirectory $stagingRoot -RedirectStandardOutput (Join-Path $stagingRoot '.cache/litellm-staging/api.log') `
        -RedirectStandardError (Join-Path $stagingRoot '.cache/litellm-staging/api-error.log')
    $demoProcess.Id | Set-Content .cache/litellm-staging/api.pid
}
$chatComposeEnv = @()
if (Test-Path -LiteralPath .cache/care-staging/chat.env) {
    $chatComposeEnv = @('--env-file', '.cache/care-staging/chat.env')
}
& docker compose --env-file .cache/care-staging/runtime.env --env-file .cache/litellm-staging/compose.env @chatComposeEnv `
    -f ai-agent/staging/compose.yml -f integration/litellm/staging.override.yaml up -d --build --wait
if ($LASTEXITCODE -ne 0) { throw 'FE/Core/Care staging startup failed' }
docker exec medicalcare-staging-gateway-1 nginx -t
if ($LASTEXITCODE -ne 0) { throw 'Core proxy configuration invalid' }
docker exec medicalcare-staging-gateway-1 nginx -s reload
if ($LASTEXITCODE -ne 0) { throw 'Core proxy reload failed' }
Write-Output 'Staging started: synthetic FAQ RAG enabled; clinical/training disabled. No DAG triggered.'
