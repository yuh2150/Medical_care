$ErrorActionPreference = 'Stop'
$ragWorkspace = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
Set-Location -LiteralPath $ragWorkspace
$python = Join-Path $ragWorkspace '.venv/Scripts/python.exe'
& $python -m integration.staging_paths
if ($LASTEXITCODE -ne 0) { throw 'Staging path validation failed' }
if (!(Test-Path '.cache/rag-staging/runtime.env')) {
    & $python -m integration.rag_staging.prepare
    if ($LASTEXITCODE -ne 0) { throw 'Staging preparation failed' }
}
if (!(Test-Path '.cache/airflow-staging/runtime.env')) {
    & $python airflow/prepare.py
    if ($LASTEXITCODE -ne 0) { throw 'Airflow preparation failed' }
}
docker volume create medicalcare-airflow-staging_airflow-staging-logs | Out-Null
docker compose --env-file .cache/rag-staging/runtime.env -f integration/rag_staging/compose.yaml up -d
if ($LASTEXITCODE -ne 0) { throw 'RAG staging stores/monitor startup failed' }
for ($attempt = 0; $attempt -lt 20; $attempt++) {
    & $python -m integration.rag_staging.initialize 2> $null
    if ($LASTEXITCODE -eq 0) { break }
    if ($attempt -eq 19) { throw 'Staging store initialization failed' }
    Start-Sleep -Seconds 1
}
$ragReady = $false
try {
    $state = Invoke-RestMethod -Uri 'http://127.0.0.1:18800/health/ready' -TimeoutSec 3
    if ($state.mode -ne 'ingestion_only') { throw 'Unexpected service on API port' }
    $ragReady = $true
} catch {
    if (Get-NetTCPConnection -LocalPort 18800 -State Listen -ErrorAction SilentlyContinue) {
        throw 'API port is occupied; inspect the existing service before starting another API.'
    }
}
if (!$ragReady) {
    $ragProcess = Start-Process -FilePath $python -ArgumentList '-m','integration.rag_staging.serve' `
        -WorkingDirectory $ragWorkspace -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $ragWorkspace '.cache/rag-staging/logs/api.log') `
        -RedirectStandardError (Join-Path $ragWorkspace '.cache/rag-staging/logs/api-error.log') -PassThru
    $ragProcess.Id | Set-Content '.cache/rag-staging/api.pid'
}
docker compose --env-file .cache/airflow-staging/runtime.env -f airflow/docker-compose.yaml `
    -f integration/rag_staging/airflow.override.yaml --profile airflow up -d --wait postgres airflow-webserver airflow-scheduler
if ($LASTEXITCODE -ne 0) { throw 'Airflow monitoring startup failed' }
Write-Output 'Staging started in monitoring mode: training and ingestion disabled. No DAG triggered.'
