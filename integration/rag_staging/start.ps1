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
docker compose --env-file .cache/rag-staging/runtime.env -f integration/rag_staging/compose.yaml up -d --wait --wait-timeout 120 postgres minio qdrant opensearch
if ($LASTEXITCODE -ne 0) { throw 'RAG staging stores/monitor startup failed' }
for ($attempt = 0; $attempt -lt 20; $attempt++) {
    & $python -m integration.rag_staging.initialize 2> $null
    if ($LASTEXITCODE -eq 0) { break }
    if ($attempt -eq 19) { throw 'Staging store initialization failed' }
    Start-Sleep -Seconds 1
}
# The ingestion API now uses the same locked image as the full API; no host Python
# daemon competes for port 18800. Initialize stores before starting API/monitoring.
docker compose --env-file .cache/rag-staging/runtime.env -f integration/rag_staging/compose.yaml up -d --build --wait --wait-timeout 180
if ($LASTEXITCODE -ne 0) { throw 'Containerized RAG/API monitoring startup failed' }
docker compose --env-file .cache/rag-staging/runtime.env -f integration/rag_staging/compose.yaml exec -T gateway nginx -t
if ($LASTEXITCODE -ne 0) { throw 'RAG proxy configuration invalid' }
docker compose --env-file .cache/rag-staging/runtime.env -f integration/rag_staging/compose.yaml exec -T gateway nginx -s reload
if ($LASTEXITCODE -ne 0) { throw 'RAG proxy reload failed' }

docker compose --env-file .cache/airflow-staging/runtime.env -f airflow/docker-compose.yaml `
    -f integration/rag_staging/airflow.override.yaml --profile airflow up -d --wait postgres airflow-webserver airflow-scheduler
if ($LASTEXITCODE -ne 0) { throw 'Airflow monitoring startup failed' }
Write-Output 'Staging started in monitoring mode: training and ingestion disabled. No DAG triggered.'
