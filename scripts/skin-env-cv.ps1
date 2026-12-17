# Run from any directory, after `conda activate env_cv`. No training starts without CLI arguments.
param([Parameter(ValueFromRemainingArguments = $true)][string[]]$SkinArguments)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$pythonPath = Join-Path $env:USERPROFILE 'anaconda3/envs/env_cv/python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) { throw 'env_cv Python not found; activate/create the documented environment.' }
$projectDeps = Join-Path $projectRoot '.cache/env-cv-project-deps'
if (-not (Test-Path -LiteralPath $projectDeps)) { throw 'Project dependency overlay missing; follow SKIN_GENERALIZATION.md setup.' }
$savedPythonPath = $env:PYTHONPATH
$savedHint = $env:MLFLOW_DISABLE_AGENT_HINT
$savedHfHome = $env:HF_HOME
Push-Location -LiteralPath $projectRoot
try {
    $env:PYTHONPATH = "$projectDeps;$projectRoot/src;$projectRoot"
    $env:MLFLOW_DISABLE_AGENT_HINT = '1'
    $env:HF_HOME = Join-Path $projectRoot '.cache/scin-pretrained'
    & $pythonPath -m medical_ai.ml.skin.cli @SkinArguments
    if ($LASTEXITCODE -ne 0) { throw "Skin CLI failed with exit code $LASTEXITCODE" }
} finally {
    $env:PYTHONPATH = $savedPythonPath
    $env:MLFLOW_DISABLE_AGENT_HINT = $savedHint
    $env:HF_HOME = $savedHfHome
    Pop-Location
}
