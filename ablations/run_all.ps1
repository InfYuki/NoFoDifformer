# Run with the project's Python environment active, or set $env:PYTHON_BIN.
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$pythonBin = if ($env:PYTHON_BIN) { $env:PYTHON_BIN } else { 'python' }
Push-Location -LiteralPath $projectRoot
try {
    & $pythonBin -u -m ablations.run_all @args
    $runExitCode = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $runExitCode
