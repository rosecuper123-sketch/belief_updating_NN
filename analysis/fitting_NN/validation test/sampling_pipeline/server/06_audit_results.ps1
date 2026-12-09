$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "common.ps1")

Set-AnalysisEnvironment
if (-not (Test-Path -LiteralPath $PythonExe)) {
    throw "Python environment not found. Run .\server\01_setup_environment.ps1 first."
}

$auditScript = Join-Path $PackageRoot "fitting_NN\scripts\audit_stability_results.py"
if (-not (Test-Path -LiteralPath $auditScript)) {
    throw "Audit script not found: $auditScript"
}

Invoke-Checked $PythonExe @($auditScript, "--root", $PackageRoot)
Write-Host "Independent audit saved under: $(Join-Path $PackageRoot 'results\audit')"
