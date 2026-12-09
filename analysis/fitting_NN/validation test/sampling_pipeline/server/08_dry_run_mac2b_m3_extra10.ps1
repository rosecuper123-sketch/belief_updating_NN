. (Join-Path $PSScriptRoot "common.ps1")
Set-AnalysisEnvironment
$env:M31_RSCRIPT = Get-RscriptPath

Invoke-Checked $PythonExe @(
    (Join-Path $PackageRoot "fitting_NN\scripts\run_mac2b_m3_extra10.py"),
    "--root", $PackageRoot,
    "--dry-run"
)
