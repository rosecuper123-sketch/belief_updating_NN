. (Join-Path $PSScriptRoot "common.ps1")
Set-AnalysisEnvironment

Invoke-Checked $PythonExe @(
    (Join-Path $PackageRoot "fitting_NN\scripts\validate_package.py"),
    "--root", $PackageRoot
)
Invoke-Checked $PythonExe @(
    (Join-Path $PackageRoot "tools\build_mac2b_m3_extra10_manifests.py"),
    "--root", $PackageRoot,
    "--check-only"
)
Invoke-Checked $PythonExe @(
    (Join-Path $PackageRoot "fitting_NN\scripts\validate_mac2b_m3_extra10.py"),
    "--root", $PackageRoot
)
Write-Host "Extra-ten mac2B/M3 validation passed. No fit was started."
