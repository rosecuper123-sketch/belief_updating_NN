. (Join-Path $PSScriptRoot "common.ps1")
Set-AnalysisEnvironment
$env:M31_RSCRIPT = Get-RscriptPath

& $PythonExe (Join-Path $PackageRoot "fitting_NN\scripts\run_mac2b_m3_extra10.py") `
    --root $PackageRoot --smoke --resume @args
if ($LASTEXITCODE -ne 0) { throw "Extra-ten smoke test failed with exit code $LASTEXITCODE" }
