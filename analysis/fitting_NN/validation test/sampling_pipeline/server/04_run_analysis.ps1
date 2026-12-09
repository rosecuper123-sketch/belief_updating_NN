. (Join-Path $PSScriptRoot "common.ps1")
Set-AnalysisEnvironment
$rscript = Get-RscriptPath
$env:M31_RSCRIPT = $rscript
& $PythonExe (Join-Path $PackageRoot "fitting_NN\scripts\run_sampling_stability.py") --root $PackageRoot --resume @args

