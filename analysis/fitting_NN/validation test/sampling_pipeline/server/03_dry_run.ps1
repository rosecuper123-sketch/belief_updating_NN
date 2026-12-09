. (Join-Path $PSScriptRoot "common.ps1")
Set-AnalysisEnvironment
& $PythonExe (Join-Path $PackageRoot "fitting_NN\scripts\run_sampling_stability.py") --root $PackageRoot --dry-run

