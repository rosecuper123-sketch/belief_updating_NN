. (Join-Path $PSScriptRoot "common.ps1")
Set-AnalysisEnvironment
if (-not (Test-Path -LiteralPath $PythonExe)) { throw "Python environment missing; run 01_setup_environment.ps1." }
& $PythonExe (Join-Path $PackageRoot "fitting_NN\scripts\validate_package.py") --root $PackageRoot

