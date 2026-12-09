. (Join-Path $PSScriptRoot "common.ps1")
Assert-AsciiPath $PackageRoot

$python = Get-CompatiblePythonPath
if (-not (Test-Path -LiteralPath $PythonExe)) {
    Invoke-Checked -FilePath $python -Arguments @("-m", "venv", (Join-Path $PackageRoot ".venv"))
} elseif (-not (Test-CompatiblePython $PythonExe)) {
    throw "Existing .venv is not 64-bit Python 3.11/3.12. Rename or remove .venv, then rerun setup."
}
Invoke-Checked -FilePath $PythonExe -Arguments @("-m", "pip", "install", "--upgrade", "pip")
Invoke-Checked -FilePath $PythonExe -Arguments @("-m", "pip", "install", "-r", (Join-Path $PackageRoot "requirements.txt"))

$rscript = Get-RscriptPath
Invoke-Checked -FilePath $rscript -Arguments @((Join-Path $PackageRoot "environment\install_r_packages.R"), $PackageRoot)
Write-Host "Environment setup complete."

