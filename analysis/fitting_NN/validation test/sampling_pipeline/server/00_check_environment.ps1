. (Join-Path $PSScriptRoot "common.ps1")
Assert-AsciiPath $PackageRoot

Write-Host "Package root: $PackageRoot"
$python = Get-CompatiblePythonPath
Write-Host "Compatible Python: $python"
Invoke-Checked -FilePath $python -Arguments @("-c", "import struct,sys; assert sys.version_info[:2] in [(3,11),(3,12)]; assert struct.calcsize('P')*8 == 64; print(sys.version)")

$rscript = Get-RscriptPath
Invoke-Checked -FilePath $rscript -Arguments @("--version")

$drive = Get-PSDrive -Name ([System.IO.Path]::GetPathRoot($PackageRoot).Substring(0,1))
$freeGb = [math]::Round($drive.Free / 1GB, 1)
Write-Host "Free disk: $freeGb GB"
if ($freeGb -lt 25) { throw "At least 25 GB free disk is required before fitting." }

$ramGb = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1)
Write-Host "Physical RAM: $ramGb GB"
if ($ramGb -lt 32) { Write-Warning "Less than the recommended 32 GB RAM." }

Write-Host "Environment pre-check passed. Run 01_setup_environment.ps1 next."

