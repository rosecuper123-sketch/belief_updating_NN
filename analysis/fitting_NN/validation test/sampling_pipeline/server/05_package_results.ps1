. (Join-Path $PSScriptRoot "common.ps1")
$results = Join-Path $PackageRoot "results"
if (-not (Test-Path -LiteralPath $results)) { throw "No results directory found." }
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$zip = Join-Path $PackageRoot "sampling_stability_results_$stamp.zip"
Compress-Archive -LiteralPath $results -DestinationPath $zip -CompressionLevel Optimal
Write-Host "Results archive: $zip"

