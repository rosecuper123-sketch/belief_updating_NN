. (Join-Path $PSScriptRoot "common.ps1")
$resultDir = Join-Path $PackageRoot "results\mac2b_m3_extra10"
$configFile = Join-Path $PackageRoot "config\mac2b_m3_extra10.json"
$manifestDir = Join-Path $PackageRoot "manifests\mac2b_m3_extra10"
$compileMarker = Join-Path $PackageRoot "runtime\mac2b_m3_extra10\compiled_models\threaded_compile.json"

foreach ($required in @($resultDir, $configFile, $manifestDir, $compileMarker)) {
    if (-not (Test-Path -LiteralPath $required)) { throw "Missing result artifact: $required" }
}
$report = Join-Path $resultDir "summary\EXTRA10_STABILITY_REPORT.md"
if (-not (Test-Path -LiteralPath $report -PathType Leaf)) {
    throw "Run 11_report_mac2b_m3_extra10.ps1 before packaging."
}
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$zip = Join-Path $PackageRoot "mac2b_m3_extra10_results_$stamp.zip"
if (Test-Path -LiteralPath $zip) { throw "Refusing to overwrite: $zip" }
Compress-Archive -LiteralPath @($resultDir, $configFile, $manifestDir, $compileMarker) `
    -DestinationPath $zip -CompressionLevel Optimal
$hash = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash.ToLowerInvariant()
Write-Host "Results archive: $zip"
Write-Host "SHA-256: $hash"
