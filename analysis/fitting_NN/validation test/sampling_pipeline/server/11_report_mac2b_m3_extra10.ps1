. (Join-Path $PSScriptRoot "common.ps1")
Set-AnalysisEnvironment
$env:M31_RSCRIPT = Get-RscriptPath

$summaryLog = Join-Path $PackageRoot "results\mac2b_m3_extra10\summary.log"
$summaryLogDir = Split-Path -Parent $summaryLog
New-Item -ItemType Directory -Path $summaryLogDir -Force | Out-Null

& $PythonExe (Join-Path $PackageRoot "fitting_NN\scripts\summarize_mac2b_m3_extra10.py") `
    --root $PackageRoot 2>&1 | Tee-Object -FilePath $summaryLog -Append
if ($LASTEXITCODE -ne 0) { throw "Extra-ten summary failed with exit code $LASTEXITCODE" }

& $env:M31_RSCRIPT (Join-Path $PackageRoot "fitting_NN\scripts\plot_extra10_trace_rank.R") `
    --root $PackageRoot 2>&1 | Tee-Object -FilePath $summaryLog -Append
if ($LASTEXITCODE -ne 0) { throw "Extra-ten trace/rank plots failed with exit code $LASTEXITCODE" }

Write-Host "Report: $(Join-Path $PackageRoot 'results\mac2b_m3_extra10\summary\EXTRA10_STABILITY_REPORT.md')"
