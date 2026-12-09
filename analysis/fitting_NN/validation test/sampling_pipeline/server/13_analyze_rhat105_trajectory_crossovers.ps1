. (Join-Path $PSScriptRoot "common.ps1")
Set-AnalysisEnvironment

$summaryDir = Join-Path $PackageRoot "results\mac2b_m3_extra10\summary"
$convergence = Join-Path $summaryDir "convergence_by_draw.csv"
$trajectory = Join-Path $summaryDir "trajectory_by_draw.csv"

if (-not (Test-Path -LiteralPath $convergence) -or -not (Test-Path -LiteralPath $trajectory)) {
    throw "Summary inputs are missing. Run .\server\11_report_mac2b_m3_extra10.ps1 first."
}

$script = Join-Path $PackageRoot "fitting_NN\scripts\analyze_rhat105_trajectory_crossovers.py"
Invoke-Checked $PythonExe @($script, "--root", $PackageRoot)

$output = Join-Path $PackageRoot "results\mac2b_m3_extra10\trajectory_similarity_rhat105"
Write-Host "Crossover analysis complete."
Write-Host "Report: $(Join-Path $output 'CROSSOVER_REPORT.md')"
Write-Host "Table:  $(Join-Path $output 'crossover_by_draw.csv')"
Write-Host "Figure: $(Join-Path $output 'learning_rate_crossovers_rhat105.png')"
