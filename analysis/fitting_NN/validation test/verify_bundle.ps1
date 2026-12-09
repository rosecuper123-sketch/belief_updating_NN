$ErrorActionPreference='Stop'
$node=Get-Command node -ErrorAction Stop
& $node.Source (Join-Path $PSScriptRoot 'revise_rhat_results.mjs')
if($LASTEXITCODE -ne 0){throw 'Reanalysis checks failed'}
foreach($row in Import-Csv (Join-Path $PSScriptRoot 'DERIVED_MANIFEST.csv')) {
 if((Get-FileHash -LiteralPath (Join-Path $PSScriptRoot $row.path) -Algorithm SHA256).Hash.ToLower() -ne $row.sha256){throw "Hash mismatch: $($row.path)"}
}
foreach($m in Get-ChildItem (Join-Path $PSScriptRoot 'sampling_pipeline/manifests') -Filter 'draw_*.csv' -Recurse){
 foreach($g in (Import-Csv $m.FullName | Group-Object group)) {
  if($g.Count -ne 30 -or @($g.Group.episode_id | Select-Object -Unique).Count -ne 30){throw "Invalid episode manifest: $($m.Name)"}
 }
}
'PASS: source and derived hashes, episode uniqueness, R-hat boundary, 6/10 inclusion and 15 fit pairs.'
