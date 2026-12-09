$ErrorActionPreference = "Stop"
& (Join-Path $PSScriptRoot "00_check_environment.ps1")
& (Join-Path $PSScriptRoot "01_setup_environment.ps1")
& (Join-Path $PSScriptRoot "07_validate_mac2b_m3_extra10.ps1")
& (Join-Path $PSScriptRoot "08_dry_run_mac2b_m3_extra10.ps1")
& (Join-Path $PSScriptRoot "09_smoke_mac2b_m3_extra10.ps1")
& (Join-Path $PSScriptRoot "10_run_mac2b_m3_extra10.ps1")
& (Join-Path $PSScriptRoot "11_report_mac2b_m3_extra10.ps1")
& (Join-Path $PSScriptRoot "12_package_mac2b_m3_extra10.ps1")
