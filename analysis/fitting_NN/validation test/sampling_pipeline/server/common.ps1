$ErrorActionPreference = "Stop"
$PackageRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$PythonExe = Join-Path $PackageRoot ".venv\Scripts\python.exe"
$RLib = Join-Path $PackageRoot "environment\Rlib"
$CmdStan = Join-Path $PackageRoot "environment\cmdstan\cmdstan-2.38.0"
$RuntimeRoot = Join-Path $PackageRoot "runtime"

function Get-RscriptPath {
    $cmd = Get-Command Rscript.exe -ErrorAction SilentlyContinue
    if ($null -ne $cmd) { return $cmd.Source }
    $candidates = @(
        "C:\Program Files\R\R-4.5.3\bin\Rscript.exe",
        "C:\Program Files\R\R-4.5.2\bin\Rscript.exe",
        "C:\Program Files\R\R-4.5.1\bin\Rscript.exe",
        "C:\Program Files\R\R-4.5.0\bin\Rscript.exe"
    )
    foreach ($candidate in $candidates) {
        if (Test-Path -LiteralPath $candidate) { return $candidate }
    }
    throw "Rscript.exe not found. Install 64-bit R 4.5.x and add it to PATH."
}

function Test-CompatiblePython([string]$Candidate) {
    if (-not $Candidate -or -not (Test-Path -LiteralPath $Candidate)) { return $false }
    & $Candidate -c "import struct,sys; raise SystemExit(0 if sys.version_info[:2] in [(3,11),(3,12)] and struct.calcsize('P')*8 == 64 else 1)" 2>$null
    return ($LASTEXITCODE -eq 0)
}

function Get-CompatiblePythonPath {
    $candidates = [System.Collections.Generic.List[string]]::new()

    # Python install manager: list only already-installed runtimes. Do not invoke
    # the python.exe app alias, because it may silently auto-install a new version.
    $py = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($null -ne $py) {
        foreach ($tag in @("3.12", "3.11")) {
            $listed = & $py.Source list --one $tag --format=exe 2>$null
            if ($LASTEXITCODE -eq 0 -and $listed) {
                $candidates.Add(([string]$listed).Trim())
            }
        }
    }

    foreach ($name in @("python3.12.exe", "python3.11.exe")) {
        $cmd = Get-Command $name -ErrorAction SilentlyContinue
        if ($null -ne $cmd) { $candidates.Add($cmd.Source) }
    }

    $plain = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($null -ne $plain -and $plain.Source -notmatch "\\WindowsApps\\") {
        $candidates.Add($plain.Source)
    }

    foreach ($candidate in ($candidates | Select-Object -Unique)) {
        if (Test-CompatiblePython $candidate) { return $candidate }
    }
    throw "No installed 64-bit Python 3.11/3.12 runtime found. With Python install manager run: py install 3.12"
}

function Invoke-Checked([string]$FilePath, [string[]]$Arguments) {
    & $FilePath @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code $LASTEXITCODE`: $FilePath"
    }
}

function Assert-AsciiPath([string]$PathValue) {
    if ($PathValue -match '[^\x20-\x7E]') {
        throw "Package path must contain ASCII characters only: $PathValue"
    }
}

function Set-AnalysisEnvironment {
    Assert-AsciiPath $PackageRoot
    $env:M31_R_LIB = $RLib
    $env:CMDSTAN = $CmdStan
    $env:M31_RUNTIME_ROOT = $RuntimeRoot
    $env:PYTHONUTF8 = "1"
}

