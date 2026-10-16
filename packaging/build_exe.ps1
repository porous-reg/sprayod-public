# Build the Windows onedir exe: dist\sprayod-gui\sprayod-gui.exe
# Usage (from any folder):  powershell -File packaging\build_exe.ps1 [-Python python] [-NoVenv]
# By default the script makes a clean virtual environment in build\venv, so that
# packages of a large Python install (CUDA, jax, OpenCV, ...) do not go into the bundle.
param(
    [string]$Python = "python",
    [switch]$NoVenv
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    $constraints = Join-Path $root "packaging\constraints.txt"
    if (-not $NoVenv) {
        $venv = Join-Path $root "build\venv"
        if (-not (Test-Path (Join-Path $venv "Scripts\python.exe"))) {
            & $Python -m venv $venv
            if ($LASTEXITCODE -ne 0) { throw "venv creation failed" }
        }
        $Python = Join-Path $venv "Scripts\python.exe"
        # install, or re-sync an existing venv, to the pinned versions
        & $Python -m pip install -c $constraints "$root[gui,build]"
        if ($LASTEXITCODE -ne 0) { throw "pip install failed" }
        # same version number as before: force the current source into the venv
        & $Python -m pip install --no-deps --force-reinstall "$root"
        if ($LASTEXITCODE -ne 0) { throw "pip install failed" }
    }

    & $Python -m PyInstaller --noconfirm --clean `
        --distpath "$root\dist" --workpath "$root\build\pyinstaller" `
        "$root\packaging\sprayod_gui.spec"
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed with exit code $LASTEXITCODE" }

    # record the source commit, the work-tree state and the exact package versions in the bundle
    $commit = "unknown (git not found or not a git checkout)"
    $tree = "unknown"
    try {
        $c = & git -C $root rev-parse HEAD
        if ($LASTEXITCODE -eq 0 -and $c) {
            $commit = "$c".Trim()
            $changes = & git -C $root status --porcelain
            if ($LASTEXITCODE -eq 0) {
                $tree = if ($changes) { "DIRTY (uncommitted changes: the exe is not exactly this commit)" } else { "clean" }
            }
        }
    }
    catch { }
    if ($tree -ne "clean") { Write-Warning "Git work tree: $tree" }
    $versions = Join-Path $root "dist\sprayod-gui\BUILD_VERSIONS.txt"
    $pyver = & $Python -c "import sys, platform; print(sys.version.split()[0], platform.machine())"
    $freeze = & $Python -m pip freeze --all
    if ($LASTEXITCODE -ne 0) { throw "pip freeze failed" }
    @("sprayod-gui build $(Get-Date -Format s)", "Git commit $commit", "Git work tree $tree",
      "Python $pyver", "") + $freeze |
        Set-Content -Path $versions -Encoding utf8

    # smoke test: headless self-test in the frozen app (no window, result in selftest.json).
    # Exit code 3 = result differs from the reference in sprayod.gui.selftest.
    $out = Join-Path $env:TEMP ("sprayod-selftest-" + [guid]::NewGuid())
    $p = Start-Process -FilePath "$root\dist\sprayod-gui\sprayod-gui.exe" `
        -ArgumentList @("--self-test", "`"$out`"") -Wait -PassThru
    $jsonPath = Join-Path $out "selftest.json"
    if (Test-Path $jsonPath) { Get-Content $jsonPath }
    if ($p.ExitCode -ne 0) { throw "self-test failed with exit code $($p.ExitCode), see $out" }

    # independent check against the reference hash in the source
    $src = Get-Content (Join-Path $root "src\sprayod\gui\selftest.py") -Raw
    if ($src -notmatch 'REFERENCE_TAU_SHA256 = "([0-9a-f]{64})"') { throw "REFERENCE_TAU_SHA256 not found" }
    $reference = $Matches[1]
    $res = Get-Content $jsonPath -Raw | ConvertFrom-Json
    if ($res.tau_true_sha256 -ne $reference) {
        throw "self-test hash $($res.tau_true_sha256) differs from reference $reference (max drift $($res.max_abs_drift))"
    }
    Write-Host "Self-test hash matches the reference: $reference"
    foreach ($f in @("README.md", "iso_octane_G2_PLVF_4frames.npz", "expected_summary.json")) {
        if (-not (Test-Path (Join-Path $root "dist\sprayod-gui\examples\g2_plvf\$f"))) {
            throw "real spray test set file missing from the bundle: examples\g2_plvf\$f"
        }
    }
    Write-Host "Real spray test set included: dist\sprayod-gui\examples\g2_plvf"
    $size = (Get-ChildItem "$root\dist\sprayod-gui" -Recurse -File | Measure-Object Length -Sum).Sum
    Write-Host ("Built dist\sprayod-gui\sprayod-gui.exe, bundle size {0:N0} MB" -f ($size / 1MB))
}
finally {
    Pop-Location
}
