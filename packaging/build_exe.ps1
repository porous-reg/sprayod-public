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
    if (-not $NoVenv) {
        $venv = Join-Path $root "build\venv"
        if (-not (Test-Path (Join-Path $venv "Scripts\python.exe"))) {
            & $Python -m venv $venv
            if ($LASTEXITCODE -ne 0) { throw "venv creation failed" }
        }
        $Python = Join-Path $venv "Scripts\python.exe"
        & $Python -m pip install --upgrade pip
        & $Python -m pip install "$root[gui,build]"
        if ($LASTEXITCODE -ne 0) { throw "pip install failed" }
        # same version number as before: force the current source into the venv
        & $Python -m pip install --no-deps --force-reinstall "$root"
        if ($LASTEXITCODE -ne 0) { throw "pip install failed" }
    }

    & $Python -m PyInstaller --noconfirm --clean `
        --distpath "$root\dist" --workpath "$root\build\pyinstaller" `
        "$root\packaging\sprayod_gui.spec"
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed with exit code $LASTEXITCODE" }

    # smoke test: headless self-test in the frozen app (no window, result in selftest.json)
    $out = Join-Path $env:TEMP ("sprayod-selftest-" + [guid]::NewGuid())
    $p = Start-Process -FilePath "$root\dist\sprayod-gui\sprayod-gui.exe" `
        -ArgumentList @("--self-test", "`"$out`"") -Wait -PassThru
    if ($p.ExitCode -ne 0) { throw "self-test failed with exit code $($p.ExitCode), see $out" }
    Get-Content (Join-Path $out "selftest.json")
    $size = (Get-ChildItem "$root\dist\sprayod-gui" -Recurse -File | Measure-Object Length -Sum).Sum
    Write-Host ("Built dist\sprayod-gui\sprayod-gui.exe, bundle size {0:N0} MB" -f ($size / 1MB))
}
finally {
    Pop-Location
}
