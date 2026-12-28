[CmdletBinding()]
param([switch]$Verify, [switch]$LocalToolchain, [switch]$Smoke)

$ErrorActionPreference = 'Stop'
$original = @{}
foreach ($key in 'PATH','CARGO_HOME','RUSTUP_HOME') {
    $original[$key] = [Environment]::GetEnvironmentVariable($key)
}
function Run-Cargo {
    & cargo @args
    if ($LASTEXITCODE -ne 0) { throw "cargo $args exited $LASTEXITCODE" }
}
Push-Location $PSScriptRoot
try {
    if ($LocalToolchain) {
        $dev = Join-Path $env:LOCALAPPDATA SkydiveBuild
        $env:RUSTUP_HOME = Join-Path $dev rustup
        $env:CARGO_HOME = Join-Path $dev cargo
        $env:Path = "$dev\cargo\bin;$dev\mingw64\bin;$env:Path"
    }
    if ($Verify) {
        Run-Cargo fmt --check
        Run-Cargo clippy --locked --all-targets '--' -D warnings
        Run-Cargo test --locked
    }
    Run-Cargo build --locked --release --bins
    $target = (cargo metadata --no-deps --format-version 1 | ConvertFrom-Json).target_directory
    $dist = Join-Path $PSScriptRoot dist
    New-Item -ItemType Directory -Force $dist | Out-Null
    foreach ($file in 'SkydiveNeo.exe','skydiveneo-cli.exe') {
        Copy-Item -LiteralPath "$target\release\$file" -Destination $dist -Force
    }
    if ($Smoke) {
        $gui = Start-Process -FilePath "$dist\SkydiveNeo.exe" -ArgumentList '--smoke' -WindowStyle Hidden -PassThru
        if (-not $gui.WaitForExit(15000) -or $gui.ExitCode -ne 0) { throw 'GUI smoke test failed' }
        Write-Host 'GUI smoke test passed'
    }
    Get-ChildItem $dist -Filter '*.exe' | Select-Object FullName,Length
} finally {
    Pop-Location
    foreach ($key in $original.Keys) { [Environment]::SetEnvironmentVariable($key,$original[$key]) }
}
