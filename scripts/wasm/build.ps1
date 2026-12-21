<#
.SYNOPSIS
  Builds the OmnisLens core for the browser and writes the wasm-bindgen package the demo loads.

.DESCRIPTION
  cargo rustc (wasm32-unknown-unknown, feature wasm, as a cdylib), then wasm-bindgen --target web into
  target/wasm-pkg/ (git-ignored, outside eslint's reach; app/engine/lens.ts imports it). The wasm-bindgen CLI must match the crate pinned in Cargo.toml
  (0.2.130); without it: cargo install wasm-bindgen-cli --version 0.2.130 --locked

.PARAMETER Profile
  release (default, what the demo should ship) or dev (faster to build, much slower to run).
#>
param(
    [ValidateSet('release', 'dev')]
    [string]$Profile = 'release'
)

$ErrorActionPreference = 'Stop'
$root = Resolve-Path (Join-Path $PSScriptRoot '..\..')
$want = '0.2.130'

$cli = Get-Command wasm-bindgen -ErrorAction SilentlyContinue
if (-not $cli) {
    throw "wasm-bindgen CLI not found. Install it: cargo install wasm-bindgen-cli --version $want --locked"
}
$have = (& wasm-bindgen --version) -replace '^wasm-bindgen\s+', ''
if ($have.Trim() -ne $want) {
    throw "wasm-bindgen CLI is $have but the crate is pinned to $want. Run: cargo install wasm-bindgen-cli --version $want --locked --force"
}

Push-Location $root
try {
    # cargo rustc with --crate-type cdylib, so the crate manifest needn't declare a cdylib that
    # every native build would then link too.
    $cargoArgs = @('rustc', '-p', 'omnis-lens-core', '--lib', '--crate-type', 'cdylib',
        '--target', 'wasm32-unknown-unknown', '--features', 'wasm')
    if ($Profile -eq 'release') { $cargoArgs += '--release' }
    & cargo @cargoArgs
    if ($LASTEXITCODE -ne 0) { throw "cargo rustc failed ($LASTEXITCODE)" }

    $dir = if ($Profile -eq 'release') { 'release' } else { 'debug' }
    $wasm = Join-Path $root "target\wasm32-unknown-unknown\$dir\omnis_lens_core.wasm"
    $out = Join-Path $root 'target\wasm-pkg'
    & wasm-bindgen $wasm --target web --out-dir $out --out-name omnis_lens_core
    if ($LASTEXITCODE -ne 0) { throw "wasm-bindgen failed ($LASTEXITCODE)" }

    $size = (Get-Item (Join-Path $out 'omnis_lens_core_bg.wasm')).Length / 1MB
    Write-Host ("target/wasm-pkg ready ({0:N1} MB wasm, {1})" -f $size, $Profile)
}
finally {
    Pop-Location
}
