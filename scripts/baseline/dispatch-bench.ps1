<# M1 in one command: builds dispatch_bench (release) and runs it on the 3080 Ti (Vulkan, DX12) and the UHD 750 (Vulkan).
   Writes results/raw/m1-<gpu>-<backend>.{json,txt}. Run on an idle machine; close other GPU work first. #>
$ErrorActionPreference = 'Stop'
$repo = Resolve-Path (Join-Path $PSScriptRoot '..\..')
Push-Location $repo
try {
  cargo build --release -p omnis-lens-bench --example dispatch_bench
  New-Item -ItemType Directory -Force results\raw | Out-Null
  foreach ($c in @(@('RTX','vulkan','3080ti-vulkan'), @('RTX','dx12','3080ti-dx12'), @('UHD','vulkan','uhd750-vulkan'))) {
    & target\release\examples\dispatch_bench.exe --gpu $c[0] --backend $c[1] --out "results\raw\m1-$($c[2]).json" | Tee-Object "results\raw\m1-$($c[2]).txt"
  }
} finally { Pop-Location }
