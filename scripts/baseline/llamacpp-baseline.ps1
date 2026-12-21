<#
.SYNOPSIS  M2: download llama.cpp b13435 (and b12966 Vulkan) and run llama-bench on the baseline models.
.PARAMETER Phase  Download | Run | All
.NOTES
  Cache root: $env:OIL_CACHE_DIR, else D:\omnis-lens-cache (tasks.md says %LOCALAPPDATA%\omnis-lens\cache;
  moved to D: because C: is nearly full on the dev machine).
  Every llama-bench run has a 20 minute timeout. Raw JSON goes to results/baseline/.
#>
param(
  [ValidateSet('Download','Run','All')][string]$Phase = 'All',
  [string]$Build = 'b13435',
  [string]$OldBuild = 'b12966',
  [string[]]$Gpus = @('3080ti','uhd750'),
  # iGPU runs of the 4B models don't finish 10 repetitions inside 20 minutes (measured), so they use fewer.
  [int]$SlowReps = 3
)
$ErrorActionPreference = 'Stop'
$repo = Resolve-Path (Join-Path $PSScriptRoot '..\..')
$cache = if ($env:OIL_CACHE_DIR) { $env:OIL_CACHE_DIR } else { 'D:\omnis-lens-cache' }
$out = Join-Path $repo 'results\baseline'
New-Item -ItemType Directory -Force $out, (Join-Path $cache 'models') | Out-Null
$rel = 'https://github.com/ggml-org/llama.cpp/releases/download'

function Get-File($url, $dest) {
  if (Test-Path $dest) { return }
  New-Item -ItemType Directory -Force (Split-Path $dest) | Out-Null
  & curl.exe -L --fail -C - -o "$dest.part" $url
  if ($LASTEXITCODE -ne 0) { throw "download failed: $url" }
  Move-Item "$dest.part" $dest
}
function Get-Backend($build, $name, [string[]]$assets) {
  $dir = Join-Path $cache "llamacpp\$build\$name"
  if (Test-Path (Join-Path $dir 'llama-bench.exe')) { return }
  foreach ($a in $assets) {
    $zip = Join-Path $cache "llamacpp\$build\$a"
    Get-File "$rel/$build/$a" $zip
    Expand-Archive $zip $dir -Force
  }
}
function Download-All {
  Get-Backend $Build 'cuda'   @("llama-$Build-bin-win-cuda-12.4-x64.zip", 'cudart-llama-bin-win-cuda-12.4-x64.zip')
  Get-Backend $Build 'vulkan' @("llama-$Build-bin-win-vulkan-x64.zip")
  Get-Backend $Build 'sycl'   @("llama-$Build-bin-win-sycl-x64.zip")
  Get-Backend $OldBuild 'vulkan' @("llama-$OldBuild-bin-win-vulkan-x64.zip")
  Get-File 'https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf' (Join-Path $cache 'models\Qwen3.5-4B-Q4_K_M.gguf')
  $sz = (Get-Item (Join-Path $cache 'models\Qwen3.5-4B-Q4_K_M.gguf')).Length
  if ($sz -ne 2740937888) { throw "Qwen3.5-4B-Q4_K_M.gguf is $sz bytes, expected 2740937888" }
}
function Ollama-Blob($tag) {
  $m = Join-Path $HOME ".ollama\models\manifests\registry.ollama.ai\library\qwen3.5\$tag"
  $l = (Get-Content $m -Raw | ConvertFrom-Json).layers | Where-Object mediaType -eq 'application/vnd.ollama.image.model'
  Join-Path $HOME (".ollama\models\blobs\" + $l.digest.Replace(':','-'))
}
function Invoke-Bench($build, $backend, $gpuTag, $dev, $modelTag, $model) {
  $reps = if ($gpuTag -eq 'uhd750' -and $modelTag -ne 'ollama-0.8b') { $SlowReps } else { 10 }
  $exe = Join-Path $cache "llamacpp\$build\$backend\llama-bench.exe"
  if (-not (Test-Path $exe)) { return }
  $name = "llamacpp-$gpuTag-$backend-$build-$modelTag.json"
  $json = Join-Path $out $name
  $args = @('-m', $model, '-dev', $dev, '-ngl', '99', '-fa', '1', '-p', '512', '-n', '128', '-d', '0,512,2048', '-r', "$reps", '-o', 'json')
  $p = Start-Process $exe -ArgumentList $args -NoNewWindow -PassThru -RedirectStandardOutput $json -RedirectStandardError "$json.err"
  if (-not $p.WaitForExit(20 * 60 * 1000)) { Stop-Process -Id $p.Id -Force; Start-Sleep 2; "TIMEOUT 20min (-r $reps)" | Set-Content "$json.timeout" -ErrorAction SilentlyContinue }
  "{0}: exit {1}  ({2})" -f $name, $p.ExitCode, "$exe $($args -join ' ')"
}
if ($Phase -in 'Download','All') { Download-All }
if ($Phase -in 'Run','All') {
  $models = @{ 'ollama-0.8b' = (Ollama-Blob '0.8b'); 'ollama-4b' = (Ollama-Blob '4b'); 'unsloth-4b-q4km' = (Join-Path $cache 'models\Qwen3.5-4B-Q4_K_M.gguf') }
  # device names come from `llama-bench --list-devices` (see m2-llamacpp.md); edit here if they differ.
  $plan = @(
    @($Build,'cuda','3080ti','CUDA0'), @($Build,'vulkan','3080ti','Vulkan0'), @($OldBuild,'vulkan','3080ti','Vulkan0'),
    @($Build,'vulkan','uhd750','Vulkan1'), @($Build,'sycl','uhd750','SYCL0')
  ) | Where-Object { $Gpus -contains $_[2] }
  foreach ($p in $plan) { foreach ($k in $models.Keys) { Invoke-Bench $p[0] $p[1] $p[2] $p[3] $k $models[$k] } }
}
