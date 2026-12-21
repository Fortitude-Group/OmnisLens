<#
.SYNOPSIS
  Builds the CPU reference parity fixtures (T037) from llama.cpp's llama-server.

.DESCRIPTION
  1. Fetches llama.cpp release b13435 (llama-b13435-bin-win-cpu-x64.zip) into
     %LOCALAPPDATA%\omnis-lens\cache\llamacpp\b13435\cpu\ if llama-server.exe isn't there.
  2. Finds the GGUFs: Qwen3.5 0.8B from the local Ollama store, Qwen2.5 0.5B Instruct q8_0 from
     D:\omnis-lens-cache\models\.
  3. For each model starts llama-server on a random loopback port, CPU only, one slot, f32 KV
     cache and flash attention off (the least lossy CPU path). For each
     prompt (raw text, no chat template) it asks /tokenize for the prompt ids, then /completion
     with those ids, temperature 0, 16 tokens and n_probs 5, so the fixture holds the exact greedy
     ids and the top-5 log-probabilities at every step. The server is stopped in a finally block.
  4. Writes crates/omnis-lens-core/tests/fixtures/reference/{qwen35-0.8b,qwen25-0.5b}.json.
  5. Requantises both models to F32 with llama-quantize (into -F32Dir, made once) and repeats 3-4
     into {qwen35-0.8b,qwen25-0.5b}-f32.json. Those weights are exactly the values the reference
     dequantises, and llama.cpp's CPU matmul on F32 weights keeps the activations in f32 (on Q8_0
     weights it rounds them to Q8_0 first), so the -f32 fixtures are the exact-arithmetic target.

.EXAMPLE
  pwsh scripts/fixtures/make-reference-fixtures.ps1
  cargo test --release -p omnis-lens-core --features reference --test reference_parity -- --ignored
#>
[CmdletBinding()]
param(
    [string]$Qwen35Gguf = '',
    [string]$Qwen25Gguf = 'D:\omnis-lens-cache\models\qwen2.5-0.5b-instruct-q8_0.gguf',
    [string]$F32Dir = 'D:\omnis-lens-cache\ref-f32',
    [string]$LlamaTag = 'b13435',
    [int]$NPredict = 16
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$fixtures = Join-Path $repo 'crates\omnis-lens-core\tests\fixtures\reference'
New-Item -ItemType Directory -Force $fixtures | Out-Null

$prompts = @(
    'The capital of France is',
    'def fibonacci(n):',
    '1, 2, 3, 4,'
)

# --- 1. llama.cpp ---------------------------------------------------------------------------------
$llamaDir = Join-Path $env:LOCALAPPDATA "omnis-lens\cache\llamacpp\$LlamaTag\cpu"
$serverExe = Join-Path $llamaDir 'llama-server.exe'
if (-not (Test-Path $serverExe)) {
    $asset = "llama-$LlamaTag-bin-win-cpu-x64.zip"
    $release = Invoke-RestMethod "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/$LlamaTag"
    $match = $release.assets | Where-Object { $_.name -eq $asset }
    if (-not $match) { throw "release $LlamaTag has no asset named $asset" }
    New-Item -ItemType Directory -Force $llamaDir | Out-Null
    $zip = Join-Path $llamaDir $asset
    Write-Host "downloading $($match.browser_download_url)"
    Invoke-WebRequest $match.browser_download_url -OutFile $zip
    Expand-Archive $zip -DestinationPath $llamaDir -Force
    Remove-Item $zip
}

# --- 2. GGUFs -------------------------------------------------------------------------------------
function Resolve-OllamaBlob([string]$model, [string]$tag) {
    $root = if ($env:OLLAMA_MODELS) { $env:OLLAMA_MODELS } else { Join-Path $HOME '.ollama\models' }
    $manifest = Join-Path $root "manifests\registry.ollama.ai\library\$model\$tag"
    if (-not (Test-Path $manifest)) { throw "no Ollama manifest at $manifest (ollama pull ${model}:$tag)" }
    $layer = (Get-Content $manifest -Raw | ConvertFrom-Json).layers |
        Where-Object { $_.mediaType -eq 'application/vnd.ollama.image.model' } | Select-Object -First 1
    $blob = Join-Path $root ('blobs\' + ($layer.digest -replace ':', '-'))
    if (-not (Test-Path $blob)) { throw "Ollama blob missing: $blob" }
    $blob
}
if (-not $Qwen35Gguf) { $Qwen35Gguf = Resolve-OllamaBlob 'qwen3.5' '0.8b' }
if (-not (Test-Path $Qwen25Gguf)) { throw "Qwen2.5 GGUF not found at $Qwen25Gguf" }

# --- 3. llama-server runs ---------------------------------------------------------------------------
function Invoke-Json([string]$url, $body) {
    $json = $body | ConvertTo-Json -Depth 10 -Compress
    Invoke-RestMethod -Method Post -Uri $url -Body ([Text.Encoding]::UTF8.GetBytes($json)) `
        -ContentType 'application/json; charset=utf-8' -TimeoutSec 600
}

function New-Fixture([string]$name, [string]$gguf, [string]$source) {
    $port = Get-Random -Minimum 20000 -Maximum 60000
    $log = Join-Path ([IO.Path]::GetTempPath()) "omnis-lens-ref-$name-$port.log"
    Write-Host "$name : llama-server on 127.0.0.1:$port ($gguf)"
    $proc = Start-Process -FilePath $serverExe -PassThru -WindowStyle Hidden `
        -RedirectStandardError $log -RedirectStandardOutput "$log.out" -ArgumentList @(
            '-m', "`"$gguf`"", '--host', '127.0.0.1', '--port', "$port",
            '-ngl', '0', '-c', '512', '-np', '1', '-t', '8', '--no-warmup',
            '-ctk', 'f32', '-ctv', 'f32', '-fa', 'off'
        )
    try {
        $base = "http://127.0.0.1:$port"
        $deadline = (Get-Date).AddMinutes(3)
        while ($true) {
            if ($proc.HasExited) { throw "llama-server exited early, see $log" }
            try {
                $h = Invoke-RestMethod "$base/health" -TimeoutSec 5
                if ($h.status -eq 'ok') { break }
            } catch { }
            if ((Get-Date) -gt $deadline) { throw "llama-server did not come up, see $log" }
            Start-Sleep -Milliseconds 500
        }
        $cases = foreach ($p in $prompts) {
            $tok = Invoke-Json "$base/tokenize" @{ content = $p; add_special = $true }
            $ids = @($tok.tokens | ForEach-Object { [int]$_ })
            $r = Invoke-Json "$base/completion" @{
                prompt = $ids; n_predict = $NPredict; temperature = 0; top_k = 1; n_probs = 5
                cache_prompt = $false; return_tokens = $true; post_sampling_probs = $false
                samplers = @('top_k'); seed = 1
            }
            $steps = foreach ($s in $r.completion_probabilities) {
                [ordered]@{
                    id = [int]$s.id
                    logprob = [double]$s.logprob
                    top = @($s.top_logprobs | ForEach-Object { [ordered]@{ id = [int]$_.id; logprob = [double]$_.logprob } })
                }
            }
            $gen = @($r.tokens | ForEach-Object { [int]$_ })
            Write-Host ("  {0,-28} prompt {1} -> {2}" -f $p, ($ids -join ','), ($gen -join ','))
            [ordered]@{ prompt = $p; prompt_ids = $ids; generated_ids = $gen; content = $r.content; steps = @($steps) }
        }
        $out = [ordered]@{
            model = $source
            llama_cpp = $LlamaTag
            n_predict = $NPredict
            note = 'llama-server, CPU (-ngl 0), f32 KV cache, flash attention off, raw prompt, temperature 0 / top_k 1, n_probs 5 (pre-sampling log-probs)'
            cases = @($cases)
        }
        $path = Join-Path $fixtures "$name.json"
        [IO.File]::WriteAllText($path, ($out | ConvertTo-Json -Depth 10), (New-Object Text.UTF8Encoding $false))
        Write-Host "wrote $path"
    } finally {
        if (-not $proc.HasExited) { Stop-Process -Id $proc.Id -Force }
        $proc.WaitForExit()
    }
}

New-Fixture 'qwen35-0.8b' $Qwen35Gguf 'ollama qwen3.5:0.8b'
New-Fixture 'qwen25-0.5b' $Qwen25Gguf 'qwen2.5-0.5b-instruct-q8_0.gguf'

# --- 5. the same weights as F32 ---------------------------------------------------------------------
$quantizeExe = Join-Path $llamaDir 'llama-quantize.exe'
New-Item -ItemType Directory -Force $F32Dir | Out-Null
function Get-F32Copy([string]$src, [string]$name) {
    $dst = Join-Path $F32Dir "$name-f32.gguf"
    if (-not (Test-Path $dst)) {
        & $quantizeExe --allow-requantize $src $dst F32 8
        if ($LASTEXITCODE -ne 0) { throw "llama-quantize failed for $src" }
    }
    $dst
}
New-Fixture 'qwen35-0.8b-f32' (Get-F32Copy $Qwen35Gguf 'qwen3.5-0.8b') 'ollama qwen3.5:0.8b requantised to F32'
New-Fixture 'qwen25-0.5b-f32' (Get-F32Copy $Qwen25Gguf 'qwen2.5-0.5b') 'qwen2.5-0.5b-instruct-q8_0.gguf requantised to F32'
