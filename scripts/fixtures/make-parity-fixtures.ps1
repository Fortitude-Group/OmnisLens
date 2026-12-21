<#
.SYNOPSIS
  Builds the golden parity fixtures (T042) from llama.cpp's llama-server: 64 greedy token ids for
  each of the 20 prompts in bench/prompts/parity.jsonl, for Qwen3.5 0.8B, Qwen3.5 4B and Qwen2.5 0.5B.

.DESCRIPTION
  The prompts are RAW text: no chat template is applied, so the fixture does not depend on a
  template implementation. Prompt ids come from the server's own /tokenize (add_special true), and
  generation is /completion on those ids at temperature 0, top_k 1, 64 tokens. The server runs the
  CPU build of llama.cpp b13435, CPU only (-ngl 0), one slot, f32 KV cache, flash attention off,
  so it does not compete with the GPU and takes the least lossy path. Generation stops at EOS if the
  model emits one before 64 tokens; stop_type says which happened.

  Each fixture file carries its metadata: build, backend, server flags, model file and sha256,
  prompt template ("none"), the prompt file's sha256, and when it was made.

  Models: the Ollama blobs for qwen3.5:0.8b and qwen3.5:4b (resolved from the manifest, as
  scripts/baseline/llamacpp-baseline.ps1 does) and qwen2.5-0.5b-instruct-q8_0.gguf from the cache.
  The CPU build is looked for in $env:OIL_CACHE_DIR, then %LOCALAPPDATA%\omnis-lens\cache, then
  D:\omnis-lens-cache, as llamacpp\<build>\cpu\; if none has it, the release asset is downloaded.

.EXAMPLE
  pwsh scripts/fixtures/make-parity-fixtures.ps1
#>
[CmdletBinding()]
param(
    [string]$LlamaTag = 'b13435',
    [string]$Qwen25Gguf = 'D:\omnis-lens-cache\models\qwen2.5-0.5b-instruct-q8_0.gguf',
    [int]$NPredict = 64,
    [int]$Threads = 6,
    [int]$ModelTimeoutMinutes = 40,
    [string[]]$Only = @()
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$fixtures = Join-Path $repo 'crates\omnis-lens-core\tests\fixtures\parity'
$promptFile = Join-Path $repo 'bench\prompts\parity.jsonl'
New-Item -ItemType Directory -Force $fixtures | Out-Null
$prompts = @(Get-Content $promptFile -Encoding UTF8 | Where-Object { $_.Trim() } | ForEach-Object { $_ | ConvertFrom-Json })
if ($prompts.Count -ne 20) { throw "expected 20 prompts in $promptFile, found $($prompts.Count)" }
$promptSha = (Get-FileHash $promptFile -Algorithm SHA256).Hash.ToLower()

# --- llama.cpp CPU build ----------------------------------------------------------------------------
$roots = @($env:OIL_CACHE_DIR, (Join-Path $env:LOCALAPPDATA 'omnis-lens\cache'), 'D:\omnis-lens-cache') | Where-Object { $_ }
$serverExe = $null
foreach ($r in $roots) {
    $c = Join-Path $r "llamacpp\$LlamaTag\cpu\llama-server.exe"
    if (Test-Path $c) { $serverExe = $c; break }
}
if (-not $serverExe) {
    $llamaDir = Join-Path $roots[0] "llamacpp\$LlamaTag\cpu"
    $asset = "llama-$LlamaTag-bin-win-cpu-x64.zip"
    $release = Invoke-RestMethod "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/$LlamaTag" -TimeoutSec 60
    $match = $release.assets | Where-Object { $_.name -eq $asset }
    if (-not $match) { throw "release $LlamaTag has no asset named $asset" }
    New-Item -ItemType Directory -Force $llamaDir | Out-Null
    $zip = Join-Path $llamaDir $asset
    Invoke-WebRequest $match.browser_download_url -OutFile $zip -TimeoutSec 1800
    $want = ($match.digest -replace '^sha256:', '').ToLower()
    $got = (Get-FileHash $zip -Algorithm SHA256).Hash.ToLower()
    if ($want -and $got -ne $want) { Remove-Item $zip; throw "$asset sha256 $got, expected $want" }
    Expand-Archive $zip -DestinationPath $llamaDir -Force
    Remove-Item $zip
    $serverExe = Join-Path $llamaDir 'llama-server.exe'
}
$versionLine = (& $serverExe --version 2>&1 | Where-Object { "$_" -match '^version:' } | Select-Object -First 1)
if ("$versionLine" -notmatch ('build ' + $LlamaTag.TrimStart('b'))) { throw "$serverExe is not $LlamaTag ($versionLine)" }
Write-Host "llama-server: $serverExe  [$versionLine]"

# --- GGUFs ------------------------------------------------------------------------------------------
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
$models = @(
    @{ name = 'qwen35-0.8b'; source = 'ollama qwen3.5:0.8b'; gguf = { Resolve-OllamaBlob 'qwen3.5' '0.8b' } },
    @{ name = 'qwen35-4b'; source = 'ollama qwen3.5:4b'; gguf = { Resolve-OllamaBlob 'qwen3.5' '4b' } },
    @{ name = 'qwen25-0.5b'; source = 'qwen2.5-0.5b-instruct-q8_0.gguf'; gguf = { if (-not (Test-Path $Qwen25Gguf)) { throw "not found: $Qwen25Gguf" }; $Qwen25Gguf } }
)
$Only = @($Only | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
if ($Only.Count) { $models = @($models | Where-Object { $Only -contains $_.name }) }

function Invoke-Json([string]$url, $body) {
    $json = $body | ConvertTo-Json -Depth 10 -Compress
    Invoke-RestMethod -Method Post -Uri $url -Body ([Text.Encoding]::UTF8.GetBytes($json)) `
        -ContentType 'application/json; charset=utf-8' -TimeoutSec 900
}

function New-Fixture($m) {
    $gguf = & $m.gguf
    $sha = (Get-FileHash $gguf -Algorithm SHA256).Hash.ToLower()
    $bytes = (Get-Item $gguf).Length
    $port = Get-Random -Minimum 20000 -Maximum 60000
    $log = Join-Path ([IO.Path]::GetTempPath()) "omnis-lens-parity-$($m.name)-$port.log"
    $flags = @('-ngl', '0', '-c', '1024', '-np', '1', '-t', "$Threads", '--no-warmup', '-ctk', 'f32', '-ctv', 'f32', '-fa', 'off')
    Write-Host "$($m.name): llama-server on 127.0.0.1:$port ($gguf, sha256 $sha)"
    $proc = Start-Process -FilePath $serverExe -PassThru -WindowStyle Hidden `
        -RedirectStandardError $log -RedirectStandardOutput "$log.out" `
        -ArgumentList (@('-m', "`"$gguf`"", '--host', '127.0.0.1', '--port', "$port") + $flags)
    $deadline = (Get-Date).AddMinutes($ModelTimeoutMinutes)
    try {
        $base = "http://127.0.0.1:$port"
        $up = (Get-Date).AddMinutes(5)
        while ($true) {
            if ($proc.HasExited) { throw "llama-server exited early, see $log" }
            try { if ((Invoke-RestMethod "$base/health" -TimeoutSec 5).status -eq 'ok') { break } } catch { }
            if ((Get-Date) -gt $up) { throw "llama-server did not come up in 5 minutes, see $log" }
            Start-Sleep -Milliseconds 500
        }
        $cases = foreach ($p in $prompts) {
            if ((Get-Date) -gt $deadline) { throw "$($m.name) exceeded $ModelTimeoutMinutes minutes" }
            $tok = Invoke-Json "$base/tokenize" @{ content = $p.text; add_special = $true }
            $ids = @($tok.tokens | ForEach-Object { [int]$_ })
            $r = Invoke-Json "$base/completion" @{
                prompt = $ids; n_predict = $NPredict; temperature = 0; top_k = 1
                cache_prompt = $false; return_tokens = $true; samplers = @('top_k'); seed = 1
            }
            $gen = @($r.tokens | ForEach-Object { [int]$_ })
            Write-Host ("  {0} {1,-12} prompt {2,3} ids -> {3,2} ids ({4})" -f $p.id, $p.category, $ids.Count, $gen.Count, $r.stop_type)
            [ordered]@{
                id = $p.id; category = $p.category; prompt = $p.text
                prompt_ids = $ids; generated_ids = $gen; stop_type = "$($r.stop_type)"
            }
        }
        $out = [ordered]@{
            metadata = [ordered]@{
                llama_cpp_build = $LlamaTag
                llama_cpp_version = "$versionLine"
                backend = 'cpu (llama-server, -ngl 0)'
                server_flags = ($flags -join ' ')
                sampling = 'temperature 0, top_k 1, seed 1, cache_prompt false'
                prompt_template = 'none: raw text, ids from /tokenize with add_special true'
                n_predict = $NPredict
                model = $m.source
                model_file = (Split-Path $gguf -Leaf)
                model_sha256 = $sha
                model_bytes = $bytes
                prompts_file = 'bench/prompts/parity.jsonl'
                prompts_sha256 = $promptSha
                generated_by = 'scripts/fixtures/make-parity-fixtures.ps1'
                generated_at = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
            }
            cases = @($cases)
        }
        $path = Join-Path $fixtures "$($m.name).json"
        [IO.File]::WriteAllText($path, ($out | ConvertTo-Json -Depth 10), (New-Object Text.UTF8Encoding $false))
        Write-Host "wrote $path"
    } finally {
        if (-not $proc.HasExited) { Stop-Process -Id $proc.Id -Force }
        $proc.WaitForExit()
    }
}

foreach ($m in $models) { New-Fixture $m }
