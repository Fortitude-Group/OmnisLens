<#
.SYNOPSIS
  Builds the tokeniser parity fixtures (T021) from llama.cpp's llama-tokenize.

.DESCRIPTION
  1. Fetches llama.cpp release b13435 (llama-b13435-bin-win-cpu-x64.zip) into
     %LOCALAPPDATA%\omnis-lens\cache\llamacpp\b13435\cpu\ if llama-tokenize.exe isn't there.
  2. Finds the GGUFs: Qwen3.5 0.8B from the local Ollama store, Qwen2.5 0.5B Instruct q8_0 from
     D:\omnis-lens-cache\models\ (downloaded from Hugging Face if absent).
  3. Makes a Python venv with gguf-py under -WorkDir, extracts each model's tokeniser metadata
     (tokens, merges, token types, pre, chat template) and runs llama-tokenize on every corpus sample.
  4. Writes crates/omnis-lens-core/tests/fixtures/tokenizer/{qwen35,qwen25}.json (ids per sample)
     and {qwen35,qwen25}-vocab.json (8 MB and 4 MB, committed so the test needs no GGUF reader).

  Each sample is NFC-normalised before it goes to llama-tokenize: llama.cpp doesn't normalise, but
  the Hugging Face tokenizer for these models does (normalizer NFC), and so does ours.

.EXAMPLE
  pwsh scripts/fixtures/make-tokenizer-fixtures.ps1
  cargo test -p omnis-lens-core --test tokenizer_parity
#>
[CmdletBinding()]
param(
    [string]$Qwen35Gguf = '',
    [string]$Qwen25Gguf = '',
    [string]$WorkDir = 'D:\omnis-lens-cache\tokenizer-fixtures',
    [string]$ModelDir = 'D:\omnis-lens-cache\models',
    [string]$LlamaTag = 'b13435'
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$fixtures = Join-Path $repo 'crates\omnis-lens-core\tests\fixtures\tokenizer'
$corpus = Join-Path $fixtures 'corpus.txt'

# --- 1. llama.cpp ---------------------------------------------------------------------------------
$llamaDir = Join-Path $env:LOCALAPPDATA "omnis-lens\cache\llamacpp\$LlamaTag\cpu"
$tokenizeExe = Join-Path $llamaDir 'llama-tokenize.exe'
if (-not (Test-Path $tokenizeExe)) {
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
    $root = Join-Path $HOME '.ollama\models'
    $manifest = Join-Path $root "manifests\registry.ollama.ai\library\$model\$tag"
    if (-not (Test-Path $manifest)) { throw "no Ollama manifest at $manifest (ollama pull ${model}:$tag)" }
    $layer = (Get-Content $manifest -Raw | ConvertFrom-Json).layers |
        Where-Object { $_.mediaType -eq 'application/vnd.ollama.image.model' } | Select-Object -First 1
    $blob = Join-Path $root ('blobs\' + ($layer.digest -replace ':', '-'))
    if (-not (Test-Path $blob)) { throw "Ollama blob missing: $blob" }
    $blob
}
if (-not $Qwen35Gguf) { $Qwen35Gguf = Resolve-OllamaBlob 'qwen3.5' '0.8b' }
if (-not $Qwen25Gguf) {
    $Qwen25Gguf = Join-Path $ModelDir 'qwen2.5-0.5b-instruct-q8_0.gguf'
    if (-not (Test-Path $Qwen25Gguf)) {
        New-Item -ItemType Directory -Force $ModelDir | Out-Null
        $url = 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q8_0.gguf'
        Write-Host "downloading $url"
        Invoke-WebRequest $url -OutFile "$Qwen25Gguf.part"
        Move-Item "$Qwen25Gguf.part" $Qwen25Gguf
    }
}

# --- 3. Python with gguf-py -----------------------------------------------------------------------
New-Item -ItemType Directory -Force $WorkDir | Out-Null
$venv = Join-Path $WorkDir '.venv'
$python = Join-Path $venv 'Scripts\python.exe'
if (-not (Test-Path $python)) {
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        uv venv $venv -q
        uv pip install --python $python gguf -q
    } else {
        python -m venv $venv
        & $python -m pip install -q gguf
    }
}

$script = Join-Path $WorkDir 'make_tokenizer_fixtures.py'
@'
import json, os, re, subprocess, sys, tempfile, unicodedata
from gguf import GGUFReader

ESC = re.compile(r"\\(n|r|t|\\|u\{([0-9a-fA-F]+)\})")

def unescape(line):
    def sub(m):
        if m.group(2):
            return chr(int(m.group(2), 16))
        return {"n": "\n", "r": "\r", "t": "\t", "\\": "\\"}[m.group(1)]
    return ESC.sub(sub, line)

def corpus(path):
    with open(path, encoding="utf-8", newline="") as f:
        lines = f.read().split("\n")
    return [unescape(l.rstrip("\r")) for l in lines if l.rstrip("\r") and not l.startswith("#")]

def field(r, key, default=None):
    f = r.fields.get(key)
    return default if f is None else f.contents()

def extract(gguf_path, out_path):
    r = GGUFReader(gguf_path)
    vocab = {
        "pre": field(r, "tokenizer.ggml.pre"),
        "tokens": field(r, "tokenizer.ggml.tokens"),
        "merges": field(r, "tokenizer.ggml.merges"),
        "token_types": [int(t) for t in field(r, "tokenizer.ggml.token_type")],
        "eos_token_id": field(r, "tokenizer.ggml.eos_token_id"),
        "chat_template": field(r, "tokenizer.chat_template"),
        "size_label": field(r, "general.size_label"),
    }
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(vocab, f, ensure_ascii=False, separators=(",", ":"))
    return vocab["pre"]

def tokenize(exe, gguf_path, text):
    with tempfile.NamedTemporaryFile("wb", delete=False, suffix=".txt") as t:
        t.write(text.encode("utf-8"))
        name = t.name
    try:
        out = subprocess.run(
            [exe, "-m", gguf_path, "-f", name, "--ids", "--no-bos", "--no-parse-special",
             "--no-escape", "--log-disable"],
            capture_output=True, check=True).stdout.decode("utf-8")
    finally:
        os.unlink(name)
    last = [l for l in out.splitlines() if l.startswith("[")][-1]
    return json.loads(last)

def main(exe, corpus_path, fixtures, vocab_dir, tag, models):
    samples = corpus(corpus_path)
    for name, gguf_path in models:
        pre = extract(gguf_path, os.path.join(vocab_dir, f"{name}-vocab.json"))
        rows = [{"text": s, "ids": tokenize(exe, gguf_path, unicodedata.normalize("NFC", s))}
                for s in samples]
        doc = {"model": name, "pre": pre, "llama_cpp": tag, "nfc": True, "samples": rows}
        with open(os.path.join(fixtures, f"{name}.json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump(doc, f, ensure_ascii=False, indent=1)
            f.write("\n")
        print(f"{name}: {len(rows)} samples, pre={pre}")

if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], a[3], a[4], [tuple(m.split("=", 1)) for m in a[5:]])
'@ | Set-Content -Encoding utf8 $script

# --- 4. Fixtures ----------------------------------------------------------------------------------
& $python -I $script $tokenizeExe $corpus $fixtures $fixtures $LlamaTag "qwen35=$Qwen35Gguf" "qwen25=$Qwen25Gguf"
if ($LASTEXITCODE -ne 0) { throw "fixture generation failed ($LASTEXITCODE)" }
Write-Host "fixtures written to $fixtures"
