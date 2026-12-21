#!/usr/bin/env bash
# llama.cpp Metal baseline on Apple silicon (T012, research M2).
#
# Runs on the Mac itself:  ssh mac 'bash -s' < scripts/baseline/llamacpp-baseline.sh
# Prints one JSON document per model to stdout between BEGIN/END markers, plus a machine record.
#
# Disk-light on purpose: the test Mac runs nearly full, so each model is downloaded, benchmarked
# and deleted before the next one. Only files this script created are ever removed.
set -euo pipefail

BUILD="${LLAMACPP_BUILD:-b13435}"
CACHE="${OIL_CACHE_DIR:-$HOME/omnis-lens-cache}"
RUNS="${OIL_RUNS:-10}"
DEPTHS="${OIL_DEPTHS:-0,512,2048}"
RUN_TIMEOUT_S=1200 # 20 minutes per llama-bench run
MODELS=(
  "unsloth/Qwen3.5-0.8B-GGUF Qwen3.5-0.8B-Q4_K_M.gguf 532517120"
  "unsloth/Qwen3.5-4B-GGUF Qwen3.5-4B-Q4_K_M.gguf 2740937888"
)

# macOS has no coreutils `timeout`; perl's alarm kills the child after the limit.
with_timeout() { perl -e 'alarm shift; exec @ARGV' "$@"; }

mkdir -p "$CACHE/llamacpp/$BUILD" "$CACHE/models"
BIN="$CACHE/llamacpp/$BUILD"
if [ ! -x "$BIN/llama-bench" ] && [ ! -x "$BIN/build/bin/llama-bench" ]; then
  echo "downloading llama.cpp $BUILD for macos-arm64" >&2
  curl -fsSL --max-time 600 -o "$BIN/llama.tar.gz" \
    "https://github.com/ggml-org/llama.cpp/releases/download/$BUILD/llama-$BUILD-bin-macos-arm64.tar.gz"
  tar -xzf "$BIN/llama.tar.gz" -C "$BIN"
  rm -f "$BIN/llama.tar.gz"
fi
BENCH=$(find "$BIN" -name llama-bench -type f | head -1)
[ -n "$BENCH" ] || { echo "llama-bench not found under $BIN" >&2; exit 1; }
xattr -dr com.apple.quarantine "$BIN" 2>/dev/null || true

echo "BEGIN machine"
printf '{"chip":"%s","memory_bytes":%s,"macos":"%s","build":"%s","llama_bench":"%s"}\n' \
  "$(sysctl -n machdep.cpu.brand_string)" "$(sysctl -n hw.memsize)" "$(sw_vers -productVersion)" \
  "$BUILD" "$BENCH"
echo "END machine"

for entry in "${MODELS[@]}"; do
  read -r repo file size <<<"$entry"
  path="$CACHE/models/$file"
  free_kb=$(df -k "$CACHE" | awk 'NR==2 {print $4}')
  need_kb=$(( size / 1024 + 1048576 )) # model plus 1 GB headroom for macOS
  if [ "$free_kb" -lt "$need_kb" ]; then
    echo "BEGIN $file"
    printf '{"not_measured":"only %s MB free on the Mac, %s MB needed"}\n' $((free_kb/1024)) $((need_kb/1024))
    echo "END $file"
    continue
  fi
  echo "downloading $file" >&2
  curl -fsSL --max-time 1800 -o "$path" "https://huggingface.co/$repo/resolve/main/$file"
  got=$(stat -f %z "$path")
  if [ "$got" != "$size" ]; then
    rm -f "$path"
    echo "BEGIN $file"; printf '{"not_measured":"download size %s, expected %s"}\n' "$got" "$size"; echo "END $file"
    continue
  fi
  echo "benchmarking $file" >&2
  echo "BEGIN $file"
  if ! with_timeout "$RUN_TIMEOUT_S" "$BENCH" -m "$path" -ngl 99 -fa on -p 512 -n 128 \
      -d "$DEPTHS" -r "$RUNS" -o json; then
    printf '{"not_measured":"llama-bench failed or exceeded %s s"}\n' "$RUN_TIMEOUT_S"
  fi
  echo "END $file"
  rm -f "$path" # free the disk before the next model
done
