#!/usr/bin/env bash
# run_m1_all.sh: Single-shot end-to-end M1 build, calibration, .inkpack v1 repack,
# SHRT SVD fit, and full prefill / decode / golden pqual / vbench / DSpark verification.
set -euo pipefail

export PATH="/opt/homebrew/bin:$PATH"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

LLAMA="${LLAMA_DIR:-$HOME/inference-hillclimb/src/llama.cpp}"
MODELS="$HOME/inference-hillclimb/inkling-2-mini/models"
MODEL="$MODELS/Mainline_Support/Inkling-2-Mini-UD-IQ1_S.gguf"
DSPARK="$MODELS/Mainline_Support/dspark-Inkling-2-Mini-Q8_0.gguf"
GOLDEN="$ROOT/golden/logits_heldout.bin"
PACK="$MODELS/inkling-v1-1400.inkpack"
SHRT="$MODELS/shrt_wsvd.bin"
WORK="/tmp/inkpack_m1_run"
mkdir -p "$WORK"

# Clean non-heldout calibration corpus (100% separate from golden/heldout.txt & logits_heldout.bin!)
CAL_FILES=(
  "$ROOT/README.md"
  "$ROOT/PLAN.md"
  "$HOME/inference-hillclimb/inkling-2-mini/THEORY.md"
  "$LLAMA/README.md"
  "$LLAMA/src/llama-graph.cpp"
)
# Add any reports/*.md if present
for rf in "$ROOT"/reports/*.md; do
  [ -f "$rf" ] && CAL_FILES+=("$rf")
done

echo "=================================================================="
echo "STAGE 0: Disk Check, Build All 4 Targets, & DSpark Tap Audit"
echo "=================================================================="
df -h "$HOME" /tmp
cmake -B build -DLLAMA_DIR="$LLAMA"
cmake --build build -j4 --target ink-check ink-repack ink-tok ink-spec-fit

echo "--- inkling model DSpark tap audit ---"
ls "$LLAMA/src/models/"*ink* 2>/dev/null || true
for mf in "$LLAMA/src/models/"*ink*; do
  [ -f "$mf" ] && grep -n -C 4 "extract\|output_layer\|target_layer\|dflash\|cb(" "$mf" | head -n 45 || true
done

echo "=================================================================="
echo "STAGE 1: Calibration (calib_2048.bin), Inspect, & .inkpack v1 Pack"
echo "=================================================================="
CALIB="$WORK/calib_2048.bin"
if [ "${SKIP_CALIB:-0}" != "1" ] || [ ! -f "$CALIB" ]; then
  ./build/ink-repack calib "$MODEL" "$CALIB" --max-tokens 2048 --ctx 512 --ub 256 "${CAL_FILES[@]}"
fi
./build/ink-repack inspect "$CALIB" --budget-experts 1400 --min-ne 40 --pre-boost 1.25 --coda-boost 1.25

if [ "${SKIP_PACK:-0}" != "1" ] || [ ! -f "$PACK" ]; then
  ./build/ink-repack pack "$MODEL" "$CALIB" "$PACK" \
    --budget-experts 1400 --min-ne 40 --pre-boost 1.25 --coda-boost 1.25 \
    --gu-dtype q2l128 --dn-dtype q2l64 --awq-alpha auto --awq-lm 0 \
    --attn-dtype q4_k --core-attn-dtype q4_k --router-dtype q8_0 --lm-dtype q3_k --threads 4
fi
ls -lh "$PACK"
df -h "$HOME" /tmp

echo "=================================================================="
echo "STAGE 2: Tokenize, cal_dump (48-visit audit), & ink-spec-fit (SHRT)"
echo "=================================================================="
./build/ink-tok "$MODEL" "$WORK/cal_toks_2048.bin" 2048 "${CAL_FILES[@]}"
./build/ink-tok "$MODEL" "$WORK/bench_1280.bin"    1280 "${CAL_FILES[@]}"

if [ "${SKIP_SHRT_FIT:-0}" != "1" ] || [ ! -f "$SHRT" ]; then
  INK_CACHE_MIB=3584 INK_UB=256 INK_CTX=2048 INK_CAL_N=2048 \
    ./build/ink-check cal_dump "$MODEL" "$WORK/cal_toks_2048.bin" "$WORK/cal_states.bin"
  ./build/ink-spec-fit "$MODEL" "$WORK/cal_states.bin" "$WORK"
  rm -f "$WORK/cal_states.bin"
  if [ -f "$WORK/shrt_wsvd.bin" ]; then
    cp -f "$WORK/shrt_wsvd.bin" "$SHRT"
  elif [ -f "$WORK/shrt_pca.bin" ]; then
    cp -f "$WORK/shrt_pca.bin" "$SHRT"
  fi
fi
ls -lh "$SHRT"

echo "=================================================================="
echo "STAGE 3A: .inkpack Microkernel Selftest (Q2L64/Q2L128 + NEON + SHRT)"
echo "=================================================================="
INK_CTX=2048 INK_UB=1280 INK_SHRT_PATH="$SHRT" INK_SHRT_K=2048 \
  ./build/ink-check selftest "$PACK" "$GOLDEN"

echo "=================================================================="
echo "STAGE 3B: Golden pqual on .inkpack (vs unmodified logits_heldout.bin)"
echo "=================================================================="
echo "--- (1) .inkpack full Q3_K LM-head (SHRT off) ---"
INK_CTX=2048 INK_UB=256 INK_SHRT=0 \
  ./build/ink-check pqual "$PACK" "$GOLDEN"

echo "--- (2) .inkpack + SHRT K=2048 (GPU-only MoE) ---"
INK_CTX=2048 INK_UB=256 INK_SHRT_PATH="$SHRT" INK_SHRT_K=2048 \
  ./build/ink-check pqual "$PACK" "$GOLDEN"

echo "--- (3) .inkpack + SHRT K=2048 + CPU_EXPERTS=2 (4-P-core hybrid) ---"
INK_CTX=2048 INK_UB=256 INK_SHRT_PATH="$SHRT" INK_SHRT_K=2048 INK_CPU_EXPERTS=2 \
  ./build/ink-check pqual "$PACK" "$GOLDEN"

echo "--- (4) .inkpack + SHRT K=2048 + TOP_P=0.90 MIN_K=4 ---"
INK_CTX=2048 INK_UB=256 INK_SHRT_PATH="$SHRT" INK_SHRT_K=2048 INK_TOP_P=0.90 INK_MIN_K=4 \
  ./build/ink-check pqual "$PACK" "$GOLDEN"

echo "=================================================================="
echo "STAGE 3C: 1280-tok Prefill & 447-tok Decode Bench (+ INK_PROF=1)"
echo "=================================================================="
echo "--- Wall benchmark: 1280-tok prefill + 447-tok decode (SHRT K=2048, CPU_EXPERTS=2) ---"
INK_CTX=2048 INK_UB=1280 INK_DECODE=447 INK_SHRT_PATH="$SHRT" INK_SHRT_K=2048 INK_CPU_EXPERTS=2 \
  ./build/ink-check bench "$PACK" "$WORK/bench_1280.bin"

echo "--- Wall benchmark: 1280-tok prefill + 447-tok decode (SHRT K=2048, GPU-only) ---"
INK_CTX=2048 INK_UB=1280 INK_DECODE=447 INK_SHRT_PATH="$SHRT" INK_SHRT_K=2048 INK_CPU_EXPERTS=0 \
  ./build/ink-check bench "$PACK" "$WORK/bench_1280.bin"

echo "--- INK_PROF=1 breakdown: 1280-tok prefill + 32-tok decode ---"
INK_PROF=1 INK_CTX=2048 INK_UB=1280 INK_DECODE=32 INK_SHRT_PATH="$SHRT" INK_SHRT_K=2048 \
  ./build/ink-check bench "$PACK" "$WORK/bench_1280.bin"

echo "=================================================================="
echo "STAGE 3D: Batched Verify Scaling (vbench T=1..8) on .inkpack + SHRT"
echo "=================================================================="
INK_CTX=2048 INK_UB=256 INK_SHRT_PATH="$SHRT" INK_SHRT_K=2048 \
  ./build/ink-check vbench "$PACK" "$GOLDEN"

echo "=================================================================="
echo "STAGE 3E: 100%-Lossless DSpark + Suffix Speculative Decode on .inkpack"
echo "=================================================================="
if [ -f "$DSPARK" ]; then
  echo "--- (1) 100%-lossless proof (32 tok, INK_SPEC_VERIFY=1, K=4) ---"
  INK_CTX=2048 INK_UB=256 INK_DECODE=32 INK_DRAFT_K=4 INK_SPEC_VERIFY=1 \
    INK_SHRT_PATH="$SHRT" INK_SHRT_K=2048 INK_DSPARK_MODEL="$DSPARK" \
    ./build/ink-check spec "$PACK" "$GOLDEN"

  echo "--- (2) Combined Suffix + DSpark throughput (256 tok, K=5) ---"
  INK_CTX=2048 INK_UB=256 INK_DECODE=256 INK_DRAFT_K=5 \
    INK_SHRT_PATH="$SHRT" INK_SHRT_K=2048 INK_DSPARK_MODEL="$DSPARK" \
    ./build/ink-check spec "$PACK" "$GOLDEN"

  echo "--- (3) Pure DSpark acceptance on prose (128 tok, K=5, INK_DSPARK_ONLY=1) ---"
  INK_CTX=2048 INK_UB=256 INK_DECODE=128 INK_DRAFT_K=5 INK_DSPARK_ONLY=1 \
    INK_SHRT_PATH="$SHRT" INK_SHRT_K=2048 INK_DSPARK_MODEL="$DSPARK" \
    ./build/ink-check spec "$PACK" "$GOLDEN"
else
  echo "DSpark model not found at $DSPARK; skipping Stage 3E."
fi

echo "=================================================================="
echo "ALL STAGES COMPLETE! Final disk check:"
echo "=================================================================="
df -h "$HOME" /tmp
