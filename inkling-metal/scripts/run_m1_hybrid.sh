#!/usr/bin/env bash
# run_m1_hybrid.sh (Round 3B): Zero-Pruning All-3072-Expert Hybrid RAM+SSD Benchmark on M1!
# Tests: INK_CORE_PIN=1 + INK_WARM_CALIB + zero-copy attn_qgr + BN=64 Q4_K + native lossless GGUF
# grouped BN=64 MoE prefill (Q2_0/IQ2_XXS/IQ2_XS/IQ1_S) + Q8_0 router + FP32 orthonormal SHRT +
# VCFG + early-commit pipelining + locked DSpark [4,22,40,47] (zero-CB inject + 4-P-core split Markov).
set -euo pipefail

export PATH="/opt/homebrew/bin:$PATH"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

LLAMA="${LLAMA_DIR:-$HOME/inference-hillclimb/src/llama.cpp}"
MODELS="$HOME/inference-hillclimb/inkling-2-mini/models"
MODEL="$MODELS/Mainline_Support/Inkling-2-Mini-UD-IQ1_S.gguf"
DSPARK="$MODELS/Mainline_Support/dspark-Inkling-2-Mini-Q8_0.gguf"
GOLDEN="$ROOT/golden/logits_heldout.bin"
WORK="/tmp/inkpack_m1_run"
CALIB="$WORK/calib_4096.bin"
BENCH="$WORK/bench_1280.bin"
SHRT_HYB="$MODELS/shrt_hyb.bin"
SHRT_SVD="$MODELS/shrt_svd.bin"
mkdir -p "$WORK"

# Clean non-heldout files if bench_1280.bin needs regenerating
CAL_FILES=(
  "$ROOT/PLAN.md"
  "$HOME/inference-hillclimb/inkling-2-mini/THEORY.md"
  "$LLAMA/README.md"
  "$LLAMA/src/llama-graph.cpp"
  "$ROOT/src/engine.mm"
)
for rf in "$ROOT"/reports/*.md; do
  [ -f "$rf" ] && CAL_FILES+=("$rf")
done

echo "=================================================================="
echo "STAGE 0: Build All 5 Targets & Ensure VCFG / SHRT / Bench Prompt"
echo "=================================================================="
df -h "$HOME" /tmp
cmake -B build -DLLAMA_DIR="$LLAMA"
cmake --build build -j4 --target ink-check ink-repack ink-tok ink-spec-fit ink-vcfg-gen

[ -f "$BENCH" ] || ./build/ink-tok "$MODEL" "$BENCH" 1280 "${CAL_FILES[@]}"
./build/ink-vcfg-gen "$WORK"

# Pick best available orthonormal SHRT (prefer shrt_hyb.bin -> shrt_svd.bin -> $WORK/shrt_hyb.bin)
if [ ! -f "$SHRT_HYB" ] && [ -f "$WORK/shrt_hyb.bin" ]; then cp -f "$WORK/shrt_hyb.bin" "$SHRT_HYB"; fi
if [ ! -f "$SHRT_SVD" ] && [ -f "$WORK/shrt_svd.bin" ]; then cp -f "$WORK/shrt_svd.bin" "$SHRT_SVD"; fi
SHRT="${SHRT_HYB}"
[ -f "$SHRT" ] || SHRT="$SHRT_SVD"
[ -f "$SHRT" ] || SHRT="$MODELS/shrt_pca.bin"
echo "Using SHRT: $SHRT"
ls -lh "$SHRT" "$CALIB" "$WORK/vcfg_mild.bin" "$WORK/vcfg_fast.bin"

BASE_ENV=(
  INK_CACHE_MIB=3584
  INK_ATTN_Q4K=1
  INK_CTRL_Q8=1
  INK_ROUTER_Q8=1
  INK_LM_Q3=1
  INK_GPU_ROUTE=1
  INK_CACHE_PRIOR=0.05
  INK_CACHE_ALG=1
  INK_COACT_PF=4
  INK_MISS_SUB_RATIO=0.7
  INK_CTX=2048
)

echo "=================================================================="
echo "STAGE 1: Selftest (SHRT 4-stage + Q4_K BN=64 + Native GGUF Grouped BN=64)"
echo "=================================================================="
env "${BASE_ENV[@]}" INK_UB=512 INK_SHRT_PATH="$SHRT" INK_SHRT_K=1024 \
  ./build/ink-check selftest "$MODEL" "$GOLDEN"

echo "=================================================================="
echo "STAGE 2: Golden pqual on All-3072-Expert Hybrid GGUF (>= 92-94% Top-1)"
echo "=================================================================="
echo "--- (1) Hybrid GGUF + Q8_0 router + zero-copy QGR + SHRT K=1024 + WARM_CALIB + CORE_PIN ---"
env "${BASE_ENV[@]}" INK_UB=256 INK_PREFILL_CAP=48 INK_CORE_PIN=1 INK_WARM_CALIB="$CALIB" \
  INK_CORE_TAU=1 INK_PROB_TAU=0.08 INK_MIN_K=5 INK_SHRT_PATH="$SHRT" INK_SHRT_K=1024 \
  ./build/ink-check pqual "$MODEL" "$GOLDEN"

echo "--- (2) + vcfg_mild.bin + SHRT K=1024 ---"
env "${BASE_ENV[@]}" INK_UB=256 INK_PREFILL_CAP=48 INK_CORE_PIN=1 INK_WARM_CALIB="$CALIB" \
  INK_VCFG_PATH="$WORK/vcfg_mild.bin" INK_SHRT_PATH="$SHRT" INK_SHRT_K=1024 \
  ./build/ink-check pqual "$MODEL" "$GOLDEN"

echo "--- (3) + vcfg_fast.bin + SHRT K=1024 ---"
env "${BASE_ENV[@]}" INK_UB=256 INK_PREFILL_CAP=48 INK_CORE_PIN=1 INK_WARM_CALIB="$CALIB" \
  INK_VCFG_PATH="$WORK/vcfg_fast.bin" INK_SHRT_PATH="$SHRT" INK_SHRT_K=1024 \
  ./build/ink-check pqual "$MODEL" "$GOLDEN"

echo "--- (4) + INK_CORE_ATTN_Q3K=1 + vcfg_mild.bin + SHRT K=1024 ---"
env "${BASE_ENV[@]}" INK_UB=256 INK_PREFILL_CAP=48 INK_CORE_PIN=1 INK_WARM_CALIB="$CALIB" \
  INK_CORE_ATTN_Q3K=1 INK_VCFG_PATH="$WORK/vcfg_mild.bin" INK_SHRT_PATH="$SHRT" INK_SHRT_K=1024 \
  ./build/ink-check pqual "$MODEL" "$GOLDEN"

echo "=================================================================="
echo "STAGE 3: 1280-tok Prefill Rocket & 447-tok Decode Bench (+ INK_PROF=1)"
echo "=================================================================="
echo "--- (1) UB=1280 + CORE_PIN + WARM_CALIB + CAP=48 + vcfg_mild + SHRT K=1024 ---"
env "${BASE_ENV[@]}" INK_UB=1280 INK_DECODE=447 INK_PREFILL_CAP=48 INK_CORE_PIN=1 INK_WARM_CALIB="$CALIB" \
  INK_VCFG_PATH="$WORK/vcfg_mild.bin" INK_SHRT_PATH="$SHRT" INK_SHRT_K=1024 \
  ./build/ink-check bench "$MODEL" "$BENCH"

echo "--- (2) UB=1280 + CORE_PIN + WARM_CALIB + CAP=48 + vcfg_fast + SHRT K=1024 ---"
env "${BASE_ENV[@]}" INK_UB=1280 INK_DECODE=447 INK_PREFILL_CAP=48 INK_CORE_PIN=1 INK_WARM_CALIB="$CALIB" \
  INK_VCFG_PATH="$WORK/vcfg_fast.bin" INK_SHRT_PATH="$SHRT" INK_SHRT_K=1024 \
  ./build/ink-check bench "$MODEL" "$BENCH"

echo "--- (3) UB=1280 + CORE_PIN + WARM_CALIB + CAP=48 + CORE_ATTN_Q3K + vcfg_mild + SHRT K=1024 ---"
env "${BASE_ENV[@]}" INK_UB=1280 INK_DECODE=447 INK_PREFILL_CAP=48 INK_CORE_PIN=1 INK_WARM_CALIB="$CALIB" \
  INK_CORE_ATTN_Q3K=1 INK_VCFG_PATH="$WORK/vcfg_mild.bin" INK_SHRT_PATH="$SHRT" INK_SHRT_K=1024 \
  ./build/ink-check bench "$MODEL" "$BENCH"

echo "--- (4) UB=1280 + CORE_PIN + WARM_CALIB + CAP=48 + vcfg_mild + CPU_EXPERTS=2 ---"
env "${BASE_ENV[@]}" INK_UB=1280 INK_DECODE=447 INK_PREFILL_CAP=48 INK_CORE_PIN=1 INK_WARM_CALIB="$CALIB" \
  INK_CPU_EXPERTS=2 INK_CPU_GROUP_MASK=15 INK_VCFG_PATH="$WORK/vcfg_mild.bin" INK_SHRT_PATH="$SHRT" INK_SHRT_K=1024 \
  ./build/ink-check bench "$MODEL" "$BENCH"

echo "--- (5) INK_PROF=1 breakdown: UB=1280 + CORE_PIN + WARM_CALIB + CAP=48 + vcfg_mild ---"
env "${BASE_ENV[@]}" INK_PROF=1 INK_UB=1280 INK_DECODE=32 INK_PREFILL_CAP=48 INK_CORE_PIN=1 INK_WARM_CALIB="$CALIB" \
  INK_VCFG_PATH="$WORK/vcfg_mild.bin" INK_SHRT_PATH="$SHRT" INK_SHRT_K=1024 \
  ./build/ink-check bench "$MODEL" "$BENCH"

echo "=================================================================="
echo "STAGE 4: 100%-Lossless DSpark [4,22,40,47] on Healthy 93% Hybrid GGUF"
echo "=================================================================="
if [ -f "$DSPARK" ]; then
  echo "--- (1) 100%-lossless proof (32 tok, K=4, INK_SPEC_VERIFY=1) ---"
  env "${BASE_ENV[@]}" INK_UB=256 INK_DECODE=32 INK_DRAFT_K=4 INK_SPEC_VERIFY=1 \
    INK_CORE_PIN=1 INK_WARM_CALIB="$CALIB" INK_VCFG_PATH="$WORK/vcfg_mild.bin" \
    INK_SHRT_PATH="$SHRT" INK_SHRT_K=1024 INK_DSPARK_MODEL="$DSPARK" \
    ./build/ink-check spec "$MODEL" "$GOLDEN"

  for K in 3 4 5; do
    echo "--- (2) Pure prose DSpark (128 tok, K=$K, INK_DSPARK_ONLY=1, vcfg_mild) ---"
    env "${BASE_ENV[@]}" INK_UB=256 INK_DECODE=128 INK_DRAFT_K=$K INK_DSPARK_ONLY=1 \
      INK_CORE_PIN=1 INK_WARM_CALIB="$CALIB" INK_VCFG_PATH="$WORK/vcfg_mild.bin" \
      INK_SHRT_PATH="$SHRT" INK_SHRT_K=1024 INK_DSPARK_MODEL="$DSPARK" \
      ./build/ink-check spec "$MODEL" "$GOLDEN"
  done

  echo "--- (3) Combined Suffix + DSpark (256 tok, K=5, vcfg_mild) ---"
  env "${BASE_ENV[@]}" INK_UB=256 INK_DECODE=256 INK_DRAFT_K=5 \
    INK_CORE_PIN=1 INK_WARM_CALIB="$CALIB" INK_VCFG_PATH="$WORK/vcfg_mild.bin" \
    INK_SHRT_PATH="$SHRT" INK_SHRT_K=1024 INK_DSPARK_MODEL="$DSPARK" \
    ./build/ink-check spec "$MODEL" "$GOLDEN"
fi

echo "=================================================================="
echo "ROUND 3B HYBRID COMPLETE! Disk check:"
echo "=================================================================="
df -h "$HOME" /tmp
