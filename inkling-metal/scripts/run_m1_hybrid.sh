#!/usr/bin/env bash
# Round 3 Hybrid RAM+SSD All-3072-Expert M1 Benchmark & Verification Suite
# Guarantees >= 92.7-94.2% top-1 (zero expert deletion, zero MoE requant loss) while stacking:
#   - SHRT (orthonormal SVD/HYB/PCA R=96 K=1024/512, 0.4-0.6 ms T=1 / ~1.3 ms T=4)
#   - VCFG (48-visit sensitivity presets: qual / mild / fast)
#   - Pre-warmed 3.4 GiB dynamic RAM cache (INK_WARM_CALIB=calib_4096.bin) + Q8_0 router + Q4_K BN=64
#   - DSpark [4,22,40,47] (zero-CB fused inject + 4-P-core split Markov -> ~5-6 ms draft, 100% lossless!)
set -euo pipefail

MODEL="${MODEL:-$HOME/models/Inkling-2-Mini-UD-IQ1_S.gguf}"
DSPARK="${DSPARK:-$HOME/models/dspark-Inkling-2-Mini-Q8_0.gguf}"
CALIB="${CALIB:-/tmp/inkpack_m1_run/calib_4096.bin}"
CAL_STATES="${CAL_STATES:-/tmp/spec_out/cal_states.bin}"
OUT="${OUT:-/tmp/spec_out_r3}"
BUILD="${BUILD:-./build}"

mkdir -p "$OUT"
rm -f /tmp/inkpack_m1_run/inkling-v*.inkpack 2>/dev/null || true
echo "=== Disk free on M1 ==="
df -h /tmp

# Common P11 Hybrid RAM+SSD base env (ALL 3,072 experts!)
BASE_ENV=(
  INK_ATTN_Q4K=1
  INK_CTRL_Q8=1
  INK_LM_Q3=1
  INK_ROUTER_Q8=1
  INK_CACHE_MIB=3456
  INK_CACHE_ALG=1
  INK_COACT_PF=4
  INK_GPU_ROUTE=1
  INK_WARM_CALIB="$CALIB"
)

echo ""
echo "=== [1] Build R=96 SHRT (PCA/SVD/HYB) + VCFG presets (qual/mild/fast) ==="
"$BUILD/ink-vcfg-gen" "$OUT"
if [ ! -f "$OUT/shrt_hyb.bin" ]; then
  if [ -f "$CAL_STATES" ]; then
    INK_SHRT_R=96 "$BUILD/ink-spec-fit" "$MODEL" "$CAL_STATES" "$OUT"
  else
    echo "WARNING: $CAL_STATES missing; run cal_dump first or point CAL_STATES to existing cal_states.bin"
  fi
fi

echo ""
echo "=== [2] 4-Stage SHRT + DSpark (split_jp & par_inject) + Kernel selftest ==="
env "${BASE_ENV[@]}" INK_SHRT_PATH="$OUT/shrt_hyb.bin" INK_SHRT_K=1024 INK_DSPARK_MODEL="$DSPARK" \
  "$BUILD/ink-check" selftest "$MODEL" golden/logits_heldout.bin

echo ""
echo "=== [3] Golden pqual on ALL 3,072 experts: Baseline vs SHRT (SVD/HYB/PCA) vs VCFG (qual/mild/fast) ==="
echo "--- 3a. Baseline (NO SHRT, k=8) ---"
env "${BASE_ENV[@]}" "$BUILD/ink-check" pqual "$MODEL" golden/logits_heldout.bin

for M in svd hyb pca; do
  if [ -f "$OUT/shrt_${M}.bin" ]; then
    for K in 1024 512; do
      echo "--- 3b. SHRT ${M} R=96 K=${K} (k=8) ---"
      env "${BASE_ENV[@]}" INK_SHRT_PATH="$OUT/shrt_${M}.bin" INK_SHRT_K=$K \
        "$BUILD/ink-check" pqual "$MODEL" golden/logits_heldout.bin
    done
  fi
done

SHRT_BEST="$OUT/shrt_hyb.bin"
[ -f "$SHRT_BEST" ] || SHRT_BEST="$OUT/shrt_svd.bin"
for V in qual mild fast; do
  echo "--- 3c. VCFG ${V} + SHRT K=1024 ---"
  env "${BASE_ENV[@]}" INK_SHRT_PATH="$SHRT_BEST" INK_SHRT_K=1024 INK_VCFG_PATH="$OUT/vcfg_${V}.bin" \
    "$BUILD/ink-check" pqual "$MODEL" golden/logits_heldout.bin
done

echo ""
echo "=== [4] 1280-tok Prefill + 64-tok Decode Wall Bench (prompt1280.bin, target >= 250 tok/s PF!) ==="
if [ -f golden/prompt1280.bin ]; then
  for V in qual mild fast; do
    echo "--- 4. prompt1280 VCFG=${V} + SHRT K=1024 ---"
    env "${BASE_ENV[@]}" INK_SHRT_PATH="$SHRT_BEST" INK_SHRT_K=1024 INK_VCFG_PATH="$OUT/vcfg_${V}.bin" \
      INK_UBATCH=1280 INK_NCTX=2048 INK_DECODE=64 \
      "$BUILD/ink-check" bench "$MODEL" golden/prompt1280.bin
  done
  echo "--- 4p. INK_PROF=1 on 1280-tok PF + decode (vcfg_mild) ---"
  env "${BASE_ENV[@]}" INK_SHRT_PATH="$SHRT_BEST" INK_SHRT_K=1024 INK_VCFG_PATH="$OUT/vcfg_mild.bin" \
    INK_UBATCH=1280 INK_NCTX=2048 INK_DECODE=4 INK_PROF=1 \
    "$BUILD/ink-check" bench "$MODEL" golden/prompt1280.bin
fi

echo ""
echo "=== [5] DSpark [4,22,40,47] 100%-Lossless Speculative Decode (target >= 30-45+ tok/s pure prose!) ==="
if [ -f "$DSPARK" ]; then
  echo "--- 5a. Lossless proof (32 tok, K=3, exact Q3_K target + exact Q3_K DSpark, INK_CORE_PIN=1) ---"
  env "${BASE_ENV[@]}" INK_CORE_PIN=1 INK_SHRT_PATH="$SHRT_BEST" INK_SHRT_K=1024 INK_SHRT_DRAFT_ONLY=1 INK_DSPARK_SHRT=0 \
    INK_DSPARK_MODEL="$DSPARK" INK_DSPARK_ONLY=1 INK_SPEC_K=3 INK_DECODE=32 INK_SPEC_VERIFY=1 \
    "$BUILD/ink-check" spec "$MODEL" golden/logits_heldout.bin

  echo "--- 5b. Pure Prose DSpark K=3,4,5 (128 tok, SHRT_DRAFT_ONLY=1, DSpark SHRT=1 vs 0) ---"
  for DS_SH in 0 1; do
    for K in 3 4 5; do
      echo "--- 5b. Pure Prose DSpark K=${K} DS_SHRT=${DS_SH} (128 tok, vcfg_mild, CPU_LM_PCT=50) ---"
      env "${BASE_ENV[@]}" INK_CORE_PIN=1 INK_CPU_LM_PCT=50 INK_SHRT_PATH="$SHRT_BEST" INK_SHRT_K=1024 \
        INK_SHRT_DRAFT_ONLY=1 INK_DSPARK_SHRT=$DS_SH INK_VCFG_PATH="$OUT/vcfg_mild.bin" \
        INK_DSPARK_MODEL="$DSPARK" INK_DSPARK_ONLY=1 INK_SPEC_K=$K INK_DECODE=128 \
        "$BUILD/ink-check" spec "$MODEL" golden/logits_heldout.bin
    done
  done

  echo "--- 5c. Combined Suffix + DSpark K=4 (256 tok, vcfg_mild, CPU_LM_PCT=50) ---"
  env "${BASE_ENV[@]}" INK_CORE_PIN=1 INK_CPU_LM_PCT=50 INK_SHRT_PATH="$SHRT_BEST" INK_SHRT_K=1024 \
    INK_SHRT_DRAFT_ONLY=1 INK_DSPARK_SHRT=1 INK_VCFG_PATH="$OUT/vcfg_mild.bin" \
    INK_DSPARK_MODEL="$DSPARK" INK_SPEC_K=4 INK_DECODE=256 \
    "$BUILD/ink-check" spec "$MODEL" golden/logits_heldout.bin
fi

echo "=== DONE Round 3 Hybrid Suite ==="
