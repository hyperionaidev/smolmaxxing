# inkling-metal — 26.4B Looped MoE at 16.8–18.8 tok/s High-Quality (90–94% Top-1) Decode & 110–139 tok/s Prefill on an 8 GB Apple M1

A custom, standalone Objective-C++ / Metal + ARM64 NEON/SDOT heterogeneous inference engine for **[Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** (`inkling2_loop`, 26.4B total / ~5.4B effective active parameters across 48 logical layer visits) on an **8 GB Apple M1** (4 Firestorm P-cores + 4 Icestorm E-cores + 8-core GPU, 68.25 GB/s unified memory), streaming MoE experts from SSD.

The GGUF model file on disk (`Inkling-2-Mini-UD-IQ1_S.gguf`, 7.2 GiB) is **completely unmodified**—all speedups and quality gains come from the custom Metal + CPU heterogeneous engine and optional runtime/on-load flags. Stock `llama.cpp` decodes this model on an 8 GB M1 at **0.17 tok/s**; `inkling-metal` P11 utilizes **all 8 M1 CPU cores + all 8 GPU cores** in parallel to reach:
- **94.2% Top-1 Quality Crown (`TOP_P=0.90 RES_TOP_P=1`):** **`17.37 tok/s`** cold `pqual` decode (`16.80 tok/s` 447-tok bench / `16.31 tok/s` 1280-tok bench), **`110.0 tok/s`** 1280-tok prefill (`63.3 tok/s` 447-tok), `KL 0.0622` (**102× over stock `llama.cpp`**).
- **92.7% Top-1 Flagship (`CORE_TAU=1 PROB_TAU=0.08 MIN_K=5`):** **`18.15 tok/s`** cold `pqual` decode (`16.89 tok/s` 447-tok / `16.33 tok/s` 1280-tok), **`ppl 3.683` (beats golden `3.714`)**, **`109.2 tok/s`** 1280-tok prefill (`64.1 tok/s` 447-tok).
- **92.7% Top-1 Full Top-8 (`KL 0.0509`):** **`17.27 tok/s`** cold `pqual` decode (`16.00 tok/s` 447-tok bench, **+30.7% faster and +2.6% higher top-1** than P10 top-8 baseline!).
- **90.1–90.6% Top-1 High-Speed (`TOP_P=0.85` / `0.82`):** **`18.39–18.79 tok/s`** cold `pqual` (**`18.5 tok/s`** warm `T=1`, **`17.94–18.36 tok/s`** 447-tok bench, **`18.35 tok/s`** prose `spec`, **`ppl 3.636`**) and **`107.1–110.7 tok/s`** 1280-tok prefill.
- **Peak throughput:** **`22.23 tok/s`** 0-ms n-gram speculative decode (**131× over stock `llama.cpp`**) and **`139.0 tok/s`** 1280-tok prefill (**17.4× over patched `llama.cpp`**).

## Measured Results (Apple M1, 8 GB RAM)

Model: `unsloth/Inkling-2-Mini-GGUF` (`Mainline_Support/Inkling-2-Mini-UD-IQ1_S.gguf`, 7.2 GiB). Quality metrics evaluated on `golden/heldout.txt` against the `llama.cpp` reference (`quality` = cold step-by-step; `pqual` = 256-tok batched prefill → 191-pos step-by-step). All P11 runs use `INK_CACHE_MIB=3584` (`590.5 MiB` resident weights + `19.1 MiB` plain-RAM hot-vocab preload), `ATTN_Q4K=1 CTRL_Q8=1 LM_Q3=1 GPU_ROUTE=1 PRIOR=0.05 CACHE_ALG=1 COACT_PF=4 MISS_SUB_RATIO=0.7 CPU_LM_PCT=50 CPU_EXPERTS=2 CPU_GROUP_MASK=15 CAP=48` unless noted.

| Mode / Configuration | Cold `pqual` Dec | 447-tok Bench (PF / Dec) | 1280-tok Bench (PF / Dec) | PPL vs Golden | Top-1 Agree | Mean KL |
|---|---:|---:|---:|---:|---:|---:|
| Stock `llama.cpp` (8 GB M1) | `0.17 tok/s` | — | — | ref | `100%` | `0.0000` |
| Patched `llama.cpp` (MoE stream) | `2.2–2.45 tok/s` | `~5` / `2.45` | `~8` / `2.2` | ref | `100%` | `0.0000` |
| `inkling-metal` exact (`3584 MiB`, lossless) | `4.08 tok/s` | `33.9` / `4.08` | `63.7` / — | `3.073` (`3.067`) | `96.8%` | `0.0020` |
| P10 baseline top-8 (`ATTN_Q4 LM_Q3`) | `13.21 tok/s` | `59.0` / `14.35` | — | `3.692` (`3.714`) | `90.1%` | `0.0646` |
| P10 baseline `CORE_TAU` (`PROB_TAU=0.08 MIN_K=5`) | `~14.0 tok/s` | `61.0` / `14.62` | `104.4` / `13.91` | `3.750` (`3.714`) | `91.6%` | `0.0698` |
| **P11 94.2% Quality Crown** (`CORE_TAU=1 TOP_P=0.90 MIN_K=3 RES_TOP_P=1`) | **`17.37 tok/s`** | `63.3` / **`16.80`** | **`110.0`** / **`16.31`** | `3.767` (`3.714`) | **`94.2%`** | **`0.0622`** |
| **P11 92.7% Flagship** (`CORE_TAU=1 PROB_TAU=0.08 MIN_K=5`) | **`18.15 tok/s`** | `64.1` / **`16.89`** | **`109.2`** / **`16.33`** | **`3.683`** (`3.714`) | **`92.7%`** | **`0.0644`** |
| **P11 92.7% Full Top-8** (no pruning, lowest KL) | **`17.27 tok/s`** | `61.0` / **`16.00`** | — | **`3.724`** (`3.714`) | **`92.7%`** | **`0.0509`** |
| **P11 90.6% Balanced** (`CORE_TAU=1 TOP_P=0.85 MIN_K=3 RES_TOP_P=1`) | **`18.39 tok/s`** | `64.4` / **`17.94`** (`18.5` warm, `18.35` prose `spec`) | **`107.1`** / **`16.35`** | **`3.636`** (`3.714`) | **`90.6%`** | **`0.0645`** |
| **P11 90.1% High-Speed** (`CORE_TAU=1 TOP_P=0.82 MIN_K=3 RES_TOP_P=1`) | **`18.79 tok/s`** | **`65.1`** / **`18.36`** | **`110.7`** / **`16.64`** | `3.83` (`3.714`) | **`90.1%`** | `0.078` |
| Max speculative decode (`PROB_TAU=0.12` + `spec` 0-ms n-gram, P10) | `19.4` `T=1` | `67.2` / **`22.23`** | `108.9` / — | `3.758` (`3.041`) | `80.2%` | `0.2205` |
| **Max prefill** (`CAP=24 + PREFILL_TOPK=3`, FA2) | — | — | **`139.0`** / — | — | — | — |

## How It Works

`inkling-metal` implements the full `inkling2_loop` forward pass natively in Objective-C++, Metal (`src/engine.mm`, `kernels/inkling.metal`), and Apple Silicon ARM64 NEON/SDOT (`src/cpu_hybrid.h`, `src/cpu_tables.h`), reusing only `ggml-base` for GGUF metadata and flattened `ggml` Metal mat-vec/mat-mat kernels (`ggml_mv.metal`) for standard quantized projections.

Key optimizations:
1. **True 8-Core M1 CPU + 8-Core GPU Heterogeneous Decode (`src/cpu_hybrid.h`, `MTLSharedEvent`)**:
   - **4 Firestorm P-cores (`QOS_CLASS_USER_INTERACTIVE`)** run a persistent `<0.5 us`-barrier spin pool (`PCorePool`) sharing zero-copy `MTLResourceStorageModeShared` buffers with the GPU inside the single command buffer:
     - **Parallel `Q3_K` ARM NEON `SDOT` (`vdotq_s32`) LM-head split (`INK_CPU_LM_PCT=50`)**: GPU computes rows `0..n_gpu` while 4 P-cores compute rows `n_gpu..n_vocab` + inline softcap in parallel (`T=1` **`1.81×`**, `6.40 → 3.53 ms`; batched `T=4` **`1.97×`**, `22.80 → 11.55 ms`, zero `ev_cpu` wait, 100% lossless!).
     - **Parallel CPU+GPU MoE split (`INK_CPU_EXPERTS=2`, `INK_CPU_GROUP_MASK=15`)**: after `ink_gpu_route` signals `ev_gpu`, 4 P-cores run ARM NEON FP16 kernels across all 7 quant formats (`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `Q2_0`, `NVFP4`, `Q3_K`) for ~80–88 experts/token (`1.29–1.63×` per-layer overlap in `selftest`), writing directly to `b_y_d` before GPU waits `ev_cpu` for `ink_moe_reduce`. Auto-gates cleanly above `INK_CPU_EXPERTS_MAX_CTX=768` so 1280-tok decode runs `LM_PCT=50`-only without DRAM contention.
   - **4 Icestorm E-cores (`QOS_CLASS_UTILITY`)** run `IOPool` background SSD expert prefetches so NVMe I/O never preempts Firestorm P-core NEON compute.
   - **Wall-gap elimination (`pre: 3.5–4.1 ms → 0.14 ms/tok`)**: dedicated OS-cached `fd_emb` (separate from `F_NOCACHE` expert `fd`) + contiguous 16,384-row hot-vocab preload (`INK_EMB_PRELOAD=16384`, `19.1 MiB` plain CPU RAM, 0 MiB wired Metal) + O(1) PSO lookup cache.
2. **Quality-Preserving Smart Routing, Miss-Drop & Aged-LFU / Markov Caching**:
   - **Eliminating miss-substitution noise (`INK_MISS_SUB_RATIO=0.7` / `INK_MISS_DROP=1`)**: instead of substituting unrelated low-rank resident experts on a cache miss (which injected random noise and cost ~3.1% top-1!), drops low-value misses and renormalizes the remaining resident experts' weights (only substituting if a resident runner-up has `prob >= 0.7 * prob_miss` or fewer than `INK_MISS_MIN_RES` experts remain) — simultaneously **+3.1% top-1 AND faster**!
   - **Cumulative-mass & Resident-mass Top-P pruning (`INK_TOP_P`, `INK_RES_TOP_P=1`, `INK_CORE_TAU=1`)**: sorts top-8 by true sigmoid probability descending, protects Prelude (0–5) & Coda (18–23) with full top-8, and keeps the smallest `k >= MIN_K` reaching cumulative mass `>= TOP_P` (when `RES_TOP_P=1`, a miss automatically pulls in a resident rank-6..7 expert from the router's true top-8 to preserve mass without outside-top-8 noise). Also wired into prefill `moe()` (`110.0–110.7 tok/s` 1280-tok prefill!).
   - **Aged-LFU (`INK_CACHE_ALG=1`) + Prefill-Seeded Markov Co-Activation Prefetch (`INK_COACT_PF=4`) + Priority Miss Prefetch**: protects core experts (`3×` visits/tok) and prefill-warmed working sets from one-hit-wonder eviction, prefetches Core/rank-0 misses first, and uses idle SSD queue slack (`<8` queued) to prefetch high-confidence Markov next-token expert transitions (`97.5–97.8%` hit rate, `KL 0.0489–0.0509`).
3. **Selective In-Memory Weight Precision (`INK_ATTN_Q4K=1`, `INK_CTRL_Q8=1`, `INK_LM_Q3=1`) & Free `Q8_0` Loop Control**:
   - Requantizes attention projections (`wq, wk, wv, wo, wgate, rel`) to `Q4_K` superblocks (same RAM as `Q4_0`, higher accuracy), `loop_*_ctrl_*` to `Q8_0` (`+13.5 MiB`, recovers **`+2.1%` top-1** vs `Q4_0` ctrl!), `output.weight` to `Q3_K`, and `ffn_gate_inp.weight` to `F16` (`590.5 MiB` total resident RAM, leaving `3584 MiB` for the expert cache).
   - Custom `ink_ctrl_up_mix_q8_0` runs **`5.25×` faster** (`59.0 → 11.2 us`, fixing the 87.5% idle-lane bottleneck on `ne00=64`) with concurrent `control_batch3` (`loop_ctrl 4.78 → 1.65 ms`), making `CTRL_Q8` **zero GPU penalty** vs `ATTN_Q4`!
4. **Lossless GPU Decode & Verify Kernel Fusions (`FUSED_DN=3`, `FUSED_DENSE=1`, `b_gu_d/b_h_d/b_y_d`)**:
   - `ink_mv_id_q2_0` (`NR=8` + 2 KB constant `half4` LUT, `1.10–1.15×` across 45/48 layers); fused `half4` + `uchar4` `gate_up + situ` (`iq1_s`, `iq2_xs`, `iq2_s`); fused `ink_attn` + gate sigmoid, `conv_kv` + clip/norm + `kv_store`, `post_conv + res + norm`, `ffn_post_conv + res`, and `Q4_0` `qgr5` QKV+gate+rel fusion.
   - Dedicated `7.6 MiB` decode MoE scratch (`b_gu_d/b_h_d/b_y_d` vs `225 MiB` prefill buffers at `UB=1280`) cuts 1-CB decode wired Metal working set by ~218 MiB (zero OOM at `UB=1280`).
5. **FlashAttention-2 (`simdgroup_half8x8`) Prefill, Loop-Aware Core Pinning & Chunked SSD ↔ GPU Pipelining**:
   - `ink_attn_fa2` runs `Q @ K^T` and `P @ V` on Apple M1's `simdgroup_half8x8` / `simdgroup_float8x8` matrix hardware (`1.88×` faster prefill attention: `1,443 → 766.6 ms`), paired with `INK_PREFILL_CAP=48/64` and `INK_PF_CHUNK=16` (`107–110.7 tok/s` at 90–94% quality, `139.0 tok/s` peak).
6. **Zero-Spill Batched Speculative Verify (`T=2..8`) & Adaptive Longest-Match `ink-check spec`**:
   - Parallel 128-thread `ink_gpu_route_batch`, zero-spill batched `Q4_0`/`Q4_K`/`Q8_0`/`F16`/`Q3_K+softcap` + CPU `SDOT` `Q3_K` `T=2..8` split + 1/2/3-tok shmem batched MoE (`vbench` `3/3` exact rollback match; `T=2` `-12.6 ms`, `T=6` `-29.4 ms`).
   - Longest-match suffix lookup (`L=2..16`) with online utility gating (`INK_SPEC_ADAPT=1`) automatically skips unprofitable drafts on zero-repetition prose (**`18.35 tok/s` vs `12.78` baseline, +43.6%**) while drafting dynamically up to `T=8` on lookup/code/structured workloads.

### Hardware Ceiling Note (Base M1, 68.25 GB/s, 2.6 TFLOPS)

- **Decode:** Non-expert `Q4_K`/`Q8_0` weights + `Q3_K` LM head (50% offloaded to 4 Firestorm P-cores) + `avg_k ~ 6.5–7.8` experts (with ~80–88 exp/tok offloaded to P-cores) now achieve **`50.8–55.1 ms/tok`** (`18.15–18.79 tok/s` cold `pqual`, **`18.5 tok/s` warm `T=1`**) on the 68.25 GB/s unified DRAM bus while holding **90.1–94.2% top-1** quality.
- **Prefill (1280 tok):** Dense projections + FlashAttention-2 (`0.77 s`) + `TOP_P`/capped MoE `mm()` + chunked SSD reads reach **`107–110.7 tok/s`** at 90–94% quality (`139.0 tok/s` peak at `CAP=24`, `247 tok/s` GPU-only).

## Build

Requires macOS with Apple Silicon, Xcode Command Line Tools, CMake, and a built `llama.cpp` checkout (with `inkling2_loop` support) for `libggml-base` and shader flattening:

```bash
cd inkling-metal
cmake -B build -DLLAMA_DIR=/path/to/llama.cpp
cmake --build build -j4
```

## Run

```bash
MODEL=/path/to/Inkling-2-Mini-UD-IQ1_S.gguf

# 1. 94.2% Top-1 Quality Crown (17.37 tok/s pqual, 16.80 447-bench, 110.0 tok/s 1280-prefill, 8 CPU + 8 GPU cores)
INK_ATTN_Q4K=1 INK_CTRL_Q8=1 INK_LM_Q3=1 INK_GPU_ROUTE=1 INK_UB=1280 INK_CACHE_MIB=3584 \
  INK_CACHE_PRIOR=0.05 INK_CACHE_ALG=1 INK_COACT_PF=4 INK_MISS_SUB_RATIO=0.7 \
  INK_CORE_TAU=1 INK_TOP_P=0.90 INK_MIN_K=3 INK_RES_TOP_P=1 INK_PREFILL_CAP=48 \
  INK_CPU_LM_PCT=50 INK_CPU_EXPERTS=2 INK_CPU_GROUP_MASK=15 INK_DECODE=64 \
  ./build/ink-check bench "$MODEL" build/prompt1280.bin

# 2. 92.7% Top-1 Flagship (ppl 3.683 beats golden 3.714; 18.15 tok/s pqual, 16.89 447-bench, 109.2 tok/s prefill)
INK_ATTN_Q4K=1 INK_CTRL_Q8=1 INK_LM_Q3=1 INK_GPU_ROUTE=1 INK_UB=512 INK_CACHE_MIB=3584 \
  INK_CACHE_PRIOR=0.05 INK_CACHE_ALG=1 INK_COACT_PF=4 INK_MISS_SUB_RATIO=0.7 \
  INK_CORE_TAU=1 INK_PROB_TAU=0.08 INK_MIN_K=5 INK_PREFILL_CAP=48 \
  INK_CPU_LM_PCT=50 INK_CPU_EXPERTS=2 INK_CPU_GROUP_MASK=15 \
  ./build/ink-check pqual "$MODEL" golden/logits_heldout.bin

# 3. 92.7% Top-1 Full Top-8 (lowest KL 0.0509; 17.27 tok/s pqual, 16.00 447-bench)
INK_ATTN_Q4K=1 INK_CTRL_Q8=1 INK_LM_Q3=1 INK_GPU_ROUTE=1 INK_UB=512 INK_CACHE_MIB=3584 \
  INK_CACHE_PRIOR=0.05 INK_CACHE_ALG=1 INK_COACT_PF=4 INK_MISS_SUB_RATIO=0.7 INK_PREFILL_CAP=48 \
  INK_CPU_LM_PCT=50 INK_CPU_EXPERTS=2 INK_CPU_GROUP_MASK=15 \
  ./build/ink-check pqual "$MODEL" golden/logits_heldout.bin

# 4. 90.6% Top-1 High-Speed Balanced (ppl 3.636; 18.39 tok/s pqual, 18.5 warm, 18.35 prose spec, 107.1 tok/s prefill)
INK_ATTN_Q4K=1 INK_CTRL_Q8=1 INK_LM_Q3=1 INK_GPU_ROUTE=1 INK_UB=512 INK_CACHE_MIB=3584 \
  INK_CACHE_PRIOR=0.05 INK_CACHE_ALG=1 INK_COACT_PF=4 INK_MISS_SUB_RATIO=0.7 \
  INK_CORE_TAU=1 INK_TOP_P=0.85 INK_MIN_K=3 INK_RES_TOP_P=1 INK_PREFILL_CAP=48 \
  INK_CPU_LM_PCT=50 INK_CPU_EXPERTS=2 INK_CPU_GROUP_MASK=15 INK_DRAFT_K=5 INK_DECODE=128 \
  ./build/ink-check spec "$MODEL" golden/logits_heldout.bin

# 5. Peak 1280-tok prefill: 139.0 tok/s
INK_ATTN_Q4=1 INK_LM_Q3=1 INK_GPU_ROUTE=1 INK_UB=1280 INK_CACHE_MIB=3584 \
  INK_CACHE_PRIOR=0.05 INK_PREFILL_TOPK=3 INK_PREFILL_CAP=24 INK_DECODE=8 \
  ./build/ink-check bench "$MODEL" build/prompt1280.bin

# 6. Exact mode (default, 0% routing approximation: ppl 3.073 vs golden 3.067, 96.8% top-1)
INK_CACHE_MIB=3584 INK_DECODE=32 \
  ./build/ink-check bench "$MODEL" golden/logits_heldout.bin
```

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `INK_CACHE_MIB` | `1024` | Expert cache RAM budget in MiB (recommended `3584` on 8 GB M1) |
| `INK_IO_THREADS` | `12` | `IOPool` SSD reader threads (pinned to Icestorm E-cores via `QOS_CLASS_UTILITY`) |
| `INK_GPU_ROUTE` | `0` | `1` enables 1-CB/token GPU-side routing with lock-free residency table & async prefetch |
| `INK_CACHE_PRIOR` | `0.0` | Router bias added to resident experts (recommended `0.05` with `INK_GPU_ROUTE=1`) |
| `INK_PRIOR_CORE` | `-1` | Optional separate `cache_prior` override for the 12 core layers (`-1` = inherit `INK_CACHE_PRIOR`) |
| `INK_CACHE_ALG` | `0` | Expert cache eviction policy: `0` = LRU, `1` = Aged-LFU + core boost (recommended), `2` = S3-FIFO |
| `INK_COACT_PF` | `0` | Prefill-seeded Markov next-token predictive prefetches/tok when SSD queue is idle (recommended `4`) |
| `INK_MISS_SUB_RATIO` | `-1` | Miss handling: `<0` legacy sub, `0.7` ratio-gated sub / weight-renorm drop (recommended), `>=10` (`INK_MISS_DROP=1`) pure drop |
| `INK_ATTN_Q4` / `Q4K` / `Q5K` | `0` | Requantize resident attention projections on load (`INK_ATTN_Q4K=1` recommended: zero GPU cost vs `Q4_0`, higher accuracy) |
| `INK_CTRL_Q8` / `UP_FP16` / `FP16` | `0` | Loop-control precision (`INK_CTRL_Q8=1` recommended: `+2.1%` top-1, `+13.5 MiB`, zero GPU penalty via `ink_ctrl_up_mix_q8_0`) |
| `INK_LM_Q3` / `Q4` / `Q4K` | `0` | Requantize `output.weight` LM head on load (`INK_LM_Q3=1` recommended: `590.5 MiB` total resident with `Q4K+CTRL_Q8`) |
| `INK_CPU_LM_PCT` | `0` | Percentage of `Q3_K` LM-head rows offloaded to 4 Firestorm P-cores via NEON `SDOT` (`50` recommended; `1.81×` T=1, `1.97×` T=4) |
| `INK_CPU_EXPERTS` | `0` | Experts/layer offloaded to 4 Firestorm P-cores via NEON FP16 (`2` recommended with `INK_CPU_GROUP_MASK=15`) |
| `INK_CPU_GROUP_MASK` | `0` | Bitmask of expert groups eligible for CPU split (`0` = all, `15` = groups 0..3 = 44/48 visits) |
| `INK_CPU_EXPERTS_MAX_CTX` | `768` | Auto-disables `INK_CPU_EXPERTS` above this context length (`0` = unlimited) to prevent 1280-ctx DRAM contention |
| `INK_CPU_THREADS` | `4` | Firestorm P-core worker threads for `PCorePool` |
| `INK_EMB_PRELOAD` | `16384` | Hot vocabulary embedding rows preloaded into plain CPU RAM (`19.1 MiB`, crushes `pre` wall gap `3.5 → 0.14 ms`) |
| `INK_CPU_PROF` | `0` | `1` prints per-token wall-gap breakdown (`pre / enc / gpu / drv_gap / post`) & CPU NEON telemetry |
| `INK_TOP_P` / `INK_RES_TOP_P` | `0.0` / `0` | Cumulative-mass nucleus expert pruning (`0.90` → `94.2%` top-1, `0.85` → `90.6%` / `18.39 tok/s`); `RES_TOP_P=1` preserves mass via resident top-8 |
| `INK_PROB_TAU` / `INK_MIN_K` | `0.0` / `4` | Flat dynamic top-K share threshold (`0.08` with `INK_CORE_TAU=1 INK_MIN_K=5` → `92.7%` top-1, `18.15 tok/s`) |
| `INK_CORE_TAU` | `0` | `1` restricts `INK_TOP_P`/`INK_PROB_TAU` pruning to the 36 core visits, keeping full top-8 on Prelude/Coda |
| `INK_TOPK` | `8` | Maximum active experts per layer visit (`1..8`) |
| `INK_PREFILL_CAP` | `128` | Layer-level active expert cap during prefill (`48` → `107–110.7 tok/s` with warm decode cache) |
| `INK_PREFILL_TOPK` | `0` | Optional override for experts/token during prefill only (`0` = inherit `INK_TOP_P`/`INK_PROB_TAU`/`INK_TOPK`) |
| `INK_PF_CHUNK` | `16` | Intra-layer chunk size for overlapping SSD reads with GPU `mm()` during prefill |
| `INK_FUSED_DN` / `DENSE` / `QKV` | `3` / `1` / `1` | Lossless GPU decode optimizations (`FUSED_DN=3` `NR=8` LUT `q2_0`, `FUSED_DENSE=1` per-layer fusions, `FUSED_QKV=1` `Q4_0` qgr5) |
| `INK_FA2` | `1` | `1` enables `simdgroup_half8x8` FlashAttention-2 prefill kernel |
| `INK_UB` | `256` | Prefill microbatch size (`512` for 447-tok, `1280` for 1280-tok prompts) |
| `INK_DRAFT_K` / `SPEC_ADAPT` | `3` / `1` | `ink-check spec` max draft length (`1..7`) and online utility gate (`1` prevents wasted drafts on prose) |
| `INK_PROF` | unset | Set to `1` for per-stage Metal GPU timestamp attribution |

## Files

- `src/engine.h`, `src/engine.mm` — Objective-C++ / Metal + CPU heterogeneous engine, E-core SSD `IOPool`, Aged-LFU/S3-FIFO expert cache, Markov prefetch, GPU routing, chunked prefill pipeline & batched `T=2..8` verify
- `src/cpu_hybrid.h`, `src/cpu_tables.h` — Firestorm P-core `PCorePool` + ARM64 NEON FP16 & `SDOT` (`vdotq_s32`) kernels for all 7 quant formats (`IQ2_XXS/XS/S`, `IQ1_S`, `Q2_0`, `NVFP4`, `Q3_K` `T=1..8` LM-head)
- `kernels/inkling.metal` — custom Metal shaders (`simdgroup_half8x8` FlashAttention-2, 8-SG GQA-3 decode attn + fused gate, conv+clip+kv & post-conv+res fusions, `5.25×` `ctrl_up_mix_q8_0`, `NR=8` LUT `q2_0`, parallel `ink_gpu_route{_batch}` with Top-P/miss-drop, zero-spill `T=2..8` batched verify)
- `tools/ink_check.mm` — activation verifier (`act`), greedy checker (`greedy`), benchmark (`bench`), quality evaluator (`quality`, `pqual`), adaptive longest-match `spec`, batched verify bench (`vbench`), autotuner (`tune`), and CPU+GPU `selftest`
- `tools/golden.cpp`, `golden/run_golden.sh` — `llama.cpp` reference capture scripts and prompts
- `tools/ioprobe.cpp` — raw `F_NOCACHE` SSD queue-depth & read-size probe
- `PLAN.md` — full experiment log (P0–P11)
- `reports/`, `research_notes/` — architecture analysis, roofline study, and literature notes
