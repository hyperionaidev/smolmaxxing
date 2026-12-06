# 🤏 smolmaxxing

<p align="center"><img src="assets/banner.png" alt="smolmaxxing: run the biggest model you can on the smallest hardware you own. 260K to 80B parameters." width="100%"></p>

<p align="center"><a href="https://hackergit.org/r/hyperionaidev/smolmaxxing"><img src="https://hackergit.org/badge/hyperionaidev/smolmaxxing.svg?style=rank" alt="Hacker News rank via HackerGit" width="250" height="55"></a></p>

<p align="center">🎉 <b>Over 7,000 downloads on <a href="https://huggingface.co/hyperionaidev">Hugging Face</a></b> 🎉<br>
<sub>📰 Featured in <a href="https://tproger.ru/news/proekt-smolmaxxing-zapustil-model-na-80-mlrd-parametrov-na-tele">Tproger</a>, <a href="https://gigazine.net/news/20261113-smolmaxxing/">GIGAZINE</a> and <a href="https://www.techno-edge.net/article/2026/11/23/5790.html">TechnoEdge</a></sub></p>

**Run the biggest language model you can on the smallest hardware you own.**

TV boxes, old phones and tablets, single-board computers and routers all have a CPU, some RAM and flash storage that sit idle most of the day. smolmaxxing finds the biggest model each of them can really run, then pushes it further with custom kernels, careful memory use and weights streamed from flash. Every number in this repo was measured on the device itself.

## Nine devices so far

### 📺 TV Boxes

<table>
<tr>
<td valign="top" width="50%">
<b>📺 Xiaomi TV Box S (3rd Gen)</b><br>
<sub>Amlogic S7D, 4× Cortex-A55<br>1.9 GB RAM (about 1 GB usable) · Android 14, no root</sub><br><br>
Everyday: Qwen3.5-2B at <b>7.7 tok/s</b><br>
Biggest: Ling-mini-2.0, 16B, at <b>5.1 tok/s</b><br><br>
<a href="docs/tv-box.md">Full results →</a>
</td>
<td valign="top" width="50%">
<b>📺 BuzzTV XR4500</b><br>
<sub>Amlogic SM1 (S905X3 class), 4× Cortex-A55, 32-bit<br>2 GB RAM (about 1.3 GB free) · Android 9 (32-bit), no root</sub><br><br>
Everyday: Qwen3-0.6B (Q8_0) at <b>1.7 tok/s</b><br>
Biggest: Qwen3.5-2B at <b>0.4 tok/s</b><br><br>
<a href="docs/buzztv-xr4500.md">Full results →</a>
</td>
</tr>
</table>

### 📱 Tablets & E-Readers

<table>
<tr>
<td valign="top" width="50%">
<b>📱 iPad Air (2013)</b><br>
<sub>Apple A7, 2 cores<br>1 GB RAM (about 700 MB usable) · iOS 12.5.7, jailbroken</sub><br><br>
Everyday: Bonsai-1.7B (1-bit) at <b>24-26 tok/s</b><br>
Biggest: Ling-mini-2.0, 16B, at <b>2.6-4.5 tok/s</b><br><br>
<a href="ipad-air/README.md">Full results →</a>
</td>
<td valign="top" width="50%">
<b>📖 Kindle Paperwhite 3 (2015)</b><br>
<sub>NXP i.MX6 SoloLite, 1× Cortex-A9, 32-bit<br>512 MB RAM (about 440 MB free) · Jailbroken, own Alpine Linux userspace</sub><br><br>
Everyday: SmolLM2-135M at <b>1.7 tok/s</b><br>
Biggest: Bonsai-4B (1-bit) at <b>0.03 tok/s</b>, from flash<br><br>
<a href="docs/kindle.md">Full results →</a>
</td>
</tr>
</table>

### 📲 Phones

<table>
<tr>
<td valign="top" width="50%">
<b>📲 OnePlus Nord CE 2 (2022)</b><br>
<sub>MediaTek Dimensity 900, 2× Cortex-A78 + 6× A55<br>7.4 GB RAM (about 3 GB free) · Android 13, no root</sub><br><br>
Everyday: Qwen3.6-35B-A3B at <b>4.9-5.7 tok/s</b><br>
Biggest: Qwen3-Next-80B-A3B at <b>2.6-3.1 tok/s</b><br><br>
<a href="docs/phone.md">Full results →</a>
</td>
<td valign="top" width="50%">
<b>📲 Samsung Galaxy S24 Ultra (2024)</b><br>
<sub>Snapdragon 8 Gen 3, 1× Cortex-X4 + 5× A720 + 2× A520<br>12 GB RAM, 3.0 GB RSS for server + model · Android 17</sub><br><br>
Everyday: Qwen3.6-35B-A3B at <b>12-16 tok/s</b><br>
Biggest: the same 35B MoE, from the phone GGUF (12.3 GB)<br><br>
<a href="https://github.com/hyperionaidev/smolmaxxing/issues/13">Submission →</a> · <a href="https://github.com/drqebas-crypto/phone-giant">setup scripts</a><br>
<sub>Submitted by <a href="https://github.com/drqebas-crypto">drqebas-crypto</a></sub>
</td>
</tr>
<tr>
<td valign="top" width="50%">
<b>📲 Infinix GT 20 Pro (2024)</b><br>
<sub>MediaTek Dimensity 8200 Ultimate, 1× Cortex-A78 + 3× A78 + 4× A55<br>8 GB RAM · XOS 16.3.0</sub><br><br>
Everyday: Qwen3.6-35B-A3B at <b>3.1 tok/s</b><br>
Biggest: the same 35B MoE, from the phone GGUF (no log yet)<br><br>
<a href="https://github.com/hyperionaidev/smolmaxxing/issues/14">Submission →</a><br>
<sub>Submitted by <a href="https://github.com/kouunbliss319">kouunbliss319</a></sub>
</td>
<td valign="top" width="50%">
<b>📲 Realme 5 Pro (2019)</b><br>
<sub>Snapdragon 710, 2× Kryo 360 (A76-class) + 6× A55, no dotprod<br>6 GB RAM (about 3.3 GB free) · Android 10, no root</sub><br><br>
Everyday: Qwen3-0.6B (Q8_0) at <b>14.6 tok/s</b><br>
Biggest: Qwen3-1.7B (Q8_0) at <b>5.7 tok/s</b><br><br>
<a href="docs/realme-5pro.md">Full results →</a>
</td>
</tr>
</table>

### 💻 Laptops

<table>
<tr>
<td valign="top" width="100%">
<b>💻 MacBook Pro (M1, 2020)</b><br>
<sub>Apple M1, 8-core CPU (4P+4E) + AMX + 8-core GPU (68.25 GB/s)<br>8 GB unified RAM · macOS, custom Metal + NEON + AMX engine + OpenAI API</sub><br><br>
Decode: Qwen4-35B-A3B at <b>21.08 tok/s</b> · Inkling-2-Mini (26.4B) at <b>17.3–18.8 tok/s</b> (<b>18.0 tok/s</b> @ 16K ctx via <code>Q8_0</code> KV; <b>20.6–22.2 tok/s</b> fast/spec)<br>
Prefill: <b>124.8–130.9 tok/s</b> Hybrid + <b>AMX + MTLIO</b> (<b>-71%</b> SSD I/O, <b>139.0 tok/s</b> peak), live <code>smol-server</code> + LibreChat (LaTeX, Python plots &amp; Web MCP)<br><br>
<a href="https://github.com/hyperionaidev/smol-metal">Hosted in smol-metal →</a> · <a href="https://github.com/hyperionaidev/smol-metal/tree/main/legacy/inkling-metal">legacy inkling-metal</a>
</td>
</tr>
</table>

The TV box and the iPad run 8B and 16B mixture-of-experts models on about 1 GB of RAM, and the phone runs 35B and 80B ones with about 3 GB free. They all keep only part of each model in memory and read the rest from flash as it's needed. The BuzzTV box, measured by a contributor, is the first 32-bit device: the same cores as the Xiaomi box, but a 32-bit Android that rules out the arm64-only kernels. The Kindle runs a chatbot and a coding assistant on one 32-bit Cortex-A9 with 512 MB of RAM. The Realme 5 Pro, also measured by a contributor, is the first device without the dot-product extension: its A76-class cores carry fp16 but not dotprod, so it runs the plain-NEON build and its numbers show what that costs. Two more contributors ran the phone's 35B mixture-of-experts on their own phones: a Galaxy S24 Ultra on a Snapdragon 8 Gen 3 at 12-16 tok/s, the fastest 35B run here ([drqebas-crypto](https://github.com/drqebas-crypto)), and an Infinix GT 20 Pro at 3.1 tok/s ([kouunbliss319](https://github.com/kouunbliss319)). Device #9, an 8 GB Apple M1 MacBook Pro, runs both **Qwen4-35B-A3B** (at **21.08 tok/s** decode) and Thinking Machines Lab's 26.4B looped MoE (`Inkling-2-Mini`) in our standalone heterogeneous Objective-C++/Metal + ARM64 NEON/SDOT + Apple AMX engine, now hosted in its dedicated repository [**hyperionaidev/smol-metal**](https://github.com/hyperionaidev/smol-metal) (with the original `inkling-metal` engine archived under [`legacy/inkling-metal/`](https://github.com/hyperionaidev/smol-metal/tree/main/legacy/inkling-metal)) across all 8 CPU cores + 8 GPU cores at **17.3–18.8 tok/s high-quality (90–94% top-1) decode** (up to **20.6–22.2 tok/s** with `vcfg_fast` / speculative decoding, plus native Metal `DSpark` at **4.00 tok/step** pure prose) and **130.9 tok/s Core-pinned Hybrid prefill** (**139.0 tok/s** peak) with experts streamed from SSD—served live to **LibreChat** via its zero-dependency OpenAI-compatible HTTP server (`smol-server`).

The chart below compares the two 1 GB devices size class by size class; the phone plays in a bigger league, and its results are in [docs/phone.md](docs/phone.md).

<p align="center"><img src="assets/devices.svg" width="760" alt="Best generation speed per size class on the two 1 GB devices: 2B class TV 7.7 (Qwen3.5-2B) vs iPad 23.7 (Bonsai-1.7B, 1-bit); 4B 4.3 vs 9.4; 8B dense 5.2 vs 0.08; 8B MoE 7.2 vs 3.5; 16B MoE 5.1 vs 4.5 with the same cache bias"></p>

More devices (single-board computers, routers, more phones) are coming. The techniques aren't tied to one box: the 1-bit kernel needs only basic NEON, and the flash streaming works on any Linux or Android device with more model than RAM.

**Got a small device?** Run a model on it and [submit your numbers](CONTRIBUTING.md#submit-your-device): we'll add them to the results.

<p align="center"><img src="screenshots/llmui_05_stream.png" width="720" alt="The live token-stream page served by llama-server on the TV box"></p>

## How it works

Most of the devices run on a patch over [llama.cpp](https://github.com/ggml-org/llama.cpp), while the 8 GB Apple M1 uses our standalone heterogeneous Objective-C++/Metal + ARM64 NEON/SDOT + Apple AMX engine hosted in [**hyperionaidev/smol-metal**](https://github.com/hyperionaidev/smol-metal) (legacy `inkling-metal` archived at [`legacy/inkling-metal/`](https://github.com/hyperionaidev/smol-metal/tree/main/legacy/inkling-metal)) across all 8 CPU cores and 8 GPU cores. The main ideas:

- **Kernels built for the chip.** A 1-bit lookup-table kernel, repacked 2-bit and ternary formats for the Cortex-A55, and versions of them for the A7, which has no dot-product instructions.
- **Less RAM per model.** Most of a small model's vocabulary is rarely used, so we drop those output rows. On the TV, a "headless" mode also stops the launcher and Google services while a model runs.
- **Experts paged from flash.** A mixture-of-experts model only uses a few experts per token. We keep the popular ones in RAM, read the others from flash on demand and prefetch the next layer's. This is how 8B and 16B models run on 1 GB, and 35B and 80B models on a phone.
- **Streaming for dense models** bigger than RAM, at the flash's full speed.

[docs/how-it-works.md](docs/how-it-works.md) has every technique with its measured gain.

## Try it

The quickest start is a ready-made model file from Hugging Face. The TV box and iPad files need the patched llama.cpp (stock llama.cpp can't load their pruned heads); the phone files load anywhere, but their speeds need the patch's expert pager.

- **TV box or another ARMv8.2 Android device:** [docs/tv-box-setup.md](docs/tv-box-setup.md)
- **Chat on the TV itself, offline:** the SmolChat app starts the model server at every boot and opens the chat from the TV home screen, with no computer or internet: [docs/tv-box-setup.md](docs/tv-box-setup.md#offline-chat-on-the-tv-itself)
- **32-bit ARM (armv7) Android device:** [docs/buzztv-xr4500.md](docs/buzztv-xr4500.md#build)
- **Jailbroken iPad on iOS 12:** [ipad-air/README.md](ipad-air/README.md#run-it)
- **Android phone with 8 GB of RAM:** [Qwen3.6-35B-A3B](https://huggingface.co/hyperionaidev/Qwen3.6-35B-A3B-phone-GGUF) (12.3 GB) and [Qwen3-Next-80B-A3B](https://huggingface.co/hyperionaidev/Qwen3-Next-80B-A3B-phone-GGUF) (27.6 GB, two files), set up as in [docs/phone.md](docs/phone.md#running-it).
- **ARM device without the dot-product extension** (`asimddp` missing from `/proc/cpuinfo`): [docs/realme-5pro.md](docs/realme-5pro.md)
- **8 GB Apple M1 Mac (custom Metal + NEON + AMX MoE engine + OpenAI API for LibreChat):** hosted externally in [**hyperionaidev/smol-metal**](https://github.com/hyperionaidev/smol-metal) (with the original `inkling-metal` engine archived under [`legacy/inkling-metal/`](https://github.com/hyperionaidev/smol-metal/tree/main/legacy/inkling-metal)) — runs Qwen4-35B-A3B at 21.08 tok/s decode and Inkling-2-Mini (26.4B looped MoE) at 17.3–18.8 tok/s decode / 130.9 tok/s Core-pinned Hybrid prefill (`smol-server` on `:8080/v1`, ready for LibreChat)
- **All model files and how to rebuild them:** [docs/models.md](docs/models.md)

## Read more

| Page | What's in it |
|---|---|
| [docs/tv-box.md](docs/tv-box.md) | device #1: every model run on the TV box, speed and quality |
| [ipad-air/README.md](ipad-air/README.md) | device #2: the iPad Air results, setup and scripts |
| [docs/phone.md](docs/phone.md) | device #3: the OnePlus phone, from 16B to an 80B model |
| [docs/buzztv-xr4500.md](docs/buzztv-xr4500.md) | device #4: a 32-bit Android TV box, submitted by a contributor |
| [docs/kindle.md](docs/kindle.md) | device #5: a jailbroken Kindle Paperwhite 3 on one Cortex-A9, and an fp16 fix for llama.cpp on older 32-bit Arm |
| [docs/realme-5pro.md](docs/realme-5pro.md) | device #6: an Android phone whose A76-class cores lack the dot-product extension, and what that costs |
| [hyperionaidev/smol-metal](https://github.com/hyperionaidev/smol-metal) ([legacy/inkling-metal](https://github.com/hyperionaidev/smol-metal/tree/main/legacy/inkling-metal)) | device #9 (hosted in dedicated repo): standalone heterogeneous Metal + ARM64 NEON/SDOT + Apple AMX engine & OpenAI-compatible `smol-server` (LibreChat-ready) running Qwen4-35B-A3B at 21.08 tok/s and Inkling-2-Mini (26.4B) at 17.3–18.8 tok/s decode & 130.9 tok/s prefill on an 8 GB M1 |
| [docs/how-it-works.md](docs/how-it-works.md) | the kernels, memory tricks, expert pager and streaming engine |
| [docs/models.md](docs/models.md) | downloads for all three devices, rebuild targets and checksums |
| [docs/lessons.md](docs/lessons.md) | what we learned, including what didn't work |
| [EXPERIMENT.md](EXPERIMENT.md) | the full lab notebook: 171 experiments, failures included |

## What's in the repo

| Path | What |
|---|---|
| `patches/` | every change to llama.cpp for the TV box and the phone (the iPad's patch is in `ipad-air/patches/`) |
| `tools/` | model rebuilding, GGUF rewriting, benchmarks and kernel checks |
| `tv-llm-ui/` | the live token-stream chat page, its launchers, and `android/`: the SmolChat TV app that runs it offline from boot |
| `ipad-air/` | device #2: iOS 12 build, `smolchat`, deploy and benchmark scripts |
| `bench/` | every chat benchmark (`results.jsonl`) and the raw logs |
| `data/` | vocabulary lists and evaluation texts |
| `tiny-llm-web/` | the first experiment: a 260K-parameter story model |
| `zigcc/` | zig wrappers for cross-compiling static aarch64 binaries |
| `zigcc32/` | the same for 32-bit ARM (armv7) devices |
| `kindle/` | device #5: the Kindle build, the fp16 patch and the benchmark scripts |

> **Note:** The Apple Silicon Metal engine (`inkling-metal/`) has been moved out of this repository into its dedicated generalized repository [**hyperionaidev/smol-metal**](https://github.com/hyperionaidev/smol-metal) (with the original Inkling engine preserved under [`legacy/inkling-metal/`](https://github.com/hyperionaidev/smol-metal/tree/main/legacy/inkling-metal)).

## Similar projects

Other people running language models on hardware that was never meant for them:

| Project | Hardware | What it runs |
|---|---|---|
| [On-chip LLM on a KV260](https://www.mikeayles.com/blog/on-chip-llm-kv260/) | AMD Kria KV260 FPGA ($250) | a 3.16M-parameter INT4 transformer held entirely in on-chip memory, about 60K tok/s |
| [ps2-llm](https://github.com/xaskasdf/ps2-llm) | PlayStation 2 (294 MHz MIPS, 32 MB RAM) | a 10M-parameter instruct model |
| [iiama2.c](https://github.com/brysontang/iiama2.c) | Nintendo Wii (729 MHz PowerPC, 88 MB RAM) | llama2.c with stories15M, 61.9 tok/s on the GPU |
| [esp32-ai](https://github.com/slvDev/esp32-ai) | ESP32-S3 microcontroller | a 28.9M-parameter model at about 9.9 tok/s |
| [go-pherence](https://github.com/rcarmo/go-pherence) | CPUs with AVX2, NEON or RVV, and NVIDIA GPUs | pure-Go inference for language, speech and vision models |
| [Ryan Seddon on X](https://x.com/ryanseddon/status/2088151404024344870) | Sega Dreamcast, via Windows CE | a language model running under the Dreamcast's Windows CE |

## Star History

<a href="https://www.star-history.com/?repos=hyperionaidev%2Fsmolmaxxing&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=hyperionaidev/smolmaxxing&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=hyperionaidev/smolmaxxing&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=hyperionaidev/smolmaxxing&type=date&legend=top-left" />
 </picture>
</a>

## License

[MIT](LICENSE). The llama.cpp patches are derivatives of [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT). Model weights keep their own licenses, and the evaluation texts are Wikipedia excerpts (CC BY-SA 4.0).

## Credits

Built on [llama.cpp](https://github.com/ggml-org/llama.cpp) and [llama2.c](https://github.com/karpathy/llama2.c). Models from [Qwen](https://huggingface.co/Qwen), [Thinking Machines Lab](https://huggingface.co/thinkingmachines) (Inkling-2-Mini), [unsloth](https://huggingface.co/unsloth) (GGUFs and importance matrices), [PrismML](https://huggingface.co/prism-ml) (Bonsai), [inclusionAI](https://huggingface.co/inclusionAI) (Ling-mini-2.0), [tablinum](https://huggingface.co/tablinum) (Moon-Beam), [bartowski](https://huggingface.co/bartowski) and [mradermacher](https://huggingface.co/mradermacher) (GGUFs), Google (Gemma) and [stories260K](https://huggingface.co/karpathy/tinyllamas). The iPad is jailbroken with [Amethyst](https://github.com/staturnzz/amethyst). The banner uses [Archivo](https://fonts.google.com/specimen/Archivo) (SIL OFL) and is rendered by `tools/banner/render.sh`. The 🤏 logo is the pinching-hand emoji from Google's [Noto Emoji](https://github.com/googlefonts/noto-emoji) (Apache 2.0).
