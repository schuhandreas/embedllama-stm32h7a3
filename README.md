# EmbedLlama - llama2.c on STM32H7A3 (TinyStories 260K)

<p align="center">
  <img src="assets/embed_llama.png" width="300" height="300" alt="Embed Llama">
</p>

Llama 2-style transformer inference on an extreme resource-constrained STM32H7A3 MCU.
Derived from [karpathy/llama2.c](https://github.com/karpathy/llama2.c) and currently targeting the TinyStories 260K checkpoint trained on the [TinyStories dataset](https://huggingface.co/datasets/roneneldan/TinyStories); pretrained weights from [karpathy/tinyllamas](https://huggingface.co/karpathy/tinyllamas/tree/main).

**At a glance**
- Target: STM32H7A3ZI (≈1.4 MB RAM / ≈2 MB Flash)
- Model: TinyStories 260K ([llama2.c](https://github.com/karpathy/llama2.c) layout, fp32, `seq_len=512`, `vocab=512`)
- Speed: up to ≈87 tok/s @ 280 MHz CPU clock (end-to-end incl. UART printing; see Performance)
- Key trick: weights are linked into firmware and read in-place from internal Flash (no full copy to RAM)

**TL;DR**
- Download `weights/stories260K.bin` + `weights/tok512.bin` (see `weights/README.md`)
- Build with `cube-cmake` presets, flash, open UART `115200 8N1`
- Type a prompt at `> ` (or leave empty) and watch generation on the MCU
- Demo: see the UART output GIF in the Performance section below

## Contents
- [What this repo is (and is not)](#what-this-repo-is-and-is-not)
- [MCU design approach](#mcu-design-approach)
- [Target hardware and tooling](#target-hardware-and-tooling)
- [Supported model (this firmware)](#supported-model-this-firmware)
- [Quick start (Windows)](#quick-start-windows)
- [Usage](#usage)
- [Optimizations and MCU-specific design details](#optimizations-and-mcu-specific-design-details)
- [Performance](#performance)
- [Repo map](#repo-map)
- [Weights](#weights)
- [Build presets](#build-presets)
- [Limitations](#limitations)
- [Troubleshooting](#troubleshooting)
- [Future work (high level)](#future-work-high-level)
- [Acknowledgments](#acknowledgments)
- [License](#license)
- [Contributing](#contributing)



## What this repo is (and is not)

MCUs are heavily constrained (≈1-2 MB RAM, ≈2 MB Flash, modest clocks) and board bring-up is vendor/part-specific.
So this repo targets **one concrete setup** (STM32H7A3 / NUCLEO-H7A3ZI-Q) and **one concrete model config** (TinyStories 260K) to keep results reproducible.

This project follows the spirit of [llama2.c](https://github.com/karpathy/llama2.c): keep it small, readable, and hackable - but realistic for microcontrollers.

**Not a general port:** this firmware is currently intentionally **hard-locked** to a single checkpoint layout/config and will print an **Expected/Got** mismatch and refuse to run if you flash the wrong weights.

## MCU design approach

**Main idea:** keep large, read-only blobs in Flash; keep only runtime state in RAM.

- **Weights stay in internal Flash** and are accessed in-place (no full memcpy into RAM). The model `.bin` is converted into a linked object and placed in `.rodata` in internal Flash; weights are read in-place via pointers.
- **RAM holds only runtime state**: activations, KV cache, scratch buffers, tokenizer working tables.
- **Static allocation:** fixed-size buffers in AXI SRAM; no `malloc` in the hot path.
- **Context is expensive:** KV cache dominates RAM and grows with `n_layers * seq_len`.

### Highlights

- Flash-resident checkpoint + tokenizer blobs (linked into the firmware).
- AXI SRAM buffers for activations/KV cache; deterministic memory usage.
- Optional CMSIS-DSP dot products + fast-math presets for speed.


## Target hardware and tooling

<p align="center">
  <img src="assets/nucleo.png" width="350" alt="NUCLEO-H7A3ZI-Q">
</p>

**Hardware**
- Board: [NUCLEO-H7A3ZI-Q](https://www.st.com/en/evaluation-tools/nucleo-h7a3zi-q.html)
- MCU: [STM32H7A3ZI](https://www.st.com/en/microcontrollers-microprocessors/stm32h7a3zi.html) (≈**1.4 MB RAM**, **2 MB Flash**)

**Tooling**
- Firmware base: [STM32CubeMX](...) generated HAL project.
  Generated sources are checked in; CubeMX is optional unless you change the `.ioc`.
- Build: `cube-cmake` + Ninja (see `CMakePresets.json`)
- IDE: VS Code + STM32Cube extensions (recommended) or STM32CubeIDE
- Upstream reference: [karpathy/llama2.c](https://github.com/karpathy/llama2.c)


## Supported model (this firmware)

This firmware is intentionally **hard-locked** to the **TinyStories 260K** checkpoint config used by `llama2.c`.
If you flash weights that don’t match, the device prints an **Expected / Got** config summary and refuses to run.

**Expected config**
- `dim=64`, `hidden_dim=172`, `n_layers=5`
- `n_heads=8`, `n_kv_heads=4`
- `vocab_size=512`, `seq_len=512`

Scope note: this repo is a **single-board reference implementation**, not a general multi-checkpoint or multi-target port.


## Quick start (Windows)
( **Linux / macOS / WSL status:** not documented yet for this repo. The build is CMake/presets-based and should be similar, but a clean “from scratch" setup is not validated yet.)
### Prereqs

**Required (to build/flash):**
- Install the official **STM32Cube for VS Code** extension pack (it can fetch/manage the needed CLI tools),
  **or** install **STM32CubeCLT** manually.
  - Provides: Arm GCC toolchain, CMake, Ninja, STM32CubeProgrammer, ST-LINK GDB server, etc.

- **Windows driver note:** If flashing/debugging doesn’t work or no COM port shows up, install the **ST-LINK USB driver** (from STM32CubeProgrammer / CubeCLT install, or via the VS Code “STM32Cube Resources” panel). Also make sure you’re using a **data-capable** USB cable.

**Optional (only if you want to re-generate code / change hardware config):**
- Install **STM32CubeMX**
  - You do **not** need CubeMX as long as you don’t modify the hardware/peripheral configuration (`.ioc`).
    This repo already includes the generated HAL project sources.

### Choose your workflow
- **Recommended:** VS Code + **STM32Cube** extensions (`cube-cmake` workflow)
- **Alternative:** **STM32CubeIDE** (includes CubeMX integration + build/flash/debug GUI)

### 1) Download weights

Download instructions are in `weights/README.md`. Quick commands:

```bash
# wget
wget -O weights/stories260K.bin https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K/stories260K.bin
wget -O weights/tok512.bin https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K/tok512.bin
```

**or** 

```bash
# curl
curl.exe -L -o weights/stories260K.bin https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K/stories260K.bin
curl.exe -L -o weights/tok512.bin https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K/tok512.bin
```

### 2) Build

Option A (recommended: VS Code / CLI via `cube-cmake`):

Configure + build using a preset from `CMakePresets.json`:

```bash
cube-cmake --preset ReleaseFastMathCmsisDsp
cube-cmake --build --preset ReleaseFastMathCmsisDsp
```

The firmware ELF will be at:
- `build/ReleaseFastMathCmsisDsp/llama2c-stm32h7a3.elf`

Option B (STM32CubeIDE):

Open/import `llama2c-stm32h7a3.ioc` in STM32CubeIDE, generate code if prompted, then build.
Only re-generate code if you intentionally changed the .ioc (regeneration can overwrite non-`/* USER CODE */` sections).

### 3) Flash + run

Flash the produced ELF/BIN using your usual STM32 tooling (Directly from within VS Code, STM32CubeProgrammer, STM32CubeIDE, etc.).

Open the board's virtual COM port (ST-LINK VCP) with 115200 baud, 8N1 and reset the board. You should see a banner and an interactive prompt (`> `).

**Optional reference:** third-party VS Code setup and usage walkthrough (helpful; may drift over time):
- https://www.youtube.com/watch?v=DqTffWtD_eY

## Usage

After reset, type a prompt or leave empty, and press Enter. Generation stops when the model emits token id 1 (treated as EOS for this checkpoint/tokenizer) or when the step limit is reached. For this TinyStories checkpoint, token `1` is treated as an end marker in this implementation (matching the reference behavior used for this project).
Default sampling and limits live in `Core/Src/app.c` (temperature, top-p, max tokens, and seeding). To tune inference behavior, adjust `g_temperature`, `g_topp`, `g_story_steps_default`, and `g_seed_override`.

UART settings:
- `115200` baud, `8N1`, no flow control

## Optimizations and MCU-specific design details

- **Full precision:** FP32 model (for now).
- **Flash-only weights and tokenizer:**
  - `weights/stories260K.bin` (**1,056,540 bytes**)
  - `weights/tok512.bin` (**6,227 bytes**)
  
  Both blobs are embedded with `objcopy` into ELF objects; the resulting `.o` files are linked into the firmware and placed in Flash (typically `.rodata`). `llama_init_from_flash()` parses the checkpoint header and points `TransformerWeights` directly into the Flash blob (no memcpy of the checkpoint). The tokenizer blob also stays in Flash, but prompt encoding copies vocab strings and a sorted index into AXI SRAM for speed.
- **Internal Flash (not external QSPI):** "memory-mapped Flash" here refers to the MCU's internal Flash in the normal address space.
- **Static AXI SRAM buffers**: All runtime state activations, KV cache, and scratch static buffers are preallocated in AXI SRAM.
- **No malloc in the hot path**: run state and tokenizer tables are fixed-size static buffers.
- **RoPE tables required**: this firmware expects precomputed `freqs_cos/sin` in the checkpoint blob.
- **Lightweight RNG seed mixing**: uses ticks, cycle counter, and UID for variability (no RTC required).
- **CMSIS-DSP option**: dot products can use `arm_dot_prod_f32`.
- **Fast-math option**: `LLAMA_FAST_MATH` enables more aggressive floating-point optimizations (trades strict IEEE behavior for speed).
- **Cache awareness**: startup microbench compares AXI vs Flash read bandwidth and cached vs uncached behavior.
- **Tokenizer acceleration**: sorted vocab index and vocab strings are copied into AXI SRAM to speed prompt encoding.
- **Fixed-buffer BPE**: no heap allocation, capped prompt sizes for MCU safety.
- **UART-safe output**: printable token filtering and a minimal line editor for terminal use.

Not done yet (performance): `expf`/softmax and parts of RMSNorm still use relatively exact math; replacing them with controlled approximations (e.g., exp approximations / reciprocal-sqrt approximations) can improve throughput further at the cost of small numerical differences.

Below is the resulting memory map. Most RAM usage is runtime state for inference (KV cache, activations, scratch), plus ≈96 KB of AXI SRAM used by the startup throughput microbench. On the Flash side, almost all usage is the TinyStories model blob (**1,056,540 bytes**); the benchmark reuses that mapped blob to measure Flash read performance.
<p align="center">
  <img src="assets/memory_use.png" width="450"
 alt="Embed Llama">
</p>

Approximate RAM breakdown (this firmware, TinyStories 260K; excludes stack/HAL and varies with toolchain/linker):
- KV cache (K+V): ≈640 KB
- Activations/scratch (x/xb/hb/etc.), attention buffer, logits: ≈20 KB
- Tokenizer acceleration tables (vocab copy + sorted index): ≈132 KB
- Startup memory benchmark buffers: ≈96 KB (+ indices)

## Performance

### PC Baseline

For a loose comparison, a fp32 CPU run (llama2.c-style `run.c`) under Ubuntu/WSL achieves **thousands of tok/s** (highly dependent on CPU and compiler flags). In my Ubuntu/WSL setup this was around **≈9400 tok/s**.

<p align="center">
  <img src="assets/llama2c_run_ubuntu.png" width="600"
 alt="Embed Llama">
</p>

### STM32H7A3

The firmware prints a Flash/RAM throughput benchmark on startup to quantify how much slower memory-mapped Flash is compared to AXI SRAM under different cache conditions.

How to read it (high level):
- **cached vs uncached**: shows the impact of the D-cache on both AXI SRAM and memory-mapped Flash.
- **32-bit vs 8-bit loops**: illustrates how access width affects effective bandwidth.
- **random-access**: uses a stride/index pattern to approximate less cache-friendly access.

<p align="center">
  <img src="assets/embed_llama_memory_perf.png" width="700" alt="Startup Flash/RAM throughput benchmark output">
</p>

**AXI SRAM vs internal Flash read bandwidth** (HCLK=280 MHz, ≈48 KB test window; numbers vary with cache/latency/flags)

Even though both are accessed through the core’s system interconnect, **internal Flash reads go through the Flash interface** (can add latency/wait states and is more cache-sensitive), while **AXI SRAM is a direct SRAM target**.

| Access pattern | AXI SRAM | Internal Flash | Flash bandwidth vs AXI |
| --- | ---: | ---: | ---: |
| Sequential (cached, 32-bit) | ≈426 MB/s | ≈357 MB/s | ≈16% lower |
| Sequential (cached, 8-bit)  | ≈89 MB/s  | ≈85 MB/s  | ≈4.5% lower |
| Sequential (uncached, 32-bit) | ≈160 MB/s | ≈154 MB/s | ≈3.8% lower |
| Random (uncached, 32-bit) | ≈75 MB/s  | ≈59 MB/s  | ≈21% lower |

**How to interpret:** sequential streaming from internal Flash can be close to AXI SRAM (especially with D-cache), but **random/uncached access tends to penalize Flash more**, which matters for weight access patterns.

Note: this microbenchmark is intended as a tuning aid, not a rigorous memory-subsystem benchmark. The loops are simple and can be affected by core pipeline effects (e.g., load-use dependency chains), compiler choices, and cache maintenance patterns.

TinyStories inference performance on STM32H7A3, with throughput increasing with optimizations:

| Step | Change (Core / AXI clock) | Peak tok/s |
| ---: | --- | ---: |
| 1 | 64 MHz / 64 MHz, Debug build | 6.5 |
| 2 | 140 MHz / 140 MHz, Debug build | 14.5 |
| 3 | 280 MHz / 280 MHz, Debug build | 29 |
| 4 | 280 MHz / 280 MHz, Release build, Fast-Math compiler opt. | 75 |
| 5 | 280 MHz / 280 MHz, CMSIS-DSP Dot-Products + Fast-Math | 87 |

Notes:
- Throughput is end-to-end (compute + UART printing).
- CMSIS-DSP is currently used only for selected dot products.

Clock terminology (as printed by the firmware in `App_Init()`):
- **SYSCLK**: core/system clock
- **HCLK**: AHB/AXI domain clock that heavily influences AXI SRAM and Flash bandwidth

Static and animated results (UART output, including end-to-end tok/s):

<p align="center">
  <img src="assets/embed_llama_output.png" width="700" alt="Static UART snapshot">
</p>

<p align="center">
  <img src="assets/embed_llama_output.gif" width="700" alt="TinyStories UART output">
</p>

## Repo map

- MCU entry point (CubeMX): [Core/Src/main.c](Core/Src/main.c)
- App logic (interactive loop, perf prints): [Core/Src/app.c](Core/Src/app.c)
- Transformer runtime + loader: [Core/Src/llama_mcu.c](Core/Src/llama_mcu.c), [Core/Src/llama_transformer.c](Core/Src/llama_transformer.c)
- Tokenizer + sampler: [Core/Src/tokenizer_mcu.c](Core/Src/tokenizer_mcu.c), [Core/Src/sampler_mcu.c](Core/Src/sampler_mcu.c)
- Embedded blobs: [weights/](weights/)
- Baseline reference snapshot: [llama2c_reference/](llama2c_reference/)

## Weights

Place these files under `weights/`:

- `weights/stories260K.bin`
- `weights/tok512.bin`

Download instructions are in [weights/README.md](weights/README.md).
The weight/tokenizer binaries are not checked into this repo.
Expected sizes (for a quick sanity check):
- `weights/stories260K.bin`: 1,056,540 bytes
- `weights/tok512.bin`: 6,227 bytes

If `weights/stories260K.bin` and `weights/tok512.bin` are missing, the build (or link step) will fail because the blobs are embedded into the firmware image.

## Train your own weights

Training your own model: the upstream [llama2.c](https://github.com/karpathy/llama2.c) repository includes training utilities (including TinyStories). If you train/export a checkpoint that matches this firmware's hard-locked TinyStories 260K configuration and checkpoint layout, you can swap in your own `weights/stories260K.bin` while keeping the same `tok512.bin` vocabulary.

## Build presets

- CubeMX project file: [llama2c-stm32h7a3.ioc](llama2c-stm32h7a3.ioc)
- CMake presets: [CMakePresets.json](CMakePresets.json)

Typical flow:

1) Configure a preset (for example, Release)
2) Build with Ninja
3) Flash the produced ELF/BIN with your usual STM32 tooling

### Presets (what changes optimization-wise)

All presets use the same MCU flags (`-mcpu=cortex-m7 -mfpu=fpv5-d16 -mfloat-abi=hard`) and link-time size flags (`-ffunction-sections -fdata-sections` + `--gc-sections`).

The main differences are:

- `Debug`
  - Compiler flags: `-O0 -g3`
  - Best for debugging; slowest inference.

- `Release`
  - Compiler flags: `-O3 -g0 -DNDEBUG`
  - Baseline for benchmarking.

- `ReleaseFastMath`
  - Inherits `Release`
  - Enables `LLAMA_FAST_MATH=ON`, adding: `-ffast-math -ffp-contract=fast -fno-math-errno`
  - Faster, but floating-point results may differ slightly from strict IEEE behavior.

- `ReleaseCmsisProbe`
  - Inherits `Release`
  - Enables `LLAMA_CMSIS_DSP_PROBE=ON` to print a small CMSIS-DSP sanity check at boot (verifies headers/linking).
  - Does **not** enable CMSIS-DSP acceleration in the hot path by itself.

- `ReleaseCmsisDsp`
  - Inherits `Release`
  - Enables `LLAMA_USE_CMSIS_DSP=ON` to use CMSIS-DSP in selected hot loops.
  - By default, builds a **minimal** subset of CMSIS-DSP sources (currently only what's needed).

- `ReleaseCmsisDspFull`
  - Inherits `Release`
  - Enables `LLAMA_USE_CMSIS_DSP=ON` + `LLAMA_CMSIS_DSP_FULL=ON`
  - Builds/links the **full** CMSIS-DSP library (more compile time and potentially larger firmware).

- `ReleaseFastMathCmsisDsp`
  - Inherits `ReleaseFastMath`
  - Combines fast-math + CMSIS-DSP acceleration.

Optional CMake flags:

- `-DLLAMA_USE_CMSIS_DSP=ON -DCMSIS_DSP_DIR=.../Drivers/CMSIS/DSP`
- `-DLLAMA_FAST_MATH=ON`

### CMSIS-DSP notes

If you enable `LLAMA_USE_CMSIS_DSP`, ensure `CMSIS_DSP_DIR` points at `Drivers/CMSIS/DSP` from your STM32Cube firmware package checkout so `arm_math.h` and sources can be found.

## Limitations

- Runtime buffers are statically sized for the TinyStories 260K config; larger models require resizing buffers in `Core/Src/llama_mcu.c`.
- Assumes `vocab_size=512` and `seq_len=512` (tokenizer tables and sampler buffers are fixed-size).
- Only supports the embedded TinyStories checkpoint layout used by `llama2.c`; other layouts are not parsed.
- UART-only interactive loop; no batch inference or file-based input/output.
- FP32 only (no quantized path yet).

## Troubleshooting

- No UART output: verify you're connected to the board's virtual COM port (ST-LINK VCP) and using `115200 8N1`, then press reset.
- Boot prints "Unsupported model config": you have the wrong `stories*.bin` for this firmware; download the TinyStories 260K checkpoint described in `weights/README.md`.
- Garbled output: verify terminal settings and that your USB cable/port is stable; generation is UART-print heavy.

## Future work (high level)

- Performance tuning and math approximations where accuracy allows.
- Memory footprint reductions and more flexible buffer sizing.
- Broader MCU/board support and build workflow polish.

## Acknowledgments

Derived from Andrej Karpathy's `llama2.c` / `run.c` (MIT). See [llama2c_reference/](llama2c_reference/) and the repo license/third-party notices for provenance.

Contributions, tuning notes, and benchmark screenshots are welcome.

## License

MIT. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Contributing

Issues and PRs are welcome. If you add optimizations, please include benchmark numbers (tok/s and clock settings).
