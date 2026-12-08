# `audiomax`

Zero-dependency **Zig `0.17.1` + Metal 4.0 (NAX)** audio inference engine for Apple Silicon, launching with full native support for **Stable Audio 3 Medium** (`1.4B` DiT + `SAME-L` 44.1 kHz stereo codec + `T5Gemma` text encoder) and a pluggable multi-model backend/job architecture.

![audiomax v0.1.0 vs Official MLX 0.32.5 Apple M5 Ultra Benchmark](./assets/benchmark.svg)

---

## Measured Performance (`Apple M5 Ultra`, 5-Run Warm Medians)

All measurements were collected on **Apple M5 Ultra** (`64 GPU cores`, `256 GiB` unified memory, macOS `27.2`, Zig `0.17.1`, Metal `4.0`), discarding warmup and recording `median / p95` across `5` runs in [`ledger.jsonl`](./ledger.jsonl) against Stability AI's resident MLX reference (`mlx 0.32.5`, identical prompt, seed, duration, 8 steps, `CFG=1.0`).

| Workload (`44.1 kHz` Stereo) | Official MLX `0.32.5` | **`audiomax` (`fast`)** | **`audiomax` (`fp32`)** | Realtime (`fast`) | vs Official MLX |
|---|---:|---:|---:|---:|---:|
| **5s Text-to-Audio** | `295.9 ms` | **`140.1 ms`** | `156.7 ms` | **`35.7×`** | **`2.11×` faster** |
| **30s Text-to-Audio** | `547.0 ms` | **`369.8 ms`** *(356.8 ms repeat)* | `494.7 ms` | **`81.1×`** *(84.1×)* | **`1.48×` faster** |
| **120s Text-to-Audio** | `1,473.1 ms` | **`1,153.3 ms`** | `1,606.0 ms` | **`104.0×`** | **`1.28×` faster** |
| **15s Audio-to-Audio** | `476.3 ms` | **`320.2 ms`** | `459.1 ms` | **`46.8×`** | **`1.49×` faster** |

*`--codec-precision fast` mirrors MLX's TF32-accelerated GPU matrix products for `SAME-L` (matching MLX's float audio at `1.000000` cosine / `0.000000` relative L2). `--codec-precision fp32` runs strict IEEE FP32 throughout the codec.*

### Stage-Level Wall Breakdown (`audiomax` `fast`, 5-Run Medians)

| Workload | `T5Gemma` | `Encode` | `Prep` *(hoisted)* | `DiT Sample` *(8 steps)* | `SAME-L Decode` | **Total Wall** |
|---|---:|---:|---:|---:|---:|---:|
| **5s T2A** | `3.2 ms` | — | `3.5 ms` | `108.8 ms` | `24.1 ms` | **`140.1 ms`** |
| **30s T2A** | `3.2 ms` | — | `4.8 ms` | `185.0 ms` | `175.1 ms` | **`369.8 ms`** |
| **120s T2A** | `10.9 ms` | — | `5.3 ms` | `579.3 ms` | `547.1 ms` | **`1,153.3 ms`** |
| **15s a2a** | `3.2 ms` | `63.6 ms` | `3.6 ms` | `138.3 ms` | `109.8 ms` | **`320.2 ms`** |

---

## Highlights

- **Zero Python, Zero External Libraries:** Native Zig `0.17.1` + Objective-C Metal bridge (`Metal` + `Foundation` frameworks only), including a pure-Zig SentencePiece BPE tokenizer (`20/20` bit-exact across 5,120 test tokens) and mmap-backed ZIP32/ZIP64 `.npz` weight loader packing weights into 64-byte-aligned unified Metal arenas.
- **Metal 4.0 NAX Tensor Cores (`mpp::tensor_ops::matmul2d`):** Sustains `54.6+ TFLOP/s` FP16 NAX (`257 × 7680 × 1536`) and `18.3+ TFLOP/s` strict FP32 `matmul2d` (`918 × 1536 × 1536`) directly from offset-aware `BufferSlice` arenas.
- **Multi-SIMDgroup Shared-SRAM Differential FlashAttention:** Shares `K`, `K_diff`, and `V` tiles across SIMD groups in `12 KiB` threadgroup SRAM with FP16 probabilities and FP32 accumulation — cutting DiT self-attention **4.58×** (`7.28 → 1.59 ms` / 30s step; `71.16 → 15.92 ms` / 120s step) and cross-attention **4.45×** (`5.42 → 1.22 ms`).
- **Step-Invariant Conditioning Hoisting:** Projects text embeddings, global duration, all 24 layers of normalized Cross-Attention `K / K_diff / V`, and `to_local_embed` **once per generation** rather than recomputing them across all 8 diffusion steps.
- **Zero-Copy `17×51` Differential Sliding-Window Attention (`SAME-L`):** Computes both differential softmax branches directly on contiguous buffers with zero padding/strided copies, paired with uniform-kernel `128/8` chunked decode and exact `sin(πx)` sinusoidal GLU blocks.
- **All SA3 Modes Supported:** Text-to-audio (up to `380s`), CFG + Adaptive Projected Guidance (APG) + negative prompts, Audio-to-Audio (`init_noise_level`), and bit-exact-outside-mask Inpainting / Continuation.
- **Multi-Model Ready Core & Job-Oriented HTTP Server:** Clean `AudioBackend` / `AudioJob` (`advance`/`cancel`) vtable + `ModelRegistry` designed to host both diffusion models (`SA3`) and future autoregressive lyrics-to-song models (`YuE2`) side by side, with async `202` jobs, SSE progress streaming, step-boundary cancellation, bounded WAV caching, and `?sync=true` direct WAV responses.

---

## Numerical Verification (`audiomax verify`)

All `26/26` ReleaseFast unit + HTTP integration tests and end-to-end golden parity gates pass against Stability AI's official MLX reference:

| Verification Gate | Strict `fp32` | `fast` *(MLX TF32)* |
|---|---:|---:|
| **Tokenizer (20 prompts, 5,120 IDs)** | **20/20 bit-exact** | **20/20 bit-exact** |
| **T5Gemma + Conditioner** | `0.00199` rel L2 (`0.999998` cos) | `0.00199` rel L2 (`0.999998` cos) |
| **8-Step DiT Final Latent (replay)** | `0.999938` cosine | `0.999938` cosine |
| **SAME-L Float Audio (`54..323` latents)** | `0.999905` cosine | **`1.000000` cosine** (`0.0` rel L2) |
| **End-to-End 5s Stereo WAV** | **`0.999783` cosine** | **`0.999804` cosine** |
| **Inpainting Preservation** | **Byte-exact outside mask** | **Byte-exact outside mask** |

---

## Quick Start

### 1. Requirements
- Apple Silicon Mac running macOS `27+` (Metal `4.0` / Xcode Command Line Tools)
- Zig `0.17.1` (only needed when building from source; prebuilt macOS arm64 binaries are attached to [GitHub Releases](https://github.com/chillerno1/audiomax/releases))

### 2. Download Weights (Ungated MLX `.npz` Bundle)
Download the four official Stable Audio 3 Medium MLX weight archives from [`stabilityai/stable-audio-3-optimized`](https://huggingface.co/stabilityai/stable-audio-3-optimized) (`6.88 GB` total) into a directory (e.g. `./models`):
- `MLX/t5gemma_f16.npz` (`0.57 GB`)
- `MLX/dit_medium_f16.npz` (`2.91 GB`)
- `MLX/same_l_decoder_f32.npz` (`1.70 GB`)
- `MLX/same_l_encoder_f32.npz` (`1.70 GB`, required for audio-to-audio & inpainting)

### 3. Build & Test
```sh
zig build -Doptimize=ReleaseFast

# Run core, model, and HTTP integration tests
AUDIOMAX_MODELS_DIR=./models zig build test -Doptimize=ReleaseFast
```

### 4. Generate Audio (CLI)
```sh
# Text-to-audio (30s stereo 44.1 kHz WAV)
./zig-out/bin/audiomax generate \
  --models-dir ./models \
  --codec-precision fast \
  --prompt "TrackType: Music, VocalType: Instrumental, Genre: Post-Rock. Atmospheric delayed electric guitars building into a soaring crescendo, 96 BPM." \
  --seconds 30 --steps 8 --seed 42 \
  -o post_rock.wav

# Audio-to-audio variation
./zig-out/bin/audiomax generate \
  --models-dir ./models --codec-precision fast \
  --prompt "Acoustic jazz trio with upright bass and brushed drums" \
  --init-audio post_rock.wav --init-noise-level 0.65 \
  --seconds 15 -o jazz_remix.wav

# Inpainting (regenerate seconds 4..10, keep rest byte-exact)
./zig-out/bin/audiomax generate \
  --models-dir ./models --codec-precision fast \
  --prompt "Explosive drum fill and distorted guitar swell" \
  --inpaint-audio post_rock.wav --inpaint-start 4 --inpaint-end 10 \
  --seconds 30 -o inpainted.wav

# Controlled warm benchmark
./zig-out/bin/audiomax bench --models-dir ./models --codec-precision fast --runs 5
```

#### SA3 adapters

Set `--loras-dir DIR` or `AUDIOMAX_LORAS_DIR` on `info`, `generate`, or `serve`. AudioMax scans this directory and its immediate subdirectories, including symlinks, on each listing and adapter request. Each adapter ID is its filename without `.safetensors`. Use unique filenames across the directory.

Both SA3 models accept native LoRA, DoRA rows (`dora` or `dora-rows`), and `dora-cols`. On the CLI, repeat `--lora ID_OR_PATH[:STRENGTH]` for up to four adapters. HTTP clients use the `name` field with an ID or filename. Strength defaults to 1 and accepts finite values from −2 to 4. Omit the adapters or send an empty array for the original model weights.

```json
{"model":"stable-audio-3-sm-music","prompt":"ambient piano","options":{"loras":[{"name":"my-vibe","strength":0.75}]}}
```

To regenerate adapter parity fixtures, run `scripts/gen_lora_golden.py --sa3-mlx-dir PATH` with the reference MLX environment after generating the medium forward fixtures. Run `zig build test-lora` with `AUDIOMAX_MODELS_DIR` set.

### 5. Run the HTTP Server (`audiomax serve`)
```sh
./zig-out/bin/audiomax serve \
  --models-dir ./models \
  --host 127.0.0.1 --port 8082 \
  --codec-precision fast
```

#### HTTP API Endpoints
- `GET /health` — liveness probe (`{"status":"ok","engine":"audiomax","version":"0.1.0"}`)
- `GET /v1/audio/status` — device name, readiness, active job, queue depth, resident models, and memory budget
- `GET /v1/loras` — current adapter IDs, filenames, model compatibility, and checkpoint metadata
- `GET /v1/models` — capability manifest per registered model (`family`, `sample_rate`, `max_seconds`, `accepted_input_roles`, `supports`, `defaults`)
- `POST /v1/audio/generate` — submits a generation job (`202 Accepted` with `job_id`, `status_url`, `events_url`, `result_url`); pass `?sync=true` or `Accept: audio/wav` to wait and receive raw `audio/wav` bytes directly with `X-AudioMax-*` timing headers
- `GET /v1/audio/jobs/{id}` — current job status, stage, unit progress, and timings
- `GET /v1/audio/jobs/{id}/events` — SSE (`text/event-stream`) live step/chunk progress stream
- `GET /v1/audio/jobs/{id}/result` — completed `audio/wav` download + `X-AudioMax-*` headers
- `DELETE /v1/audio/jobs/{id}` — idempotent cancellation at the next safe step/chunk boundary

Select the YuE2 backbone with `--yue2-quant auto|bf16|q8_0` on `info`, `generate`, or `serve`. The default `auto` prefers `YuE2-RS-FTW-4.6B-BF16.gguf` and falls back to `YuE2-RS-FTW-4.6B-Q8_0.gguf`. Q8_0 keeps AR matrices quantized and expands Sound Flow matrices to BF16 once when loading that tower.

YuE2 accepts `"options":{"cot":"full"}` on `POST /v1/jobs` and `POST /v1/audio/generate`. Use `full` for a chord-annotated score, `melody` for a melody-only score, or `off` to generate codec tokens directly. Omitted `cot` uses the backend default (`full`). For YuE2, `--codec-precision fast` uses FP16 residual convolution operands with FP32 accumulation. The default codec precision is `fp32`.

```sh
# Quick synchronous curl render
curl -sS -X POST "http://127.0.0.1:8082/v1/audio/generate?sync=true" \
  -H "Content-Type: application/json" \
  -H "Accept: audio/wav" \
  -d '{"prompt":"Warm analog synthwave with punchy drums, 118 BPM","seconds":30,"steps":8,"seed":42}' \
  -D - -o synthwave.wav | grep -i x-audiomax
```

---

## Documentation & License

- Architecture & kernel deep dive: [`THEORY.md`](./THEORY.md)
- Build tracks & module layout: [`PLAN.md`](./PLAN.md)
- Raw 5-run benchmark records: [`ledger.jsonl`](./ledger.jsonl)
- License: [MIT](./LICENSE). Stable Audio 3 weights remain governed by Stability AI's model license and Gemma Terms of Use.
