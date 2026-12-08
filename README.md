# `audiomax`

Zero-dependency **Zig `0.17.1` + Metal 4.0 (NAX)** multi-model audio inference engine for Apple Silicon — supporting **Stable Audio 3 Medium**, **Stable Audio 3 Small-Music** (with native LoRA & DoRA adapters), and **YuE2-RS-FTW-4.6B** (`BF16` and native `Q8_0` lyrics-to-song) behind a unified CLI and job-oriented HTTP server.

![audiomax Stable Audio 3 Medium vs Official MLX 0.32.5 Apple M5 Ultra Benchmark](./assets/benchmark.svg)

![audiomax YuE2-RS-FTW-4.6B Apple M5 Ultra Optimization Benchmark](./assets/yue2-benchmark.svg)

---

## Supported Models

| Model ID | Family | Audio Format | Max Length | Key Capabilities |
|---|---|---|---:|---|
| **`stable-audio-3-medium`** | Diffusion (`1.4B` DiT + `SAME-L` + `T5Gemma`) | `44.1 kHz` Stereo | `380 s` | T2A, Audio-to-Audio, byte-exact Inpainting, CFG + APG, negative prompt, native LoRA/DoRA |
| **`stable-audio-3-sm-music`** | Diffusion (Small-Music DiT + `SAME-S` + `T5Gemma`) | `44.1 kHz` Stereo | `380 s` | Fast music T2A, CFG + APG, negative prompt, native LoRA/DoRA |
| **`yue2-rs-ftw-4.6b`** | Autoregressive + Flow (`4.6B` `BF16` / `Q8_0` + `RS-x3` VAE) | `48 kHz` Stereo | `480 s` | Lyrics-to-song, dual CFG (audio + lyrics), per-request CoT (`full` / `melody` / `off`), resident tower caching |

---

## Measured Performance (`Apple M5 Ultra`)

All measurements were collected on **Apple M5 Ultra** (`64 GPU cores`, `256 GiB` unified memory, macOS `27.2`, Zig `0.17.1`, Metal `4.0`).

### Stable Audio 3 Medium (`44.1 kHz` Stereo, 5-Run Warm Medians)

Measured against Stability AI's resident MLX reference (`mlx 0.32.5`, identical prompt, seed, duration, 8 steps, `CFG=1.0`, recorded in [`ledger.jsonl`](./ledger.jsonl)):

| Workload (`44.1 kHz` Stereo) | Official MLX `0.32.5` | **`audiomax` (`fast`)** | **`audiomax` (`fp32`)** | Realtime (`fast`) | vs Official MLX |
|---|---:|---:|---:|---:|---:|
| **5s Text-to-Audio** | `295.9 ms` | **`140.1 ms`** | `156.7 ms` | **`35.7×`** | **`2.11×` faster** |
| **30s Text-to-Audio** | `547.0 ms` | **`369.8 ms`** *(356.8 ms repeat)* | `494.7 ms` | **`81.1×`** *(84.1×)* | **`1.48×` faster** |
| **120s Text-to-Audio** | `1,473.1 ms` | **`1,153.3 ms`** | `1,606.0 ms` | **`104.0×`** | **`1.28×` faster** |
| **15s Audio-to-Audio** | `476.3 ms` | **`320.2 ms`** | `459.1 ms` | **`46.8×`** | **`1.49×` faster** |

*`--codec-precision fast` mirrors MLX's TF32-accelerated GPU matrix products for `SAME-L` (`1.000000` cosine / `0.000000` relative L2 vs MLX). `--codec-precision fp32` runs strict IEEE FP32 throughout the codec.*

#### SA3 Medium Stage-Level Wall Breakdown (`fast`, 5-Run Medians)

| Workload | `T5Gemma` | `Encode` | `Prep` *(hoisted)* | `DiT Sample` *(8 steps)* | `SAME-L Decode` | **Total Wall** |
|---|---:|---:|---:|---:|---:|---:|
| **5s T2A** | `3.2 ms` | — | `3.5 ms` | `108.8 ms` | `24.1 ms` | **`140.1 ms`** |
| **30s T2A** | `3.2 ms` | — | `4.8 ms` | `185.0 ms` | `175.1 ms` | **`369.8 ms`** |
| **120s T2A** | `10.9 ms` | — | `5.3 ms` | `579.3 ms` | `547.1 ms` | **`1,153.3 ms`** |
| **15s a2a** | `3.2 ms` | `63.6 ms` | `3.6 ms` | `138.3 ms` | `109.8 ms` | **`320.2 ms`** |

---

### YuE2-RS-FTW-4.6B (`48 kHz` Stereo Lyrics-to-Song, Dual-CFG `2.4 / 1.6`)

Full 3-stage pipeline (**38-layer causal AR** → **38-layer noncausal Sound Flow** → **tiled SnakeBeta Stereo VAE**), measured with verse+chorus lyrics and seed `42`:

| Workload | Weights / Codec | `AR Score` | `AR Music` | `Sound Flow` | `VAE Decode` | **Total Wall** | Realtime |
|---|---|---:|---:|---:|---:|---:|---:|
| **30s Full CoT** *(baseline, warm)* | `BF16` / `fp32` | `6.68 s` | `9.51 s` | `3.30 s` | `0.61 s` | `20.10 s` | `1.49×` |
| **30s Full CoT** *(optimized, warm)* | `BF16` / `fast` | `5.07 s` | `5.57 s` | `2.37 s` | `0.13 s` | `13.14 s` | `2.28×` |
| **30s Full CoT** *(optimized, warm)* | **`Q8_0` / `fast`** | `3.71 s` | `4.29 s` | `2.37 s` | `0.11 s` | **`10.49 s`** | **`2.86×`** |
| **30s CoT Off** *(baseline, CLI)* | `BF16` / `fp32` | — | `9.22 s` | `3.13 s` | `1.14 s` | `13.50 s` | `2.22×` |
| **30s CoT Off** *(48 steps, warm)* | **`Q8_0` / `fast`** | — | `3.77 s` | `2.21 s` | `0.11 s` | **`6.09 s`** | **`4.92×`** |
| **30s Draft** *(CoT off, 24 steps, warm)* | **`Q8_0` / `fast`** | — | `3.78 s` | `1.14 s` | `0.11 s` | **`5.03 s`** | **`5.97×`** |
| **120s Full Render** *(3,000 frames, warm)* | **`Q8_0` / `fast`** | — | `15.57 s` | `11.41 s` | `0.39 s` | **`27.38 s`** | **`4.38×`** |

- **AR 3-Stream Decode (`1,500` KV rows):** `84.3 → 147.5 tok/s` (**`BF16`**, byte-exact) → **`197.3 tok/s`** (**`Q8_0`**, `261–274 tok/s` at short context; up to `882–1,082 GB/s` isolated split-plane `Q8_0` GEMV throughput).
- **Sound Flow (`120s` / `3,000` frames):** `316.9 → 235.8 ms/step` (`-25.0%` sampling time, bit-exact) via direct device K/V attention, single-dispatch QKV, and fused BF16 SwiGLU.
- **YuE2 VAE Decode (`120s`, 6 tiles):** `1,273 → 827 ms` GPU (`1.54×`, byte-exact `fp32`) → **`358 ms` GPU** (`3.56×` in `fast`, **61.4–67.8 dB** WAV SNR).
- **Resident 3-Tower Caching:** Retains AR + Flow + VAE warm across server requests (`9.32 GiB` in `BF16`, **`6.70 GiB`** in `Q8_0`), cutting warm tower init from `1,320 ms → 0 ms` while automatically swapping sequentially under tight `--memory-cap-mib` limits.

---

## Highlights

- **Zero Python, Zero External Libraries:** Compiles to a single stripped arm64 binary (`audiomax`) + precompiled Metal 4.0 shader library (`audiomax.metallib`), linking only Apple's `Foundation` and `Metal` frameworks.
- **Metal 4.0 NAX Tensor Core Kernels:** Uses `mpp::tensor_ops::matmul2d` for FP16/BF16/FP32 GEMMs, fused `QKV` and `GLU` / `SwiGLU` projections, multi-SIMDgroup Differential FlashAttention (SA3), direct device K/V attention (YuE2 Flow), and split-plane aligned `Q8_0` decode GEMVs.
- **Step-Invariant Conditioning Hoisting (SA3):** Projects text embeddings, global duration, all 24 layers of normalized Cross-Attention `K / K_diff / V`, and `to_local_embed` once per generation.
- **Native SA3 LoRA & DoRA Adapters:** Runtime merging of up to four `.safetensors` LoRA, `dora`/`dora-rows`, and `dora-cols` adapters on both SA3 Medium and Small-Music without touching base weights on disk.
- **Zero-Copy `17×51` Differential SWA (`SAME-L`):** Computes both differential softmax branches directly on contiguous buffers with exact `sin(πx)` sinusoidal GLU blocks and uniform-kernel chunked decode up to `380s`.
- **Job-Oriented Multi-Model HTTP Server:** Hosts diffusion (`SA3`) and autoregressive (`YuE2`) models side by side with LRU residency management, async `202` jobs, SSE progress streaming, step-boundary cancellation, bounded WAV caching, and `?sync=true` direct WAV responses.

---

## Numerical Verification

All **70/70** ReleaseFast unit, kernel, parity, and HTTP integration tests pass across all three models:

| Verification Gate | Strict / Default Mode | Fast / Quantized Mode |
|---|---|---|
| **SA3 Tokenizer (20 prompts, 5,120 IDs)** | **20/20 bit-exact** | **20/20 bit-exact** |
| **SA3 T5Gemma + Conditioner** | `0.00199` rel L2 (`0.999998` cos) | `0.00199` rel L2 (`0.999998` cos) |
| **SA3 8-Step DiT Final Latent (replay)** | `0.999938` cosine | `0.999938` cosine |
| **SA3 SAME-L Float Audio (`54..323` latents)** | `0.999905` cosine | **`1.000000` cosine** (`0.0` rel L2) |
| **SA3 End-to-End 5s Stereo WAV** | **`0.999783` cosine** | **`0.999804` cosine** |
| **SA3 Inpainting Preservation** | **Byte-exact outside mask** | **Byte-exact outside mask** |
| **YuE2 BF16 AR + Flow + FP32 VAE** | **Byte-identical WAVs** (`0` max PCM delta vs baseline) | **61.4–67.8 dB SNR** (`0.9999996+` cos, `fast` VAE) |
| **YuE2 Native `Q8_0` vs `BF16`** | — | **5/5 ranked top-5** across all 3 CFG branches (`0.999993+` logit cos), `0.9999565` 48-step Flow latent cos |

---

## Quick Start

### 1. Requirements
- Apple Silicon Mac running macOS `27+` (Metal `4.0` / Xcode Command Line Tools)
- Zig `0.17.1` (only needed when building from source; prebuilt macOS arm64 binaries are attached to [GitHub Releases](https://github.com/chillerno1/audiomax/releases))

### 2. Download Weights

#### Stable Audio 3 Medium / Small-Music (`.npz` MLX Bundles)
Download from [`stabilityai/stable-audio-3-optimized`](https://huggingface.co/stabilityai/stable-audio-3-optimized) into `./models`:
- Shared text encoder: `MLX/t5gemma_f16.npz` (`0.57 GB`)
- **Medium (`stable-audio-3-medium`):** `MLX/dit_medium_f16.npz` (`2.91 GB`), `MLX/same_l_decoder_f32.npz` (`1.70 GB`), `MLX/same_l_encoder_f32.npz` (`1.70 GB`, for a2a & inpainting)
- **Small-Music (`stable-audio-3-sm-music`):** `MLX/dit_small_music_f16.npz`, `MLX/same_s_decoder_f32.npz`

#### YuE2-RS-FTW-4.6B (GGUF Checkpoints)
Download from [`goldhub/YuE2-RS-FTW-4.6B`](https://huggingface.co/goldhub/YuE2-RS-FTW-4.6B) into `./yue2-models`:
- Backbone (one or both): `YuE2-RS-FTW-4.6B-BF16.gguf` (`9.18 GB`) and/or `YuE2-RS-FTW-4.6B-Q8_0.gguf` (`4.88 GB`)
- Stereo VAE decoder: `YuE2-VAE-RS-x3_v1-F32.gguf` (`0.80 GB`)

### 3. Build & Test
```sh
zig build -Doptimize=ReleaseFast

# Run full test suite (70 tests across SA3, YuE2, LoRA, and HTTP server)
AUDIOMAX_MODELS_DIR=./models AUDIOMAX_YUE2_DIR=./yue2-models zig build test -Doptimize=ReleaseFast
```

### 4. Generate Audio (CLI)
```sh
# Stable Audio 3 Medium — 30s stereo 44.1 kHz WAV
./zig-out/bin/audiomax generate \
  --models-dir ./models --codec-precision fast \
  --prompt "TrackType: Music, VocalType: Instrumental, Genre: Post-Rock. Atmospheric delayed electric guitars building into a soaring crescendo, 96 BPM." \
  --seconds 30 --steps 8 --seed 42 \
  -o post_rock.wav

# Stable Audio 3 Small-Music with LoRA/DoRA adapter
./zig-out/bin/audiomax generate \
  --models-dir ./models --loras-dir ./loras --codec-precision fast \
  --model stable-audio-3-sm-music --lora my-vibe:0.75 \
  --prompt "Warm ambient piano with tape flutter" \
  --seconds 30 --seed 42 -o ambient.wav

# Audio-to-audio variation & byte-exact-outside-mask inpainting (SA3 Medium)
./zig-out/bin/audiomax generate \
  --models-dir ./models --codec-precision fast \
  --prompt "Acoustic jazz trio with upright bass and brushed drums" \
  --init-audio post_rock.wav --init-noise-level 0.65 \
  --seconds 15 -o jazz_remix.wav

./zig-out/bin/audiomax generate \
  --models-dir ./models --codec-precision fast \
  --prompt "Explosive drum fill and distorted guitar swell" \
  --inpaint-audio post_rock.wav --inpaint-start 4 --inpaint-end 10 \
  --seconds 30 -o inpainted.wav

# YuE2-RS-FTW-4.6B — 48 kHz stereo vocals + music (native Q8_0 + fast VAE)
./zig-out/bin/audiomax generate \
  --model yue2-rs-ftw-4.6b \
  --yue2-dir ./yue2-models --yue2-quant q8_0 --codec-precision fast \
  --prompt "synthwave pop, female vocals, crisp drums, warm analog bass, 120 bpm" \
  --lyrics $'[verse]\nNeon rain across the glass tonight\nCity humming in the silver light\n[chorus]\nHold the rhythm till the morning comes' \
  --seconds 30 --steps 48 --cot full --seed 42 \
  -o synthwave_song.wav

# Controlled warm SA3 benchmark
./zig-out/bin/audiomax bench --models-dir ./models --codec-precision fast --runs 5
```

#### YuE2 Quantization, CoT & Codec Precision
- **`--yue2-quant auto|bf16|q8_0`** (`info`, `generate`, `serve`): `auto` (default) prefers `YuE2-RS-FTW-4.6B-BF16.gguf` and falls back to `YuE2-RS-FTW-4.6B-Q8_0.gguf`. `q8_0` runs AR natively on split-plane `Q8_0` weights and expands Sound Flow matrices to BF16 once on tower load (`~6.7 ms` GPU).
- **`--cot full|melody|off`** (CLI or per-request HTTP `"options":{"cot":"..."}`): `full` (default) generates a chord-annotated ABC score before audio tokens; `melody` generates a melody-only score; `off` skips score planning for faster drafts.
- **`--codec-precision fp32|fast`**: For YuE2, `fp32` (default) runs strict IEEE FP32 throughout the SnakeBeta VAE; `fast` uses FP16 residual convolution operands with FP32 accumulation (`3.56×` GPU speedup, `61–68 dB` SNR).

#### SA3 Adapters (`--loras-dir` / `AUDIOMAX_LORAS_DIR`)
Set `--loras-dir DIR` or `AUDIOMAX_LORAS_DIR` on `info`, `generate`, or `serve`. `audiomax` scans the directory and its immediate subdirectories (including symlinks) on each request; each adapter ID is its filename without `.safetensors`.

Both SA3 models accept native LoRA, DoRA rows (`dora` or `dora-rows`), and `dora-cols`. On the CLI, repeat `--lora ID_OR_PATH[:STRENGTH]` for up to four adapters (`strength` defaults to `1`, range `−2..4`). HTTP clients pass `"options":{"loras":[{"name":"my-vibe","strength":0.75}]}`.

To regenerate adapter parity fixtures, run `scripts/gen_lora_golden.py --sa3-mlx-dir PATH` with the reference MLX environment, then `AUDIOMAX_MODELS_DIR=./models zig build test-lora`.

### 5. Run the HTTP Server (`audiomax serve`)
```sh
./zig-out/bin/audiomax serve \
  --models-dir ./models \
  --yue2-dir ./yue2-models \
  --loras-dir ./loras \
  --host 127.0.0.1 --port 8082 \
  --codec-precision fast \
  --yue2-quant q8_0
```

#### HTTP API Endpoints
- `GET /health` — liveness probe
- `GET /v1/audio/status` — device name, readiness, active job, queue depth, resident models, and memory budget
- `GET /v1/loras` — discovered SA3 adapter IDs, filenames, compatibility, and metadata
- `GET /v1/models` — capability manifest per registered model (`family`, `sample_rate`, `max_seconds`, `accepted_input_roles`, `supports`, `defaults`)
- `POST /v1/audio/generate` *(alias `POST /v1/jobs`)* — submits a generation job (`202 Accepted` with `job_id`, `status_url`, `events_url`, `result_url`); pass `?sync=true` or `Accept: audio/wav` for direct WAV bytes + `X-AudioMax-*` timing headers
- `GET /v1/audio/jobs/{id}` — current job status, stage, unit progress, and timings
- `GET /v1/audio/jobs/{id}/events` — SSE (`text/event-stream`) live step/chunk progress stream
- `GET /v1/audio/jobs/{id}/result` — completed `audio/wav` download + `X-AudioMax-*` headers
- `DELETE /v1/audio/jobs/{id}` — idempotent cancellation at the next safe step/chunk boundary

```sh
# Synchronous SA3 Medium render
curl -sS -X POST "http://127.0.0.1:8082/v1/audio/generate?sync=true" \
  -H "Content-Type: application/json" -H "Accept: audio/wav" \
  -d '{"model":"stable-audio-3-medium","prompt":"Warm analog synthwave with punchy drums, 118 BPM","seconds":30,"steps":8,"seed":42}' \
  -D - -o synthwave.wav | grep -i x-audiomax

# Fast YuE2 draft render (CoT off, 24 Flow steps)
curl -sS -X POST "http://127.0.0.1:8082/v1/audio/generate?sync=true" \
  -H "Content-Type: application/json" -H "Accept: audio/wav" \
  -d '{"model":"yue2-rs-ftw-4.6b","prompt":"synthwave pop, female vocals, 120 bpm","seed":42,"options":{"seconds":30,"steps":24,"cot":"off","lyrics":"[verse]\nNeon rain across the glass tonight"}}' \
  -o yue2_draft.wav
```

---

## Documentation & License

- Architecture & Metal 4.0 kernel deep dive: [`THEORY.md`](./THEORY.md)
- Build tracks & module layout: [`PLAN.md`](./PLAN.md)
- Raw 5-run SA3 benchmark records: [`ledger.jsonl`](./ledger.jsonl)
- License: [MIT](./LICENSE). Model weights remain governed by their respective upstream licenses (Stability AI Stable Audio 3, Gemma Terms of Use, and YuE2).
