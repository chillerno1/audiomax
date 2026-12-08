# `audiomax` — Architecture & Metal 4.0 Engineering Notes

`audiomax` executes multi-model audio generation — **Stable Audio 3 Medium** (`T5Gemma` → `24-layer DiT` → `SAME-L`), **Stable Audio 3 Small-Music** (`T5Gemma` → `Small DiT` → `SAME-S`), native **SA3 LoRA/DoRA adapters**, and **YuE2-RS-FTW-4.6B** (`38-layer dual-CFG AR` → `38-layer noncausal Sound Flow` → `SnakeBeta Stereo VAE`, in `BF16` and native `Q8_0`) — in pure Zig `0.17.1` and Metal `4.0` (`-std=metal4.0 -mmacosx-version-min=27.0`) with zero Python or framework overhead.

---

## 1. Unified-Memory Arena & Offset-Aware Metal 4.0 GEMMs

Stability AI's MLX `.npz` bundles store every tensor as an uncompressed (`STORED`) `.npy` member inside a ZIP32/ZIP64 container (`src/npz.zig`), while YuE2 checkpoints use GGUF v3 (`src/gguf.zig`). Both loaders memory-map the archive with strict bounds validation and pack tensors into **64-byte-aligned unified `MTLBuffer` arenas** wrapped in owning bundles.

All linear projections bind tensors via borrowed `BufferSlice { buf, offset, byte_len }`, validating alignment and byte bounds prior to encoding:
- **FP16/BF16 NAX (`am_gemm_f16_nax`, `am_gemm_bf16_nax`):** Uses Metal 4.0 `mpp::tensor_ops::matmul2d` (`32×32×64`, `32×32×128`, and `32×64×128` SIMD tiles, FP32 accumulation) with exact ragged-tail dynamic slices for non-aligned lengths (`T_lat + 64` such as `387`, `1356`, and `K=257`). Sustains **54.6–57.3 TFLOP/s** on Apple M5 Ultra.
- **FP32 `matmul2d` (`am_gemm_f32`):** Uses hardware FP32 `matmul2d` (**18.3+ TFLOP/s** vs `0.80 TFLOP/s` for hand-tiled `simdgroup_float8x8` on M5 Ultra).
- **MLX-Compatible Fast Codec Mode (`--codec-precision fast`):** Matches `mlx 0.32.5`'s relaxed TF32 GPU matmul path inside `SAME-L` (cutting 120s decode from `995.5 ms` to `547.1 ms` at **`1.000000` cosine** / `0.000000` relative L2) and enables FP16-operand / FP32-accumulate residual convolutions inside the YuE2 SnakeBeta VAE (`3.56×` GPU speedup, `61–68 dB` SNR).

---

## 2. Step-Invariant Hoisting in the 24-Layer SA3 DiT

In rectified-flow pingpong sampling (`8` default steps), several heavy DiT projections do not vary with timestep `t` or noisy latent `x_t`:
1. **Cross-Attention KV Cache (`~54.2 MiB` FP16 at `B=1`):** `to_cond_embed(cross_attn_cond_raw)` and all 24 layers of `to_kv(context)` + `k_norm(k, k_diff)` are computed **once** in `prepareContextInto` and reused across all sampling steps, eliminating `87.5%` of cross-KV GEMM work.
2. **Global Seconds Projection:** `to_global_embed(global_cond_raw)` is hoisted once per generation; only the lightweight timestep MLP runs per step.
3. **Local Conditioning Hoisting (`to_local_embed`):** For vanilla text-to-audio and audio-to-audio (`local_add_cond == null`), evaluating `to_local_embed` on a single zero vector reduces to one constant `1536`-element vector per layer (broadcast-added to the `T_lat` latent rows while skipping the 64 prepended memory tokens), eliminating `384` full-sequence GEMMs per 8-step run. For inpainting, `to_local_embed(local_add_cond)` is computed once and cached across all steps.

---

## 3. Multi-SIMDgroup Shared-SRAM Differential FlashAttention

Stable Audio 3 uses **differential attention** (`softmax(Q K^T / √d) V − softmax(Q_diff K_diff^T / √d) V`) in both self- and cross-attention across all 24 blocks.

Our Track E kernel (`12 KiB` threadgroup SRAM, `BK=32`) replaced the initial single-SIMDgroup implementation:
- Cooperatively loads each `K`, `K_diff`, and `V` tile once across SIMD groups.
- Tracks separate online softmax maxima, denominators, and FP32 output accumulators for the main and differential branches while staging probabilities in **FP16** so `P × V` executes at full FP16 NAX rate.
- Fuses `ff.0.proj + SiLU-GLU`, `residual + RMSNorm`, and `residual + add_local + RMSNorm` to eliminate multi-gigabyte intermediate HBM round-trips.

Resulting GPU timestamp reductions on Apple M5 Ultra:
- **30s DiT step (`387` tokens):** `34.79 → 20.08 ms` (`self_attn`: `7.28 → 1.59 ms`, **4.58×**; `cross_attn`: `5.42 → 1.22 ms`, **4.45×**)
- **120s DiT step (`1356` tokens):** `self_attn`: `71.16 → 15.92 ms` (**4.47×**); `cross_attn`: `16.27 → 4.65 ms` (**3.50×**); full 8-step sample `1,203.7 → 579.3 ms` (**2.08×**)

---

## 4. Zero-Copy `17×51` Differential SWA & `SAME-L` / `SAME-S` Precision

`SAME-L` (`12` blocks, `dim=1536`, `24` heads × `64`) runs in **FP32** because FP16 causes catastrophic cancellation across differential attention subtraction (`SAME-S` shares the same precision discipline for Small-Music).

Instead of padding and materializing strided `[B·G, 2H, 51, 64]` KV copies and broadcast masks, `shaders/same_l.metal` indexes original contiguous KV memory directly:
- For group `g`, query lane `q ∈ [0, 17)`, and window offset `w ∈ [0, 51)`, the signed key index is `k = 17·g + w − 17`, valid iff `0 ≤ k < T_tokens` and `q ≤ w ≤ q + 34` (each interior query attends to `35` keys across the `51`-wide window).
- Both differential branches share each loaded `V` tile with independent online softmax accumulators.
- Decoder blocks `5..11` evaluate `value · sin(π · gate)` with `precise::sin` to preserve waveform phase parity; uniform-kernel chunked decode (`128` stride, `8` overlap, `144`-latent window) handles arbitrary clip lengths up to `380s` without waveform crossfading.

---

## 5. Multi-Model Core & Native SA3 LoRA / DoRA Merging

`audiomax` separates shared runtime infrastructure from model families:
- **`ModelRegistry` & `AudioBackend`:** Static factory table + bundle manifest validation, explicit memory accounting (`estimate`, `residentBytes`), and LRU eviction under a configurable working-set budget.
- **Exclusive GPU Ownership & Bounded `AudioJob.advance()`:** A single worker thread owns `MetalCtx` with a strict `IDLE → RECORDING → PENDING → IDLE` state machine (plus `discard()` on encoding failure). Each `advance()` call executes one bounded unit (one diffusion step, AR tick, Flow step, or VAE tile), keeping Metal idle at boundaries for low-latency SSE progress reporting and clean `DELETE` cancellation.
- **Native SA3 LoRA / DoRA (`src/lora.zig`, `src/safetensors.zig`):** Loads up to four `.safetensors` adapters per generation (`lora`, `dora`/`dora-rows`, `dora-cols`) and merges deltas directly into per-job working copies of target DiT weights without altering resident base arenas.

---

## 6. YuE2-RS-FTW-4.6B: 3-Stage AR + Sound Flow + Stereo VAE & Native `Q8_0`

`YuE2-RS-FTW-4.6B` executes three sequential towers (`src/yue2/ar.zig`, `src/yue2/flow.zig`, `src/yue2/vae.zig`) orchestrated by `src/yue2_backend.zig`:

1. **Budget-Aware 3-Tower Residency:** When the registry memory budget accommodates all three towers (`9.32 GiB` in `BF16`, `6.70 GiB` in `Q8_0`), `yue2_backend.zig` keeps AR, Flow, and VAE initialized across requests (`1,320 ms → 0 ms` warm tower load). Under tighter `--memory-cap-mib` limits, it automatically falls back to loading and releasing one heavy tower at a time.
2. **Fused Causal AR Decode (`BF16` & Native `Q8_0`):**
   - Reduces per-layer 3-stream CFG decode from `21` serial dispatches to **`9`** via single-dispatch `QKV`, batched `grid.z = streams` RoPE/split-attention/merge-attention writing `bfloat` directly, and fused `gate + up + SwiGLU → bfloat`.
   - In `BF16`, 3-stream decode reaches **718–814 GB/s** effective bandwidth (**147.5 tok/s** at 1,500 KV rows, bit-exact with baseline).
   - In **`Q8_0`** (`--yue2-quant q8_0`), `ar.Engine` repacks 34-byte GGUF blocks once on upload into aligned split planes (`N×K` `int8` quants + `N×(K/32)` `half` scales), reading 16 aligned bytes per lane and reusing each weight load across all CFG branches. Isolated split-plane `Q8_0` GEMVs reach **839–1,082 GB/s** on M5 Ultra, lifting 3-stream decode to **197.3 tok/s** (`261–274 tok/s` at short context) while cutting AR residency from `5.34 → 2.84 GB`.
3. **Direct-KV Noncausal Sound Flow (`shaders/yue2_flow.metal`):**
   - Evaluates 16 query rows per SIMDgroup directly against the sealed strided AR prefix and dense local K/V without extra transpose buffers, paired with single-dispatch QKV, fused BF16 NAX SwiGLU, and `32×64×128` BF16→F32 residual projections (`316.9 → 235.8 ms/step` at 120s / 3,000 frames, bit-exact, scratch cut `236.3 → 138.0 MB`).
   - Under `Q8_0`, `flow.Engine.init()` performs a one-time `~6.7 ms` GPU dequantization of `nar_*` matrices into BF16 so all 48 ODE steps run at full NAX tensor-core speed.
4. **Tiled SnakeBeta Stereo VAE (`shaders/yue2_vae.metal`):**
   - Reads dilated convolution taps directly without full-buffer `im2col` materialization and fuses `Snake2` into the convolution path (`1.54×` faster strict `fp32`, byte-exact).
   - Under `--codec-precision fast`, residual convolutions use FP16 operands with FP32 accumulation, cutting 120s (6-tile) GPU decode from `1,273 → 358 ms` (**3.56×**, `61.4–67.8 dB` WAV SNR).
