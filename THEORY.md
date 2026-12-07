# `audiomax` — Architecture & Metal 4.0 Engineering Notes

`audiomax` executes the full **Stable Audio 3 Medium** pipeline (`T5Gemma` → `Conditioner` → `24-layer DiT` → `SAME-L` 44.1 kHz stereo codec) in pure Zig `0.17.1` and Metal `4.0` (`-std=metal4.0 -mmacosx-version-min=27.0`) with zero Python or framework overhead, while establishing a reusable core for future diffusion and autoregressive audio backends.

---

## 1. Unified-Memory Arena & Offset-Aware Metal 4.0 GEMMs

Stability AI's MLX `.npz` bundles store every tensor as an uncompressed (`STORED`) `.npy` member inside a ZIP32/ZIP64 container. `src/npz.zig` memory-maps the archive, parses headers with strict bounds validation, and packs all numeric tensors into a single **64-byte-aligned unified `MTLBuffer` arena** wrapped in an owning `WeightBundle` (guaranteeing the arena is destroyed before the mmap is unmapped).

All linear projections bind tensors via borrowed `BufferSlice { buf, offset, byte_len }`, validating alignment and byte bounds prior to encoding:
- **FP16 NAX (`am_gemm_f16_nax`):** Uses Metal 4.0 `mpp::tensor_ops::matmul2d` (`32×32×64` per SIMD group, 4 SIMD groups per `64×64` output tile, FP32 accumulation) with exact ragged-tail dynamic slices for non-aligned lengths (`T_lat + 64` such as `387`, `1356`, and `K=257`). Sustains **54.6–57.3 TFLOP/s** on Apple M5 Ultra.
- **FP32 `matmul2d` (`am_gemm_f32`):** Uses hardware FP32 `matmul2d` (**18.3+ TFLOP/s** vs `0.80 TFLOP/s` for hand-tiled `simdgroup_float8x8` on M5 Ultra).
- **MLX-Compatible Fast Codec Mode (`--codec-precision fast`):** Matches `mlx 0.32.5`'s relaxed TF32 GPU matmul path inside `SAME-L`, cutting 120s decode from `995.5 ms` to `547.1 ms` while reproducing MLX's float audio at **`1.000000` cosine** (`0.000000` relative L2).

---

## 2. Step-Invariant Hoisting in the 24-Layer DiT

In rectified-flow pingpong sampling (`8` default steps), several heavy DiT projections do not vary with timestep `t` or noisy latent `x_t`:
1. **Cross-Attention KV Cache (`~54.2 MiB` FP16 at `B=1`):** `to_cond_embed(cross_attn_cond_raw)` and all 24 layers of `to_kv(context)` + `k_norm(k, k_diff)` are computed **once** in `prepareContextInto` and reused across all sampling steps, eliminating `87.5%` of cross-KV GEMM work.
2. **Global Seconds Projection:** `to_global_embed(global_cond_raw)` is hoisted once per generation; only the lightweight timestep MLP runs per step.
3. **Local Conditioning Hoisting (`to_local_embed`):** For vanilla text-to-audio and audio-to-audio (`local_add_cond == null`), evaluating `to_local_embed` on a single zero vector reduces to one constant `1536`-element vector per layer (broadcast-added to the `T_lat` latent rows while skipping the 64 prepended memory tokens), eliminating `384` full-sequence GEMMs per 8-step run. For inpainting, `to_local_embed(local_add_cond)` is computed once and cached across all steps.

---

## 3. Multi-SIMDgroup Shared-SRAM Differential FlashAttention

Stable Audio 3 Medium uses **differential attention** (`softmax(Q K^T / √d) V − softmax(Q_diff K_diff^T / √d) V`) in both self- and cross-attention across all 24 blocks.

Our v0.1 kernel used a single SIMD group (`32` threads) holding FP32 `logits` and `prob` tiles (`20.25 KiB` threadgroup SRAM), capping core occupancy and running `P × V` off the full-rate FP16 NAX path. Track E replaced it with a **multi-SIMDgroup kernel** (`12 KiB` threadgroup SRAM, `BK=32`):
- Cooperatively loads each `K`, `K_diff`, and `V` tile once across SIMD groups.
- Tracks separate online softmax maxima, denominators, and FP32 output accumulators for the main and differential branches while staging probabilities in **FP16** so `P × V` executes at full FP16 NAX rate.
- Fuses `ff.0.proj + SiLU-GLU`, `residual + RMSNorm`, and `residual + add_local + RMSNorm` to eliminate multi-gigabyte intermediate HBM round-trips.

Resulting GPU timestamp reductions on Apple M5 Ultra:
- **30s DiT step (`387` tokens):** `34.79 → 20.08 ms` (`self_attn`: `7.28 → 1.59 ms`, **4.58×**; `cross_attn`: `5.42 → 1.22 ms`, **4.45×**)
- **120s DiT step (`1356` tokens):** `self_attn`: `71.16 → 15.92 ms` (**4.47×**); `cross_attn`: `16.27 → 4.65 ms` (**3.50×**); full 8-step sample `1,203.7 → 579.3 ms` (**2.08×**)

---

## 4. Zero-Copy `17×51` Differential SWA & `SAME-L` Precision

`SAME-L` (`12` blocks, `dim=1536`, `24` heads × `64`) runs in **FP32** because FP16 causes catastrophic cancellation across differential attention subtraction.

Instead of padding and materializing strided `[B·G, 2H, 51, 64]` KV copies and broadcast masks, `shaders/same_l.metal` indexes original contiguous KV memory directly:
- For group `g`, query lane `q ∈ [0, 17)`, and window offset `w ∈ [0, 51)`, the signed key index is `k = 17·g + w − 17`, valid iff `0 ≤ k < T_tokens` and `q ≤ w ≤ q + 34` (each interior query attends to `35` keys across the `51`-wide window).
- Both differential branches share each loaded `V` tile with independent online softmax accumulators.
- Decoder blocks `5..11` evaluate `value · sin(π · gate)` with `precise::sin` to preserve waveform phase parity; uniform-kernel chunked decode (`128` stride, `8` overlap, `144`-latent window) handles arbitrary clip lengths up to `380s` without waveform crossfading.

---

## 5. Multi-Model Engine Design (`AudioBackend` & `AudioJob`)

To support both sub-second latent diffusion models (SA3 Medium/Small) and multi-minute autoregressive + flow-matching song models (such as `YuE2-RS-FTW-4.6B` with 38-layer dual-CFG KV caches and 48 kHz SnakeBeta VAEs), `audiomax` separates shared runtime infrastructure from model families:
- **`ModelRegistry` & `AudioBackend`:** Static factory table + bundle manifest validation, explicit memory accounting (`estimate`, `residentBytes`), and LRU eviction under a configurable working-set budget.
- **Exclusive GPU Ownership & Bounded `AudioJob.advance()`:** A single worker thread owns `MetalCtx` with a strict `IDLE → RECORDING → PENDING → IDLE` state machine (plus `discard()` on encoding failure). Each `advance()` call executes one bounded unit (one diffusion step, codec chunk, or decode batch), keeping Metal idle at boundaries for low-latency SSE progress reporting and clean `DELETE` cancellation.
- **Capability-Driven HTTP API:** `GET /v1/models` advertises family type (`diffusion` | `autoregressive`), native audio format, accepted input roles, supported flags, and defaults so clients adapt automatically across model families.
