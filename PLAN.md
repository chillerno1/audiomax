# audiomax

Native Stable Audio 3 Medium inference in Zig 0.17.1 and Metal 4.0 on Apple Silicon.

| Track | Owns | Files |
| --- | --- | --- |
| 0 · Foundation | Metal command encoding, mmap-backed NPZ loading, shared weight arenas, GEMMs, and MLX fixture generation and loading | `metal*`, `gemm.zig`, `npz*`, `model_weights.zig`, core tests, `golden*`, `build.zig`, `kernel_abi.h`, `audiomax_abi.h`, shader assembly, and `scripts/gen_golden.py` |
| A · T5Gemma | SentencePiece BPE tokenizer and T5Gemma encoder. Returns FP16 embeddings `[B, 256, 768]` and the original I32 mask `[B, 256]`. | `tokenizer.zig`, `t5gemma.zig`, `t5gemma_tests.zig`, `t5gemma_abi.h`, `shaders/t5gemma.metal` |
| B · DiT + sampler | All `cond.*` weights, learned padding, FP32 seconds embedder, CFG/APG context construction, 24-layer DiT Medium, and Pingpong sampling for text-to-audio, audio-to-audio, and inpainting. | `conditioner.zig`, `dit.zig`, `sampler.zig`, `dit_tests.zig`, `dit_abi.h`, `shaders/dit.metal` |
| C · SAME-L | FP32 SAME-L decoder and encoder, 128/8 chunked decode, `patch_audio` and `patched_decode`, and 44.1 kHz stereo WAV I/O. | `same_l.zig`, `wav.zig`, `same_l_tests.zig`, `same_l_abi.h`, `shaders/same_l.metal` |
| D · Integration | Multi-model `AudioBackend` and `AudioJob` (`advance` and `cancel`), static `ModelRegistry`, job-oriented HTTP server, and CLI commands `generate`, `verify`, `bench`, and `serve`. | `main.zig` and new backend, registry, server, and CLI modules |

Track D owns `/health`, `/v1/audio/status`, `/v1/models`, `/v1/audio/generate`, `/v1/audio/jobs/{id}`, `/v1/audio/jobs/{id}/events`, and `/v1/audio/jobs/{id}/result`.

Zig sources and ABI headers above live under `src/`. Tracks A, B, and C extend their own ABI headers, shaders, modules, and test files. The shared `kernel_abi` Zig import already translates all four ABI headers.

Each model loader declares its tensor schema and calls `validateTensors` on its `WeightBundle`. The bundle owns the mmap and the shared Metal arena in which numeric tensors are packed. Model stages exchange borrowed `BufferSlice` values and encode into the runner's active command buffer. The runner owns submission, waiting, and discard on encoding failure. Concurrent encoders require a barrier between dependent dispatches.

## Build and verify

```sh
zig build -Doptimize=ReleaseFast
zig-out/bin/audiomax info --models-dir "$AUDIOMAX_MODELS_DIR"
zig build test -Doptimize=ReleaseFast
```

Set `AUDIOMAX_MODELS_DIR` to exercise all four weight archives and `AUDIOMAX_GOLDEN_DIR` to exercise the generated fixtures. Run suites individually with `test-core`, `test-t5gemma`, `test-dit`, or `test-same-l`.

Generate parity fixtures using the Python environment of the Stable Audio 3 MLX checkout.

```sh
"$SA3_MLX_DIR/.venv/bin/python" scripts/gen_golden.py --sa3-mlx-dir "$SA3_MLX_DIR"
```

`/tmp/audiomax_golden/manifest.json` records the reference checkout, MLX release commit, weight file sizes, and strict FP16 and stock CLI profiles. It describes the byte ranges, dtypes, shapes, and SHA-256 digests used by the shared fixture reader. Arrays use little-endian, C-order storage.
