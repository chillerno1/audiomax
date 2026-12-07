# audiomax

Native Stable Audio 3 Medium inference in Zig 0.17.1 and Metal 4.0 on Apple Silicon.

| Track | Owns |
| --- | --- |
| 0 · Foundation | Metal command encoding, mmap-backed NPZ reader, shared weight arenas, core GEMMs, and MLX parity fixtures |
| A · T5Gemma | Tokenization, text encoder, prompt padding, and duration conditioning |
| B · DiT + sampler | Medium transformer, inpaint conditioning, and eight-step rectified-flow sampling with CFG/APG |
| C · SAME-L | Encoder, decoder, overlapped chunking, and audio patches |

Weights are memory-mapped from the model directory. The loader packs numeric tensors into a shared Metal buffer per archive and indexes them by name. Model stages exchange Metal buffers. Each downstream track owns its ABI header under `src/` and its shader under `shaders/`.

## Build and verify

```sh
zig build -Doptimize=ReleaseFast
zig-out/bin/audiomax info --models-dir "$AUDIOMAX_MODELS_DIR"
zig build test -Doptimize=ReleaseFast
```

Set `AUDIOMAX_MODELS_DIR` to exercise all four exported weight archives in tests. The CLI also accepts this environment variable.

Generate parity fixtures using the Python environment of the Stable Audio 3 MLX checkout.

```sh
"$SA3_MLX_DIR/.venv/bin/python" scripts/gen_golden.py --sa3-mlx-dir "$SA3_MLX_DIR"
```

`/tmp/audiomax_golden/manifest.json` describes the byte ranges, dtypes, and shapes in each raw binary and records SHA-256 digests for all fixture files. Arrays use little-endian, C-order storage.
