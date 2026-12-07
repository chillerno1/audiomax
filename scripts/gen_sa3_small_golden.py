#!/usr/bin/env python3
"""Generate Stable Audio 3 Small-Music parity fixtures with the MLX reference."""

import argparse
import io
import json
import os
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

sys.dont_write_bytecode = True

import mlx.core as mx
import numpy as np

from gen_golden import Fixtures, MLX_VERSION, RATE, SEED, random_normal

PROMPT = ("TrackType: Music, VocalType: Instrumental, "
          "Warm acoustic piano arpeggios and cello swell, 90 BPM")
DIT = "dit_sm-music_f16.npz"
DECODER = "same_s_decoder_f32.npz"
TEXT = "t5gemma_f16.npz"
H, F = mx.float16, mx.float32


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sa3-mlx-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/audiomax_sa3_small_golden"))
    parser.add_argument("--bench-runs", type=int, default=0)
    parser.add_argument("--bench-profile", choices=("fp32", "fast"), default="fast",
                        help="Benchmark the MLX GPU with MLX_ENABLE_TF32=0 or 1, respectively")
    args = parser.parse_args()
    installed_mlx = version("mlx")
    if installed_mlx != MLX_VERSION:
        parser.error(f"Golden profile requires mlx=={MLX_VERSION}; found {installed_mlx}")
    if args.bench_runs < 0:
        parser.error("--bench-runs must be non-negative")
    if args.bench_runs and os.environ.get("MLX_ENABLE_TF32") != ("0" if args.bench_profile == "fp32" else "1"):
        parser.error("--bench-profile requires MLX_ENABLE_TF32=0 (fp32) or 1 (fast) before process startup")
    reference = args.sa3_mlx_dir.resolve()
    sys.path[:0] = [str(reference), str(reference / "scripts")]

    from models.defs.dit_mlx import load_dit
    from models.defs import same_s_decoder as same_s
    from models.defs.sa3_pipeline import (
        apply_prompt_padding, build_pingpong_schedule, load_conditioner_from_npz,
        patched_decode, sample_flow_pingpong,
    )
    from models.defs.t5gemma_mlx import T5Gemma
    from sa3_mlx import save_wav

    weights = reference / "models" / "mlx"
    text = T5Gemma.from_npz(str(weights / TEXT))
    padding, seconds_embedder = load_conditioner_from_npz(str(weights / DIT), prefix="cond.")
    dit = load_dit(weights / DIT, dtype=H)
    fourier = dit.timestep_features
    dit.timestep_features = lambda t: fourier(t.astype(F)).astype(H)
    decoder = same_s.load_model(weights / DECODER, dtype=F)
    schedule = build_pingpong_schedule(8)
    mx.eval(schedule)
    # CPU MLX uses full FP32 products. The stock Metal stream uses MLX's
    # GPU arithmetic for the same FP32 model and inputs.
    streams = {"fp32": mx.new_stream(mx.cpu), "fast": mx.new_stream(mx.gpu)}

    def conditioning(seconds):
        embeds, mask = text.encode([PROMPT])
        token = seconds_embedder(seconds).astype(H)
        cross = mx.concatenate([apply_prompt_padding(embeds.astype(H), mask, padding.astype(H)), token], axis=1)
        return cross, token[:, 0, :]

    def predict(cross, global_cond, cfg, length):
        batch = 1 if cfg == 1 else 2
        local = mx.zeros((batch, length, 257), dtype=H)
        if cfg == 1:
            return lambda x, t: dit(x, t, cross, global_cond, local)
        cross2 = mx.concatenate([cross, mx.zeros_like(cross)])
        global2 = mx.concatenate([global_cond, global_cond])

        def guided(x, t):
            velocity = dit(mx.concatenate([x, x]), mx.concatenate([t, t]), cross2, global2, local)
            cond_v, uncond_v = mx.split(velocity, 2)
            sigma = t.reshape(-1, 1, 1).astype(F)
            state = x.astype(F)
            cond_d = state - cond_v.astype(F) * sigma
            uncond_d = state - uncond_v.astype(F) * sigma
            diff = cond_d - uncond_d
            unit = cond_d / mx.maximum(mx.sqrt((cond_d * cond_d).sum(axis=(-2, -1), keepdims=True)), 1e-8)
            orthogonal = diff - (diff * unit).sum(axis=(-2, -1), keepdims=True) * unit
            return ((state - (cond_d + (cfg - 1) * orthogonal)) / sigma).astype(H)

        return guided

    def decode(latents, profile):
        length = latents.shape[-1]
        with mx.stream(streams[profile]):
            latents = latents.astype(F)
            if length > 12 or length % 2 == 0:
                patches = same_s.decode_chunked(decoder, latents, 8, 2)
            elif length > 6:
                patches = same_s.decode_chunked(decoder, latents, 2, 2)
            else:
                padded = mx.concatenate([latents, latents[..., -1:]], axis=-1)
                patches = decoder(padded)[..., :length * 16]
            audio = patched_decode(patches)
            mx.eval(audio)
        return audio

    if args.bench_runs:
        # Keep all weights resident and exclude each case's first run.
        for seconds in (5, 30):
            length = (seconds * RATE + 4095) // 4096
            times = []
            for _ in range(args.bench_runs + 1):
                start = time.perf_counter()
                cross, global_cond = conditioning(seconds)
                x = random_normal((1, 256, length), SEED, H)
                final = sample_flow_pingpong(predict(cross, global_cond, 1, length), x, schedule, seed=SEED + 1)
                mx.eval(final)
                # Select the GPU stream. The process-wide TF32 setting above
                # determines the decoder's matrix arithmetic.
                audio = np.asarray(decode(final, "fast"))[0, :, :seconds * RATE]
                save_wav(io.BytesIO(), audio)
                times.append((time.perf_counter() - start) * 1000)
            print(seconds, args.bench_profile, json.dumps(times[1:]), flush=True)
        return

    fixtures = Fixtures(args.out_dir)
    print("DiT single-step and eight-step Pingpong", flush=True)
    shape = (1, 256, 54)
    x = random_normal(shape, SEED, H)
    t = mx.array([0.984], dtype=F)
    cross, global_cond = conditioning(5)
    key = mx.random.key(SEED + 1)
    noise = []
    for _ in range(7):
        key, sub = mx.random.split(key)
        noise.append(mx.random.normal(shape, dtype=H, key=sub))
    eps = mx.concatenate(noise)
    for cfg, label in ((1, "cfg1"), (3, "cfg3_apg1")):
        forward = predict(cross, global_cond, cfg, 54)
        fixtures.binary(f"dit_step_{label}.bin", x=x, t=t, cross=cross, gcond=global_cond, v=forward(x, t))
        result = sample_flow_pingpong(forward, x, schedule, seed=SEED + 1)
        fixtures.binary(f"dit_8step_{label}.bin", schedule=schedule, x_init=x, eps=eps, x_final=result)
        if cfg == 1:
            final = result

    print("SAME-S windowing and 5s stereo WAV", flush=True)
    for length in (1, 5, 7, 11, 12, 16, 54):
        latents = random_normal((1, 256, length), SEED + length, F)
        for profile in streams:
            fixtures.binary(f"same_s_{length}_{profile}.bin", latents=latents, audio=decode(latents, profile))

    for profile in streams:
        audio = np.asarray(decode(final, profile))[0, :, :5 * RATE]
        assert audio.shape == (2, 5 * RATE) and np.isfinite(audio).all()
        name = f"e2e_5s_{profile}.wav"
        save_wav(str(fixtures.path / name), audio)
        fixtures.record(name, format="wav")
    fixtures.json("manifest.json", dict(
        version=1, model="stable-audio-3-sm-music", mlx_version=installed_mlx,
        mlx_reference_git_sha=subprocess.check_output(
            ["git", "-C", str(reference), "rev-parse", "HEAD"], text=True).strip(),
        byte_order="little", array_order="C", sample_rate=RATE, channels=2, seconds=5,
        prompt=PROMPT, seed=SEED, sampler_seed=SEED + 1, cfg3_apg1=dict(cfg=3, apg=1, unconditional_cross="zeros"),
        weight_files={name: dict(byte_len=(weights / name).stat().st_size) for name in (TEXT, DIT, DECODER)},
        dit_profile="FP16 inputs and weights, FP32 Fourier evaluation, FP16 zero local conditioning",
        decoder_profiles={"fp32": "MLX CPU FP32", "fast": "Stock MLX GPU FP32 tensors"},
        files=fixtures.files.copy(),
    ))
    print(f"Wrote {len(fixtures.files)} files to {fixtures.path}", flush=True)


if __name__ == "__main__":
    main()
