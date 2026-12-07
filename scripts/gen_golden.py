#!/usr/bin/env python3
"""Generate Stable Audio 3 Medium parity fixtures with the reference MLX checkout."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

sys.dont_write_bytecode = True

import mlx.core as mx
import numpy as np

PROMPT = "Warm analog synthwave with punchy drums, 118 BPM"
PROMPTS = [
    "", PROMPT, "kick", "room tone", "A, B... and C?!", "Strings — with space",
    "Café déjà vu", "東京の夜", "موسيقى هادئة", "Lofi 🎹", "808 / 140 BPM",
    "  soft rain  ", "a\nnew\tline", "5/4 at 95.5 BPM",
    "Genre: Electronic | Mood: Uplifting | Instruments: Synthesizer, Drums | BPM: 118",
    "PRODUCER TAGS [ambient, cinematic, synth pads]", "acoustic guitar & upright bass",
    "sfx: (door closes) then silence", "C♯ minor → E major",
    " ".join(["bright drums and synth bass"] * 100),
]
SHAPE = (1, 256, 54)
SEED = 42
RATE = 44100
MLX_VERSION = "0.32.5"
MLX_GIT_SHA = "cfc675e9e59cb6ee29a647cf8fe87ef844eff879"


class Fixtures:
    def __init__(self, path):
        self.path = path
        path.mkdir(parents=True, exist_ok=True)
        self.files = {}

    def record(self, name, **metadata):
        data = (self.path / name).read_bytes()
        self.files[name] = dict(byte_len=len(data), sha256=hashlib.sha256(data).hexdigest(), **metadata)

    def json(self, name, value):
        (self.path / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        self.record(name, format="json")

    def binary(self, name, **tensors):
        fields = {}
        with (self.path / name).open("wb") as out:
            for field, tensor in tensors.items():
                array = np.asarray(tensor)
                assert np.isfinite(array).all(), (name, field)
                array = np.asarray(array, dtype=array.dtype.newbyteorder("<"), order="C")
                fields[field] = dict(offset=out.tell(), byte_len=array.nbytes,
                                     dtype=array.dtype.str, shape=list(array.shape))
                out.write(array.tobytes())
        self.record(name, format="raw", tensors=fields)


def random_normal(shape, seed, dtype):
    return mx.random.normal(shape, key=mx.random.key(seed), dtype=dtype)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sa3-mlx-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/audiomax_golden"))
    args = parser.parse_args()
    installed_mlx = version("mlx")
    if installed_mlx != MLX_VERSION:
        parser.error(f"Golden profile requires mlx=={MLX_VERSION}; found {installed_mlx}")
    reference = args.sa3_mlx_dir.resolve()
    sys.path.insert(0, str(reference))
    sys.path.insert(0, str(reference / "scripts"))

    from models.defs.dit_mlx_medium import load_dit
    from models.defs import same_l_decoder, same_l_encoder
    from models.defs.sa3_pipeline import (
        apply_prompt_padding, build_pingpong_schedule, load_conditioner_from_npz,
        patched_decode, sample_flow_pingpong,
    )
    from models.defs.t5gemma_mlx import T5Gemma
    import sa3_mlx as cli

    weights = reference / "models" / "mlx"
    di_path = weights / "dit_medium_f16.npz"
    fixtures = Fixtures(args.out_dir)
    h, f = mx.float16, mx.float32

    print("T5Gemma and conditioning", flush=True)
    t5 = T5Gemma.from_npz(str(weights / "t5gemma_f16.npz"))
    ids, mask = map(np.asarray, t5.tokenize(PROMPTS))
    assert len(PROMPTS) == 20 and ids.shape == mask.shape == (20, 256)
    assert not mask[0].any() and mask[-1].all() and len(t5.tokenizer.Encode(PROMPTS[-1])) > 256
    fixtures.json("t5gemma_tokens.json", [
        dict(prompt=prompt, ids=i.tolist(), mask=m.tolist())
        for prompt, i, m in zip(PROMPTS, ids, mask, strict=True)
    ])
    for label, prompt in (("synth", PROMPT), ("empty", "")):
        embeds, mask = t5.encode([prompt])
        fixtures.binary(f"t5gemma_embeds_{label}.bin", embeds=embeds.astype(h))
        fixtures.binary(f"t5gemma_mask_{label}.bin", mask=mask)
        if label == "synth":
            synth, synth_mask = embeds.astype(h), mask
    del t5
    padding, seconds_embedder = load_conditioner_from_npz(str(di_path), prefix="cond.")
    conditioning = {}
    for seconds in (30, 5):
        seconds_embed = seconds_embedder(seconds).astype(h)
        cross = mx.concatenate([apply_prompt_padding(synth, synth_mask, padding), seconds_embed], axis=1)
        gcond = seconds_embed[:, 0, :]
        conditioning[seconds] = cross, gcond
        fixtures.binary(f"cond_{seconds}s.bin", cross_attn_cond_raw=cross, global_cond_raw=gcond)
    cross, gcond = conditioning[5]

    print("DiT forward and sampler", flush=True)
    dit = load_dit(di_path, T_lat=54, dtype=h)
    x = random_normal(SHAPE, SEED, h)
    t = mx.array([0.984], dtype=f)
    fourier = dit.timestep_features
    # Evaluate the trigonometry at reference precision, then feed FP16 to
    # the timestep MLP. The upstream Fourier buffer otherwise promotes it.
    dit.timestep_features = lambda time: fourier(time.astype(f)).astype(h)
    # DiT's implicit zeros default to FP32 and promote the text-to-audio path.
    # Pass zeros in the model dtype so the reference actually uses FP16.
    no_inpaint = mx.zeros((1, 54, 257), dtype=h)
    velocity = dit(x, t, cross, gcond, no_inpaint)
    assert velocity.dtype == h
    mask = mx.array([1] * 18 + [0] * 18 + [1] * 18, dtype=h).reshape(1, 1, 54)
    local = mx.concatenate([mask, mask * random_normal(SHAPE, SEED + 2, h)], axis=1).transpose(0, 2, 1)
    fixtures.binary("dit_step_inpaint.bin", t=t, x=x, cross=cross, gcond=gcond,
                    local_add_cond=local, v=dit(x, t, cross, gcond, local).astype(h))
    mx.eval(velocity)
    schedule = build_pingpong_schedule(8)
    key = mx.random.key(SEED + 1)
    noise = []
    noise_keys = []
    for _ in range(7):
        key, sub = mx.random.split(key)
        noise_keys.append(sub)
        noise.append(mx.random.normal(SHAPE, dtype=h, key=sub))
    eps = mx.concatenate(noise, axis=0)

    def guided(x, t):
        x2 = mx.concatenate([x, x])
        t2 = mx.concatenate([t, t])
        cross2 = mx.concatenate([cross, mx.zeros_like(cross)])
        gcond2 = mx.concatenate([gcond, gcond])
        cond_v, uncond_v = mx.split(dit(x2, t2, cross2, gcond2, mx.broadcast_to(no_inpaint, (2, 54, 257))), 2)
        sigma = t.reshape(-1, 1, 1).astype(f)
        cond_d = x.astype(f) - cond_v.astype(f) * sigma
        uncond_d = x.astype(f) - uncond_v.astype(f) * sigma
        diff = cond_d - uncond_d
        unit = cond_d / mx.maximum(mx.sqrt((cond_d * cond_d).sum(axis=(-2, -1), keepdims=True)), 1e-8)
        orthogonal = diff - (diff * unit).sum(axis=(-2, -1), keepdims=True) * unit
        return ((x.astype(f) - (cond_d + 2.0 * orthogonal)) / sigma).astype(x.dtype)

    def sample(name, predict):
        states = []

        def record(state, time):
            assert state.dtype == h and time.dtype == f
            states.append(state)
            velocity = predict(state, time)
            assert velocity.dtype == h
            return velocity

        final = sample_flow_pingpong(record, x, schedule, seed=SEED + 1)
        assert final.dtype == h and len(states) == 8
        fixtures.binary(name, schedule=schedule, x_init=x, eps=eps, x_final=final,
                        x_steps=mx.concatenate(states[1:] + [final], axis=0))
        return final

    final = sample("dit_8step_cfg1.bin", lambda x, t: dit(x, t, cross, gcond, no_inpaint))
    sample("dit_8step_cfg3_apg1.bin", guided)
    del dit
    dit_f32 = load_dit(di_path, T_lat=54, dtype=f)
    fixtures.binary("dit_step_t2a.bin", t=t, x=x, cross=cross, gcond=gcond, v=velocity.astype(h),
                    v_f32=dit_f32(x.astype(f), t, cross.astype(f), gcond.astype(f)))
    del dit_f32

    print("Stock CLI with shared sampler noise", flush=True)
    stock_bin = "dit_8step_stock_cli.bin"
    stock_wav = fixtures.path / "e2e_5s_stock_cli.wav"

    def capture_stock(model_fn, initial, sigmas, **kwargs):
        # Run the original CLI denoiser and sampler. Supply only the recorded
        # draws, preserving their numerical values if stock arithmetic promotes
        # the latent state and requests wider noise during subsequent steps.
        np.testing.assert_array_equal(np.asarray(initial), np.asarray(x))
        np.testing.assert_array_equal(np.asarray(sigmas), np.asarray(schedule))
        assert kwargs["seed"] == SEED + 1
        states = []
        draws_used = 0

        def replay(shape, *, dtype, key):
            nonlocal draws_used
            assert tuple(shape) == SHAPE
            np.testing.assert_array_equal(np.asarray(key), np.asarray(noise_keys[draws_used]))
            draw = noise[draws_used]
            draws_used += 1
            return draw.astype(dtype)

        def record(state, time):
            states.append(state)
            return model_fn(state, time)

        with patch.object(mx.random, "normal", replay):
            result = sample_flow_pingpong(record, initial, sigmas, **kwargs)
        assert len(states) == 8 and draws_used == len(noise)
        fixtures.binary(stock_bin, schedule=sigmas, x_init=initial, eps=eps, x_final=result,
                        x_steps=mx.concatenate(states[1:] + [result], axis=0))
        return result

    cli_args = [
        "--prompt", PROMPT, "--dit", "medium", "--decoder", "same-l",
        "--dit-dtype", "fp16", "--seconds", "5", "--steps", "8", "--seed", str(SEED),
        "--cfg", "1", "--out", str(stock_wav.resolve()),
    ]
    with (
        patch.object(sys, "argv", ["sa3_mlx.py", *cli_args]),
        patch.object(cli, "sample_flow_pingpong", capture_stock),
    ):
        cli.main()
    fixtures.record(stock_wav.name, format="wav")

    print("SAME-L decoder, encoder and end-to-end audio", flush=True)
    decoder = same_l_decoder.load_model(str(weights / "same_l_decoder_f32.npz"), dtype=f)
    chunk_fixtures = {}
    for frames, windows in ((54, 1), (144, 1), (145, 2), (180, 2), (323, 3)):
        label = str(frames) if frames == 54 else f"{frames}_chunked"
        latents = random_normal((1, 256, frames), SEED + frames, f)
        window_count = 0

        def decode_window(window):
            nonlocal window_count
            window_count += 1
            assert window.shape[-1] == min(frames, 144)
            return decoder(window)

        patches = same_l_decoder.decode_chunked(decode_window, latents, chunk_size=128, overlap=8)
        assert window_count == windows and patches.shape == (1, 512, frames * 16)
        chunk_fixtures[str(frames)] = dict(file=f"same_l_dec_{label}.bin", windows=windows)
        audio = patched_decode(patches)
        fixtures.binary(f"same_l_dec_{label}.bin", latents=latents, patches=patches, audio=audio)
        if frames == 54:
            encoder_input = patches
    audio = np.asarray(patched_decode(decoder(final.astype(f))))[0, :, :5 * RATE]
    assert audio.shape == (2, 5 * RATE) and np.isfinite(audio).all()
    wav = args.out_dir / "e2e_5s.wav"
    cli.save_wav(str(wav), audio)
    fixtures.record(wav.name, format="wav")
    fixtures.json("e2e_5s_meta.json", dict(
        prompt=PROMPT, seed=SEED, cfg=1, steps=8, seconds=5, sample_rate=RATE,
        channels=2, samples_per_channel=audio.shape[-1], T_lat=54,
        latent_fixture="dit_8step_cfg1.bin", latent_field="x_final",
        peak=float(np.abs(audio).max()), rms=float(np.sqrt(np.mean(audio ** 2))),
    ))
    del decoder
    encoder = same_l_encoder.load_model(str(weights / "same_l_encoder_f32.npz"), dtype=f)
    fixtures.binary("same_l_enc_54.bin", audio_patches=encoder_input, latents=encoder(encoder_input))
    manifest = dict(
        version=1, mlx_version=installed_mlx, mlx_git_sha=MLX_GIT_SHA, byte_order="little", array_order="C",
        mlx_reference_git_sha=subprocess.check_output(
            ["git", "-C", str(reference), "rev-parse", "HEAD"], text=True).strip(),
        weight_files={name: dict(byte_len=(weights / name).stat().st_size) for name in (
            "t5gemma_f16.npz", "dit_medium_f16.npz", "same_l_decoder_f32.npz",
            "same_l_encoder_f32.npz",
        )},
        strict_fp16_profile=dict(
            t5gemma="FP16 encoder and exported embeddings, original I32 mask",
            conditioning="FP32 seconds embedder cast to FP16 before concatenation with FP16 padded text",
            dit="FP16 weights, FP16 inputs and explicit FP16 zero T2A local conditioning; "
                "FP32 timestep Fourier evaluation cast to FP16 before the timestep MLP",
            sampler="FP32 schedule and model timestep tensor; FP16 latent state, velocity, noise, and mixing coefficients; "
                    "FP32 denoised-space CFG/APG with velocity cast back to FP16",
            same_l="FP32 encoder and decoder",
        ),
        stock_cli=dict(
            entrypoint="scripts/sa3_mlx.py", steps=8, seconds=5, cfg=1,
            latent_fixture=stock_bin, latent_field="x_final", wav_fixture=stock_wav.name,
            noise_fixture="dit_8step_cfg1.bin", noise_fields=["x_init", "eps"],
            replay="Stock CLI and sampler math, original seeded x_init verified bitwise, "
                   "strict-profile eps replayed in the dtype requested by the stock sampler",
        ),
        prompt=PROMPT, seed=SEED, sampler_seed=SEED + 1, step_t_nominal=0.984,
        t2a_local_conditioning="zeros in model dtype",
        timestep_features="FP32 Fourier features cast to model dtype before the timestep MLP",
        chunked_decoder=dict(chunk_size=128, overlap=8, fixtures=chunk_fixtures),
        cfg3_apg1=dict(cfg=3, apg=1, unconditional_cross="zeros", global_cond="shared"),
        files=fixtures.files,
    )
    fixtures.json("manifest.json", manifest)
    print(f"Wrote {len(fixtures.files)} fixtures and manifests to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
