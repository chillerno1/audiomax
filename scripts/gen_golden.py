#!/usr/bin/env python3
"""Generate Stable Audio 3 Medium parity fixtures with the reference MLX checkout."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
import sys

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
    from sa3_mlx import save_wav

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
    for seconds in (30, 5):
        seconds_embed = seconds_embedder(seconds).astype(h)
        cross = mx.concatenate([apply_prompt_padding(synth, synth_mask, padding), seconds_embed], axis=1)
        gcond = seconds_embed[:, 0, :]
        fixtures.binary(f"cond_{seconds}s.bin", cross_attn_cond_raw=cross, global_cond_raw=gcond)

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
    for _ in range(7):
        key, sub = mx.random.split(key)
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
            states.append(state)
            return predict(state, time)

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

    print("SAME-L decoder, encoder and end-to-end audio", flush=True)
    decoder = same_l_decoder.load_model(str(weights / "same_l_decoder_f32.npz"), dtype=f)
    for frames, label in ((54, "54"), (180, "180_chunked")):
        latents = random_normal((1, 256, frames), SEED + frames, f)
        patches = (decoder(latents) if frames == 54 else
                   same_l_decoder.decode_chunked(decoder, latents, chunk_size=128, overlap=8))
        audio = patched_decode(patches)
        fixtures.binary(f"same_l_dec_{label}.bin", latents=latents, patches=patches, audio=audio)
        if frames == 54:
            encoder_input = patches
    audio = np.asarray(patched_decode(decoder(final.astype(f))))[0, :, :5 * RATE]
    assert audio.shape == (2, 5 * RATE) and np.isfinite(audio).all()
    wav = args.out_dir / "e2e_5s.wav"
    save_wav(str(wav), audio)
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
        version=1, mlx_version=version("mlx"), byte_order="little", array_order="C",
        prompt=PROMPT, seed=SEED, sampler_seed=SEED + 1, step_t_nominal=0.984,
        t2a_local_conditioning="zeros in model dtype",
        timestep_features="FP32 Fourier features cast to model dtype before the timestep MLP",
        chunked_decoder=dict(chunk_size=128, overlap=8),
        cfg3_apg1=dict(cfg=3, apg=1, unconditional_cross="zeros", global_cond="shared"),
        files=fixtures.files,
    )
    fixtures.json("manifest.json", manifest)
    print(f"Wrote {len(fixtures.files)} fixtures and manifests to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
