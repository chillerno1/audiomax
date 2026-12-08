"""Generate native adapter and DiT forward parity fixtures using the MLX reference."""
import argparse
import json
from pathlib import Path
import sys

import mlx.core as mx
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sa3-mlx-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/audiomax_lora_golden"))
    parser.add_argument("--golden-dir", type=Path, default=Path("/tmp/audiomax_golden"))
    args = parser.parse_args()
    sys.path.insert(0, str(args.sa3_mlx_dir.resolve()))
    from models.defs import dit_mlx, dit_mlx_medium, lora_merge

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(6742)

    def half(shape, scale):
        return mx.array((rng.standard_normal(shape) * scale).astype(np.float16))

    # Use actual T5/seconds conditioning from the base forward fixture.
    filename = "dit_step_t2a.bin"
    fields = json.loads((args.golden_dir / "manifest.json").read_text())["files"][filename]["tensors"]
    raw = (args.golden_dir / filename).read_bytes()

    def fixture(name):
        f = fields[name]
        return mx.array(np.frombuffer(raw[f["offset"]:][:f["byte_len"]], dtype=f["dtype"]).reshape(f["shape"]))

    x, cross, g = fixture("x"), fixture("cross"), fixture("gcond")
    length = x.shape[-1]
    for model, module in [("medium", dit_mlx_medium), ("sm-music", dit_mlx)]:
        archive = args.sa3_mlx_dir / "models/mlx" / f"dit_{model}_f16.npz"
        for kind in ["lora", "dora-rows", "dora-cols"]:
            layer = "postprocess_conv" if kind != "dora-cols" else "transformer.project_out"
            key = layer + ".weight"
            with np.load(archive) as weights:
                w = weights[key]
            rows, cols = w.shape[0], w.shape[-1]
            params = {"lora_A": half((4, cols), .06), "lora_B": half((rows, 4), .06)}
            if kind != "lora":
                norm = np.linalg.norm(w.reshape(rows, cols).astype(np.float32), axis=int(kind == "dora-rows"))
                params["magnitude"] = mx.array((norm * 1.1).astype(np.float16))
            tag = f"{model}-{kind}"
            path = str(args.out_dir / (tag + ".safetensors"))
            mx.save_safetensors(path, {"model." + layer + ".parametrizations.weight.0." + k: v for k, v in params.items()},
                                metadata={"lora_config": json.dumps(dict(adapter_type=kind, base_model=model, step=100))})
            merged = {key: mx.array(w)}
            lora_merge.merge_loras_into_weights(merged, [path], strength=.75)
            dit = module.load_dit(archive, T_lat=length, dtype=mx.float16, lora_paths=[path], lora_strength=.75)
            fourier = dit.timestep_features
            dit.timestep_features = lambda t: fourier(t.astype(mx.float32)).astype(mx.float16)
            t = mx.array([.984], dtype=mx.float32)
            v = dit(x, t, cross, g, mx.zeros((1, length, 257), dtype=mx.float16))
            assert np.isfinite(np.asarray(v)).all(), tag
            mx.save_safetensors(str(args.out_dir / (tag + ".expected.safetensors")), {
                "x": x, "cross": cross, "g": g, "v": v, "w": merged[key].astype(mx.float16)
            })
            del dit

if __name__ == "__main__":
    main()
