#!/usr/bin/env python3
"""Build the pinned Ruach oracle and generate/verify the YuE2 parity suite.

Requires Python 3.11+, git, CMake, a Metal-capable Mac and the local GGUFs.
Existing source checkouts must already be at the pinned commit.
"""
import argparse
from array import array
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import wave

PIN = "1ff7c3afb53d966a07d60efc9d35991749346e0d"
REMOTE = "https://github.com/igrbible/Ruach_Studio.git"
V = 184704
CODEC = 151853
DEVICES = (("CPU", "cpu"), ("MTL0", "mtl"))
TILES = ((1, 0), (1, 64), (65, 0), (65, 64), (193, 0), (193, 64))
NAR = (("vel_t0", "velocity", 0), ("vel_t20", "velocity", 20), ("midpoint4", "solve", 4))
BRANCHES = ((151643, 0, 151847), (151643, 1, 2, 151847), (151643, 3, 151847))
CODES = [0, 32767, 1, 32766, 17, 1024, 2048, 4096, 8192, 16384, 24576, 12345, 23456, 7, 28901, 31415]
VOCAL = ("English, indie folk, acoustic guitar, 84 BPM", "[Verse]\nHello world\n")
INSTRUMENTAL = ("Instrumental, post-rock, atmospheric electric guitar, cello, warm drums, 96 BPM", "")
ABC = "X:1\nM:4/4\nL:1/8\nK:C\nCDEF GABc |\n"
REQUEST = dict(cot="off", style="Instrumental, ambient piano, soft cello, 80 BPM", lyrics="",
               duration=4, steps=8, solver="multistep", cfg_scale=2.4, cfg_lyrics=1.6)
TEXTS = {
    "ascii": "The quick brown fox jumps over the lazy dog.",
    "contractions": "I'm don't won't it's they're we've she'll he'd",
    "uppercase_contractions": "I'M DON'T SHE'LL",
    "digits": "84 BPM 2026",
    "nfc": "café",
    "nfd": "café",
    "emoji": "🎸🎹🔥",
    "cjk": "你好，世界！こんにちは世界。",
    "cyrillic": "Привет, мир!",
    "newlines": "Line 1\n\n[Chorus]\nLine 2\n",
    "whitespace": "  \t \r\n  word   \t",
    "empty": "",
    "markers_as_text": "<|endoftext|><abc></abc><|music_start|>",
    "non_ascii_numbers": "Tempo １２٣ and ④",
}

KV_SOURCE = r"""
#include "backend.h"
#include "prompt.h"
#include "qwen3-lm.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

namespace {
bool dump_cache(const std::filesystem::path &path, ggml_tensor *const *layers,
                const Qwen3LMConfig &cfg, int length) {
    const int heads = cfg.n_kv_heads;
    const int dim = cfg.head_dim;
    const size_t row_bytes = size_t(dim) * sizeof(uint16_t);
    std::vector<uint16_t> packed(size_t(length) * heads * dim);
    std::vector<uint16_t> head(size_t(length) * dim);
    std::ofstream out(path, std::ios::binary);
    for (int layer = 0; layer < cfg.n_layers && out; ++layer) {
        const ggml_tensor *tensor = layers[layer];
        if (tensor->type != GGML_TYPE_F16 || tensor->nb[1] != row_bytes) {
            return false;
        }
        for (int h = 0; h < heads; ++h) {
            ggml_backend_tensor_get(tensor, head.data(), size_t(h) * tensor->nb[2], head.size() * sizeof(uint16_t));
            for (int pos = 0; pos < length; ++pos) {
                const size_t row = size_t(pos) * heads + h;
                std::copy_n(head.data() + size_t(pos) * dim, dim, packed.data() + row * dim);
            }
        }
        out.write(reinterpret_cast<const char *>(packed.data()), std::streamsize(packed.size() * sizeof(uint16_t)));
    }
    out.close();
    return bool(out);
}
}

int main(int argc, char **argv) {
    static_assert(sizeof(int) == sizeof(int32_t));
    const uint16_t one = 1;
    if (argc != 6 || std::string(argv[1]) != "--device" ||
        *reinterpret_cast<const unsigned char *>(&one) != 1) {
        std::cerr << "Usage on a little-endian host: dump-kv-handoff --device CPU|MTL0 model.gguf sealed_ids.bin out_dir\n";
        return 1;
    }
    std::ifstream input(argv[4], std::ios::binary | std::ios::ate);
    const auto bytes = input.tellg();
    if (bytes < 18 * std::streamoff(sizeof(int32_t)) ||
        bytes > YUE2_CONTEXT * std::streamoff(sizeof(int32_t)) || bytes % sizeof(int32_t) != 0) {
        std::cerr << "Invalid sealed prefix length\n";
        return 1;
    }
    std::vector<int32_t> ids(size_t(bytes) / sizeof(int32_t));
    input.seekg(0);
    if (!input.read(reinterpret_cast<char *>(ids.data()), bytes) ||
        ids[ids.size() - 18] != YUE2_MUSIC_START || ids.back() != YUE2_MUSIC_END ||
        !std::all_of(ids.end() - 17, ids.end() - 1, [](int id) {
            return id >= YUE2_CODEC_OFFSET && id < YUE2_CODEC_OFFSET + YUE2_CODEC_SIZE;
        })) {
        std::cerr << "Expected MUSIC_START, 16 semantic IDs and MUSIC_END at the end of the prefix\n";
        return 1;
    }
    if (!backend_set_device(argv[2])) {
        return 1;
    }
    Qwen3LM lm;
    if (!qw3lm_load(&lm, argv[3], {})) {
        return 1;
    }
    Qw3lmKvCache kv;
    qw3lm_kv_init(&kv, lm.cfg, lm.backend);
    const int length = int(ids.size());
    std::vector<float> logits(lm.cfg.vocab_size);
    const std::filesystem::path out(argv[5]);
    std::filesystem::create_directories(out);
    bool ok = lm.cfg.n_layers == 38 && lm.cfg.n_kv_heads == 8 && lm.cfg.head_dim == 128 &&
              qw3lm_kv_sets(&kv, 1) &&
              qw3lm_forward(&lm, &kv, ids.data(), length, 0, logits.data(), 0, lm.cfg.vocab_size) &&
              kv.pos[0] == length &&
              dump_cache(out / "kv_k.bin", kv.k[0], lm.cfg, length) &&
              dump_cache(out / "kv_v.bin", kv.v[0], lm.cfg, length);
    if (ok) {
        std::ofstream ids_out(out / "ar_ids.bin", std::ios::binary);
        ids_out.write(reinterpret_cast<const char *>(ids.data()), bytes);
        ids_out.close();
        ok = bool(ids_out);
    }
    qw3lm_kv_free(&kv);
    qw3lm_free(&lm);
    if (!ok) {
        std::cerr << "Could not export the sealed KV handoff\n";
        return 1;
    }
    std::cerr << "Exported F16 K and V [38," << length << ",8,128]\n";
}
"""

CASES_SOURCE = r"""
#include "bpe.h"
#include "prompt.h"

#include <fstream>
#include <iostream>

static void print_ids(const std::vector<int> &ids) {
    for (int id : ids) {
        std::cout << ' ' << id;
    }
    std::cout << '\n';
}

int main(int argc, char **argv) {
    if (argc == 6 && std::string(argv[1]) == "cfg") {
        const size_t vocab = 184704;
        std::vector<float> c(vocab), s(vocab), u(vocab), mixed(vocab);
        for (const auto &input : {std::make_pair(argv[2], c.data()), std::make_pair(argv[3], s.data()),
                                  std::make_pair(argv[4], u.data())}) {
            std::ifstream stream(input.first, std::ios::binary);
            if (!stream.read(reinterpret_cast<char *>(input.second), vocab * sizeof(float)) || stream.peek() != EOF) {
                return 1;
            }
        }
        const float cfg_scale = 2.4f, lyrics_scale = 1.6f;
        const float *cond = c.data(), *styled = s.data(), *uncond = u.data();
        for (size_t k = 0; k < vocab; ++k) {
            // The dual guidance expression from pinned generate.h.
            mixed[k] = uncond[k] + cfg_scale * (styled[k] - uncond[k]) + lyrics_scale * (cond[k] - styled[k]);
        }
        std::ofstream result(argv[5], std::ios::binary);
        result.write(reinterpret_cast<const char *>(mixed.data()), vocab * sizeof(float));
        result.close();
        return result ? 0 : 1;
    }
    if (argc != 2) {
        return 1;
    }
    BPETokenizer tok;
    if (!load_bpe_from_gguf(&tok, argv[1])) {
        return 1;
    }
    const auto encode = [&tok](const std::string &text) { return bpe_encode(&tok, text); };
    const auto score = encode("X:1\nM:4/4\nL:1/8\nK:C\nCDEF GABc |\n");
    std::cout << "score";
    print_ids(score);
    for (const auto &prompt : {std::make_pair("vocal", "English, indie folk, acoustic guitar, 84 BPM"),
                               std::make_pair("instrumental", "Instrumental, post-rock, atmospheric electric guitar, cello, warm drums, 96 BPM")}) {
        const std::string lyrics = std::string(prompt.first) == "vocal" ? "[Verse]\nHello world\n" : "";
        for (const auto &mode : YUE2_COT_MODES) {
            const auto cot = mode.mode;
            std::cout << prompt.first << ' ' << mode.name << " C";
            print_ids(yue2_build_prompt_ids(encode, cot, prompt.second, lyrics, &score));
            std::cout << prompt.first << ' ' << mode.name << " S";
            print_ids(yue2_build_prompt_ids(encode, cot, prompt.second, "", &score));
            std::cout << prompt.first << ' ' << mode.name << " U";
            print_ids(yue2_build_negative_ids(encode, cot, &score));
            std::cout << prompt.first << ' ' << mode.name << " plan_prefix";
            print_ids(yue2_build_prompt_ids(encode, cot, prompt.second, lyrics, nullptr));
        }
    }
}
"""

NOTES = r"""
# Ruach Studio 2.1.1 oracle contracts

## Y0 · Text, prompts and sampling

- `build/src/bpe.h` uses NFC, followed by a first-match Qwen/GPT-2-style pre-tokenizer. The precedence is case-insensitive ASCII contraction suffixes, a letter run with up to one leading non-letter/non-number/non-CRLF character, a single Unicode number, a symbol run with optional leading ASCII space and following CR/LF, then whitespace. Whitespace through the last newline is kept together, and whitespace before text otherwise leaves its final character available to the next match. Byte encoding is GPT-2's byte-to-Unicode table. Each BPE pass merges one adjacent pair of lowest rank, breaking equal ranks by the leftmost occurrence, then rescans the chunk. The tokenizer reads 151851 entries and 151387 merges from the GGUF. The text path treats a string resembling a protocol marker as ordinary text. The protocol adds markers by their numeric IDs.
- `prompt.h` and `pipeline.h` use C = instruction/tags/style/lyrics, S = the same stream with empty lyrics, U = the instruction alone. The positive text is assembled as a single string before tokenization, including a newline after the lyrics. Every stream starts with EOD 151643. In full/melody the score-generation prefix stops at ABC_START 151847 and the media prefixes use 151847, shared ordinary-vocabulary ABC IDs, ABC_END 151848 and MUSIC_START 151851. Off mode puts an empty ABC slot on C and S, and U goes directly from the instruction to MUSIC_START. The fixture uses fixed synthetic ABC IDs for full/melody and also records the planning prefix. Instrumental C and S are identical in all three modes.
- `generate.h` applies dual guidance as `U + cfg_scale*(S-U) + cfg_lyrics*(C-S)` and single guidance as `U + cfg_scale*(C-U)` in float. ABC is planned without this guidance. `test-sampling` takes one already-mixed dense F32 logit vector. `golden-cases cfg` uses the pinned dual expression to generate that input from the three supplied dense vectors.
- `sampling.h` restricts ABC content to 0–151642 inclusive with EOS 151848, and semantic content to 151853–184620 inclusive with EOS 151852. EOS is added at `step >= min_tokens`. Defaults in `temperature, top_p, top_k, repetition_penalty, window, min, max` order are ABC `0.98, 0.95, 50, 1.005, 100, 200, 6144` and semantic `0.92, 0.95, 100, 1.3, 100, 750, 12000`. In the final W content IDs, each ID's score is changed once by `alpha = powf(penalty, frequency)`: multiply a negative by alpha, divide a nonnegative by alpha. Temperature divides scores, with zero selecting the first strict argmax. Top-k includes every score at least the k-th score. Both sorts compare only scores, so tied order follows the compiled C++ standard library's sort behavior. Top-p sums double exponentials after float32 subtraction of the top score and stops before the next candidate once the previous cumulative mass is strictly greater than p. The threshold-crossing candidate stays. The surviving probabilities are renormalized and stored as dense F32.
- `philox.h` and `sampling.h` use Philox4x32-10 with key `(seed_low32, seed_high32)` and counter `(step_low32, step_high32, token_id, 0)`. The two multiply constants are `D2511F53, CD9E8D57`, and the two Weyl increments are `9E3779B9, BB67AE85`. Use result word x. Let `u = float(x)*2^-32 + 2^-33`, using the pinned float expression. Draw by strict argmax of `p / -logf(u)`, with `p` the float-cast candidate softmax. The production draw index restarts at zero for each stage, with the per-sequence seed offset by the sequence index. The draw index starts at zero in `test-draw`; it reconstructs candidates from positive probabilities with `logf`, traverses them by ascending token ID and swaps the first strict maximum to the front. Native draw and BPE harness output IDs as F32.
- `torch-cpu-rng.h` seeds `std::mt19937` from the low 32 bits. Uniform is its word's low 24 bits times `2^-24`. Pre-fill N uniforms, then Box–Muller each complete 16-value block, pairing j with j+8. Compute `r=sqrtf(-2*logf(1-u[j]))`, `theta=float(2*pi*double(u[j+8]))`, then write `r*cosf(theta)` and `r*sinf(theta)`. For N not divisible by 16 redraw the trailing 16 uniforms after the initial pass, overwriting any overlap. The pinned normal helper and harness require N >= 16. NAR generates this noise on CPU for either device.
- `score-guard.h` inspects the first 40 lines through the first column-zero K field, trims line-ending CR/spaces/tabs and leading spaces in values, and takes the first M/L/Q. The accepted meter is one or two digits / one or two digits, C, or C|. Note length is 1 / one to three digits. If present, tempo is two or three digits, optionally preceded by one/two digits / one/two digits and '='. Key is A–G, optional #/b, optional m/min/maj/dor/phr/lyd/mix/aeo/loc/ion, case-insensitive. Three consecutive colons anywhere are a fault. A quoted item on a non-comment, non-field line is a fault if it spans a bar line or contains at least two lowercase a/c/d/e/f/g notes at non-letter boundaries, each followed by optional octave marks then a digit. Missing K alone passes with a warning. A missing K with another fault, or a malformed K, fails. A score with no played note yields a warning if otherwise accepted. Optional score fill is off by default.

## Y1 · AR and cache handoff

- `test-lm` prefills every ID except the last into the branch's own set. It dumps one full-vocabulary F32 vector at the last prefilled position. A single batched decode then feeds the three last IDs and writes one full-vocabulary vector per set. The requested branches have lengths 3, 4, 3, with prefill lengths 2, 3, 2. Files are `ar_{cpu,mtl}_{prefill,decode}_{0,1,2}_logits.bin` and contain exactly 184704 values each. The local harness adds KV/model cleanup after the final output and success message to release Metal residency sets.
- `Qw3lmKvCache` is F16 here. AR normalizes K per head, applies type-2 (split-half) RoPE, and writes that K plus projected V via ggml set_rows. Per-layer set views are ggml `[D, S, Nkv]` with D fastest and S the cache capacity. The export reads each head using the original tensor's head stride, then packs only live positions as little-endian `[layer, position, kv_head, head_dim]`, D fastest. No padded rows or headers. The sealed IDs are raw LE int32 and shared by both backends. The fixed 16 codes deliberately cover low, high and interior entries of the semantic range.

## Y2 · Sound flow

- `test-nar` freshly prefills the exact sealed AR sequence into set 0. The NAR reads the first A KV positions without changing them. Each variation pads its latent input with two all-zero rows for LATENT_START and LATENT_END, applies the biased latent projection, adds the time MLP and local frame position embedding, runs bidirectional attention over AR prefix + latent block and strips the sentinel predictions before returning velocity. Local position features start at zero and interleave sin/cos. NAR RoPE positions instead start at A. AR and local K/V are joined on position as F16 with scale `1/sqrt(head_dim)`; no causal mask is applied to real keys. The optional CUDA masked padding was inactive here.
- Raw solver time is the logit of the F32 grid time, saturated to ±20 with explicit endpoint branches. Inside NAR, compute sigmoid(raw_t), then `shift*sigmoid/(1+(shift-1)*sigmoid)`; this checkpoint has shift 1. The 256 time features put the 128 cosines first and 128 sines second with frequencies `expf(-logf(10000)*i/128)`. The fixture evaluates raw 0 and 20 and solves four midpoint steps. Step i starts at `t=1-i/steps` with step size `dt=1/steps`. Midpoint evaluates at x minus the first velocity times dt/2 and t minus dt/2, then subtracts the midpoint velocity times dt from x.
- E2E uses eight AB2 steps. Step 0 subtracts Euler `dt*v0`; subsequent steps subtract `dt*(1.5*v_i-0.5*v_{i-1})`. The `_xt` dump is after the step, and for AB2 the `_second` dump holds the current velocity copied for the following step. E2E debug dumps are `i32 rank, i32[rank] shape, f32 payload`, including the E2E debug `ar_ids`. The E2E `output.vae` is headerless, time-major F32. Token CSV uses codec-relative IDs. E2E raw PCM is provided as interleaved F32 with its original headered copy in the debug tree.

## Y3 · VAE and WAV

- VAE-RS x3 v1 uses F32 weights with three pre-decoder residual units and six units per upsampling block. Strides are 6, 5, 4, 4, 2, 2. Graph input is time-major [T,64], and the test's output is planar [2,1920*T-64] at 48 kHz. The 64-sample crop is at the end. A core of 64 and the model's 60-frame halo produce tiles on [max(0,start-60), min(T,end+60)). Keep samples beginning at `(start-left)*1920`, with global core end capped at `1920*T-64`. Concatenate without crossfade. T <= core uses direct decode. The generated latent pattern is a dyadic, nonzero signal with asymmetric impulses on either side of the seams.
- `yue-synth` writes the decoded waveform directly, with the request’s default signed 24-bit PCM. Server take exports apply a raised cosine to both channels for the first `n=min(T_audio, floor(ms*48000/1000))` samples, using `0.5*(1-cosf(float(pi)*k/n))` for k=0…n−1. The default 10 ms means 480 samples; 0 disables the server ramp. Bare server VAE output and the CLI fixture bypass this ramp.
"""


def latent(T):
    values = [((37*t + 19*c + 3*t*c) % 127 - 63) / 128 for t in range(T) for c in range(64)]
    for t, c, v in ((0, 5, .75), (63, 7, .875), (64, 41, -.9375), (127, 13, -.6875), (128, 53, .8125), (191, 23, .625), (192, 61, -.75)):
        if t < T:
            values[t*64+c] += v
    return struct.pack(f'<{len(values)}f', *values)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def json_file(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def pack(path, dtype, values):
    path.write_bytes(struct.pack(f"<{len(values)}{dtype}", *values))


def values(path, dtype="f", offset=0):
    data = path.read_bytes()[offset:]
    if dtype == "e":
        return [x for (x,) in struct.iter_unpack("<e", data)]
    result = array(dtype)
    result.frombytes(data)
    return result


def model_info(path, expected_bytes, expected_tensors):
    def read(fmt):
        return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))

    def skip_string():
        n, = read("Q")
        f.seek(n, 1)

    def skip_value(kind, count=1):
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if kind in sizes:
            f.seek(sizes[kind] * count, 1)
        elif kind == 8:
            for _ in range(count):
                skip_string()
        elif kind == 9:
            for _ in range(count):
                base, n = read("IQ")
                skip_value(base, n)
        else:
            raise ValueError(f"Unknown GGUF metadata type {kind}")

    with path.open("rb") as f:
        magic, version, tensors, metadata = read("4sIQQ")
        require(magic == b"GGUF" and version == 3, f"{path}: expected GGUF v3")
        for _ in range(metadata):
            skip_string()
            kind, = read("I")
            skip_value(kind)
        types = Counter()
        for _ in range(tensors):
            skip_string()
            dims, = read("I")
            f.seek(8 * dims, 1)
            type_id, _ = read("IQ")
            types[{0: "F32", 1: "F16", 30: "BF16"}.get(type_id, str(type_id))] += 1
    require(path.stat().st_size == expected_bytes and tensors == expected_tensors, f"{path}: model identity mismatch")
    return {"path": str(path), "bytes": expected_bytes, "sha256": digest(path), "gguf_version": version,
            "tensor_count": tensors, "tensor_dtypes": dict(sorted(types.items()))}


def configure(src, build, env):
    def invoke(*args):
        subprocess.run(tuple(map(str, args)), cwd=build, env=env, check=True)

    if not (src / ".git").exists():
        invoke("git", "clone", "--no-checkout", "--depth", "1", "--branch", "v2.1.1", REMOTE, src)
        invoke("git", "-C", src, "checkout", "--detach", PIN)
    head = subprocess.check_output(["git", "-C", src, "rev-parse", "HEAD"], cwd=build, env=env, text=True).strip()
    require(head == PIN, f"{src} is at {head}; expected {PIN}")
    project = src / "build"
    for name, source in (("dump-kv-handoff", KV_SOURCE), ("golden-cases", CASES_SOURCE)):
        (project / "tools" / f"{name}.cpp").write_text(source.lstrip("\n"), encoding="utf-8")
    cmake = project / "CMakeLists.txt"
    extra = """
# Golden parity helpers (external to the pinned oracle).
add_executable(dump-kv-handoff tools/dump-kv-handoff.cpp)
link_ggml_backends(dump-kv-handoff)
add_executable(golden-cases tools/golden-cases.cpp)
link_ggml_backends(golden-cases)
"""
    cmake_text = cmake.read_text()
    if extra not in cmake_text:
        cmake.write_text(cmake_text + extra)
    lm_harness = project / "tests/test-lm.cpp"
    base_lm = subprocess.check_output(["git", "-C", src, "show", f"{PIN}:build/tests/test-lm.cpp"], env=env, text=True)
    fixed_lm = base_lm.replace("    return 0;\n}", "    qw3lm_kv_free(&kv);\n    qw3lm_free(&lm);\n    return 0;\n}")
    require(lm_harness.read_text() in (base_lm, fixed_lm), f"{lm_harness} contains other edits")
    lm_harness.write_text(fixed_lm)
    invoke("cmake", "-S", project, "-B", build, "-DCMAKE_BUILD_TYPE=Release", "-DGGML_METAL=ON")
    invoke("cmake", "--build", build, "-j", "--target", "test-bpe", "test-sampling", "test-draw", "test-rng",
           "test-lm", "test-nar", "test-vae", "yue-synth", "dump-kv-handoff", "golden-cases", "test-score-guard")


class Suite:
    def __init__(self, out, scratch, build, lm, vae, env):
        self.out, self.scratch, self.build, self.lm, self.vae, self.env = out, scratch, build, lm, vae, env
        self.entries = {}
        self.pairs = {}
        out.mkdir(parents=True, exist_ok=True)
        scratch.mkdir(parents=True, exist_ok=True)

    def run(self, tag, executable, *args, device=None, capture=False):
        log = self.scratch / f"{tag}.log"
        argv = [self.build / executable]
        if device:
            argv.extend(["--device", device])
        argv.extend(args)
        with log.open("w") as f:
            res = subprocess.run(tuple(map(str, argv)), cwd=self.build, env=self.env, stderr=f,
                                 stdout=subprocess.PIPE if capture else f, text=True)
        stderr = log.read_text()
        require(res.returncode == 0, f"{tag} returned {res.returncode}; see {log}")
        if device:
            require(f"backend: {device} " in stderr, f"{tag} did not select {device}; see {log}")
            require("FATAL" not in stderr, f"{tag} logged a fatal error; see {log}")
        return res.stdout

    def record(self, name, dtype, shape, layout, producer, device, *, encoding="raw", header_bytes=0):
        path = self.out / name
        dtype_bytes = {"F16": 2, "F32": 4, "I32": 4, "I16": 2}
        if encoding in ("raw", "debug-v1"):
            size = math.prod(shape) * dtype_bytes[dtype] + header_bytes
            require(path.stat().st_size == size, f"{name}: expected {size} bytes")
        self.entries[name] = {"bytes": path.stat().st_size, "sha256": digest(path), "dtype": dtype,
                              "shape": list(shape) if shape is not None else None, "layout": layout,
                              "encoding": encoding, "endian": "little" if dtype in dtype_bytes and encoding != "csv" else None,
                              "header_bytes": header_bytes, "producer": producer, "device": device}

    def tensor(self, name, shape, layout, producer, device="CPU", dtype="F32"):
        self.record(name, dtype, shape, layout, producer, device)

    def pair(self, name, cpu, mtl):
        self.pairs[name] = (cpu, mtl)

    def text_and_rng(self):
        text_cases = {}
        for name, text in TEXTS.items():
            source, output = self.scratch / "bpe.txt", self.scratch / "bpe.bin"
            source.write_bytes(text.encode("utf-8"))
            self.run(f"bpe_{name}", "test-bpe", self.lm, source, output)
            text_cases[name] = {"text": text, "ids": [int(x) for x in values(output)]}
        require(text_cases["nfc"]["ids"] == text_cases["nfd"]["ids"], "NFC case mismatch")

        reply = self.run("prompts", "golden-cases", self.lm, capture=True).splitlines()
        score = list(map(int, reply[0].split()[1:]))
        prompts = {key: {"style": fields[0], "lyrics": fields[1], "modes": {}}
                   for key, fields in [("vocal", VOCAL), ("instrumental", INSTRUMENTAL)]}
        for line in reply[1:]:
            kind, cot, branch, *ids = line.split()
            prompts[kind]["modes"].setdefault(cot, {})[branch] = list(map(int, ids))
        for modes in prompts["instrumental"]["modes"].values():
            require(modes["C"] == modes["S"], "Instrumental C and S differ")
        json_file(self.out / "bpe_cases.json", {"test_bpe": text_cases, "fixed_abc_text": ABC, "fixed_abc_ids": score,
                                               "prompts": prompts, "instrumental_C_equals_S": True})
        self.record("bpe_cases.json", "JSON", None, "UTF-8", "test-bpe + golden-cases", "CPU", encoding="json")
        prefix = prompts["instrumental"]["modes"]["off"]["C"]
        require(prefix[-1] == 151851, "MUSIC_START missing")
        pack(self.out / "ar_sealed_ids.bin", "i", prefix + [CODEC + c for c in CODES] + [151852])
        self.tensor("ar_sealed_ids.bin", (len(prefix) + len(CODES) + 1,), "AR positions", "golden-cases + fixed codes", dtype="I32")

        rng_cases = []
        for seed, count, kind, filename in [
            (42, 1024, "normal", "noise_42_t16.bin"), (4646, 1024, "normal", "noise_4646_t16.bin"),
            (42, 17, "normal", "rng_normal_42_n17.bin"), (4646, 31, "normal", "rng_normal_4646_n31.bin"),
            (42, 32, "uniform", "rng_uniform_42_n32.bin"), (4646, 32, "uniform", "rng_uniform_4646_n32.bin"),
        ]:
            self.run(filename, "test-rng", seed, count, kind, self.out / filename)
            shape = (16, 64) if count == 1024 else (count,)
            self.tensor(filename, shape, "frame, channel" if count == 1024 else "generator order", "test-rng")
            output = values(self.out / filename)
            rng_cases.append({"seed": seed, "distribution": kind, "count": count,
                              "file": filename, "first_values": list(output[:16])})

        draws = []
        for vector_name, probs in [("sparse", [0., .125, 0., .25, .5, .125, 0.]), ("tie", [.25, .25, 0., .25, .25])]:
            base = f"draw_{vector_name}"
            pack(self.out / f"{base}_probs.bin", "f", probs)
            self.tensor(f"{base}_probs.bin", (len(probs),), "token ID", "fixed input")
            for seed in (42, 4646, 1311768467463790320, -1):
                name = f"{base}_{seed}_ids.bin"
                self.run(name, "test-draw", self.out / f"{base}_probs.bin", seed, 32, self.out / name)
                self.tensor(name, (32,), "draw step 0..31; token IDs encoded as F32", "test-draw")
                draws.append({"seed": seed, "seed_decimal": str(seed), "steps": [0, 31], "probabilities": probs,
                              "input": f"{base}_probs.bin", "file": name, "ids": [int(x) for x in values(self.out / name)]})

        sampling = self.sampling()
        json_file(self.out / "rng_cases.json", {"rng": rng_cases, "draw": draws, "sampling": sampling})
        self.record("rng_cases.json", "JSON", None, "UTF-8", "test-rng + test-draw + test-sampling", "CPU", encoding="json")
        return len(prefix)

    def sampling(self):
        sampled = []

        def logits(name, scores):
            filename = f"sampling_{name}_logits.bin"
            pack(self.out / filename, "f", scores)
            self.tensor(filename, (V,), "token ID", "fixed input")
            return filename

        def run_case(name, phase, step, source, history, **context):
            history_name = f"sampling_{name}_history.bin"
            probabilities = f"sampling_{name}_probs.bin"
            pack(self.out / history_name, "i", history)
            self.tensor(history_name, (len(history),), "oldest to newest", "fixed input", dtype="I32")
            self.run(name, "test-sampling", self.out / source, self.out / history_name, step, phase, self.out / probabilities)
            self.tensor(probabilities, (V,), "token ID", "test-sampling")
            support = [[i, x] for i, x in enumerate(values(self.out / probabilities)) if x > 0]
            require(math.isclose(sum(x for _, x in support), 1.0, abs_tol=2e-7), f"Invalid distribution: {name}")
            sampled.append(dict(name=name, phase=phase, step=step, logits=source, history_file=history_name,
                                history=history, probabilities=probabilities, nonzero_id_probability=support, **context))
            return {i for i, _ in support}

        c, s, u = ([-40.] * V for _ in range(3))
        for scores, es, masked, shift in [(c, 3., 87., .125), (s, 2., 92., .25), (u, 1., 95., .375)]:
            scores[151852], scores[0], scores[184621] = es, masked, masked
            for j, delta in enumerate((.8, .6, .4, -.4, -.6, -.8, .2, -.2)):
                scores[CODEC + j] = delta + shift * (1 if j % 2 == 0 else -1)
        c_name, s_name, u_name = (logits(f"cfg_{branch}", vector) for branch, vector in zip(("C", "S", "U"), (c, s, u)))
        mixed = "sampling_cfg_mixed_logits.bin"
        self.run("cfg_mix", "golden-cases", "cfg", self.out / c_name, self.out / s_name, self.out / u_name, self.out / mixed)
        self.tensor(mixed, (V,), "token ID", "golden-cases cfg")
        history = [CODEC, CODEC+1, CODEC+1, CODEC+2, CODEC+2, CODEC+2,
                   CODEC+3, CODEC+4, CODEC+4, CODEC+5, CODEC+5, CODEC+5]
        for step in (749, 750):
            support = run_case(f"semantic_floor_{step}", "semantic", step, mixed, history,
                               cfg={"C": c_name, "S": s_name, "U": u_name, "cfg_scale": 2.4, "cfg_lyrics": 1.6})
            require((151852 in support) == (step == 750) and all(151852 <= t <= 184620 for t in support),
                    "Semantic phase range/floor mismatch")

        abc = [-40.] * V
        abc[151848], abc[151643], abc[184620] = 1.5, 90., 100.
        for j, score in enumerate((1., .7, .2, -.4, -.7, -1., -1.2)):
            abc[100+j] = score
        abc_name = logits("abc", abc)
        for step in (199, 200):
            support = run_case(f"abc_floor_{step}", "abc", step, abc_name, [100, 101, 101, 103, 103, 103])
            require((151848 in support) == (step == 200) and all(t < 151643 or t == 151848 for t in support),
                    "ABC phase range/floor mismatch")

        # Isolate both penalty signs from EOS and guidance. All six IDs stay in
        # the nucleus, so changed scores remain observable for every frequency.
        penalty = [-40.] * V
        penalty[CODEC:CODEC+6] = [.37, .32, .27, -.07, -.08, -.09]
        penalty_input = logits("penalty", penalty)
        penalty_ids = set(range(CODEC, CODEC+6))
        repetitions = ([CODEC] + [CODEC+1]*2 + [CODEC+2]*3 +
                       [CODEC+3] + [CODEC+4]*2 + [CODEC+5]*3)
        require(run_case("semantic_penalty_baseline", "semantic", 0, penalty_input, []) == penalty_ids,
                "Unpenalized control lost a candidate")
        require(run_case("semantic_penalty_window", "semantic", 12, penalty_input,
                         [CODEC+5]*4 + [CODEC+1000]*88 + repetitions,
                         repeat_counts_by_id={str(CODEC+i): 1+i%3 for i in range(6)}) == penalty_ids,
                "Penalty case lost a candidate")

        ties = [-40.] * V
        ties[CODEC:CODEC+101] = [0.] * 101
        support = run_case("semantic_top_k_ties", "semantic", 0, logits("ties", ties), [],
                           tied_at_top_k=101, top_k=100, top_p=0.95)
        require(len(support) == 96, "Top-k ties/top-p fixture did not hit the expected support")
        return sampled

    def ar_nar(self, device, suffix, prefix_len):
        seqs = []
        for branch in BRANCHES:
            if seqs:
                seqs.append("/")
            seqs.extend(branch)
        self.run(f"ar_{suffix}", "test-lm", self.lm, self.out / f"ar_{suffix}", *seqs, device=device)
        for kind in ("prefill", "decode"):
            for branch in range(3):
                self.tensor(f"ar_{suffix}_{kind}_{branch}_logits.bin", (V,), "vocabulary ID", "test-lm", device)

        kv_dir = self.scratch / f"kv_{suffix}"
        sealed = self.out / "ar_sealed_ids.bin"
        self.run(f"kv_{suffix}", "dump-kv-handoff", self.lm, sealed, kv_dir, device=device)
        require((kv_dir / "ar_ids.bin").read_bytes() == sealed.read_bytes(), f"{device} input IDs changed")
        for tensor in ("k", "v"):
            name = f"ar_sealed_kv_{tensor}_{suffix}.bin"
            shutil.copyfile(kv_dir / f"kv_{tensor}.bin", self.out / name)
            self.tensor(name, (38, prefix_len + 17, 8, 128), "layer, AR position, KV head, head dimension",
                        "dump-kv-handoff", device, "F16")
        for kind, mode, arg in NAR:
            name = f"nar_{kind}_{suffix}.bin"
            self.run(name, "test-nar", self.lm, sealed, self.out / "noise_4646_t16.bin", 16, 1, mode, arg,
                     self.out / name, device=device)
            self.tensor(name, (16, 64), "latent frame, channel (one variation)", "test-nar", device)

    def vae_cases(self, device, suffix):
        for t, core in TILES:
            name = f"vae_t{t}_{'tiled64' if core else 'full'}_{suffix}.bin"
            self.run(name, "test-vae", self.vae, self.out / f"vae_latent_t{t}.bin", t, self.out / name,
                     *((core,) if core else ()), device=device)
            self.tensor(name, (2, 1920*t - 64), "planar, channel then time (left then right)", "test-vae", device)

    def end_to_end(self):
        root = "e2e_inst_4s"
        target = self.out / root
        dump = target / "dump"
        dump.mkdir(parents=True, exist_ok=True)
        json_file(target / "request.json", REQUEST)
        self.run("e2e", "yue-synth", "--model", self.lm, "--vae", self.vae, "--request", target/"request.json",
                 "--lm-seed", 4646, "--seed", 4646, "--dump", dump, "--tokens", target/"tokens.csv",
                 "--latent", target/"output.vae", "--out", target/"output.wav", device="MTL0")
        log = (self.scratch / "e2e.log").read_text()
        require(all(f"{stage} backend: MTL0 " in log for stage in ("LM", "NAR", "VAE")),
                "End-to-end backend mismatch")
        self.record(f"{root}/request.json", "JSON", None, "UTF-8", "fixed request", None, encoding="json")
        self.record(f"{root}/output.json", "JSON", None, "UTF-8 replay request", "yue-synth", "MTL0", encoding="json")
        codes = list(map(int, (target/"tokens.csv").read_text().strip().split(",")))
        n = len(codes)
        require(n == 100 and all(0 <= x < 32768 for x in codes), "E2E semantic stream mismatch")
        self.record(f"{root}/tokens.csv", "I32", (n,), "one CSV row of codec-relative IDs",
                    "yue-synth", "MTL0", encoding="csv")
        self.tensor(f"{root}/output.vae", (n, 64), "latent frame, channel", "yue-synth", "MTL0")
        names = {"ar_ids", "noise", "nar_x0", "vae_audio", "temb_t", "hidden_after_input", "layer0_sa_output"}
        names.update(f"hidden_after_layer{i}" for i in (0, 7, 14, 21, 27))
        names.update(f"nar_step{i}_{kind}" for i in range(8) for kind in ("first", "second", "xt"))
        require({p.stem for p in dump.glob("*.bin")} == names, "E2E debug files differ from the pinned contract")
        layouts = {"ar_ids": "AR position; IDs stored as F32", "vae_audio": "interleaved time, channel",
                   "temb_t": "hidden feature"}
        for stem in sorted(names):
            data = (dump / f"{stem}.bin").read_bytes()
            ndim, = struct.unpack_from("<i", data)
            require(ndim in (1, 2), f"Unexpected debug rank in {stem}")
            shape = struct.unpack_from(f"<{ndim}i", data, 4)
            header = 4 * (ndim + 1)
            layout = layouts.get(stem, "query position with sentinels, hidden feature" if
                                 stem.startswith(("hidden", "layer")) else "latent frame, channel")
            self.record(f"{root}/dump/{stem}.bin", "F32", shape, layout, "yue-synth --dump", "MTL0",
                        encoding="debug-v1", header_bytes=header)
        e2e_ids = values(dump/"ar_ids.bin", offset=8)
        require(e2e_ids[-n-2] == 151851 and e2e_ids[-1] == 151852 and
                e2e_ids[-n-1:-1].tolist() == [CODEC+x for x in codes], "E2E debug IDs do not match CSV")
        require((dump/"nar_x0.bin").read_bytes()[12:] == (target/"output.vae").read_bytes(),
                "E2E latent differs from final NAR debug state")
        for step in range(8):
            require((dump/f"nar_step{step}_first.bin").read_bytes() == (dump/f"nar_step{step}_second.bin").read_bytes(),
                    f"E2E AB2 velocity-history mismatch at step {step}")

        frames = 1920*n - 64
        pcm = (dump/"vae_audio.bin").read_bytes()[12:]
        (target/"pcm_f32_interleaved.bin").write_bytes(pcm)
        self.tensor(f"{root}/pcm_f32_interleaved.bin", (frames, 2), "interleaved time, channel", "yue-synth --dump", "MTL0")
        with wave.open(str(target/"output.wav"), "rb") as wav:
            require((wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()) ==
                    (2, 3, 48000, frames), "Unexpected WAV format")
            wav_data = wav.readframes(frames)
        self.record(f"{root}/output.wav", "I24", (frames, 2), "interleaved L/R, 48000 Hz", "yue-synth", "MTL0",
                    encoding="RIFF PCM", header_bytes=44)
        self.entries[f"{root}/output.wav"]["endian"] = "little"
        samples = values(target/"pcm_f32_interleaved.bin")
        require(all(map(math.isfinite, samples)), "Nonfinite raw PCM")
        peak = max(map(abs, samples))
        clipped = sum(abs(x) >= 1.0 for x in samples)
        channel_rms = [math.sqrt(math.fsum(x*x for x in samples[c::2])/frames) for c in range(2)]
        require(0 < peak < 1 and all(channel_rms), "E2E PCM is silent or clipped")
        # The s24 C++ encoder rounds the scaled product to float32, then truncates to int.
        packed = bytearray()
        for sample in samples:
            rounded, = struct.unpack("<f", struct.pack("<f", sample * 8388607.0))
            packed.extend(int(rounded).to_bytes(3, "little", signed=True))
        require(wav_data == packed, "WAV PCM does not match the float dump by oracle quantization")
        return {"device": "MTL0", "request": REQUEST, "lm_seed": 4646, "noise_seed": 4646, "codec_frames": n,
                "ar_ids_count": len(e2e_ids), "sample_rate_hz": 48000, "samples_per_channel": frames,
                "seconds": frames / 48000, "pcm_peak": peak, "pcm_rms_per_channel": channel_rms,
                "clipped_samples": clipped, "nonfinite_samples": 0, "wav_matches_f32_after_pcm24_quantization": True,
                "audition": "Signal checks only; no listening or vocal-content classification performed."}

    def generate(self):
        self.run("score_guard", "test-score-guard")
        prefix_len = self.text_and_rng()
        for t in (1, 65, 193):
            name = f"vae_latent_t{t}.bin"
            (self.out/name).write_bytes(latent(t))
            self.tensor(name, (t, 64), "latent frame, channel", "fixed dyadic input")
        with ThreadPoolExecutor(5) as pool:
            e2e = pool.submit(self.end_to_end)
            tasks = [pool.submit(method, *args) for device, suffix in DEVICES for method, args in
                     [(self.ar_nar, (device, suffix, prefix_len)), (self.vae_cases, (device, suffix))]]
            for task in tasks:
                task.result()
            audio = e2e.result()

        for kind in ("prefill", "decode"):
            for branch in range(3):
                self.pair(f"ar_{kind}_{branch}_logits", f"ar_cpu_{kind}_{branch}_logits.bin", f"ar_mtl_{kind}_{branch}_logits.bin")
        for tensor in ("k", "v"):
            name = f"ar_sealed_kv_{tensor}"
            self.pair(name, f"{name}_cpu.bin", f"{name}_mtl.bin")
            shutil.copyfile(self.out/f"{name}_cpu.bin", self.out/f"{name}.bin")
            self.entries[f"{name}.bin"] = {**self.entries[f"{name}_cpu.bin"], "alias_of": f"{name}_cpu.bin"}
        for kind, _, _ in NAR:
            name = f"nar_{kind}"
            self.pair(name, f"{name}_cpu.bin", f"{name}_mtl.bin")
        for t, core in TILES:
            name = f"vae_t{t}_{'tiled64' if core else 'full'}"
            self.pair(name, f"{name}_cpu.bin", f"{name}_mtl.bin")
        return prefix_len, audio


def compare(a_path, b_path, dtype, offset=0):
    a, b = values(a_path, dtype, offset), values(b_path, dtype, offset)
    require(len(a) == len(b), f"Comparison length differs for {a_path.name}")
    require(all(map(math.isfinite, a)) and all(map(math.isfinite, b)), f"Nonfinite values in {a_path.name} or {b_path.name}")
    aa = math.fsum(x*x for x in a)
    bb = math.fsum(y*y for y in b)
    dot = math.fsum(x*y for x, y in zip(a, b))
    sqerr = math.fsum((x-y)**2 for x, y in zip(a, b))
    return {"count": len(a), "max_abs": max((abs(x-y) for x, y in zip(a, b)), default=0.0),
            "relative_l2": math.sqrt(sqerr/aa) if aa else (None if sqerr else 0.0),
            "cosine": min(1.0, max(-1.0, dot/math.sqrt(aa*bb))) if aa and bb else None,
            "differing_values": sum(x != y for x, y in zip(a, b)),
            "byte_identical": a_path.read_bytes() == b_path.read_bytes()}


def main():
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=Path(os.environ.get("AUDIOMAX_RUACH_SRC", "/tmp/ruach_ref")))
    parser.add_argument("--build", type=Path, default=Path(os.environ.get("AUDIOMAX_RUACH_BUILD", "/tmp/ruach_ref_build")))
    parser.add_argument("--models", type=Path, default=Path(os.environ.get("AUDIOMAX_YUE2_DIR", Path.home() / "Models" / "YuE2-RS-FTW-4.6B")))
    parser.add_argument("--out", type=Path, default=Path(os.environ.get("AUDIOMAX_YUE2_GOLDEN_DIR", "/tmp/audiomax_yue2_golden")))
    parser.add_argument("--runs", type=int, default=2, choices=(1, 2))
    args = parser.parse_args()
    for key in ("src", "build", "models", "out"):
        setattr(args, key, getattr(args, key).resolve())
    require(sys.byteorder == "little" and platform.system() == "Darwin", "Run on a little-endian Metal Mac")
    args.build.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "YUE2_"))}
    configure(args.src, args.build, env)
    args.out.mkdir(parents=True, exist_ok=True)
    lm = args.models / "YuE2-RS-FTW-4.6B-BF16.gguf"
    vae = args.models / "YuE2-VAE-RS-x3_v1-F32.gguf"
    models = {"backbone": model_info(lm, 9179529344, 847), "vae": model_info(vae, 803056768, 427)}
    support = {}
    for filename in ("config.json", "generation_config.json", "qwen.tiktoken", "INFERENCE.md", "INTEGRATION.md"):
        path = args.models / filename
        support[filename] = {"path": str(path), "bytes": path.stat().st_size, "sha256": digest(path)}

    work = Path(tempfile.mkdtemp(prefix="golden-run-", dir=args.build))
    print(f"Logs and repeat outputs: {work}", flush=True)
    one = Suite(args.out, work/"run1", args.build, lm, vae, env)
    prefix_len, audio = one.generate()
    same_device = {"runs": args.runs}
    if args.runs == 2:
        two = Suite(work/"repeat", work/"run2", args.build, lm, vae, env)
        repeat_prefix, repeat_audio = two.generate()
        require(repeat_prefix == prefix_len, "Repeat prefix length differs")
        require(one.entries.keys() == two.entries.keys(), "Repeat artifact inventory differs")
        mismatch = {k: {"device": v["device"], "first_sha256": v["sha256"], "repeat_sha256": two.entries[k]["sha256"]}
                    for k, v in one.entries.items() if v["sha256"] != two.entries[k]["sha256"]}
        same_device.update({"matched": len(one.entries)-len(mismatch), "compared": len(one.entries), "mismatches": mismatch, "e2e_metadata_matches": repeat_audio == audio})

    cross = {}
    for name, (cpu, mtl) in one.pairs.items():
        dtype = "e" if one.entries[cpu]["dtype"] == "F16" else "f"
        cross[name] = {"cpu": cpu, "mtl0": mtl, **compare(args.out/cpu, args.out/mtl, dtype)}
    vae_tiles = {}
    for t in (1, 65, 193):
        for device, suffix in DEVICES:
            full, tiled = (f"vae_t{t}_{kind}_{suffix}.bin" for kind in ("full", "tiled64"))
            vae_tiles[f"vae_t{t}_{suffix}"] = {"reference": full, "tiled": tiled, "device": device,
                                              **compare(args.out/full, args.out/tiled, "f")}

    script = args.out/"generate_all.py"
    if Path(__file__).resolve() != script:
        shutil.copyfile(Path(__file__).resolve(), script)
    (args.out/"REFERENCE_NOTES.md").write_text(NOTES.strip() + "\n", encoding="utf-8")
    one.record("generate_all.py", "Python", None, "UTF-8", "generator", None, encoding="source")
    one.record("REFERENCE_NOTES.md", "Markdown", None, "UTF-8", "generator", None, encoding="markdown")
    manifest = {
        "schema_version": 1,
        "oracle": {"repo": REMOTE, "commit": PIN, "cmake": "Release, GGML_METAL=ON", "ggml_version": "0.29.0",
                   "source": str(args.src), "build": str(args.build), "kv_probe": str(args.build/"dump-kv-handoff"),
                   "local_changes": ["Add dump-kv-handoff and golden-cases targets",
                                     "test-lm frees KV and model after writing logits for Metal teardown"]},
        "machine": {"platform": platform.platform(), "metal_device": subprocess.check_output(
            ["system_profiler", "SPDisplaysDataType"], cwd=args.build, text=True).split("Chipset Model: ", 1)[1].splitlines()[0],
            "compiler": subprocess.check_output(["c++", "--version"], cwd=args.build, text=True).splitlines()[0],
            "devices": [dev for dev, _ in DEVICES]},
        "models": models, "supporting_model_files": support,
        "ar": {"vocab_size": V, "test_lm_branches": BRANCHES, "prefill_lengths": [len(b)-1 for b in BRANCHES],
               "P": prefix_len, "T": 16, "A": prefix_len+17, "sealed_ids": "ar_sealed_ids.bin", "semantic_codes": CODES,
               "kv_shape": [38, prefix_len+17, 8, 128],
               "kv_layout": "LE IEEE F16; (((layer*A + position)*8 + kv_head)*128 + head_dim)*2 is the byte offset",
               "default_unsuffixed_kv_device": "CPU"},
        "nar": {"input_ids": "ar_sealed_ids.bin", "noise": "noise_4646_t16.bin", "variations": 1, "timestep_shift": 1.0,
                "velocity": [{"raw_t": 0, "grid_t_f32": 0.5}, {"raw_t": 20, "grid_t_f32": 1.0}], "midpoint_steps": 4},
        "vae": {"sample_rate_hz": 48000, "hop": 1920, "tail_crop_samples": 64, "tile_core_frames": 64,
                "tile_halo_frames": 60, "t": [1, 65, 193]},
        "e2e": audio, "artifacts": dict(sorted(one.entries.items())),
        "metrics": {"relative_l2": "||comparison-reference||₂/||reference||₂; CPU is reference for cross-device",
                    "cosine": "dot(a,b)/(||a||₂||b||₂), bounded to [-1,1] for rounding",
                    "accumulation": "binary64 with math.fsum for squared norms, squared error and dot product"},
        "cpu_vs_mtl0": cross, "vae_full_vs_tiled": vae_tiles, "same_device_repeatability": same_device,
        "reference_notes": "REFERENCE_NOTES.md",
    }
    temp_manifest = args.out/"manifest.json.tmp"
    json_file(temp_manifest, manifest)
    temp_manifest.replace(args.out/"manifest.json")
    require(not same_device.get("mismatches"), "Artifacts differed on the same-device repeat; see manifest.json")
    print(f"Verified {len(one.entries)} artifacts and {len(cross)} CPU/MTL0 pairs in {args.out}", flush=True)


if __name__ == "__main__":
    main()
