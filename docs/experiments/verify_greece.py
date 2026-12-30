"""Check the two raw prompts in The invisible space against Qwen3-0.6B."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
SHA256 = {
    "config.json": "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
    "model.safetensors": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
}
PROMPT = "The Capital of Greece is"
IDS = [785, 18374, 315, 24427, 374]
CASES = [
    (PROMPT + " ", IDS + [220], [16, 15, 15, 1635], "100 years"),
    (PROMPT, IDS, [45826, 13, 576, 6722], " Athens. The capital"),
]


def check_files(model):
    for name, expected in SHA256.items():
        with (model / name).open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        if digest != expected:
            raise SystemExit(f"{name} differs from Qwen/Qwen3-0.6B at {REVISION}")


def load_weights(path):
    import numpy as np

    weights = {}
    with path.open("rb") as file:
        size = int.from_bytes(file.read(8), "little")
        header = json.loads(file.read(size))
        for name, tensor in header.items():
            # This checkpoint ties the output head to the input embeddings.
            if name in ("__metadata__", "lm_head.weight"):
                continue
            start, end = tensor["data_offsets"]
            file.seek(8 + size + start)
            # BF16 stores the upper 16 bits of an IEEE float32.
            bits = np.frombuffer(file.read(end - start), "<u2").astype("<u4") << 16
            values = bits.view("<f4").reshape(tensor["shape"])
            weights[name] = values.astype(np.float64)
    return weights


def predict(ids, weights, config):
    """Compute one greedy choice from the full prefix, without a KV cache."""
    import numpy as np

    n = len(ids)
    heads = config["num_attention_heads"]
    kv_heads = config["num_key_value_heads"]
    width = config["head_dim"]
    embeddings = weights["model.embed_tokens.weight"]
    x = embeddings[ids]

    def norm(rows, scale):
        mean_square = np.mean(rows**2, axis=-1, keepdims=True)
        return rows / np.sqrt(mean_square + config["rms_norm_eps"]) * scale

    frequencies = config["rope_theta"] ** (-np.arange(0, width, 2) / width)
    angles = np.outer(np.arange(n), frequencies)[:, None, :]
    cos, sin = np.cos(angles), np.sin(angles)

    def rotate(rows):
        a, b = np.split(rows, 2, axis=-1)
        return np.concatenate((a * cos - b * sin, a * sin + b * cos), axis=-1)

    mask = np.triu(np.full((n, n), -np.inf), k=1)
    for layer in range(config["num_hidden_layers"]):
        def weight(name):
            return weights[f"model.layers.{layer}.{name}.weight"]

        y = norm(x, weight("input_layernorm"))
        q = (y @ weight("self_attn.q_proj").T).reshape(n, heads, width)
        k = (y @ weight("self_attn.k_proj").T).reshape(n, kv_heads, width)
        v = (y @ weight("self_attn.v_proj").T).reshape(n, kv_heads, width)
        q = rotate(norm(q, weight("self_attn.q_norm")))
        k = rotate(norm(k, weight("self_attn.k_norm")))
        k = np.repeat(k, heads // kv_heads, axis=1)
        v = np.repeat(v, heads // kv_heads, axis=1)

        scores = q.transpose(1, 0, 2) @ k.transpose(1, 2, 0) / np.sqrt(width) + mask
        mass = np.exp(scores - scores.max(axis=-1, keepdims=True))
        attention = mass / mass.sum(axis=-1, keepdims=True)
        context = attention @ v.transpose(1, 0, 2)
        x += context.transpose(1, 0, 2).reshape(n, -1) @ weight("self_attn.o_proj").T

        y = norm(x, weight("post_attention_layernorm"))
        gate = y @ weight("mlp.gate_proj").T
        silu = gate * np.exp(-np.logaddexp(0.0, -gate))
        x += (silu * (y @ weight("mlp.up_proj").T)) @ weight("mlp.down_proj").T

    logits = embeddings @ norm(x[-1], weights["model.norm.weight"])
    if not np.isfinite(logits).all():
        raise SystemExit(f"Non-finite NumPy logits for {ids}")
    return int(np.argmax(logits))


def check(label, actual, expected):
    if actual != expected:
        raise SystemExit(f"{label}: expected {expected!r}, got {actual!r}")


def main():
    # These short prefixes give OpenBLAS only a few rows per projection.
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
    import numpy as np
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--exe", type=Path, required=True)
    args = parser.parse_args()
    model = args.model
    check_files(model)
    config = json.loads((model / "config.json").read_bytes())
    tokenizer_file = model / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    tokens = Path(__file__).resolve().parents[2] / "sample" / "tokens.json"
    exe = args.exe.resolve()

    def run(*command):
        return json.loads(subprocess.check_output([exe, *command]))

    with tempfile.TemporaryDirectory() as temp:
        ids_file = Path(temp) / "ids.json"
        for prompt, ids, expected, text in CASES:
            print(f"Prompt {prompt!r}", flush=True)
            encoded = tokenizer.encode(prompt, add_special_tokens=False).ids
            check("Tokenizers encode", encoded, ids)
            check("Ekroe encode", run("encode", tokenizer_file, prompt), ids)
            ids_file.write_text(json.dumps(encoded), encoding="ascii")
            output = run(
                "generate", model / "model.safetensors", model / "config.json",
                ids_file, tokens,
            )
            check("Ekroe generate", output, expected)
            decoded = tokenizer.decode(output, skip_special_tokens=False)
            check("Tokenizers decode", decoded, text)
            check("Ekroe generate-text", run("generate-text", model, prompt, tokens), decoded)

    np.seterr(over="raise", divide="raise", invalid="raise")
    weights = load_weights(model / "model.safetensors")
    for prompt, ids, expected, text in CASES:
        generated = []
        for step, token in enumerate(expected, 1):
            choice = predict(ids + generated, weights, config)
            check(f"NumPy {prompt!r}, step {step}", choice, token)
            generated.append(choice)
        print(f"{prompt!r} -> {generated} -> {text!r}")
    print("All 8 greedy token IDs matched.")


if __name__ == "__main__":
    main()
