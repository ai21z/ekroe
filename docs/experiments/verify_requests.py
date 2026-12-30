"""Verify independent Qwen3 requests against NumPy, Tokenizers and fresh Ekroe processes.

Use Python 3.11+ with numpy==2.4.6 and tokenizers==0.22.2.
"""

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

from bench_requests import environment, probe
from verify_greece import CASES, check, check_files, load_weights, predict


def reference(model, exe):
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
    import numpy as np
    from tokenizers import Tokenizer

    np.seterr(over="raise", divide="raise", invalid="raise")
    config = json.loads((model / "config.json").read_bytes())
    path = model / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(path))
    weights = load_weights(model / "model.safetensors")
    for prompt, ids, expected, text in CASES:
        encoded = tokenizer.encode(prompt, add_special_tokens=False).ids
        check("Tokenizers encode", encoded, ids)
        output = subprocess.check_output([exe, "encode", path, prompt], env=environment(0), timeout=60)
        check("Ekroe encode", json.loads(output), encoded)
        # Recompute the full prefix, feeding back only NumPy's own predictions.
        choices = []
        for _ in expected:
            choices.append(predict(encoded + choices, weights, config))
        check("NumPy IDs", choices, expected)
        check("Tokenizers decode", tokenizer.decode(choices, skip_special_tokens=False), text)
        print(f"{prompt!r} -> {choices} -> {text!r}", flush=True)


def fresh(exe, model, tmp, env, request):
    options = {k: request[k] for k in ("count", "temperature", "top_p") if k in request}
    tokens = tmp / "tokens.json"
    tokens.write_text(json.dumps(options), encoding="ascii")
    draws = "".join(f"{r}\n" for r in request.get("randoms", [])).encode()
    if "prompt" in request:
        key = "text"
        command = [exe, "generate-text", model, request["prompt"], tokens]
    else:
        key = "ids"
        ids = tmp / "ids.json"
        ids.write_text(json.dumps(request["ids"]), encoding="ascii")
        command = [exe, "generate", model / "model.safetensors", model / "config.json", ids, tokens]
    reply = subprocess.check_output(command, input=draws, env=env, timeout=120)
    return {key: json.loads(reply)}


def check_session(exe, model, env, cases):
    requests, expected = zip(*cases)
    payload = "".join(json.dumps(req) + "\n" for req in requests).encode()
    proc = subprocess.run([exe, "run", model], input=payload, env=env, capture_output=True,
                          check=True, timeout=300)
    check("stderr", proc.stderr, b"")
    check("newline", proc.stdout[-1:], b"\n")
    replies = [json.loads(line) for line in proc.stdout.splitlines()]
    check("reply count", len(replies), len(requests))
    for i, (actual, wanted) in enumerate(zip(replies, expected), 1):
        check(f"request {i}", actual, wanted)
    return replies


def verify(exe, model, tmp, mode):
    env = environment(mode)
    settings = probe(exe, model, mode, tmp)
    (prompt, ids, output, text), (space, ids_space, output_space, text_space) = reversed(CASES)
    first = (dict(prompt=prompt, count=4), {"text": text})
    other = (dict(prompt=space, count=4), {"text": text_space})
    first_ids = (dict(ids=ids, count=4), {"ids": output})
    other_ids = (dict(ids=ids_space, count=4), {"ids": output_space})
    for request, wanted in (first, other, first_ids, other_ids):
        check("Fresh process", fresh(exe, model, tmp, env, request), wanted)

    sample = dict(ids=ids, count=4, temperature=0.83, top_p=0.87, randoms=[0.12, 0.33, 0.92, 0.61])
    sampled = (sample, fresh(exe, model, tmp, env, sample))
    long = dict(ids=[125, 41, 756, 88] * 20 + [125], count=4)
    replies = check_session(exe, model, env, [
        first, other,
        ({"count": 4}, {"error": "supply exactly one of prompt or ids"}),
        first, first_ids, other_ids, sampled,
        (long, fresh(exe, model, tmp, env, long)),
        first,
        (dict(prompt=prompt, count=0), {"text": ""}),
        (dict(ids=ids, count=0), {"ids": []}),
        (dict(ids=[], count=1), {"error": "ids.json must contain at least one token"}),
        sampled, first,
    ])
    # " Athens." fits. Adding " The" exceeds the limit partway through generation.
    limited = check_session(exe, model, dict(env, EKROE_MAX_DECODE_BYTES="10"), [
        (first[0], {"error": "decoded text exceeds 10 bytes"}),
        other, first_ids,
    ])
    print(f"Mode {mode}: {len(replies)} replies and {len(limited)} decoder checks matched. "
          f"Separate bench probe: threads={settings['threads']}, "
          f"packed_bf16={settings['packed_bf16']}.", flush=True)
    return replies, limited


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--exe", type=Path, required=True)
    args = parser.parse_args()
    exe, model = args.exe.resolve(), args.model.resolve()
    check_files(model)
    reference(model, exe)
    with tempfile.TemporaryDirectory() as temp:
        off = verify(exe, model, Path(temp), 0)
        on = verify(exe, model, Path(temp), 1)
    check("Requested packing modes", on, off)
    print("All 8 NumPy choices matched. Both request sequences passed.")


if __name__ == "__main__":
    main()
