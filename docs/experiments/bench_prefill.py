import argparse
import ctypes
import hashlib
import json
import math
import os
import platform
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from bench_requests import digest, environment, memory
from verify_greece import REVISION, check_files


def measure(command, env):
    with subprocess.Popen(command, env=env, stdout=subprocess.PIPE) as proc:
        output = proc.stdout.read()
        if sys.platform == "win32":
            proc.wait()
            times = (ctypes.c_ulonglong * 4)()
            if not ctypes.windll.kernel32.GetProcessTimes(
                ctypes.c_void_p(int(proc._handle)), *(ctypes.byref(times, i * 8) for i in range(4))
            ):
                raise ctypes.WinError()
            cpu_ms = (times[2] + times[3]) / 10_000
            peak = memory(proc)[1]
        else:
            _, status, usage = os.wait4(proc.pid, 0)
            proc.returncode = os.waitstatus_to_exitcode(status)
            cpu_ms = (usage.ru_utime + usage.ru_stime) * 1000
            peak = usage.ru_maxrss
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, command)
    report = json.loads(output)
    rate = 1000 * report["prompt_tokens"] / report["median_prefill_ms"]
    return dict(report, prefill_tokens_per_second=rate, process_cpu_ms=cpu_ms, peak_kib=peak)


def verify(exe, files, tokens, env):
    scores = json.loads(subprocess.check_output([exe, "logits", *files], env=env))
    if len(scores) != 151936 or not all(map(math.isfinite, scores)):
        raise ValueError("Invalid Qwen3 logits")
    ids = json.loads(subprocess.check_output([exe, "generate", *files, tokens], env=env))
    if len(ids) != 33 or ids[0] != max(range(len(scores)), key=scores.__getitem__):
        raise ValueError("Greedy generation disagrees with prompt logits")
    return dict(logits_sha256=hashlib.sha256(struct.pack("<151936f", *scores)).hexdigest(), ids=ids)


def main():
    parser = argparse.ArgumentParser(description="Measure Qwen3-0.6B prefill and decode.")
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new JSON Lines file")
    args = parser.parse_args()
    if sys.platform not in ("win32", "linux"):
        parser.error("measurement requires Windows or Linux")
    exe, model = args.exe.resolve(), args.model.resolve()
    check_files(model)
    prompt = json.loads(Path(__file__).with_name("prefill-ids.json").read_bytes())
    prompt_hash = hashlib.sha256(json.dumps(prompt).encode()).hexdigest()
    if prompt_hash != "bf2460ba1a5c9cb6fafb47ea76533dd084ef68091a9c38f00def1817f89cbc91":
        raise ValueError("The benchmark prompt has changed")
    metadata = dict(os=platform.platform(), binary_sha256=digest(exe), revision=REVISION,
                    script_sha256=digest(Path(__file__)), prompt_sha256=prompt_hash, threads_requested=4)
    with tempfile.TemporaryDirectory() as temp, args.output.open("x", encoding="utf-8") as out:
        ids = Path(temp) / "ids.json"
        tokens = Path(temp) / "tokens.json"
        tokens.write_text('{"count":33}', encoding="ascii")
        files = [model / "model.safetensors", model / "config.json", ids]
        for index, n in enumerate((4, 32, 128, 512, 1024)):
            ids.write_text(json.dumps(prompt[:n]), encoding="ascii")
            reference = None
            for mode in ((0, 1) if index % 2 == 0 else (1, 0)):
                env = environment(mode)
                report = measure([exe, "bench", *files, "32"], env)
                if report["prompt_tokens"] != n or (not mode and report["packed_bf16"]):
                    raise ValueError(f"Unexpected benchmark settings: {report}")
                if report["threads"] != 4 or (mode and not report["packed_bf16"]):
                    print("Requested settings unavailable. Check threads and packed_bf16.", file=sys.stderr)
                result = verify(exe, files, tokens, env)
                if reference is not None and reference != result:
                    raise ValueError(f"Packing changed logits or generated IDs at {n} tokens")
                reference = result
                row = dict(metadata, packing_requested=bool(mode), **report, **result)
                print(json.dumps(row, allow_nan=False), file=out, flush=True)
                print(f"{n} tokens, threads={report['threads']}, packed={report['packed_bf16']}, "
                      f"prefill={report['median_prefill_ms']:.2f} ms", flush=True)


if __name__ == "__main__":
    main()
