"""Time independent Qwen3 requests on Windows or Linux with Python 3.11+.

Run with --exe PATH --model DIR --output FILE. Use --summary FILE to replay
the statistics without a checkpoint. Times include process startup and end
at the complete JSON reply. Each row represents one session, in run order.
bench_requests_original.py recorded the two runs in 02-results.json.
"""

import argparse
import ctypes
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from verify_greece import REVISION, SHA256, check_files

PROMPT = [125, 41, 756, 88]
MIXED = [PROMPT, [785, 18374, 315, 24427, 374, 220, 16, 15] * 2, PROMPT * 16, PROMPT]
REFERENCE_COUNTS = (128, 8, 8)
# Each condition occupies each position once and follows every other condition once.
ORDER = [(0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1)]
ARMS = [("restart", 0), ("restart", 1), ("resident", 0), ("resident", 1)]


def environment(mode):
    env = {k: v for k, v in os.environ.items() if not k.startswith("EKROE_")}
    return dict(env, EKROE_THREADS="4", EKROE_PACK_BF16=str(mode))


def probe(exe, model, mode, directory):
    """Check execution settings separately. The run protocol has no telemetry."""
    path = directory / "probe.json"
    path.write_text(json.dumps(PROMPT), encoding="ascii")
    cmd = [exe, "bench", model / "model.safetensors", model / "config.json", path, "32"]
    report = json.loads(subprocess.check_output(cmd, env=environment(mode), timeout=300))
    if not mode and report["packed_bf16"]:
        raise ValueError(f"Unexpected execution settings: {report}")
    if mode and not report["packed_bf16"]:
        print("Packing unavailable. Mode 1 is an unpacked fallback.", file=sys.stderr)
    return report


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def metadata(exe):
    def version(*cmd):
        try:
            return subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    else:
        cpu = next((s.split(":")[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                    if s.startswith("model name")), platform.machine())
    return {
        "os": platform.platform(), "cpu": cpu, "logical_cpus": os.cpu_count(),
        "python": platform.python_version(), "rustc": version("rustc", "-Vv"),
        "checkout": version("git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"),
        "ekroe": version(exe, "--version"), "binary_sha256": digest(exe),
        "script_sha256": digest(Path(__file__)), "revision": REVISION, "files": SHA256,
        "threads_requested": 4, "prompt": PROMPT, "mixed_prompts": MIXED,
    }


if sys.platform == "win32":
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD),
                    ("peak", ctypes.c_size_t), ("rss", ctypes.c_size_t),
                    ("other", ctypes.c_size_t * 6)]

    get_memory = ctypes.WinDLL("psapi").GetProcessMemoryInfo
    get_memory.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]

    def memory(process):
        info = Counters()
        info.size = ctypes.sizeof(info)
        if not get_memory(int(process._handle), ctypes.byref(info), info.size):
            raise ctypes.WinError()
        return info.rss // 1024, info.peak // 1024

    def cpu_times():
        idle, kernel, user = (ctypes.c_ulonglong() for _ in range(3))
        if not ctypes.windll.kernel32.GetSystemTimes(
            ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
        ):
            raise ctypes.WinError()
        return idle.value, kernel.value + user.value
else:
    def memory(process):
        lines = Path(f"/proc/{process.pid}/status").read_text().splitlines()
        values = {s.split(":")[0]: int(s.split()[1]) for s in lines if s.startswith(("VmRSS:", "VmHWM:"))}
        return values["VmRSS"], values["VmHWM"]

    def cpu_times():
        ticks = list(map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:]))
        return sum(ticks[3:5]), sum(ticks[:8])


def finish(process):
    process.stdin.close()
    extra = process.stdout.read()
    if sys.platform == "win32":
        process.wait()
        peak = memory(process)[1]
    else:
        # Collect this child's own maximum RSS before Popen reaps it.
        _, status, usage = os.wait4(process.pid, 0)
        process.returncode = os.waitstatus_to_exitcode(status)
        peak = usage.ru_maxrss
    if process.returncode or extra:
        raise RuntimeError(f"exit {process.returncode}, extra stdout {extra[:160]!r}")
    return peak


def session(cmd, mode, requests, resident):
    """Return millisecond timings and KiB memory samples. Prepare inputs before timing."""
    env = environment(mode)
    wall, latency, exits, rss, peaks, lines = [], [], [], [], [], []
    proc = None
    clock = time.perf_counter_ns

    def timeout():
        if proc is not None:
            proc.kill()

    watchdog = threading.Timer(600, timeout)
    watchdog.start()
    try:
        idle, total = cpu_times()
        start = clock()
        for i, request in enumerate(requests):
            begin = clock() if i else start
            if not resident or not i:
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
            if request:
                proc.stdin.write(request)
                proc.stdin.flush()
            line = proc.stdout.readline()
            reply = clock()
            if not line.endswith(b"\n"):
                raise RuntimeError(f"Incomplete reply {line[:160]!r}")
            lines.append(line)
            wall.append(round((reply - start) / 1e6, 3))
            latency.append(round((reply - begin) / 1e6, 3))
            if request:
                rss.append(memory(proc)[0])
            if not resident or i == len(requests) - 1:
                peaks.append(finish(proc))
                exits.append(round((clock() - start) / 1e6, 3))
                proc.stdout.close()
        idle2, total2 = cpu_times()
    finally:
        watchdog.cancel()
        if proc is not None and proc.returncode is None:
            proc.kill()
            proc.wait()
    busy = 100 * (1 - (idle2 - idle) / max(1, total2 - total))
    return dict(wall_ms=wall, latency_ms=latency, exit_ms=exits, rss_kib=rss,
                peak_kib=peaks, busy_pct=round(busy, 2)), lines


def schedule(rounds):
    for arm, mode in ARMS + [("generate", 0), ("generate", 1)]:
        yield 0, arm, mode, 32, [PROMPT]
    for i in range(rounds):
        lengths = (32, 128) if i % 2 == 0 else (128, 32)
        for count in lengths:
            order = ORDER[(i + (2 if count == 128 else 0)) % 4]
            for a in order:
                yield i + 1, *ARMS[a], count, [PROMPT] * 8
            # One-shot CLI comparison kept outside the four primary conditions.
            for mode in ((0, 1) if (i + (count == 128)) % 2 else (1, 0)):
                yield i + 1, "generate", mode, count, [PROMPT] * 8
        for j in ORDER[i % 4]:
            for mode in ((0, 1) if (i + j) % 2 else (1, 0)):
                yield i + 1, "single", mode, 48 + 16 * j, [PROMPT]
        for a in ORDER[i % 4]:
            yield i + 1, *ARMS[a], 8, MIXED


def check_probes(reports):
    if len(reports) != 2 or any(report["threads"] != 4 for report in reports):
        raise ValueError("Both probes must use four threads")
    if reports[0]["packed_bf16"] is not False or type(reports[1]["packed_bf16"]) is not bool:
        raise ValueError("Unexpected packing settings")
    return reports[1]["packed_bf16"]


def check_reference(reference):
    if not isinstance(reference, list) or len(reference) != len(REFERENCE_COUNTS):
        raise ValueError("Expected three reference outputs")
    for ids, count in zip(reference, REFERENCE_COUNTS):
        if not isinstance(ids, list) or len(ids) != count or any(type(x) is not int or x < 0 for x in ids):
            raise ValueError("Invalid reference IDs")


def expected_lines(arm, prompts, count, reference):
    # Reconstruct the compact JSON lines hashed by the original benchmark.
    for prompt in prompts:
        ids = reference[MIXED.index(prompt)][:count]
        reply = ids if arm == "generate" else {"ids": ids}
        yield json.dumps(reply, separators=(",", ":")).encode() + b"\n"


def benchmark(exe, model, rounds, tmp, output):
    if output.exists():
        raise FileExistsError(output)
    check_files(model)
    header = metadata(exe)
    header["rounds"] = rounds
    before = [probe(exe, model, m, tmp) for m in (0, 1)]
    packed = check_probes(before)
    header["before"] = before
    files = [model / "model.safetensors", model / "config.json", tmp / "ids.json"]
    tokens = tmp / "tokens.json"

    def generate_command(ids, count):
        files[-1].write_text(json.dumps(ids), encoding="ascii")
        tokens.write_text(json.dumps({"count": count}), encoding="ascii")
        return [exe, "generate", *files, tokens]

    # One fresh unpacked baseline per prompt. Shorter greedy outputs must be prefixes.
    reference = []
    for ids, count in zip(MIXED[:3], REFERENCE_COUNTS, strict=True):
        cmd = generate_command(ids, count)
        reference.append(json.loads(subprocess.check_output(cmd, env=environment(0), timeout=300)))
    check_reference(reference)
    header["reference_ids"] = reference
    with output.open("x", encoding="utf-8", newline="\n") as out:
        out.write(json.dumps(header, indent=2).removesuffix("\n}") + ',\n  "sessions": [\n')
        try:
            for index, (r, arm, mode, count, prompts) in enumerate(schedule(rounds)):
                cmd = [exe, "run", model]
                requests = [json.dumps({"ids": ids, "count": count}).encode() + b"\n" for ids in prompts]
                if arm == "generate":
                    cmd = generate_command(PROMPT, count)
                    requests = [None] * len(prompts)
                row = dict(round=r, arm=arm, mode=mode, count=count,
                           utc=datetime.now(timezone.utc).isoformat(timespec="milliseconds"))
                stats, lines = session(cmd, mode, requests, arm == "resident")
                row.update(stats, stdout_sha256=hashlib.sha256(b"".join(lines)).hexdigest())
                out.write((",\n" if index else "") + "    " + json.dumps(row, separators=(",", ":")))
                out.flush()
                expected = expected_lines(arm, prompts, count, reference)
                for j, (line, wanted) in enumerate(zip(lines, expected, strict=True), 1):
                    if line != wanted:
                        raise ValueError(f"Reply {j} differs from fresh generate: {line[:160]!r}")
                print(f"{r}/{rounds} {arm} mode={mode} {count} IDs: {row['wall_ms'][-1]:.1f} ms",
                      flush=True)
            after = [probe(exe, model, m, tmp) for m in (1, 0)][::-1]
            if check_probes(after) != packed:
                raise ValueError("Packing changed during measurement")
            check_files(model)
            if digest(exe) != header["binary_sha256"] or digest(Path(__file__)) != header["script_sha256"]:
                raise ValueError("Binary or benchmark script changed during measurement")
        except BaseException as error:
            out.write('\n  ],\n  "failed": ' + json.dumps(repr(error)) + '\n}\n')
            raise
        out.write('\n  ],\n  "after": ' + json.dumps(after) + '\n}\n')


def check_timings(row):
    wall, latency, exits = row["wall_ms"], row["latency_ms"], row["exit_ms"]
    if any(type(t) not in (int, float) or not math.isfinite(t) or t <= 0 for t in wall + latency + exits):
        raise ValueError("Expected finite positive times")
    if wall[0] != latency[0] or exits[-1] < wall[-1]:
        raise ValueError("Inconsistent first reply or final exit")
    for i in range(1, len(wall)):
        previous = wall[i - 1] if row["arm"] == "resident" else exits[i - 1]
        # Each timestamp was rounded independently to the nearest microsecond.
        if previous < wall[i - 1] or wall[i] <= previous or latency[i] > wall[i] - previous + 0.002:
            raise ValueError("Inconsistent reply or process exit times")


def summary(data):
    median = statistics.median
    rounds = data["rounds"]
    if type(rounds) is not int or rounds <= 0 or rounds % 4 or "failed" in data or "after" not in data:
        raise ValueError("Incomplete benchmark")
    if data.get("revision") != REVISION or data.get("files") != SHA256:
        raise ValueError("Unexpected Qwen3 checkpoint")
    if data["prompt"] != PROMPT or data["mixed_prompts"] != MIXED or data["threads_requested"] != 4:
        raise ValueError("Unexpected prompts or thread count")
    reference = data.get("reference_ids")
    check_reference(reference)
    packed = check_probes(data["before"])
    if check_probes(data["after"]) != packed:
        raise ValueError("Packing changed during measurement")
    groups = {}
    for row, plan in zip(data["sessions"], schedule(rounds), strict=True):
        r, arm, mode, count, prompts = plan
        if (row["round"], row["arm"], row["mode"], row["count"]) != (r, arm, mode, count):
            raise ValueError("Unexpected session order")
        processes = 1 if arm == "resident" else len(prompts)
        if ("failed" in row or len(row["wall_ms"]) != len(prompts)
                or len(row["latency_ms"]) != len(prompts) or len(row["exit_ms"]) != processes
                or len(row["peak_kib"]) != processes
                or len(row["rss_kib"]) != (0 if arm == "generate" else len(prompts))):
            raise ValueError("Incomplete session")
        check_timings(row)
        expected = b"".join(expected_lines(arm, prompts, count, reference))
        if row.get("stdout_sha256") != hashlib.sha256(expected).hexdigest():
            raise ValueError(f"Output hash mismatch in round {r}, {arm}, mode {mode}, {count} IDs")
        if r:
            groups.setdefault((count, arm, mode), []).append(row)
    print(f"\n{data['os']}, {rounds} rounds. Mode 0 off, mode 1 {'on' if packed else 'FALLBACK'}")
    if data["os"].startswith("Linux"):
        print("Linux uses wait4 (ru_maxrss) and /proc/<pid>/status (VmRSS). "
              "Live RSS can slightly exceed ru_maxrss.")
        memory_columns = "ru_maxrss and last live VmRSS"
    else:
        memory_columns = "peak and last live Windows working set"
    print(f"Cumulative ms by reply, last range, typical later reply (ms), {memory_columns} (MiB)")
    for (count, arm, mode), rows in sorted(groups.items()):
        times = [median(column) for column in zip(*(s["wall_ms"] for s in rows))]
        last = [s["wall_ms"][-1] for s in rows]
        peak = median(max(s["peak_kib"]) for s in rows) / 1024
        rss = median(s["rss_kib"][-1] for s in rows) / 1024 if arm != "generate" else None
        later = median(median(s["latency_ms"][1:]) for s in rows) if len(times) > 1 else None
        print(count, arm, mode, [round(x, 1) for x in times],
              f"{min(last):.1f}..{max(last):.1f}", round(later, 1) if later else "-",
              round(peak, 1), round(rss, 1) if rss else "-")

    print("Paired savings by reply in ms (median, wins), positive favors the second condition")
    for count in sorted({key[0] for key in groups}):
        pairs = [] if count not in (8, 32, 128) else [
            (("restart", m), ("resident", m)) for m in (0, 1)
        ]
        if packed:
            pairs += [((arm, 0), (arm, 1)) for n, arm, m in sorted(groups) if n == count and m == 0]
        for a, b in pairs:
            diffs = [[x - y for x, y in zip(left["wall_ms"], right["wall_ms"])]
                     for left, right in zip(groups[count, *a], groups[count, *b])]
            print(count, a, b, [(round(median(d), 1), sum(t > 0 for t in d)) for d in zip(*diffs)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--rounds", type=int, default=8, help="positive multiple of four")
    parser.add_argument("--output", type=Path, help="new JSON file, round zero is warm-up")
    parser.add_argument("--summary", type=Path, help="summarize an existing run or list of runs")
    args = parser.parse_args()
    if args.summary:
        try:
            data = json.loads(args.summary.read_bytes())
            runs = data if isinstance(data, list) else [data]
            if not runs or not all(isinstance(run, dict) for run in runs):
                raise ValueError("Expected one or more benchmark runs")
            for run in runs:
                summary(run)
        except (OSError, KeyError, TypeError, ValueError) as error:
            parser.error(f"{args.summary}: {error}")
        return
    if not (args.model and args.exe and args.output):
        parser.error("provide --model, --exe and --output, or use --summary")
    if args.rounds <= 0 or args.rounds % 4:
        parser.error("--rounds must be a positive multiple of four")
    if sys.platform not in ("win32", "linux"):
        parser.error("measurement requires Windows or Linux")
    with tempfile.TemporaryDirectory() as temp:
        benchmark(args.exe.resolve(), args.model.resolve(), args.rounds, Path(temp), args.output)
    summary(json.loads(args.output.read_bytes()))


if __name__ == "__main__":
    main()
