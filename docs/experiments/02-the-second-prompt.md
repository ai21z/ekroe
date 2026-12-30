# 02 - The second prompt

*What happens after Enter?*

In [The invisible space](01-the-invisible-space.md), I deleted one
space and tried again. For that one-character edit, Ekroe loaded the
same 1.5 GB of Qwen3-0.6B weights a second time.

What if I left the process open?

With [`ekroe run`](../configuration.md#successive-requests), I can send
one prompt per line. The [engine](../architecture.md#independent-requests)
keeps the weights, tokenizer and any packed matrices. Each prompt starts
at position zero with an empty key-value (KV) cache. Even if I send the
same question twice, Ekroe processes the whole prompt twice.

[Replay the results](#replay-the-results) without downloading the model,
or [try three prompts](#reproduce-it) with Qwen3-0.6B.

## How long did eight replies take?

I used `ekroe run` for both tests. For `restart`, I closed the process
after each reply and started another for the next request. For
`resident`, one process answered all eight requests in order. I used
four threads on a Ryzen 9 9900X and tried both settings for BF16 packing.

For eight 32-token replies on Windows, packing added about two seconds
when I restarted each time. With one process, the same setting saved
about 1.3 seconds.

| System | Tokens per reply | Packing | Restart each time | Keep open | Time saved |
| --- | ---: | --- | ---: | ---: | ---: |
| Windows | 32 | Off | 10.05 s | 6.75 s | 32.8% |
| Windows | 32 | On | 12.05 s | 5.47 s | 54.6% |
| Windows | 128 | Off | 28.74 s | 25.57 s | 11.0% |
| Windows | 128 | On | 26.08 s | 19.38 s | 25.7% |
| Linux (WSL2) | 32 | Off | 11.82 s | 9.29 s | 21.4% |
| Linux (WSL2) | 32 | On | 12.89 s | 5.76 s | 55.3% |
| Linux (WSL2) | 128 | Off | 37.67 s | 35.03 s | 7.0% |
| Linux (WSL2) | 128 | On | 25.82 s | 20.02 s | 22.5% |

Each time is the median of eight sessions. I used the unrounded medians
to calculate the percentage saved by keeping the process open. The clock
started before the first launch and stopped when the eighth complete JSON
reply arrived. That includes process startup, loading the tokenizer and
weights, prompt processing, generation and all earlier process exits. I
recorded the final shutdown separately.

Both approaches load the model for the first reply. In the
[eight saved rounds](02-results.json), the open process reached the
**second reply** sooner in all 64 pairs. I paired sessions by round,
system, reply length and packing setting. Restarting can still win an
individual round. Compare the totals for the number of replies you need.

## When did packing pay off?

[BF16 packing](../architecture.md#cpu-execution) rearranges eligible
weights into small tiles the CPU can read efficiently. Ekroe builds the
tiles on the first prompt and keeps the original weights too. Restarting
means doing that work again.

To see when the faster decoding covered that cost, I kept the process
open and changed only the packing setting. For each round I subtracted
the packed time from the unpacked time at the same reply. Positive
numbers mean packing saved time.

| 32 tokens per reply | Through reply 1 | Through reply 2 | Through reply 3 |
| --- | ---: | ---: | ---: |
| Windows | -217.2 ms | -6.2 ms | +210.5 ms |
| Linux (WSL2) | -260.7 ms | +278.2 ms | +830.6 ms |

These are medians of paired differences. In the saved Windows runs,
packing was ahead in three of eight rounds at reply two and all eight
at reply three. On WSL2 it was ahead in all eight at reply two. With
128 tokens per reply, packing was already ahead on the first reply in
every round on both systems.

I also tried single requests for 48, 64, 80 and 96 new tokens. At 64
tokens, packing won once in eight tries on Windows and all eight on
WSL2. At 80 and 96 tokens, packing won all eight on each system.
The point where packing pays off can shift even on the same machine.
When you repeat the test, check how often packing wins as well as the
median time saved.

The packed weights stay in RAM between requests. For the 32-token
resident sessions, median peak working set on Windows rose from 1,473
to 2,346 MiB with packing. On WSL2, median `ru_maxrss` rose from 1,475
to 2,344 MiB. Linux reports live `VmRSS` separately. It sometimes
exceeded `ru_maxrss` by about 1 MiB in these runs.

## What I measured

- Windows 11 and Ubuntu under WSL2 ran on the same AMD Ryzen 9 9900X
  with 128 GiB of RAM. The Linux binary and checkpoint were on the
  Linux filesystem. I warmed the file caches before measuring.
- The main tests used prompt IDs `[125, 41, 756, 88]` and greedy
  decoding. The Greece prompts below check correctness. A 32-token
  reply takes one prediction from the prompt and 31 more from
  incremental steps. The earlier
  [decode benchmark](../benchmarks.md#four-thread-comparison-with-llamacpp)
  timed 32 incremental steps and excluded loading and prompt processing.
- I excluded six warm-up sessions per system. I rotated the order of
  the four main configurations. Over eight rounds, each ran first twice,
  second twice, third twice and last twice for each reply length.
- Separate `bench` checks before and after each series confirmed four
  threads and the requested packing settings. `run` doesn't report
  these settings per reply.
- I checked all 960 measured replies per system against a fresh,
  unpacked `generate` output for the same prompt or a prefix of that
  output. The [raw results](02-results.json) also include separate
  `generate` timings with file inputs.

I also varied the input. I sent prompts of 4, 16, 64 and 4 tokens, asking
for eight new tokens each time. The fourth prompt repeated the first.
With packing on, the median time for those four replies fell from 4.62 s
to 1.82 s on Windows and from 5.00 s to 2.09 s on WSL2 when I kept the
process open.

## Replay the results

From the repository root, use Python 3.11 or newer. Replay needs only
the standard library and the files in this checkout.

**Windows PowerShell**

```powershell
python -B docs/experiments/bench_requests.py --summary docs/experiments/02-results.json
```

**Linux**

```sh
python3 -B docs/experiments/bench_requests.py --summary docs/experiments/02-results.json
```

Look for `32 resident 1` under Windows. The last number in brackets,
`5467.3`, is the median time in milliseconds through reply eight.
The range after the brackets covers all eight sessions, from 5,409.6
to 5,596.6 ms. Mode `0` means packing off and `1` requests packing.
Under paired savings, compare `('resident', 0)` with `('resident', 1)`.
The third pair, `(210.5, 8)`, means a median saving of 210.5 ms through
reply three and eight wins for packing.

The [original script](bench_requests_original.py) matches the
`script_sha256` in both records. The [current script](bench_requests.py)
checks the run order and timings. It reconstructs the expected JSON
replies from the saved reference IDs and checks their hashes against
the recorded output hashes.

## Reproduce it

I measured [`4315f2a`](https://github.com/ai21z/ekroe/commit/4315f2a0a153094c2afaa95dc5561acf2a395e0f).
For the same Rust source with the scripts and results, use
[`43d171d`](https://github.com/ai21z/ekroe/commit/43d171d33d6e303ce25934208cd80918d98a54ec).
The development build still printed `ekroe 0.1.0`. The published
v0.1.0 binary predates `run`.

Download `config.json`, `model.safetensors` and `tokenizer.json` from
[Qwen3-0.6B at revision `c1899de`](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)
into one directory outside the repository. The verification and benchmark
scripts check all three file hashes. Run the commands from the repository
root with Rust 1.101.0. Adjust the model path and keep using the same shell.

### Try three prompts

**Windows PowerShell**

```powershell
cargo build --release --locked
$model = 'C:\models\Qwen3-0.6B'
$ekroe = '.\target\release\ekroe.exe'
& $ekroe run "$model"
```

**Linux**

```sh
cargo build --release --locked
model="$HOME/models/Qwen3-0.6B"
ekroe=./target/release/ekroe
"$ekroe" run "$model"
```

Paste these lines into the running process. The second prompt has one
space before the closing quote.

```jsonl
{"prompt":"The Capital of Greece is","count":4}
{"prompt":"The Capital of Greece is ","count":4}
{"prompt":"The Capital of Greece is","count":4}
```

`run` replies once per line. The first and third replies should match.

```jsonl
{"text":" Athens. The capital"}
{"text":"100 years"}
{"text":" Athens. The capital"}
```

To exit, press Ctrl+Z then Enter on Windows, or Ctrl+D on Linux.

### Verify request isolation

Use the [build and paths above](#reproduce-it) and activate a Python
3.11+ virtual environment for this optional check. The NumPy weights
alone need about 4.4 GiB of RAM.

**Windows PowerShell**

```powershell
python -m pip install numpy==2.4.6 tokenizers==0.22.2
python -B docs/experiments/verify_requests.py --exe "$ekroe" --model "$model"
```

**Linux**

```sh
python3 -m pip install numpy==2.4.6 tokenizers==0.22.2
python3 -B docs/experiments/verify_requests.py --exe "$ekroe" --model "$model"
```

The [verifier](verify_requests.py) uses Hugging Face Tokenizers for the
Greece prompts. NumPy recomputes each full prefix in float64 using its own
previous choices. The sampled and longer requests use fresh Ekroe
processes as the reference. A successful run ends with
`All 8 NumPy choices matched. Both request sequences passed.`

### Time your own requests

Use the same model and executable paths. The script sets
`EKROE_THREADS=4` and runs both values of `EKROE_PACK_BF16` itself.
It needs four available CPU threads. Choose a new output file for
each run and run one benchmark at a time.

Four rounds give one complete rotation of the main configurations.
Use `--rounds 8` to match the saved runs. Those eight rounds took about
32 minutes on Windows and 37 minutes on WSL2, excluding setup and final
checks. The script prints a summary when it finishes.

**Windows PowerShell**

```powershell
$out = Join-Path $HOME 'ekroe-02-windows.json'
python -B docs/experiments/bench_requests.py --exe "$ekroe" --model "$model" --rounds 4 --output "$out"
```

**Linux**

```sh
out="$HOME/ekroe-02-linux.json"
python3 -B docs/experiments/bench_requests.py --exe "$ekroe" --model "$model" --rounds 4 --output "$out"
```

Check for `Mode 0 off, mode 1 on`. Packing requires AVX-512F and
AVX-512DQ. If you see `FALLBACK`, both modes ran unpacked. You can
still compare restarting with keeping the process open.
