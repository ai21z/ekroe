# CPU benchmarks

## Qwen3-0.6B on a Ryzen 9 9900X

With four threads and BF16 packing, the release CLI generated
**50.66 tokens/s** after processing the prompt. Compared with the
two-thread default, this setup used more RAM and took longer to process
the first prompt. It finished the longer request sooner.

| Mode | Median tokens/s | Six-run range | Load | First prompt |
| --- | ---: | ---: | ---: | ---: |
| Default, two threads | 32.77 | 31.44–33.70 | 335 ms | 91 ms |
| Packed, four threads | 50.66 | 49.02–51.82 | 326 ms | 536 ms |

For 32 tokens, the default finished slightly sooner (1.56 s versus
1.59 s). For 128 tokens, the packed four-thread run took 3.64 s and
the two-thread default took 4.32 s.
Each `generate` command ran once. Timing started at launch, included
model loading and ended when the process exited. Both modes produced
the same IDs at each length.

### Hardware and method

- AMD Ryzen 9 9900X, 12 cores and 24 logical processors, with AVX2,
  AVX-512F and AVX-512DQ. Two 64 GiB Micron DDR5 modules ran at 5600 MT/s.
- Windows 11 Pro, build 26300. Rust 1.101.0, x86-64 MSVC, standard release
  profile. No GPU or machine-specific compiler flags.
- [Qwen3-0.6B BF16](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)
  with prompt IDs `[125, 41, 756, 88]`. One sequence, greedy selection,
  32 incremental steps and an FP32 KV cache.

`bench` loads the checkpoint once, runs one warm-up and reports the
median of six timed trials. Before each trial, Ekroe resets the cache
and processes the prompt. The decode timer covers token selection and the
calculation of the next logits at each step. The first prompt includes
worker setup and any packing. The CLI reports file loading separately.

### Thread counts and unsuccessful experiments

With packing enabled, six threads had the highest median. Four threads
came within one token/s. Each thread count ran for six trials.

| Threads | Median tokens/s | Range |
| ---: | ---: | ---: |
| 1 | 42.15 | 40.79–42.45 |
| 2 | 45.83 | 45.18–46.36 |
| 3 | 51.83 | 51.21–52.49 |
| 4 | 52.73 | 51.91–53.69 |
| 6 | 53.39 | 49.88–54.21 |
| 8 | 53.05 | 52.01–53.93 |

An earlier AVX-512 version processed two rows at a time without packing.
It reached about 31 tokens/s on two threads. Adding threads to the original
layout gave inconsistent results. Packing weights into
[lossless tiles](architecture.md#cpu-execution) reduced the number of bytes
Ekroe had to read at each step.

### Four-thread comparison with llama.cpp

A separate benchmark ran the three configurations in all six possible
orders. Each had one warm-up and used the same prompt and step count.
Peak RAM is the highest working set Windows recorded for each process,
including model loading.

| Engine | Median tokens/s | Range | Peak RAM |
| --- | ---: | ---: | ---: |
| Ekroe, packing off | 35.86 | 28.41–38.86 | 1,453 MiB |
| Ekroe, packing on | 50.24 | 36.93–53.87 | 2,327 MiB |
| llama.cpp, BF16 GGUF | 35.72 | 34.75–38.96 | 1,325 MiB |

The comparison used [llama.cpp b13721](https://github.com/ggml-org/llama.cpp/releases/tag/b13721)
for Windows x64, the Zen 4 CPU backend, zero GPU layers, a 512-token
context, FP32 keys and values, and flash attention disabled. A small C++
driver used `llama_decode` and greedy argmax. The comparison checked all 310 active
tensors in the [BF16 GGUF](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/tree/50968a4468ef4233ed78cd7c3de230dd1d61a56b)
against the safetensors checkpoint. Qwen3 ties its output to the token
embeddings. All three configurations generated the same 32 IDs.
Ekroe's packed and unpacked logits also matched bit for bit at every step.

These runs used short contexts on one desktop CPU with other programs
running. Results varied with system load. Packed Ekroe's median was
49.78 tokens/s when alternating runs with the previous two-thread build.
Repeating the PowerShell example below gave 39.18 tokens/s with packing
off and 48.61 with packing on.

## Run it on another machine

Build from the repository root with `cargo build --release --locked`.
Download `config.json` and `model.safetensors` from the pinned Qwen3
checkpoint above into one directory outside the repository. In the example
for your shell, change the model path to that directory. The first run
uses four threads without packing. The second requests packing at the
same thread count.

**PowerShell**

```powershell
$model = 'C:\models\Qwen3-0.6B'
$ids = New-TemporaryFile
'[125, 41, 756, 88]' | Set-Content -LiteralPath $ids.FullName -Encoding ascii
$env:EKROE_THREADS = '4'
foreach ($mode in '0', '1') {
    $env:EKROE_PACK_BF16 = $mode
    ./target/release/ekroe.exe bench "$model/model.safetensors" "$model/config.json" $ids.FullName 32
}
Remove-Item -LiteralPath $ids.FullName
Remove-Item Env:EKROE_THREADS, Env:EKROE_PACK_BF16
```

**Linux or macOS**

```sh
model="$HOME/models/Qwen3-0.6B"
ids=$(mktemp)
printf '%s\n' '[125, 41, 756, 88]' > "$ids"
for mode in 0 1; do
  EKROE_THREADS=4 EKROE_PACK_BF16=$mode ./target/release/ekroe bench \
    "$model/model.safetensors" "$model/config.json" "$ids" 32
done
rm "$ids"
```

Check `packed_bf16` and `threads` in the JSON to see what Ekroe used.
Packing requires x86-64 with AVX-512F and AVX-512DQ. If both runs report
`false`, you can still compare thread counts on the regular path.

Try 1, 2, 3, 4, 6 and 8 threads. Keep the prompt and model fixed and
repeat the comparison in reverse order. Record all six rates for each
run along with the CPU, RAM, OS and output of `rustc -Vv`.

To check the CLI without downloading weights, use the bundled sample.
It's too small to trigger packing.

```sh
cargo run --release -- bench sample/llama/model.safetensors sample/llama/config.json sample/llama/ids.json 4
```

## Measure prefill

Prefill is the time Ekroe spends reading the prompt IDs and computing
scores for the first prediction. `bench` reports the first pass separately
in `first_prompt_ms`. The six warm passes reuse the weights and start with
an empty KV cache. They exclude loading, tokenization, cleanup of the
previous cache and decoding. See [Benchmark settings](configuration.md#benchmark-settings)
for the JSON fields.

To compare prompt lengths, build with `cargo build --release --locked`.
Use Python 3.11 or later and the [pinned Qwen3 checkpoint](#hardware-and-method)
with `config.json`, `model.safetensors` and `tokenizer.json`. Set the model
path for your machine and choose a new output file.

**PowerShell**

```powershell
$model = 'C:\models\Qwen3-0.6B'
python -B docs/experiments/bench_prefill.py --exe ./target/release/ekroe.exe --model "$model" --output "$HOME/prefill.jsonl"
```

**Linux**

```sh
model="$HOME/models/Qwen3-0.6B"
python3 -B docs/experiments/bench_prefill.py --exe ./target/release/ekroe --model "$model" --output "$HOME/prefill.jsonl"
```

The [script](experiments/bench_prefill.py) checks the model files before
timing, so the OS may have cached them. It takes the first 4, 32, 128,
512 and 1,024 IDs from a [fixed prompt](experiments/prefill-ids.json)
based on Ekroe's architecture guide. Each length runs in two fresh
processes with four threads requested and 32 greedy decode steps.
The script alternates which packing setting runs first at each length.

Each of the ten JSON lines records one `bench` process. Check `threads`
and `packed_bf16` before comparing results. On supported CPUs the packing
switch also changes how workers wait for jobs.

- `prefill_tokens_per_second` is `1000 * prompt_tokens / median_prefill_ms`.
- `process_cpu_ms` sums CPU time across threads for the whole process,
  including loading, warm-up and all six trials. `peak_kib` is the peak
  working set on Windows or maximum resident set size on Linux.
- Separate `logits` and `generate` runs check that both settings agree on
  all 151,936 prompt scores and 33 greedy IDs. The first ID comes from
  prefill and the next 32 cover the incremental steps.

## Earlier results before AVX-512 packing

On pretrained [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca),
decoding speed rose from 22.59 to 42.75 tokens per second. At those
rates, generating 100 more tokens after the prompt would take about
4.43 seconds on the baseline build and 2.34 seconds on the faster build.

| Build | Threads | Median tokens/s | Range across runs | Peak RAM |
| --- | ---: | ---: | ---: | ---: |
| Baseline (`d965efb`), expanded weights | 1 | 22.59 | 22.31 to 22.70 | 4,306 MiB |
| Compact BF16 with AVX2 | 1 | 37.01 | 36.24 to 37.20 | 1,453 MiB |
| Compact BF16 with AVX2 and a worker | 2 | 42.75 | 41.74 to 43.26 | 1,453 MiB |

Compact storage and AVX2 together improved single-thread throughput by
64%. Splitting large projections across two threads added another 16%
over that result. The combined improvement was 89% over the baseline.

### Earlier test setup

An external harness ran release builds on Windows with Rust 1.101.0 and
an AMD Ryzen 9 9900X. The middle row uses an intermediate build with the
worker disabled. The final build selects AVX2 automatically on this CPU.

Each build loaded the same checkpoint and ran one warm-up. Six timed
trials covered all six orders of the three builds. Each trial started
with token IDs `[125, 41, 756, 88]` and timed 32 greedy decoding steps
including token selection. The timer excluded loading and prompt processing.
Peak RAM is the process peak working set, including loading.

All 151,936 logits matched the baseline bit for bit after the prompt and
at each of the 32 steps in the verification run. Every timed trial produced
the same token IDs.

The synthetic GPT-2 small model uses `F32` weights. Across 12 paired
64-step trials, medians were 101.09 and 102.27 tokens/s. Shorter 32-step
trials favored the baseline. The differences were within run-to-run
variation.

## Earlier decode measurements

These runs predate compact BF16 storage and used a different baseline.

The benchmark alternated runs of the starting and final release binaries
on an AMD Ryzen 9 9900X. Both used the same inputs and a 4-token prompt.
Times are medians for incremental decoding.

| Checkpoint | Incremental steps | Trials | Starting build | Final build | Peak working set |
| --- | ---: | ---: | ---: | ---: | ---: |
| Synthetic GPT-2 small, 497.77 MB `F32` | 64 | 11 | 9.90 ms/token | 9.91 ms/token | 488 MiB |
| `Qwen/Qwen3-0.6B` | 32 | 5 | 46.85 ms/token | 46.34 ms/token | 4306 MiB |

The synthetic model had 12 layers, a hidden size of 768 and a vocabulary
of 50,257 tokens. The 0.01 ms/token difference on that model was smaller
than the variation between runs. Qwen3's median fell by about 1.1%.
Both builds produced identical logits on the synthetic, GPT-2 and Qwen3
samples checked.

The matrix-vector products on the synthetic model were memory-bandwidth
limited. Reusing allocations and precomputing rotations had little effect
on its decode time. Adding threads to the vocabulary projection didn't
improve performance.

## Memory use

Ekroe can read aligned `F32` tensors directly from the file buffer.
On the 497.77 MB synthetic GPT-2 checkpoint, this reduced peak RAM from
about 954 MB to 488 MiB (about 512 MB). That's **about 46% less RAM**.
This comparison measures the effect of reading weights in place, separate
from the timing comparison above.

Qwen3-0.6B previously needed space for the file and a four-byte copy of
every two-byte weight during loading. Keeping BF16 matrices in the file
buffer reduced peak RAM by 66%. Ekroe still expands `F16` weights during
loading, so those checkpoints can need roughly three times the payload size.

See [Loading a checkpoint](architecture.md#loading-a-checkpoint) for the
rules that determine when Ekroe keeps the file buffer.

## Tokenizer

To time the tokenizer, download a full GPT-2 or Qwen `tokenizer.json`
outside the repository. You can skip the model weights. The bundled
samples cover too few characters for this benchmark. These commands
use the Qwen3 tokenizer from the benchmark.

```sh
curl -fL -o /tmp/qwen3-tokenizer.json https://huggingface.co/Qwen/Qwen3-0.6B/resolve/c1899de289a04d12100db370d81485cdf75e47ca/tokenizer.json
cargo run --release --locked --example bench_tokenizer -- /tmp/qwen3-tokenizer.json
```

In PowerShell, pass the path to your copy of the file.

```powershell
cargo run --release --locked --example bench_tokenizer -- 'C:\models\Qwen3-0.6B\tokenizer.json'
```

The [benchmark](../examples/bench_tokenizer.rs) first encodes each input
and checks that decoding the IDs recovers the original text. After one
warm-up per operation, it runs 11 trials and reports the median, minimum
and maximum time per call in microseconds.

The first row times loading and dropping the tokenizer with a warm file
cache. All other rows reuse the loaded tokenizer. Two rows, `decode short`
and `decode Rust`, time the conversion from IDs to text. The rest measure
encoding.

The short prompts cover English, Greek, contractions and a special marker.
Longer inputs include prose, multilingual text and `src/sampling.rs`.
Two stress tests use long chunks. One uses a fixed sequence of random
letters. The other repeats a single letter, which lets Ekroe reuse the
same merge across a whole round.

### Before and after

On the Ryzen 9 9900X, a separate Rust release executable ran the original
tokenizer, the revised version and Hugging Face `tokenizers` 0.22.2 on
the same inputs. All three produced identical IDs and decoded text.

Each run included one warm-up and 12 trials, twice in each of the six
possible orders. Each cell gives the original time followed by the
revised time. Both are medians of three run medians. All encoding
measurements reuse a loaded tokenizer.

| Operation | Qwen3-0.6B | GPT-2 |
| --- | ---: | ---: |
| Load and drop | 211.5 → 155.6 ms | 38.5 → 31.6 ms |
| Hello world | 0.685 → 0.248 µs | 0.396 → 0.246 µs |
| The capital of France is | 2.146 → 0.435 µs | 0.828 → 0.425 µs |
| Greek prompt | 2.598 → 0.810 µs | 1.007 → 0.792 µs |
| English prose | 1.154 → 0.313 ms | 0.378 → 0.404 ms |
| Multilingual text | 1.277 → 0.367 ms | 0.388 → 0.320 ms |
| Rust source | 1.341 → 0.496 ms | 0.454 → 0.408 ms |
| 8,192 random letters | 48.689 → 0.655 ms | 38.615 → 0.492 ms |
| 8,192 repeated letters | 625.7 → 12.6 µs | 117.0 → 12.3 µs |
| Decode Rust source | 7.84 → 5.97 µs | 10.90 → 9.93 µs |

Median encoding time fell for all five short prompts.
GPT-2 prose took about 7% longer overall, though the faster version
varied from run to run. The largest gains came from long chunks with
many distinct merges. On 8,192 random letters, Hugging Face's Rust
`encode_fast` took 1.556 ms for Qwen3 and 1.267 ms for GPT-2. Its output
includes more metadata than Ekroe's IDs.

For a single CLI call with a short prompt, loading the tokenizer still
takes far longer than encoding the prompt. The model's tokens-per-second
benchmark starts after prompt processing and excludes tokenization.

### Added-token and decode checks

A second comparison on the same CPU measured time per call before and
after the added-token fixes and decoded text limit. Both versions ran
in the same release executable, alternating which went first.

Each run measured the median percentage drop in time across 32 pairs
per case. The figures below are the medians of three runs.

| Input | Qwen3-0.6B | GPT-2 |
| --- | ---: | ---: |
| Hello world | 14% | 18% |
| The capital of France is | 16% | 20% |
| we've got 4 | 4% | 8% |
| Hello<\|endoftext\|> there | 10% | 17% |
| Decode the short prompt | 33% | 33% |

Load times varied between runs. On GPT-2, decoding the Rust source
took 25% longer in one run and about 8% less time in each of the other
two. All short encoding cases improved in all three runs.
