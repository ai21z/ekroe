# CPU benchmarks

## Qwen3-0.6B on a Ryzen 9 9900X

With four threads and BF16 packing, the release CLI generated
**50.66 tokens/s** after processing the prompt. Packing takes time and
extra RAM. Whether it saves you time depends on how many tokens you ask for.

| Mode | Median tokens/s | Six-run range | Load | First prompt |
| --- | ---: | ---: | ---: | ---: |
| Default, two threads | 32.77 | 31.44–33.70 | 335 ms | 91 ms |
| Packed, four threads | 50.66 | 49.02–51.82 | 326 ms | 536 ms |

We timed each `generate` command once from launch to exit, including
model loading. For 32 tokens, the default finished slightly sooner
(1.56 s versus 1.59 s). For 128 tokens, packing cut the time from
4.32 s to 3.64 s. Both modes generated the same IDs at each length.

### Hardware and method

- AMD Ryzen 9 9900X, 12 cores and 24 logical processors, with AVX2,
  AVX-512F and AVX-512DQ. Two 64 GiB Micron DDR5 modules ran at 5600 MT/s.
- Windows 11 Pro, build 26300. Rust 1.101.0, x86-64 MSVC, standard release
  profile. No GPU or machine-specific compiler flags.
- [Qwen3-0.6B BF16](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)
  with prompt IDs `[125, 41, 756, 88]`. One sequence, greedy selection,
  32 incremental steps and an FP32 KV cache.

`bench` loads the checkpoint once, runs one warm-up and reports the
median of six timed trials. Before each trial, Tinfer resets the cache
and processes the prompt. The timer covers token selection and the
calculation of the next logits at each step. The first prompt includes
worker setup and any packing. The CLI reports file loading separately.

### Thread counts and unsuccessful experiments

We repeated the six trials at each thread count with packing enabled.
Four threads came within one token/s of the best median.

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
Tinfer had to read at each step.

### Four-thread comparison with llama.cpp

We used a separate benchmark program to test all three configurations
in each of the six possible orders. Each configuration got one warm-up
and used the same prompt and step count. Peak RAM is the highest working
set Windows recorded for each process, including model loading.

| Engine | Median tokens/s | Range | Peak RAM |
| --- | ---: | ---: | ---: |
| Tinfer, packing off | 35.86 | 28.41–38.86 | 1,453 MiB |
| Tinfer, packing on | 50.24 | 36.93–53.87 | 2,327 MiB |
| llama.cpp, BF16 GGUF | 35.72 | 34.75–38.96 | 1,325 MiB |

The comparison used [llama.cpp b13721](https://github.com/ggml-org/llama.cpp/releases/tag/b13721)
for Windows x64, the Zen 4 CPU backend, zero GPU layers, a 512-token
context, FP32 keys and values, and flash attention disabled. A small C++
driver used `llama_decode` and greedy argmax. We verified all 310 active
tensors in the [BF16 GGUF](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/tree/50968a4468ef4233ed78cd7c3de230dd1d61a56b)
against the safetensors checkpoint. Qwen3 ties its output to the token
embeddings. All engines generated the same 32 IDs. Tinfer's packed and
unpacked logits also matched bit for bit at every step.

These runs used short contexts on one desktop CPU with other programs
running. When we alternated runs with the previous two-thread build,
packed Tinfer's median was 49.78 tokens/s. Repeating the PowerShell
example below gave 39.18 tokens/s with packing off and 48.61 with packing
on. Expect some variation with system load.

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
$env:TINFER_THREADS = '4'
foreach ($mode in '0', '1') {
    $env:TINFER_PACK_BF16 = $mode
    ./target/release/tinfer.exe bench "$model/model.safetensors" "$model/config.json" $ids.FullName 32
}
Remove-Item -LiteralPath $ids.FullName
Remove-Item Env:TINFER_THREADS, Env:TINFER_PACK_BF16
```

**Linux or macOS**

```sh
model="$HOME/models/Qwen3-0.6B"
ids=$(mktemp)
printf '%s\n' '[125, 41, 756, 88]' > "$ids"
for mode in 0 1; do
  TINFER_THREADS=4 TINFER_PACK_BF16=$mode ./target/release/tinfer bench \
    "$model/model.safetensors" "$model/config.json" "$ids" 32
done
rm "$ids"
```

Check `packed_bf16` and `threads` in the JSON to see what Tinfer used.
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

## Earlier results before AVX-512 packing

An earlier comparison on pretrained [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)
measured an increase from 22.59 to 42.75 tokens per second. At a steady
rate after the prompt, that would bring the time for 100 more tokens
down to about 2.34 seconds from 4.43 seconds.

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

Tinfer can read aligned `F32` tensors directly from the file buffer.
On the 497.77 MB synthetic GPT-2 checkpoint, this reduced peak RAM from
about 954 MB to 488 MiB (about 512 MB). That's **about 46% less RAM**.
This comparison measures the effect of reading weights in place, separate
from the timing comparison above.

Qwen3-0.6B previously needed space for the file and a four-byte copy of
every two-byte weight during loading. Keeping BF16 matrices in the file
buffer reduced peak RAM by 66%. Tinfer still expands `F16` weights during
loading, so those checkpoints can need roughly three times the payload size.

See [Loading a checkpoint](architecture.md#loading-a-checkpoint) for the
rules that determine when Tinfer keeps the file buffer.
