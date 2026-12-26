# CPU benchmarks

## Generation speed

On pretrained [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca),
Tinfer went from 22.59 to 42.75 tokens per second. At those rates,
generating 100 more tokens would take about **2.34 seconds instead of
4.43 seconds**. This estimate assumes a steady rate after the prompt.

| Build | Threads | Median tokens/s | Range across runs | Peak RAM |
| --- | ---: | ---: | ---: | ---: |
| Baseline (`d965efb`), expanded weights | 1 | 22.59 | 22.31 to 22.70 | 4,306 MiB |
| Compact BF16 with AVX2 | 1 | 37.01 | 36.24 to 37.20 | 1,453 MiB |
| Compact BF16 with AVX2 and a worker | 2 | 42.75 | 41.74 to 43.26 | 1,453 MiB |

Compact storage and AVX2 together improved single-thread throughput by
64%. Splitting large projections across two threads added another 16%
over that result. The combined improvement was 89% over the baseline.

### Test setup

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
