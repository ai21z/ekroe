# CPU benchmarks

## Decode time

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
On the 497.77 MB synthetic GPT-2 checkpoint, this reduced the peak working
set from about 954 MB to 488 MiB.

For `F16` and `BF16` checkpoints, the original file buffer and the expanded
`f32` weights can coexist during loading. A two-byte weight then needs
another four bytes, so memory use can reach roughly three times the
payload size. The BF16 Qwen3-0.6B run peaked at about 4.3 GiB.

See [Loading a checkpoint](architecture.md#loading-a-checkpoint) for the
rules that determine when Tinfer keeps the file buffer.
