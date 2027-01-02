![Ekroe](docs/assets/ekroe-wordmark-dark.png)

[![CI](https://github.com/ai21z/ekroe/actions/workflows/ci.yml/badge.svg)](https://github.com/ai21z/ekroe/actions/workflows/ci.yml)
[![Latest release](https://img.shields.io/github/v/release/ai21z/ekroe)](https://github.com/ai21z/ekroe/releases/latest)
[![Apache 2.0 license](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)
[![Windows and Linux](https://img.shields.io/badge/platform-Windows%20%7C%20Linux-555555)](docs/validation.md#local-checks)
[![Rust 1.101.0](https://img.shields.io/badge/Rust-1.101.0-orange)](rust-toolchain.toml)

[Quick start](#quick-start) · [Experiments](#experiments) · [Benchmarks](docs/benchmarks.md) · [Validation](docs/validation.md)

Ekroe runs language models locally on your CPU. It computes the forward
pass from scratch in Rust, without machine learning libraries.

## Quick start

Try Qwen3-0.6B with two prompts that differ by one space. To skip the
model download, go to [Testing](#testing).

Download and extract [Ekroe v0.2.0 or later](https://github.com/ai21z/ekroe/releases)
for Windows or Linux x64. You can also build from source with Rust 1.101.0.

Save `model.safetensors`, `config.json` and `tokenizer.json` from
[Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)
in a folder called `Qwen3-0.6B` beside the extracted Ekroe folder or the
repository. The model download is about 1.5 GB.

Open a terminal in the extracted folder.

- In Windows PowerShell, run `.\ekroe.exe run ../Qwen3-0.6B`.
- On Linux, run `./ekroe run ../Qwen3-0.6B`.

If you're building from source, run this from the repository root.

```sh
cargo run --release --locked -- run ../Qwen3-0.6B
```

Paste one line at a time. The second prompt ends with a space.

```jsonl
{"prompt":"The Capital of Greece is","count":4}
{"prompt":"The Capital of Greece is ","count":4}
```

Ekroe loads the model once. Each prompt starts with an empty key-value
cache and produces four new tokens.

```jsonl
{"text":" Athens. The capital"}
{"text":"100 years"}
```

Press Ctrl+Z then Enter on Windows, or Ctrl+D on Linux, to exit.

See [successive requests](docs/configuration.md#successive-requests) for
sampling and error handling, or [sample commands](docs/validation.md#sample-commands)
to run `generate` with token IDs.

## Experiments

- [01 - The invisible space](docs/experiments/01-the-invisible-space.md)
  follows the extra space through the tokenizer and the model.
- [02 - The second prompt](docs/experiments/02-the-second-prompt.md)
  compares restarting Ekroe for each prompt with keeping it open.
  [Replay the Windows and Linux results](docs/experiments/02-the-second-prompt.md#replay-the-results)
  without downloading the model.

## Model support and limits

- Dense Qwen3, Qwen2.5, Qwen2 and Llama models can use grouped-query
  attention and a separate output head. Qwen3 also supports query and key
  normalization. These models require full attention and default RoPE
  in Ekroe.
- GPT-2 uses learned positions and shares its input and output weights.
- All supported models accept token IDs. Qwen and GPT-2 also accept text
  prompts with a supported `tokenizer.json`.
- Ekroe caches keys and values for one sequence at a time. Large BF16
  projections can use multiple CPU threads. There's no server or batching.
- The weights must fit in RAM and come in one `safetensors` file.
  Ekroe reads aligned `F32` weights and `BF16` matrices in place.
  It expands `F16` to `f32` and supports `I32` tensors. Quantized and
  mixture-of-experts models are unsupported.

## Commands

| Command | What it returns | Models |
| --- | --- | --- |
| `encode` / `decode` | Token IDs from text or text from IDs | Qwen and GPT-2 |
| `generate-text` | New text as a JSON string | Qwen and GPT-2 |
| `generate` | New token IDs | All supported models |
| `run` | One JSON reply per request | IDs for all supported models, text for Qwen and GPT-2 |
| `bench` | [Prompt processing time and decode speed](docs/benchmarks.md#measure-prefill) | All supported models |
| `logits` | One next-token score per vocabulary entry | All supported models |
| `inspect` | Tensor names, types, shapes and first values | Any supported safetensors file |
| `embed` | Token and position embeddings added together | GPT-2 |
| `attn` | The attention output for one layer | GPT-2 |
| `block` | The output of one transformer block | GPT-2 |

Use `cargo run --release --locked -- --help` to see the argument order.
Generation is greedy by default. For [top-p sampling](docs/configuration.md#generation-settings),
set a temperature and supply one random number per token. With `run`,
include the numbers in the request.

## CPU performance

I asked Qwen3-0.6B for eight 32-token replies. On Windows, the median
time fell from 12.05 seconds to 5.47 seconds when I kept `ekroe run`
open between requests. Both tests used four threads and BF16 packing
on a Ryzen 9 9900X. These [timings](docs/experiments/02-the-second-prompt.md#how-long-did-eight-replies-take)
include startup, model loading and prompt processing.

The [notebook benchmark](docs/benchmarks.md#four-thread-comparison-with-llamacpp)
ran Qwen3-0.6B on an AMD Ryzen 9 9900X under Windows. With **four threads**
in both configurations, BF16 packing raised median decoding speed from
35.86 to 50.24 tokens/s and peak RAM by 874 MiB. Decode rates exclude
model loading and prompt processing.

On this machine, enabling packing also changes the default thread count.
The table below can't tell us how much of the difference comes from
packing alone.

| Qwen3-0.6B | Median tokens/second | First prompt |
| --- | ---: | ---: |
| Packing off, two threads | 32.77 | 91 ms |
| Packing on, four threads | 50.66 | 536 ms |

Packing takes time on the first prompt, so short requests can finish
sooner with packing off.

Set `EKROE_PACK_BF16=1` on a supported AVX-512 CPU to try packing.
The [benchmark guide](docs/benchmarks.md) shows how to compare thread
counts on your CPU. You can also [time the tokenizer](docs/benchmarks.md#tokenizer)
without downloading model weights.

## Testing

The repository includes two tiny models for checking the CLI. The GPT-2
sample has random weights and a 12-token vocabulary. The Qwen3-style
sample tests generation from token IDs.

```sh
cargo test --locked
```

Try the [sample commands](docs/validation.md#sample-commands) or see how
Ekroe's predictions compare with [Hugging Face Transformers](docs/validation.md#forward-passes)
on pretrained Qwen3, Qwen2.5 and GPT-2 checkpoints.

## Documentation

- [Configuration and CLI](docs/configuration.md) covers pretrained checkpoints, command arguments and sampling.
- [Architecture](docs/architecture.md) follows a token through the model and maps each step to the Rust source.
- [Validation](docs/validation.md) includes sample logits, test commands and comparisons with Hugging Face Transformers.
- [Changelog](CHANGELOG.md) and [release checklist](docs/releases.md).

## License

[Apache-2.0](LICENSE)
