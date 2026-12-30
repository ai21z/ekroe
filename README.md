![Ekroe](docs/assets/ekroe-wordmark-dark.png)

*Tiny inference. Pure Rust.*

[![CI](https://github.com/ai21z/ekroe/actions/workflows/ci.yml/badge.svg)](https://github.com/ai21z/ekroe/actions/workflows/ci.yml)

Ekroe runs GPT-2, dense Llama and dense Qwen models on your CPU.
It computes the forward pass from scratch in Rust, without ML libraries.

GPT-2 and Qwen accept text prompts when the checkpoint includes a
supported `tokenizer.json`. All models accept token IDs. You can also
score every possible next token or inspect a `safetensors` file.

## Quick start

Both sample models are included. The GPT-2 sample has random weights
and a 12-token vocabulary.

If you're building from source, run the examples from the repository
root. The project pins Rust 1.101.0. If you downloaded a release,
open the extracted folder and replace `cargo run --release --` with
`./ekroe` on Linux or `.\ekroe.exe` in Windows PowerShell.

```sh
cargo run --release -- encode sample/tokenizer.json 'ha ha!'
# [1,2,3]
cargo run --release -- generate-text sample 'ha ha!' sample/tokens.json
# "hahaha."
```

`ids.json` contains the same prompt as token IDs. This command prints
the four new IDs.

```sh
cargo run --release -- generate sample/model.safetensors sample/config.json sample/ids.json sample/tokens.json
# [1,1,1,4]
```

The Qwen3 sample takes the same input IDs.

```sh
cargo run --release -- generate sample/llama/model.safetensors sample/llama/config.json sample/llama/ids.json sample/llama/tokens.json
# [2,4,4,4]
```

Both generation commands print only the new tokens. Set the length with
`count` in `tokens.json`. For arbitrary prompts, use a
[pretrained checkpoint](docs/configuration.md#using-a-pretrained-checkpoint).

### Keep the model loaded

Start `cargo run --release -- run sample` and enter these lines one at a
time. Each request starts with a fresh KV cache.

```jsonl
{"prompt":"ha ha!","count":4}
{"ids":[1,2,3],"count":4}
```

Ekroe replies after each line and exits when you close stdin.

```jsonl
{"text":"hahaha."}
{"ids":[1,1,1,4]}
```

See [successive requests](docs/configuration.md#successive-requests) for
sampling, error handling and a Python example.

## Experiments

### [01 - The invisible space](docs/experiments/01-the-invisible-space.md)

What's the difference between Athens and 100 years? One space, apparently.
I asked Qwen3-0.6B to finish the same sentence twice. On the second run
I removed the last space, marked here with `␠`.

| Prompt | Model output |
| --- | --- |
| `The Capital of Greece is␠` | `"100 years"` |
| `The Capital of Greece is` | `" Athens. The capital"` |

[Reproduce both runs](docs/experiments/01-the-invisible-space.md#reproduce-it)
or [compare speed and RAM with four threads](docs/benchmarks.md#four-thread-comparison-with-llamacpp).

### [02 - The second prompt](docs/experiments/02-the-second-prompt.md)

I sent Qwen3-0.6B eight requests for 32 new tokens each. On Windows,
restarting `ekroe run` each time took a median of 12.05 seconds. Keeping
it open took 5.47 seconds. I used four threads and BF16 packing on
a Ryzen 9 9900X for both measurements.

[Try three independent prompts](docs/experiments/02-the-second-prompt.md#reproduce-it)
or [replay the Windows and Linux results](docs/experiments/02-the-second-prompt.md#replay-the-results).

## Commands

| Command | What it returns | Models |
| --- | --- | --- |
| `encode` / `decode` | Token IDs from text or text from IDs | GPT-2 and Qwen |
| `generate-text` | New text as a JSON string | GPT-2 and Qwen |
| `generate` | New token IDs | All supported models |
| `run` | One JSON reply per request | IDs for all supported models, text for GPT-2 and Qwen |
| `bench` | Generation speed in tokens per second | All supported models |
| `logits` | One next-token score per vocabulary entry | All supported models |
| `inspect` | Tensor names, types, shapes and first values | Any supported safetensors file |
| `embed` | Token and position embeddings added together | GPT-2 |
| `attn` | The attention output for one layer | GPT-2 |
| `block` | The output of one transformer block | GPT-2 |

Run `cargo run --release -- --help` for the argument order. Generation
is greedy by default. For [top-p sampling](docs/configuration.md#generation-settings),
set a temperature and supply one random number per token. With `run`,
include the numbers in the request.

## Model support and limits

- GPT-2 uses learned positions and shares its input and output weights.
- Dense Llama, Qwen2, Qwen2.5 and Qwen3 models can use grouped-query
  attention and a separate output head. Qwen3 also supports query and key
  normalization. Ekroe requires full attention and default RoPE.
- Ekroe caches keys and values for one sequence at a time. Large BF16
  projections can use multiple CPU threads. There's no server or batching.
- The checkpoint must fit in RAM. Ekroe reads aligned `F32` weights and
  `BF16` matrices in place. It expands `F16` to `f32` and supports `I32`
  tensors. Quantized and mixture-of-experts models are unsupported.

## CPU performance

The [notebook benchmark](docs/benchmarks.md#four-thread-comparison-with-llamacpp)
ran Qwen3-0.6B on an AMD Ryzen 9 9900X under Windows. With **four threads**
in both configurations, BF16 packing raised median decoding speed from
35.86 to 50.24 tokens/s and peak RAM by 874 MiB. Decode rates exclude
model loading and prompt processing.

The table below compares Ekroe's defaults on the same machine. The thread
count changes with packing, so this comparison can't isolate the effect
of packing alone.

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

## Documentation

- [Configuration and CLI](docs/configuration.md) covers pretrained checkpoints, command arguments and sampling.
- [Architecture](docs/architecture.md) follows a token through the model and maps each step to the Rust source.
- [Validation](docs/validation.md) includes sample logits, test commands and comparisons with Hugging Face Transformers.
- [Changelog](CHANGELOG.md) and [release checklist](docs/releases.md).

## License

[Apache-2.0](LICENSE)
