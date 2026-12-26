# Tinfer

*Tiny inference. Pure Rust.*

[![CI](https://github.com/ai21z/tinfer/actions/workflows/ci.yml/badge.svg)](https://github.com/ai21z/tinfer/actions/workflows/ci.yml)

Tinfer runs GPT-2 and dense Llama and Qwen models on a CPU. It implements
the transformer forward pass from scratch in Rust, without ML libraries.

Give it a Hugging Face `safetensors` checkpoint and a list of token IDs.
You can generate more IDs, see the score for every possible next token,
or inspect the weights. To work with text, use the model's tokenizer
separately.

## Quick start

The repository pins Rust 1.101.0 and includes two tiny models. You can
try both without downloading a checkpoint.

From the repository root, generate four tokens with the GPT-2 sample.

```sh
cargo run --release -- generate sample/model.safetensors sample/config.json sample/ids.json sample/tokens.json
# [1,1,1,4]
```

Try the same prompt with the Qwen3 sample.

```sh
cargo run --release -- generate sample/llama/model.safetensors sample/llama/config.json sample/llama/ids.json sample/llama/tokens.json
# [2,4,4,4]
```

Both examples start with `[1, 2, 3]` from `ids.json`. The output contains
only the four new IDs. To change how many tokens you get, edit `count`
in the sample's `tokens.json`.

## Commands

| Command | What it returns | Models |
| --- | --- | --- |
| `generate` | New token IDs | All supported models |
| `logits` | One next-token score per vocabulary entry | All supported models |
| `inspect` | Tensor names, types, shapes and first values | Any supported safetensors file |
| `embed` | Token and position embeddings added together | GPT-2 |
| `attn` | The attention output for one layer | GPT-2 |
| `block` | The output of one transformer block | GPT-2 |

Run `cargo run --release -- --help` for the argument order. Generation
is greedy by default. For [top-p sampling](docs/configuration.md#generation-settings),
set a temperature and supply one random number per token on stdin.

## Model support and limits

- GPT-2 uses learned positions and shares its input and output weights.
- Dense Llama, Qwen2, Qwen2.5 and Qwen3 models can use grouped-query
  attention and a separate output head. Qwen3 also supports query and key
  normalization. Tinfer requires full attention and default RoPE.
- Tinfer runs one sequence at a time on a single CPU thread. It caches
  keys and values between tokens. There's no server or batching.
- The checkpoint must fit in RAM. Tinfer can read aligned `F32` weights
  in place and expands `F16` and `BF16` weights to `f32`. It also reads
  `I32` tensors. Quantized and mixture-of-experts models are unsupported.

## CPU performance

We measured how many tokens Tinfer generated per second on a single
thread of an AMD Ryzen 9 9900X. Both builds used the same four-token prompt.

| Model | Before (tokens/s) | After (tokens/s) | Change |
| --- | ---: | ---: | --- |
| Synthetic GPT-2 small (`F32`) | 101.01 | 100.91 | Within normal variation |
| Qwen3-0.6B (`BF16`) | 21.34 | 21.58 | 1.1% faster |

The bigger improvement was memory use. Reading GPT-2 weights in place
cut peak RAM by **about 46%**, from roughly 954 MB to 512 MB.
See [Benchmarks](docs/benchmarks.md) for the measurements and test setup.

## Documentation

- [Configuration and CLI](docs/configuration.md) covers pretrained checkpoints, command arguments and sampling.
- [Architecture](docs/architecture.md) follows a token through the model and maps each step to the Rust source.
- [Validation](docs/validation.md) includes sample logits, test commands and comparisons with Hugging Face Transformers.

## License

[Apache-2.0](LICENSE)
