# GPT-2 Inference Engine in Rust

[![CI](https://github.com/ai21z/gpt2-inference-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/ai21z/gpt2-inference-engine/actions/workflows/ci.yml)

A GPT-2 inference engine written from scratch in Rust, with no ML libraries —
dependencies are limited to `serde`/`serde_json` for JSON, `anyhow` for errors,
and `bytemuck` for zero-copy `f32` views.

It loads real `safetensors` weights and runs the GPT-2 forward pass by hand:
token + position embeddings, layer norm, causal multi-head self-attention with
a KV cache, GELU MLP, residual connections, final layer norm, and logits over
the vocabulary. Decoding is greedy argmax or temperature + top-p sampling.

## What the engine does

- **safetensors loader**: parses the header, slices tensor byte ranges, decodes
  `F32`/`I32`/`F16`/`BF16`, validates data length against each tensor's shape,
  views aligned `F32` tensors zero-copy, and reports errors that name the
  offending tensor.
- **Embeddings**: `wte[id] + wpe[position]` for every input token.
- **Layer norm**: mean/variance normalization with learned weight and bias
  (`eps = 1e-5`).
- **Causal multi-head self-attention**: fused QKV projection against GPT-2's
  Conv1D weight layout (`[in, out]`), scaled dot-product attention per head,
  causal masking via an append-only per-layer KV cache, output projection.
- **Transformer block**: pre-norm residual connections around attention and the
  MLP.
- **GELU MLP**: `c_fc` (4x expansion), tanh-approximate GELU, `c_proj`.
- **Logits**: final layer norm, then a dot product of the last hidden state
  against each row of `wte`.
- **Decoding**: greedy argmax, or temperature + nucleus (top-p) sampling driven
  by caller-supplied random numbers; incremental steps reuse the KV cache.

## CLI

| Command | Arguments | Output |
| --- | --- | --- |
| `inspect` | `<model.safetensors>` | name, dtype, shape, and first values of every tensor |
| `embed` | `<model.safetensors> <ids.json>` | embedding row per token ID |
| `attn` | `<model.safetensors> <config.json> <layer> <input.json>` | one layer's attention output for the given rows |
| `block` | `<model.safetensors> <config.json> <layer> <input.json>` | one transformer block's output for the given rows |
| `logits` | `<model.safetensors> <config.json> <ids.json>` | next-token logits for the last position |
| `generate` | `<model.safetensors> <config.json> <ids.json> <tokens.json>` | generated token IDs |

- `config.json` needs `n_embd`, `n_head`, and `n_layer` (GPT-2 small: 768, 12,
  12); optional `n_positions` and `vocab_size` are checked against `wpe`/`wte`
  when present.
- Tensor names follow the Hugging Face GPT-2 layout: `wte.weight`, `wpe.weight`,
  `h.{i}.ln_1.*`, `h.{i}.attn.c_attn.*`, `h.{i}.attn.c_proj.*`, `h.{i}.ln_2.*`,
  `h.{i}.mlp.c_fc.*`, `h.{i}.mlp.c_proj.*`, `ln_f.*`.
- `tokens.json` controls decoding: `{"count": 4}` generates four tokens greedily,
  while `{"count": 4, "temperature": 0.8, "top_p": 0.9}` samples; sampled runs
  read `count` random numbers (one per line, in `[0, 1)`) from stdin.
- `temperature` must be positive and `top_p` must be in `(0, 1]`; the prompt
  plus generated tokens must fit in `wpe`'s positions. `-h`/`--help` prints
  usage.

## Quick start

Requires Rust 1.96 or newer.

```sh
cargo build --release
cargo test
```

`sample/` contains a tiny random-weight model (8-dimensional, 2 heads, 1 layer,
12-token vocabulary) that exercises the whole pipeline without downloading
GPT-2:

```sh
cargo run --release -- logits sample/model.safetensors sample/config.json sample/ids.json
# [-0.004482819,0.07773431,-0.019233413,0.07343622,0.0706746,-0.006751338,-0.035331942,0.04374883,-0.11800191,-0.14339525,0.018103,0.033231378]

cargo run --release -- generate sample/model.safetensors sample/config.json sample/ids.json sample/tokens.json
# [1,1,1,4]
```

## Running on GPT-2

Download the weights outside the repository (the file is ~548 MB) and run the
same commands against them:

```sh
mkdir -p /tmp/gpt2 && cd /tmp/gpt2
curl -L -o model.safetensors https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors
```

## Implementation notes

- Causal masking is implicit: each token appends its key/value to the layer's
  cache and attends only to the cache, so it can never see future positions.
- GPT-2 stores projection weights transposed relative to `nn.Linear`
  (`[in, out]` Conv1D layout); the engine multiplies `x @ W + b` directly
  against the stored layout.
- The prompt runs through the blocks once, then each generated token runs a
  single row through every block against the populated KV cache.
- Sampling scales logits by temperature, sorts them, keeps the smallest prefix
  whose probability mass reaches `top_p`, renormalizes, and picks the first
  token whose cumulative probability exceeds the supplied random number.
- The model file is read into one shared buffer; aligned `F32` tensors are
  viewed in place, so peak memory stays close to the file size (a 498 MB
  GPT-2-small-sized model peaks at ~480 MB instead of ~954 MB).
- The dot product accumulates eight lanes so the compiler vectorizes it;
  decoding stays single-threaded because the matvecs are memory-bandwidth
  bound (threading the vocabulary projection measured no gain).
- Release builds use LTO, one codegen unit, and `panic = "abort"`.

## Tests

`cargo test` runs 55 unit tests over safetensors parsing (dtypes, alignment,
shape and bounds handling), `linear`, `dot`, `softmax`, layer norm, GELU, MLP,
logits, greedy and sampled decoding, attention cache equivalence, and config
validation, plus 6 CLI integration tests in `tests/cli.rs` that run the binary
against `sample/` and check logits, greedy generation, error exit paths, and
`--help`.

## Scope and limits

- GPT-2 architecture only, with Hugging Face tensor names and `gelu_new`
  (tanh-approximate GELU); no dropout, no bias-free or RMSNorm variants.
- `F32`, `I32`, `F16`, and `BF16` safetensors dtypes; no quantized weights.
- The whole weights file is loaded into memory, and every generated token scores
  the entire vocabulary.
- No batching and no serving layer; the CLI exposes the forward pass as small
  inspectable commands (`inspect`, `embed`, `attn`, `block`, `logits`,
  `generate`).

## License

[Apache-2.0](LICENSE)
