# Transformer Inference Engine in Rust

[![CI](https://github.com/ai21z/gpt2-inference-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/ai21z/gpt2-inference-engine/actions/workflows/ci.yml)

A decoder-only transformer inference engine written from scratch in Rust, with
no ML libraries — dependencies are limited to `serde`/`serde_json` for JSON,
`anyhow` for errors, and `bytemuck` for zero-copy `f32` views.

It loads Hugging Face `safetensors` weights and runs the forward pass by hand
for two model families:

- **GPT-2** — learned position embeddings, LayerNorm, Conv1D QKV projection,
  GELU MLP, output head tied to `wte`.
- **Llama / Qwen-style dense decoders** (Llama, Qwen2, Qwen2.5, Qwen3) —
  RMSNorm, rotary position embeddings (RoPE), grouped-query attention (GQA),
  SwiGLU MLP, optional q/k/v/o projection biases, optional Qwen3 q/k norms, tied
  or untied `lm_head`.

Decoding is greedy argmax or temperature + top-p sampling, with a per-layer KV
cache for incremental generation.

## Supported architectures

| | GPT-2 | Llama / Qwen (dense) |
| --- | --- | --- |
| Config keys | `n_embd`, `n_head`, `n_layer`, optional `n_positions`, `vocab_size` | `hidden_size`, `num_attention_heads`, `num_key_value_heads`, `num_hidden_layers`, `intermediate_size`, optional `head_dim`, `rms_norm_eps`, `rope_theta`, `rope_parameters`, `rope_scaling`, `partial_rotary_factor`, `tie_word_embeddings`, `attention_bias`, `max_position_embeddings`, `vocab_size`, and inactive sliding-window metadata (`use_sliding_window`, `sliding_window`, `layer_types`) |
| Normalization | LayerNorm (`eps = 1e-5`) | RMSNorm (`rms_norm_eps`) |
| Positions | learned `wpe` | RoPE, half-split pairs, `rope_theta` |
| Attention | multi-head, fused QKV (`c_attn`) | grouped-query (`num_key_value_heads`), separate q/k/v/o projections, optional q/k/v/o biases |
| MLP | `c_fc` → GELU (tanh) → `c_proj` | SwiGLU: `gate`/`up` → SiLU(gate) × up → `down` |
| Weight layout | Conv1D `[in, out]` | `nn.Linear` `[out, in]` |
| Output head | `wte` rows | `lm_head.weight`, or `model.embed_tokens.weight` when tied |
| Tensor names | `wte.weight`, `wpe.weight`, `h.{i}.*`, `ln_f.*` | `model.embed_tokens.weight`, `model.layers.{i}.*`, `model.norm.weight` |

Architecture is auto-detected from `config.json` (`n_embd` → GPT-2,
`hidden_size` → Llama/Qwen); mixture-of-experts configs are rejected with an
explicit error.

## What the engine does

- **safetensors loader**: parses the header, slices tensor byte ranges, decodes
  `F32`/`I32`/`F16`/`BF16`, validates data length against each tensor's shape,
  views aligned `F32` tensors zero-copy, and reports errors that name the
  offending tensor.
- **Causal attention**: every model appends each token's key/value to a
  per-layer cache and attends only to what is already cached, so future
  positions are never visible; scaled dot products use the vectorized `dot`.
- **Decoder blocks**: pre-norm residual connections around attention and the
  MLP; optional Qwen3 per-head q/k RMSNorm; grouped-query head mapping
  (`head / (n_heads / n_kv_heads)`).
- **Logits**: final normalization, then a dot product of the last hidden state
  against every row of the output head.
- **Decoding**: greedy argmax or temperature + nucleus (top-p) sampling driven
  by caller-supplied random numbers; incremental steps reuse the KV cache.
- **Validation**: tensor shapes, config dimensions, vocabulary, and position
  limits are checked up front with errors that name the tensor and index.

## CLI

| Command | Arguments | Output |
| --- | --- | --- |
| `inspect` | `<model.safetensors>` | name, dtype, shape, and first values of every tensor (non-finite values appear as `"NaN"`, `"+Inf"`, `"-Inf"`) |
| `embed` | `<model.safetensors> <ids.json>` | embedding row per token ID |
| `attn` | `<model.safetensors> <config.json> <layer> <input.json>` | one layer's attention output for the given rows |
| `block` | `<model.safetensors> <config.json> <layer> <input.json>` | one transformer block's output for the given rows |
| `logits` | `<model.safetensors> <config.json> <ids.json>` | next-token logits for the last position |
| `generate` | `<model.safetensors> <config.json> <ids.json> <tokens.json>` | generated token IDs |

- `logits` and `generate` work with both model families; `embed`, `attn`, and
  `block` are GPT-2-only layer-inspection commands and reject other configs.
- `config.json` is auto-detected: GPT-2 needs `n_embd`, `n_head`, `n_layer`;
  Llama/Qwen needs `hidden_size`, `num_attention_heads`, `num_hidden_layers`,
  `intermediate_size` (plus the optional keys in the table above). Vocabulary
  and position counts are cross-checked against the weights.
- `tokens.json` controls decoding: `{"count": 4}` generates four tokens greedily,
  while `{"count": 4, "temperature": 0.8, "top_p": 0.9}` samples; sampled runs
  read `count` random numbers (one per line, in `[0, 1)`) from stdin.
- `temperature` must be positive, `top_p` must be in `(0, 1]`, and sampled
  random numbers must be finite values in `[0, 1)`. For a positive `count`, the
  prompt length plus `count - 1` must fit the model's position limit (the last
  generated token needs no forward pass). `-h`/`--help` prints usage.
- Inputs and outputs are token IDs (there is no tokenizer bundled).
- `attn` and `block` stream `input.json` through a buffered reader, parse rows
  one at a time, and reject rows whose width differs from the model's embedding
  width.

## Quick start

Requires Rust 1.101.0 or newer. `rust-toolchain.toml` pins the repository to
Rust 1.101.0 with `rustfmt` and `clippy`; CI tests 1.101.0 explicitly and also
checks the latest stable release when it differs.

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

`sample/llama/` is a tiny two-layer Qwen3-style model (RMSNorm, half-split RoPE
with `head_dim` 4, grouped-query attention, SwiGLU, q/k/v/o projection biases,
q/k norms, separate `lm_head`) using the same interface:

```sh
cargo run --release -- logits sample/llama/model.safetensors sample/llama/config.json sample/llama/ids.json
# [-2.4824624,-3.378154,0.14083329,-0.084011175,-0.4033228,-2.804176,-1.4524046,-0.9104563,-0.48396945,-1.5194889,-2.5378606,-1.5331166]

cargo run --release -- generate sample/llama/model.safetensors sample/llama/config.json sample/llama/ids.json sample/llama/tokens.json
# [2,4,4,4]
```

## Running on GPT-2

Download the weights outside the repository (the file is ~548 MB) and run the
same commands against them:

```sh
mkdir -p /tmp/gpt2 && cd /tmp/gpt2
curl -L -o model.safetensors https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors
```

Llama and Qwen-family checkpoints work the same way: download the model's
`config.json` and `.safetensors` file from Hugging Face and pass them to
`logits` or `generate`. Keep the checkpoint outside the repository.

## Code layout

```
src/
  main.rs       CLI parsing and command dispatch
  config.rs     GPT-2 and Llama/Qwen config parsing, defaults, validation
  tensors.rs    safetensors parsing, Tensor storage, row access, inspect
  math.rs       dot, dot_rows, softmax_in_place, silu, linear [in, out], linear_transposed [out, in]
  sampling.rs   tokens.json options, greedy/top-p sampling, stdin randoms
  model.rs      Model trait, config to model dispatch, shared generate loop
  gpt2.rs       GPT-2 forward pass (LayerNorm, Conv1D attention, GELU MLP)
  llama.rs      Llama/Qwen forward pass (RMSNorm, RoPE, GQA, SwiGLU, lm_head)
```

## Implementation notes

- Causal masking is implicit: each token appends its key/value to the layer's
  cache and attends only to the cache, so it can never see future positions.
- GPT-2 stores projection weights transposed relative to `nn.Linear`
  (`[in, out]` Conv1D layout); the engine multiplies `x @ W + b` directly
  against the stored layout.
- Llama/Qwen projections follow `nn.Linear` `[out, in]`; `linear_transposed`
  computes each output as a vectorized dot product against a weight row. RoPE
  rotates half-split pairs with `inv_freq[i] = rope_theta^(-2i/head_dim)`.
- The Llama/Qwen output head follows tensor presence (`lm_head.weight`, or tied
  `model.embed_tokens.weight` when absent). Explicit `tie_word_embeddings: false`
  requires `lm_head.weight`; explicit `true` uses the embeddings. Only default
  RoPE is implemented: `rope_parameters.rope_theta` is honored, while
  non-default RoPE variants, unknown RoPE settings, conflicting type aliases,
  and conflicting `rope_theta` declarations (compared at `f64` precision) are
  rejected.
- `Model::logits` starts a new sequence (resetting caches); `Model::step` may
  only follow it and derives the position from internal cache state.
- The prompt runs through the blocks once, then each generated token runs a
  single row through every block against the populated KV cache.
- Sampling subtracts the maximum logit, scales by temperature in `f64`, sorts
  unnormalized weights, keeps the smallest prefix whose share of the total mass
  reaches `top_p`, and picks the first token whose cumulative weight exceeds
  `r * kept_mass`. Accumulating in `f64` keeps uniform large-vocabulary
  sampling accurate.
- The model file is read into one shared buffer; aligned `F32` tensors are
  viewed in place, so peak memory stays close to the file size (a 497.77 MB
  GPT-2-small-sized fixture measured 488 MiB peak working set instead of
  ~954 MB). `F16`/`BF16` checkpoints are expanded to `f32` on load and can
  transiently use roughly three times their payload size (Qwen3-0.6B BF16
  measured ~4.3 GiB peak working set).
- safetensors headers are validated before any tensor is decoded: duplicate
  names, duplicate descriptor fields, non-string or duplicate metadata,
  overlapping ranges, gaps, trailing bytes, and shape/length mismatches are
  rejected. `I32` tensors keep shared raw bytes for exact `inspect` integers
  and convert to `f32` lazily only when inference reads their values. When no
  non-empty aligned `F32` tensor keeps the checkpoint buffer alive, `I32`
  payloads are copied into independent storage so the original file is released
  after loading; empty tensors never retain the file. For I32-only checkpoints
  this copy briefly increases peak load memory because the original file and
  copied payloads coexist during parsing; the original file is released once
  loading completes.
- The dot product accumulates eight lanes so the compiler vectorizes it;
  decoding stays single-threaded because the matvecs are memory-bandwidth
  bound (threading the vocabulary projection measured no gain). Vocabulary
  scoring validates the output head once and walks contiguous rows; attention
  reuses one score buffer and normalizes it in place; Qwen q/k RMSNorm updates
  head slices in place; RoPE rotations are computed once per position and
  reused across heads and layers; sampling merges finite-logit validation with
  its maximum scan and avoids retaining a prefix allocation.
- Release builds use LTO, one codegen unit, and `panic = "abort"`.

## Tests

`cargo test` runs 156 unit tests across the modules — safetensors parsing
(dtypes, alignment, duplicate keys/fields, metadata, range coverage, shape
and bounds handling), math kernels, sampling (including large uniform
vocabularies), config detection/validation for both families, GPT-2 and
Llama/Qwen forward passes (including step-by-step vs full-sequence KV-cache
equivalence and state contracts), and the shared generation loop — plus 18 CLI
integration tests in `tests/cli.rs` that run the binary against `sample/` and
`sample/llama/`. The Llama/Qwen forward pass and the `sample/llama/` logits
were checked against an independent float64 NumPy implementation (max abs diff
~2e-6).

Real pretrained checkpoints were verified outside the repository against
Hugging Face Transformers 5.27.1 / PyTorch 2.16.0+cpu in float32:

- `openai-community/gpt2` (`F32`, 160 tensors): prompts of 1, 8, 33, and 129
  tokens all agreed on top-1 logits (top-5 overlap 5/5); maximum absolute logit
  difference was `4.2e-5` to `1.75e-4` (maximum relative error `1.6e-6`);
  greedy generation matched token-for-token (8 tokens for the 1/8/33-token
  prompts and 4 for the 129-token prompt); `embed` matched the reference
  embeddings exactly.
- `Qwen/Qwen3-0.6B` (`BF16`, 311 tensors): the same prompt lengths agreed on
  top-1 logits (top-5 overlap 5/5); maximum absolute logit difference was
  `3.4e-5` to `6.3e-5` (maximum relative error `3.8e-6`); greedy generation
  matched token-for-token.
- `Qwen/Qwen2.5-0.5B` (`BF16`, 290 tensors): prompts of 1, 8, and 33 tokens
  agreed on top-1 logits (top-5 overlap 5/5); maximum absolute logit
  difference was `9.2e-5` to `2.67e-4` (maximum relative error `2.2e-5`);
  greedy generation matched token-for-token.
- `inspect` matched names, dtypes, shapes, and first values for every tensor in
  all three checkpoints. Cached incremental `step` logits matched full-sequence
  logits with `0` maximum absolute difference for 8 greedy steps on all three
  checkpoints.

Performance medians on the verification machine (AMD Ryzen 9 9900X), comparing
the starting commit's release binary with the final binary using the same
inputs and interleaved trials: on a synthetic 497.77 MB GPT-2-small-shaped
`F32` checkpoint (12 layers, 768 hidden, 50,257 vocabulary, 4-token prompt,
64 incremental steps, 11 trials), 9.90 ms/token versus 9.91 ms/token with a
488 MiB peak working set (the matvecs are memory-bandwidth bound, so the
allocation and trigonometry reductions are below run-to-run noise); on
`Qwen/Qwen3-0.6B` (4-token prompt, 32 steps, 5 trials), 46.85 ms/token versus
46.34 ms/token (~1.1% faster) with a 4306 MiB peak working set. Optimized and
baseline forward passes produced identical logits on the synthetic, GPT-2, and
Qwen3 samples checked.

## Scope and limits

- Supports GPT-2 and dense Llama/Qwen-family decoders that follow the Hugging
  Face layout above. Mixture-of-experts checkpoints, Mistral, unsupported
  `model_type` values, and non-default RoPE variants are rejected with explicit
  errors. `partial_rotary_factor` is parsed with exact JSON float round-tripping
  and validated as `f64` before any narrowing: exactly `1.0` is accepted at the
  top level or inside `rope_parameters`/`rope_scaling`; partial, non-positive,
  out-of-range, and non-finite values are rejected. For Qwen configs, an explicitly validated
  `layer_types` array containing only `full_attention` is accepted even with
  `use_sliding_window: true` (no layer uses a sliding window); `sliding_attention`
  layers and active sliding-window configs without an all-full-attention
  `layer_types` list are rejected. Inactive sliding-window metadata is still
  validated for type/range and `layer_types` length against
  `num_hidden_layers`. Qwen3 `attention_bias` must agree with the bias tensors
  present in every layer. Explicit `tie_word_embeddings: true` overrides a
  separate head and uses the embeddings; `tie_word_embeddings: false` requires
  `lm_head.weight`.
- Inspection commands reject non-finite input rows and computed outputs with
  row/column error messages; `inspect` previews non-finite stored values as
  labeled strings.
- Token IDs in, token IDs out: there is no tokenizer, so prompts and outputs are
  JSON arrays of integer token IDs.
- `F32`, `I32`, `F16`, and `BF16` safetensors dtypes; no quantized weights.
- The whole weights file is loaded into memory (F16/BF16 tensors are decoded to
  `f32` on load), and every generated token scores the entire vocabulary —
  model size is bounded by available RAM.
- No batching and no serving layer; the CLI exposes the forward pass as small
  inspectable commands (`inspect`, `embed`, `attn`, `block`, `logits`,
  `generate`).

## License

[Apache-2.0](LICENSE)
