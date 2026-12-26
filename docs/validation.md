# Validation

## Local checks

Tinfer requires Rust 1.101.0 or newer. The repository's `rust-toolchain.toml`
pins 1.101.0 and includes `rustfmt` and `clippy`. CI tests 1.101.0 and
also runs on the latest stable release when the versions differ.

```sh
cargo build --release
./target/release/tinfer --help
cargo test
```

Unit tests cover both model families, config detection and validation,
math kernels, the shared generation loop and sampling when many tokens
have equal probability. Cache tests compare step-by-step decoding with
full forward passes and check when a model can start or continue a sequence.

The BF16 tests compare compact weights with their exact `f32` equivalents.
They cover tied and untied output heads, odd row counts and unaligned data.
Packing tests check compressed and uncompressed tiles, row ranges and
recovery from worker failure. On compatible AVX-512 CPUs, they also check
that scores match exactly.

The safetensors tests cover dtypes, alignment, duplicate keys and fields,
metadata, range coverage, shapes and bounds. The CLI tests in `tests/cli.rs`
run the binary against `sample/` and `sample/llama/`.

## Sample logits

The GPT-2 model in `sample/` has random weights, 8-dimensional embeddings,
2 heads, 1 layer and a 12-token vocabulary.

```sh
cargo run --release -- logits sample/model.safetensors sample/config.json sample/ids.json
# [-0.004482819,0.07773431,-0.019233413,0.07343622,0.0706746,-0.006751338,-0.035331942,0.04374883,-0.11800191,-0.14339525,0.018103,0.033231378]
```

The two-layer Qwen3-style model in `sample/llama/` uses RMSNorm, half-split
RoPE with `head_dim` 4, grouped-query attention and SwiGLU. The sample
includes q/k/v/o projection biases, q/k norms and a separate `lm_head`.

```sh
cargo run --release -- logits sample/llama/model.safetensors sample/llama/config.json sample/llama/ids.json
# [-2.4824624,-3.378154,0.14083329,-0.084011175,-0.4033228,-2.804176,-1.4524046,-0.9104563,-0.48396945,-1.5194889,-2.5378606,-1.5331166]
```

For the generated IDs, see the [quick start](../README.md#quick-start).

## Reference checks

### Tokenizers

Tinfer matched Hugging Face `tokenizers` 0.22.2 exactly on 45 encoding
and 9 decoding cases per checkpoint. Both implementations used the
same `tokenizer.json` files for `openai-community/gpt2`, `Qwen/Qwen2.5-0.5B`
and `Qwen/Qwen3-0.6B`. Both kept special tokens when decoding.

The inputs included whitespace, decomposed accents, emoji, special
tokens and multilingual text. Tinfer switches merge algorithms above
32 bytes, so the checks included 31-, 32- and 33-byte chunks as well as
uninterrupted runs of up to 8,192 bytes.

Five more prompts per checkpoint contained special markers. Each ran
once with the defaults and once with `--literal-specials`. For the second
run, Tinfer matched Hugging Face with `encode_special_tokens = true`.
Separate fixtures checked overlapping added tokens, NFC matching and
ByteLevel decoding when a character spans several added tokens.

The tokenizer tests also check merges across the boundary between IDs
255 and 256. They put the higher ID on the left, on the right and on
both sides of a pair to exercise the switch from the lookup table to
the hash map.

The Qwen normalization tests cover two sequences that newer Unicode
tables compose into single characters. They are U+105D2 followed by
U+0307 and U+11384 followed by U+113BB. Composition changes the token
IDs, so recheck both against the reference before upgrading the
normalization dependency.

On Qwen3-0.6B, a separate check used Hugging Face to encode the prompt
and decode the output of Tinfer's ID-based `generate`. The eight-token
continuations matched `generate-text` for two greedy prompts and one
sampled Greek prompt using the same random numbers.

Qwen3-0.6B has 151,936 output rows, but its tokenizer can decode only
151,669 IDs. With the prompt "The capital of France is", temperature 2
and random value 0.9737751895570158, ID-based generation selected
padded ID 151680. Text generation skipped the padding and returned
"CAD", matching an independent calculation over the decodable scores.
The CLI test reproduces this case with 12 rows and an 11-token vocabulary.

### Forward passes

The maximum absolute difference between Tinfer and an independent NumPy
implementation of the Llama/Qwen forward pass was about `2e-6` on the
`sample/llama/` logits. The NumPy implementation used float64.

The pretrained checkpoint comparisons below ran outside the repository,
separately from `cargo test`. The reference used Hugging Face Transformers
5.27.1 and PyTorch 2.16.0+cpu in float32.

| Checkpoint | Weights | Prompt lengths in tokens | Maximum absolute logit difference | Maximum relative error |
| --- | --- | --- | --- | --- |
| `openai-community/gpt2` | `F32`, 160 tensors | 1, 8, 33, 129 | `4.2e-5` to `1.75e-4` | `1.6e-6` |
| `Qwen/Qwen3-0.6B` | `BF16`, 311 tensors | 1, 8, 33, 129 | `3.4e-5` to `6.3e-5` | `3.8e-6` |
| `Qwen/Qwen2.5-0.5B` | `BF16`, 290 tensors | 1, 8, 33 | `9.2e-5` to `2.67e-4` | `2.2e-5` |

Tinfer and the reference agreed on the top-1 prediction for every prompt.
The top-5 sets also matched (5/5 overlap). Greedy generation matched token
for token. The GPT-2 runs generated 8 tokens for the 1-, 8-
and 33-token prompts and 4 for the 129-token prompt. GPT-2's `embed` output
matched the reference embeddings exactly.

On all three checkpoints, `inspect` matched every tensor's name, dtype,
shape and first values. Across 8 greedy steps, the maximum absolute
difference between cached `step` logits and full-sequence logits was `0`.
