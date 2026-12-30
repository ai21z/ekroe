# Validation

## Local checks

Ekroe requires Rust 1.101.0 or newer. The repository's `rust-toolchain.toml`
pins 1.101.0 and includes `rustfmt` and `clippy`. CI runs on Windows
and Linux. Both platforms also test the latest stable release when it
differs from the pinned version.

```sh
cargo fmt --all --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
cargo test --release --locked
cargo build --release --locked
./target/release/ekroe --version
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

## Sample commands

Run these commands from the repository root. Both models are included.
To use a release binary, open the extracted folder and replace
`cargo run --release --locked --` with `./ekroe` on Linux or
`.\ekroe.exe` in Windows PowerShell.

### GPT-2

Encode `ha ha!`, then generate four tokens from the same prompt.
The third command reads the prompt IDs from `sample/ids.json`.

```sh
cargo run --release --locked -- encode sample/tokenizer.json 'ha ha!'
cargo run --release --locked -- generate-text sample 'ha ha!' sample/tokens.json
cargo run --release --locked -- generate sample/model.safetensors sample/config.json sample/ids.json sample/tokens.json
```

Each command prints one JSON value. The generation commands print only
the new text or IDs.

```text
[1,2,3]
"hahaha."
[1,1,1,4]
```

### Qwen3

The two-layer Qwen3-style sample in `sample/llama/` takes the same
prompt IDs. The [quick start](../README.md#quick-start) uses the
pretrained Qwen3-0.6B checkpoint.

```sh
cargo run --release --locked -- generate sample/llama/model.safetensors sample/llama/config.json sample/llama/ids.json sample/llama/tokens.json
```

```json
[2,4,4,4]
```

### Independent requests

Start the GPT-2 sample with `run` (v0.2.0 or later).

```sh
cargo run --release --locked -- run sample
```

Send the same prompt as text and as IDs, with an invalid request in between.

```jsonl
{"prompt":"ha ha!","count":4}
{"count":4}
{"ids":[1,2,3],"count":4}
```

Ekroe reports the missing input on the second line and answers the third
request without reloading the model. Close stdin to exit.

```jsonl
{"text":"hahaha."}
{"error":"supply exactly one of prompt or ids"}
{"ids":[1,1,1,4]}
```

## Sample logits

The GPT-2 model in `sample/` has random weights, 8-dimensional embeddings,
2 heads, 1 layer and a 12-token vocabulary.

```sh
cargo run --release --locked -- logits sample/model.safetensors sample/config.json sample/ids.json
```

```json
[-0.004482819,0.07773431,-0.019233413,0.07343622,0.0706746,-0.006751338,-0.035331942,0.04374883,-0.11800191,-0.14339525,0.018103,0.033231378]
```

The two-layer Qwen3-style model in `sample/llama/` uses RMSNorm, half-split
RoPE with `head_dim` 4, grouped-query attention and SwiGLU. The sample
includes q/k/v/o projection biases, q/k norms and a separate `lm_head`.

```sh
cargo run --release --locked -- logits sample/llama/model.safetensors sample/llama/config.json sample/llama/ids.json
```

```json
[-2.4824624,-3.378154,0.14083329,-0.084011175,-0.4033228,-2.804176,-1.4524046,-0.9104563,-0.48396945,-1.5194889,-2.5378606,-1.5331166]
```

## Reference checks

### Qwen3 and the trailing space

[The invisible space](experiments/01-the-invisible-space.md) uses two raw
prompts that differ by one ASCII space. The [verification script](experiments/verify_greece.py)
checks the pinned Qwen3-0.6B files, then compares Ekroe's tokenization and
decoded text with Hugging Face Tokenizers 0.22.2. NumPy 2.4.6 independently
recomputes the full prefix in float64 before each prediction.

Release builds of [`1832951`](https://github.com/ai21z/ekroe/commit/1832951d9b4ea4eaa346e374b4ed68383cc684e4)
matched all eight greedy choices on Windows x64 and Linux x64 (Ubuntu
under WSL 2). The IDs were identical with BF16 packing off and on.

[Run this check on Windows or Linux](experiments/01-the-invisible-space.md#verify-the-predictions)
separately from `cargo test`. The [forward pass comparisons](#forward-passes)
below also measure logit differences on other prompts.

### Independent requests with Qwen3

[The second prompt](experiments/02-the-second-prompt.md) checks that
`ekroe run` can reuse the weights while each request starts at position
zero. On Windows x64 and Linux x64 (Ubuntu under WSL2), the
[verifier](experiments/verify_requests.py) matched all eight NumPy
choices for the Greece prompts. It compared a longer prompt and
sampling with fixed random numbers against fresh Ekroe processes.

On each platform, Ekroe passed 14 requests and three decoder checks
with BF16 packing off and again with it on. After hitting a 10-byte
limit mid-reply, Ekroe answered the next text and ID requests correctly.

[Verify request isolation](experiments/02-the-second-prompt.md#verify-request-isolation)
or [replay the benchmark](experiments/02-the-second-prompt.md#replay-the-results).
The timed requests used fresh unpacked Ekroe outputs as their reference.

### Tokenizers

Ekroe matched Hugging Face `tokenizers` 0.22.2 exactly on 45 encoding
and 9 decoding cases per checkpoint. Both implementations used the
same `tokenizer.json` files for `openai-community/gpt2`, `Qwen/Qwen2.5-0.5B`
and `Qwen/Qwen3-0.6B`. Both kept special tokens when decoding.

The inputs included whitespace, decomposed accents, emoji, special
tokens and multilingual text. Ekroe switches merge algorithms above
32 bytes, so the checks included 31-, 32- and 33-byte chunks as well as
uninterrupted runs of up to 8,192 bytes.

Five more prompts per checkpoint contained special markers. Each ran
once with the defaults and once with `--literal-specials`. For the second
run, Ekroe matched Hugging Face with `encode_special_tokens = true`.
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
and decode the output of Ekroe's ID-based `generate`. The eight-token
continuations matched `generate-text` for two greedy prompts and one
sampled Greek prompt using the same random numbers.

To repeat the greedy check, use the [benchmark checkpoint](benchmarks.md#hardware-and-method)
and its `tokenizer.json`. Set `count` to 8 and omit temperature. Pass
`The capital of France is` without a chat template. The Windows release
binary returned the results below with BF16 packing both off and on.

| Command | Expected JSON |
| --- | --- |
| `encode` | `[785,6722,315,9625,374]` |
| `generate` | `[12095,13,576,6722,315,15344,374,21718]` |
| `generate-text` | `" Paris. The capital of Italy is Rome"` |

Qwen3-0.6B has 151,936 output rows, but its tokenizer can decode only
151,669 IDs. With the prompt "The capital of France is", temperature 2
and random value 0.9737751895570158, ID-based generation selected
padded ID 151680. Text generation skipped the padding and returned
"CAD", matching an independent calculation over the decodable scores.
The CLI test reproduces this case with 12 rows and an 11-token vocabulary.

### Forward passes

An independent NumPy implementation ran the Llama/Qwen forward pass
in float64. The largest absolute difference from Ekroe's logits on
`sample/llama/` was about `2e-6`.

The pretrained checkpoint comparisons ran outside the repository,
separately from `cargo test`. The reference used Hugging Face Transformers
5.27.1 and PyTorch 2.16.0+cpu in float32.

| Checkpoint | Weights | Prompt lengths in tokens | Maximum absolute logit difference | Maximum relative error |
| --- | --- | --- | --- | --- |
| `openai-community/gpt2` | `F32`, 160 tensors | 1, 8, 33, 129 | `4.2e-5` to `1.75e-4` | `1.6e-6` |
| `Qwen/Qwen3-0.6B` | `BF16`, 311 tensors | 1, 8, 33, 129 | `3.4e-5` to `6.3e-5` | `3.8e-6` |
| `Qwen/Qwen2.5-0.5B` | `BF16`, 290 tensors | 1, 8, 33 | `9.2e-5` to `2.67e-4` | `2.2e-5` |

For every prompt, Ekroe and the reference picked the same top-1 token
and the same top-5 set (5/5 overlap). Greedy generation matched token
for token. The GPT-2 runs generated 8 tokens for the 1-, 8- and 33-token
prompts and 4 for the 129-token prompt. GPT-2's `embed` output matched
the reference embeddings exactly.

On all three checkpoints, `inspect` matched every tensor's name, dtype,
shape and first values. Across 8 greedy steps, the maximum absolute
difference between cached `step` logits and full-sequence logits was `0`.
