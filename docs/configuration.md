# Configuration and CLI

## Using a pretrained checkpoint

Put the weights, `config.json` and `tokenizer.json` from one checkpoint
in a directory outside the repository. The GPT-2 weights take about
548 MB. To try GPT-2, run these commands from the repository root in a
Unix shell.

```sh
mkdir -p /tmp/gpt2
for file in model.safetensors config.json tokenizer.json; do
  curl -fL -o "/tmp/gpt2/$file" "https://huggingface.co/openai-community/gpt2/resolve/main/$file"
done
cargo run --release -- generate-text /tmp/gpt2 'The capital of France is' sample/tokens.json
```

For Llama and Qwen, choose a dense checkpoint with a single
`model.safetensors` file. If you use Llama or a tokenizer Ekroe doesn't
support, encode the prompt with the checkpoint's own tokenizer. Save the
IDs as a JSON array in `ids.json` and run [`generate`](../README.md#quick-start).

## Command arguments

| Command | Arguments | Output |
| --- | --- | --- |
| `encode` | `<tokenizer.json> <text> [--literal-specials]` | JSON array of token IDs |
| `decode` | `<tokenizer.json> <ids.json>` | decoded JSON string |
| `generate-text` | `<model-dir> <prompt> <tokens.json> [--literal-specials]` | generated text only, as a JSON string |
| [`run`](#successive-requests) | `<model-dir>` | one JSON reply per input line |
| `inspect` | `<model.safetensors>` | name, dtype, shape, and first values of every tensor (non-finite values appear as `"NaN"`, `"+Inf"`, `"-Inf"`) |
| `embed` | `<model.safetensors> <ids.json>` | embedding row per token ID |
| `attn` | `<model.safetensors> <config.json> <layer> <input.json>` | one layer's attention output for the given rows |
| `block` | `<model.safetensors> <config.json> <layer> <input.json>` | one transformer block's output for the given rows |
| `logits` | `<model.safetensors> <config.json> <ids.json>` | next-token logits for the last position |
| `generate` | `<model.safetensors> <config.json> <ids.json> <tokens.json>` | generated token IDs |
| `bench` | `<model.safetensors> <config.json> <ids.json> <steps>` | load time, first-prompt time, six warm prefill times and decode rates, and their medians |

Run `ekroe --help` to list the commands and `ekroe --version` to identify
the build. The short forms are `-h` and `-V`. Only `embed`, `attn` and
`block` require GPT-2. Layer numbers start at zero.

For `attn` and `block`, `input.json` is an array of rows, one per position.
Ekroe uses a buffered reader and checks each row against `n_embd` as it
arrives. For non-finite inputs or outputs, the layer commands report the
row and column. The `inspect` command labels non-finite values in the
checkpoint so the result stays valid JSON.

Ekroe stops the request if a LayerNorm or RMSNorm denominator is zero
or non-finite. This can happen even with finite inputs if a square or
the sum of squares overflows. With `run`, the next request starts with
an empty cache.

## Calling Ekroe from an app

Pass the arguments as a list so the shell never interprets the prompt.
For single requests, check the exit status first. A successful command
writes one JSON value to stdout. On failure, read the error from stderr.
Help and version output are plain text.

This Python example runs from the repository root after a release build.

```python
import json
import subprocess

result = subprocess.run(
    ["./target/release/ekroe", "generate-text", "sample", "ha ha!", "sample/tokens.json"],
    capture_output=True, check=True, encoding="utf-8",
)
print(json.loads(result.stdout))  # hahaha.
```

Each `generate` or `generate-text` call starts a new process and loads the
checkpoint again. The decode rate from `bench` excludes loading and prompt
processing.

## Successive requests

`ekroe run <model-dir>` loads `config.json` and `model.safetensors` once.
It also tries to load `tokenizer.json` once. If the tokenizer is missing
or unsupported, you can still send token IDs. Each request starts at
position zero with no conversation history.

Send one UTF-8 JSON object per line on stdin. Include `count` and exactly
one of `prompt` (text) or `ids` (an array of token IDs). The same
[generation settings](#generation-settings) apply to each request.
For text, set `literal_specials` to `true` to treat special markers as
ordinary text. For sampling, include exactly `count` values in `randoms`
on the same line. Ekroe never reads another line for random numbers.

```json
{"prompt":"ha ha!","count":2,"temperature":0.8,"top_p":0.9,"randoms":[0.1,0.7]}
```

Ekroe processes requests in order and flushes one JSON reply per line.
The `text` or `ids` field contains only the generated continuation.
Check for an `error` field first. If a request is invalid, empty or longer
than 16 MiB before the newline, Ekroe replies with one error and reads
the next line.

Close stdin to exit normally. If the model fails to load or an I/O
operation fails, Ekroe writes the error to stderr and exits with a
nonzero status.

```python
import json
import subprocess

with subprocess.Popen(
    ["./target/release/ekroe", "run", "sample"],
    stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8",
) as engine:
    for prompt in ["ha ha!", "ha", "ha ha!"]:
        print(json.dumps({"prompt": prompt, "count": 4}), file=engine.stdin, flush=True)
        reply = json.loads(engine.stdout.readline())
        print(reply)  # {'text': 'hahaha.'}, {'text': '1111'}, {'text': 'hahaha.'}
```

## Text prompts

Quote the prompt to keep the space before Hello. Both `encode` and
`decode` need only the tokenizer file.

```sh
cargo run --release -- encode /tmp/gpt2/tokenizer.json ' Hello world' | tee /tmp/gpt2/ids.json
# [18435,995]
cargo run --release -- decode /tmp/gpt2/tokenizer.json /tmp/gpt2/ids.json
# " Hello world"
```

`generate-text` reads `model.safetensors`, `config.json` and `tokenizer.json`
from the directory you supply. It uses the same [generation settings](#generation-settings)
and random numbers from stdin as `generate`. If the checkpoint has extra
output rows, Ekroe skips any ID the tokenizer can't decode.

Ekroe uses the prompt as written. If your model needs a chat template
or a start token, include it in the prompt. Generation continues for
`count` tokens even if the model emits an end token. If the last token
ends partway through a UTF-8 character, the output ends with `�`.

By default, `encode` and `generate-text` recognize special markers such as
`<|endoftext|>`. If you want to quote a marker in a prompt, append
`--literal-specials` to the command. Ekroe then treats added tokens marked
`special: true` as ordinary text. Decoding always keeps special tokens.

`decode`, `generate-text` and text requests in `run` allow up to 16 MiB of
decoded text by default.
Set `EKROE_MAX_DECODE_BYTES` to a positive integer to change the limit.
Ekroe counts UTF-8 bytes after replacing invalid sequences and before
escaping the text for JSON. If the output is too large, Ekroe returns an
error without printing partial text.

Each token needs at least one byte, so `generate-text` rejects a `count`
above the byte limit before reading stdin. After each token, it checks
whether the remaining tokens can still fit and stops if they can't.

Ekroe supports GPT-2 and Qwen byte-level BPE tokenizers with contiguous
IDs starting at zero. Qwen normalizes ordinary text to Unicode NFC.
In `added_tokens`, new tokens must have consecutive IDs in file order,
starting at the size of the base vocabulary. Entries for tokens already
in the vocabulary keep their original IDs and can appear anywhere.
Ekroe rejects duplicate symbols, conflicting IDs, unsupported splitting
rules, padding and truncation.

## Benchmark settings

`bench` loads the model once and processes the same prompt seven times.
`prompt_tokens` is the number of input IDs. `load_ms` covers the config
and weights. `first_prompt_ms` measures the first prefill, including
worker setup and any BF16 packing.

The next six trials each start with an empty KV cache. `prefill_ms` gives
the time from prompt IDs to final logits in trial order. The matching
`tokens_per_second` entries measure greedy decoding after each prefill.
`median_prefill_ms` and `median_tokens_per_second` exclude the warm-up.
Choose a positive step count that fits in the context window along with
the prompt. See [Measure prefill](benchmarks.md#measure-prefill).

Two optional environment variables control large BF16 projections for
`logits`, `generate`, `generate-text`, `run` and `bench`.

- `EKROE_PACK_BF16=1` enables lossless packing on x86-64 CPUs with
  AVX-512F and AVX-512DQ. Packing uses more RAM and adds setup time to
  the first prompt. On other CPUs, Ekroe skips packing.
- `EKROE_THREADS` sets the maximum number of threads from 1 through 8,
  including the calling thread. The default is two threads, or four with
  packing enabled on a supported CPU. Ekroe also limits the thread count
  to the number of logical processors available to the process.

The `threads` field tells you how many threads computed the last large
projection. Small models may report one thread and
`packed_bf16: false` even if you enable packing.

## Generation settings

Supply at least one token in `ids.json`. Every ID must be in the model's
vocabulary. Both samples use `[1, 2, 3]`.

Use a single JSON object in `tokens.json`. Ekroe rejects unknown or
repeated fields.

- `{"count": 4}` generates four tokens greedily.
- `{"count": 4, "temperature": 0.8, "top_p": 0.9}` samples four tokens.
  Supply `count` finite random numbers in `[0, 1)` on stdin, one per line
  for `generate` and `generate-text` or in the `randoms` array for `run`.

Omit `temperature` for greedy decoding. To sample, set it to a finite
positive number. `top_p` defaults to `1.0` and must be in `(0, 1]`.
To repeat a run, use the same model, prompt, settings and random numbers.

For a positive `count`, the prompt length plus `count - 1` must fit within
the model's position limit. The final token needs no further forward pass.
`bench` runs a forward pass for every step, so it needs the prompt length
plus `steps` positions.

Even when the model declares no position limit, Ekroe checks the sizes of
the output, sampling and key-value cache buffers before inference.
`generate` and `generate-text` reject impossible sizes before reading
random numbers from stdin. Passing these checks doesn't guarantee enough
free memory.

## How Ekroe selects a model

Ekroe checks `model_type` in `config.json` first. It accepts `gpt2`, `llama`,
`qwen`, `qwen2`, `qwen2_5`, `qwen2.5` and `qwen3`. If the field is absent,
Ekroe checks for `n_embd` first (GPT-2) and then `hidden_size` (Llama or Qwen).
It rejects unknown model types, Mistral and mixture-of-experts configs.
Keys must be unique at the top level and within each RoPE object.
The configured layer count must match the checkpoint.

If you supply `architectures`, list one class that matches the model.
Omitting the field or setting it to `null` keeps the legacy behavior.

| Class | `model_type` |
| --- | --- |
| `GPT2LMHeadModel` | `gpt2` |
| `LlamaForCausalLM` | `llama` |
| `Qwen2ForCausalLM` | `qwen2`, `qwen2_5` or `qwen2.5` |
| `Qwen3ForCausalLM` | `qwen3` |

Ekroe rejects quantized models. Use the original floating-point checkpoint
if the config sets `quantization_config`, `quantization` or `quant_method`,
or enables `load_in_4bit` or `load_in_8bit`.

When loading a model, Ekroe checks every tensor. Layer numbers start at
`0` and have no sign or leading zeros. Unexpected tensors such as
`lm_head.bias` stop the load. Use `inspect` to list the tensors even if
Ekroe can't run the model.

Ekroe supports only causal attention. Omit `is_causal` or set it to `true`.

### GPT-2

Set the embedding width, head count and layer count. You can use either
name in each row. If you supply both names, their values must match.

| Setting | GPT-2 name | Alias |
| --- | --- | --- |
| Embedding width | `n_embd` | `hidden_size` |
| Attention heads | `n_head` | `num_attention_heads` |
| Layers | `n_layer` | `num_hidden_layers` |
| Positions (optional) | `n_positions` | `max_position_embeddings` |

If you use `hidden_size` without `n_embd`, set `model_type` to `"gpt2"`.

The embedding width must be positive and divisible by the number of
heads. If you include `n_positions` or `vocab_size`, they must match the
corresponding embedding tables.
If you set `n_inner`, it must match the positive MLP intermediate width
in every layer. Omit it or use `null` to infer the width from the weights.

Ekroe uses tanh GELU (`gelu_new` or `gelu_pytorch_tanh`), LayerNorm
with epsilon `1e-5`, scaled self-attention and tied output weights.
It rejects settings that change these choices, including inverse layer
scaling, upcast attention and cross-attention.

Older GPT-2 checkpoints can include a causal mask in `h.{i}.attn.bias`.
Ekroe checks its shape and values. If the file includes `lm_head.weight`,
it must match the shape of `wte.weight`. GPT-2 always uses `wte.weight`
for output.

### Llama and Qwen

Set `hidden_size`, `num_attention_heads`, `num_hidden_layers` and
`intermediate_size`. The [Qwen3 sample](../sample/llama/config.json)
also sets an explicit `head_dim`.

The MLP uses SiLU (`silu` or `swish`) and has no biases. Each layer must
include both query and key normalization weights or neither.

`Qwen3ForCausalLM` requires both weights in every layer. If they're
missing, check that the weights and config come from the same checkpoint.
Legacy `qwen3` configs without a declared class may omit both weights in
every layer. `LlamaForCausalLM` and `Qwen2ForCausalLM` reject these weights.

`Qwen2ForCausalLM` requires biases on Q, K and V only.

| Optional field | Meaning |
| --- | --- |
| `num_key_value_heads` | Defaults to `num_attention_heads`. The query head count must be a multiple of the KV head count. |
| `head_dim` | Defaults to `hidden_size / num_attention_heads` if divisible. Must be positive and even. |
| `rms_norm_eps` | Defaults to `1e-6`. Must be finite and positive. |
| `max_position_embeddings` | Limits the number of positions the model can process. |
| `vocab_size` | Must match the number of token embeddings. |
| `attention_bias` | For `llama` and `qwen3`, `true` requires all four projection biases in every layer and `false` forbids them. If omitted, Ekroe uses `false` for a declared class and infers biases from the weights for legacy configs. |

### Output weights

By default, Ekroe uses `lm_head.weight` if present and falls back to
`model.embed_tokens.weight`. With `tie_word_embeddings: true`, Ekroe
always uses the embeddings. With `tie_word_embeddings: false`, the
checkpoint must include `lm_head.weight`.

### Rotary embeddings

Ekroe supports default RoPE with `rope_theta` set to `10000` unless overridden.
You can set it at the top level, in `rope_parameters` or in `rope_scaling`.
If you set it more than once, the values must agree. Ekroe rejects
unknown RoPE settings, conflicting type aliases and non-default variants.

Ekroe pairs each dimension in the first half of a head with the
corresponding dimension in the second half. Omit `rope_interleaved` or
set it to `false`.

A nonempty `rope_scaling` object without `rope_theta` uses the top-level
value or `10000` if you omit it. If `rope_parameters.rope_theta` differs
from that value, Ekroe rejects the config. To keep the intended value,
set `rope_theta` at the top level and remove any redundant RoPE settings.

Only `1.0` is valid for `partial_rotary_factor` in any of those locations.
Ekroe uses exact JSON float round-tripping and checks the factor and
`rope_theta` in `f64` before narrowing to `f32`. A value just below `1.0`
could otherwise round up and pass the check.

### Sliding windows

Ekroe only implements full attention. For Qwen, `use_sliding_window: true`
is valid only if `layer_types` explicitly lists `full_attention` for every
layer. Ekroe rejects `sliding_attention` layers.

Even when sliding windows are off, a supplied `sliding_window` must be a
non-negative integer and `layer_types` must have one entry per layer
(`num_hidden_layers`). For Llama, a positive `sliding_window` without an
explicit switch also counts as a request for sliding-window attention.
