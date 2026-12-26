# Configuration and CLI

## Using a pretrained checkpoint

Keep the weights and matching `config.json` together outside the repository.
For example, the GPT-2 weights take about 548 MB. These commands download
both files to `/tmp/gpt2` in a Unix shell.

```sh
mkdir -p /tmp/gpt2 && cd /tmp/gpt2
curl -L -o model.safetensors https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors
curl -L -o config.json https://huggingface.co/openai-community/gpt2/resolve/main/config.json
```

For Llama and Qwen, choose a dense checkpoint with a single `.safetensors`
file. Use the tokenizer for that checkpoint to turn your prompt into a JSON
array of integer IDs. Save the array as `ids.json` and choose the generation
settings in `tokens.json`. The [bundled examples](../README.md#quick-start)
show how to pass these files to Tinfer.

## Command arguments

| Command | Arguments | Output |
| --- | --- | --- |
| `inspect` | `<model.safetensors>` | name, dtype, shape, and first values of every tensor (non-finite values appear as `"NaN"`, `"+Inf"`, `"-Inf"`) |
| `embed` | `<model.safetensors> <ids.json>` | embedding row per token ID |
| `attn` | `<model.safetensors> <config.json> <layer> <input.json>` | one layer's attention output for the given rows |
| `block` | `<model.safetensors> <config.json> <layer> <input.json>` | one transformer block's output for the given rows |
| `logits` | `<model.safetensors> <config.json> <ids.json>` | next-token logits for the last position |
| `generate` | `<model.safetensors> <config.json> <ids.json> <tokens.json>` | generated token IDs |
| `bench` | `<model.safetensors> <config.json> <ids.json> <steps>` | loading and first-prompt times, six decode rates and their median |

Run `tinfer -h` or `tinfer --help` to list the commands. Only `embed`,
`attn` and `block` require GPT-2. Layer numbers start at zero.

For `attn` and `block`, `input.json` is an array of rows, one per position.
Tinfer uses a buffered reader and checks each row against `n_embd` as it
arrives. For non-finite inputs or outputs, the layer commands report the
row and column. The `inspect` command labels non-finite values in the
checkpoint so the result stays valid JSON.

## Benchmark settings

`bench` runs one warm-up and six timed trials using greedy decoding.
Each trial starts with the same prompt. Timing begins after Tinfer has
processed it. Choose a positive step count that fits in the model's
context window along with the prompt. See [CPU benchmarks](benchmarks.md)
for examples.

Two optional environment variables control large BF16 projections for
`logits`, `generate` and `bench`.

- `TINFER_PACK_BF16=1` enables lossless packing on x86-64 CPUs with
  AVX-512F and AVX-512DQ. The first prompt takes longer and uses more RAM.
  Leave it off for short requests. On other CPUs, Tinfer skips packing.
- `TINFER_THREADS` sets the maximum number of threads from 1 through 8,
  including the calling thread. The default is two threads, or four with
  packing enabled on a supported CPU. Tinfer also limits the thread count
  to the number of logical processors available to the process.

Check `threads` and `packed_bf16` in the benchmark output. Small models
may use just one thread and skip packing even if you enable it.

## Generation settings

The prompt in `ids.json` must contain at least one ID from the model's
vocabulary. For example, both samples use `[1, 2, 3]`.

Choose how to decode in `tokens.json`.

- `{"count": 4}` generates four tokens greedily.
- `{"count": 4, "temperature": 0.8, "top_p": 0.9}` samples four tokens.
  Supply `count` finite random numbers in `[0, 1)` on stdin, one per line.

Omit `temperature` for greedy decoding. To sample, set it to a finite
positive number. `top_p` defaults to `1.0` and must be in `(0, 1]`.
Reusing the same random numbers lets you repeat a run with the same model,
prompt and settings.

For a positive `count`, the prompt length plus `count - 1` must fit within
the model's position limit. The final token needs no further forward pass.

## How Tinfer selects a model

Tinfer checks `model_type` in `config.json` first. It accepts `gpt2`, `llama`,
`qwen`, `qwen2`, `qwen2_5`, `qwen2.5` and `qwen3`. If the field is absent,
Tinfer checks for `n_embd` first (GPT-2) and then `hidden_size` (Llama or Qwen).
It rejects unknown model types, Mistral and mixture-of-experts configs.

### GPT-2

Set `n_embd`, `n_head` and `n_layer`. The embedding width must be positive
and divisible by the number of heads. If you include `n_positions` or
`vocab_size`, they must match the corresponding embedding tables.

### Llama and Qwen

Set `hidden_size`, `num_attention_heads`, `num_hidden_layers` and
`intermediate_size`. The [Qwen3 sample](../sample/llama/config.json)
also sets an explicit `head_dim`.

| Optional field | Meaning |
| --- | --- |
| `num_key_value_heads` | Defaults to `num_attention_heads`. The query head count must be a multiple of the KV head count. |
| `head_dim` | Defaults to `hidden_size / num_attention_heads` if divisible. Must be positive and even. |
| `rms_norm_eps` | Defaults to `1e-6`. Must be finite and positive. |
| `max_position_embeddings` | Limits the number of positions the model can process. |
| `vocab_size` | Must match the number of token embeddings. |
| `attention_bias` | For Qwen3, this flag must agree with the projection biases in every layer. |

### Output weights

By default, Tinfer uses `lm_head.weight` if present and falls back to
`model.embed_tokens.weight`. With `tie_word_embeddings: true`, Tinfer
always uses the embeddings. With `tie_word_embeddings: false`, the
checkpoint must include `lm_head.weight`.

### Rotary embeddings

Tinfer supports default RoPE with `rope_theta` set to `10000` unless overridden.
You can set it at the top level, in `rope_parameters` or in `rope_scaling`.
If you set it more than once, the values must agree. Tinfer rejects
unknown RoPE settings, conflicting type aliases and non-default variants.

Only `1.0` is valid for `partial_rotary_factor` in any of those locations.
Tinfer uses exact JSON float round-tripping and checks the factor and
`rope_theta` in `f64` before narrowing to `f32`. A value just below `1.0`
could otherwise round up and pass the check.

### Sliding windows

Tinfer only implements full attention. For Qwen, `use_sliding_window: true`
is valid only if `layer_types` explicitly lists `full_attention` for every
layer. Tinfer rejects `sliding_attention` layers.

Even when sliding windows are off, a supplied `sliding_window` must be a
non-negative integer and `layer_types` must have one entry per layer
(`num_hidden_layers`). For Llama, a positive `sliding_window` without an
explicit switch also counts as a request for sliding-window attention.
