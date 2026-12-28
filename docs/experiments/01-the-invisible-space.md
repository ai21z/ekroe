# 01 - The invisible space

*What happens after Enter?*

I thought I'd picked a pretty safe sentence for testing a language model.
I typed "The Capital of Greece is", hit the space bar and asked Qwen3-0.6B
to finish the sentence. It gave me `100 years`.

I'm Greek. This was news to me.

I went back to the original prompt, pressed Backspace once and ran it again.
This time I got Athens. I'd removed a space.

| What I typed | What the model added |
| --- | --- |
| `The Capital of Greece is␠` | `100 years` |
| `The Capital of Greece is` | `␠Athens. The capital` |

The notebook shows the second answer up to the first full stop. Here you
can see all four generated tokens. The `␠` symbol marks one ordinary ASCII
space. The commands below use the real space.

## What changed?

Ekroe's tokenizer splits the prompt into pieces called tokens. The model
receives a number for each piece. Both prompts start with the same five IDs.

| Token | `The` | `␠Capital` | `␠of` | `␠Greece` | `␠is` | `␠` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First run | 785 | 18374 | 315 | 24427 | 374 | 220 |
| Second run | 785 | 18374 | 315 | 24427 | 374 | |

That sixth token changes the context. Ekroe runs the prompt through all
28 layers of Qwen3-0.6B and scores the possible next tokens. I used greedy
decoding, so Ekroe picked the highest score each time.

| Step | With the trailing space | ID | Without the trailing space | ID |
| ---: | --- | ---: | --- | ---: |
| 1 | `1` | 16 | `␠Athens` | 45826 |
| 2 | `0` | 15 | `.` | 13 |
| 3 | `0` | 15 | `␠The` | 576 |
| 4 | `␠years` | 1635 | `␠capital` | 6722 |

It took four predictions to get `100 years`. On the second run, the space
came right back. I'd deleted a standalone space (220), but the model picked
`␠Athens` (45826). The space and the city share one token.

## Reproduce it

Download `model.safetensors`, `config.json` and `tokenizer.json` from
[Qwen3-0.6B BF16 at revision `c1899de`](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca).
Keep all three files together outside the repository. I used Ekroe 0.1.0.
Run the commands from the repository root and change the model path to
your directory.

The [generation settings](../../sample/tokens.json) request four greedy
tokens. Keep the capital C in `Capital` and use the raw prompt without a chat
template. Both examples add exactly one space to the first prompt.

### Windows PowerShell

```powershell
cargo build --release --locked
$ekroe = '.\target\release\ekroe.exe'
$model = 'C:\models\Qwen3-0.6B'
$text = 'The Capital of Greece is'

& $ekroe encode "$model/tokenizer.json" ($text + ' ')
& $ekroe encode "$model/tokenizer.json" $text
& $ekroe generate-text $model ($text + ' ') sample/tokens.json
& $ekroe generate-text $model $text sample/tokens.json
```

### Linux

```sh
cargo build --release --locked
ekroe=./target/release/ekroe
model="$HOME/models/Qwen3-0.6B"
text='The Capital of Greece is'

"$ekroe" encode "$model/tokenizer.json" "$text "
"$ekroe" encode "$model/tokenizer.json" "$text"
"$ekroe" generate-text "$model" "$text " sample/tokens.json
"$ekroe" generate-text "$model" "$text" sample/tokens.json
```

### Expected output

Each Ekroe command prints one JSON value. Look for the extra `220` in the first
array and the space just inside the opening quote before Athens.

```text
[785,18374,315,24427,374,220]
[785,18374,315,24427,374]
"100 years"
" Athens. The capital"
```

## Verify the predictions

The optional [verification script](verify_greece.py) checks the SHA-256
hashes of all three checkpoint files. It uses Hugging Face Tokenizers to
check the inputs and decode the IDs from Ekroe's `generate` command.
It also checks the text from `generate-text`.

NumPy independently computes the next token from the entire sequence so
far, including its own previous choices. It uses float64 arithmetic and
no KV cache. All eight greedy choices matched Ekroe, with BF16 packing
both off and on. Other prompts or checkpoints can give different results.

Use Python 3.11 or newer in an activated virtual environment. The float64
weights alone take about 4.4 GiB of RAM. Install the two packages in the
same shell you used above.

```sh
python -m pip install numpy==2.4.6 tokenizers==0.22.2
```

Ekroe's [automatic thread count](../configuration.md#benchmark-settings)
can change when you enable packing. Request four threads for both checks.

**Windows PowerShell**

```powershell
$threads = $env:EKROE_THREADS
$packing = $env:EKROE_PACK_BF16
try {
    $env:EKROE_THREADS = '4'
    foreach ($mode in '0', '1') {
        $env:EKROE_PACK_BF16 = $mode
        python docs/experiments/verify_greece.py --model "$model" --exe "$ekroe"
        if ($LASTEXITCODE -ne 0) { throw "Verification failed with packing=$mode" }
    }
} finally {
    $env:EKROE_THREADS = $threads
    $env:EKROE_PACK_BF16 = $packing
}
```

**Linux**

```sh
(
  export EKROE_THREADS=4
  for mode in 0 1; do
    EKROE_PACK_BF16=$mode \
      python docs/experiments/verify_greece.py --model "$model" --exe "$ekroe" || exit 1
  done
)
```

Each successful run ends with `All 8 greedy token IDs matched.` This checks
the predictions. On CPUs without AVX-512F and AVX-512DQ, both runs use
unpacked weights. To confirm the settings, run the
[four-thread benchmark commands](../benchmarks.md#run-it-on-another-machine).
Check for `"threads":4` in both JSON results and `"packed_bf16":false` then
`"packed_bf16":true`. If either field differs, the runs don't reproduce the
comparison below.

## How fast would you like your wrong answer?

To predict the next token the CPU has to read the weights again. I wanted
to see how much faster it could do that if I rearranged them in memory.
Ekroe's [BF16 packing](../architecture.md#cpu-execution) keeps an extra
copy of some weights in small tiles. Every weight keeps all 16 bits.

For this separate benchmark I used Qwen3-0.6B on an AMD Ryzen 9 9900X
running Windows 11. I kept the thread count at four and used a different
prompt with IDs `[125, 41, 756, 88]`. Both configurations generated the
same 32 IDs.

| Four CPU threads | Median tokens/s | Six-run range (tokens/s) | Peak RAM |
| --- | ---: | ---: | ---: |
| Packing off | 35.86 | 28.41 to 38.86 | 1,453 MiB |
| Packing on | 50.24 | 36.93 to 53.87 | 2,327 MiB |

Across six runs per setting, median decoding throughput was about 40%
higher with packing. The timer covered 32 decoding steps and excluded
model loading and prompt processing. Peak RAM included loading and rose
by 874 MiB. Packing takes time on the first prompt, so a short request
can finish sooner with packing off.

[See the four-thread comparison with llama.cpp](../benchmarks.md#four-thread-comparison-with-llamacpp)
or [try the benchmark on your CPU](../benchmarks.md#run-it-on-another-machine).

Can I give some of that RAM back and keep the decoding speed?
