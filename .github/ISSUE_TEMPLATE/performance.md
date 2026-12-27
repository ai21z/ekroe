---
name: Performance report
about: Compare speed or memory use on the same workload
labels: performance
---

## Workload

Use a public or synthetic prompt. Token IDs can reveal the original text.
Remove sensitive data from commands and output before posting.

- Both versions or commit IDs
- CPU, RAM, OS, Rust version and build flags
- Checkpoint revision, prompt IDs and token count
- Command, `EKROE_THREADS` and `EKROE_PACK_BF16`

## Results

Run both versions on the same machine with the same inputs. For decode
speed, paste the JSON from both `bench` runs. For slow startup or high
memory use, report elapsed time or peak RAM and how you measured it.

Did the generated IDs or logits change?
