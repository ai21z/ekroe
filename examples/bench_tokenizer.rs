#[path = "../src/tokenizer/mod.rs"]
mod tokenizer;

use std::env;
use std::hint::black_box;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use tokenizer::Tokenizer;

fn measure<T>(label: &str, iterations: usize, mut run: impl FnMut() -> Result<T>) -> Result<()> {
    black_box(run()?);
    let mut samples = [0.0; 11];
    for sample in &mut samples {
        let start = Instant::now();
        for _ in 0..iterations {
            black_box(run()?);
        }
        *sample = start.elapsed().as_secs_f64() * 1e6 / iterations as f64;
    }
    samples.sort_by(f64::total_cmp);
    println!(
        "{label:<18} {:>11.3} {:>11.3} {:>11.3}",
        samples[5], samples[0], samples[10]
    );
    Ok(())
}

fn cases() -> Vec<(&'static str, String, usize)> {
    let mut seed = 171u32;
    let letters: String = (0..8192)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            char::from(b'a' + ((seed >> 16) % 26) as u8)
        })
        .collect();
    let mixed = (0..120)
        .map(|i| {
            format!(
                "Order {i}: Send the latest version to 東京 on Tuesday. Η απάντηση είναι café 👋.\n"
            )
        })
        .collect();
    vec![
        ("single", "a".into(), 30000),
        ("greeting", "Hello world".into(), 12000),
        ("prompt", "The capital of France is".into(), 6000),
        ("contraction", "we've got 4".into(), 6000),
        ("special", "Hello<|endoftext|> there".into(), 5000),
        ("Greek", "Ο ουρανός είναι".into(), 5000),
        ("prose", "The first train leaves at eight. I'll bring the tickets, so wait for me at the station.\n".repeat(120), 10),
        ("multilingual", mixed, 10),
        ("Rust", include_str!("../src/sampling.rs").replace("\r\n","\n"), 10),
        ("letters-32", letters[..32].into(), 2000),
        ("letters-64", letters[..64].into(), 1000),
        ("letters-1024", letters[..1024].into(), 10),
        ("letters-4096", letters[..4096].into(), 3),
        ("letters-8192", letters, 2),
        ("repeated-8192", "a".repeat(8192), 50),
    ]
}

fn main() -> Result<()> {
    let path = env::args()
        .nth(1)
        .context("expected a full GPT-2 or Qwen tokenizer.json path")?;
    let tok = Tokenizer::load(&path)?;
    let inputs = cases();
    for (name, text, _) in &inputs {
        let ids = tok
            .encode(text, false)
            .with_context(|| format!("encoding {name}"))?;
        ensure!(tok.decode(&ids)? == *text, "round trip failed for {name}");
    }
    println!(
        "{} tokens, microseconds per call, 11 trials",
        tok.vocab_size()
    );
    println!(
        "{:<18} {:>11} {:>11} {:>11}",
        "operation", "median", "min", "max"
    );
    measure("load + drop", 1, || Tokenizer::load(&path))?;
    for (name, text, iterations) in inputs {
        measure(name, iterations, || tok.encode(black_box(&text), false))?;
        if matches!(name, "prompt" | "Rust") {
            let ids = tok.encode(&text, false)?;
            let (label, runs) = if name == "prompt" {
                ("decode short", 12000)
            } else {
                ("decode Rust", 300)
            };
            measure(label, runs, || tok.decode(black_box(&ids)))?;
        }
    }
    Ok(())
}
