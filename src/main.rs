mod config;
mod gpt2;
mod llama;
mod math;
mod model;
#[cfg(target_arch = "x86_64")]
mod packed;
mod sampling;
mod tensors;
mod tokenizer;

use std::env;
use std::fmt;
use std::fs;
use std::io::{self, BufReader, BufWriter, Write};
use std::process;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use serde::de::{self, DeserializeSeed, SeqAccess, Visitor};

use crate::config::{Gpt2Config, ModelConfig, read_config};
use crate::gpt2::{
    LayerCache, attention, block_layer, embedding_rows, validate_attention_layer,
    validate_block_layer,
};
use crate::model::{Model, generate as generate_tokens, load_model, validate_generation};
use crate::sampling::{ensure_finite_logits, read_randoms, read_tokens};
use crate::tensors::{inspect, load_tensors, tensor};
use crate::tokenizer::{Profile, Tokenizer};

fn read_ids(path: &str) -> Result<Vec<usize>> {
    let text = fs::read_to_string(path).with_context(|| format!("reading {path}"))?;
    serde_json::from_str(&text).context("ids.json must be an array of token IDs")
}

fn ensure_finite_rows(label: &str, rows: &[Vec<f32>]) -> Result<()> {
    for (row_index, row) in rows.iter().enumerate() {
        for (column_index, &value) in row.iter().enumerate() {
            if !value.is_finite() {
                bail!("{label}: row {row_index} column {column_index} is not finite ({value})");
            }
        }
    }
    Ok(())
}

struct RowsSeed {
    expected_width: usize,
}

impl<'de> DeserializeSeed<'de> for RowsSeed {
    type Value = Vec<Vec<f32>>;

    fn deserialize<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct RowsVisitor {
            expected_width: usize,
        }

        impl<'de> Visitor<'de> for RowsVisitor {
            type Value = Vec<Vec<f32>>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("an array of rows")
            }

            fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let mut rows = Vec::new();
                while let Some(row) = seq.next_element_seed(RowSeed {
                    expected_width: self.expected_width,
                    row_index: rows.len(),
                })? {
                    rows.push(row);
                }
                Ok(rows)
            }
        }

        deserializer.deserialize_seq(RowsVisitor {
            expected_width: self.expected_width,
        })
    }
}

struct RowSeed {
    expected_width: usize,
    row_index: usize,
}

impl<'de> DeserializeSeed<'de> for RowSeed {
    type Value = Vec<f32>;

    fn deserialize<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct RowVisitor {
            expected_width: usize,
            row_index: usize,
        }

        impl<'de> Visitor<'de> for RowVisitor {
            type Value = Vec<f32>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("an array of numbers")
            }

            fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let mut row = Vec::new();
                while let Some(value) = seq.next_element::<f64>()? {
                    if row.len() >= self.expected_width {
                        return Err(de::Error::custom(format!(
                            "row {} has more than {} numbers",
                            self.row_index, self.expected_width
                        )));
                    }
                    row.push(value as f32);
                }
                if row.len() != self.expected_width {
                    return Err(de::Error::custom(format!(
                        "row {} has {} numbers, expected {}",
                        self.row_index,
                        row.len(),
                        self.expected_width
                    )));
                }
                Ok(row)
            }
        }

        deserializer.deserialize_seq(RowVisitor {
            expected_width: self.expected_width,
            row_index: self.row_index,
        })
    }
}

fn read_rows(path: &str, expected_width: usize) -> Result<Vec<Vec<f32>>> {
    let file = fs::File::open(path).with_context(|| format!("reading {path}"))?;
    let mut deserializer = serde_json::Deserializer::from_reader(BufReader::new(file));
    let rows = RowsSeed { expected_width }
        .deserialize(&mut deserializer)
        .context("input.json must be an array of rows")?;
    deserializer
        .end()
        .context("input.json must be an array of rows")?;
    ensure_finite_rows("input.json", &rows)?;
    Ok(rows)
}

fn parse_layer(layer: &str) -> Result<usize> {
    layer
        .parse::<usize>()
        .with_context(|| format!("layer must be a number, got {layer}"))
}

fn read_gpt2_config(path: &str) -> Result<Gpt2Config> {
    match read_config(path)? {
        ModelConfig::Gpt2(config) => Ok(config),
        ModelConfig::Llama(_) => bail!("{path}: this command only supports GPT-2 configs"),
    }
}

fn embed(model: &str, ids_path: &str) -> Result<String> {
    let tensors = load_tensors(model)?;
    let wte = tensor(&tensors, "wte.weight")?;
    let wpe = tensor(&tensors, "wpe.weight")?;
    let ids = read_ids(ids_path)?;
    let embeddings = embedding_rows(&ids, wte, wpe)?;
    ensure_finite_rows("embed", &embeddings)?;
    serde_json::to_string(&embeddings).context("serializing embeddings to JSON")
}

fn attn(model: &str, config_path: &str, layer: &str, input_path: &str) -> Result<String> {
    let layer = parse_layer(layer)?;
    let config = read_gpt2_config(config_path)?;
    if layer >= config.n_layer {
        bail!(
            "layer {layer} is out of range for n_layer {}",
            config.n_layer
        );
    }
    let tensors = load_tensors(model)?;
    validate_attention_layer(&config, &tensors, layer)?;
    let prefix = format!("h.{layer}.attn");
    let c_attn_weight = tensor(&tensors, &format!("{prefix}.c_attn.weight"))?;
    let c_attn_bias = tensor(&tensors, &format!("{prefix}.c_attn.bias"))?;
    let c_proj_weight = tensor(&tensors, &format!("{prefix}.c_proj.weight"))?;
    let c_proj_bias = tensor(&tensors, &format!("{prefix}.c_proj.bias"))?;
    let rows = read_rows(input_path, config.n_embd)?;
    let mut cache = LayerCache::new(config.n_head)?;
    let outputs = attention(
        &rows,
        c_attn_weight,
        c_attn_bias,
        c_proj_weight,
        c_proj_bias,
        &config,
        &mut cache,
    )?;
    ensure_finite_rows("attn", &outputs)?;
    serde_json::to_string(&outputs).context("serializing attention output to JSON")
}

fn block(model: &str, config_path: &str, layer: &str, input_path: &str) -> Result<String> {
    let layer = parse_layer(layer)?;
    let config = read_gpt2_config(config_path)?;
    if layer >= config.n_layer {
        bail!(
            "layer {layer} is out of range for n_layer {}",
            config.n_layer
        );
    }
    let tensors = load_tensors(model)?;
    validate_block_layer(&config, &tensors, layer)?;
    let rows = read_rows(input_path, config.n_embd)?;
    let mut cache = LayerCache::new(config.n_head)?;
    let outputs = block_layer(&rows, &tensors, layer, &config, &mut cache)?;
    ensure_finite_rows("block", &outputs)?;
    serde_json::to_string(&outputs).context("serializing block output to JSON")
}

fn logits(model_path: &str, config_path: &str, ids_path: &str) -> Result<String> {
    let config = read_config(config_path)?;
    let tensors = load_tensors(model_path)?;
    let mut model = load_model(&config, tensors)?;
    let ids = read_ids(ids_path)?;
    let scores = model.logits(&ids)?;
    ensure_finite_logits(&scores)?;
    serde_json::to_string(&scores).context("serializing logits to JSON")
}

fn generate(
    model: &mut dyn Model,
    ids: &[usize],
    tokens_path: &str,
    output_vocab: usize,
) -> Result<Vec<usize>> {
    let tokens = read_tokens(tokens_path)?;
    validate_generation(model, ids, &tokens)?;
    let randoms = match tokens.temperature {
        Some(_) => read_randoms(tokens.count)?,
        None => Vec::new(),
    };
    generate_tokens(model, ids, &tokens, &randoms, output_vocab)
}

fn generate_ids(
    model_path: &str,
    config_path: &str,
    ids_path: &str,
    tokens_path: &str,
) -> Result<String> {
    let config = read_config(config_path)?;
    let tensors = load_tensors(model_path)?;
    let mut model = load_model(&config, tensors)?;
    let ids = read_ids(ids_path)?;
    let output_vocab = model.vocab_size();
    let generated = generate(model.as_mut(), &ids, tokens_path, output_vocab)?;
    serde_json::to_string(&generated).context("serializing generated ids to JSON")
}

fn load_decoder(path: &str) -> Result<Tokenizer> {
    let mut tokenizer = Tokenizer::load(path)?;
    if let Some(value) = env::var_os("TINFER_MAX_DECODE_BYTES") {
        tokenizer.max_decode_bytes = value
            .to_str()
            .and_then(|s| s.parse().ok())
            .filter(|&n| n > 0)
            .context("TINFER_MAX_DECODE_BYTES must be a positive integer")?;
    }
    Ok(tokenizer)
}

fn generate_text(
    dir: &str,
    prompt: &str,
    tokens_path: &str,
    literal_specials: bool,
) -> Result<String> {
    let config = read_config(&format!("{dir}/config.json"))?;
    let mut tokenizer = load_decoder(&format!("{dir}/tokenizer.json"))?;
    tokenizer.literal_specials = literal_specials;
    let expected = match &config {
        ModelConfig::Gpt2(_) => Profile::Gpt2,
        ModelConfig::Llama(c) if c.model_type.as_deref() == Some("llama") => {
            bail!("generate-text supports GPT-2 and Qwen, use generate with IDs for Llama");
        }
        ModelConfig::Llama(_) => Profile::Qwen,
    };
    if tokenizer.profile != expected {
        bail!("tokenizer.json does not match the model family in config.json");
    }
    let ids = tokenizer.encode(prompt)?;
    if ids.is_empty() {
        bail!("text prompt must contain at least one token");
    }
    let mut model = load_model(&config, load_tensors(&format!("{dir}/model.safetensors"))?)?;
    if tokenizer.vocab_size() > model.vocab_size() {
        bail!(
            "tokenizer has {} tokens but the model only has {} vocabulary rows",
            tokenizer.vocab_size(),
            model.vocab_size()
        );
    }
    let generated = generate(model.as_mut(), &ids, tokens_path, tokenizer.vocab_size())?;
    tokenizer.decode(&generated)
}

fn bench(model_path: &str, config_path: &str, ids_path: &str, steps: &str) -> Result<String> {
    let steps = steps
        .parse::<usize>()
        .ok()
        .filter(|&n| n > 0)
        .context("steps must be a positive integer")?;
    let ids = read_ids(ids_path)?;
    let start = Instant::now();
    let mut model = load_model(&read_config(config_path)?, load_tensors(model_path)?)?;
    let load_ms = start.elapsed().as_secs_f64() * 1000.0;
    if steps > model.max_positions().saturating_sub(ids.len()) {
        bail!("prompt and benchmark steps exceed the model's position limit");
    }

    let mut samples = [0.0; 6];
    let mut first_prompt_ms = 0.0;
    for trial in 0..=samples.len() {
        let start = Instant::now();
        let mut logits = model.logits(&ids)?;
        if trial == 0 {
            first_prompt_ms = start.elapsed().as_secs_f64() * 1000.0;
        }
        let start = Instant::now();
        for _ in 0..steps {
            logits = model.step(sampling::argmax(&logits)?)?;
        }
        let seconds = start.elapsed().as_secs_f64();
        ensure_finite_logits(&logits)?;
        if trial > 0 {
            if seconds == 0.0 {
                bail!("benchmark was shorter than the timer resolution, increase steps");
            }
            samples[trial - 1] = steps as f64 / seconds;
        }
    }
    let mut sorted = samples;
    sorted.sort_by(f64::total_cmp);
    let (threads, packed) = math::projection_stats();
    Ok(serde_json::json!({
        "steps": steps,
        "threads": threads,
        "packed_bf16": packed,
        "load_ms": load_ms,
        "first_prompt_ms": first_prompt_ms,
        "tokens_per_second": samples,
        "median_tokens_per_second": (sorted[2] + sorted[3]) / 2.0,
    })
    .to_string())
}

const USAGE: &str = "usage: tinfer <command> [arguments]

  inspect <model.safetensors>
  embed <model.safetensors> <ids.json>
  attn <model.safetensors> <config.json> <layer> <input.json>
  block <model.safetensors> <config.json> <layer> <input.json>
  logits <model.safetensors> <config.json> <ids.json>
  bench <model.safetensors> <config.json> <ids.json> <steps>
  generate <model.safetensors> <config.json> <ids.json> <tokens.json>
  encode <tokenizer.json> <text> [--literal-specials]
  decode <tokenizer.json> <ids.json>
  generate-text <model-dir> <prompt> <tokens.json> [--literal-specials]";

fn literal_specials(options: &[String]) -> Result<bool> {
    match options {
        [] => Ok(false),
        [flag] if flag == "--literal-specials" => Ok(true),
        _ => Err(anyhow!(USAGE)),
    }
}

fn write_text(text: &str) -> Result<()> {
    let mut out = BufWriter::new(io::stdout().lock());
    serde_json::to_writer(&mut out, text)?;
    writeln!(out)?;
    out.flush()?;
    Ok(())
}

fn run(args: &[String]) -> Result<()> {
    let json = match args.get(1).map(String::as_str) {
        Some("-h" | "--help") => Ok(USAGE.to_owned()),
        Some("encode") => match &args[2..] {
            [path, text, options @ ..] => {
                let literal = literal_specials(options)?;
                let mut tokenizer = Tokenizer::load(path)?;
                tokenizer.literal_specials = literal;
                let ids = tokenizer.encode(text)?;
                Ok(serde_json::to_string(&ids)?)
            }
            _ => Err(anyhow!(USAGE)),
        },
        Some("decode") => match &args[2..] {
            [path, ids] => return write_text(&load_decoder(path)?.decode(&read_ids(ids)?)?),
            _ => Err(anyhow!(USAGE)),
        },
        Some("generate-text") => match &args[2..] {
            [dir, prompt, tokens, options @ ..] => {
                let text = generate_text(dir, prompt, tokens, literal_specials(options)?)?;
                return write_text(&text);
            }
            _ => Err(anyhow!(USAGE)),
        },
        Some("inspect") => args.get(2).context(USAGE).and_then(|path| inspect(path)),
        Some("embed") => match (args.get(2), args.get(3)) {
            (Some(model), Some(ids)) => embed(model, ids),
            _ => Err(anyhow!(USAGE)),
        },
        Some("attn") => match (args.get(2), args.get(3), args.get(4), args.get(5)) {
            (Some(model), Some(config), Some(layer), Some(input)) => {
                attn(model, config, layer, input)
            }
            _ => Err(anyhow!(USAGE)),
        },
        Some("block") => match (args.get(2), args.get(3), args.get(4), args.get(5)) {
            (Some(model), Some(config), Some(layer), Some(input)) => {
                block(model, config, layer, input)
            }
            _ => Err(anyhow!(USAGE)),
        },
        Some("logits") => match (args.get(2), args.get(3), args.get(4)) {
            (Some(model), Some(config), Some(ids)) => logits(model, config, ids),
            _ => Err(anyhow!(USAGE)),
        },
        Some("bench") => match &args[2..] {
            [model, config, ids, steps] => bench(model, config, ids, steps),
            _ => Err(anyhow!(USAGE)),
        },
        Some("generate") => match (args.get(2), args.get(3), args.get(4), args.get(5)) {
            (Some(model), Some(config), Some(ids), Some(tokens)) => {
                generate_ids(model, config, ids, tokens)
            }
            _ => Err(anyhow!(USAGE)),
        },
        Some(other) => Err(anyhow!("unknown command {other}")),
        None => Err(anyhow!(USAGE)),
    }?;
    println!("{json}");
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if let Err(error) = run(&args) {
        eprintln!("{error:#}");
        process::exit(1);
    }
}
