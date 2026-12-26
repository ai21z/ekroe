mod config;
mod gpt2;
mod llama;
mod math;
mod model;
mod sampling;
mod tensors;

use std::env;
use std::fs;
use std::process;

use anyhow::{Context, Result, anyhow, bail};

use crate::config::{Gpt2Config, ModelConfig, read_config};
use crate::gpt2::{
    LayerCache, attention, block_layer, embedding_rows, validate_attention_layer,
    validate_block_layer,
};
use crate::model::{generate as generate_tokens, load_model, validate_generation};
use crate::sampling::{ensure_finite_logits, read_randoms, read_tokens};
use crate::tensors::{inspect, load_tensors, tensor};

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

fn read_rows(path: &str) -> Result<Vec<Vec<f32>>> {
    let text = fs::read_to_string(path).with_context(|| format!("reading {path}"))?;
    let rows: Vec<Vec<f64>> =
        serde_json::from_str(&text).context("input.json must be an array of rows")?;
    let rows: Vec<Vec<f32>> = rows
        .into_iter()
        .map(|row| row.into_iter().map(|value| value as f32).collect())
        .collect();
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
    let rows = read_rows(input_path)?;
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
    let rows = read_rows(input_path)?;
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
    model_path: &str,
    config_path: &str,
    ids_path: &str,
    tokens_path: &str,
) -> Result<String> {
    let config = read_config(config_path)?;
    let tensors = load_tensors(model_path)?;
    let mut model = load_model(&config, tensors)?;
    let ids = read_ids(ids_path)?;
    let tokens = read_tokens(tokens_path)?;
    validate_generation(model.as_ref(), &ids, &tokens)?;
    let randoms = match tokens.temperature {
        Some(_) => read_randoms(tokens.count)?,
        None => Vec::new(),
    };
    let generated = generate_tokens(model.as_mut(), &ids, &tokens, &randoms)?;
    serde_json::to_string(&generated).context("serializing generated ids to JSON")
}

const USAGE: &str = "usage: inspect <model.safetensors> | embed <model.safetensors> <ids.json> | attn <model.safetensors> <config.json> <layer> <input.json> | block <model.safetensors> <config.json> <layer> <input.json> | logits <model.safetensors> <config.json> <ids.json> | generate <model.safetensors> <config.json> <ids.json> <tokens.json>";

fn main() {
    let args: Vec<String> = env::args().collect();
    let result = match args.get(1).map(String::as_str) {
        Some("-h" | "--help") => {
            println!("{USAGE}");
            return;
        }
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
        Some("generate") => match (args.get(2), args.get(3), args.get(4), args.get(5)) {
            (Some(model), Some(config), Some(ids), Some(tokens)) => {
                generate(model, config, ids, tokens)
            }
            _ => Err(anyhow!(USAGE)),
        },
        Some(other) => Err(anyhow!("unknown command {other}")),
        None => Err(anyhow!(USAGE)),
    };
    match result {
        Ok(json) => println!("{json}"),
        Err(error) => {
            eprintln!("{error:#}");
            process::exit(1);
        }
    }
}
