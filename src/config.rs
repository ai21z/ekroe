use std::fs;

use anyhow::{Context, Result, bail};

#[derive(Debug, Clone, serde::Deserialize)]
pub struct Gpt2Config {
    pub n_embd: usize,
    pub n_head: usize,
    pub n_layer: usize,
    #[serde(default)]
    pub n_positions: Option<usize>,
    #[serde(default)]
    pub vocab_size: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct LlamaConfig {
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    pub vocab_size: Option<usize>,
    pub max_position_embeddings: Option<usize>,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub tie_word_embeddings: Option<bool>,
}

#[derive(Debug, Clone)]
pub enum ModelConfig {
    Gpt2(Gpt2Config),
    Llama(LlamaConfig),
}

#[derive(serde::Deserialize)]
struct RawLlamaConfig {
    hidden_size: usize,
    num_attention_heads: usize,
    #[serde(default)]
    num_key_value_heads: Option<usize>,
    num_hidden_layers: usize,
    intermediate_size: usize,
    #[serde(default)]
    vocab_size: Option<usize>,
    #[serde(default)]
    max_position_embeddings: Option<usize>,
    #[serde(default)]
    head_dim: Option<usize>,
    #[serde(default = "default_rms_norm_eps")]
    rms_norm_eps: f32,
    #[serde(default)]
    rope_theta: Option<f32>,
    #[serde(default)]
    rope_scaling: Option<serde_json::Value>,
    #[serde(default)]
    rope_parameters: Option<serde_json::Value>,
    #[serde(default)]
    tie_word_embeddings: Option<bool>,
}

fn default_rms_norm_eps() -> f32 {
    1e-6
}

const GPT2_MODEL_TYPES: [&str; 1] = ["gpt2"];
const LLAMA_MODEL_TYPES: [&str; 7] = [
    "llama", "qwen", "qwen2", "qwen2_5", "qwen2.5", "qwen3", "mistral",
];
const MOE_KEYS: [&str; 7] = [
    "num_experts",
    "num_local_experts",
    "num_experts_per_tok",
    "moe_intermediate_size",
    "shared_expert_intermediate_size",
    "n_routed_experts",
    "n_shared_experts",
];

pub fn parse_config(text: &str) -> Result<ModelConfig> {
    let value: serde_json::Value =
        serde_json::from_str(text).context("config.json is not valid JSON")?;
    let model_type = value
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        .map(str::to_ascii_lowercase);
    if let Some(model_type) = &model_type {
        reject_moe(&value, Some(model_type))?;
        if GPT2_MODEL_TYPES.contains(&model_type.as_str()) {
            let config: Gpt2Config = serde_json::from_value(value).context(
                "config.json is not a valid GPT-2 config (needs n_embd, n_head, n_layer)",
            )?;
            validate_gpt2(&config)?;
            return Ok(ModelConfig::Gpt2(config));
        }
        if LLAMA_MODEL_TYPES.contains(&model_type.as_str()) {
            let raw: RawLlamaConfig = serde_json::from_value(value).context(
                "config.json is not a valid Llama/Qwen config (needs hidden_size, num_attention_heads, num_hidden_layers, intermediate_size)",
            )?;
            return Ok(ModelConfig::Llama(resolve_llama(raw)?));
        }
        bail!(
            "config.json: unsupported model_type {model_type:?}; supported model types: gpt2, llama, qwen2, qwen3, mistral"
        );
    }
    reject_moe(&value, None)?;
    if value.get("n_embd").is_some() {
        let config: Gpt2Config = serde_json::from_value(value)
            .context("config.json is not a valid GPT-2 config (needs n_embd, n_head, n_layer)")?;
        validate_gpt2(&config)?;
        Ok(ModelConfig::Gpt2(config))
    } else if value.get("hidden_size").is_some() {
        let raw: RawLlamaConfig = serde_json::from_value(value).context(
            "config.json is not a valid Llama/Qwen config (needs hidden_size, num_attention_heads, num_hidden_layers, intermediate_size)",
        )?;
        Ok(ModelConfig::Llama(resolve_llama(raw)?))
    } else {
        bail!(
            "config.json: cannot detect architecture (expected n_embd for GPT-2 or hidden_size for Llama/Qwen)"
        )
    }
}

pub fn read_config(path: &str) -> Result<ModelConfig> {
    let text = fs::read_to_string(path).with_context(|| format!("reading {path}"))?;
    parse_config(&text)
}

fn reject_moe(value: &serde_json::Value, model_type: Option<&str>) -> Result<()> {
    if let Some(model_type) = model_type
        && (model_type.contains("moe") || model_type == "mixtral")
    {
        bail!(
            "config.json: mixture-of-experts models ({model_type}) are not supported; only dense decoders are"
        );
    }
    if let Some(object) = value.as_object() {
        for key in MOE_KEYS {
            if object.get(key).is_some_and(|value| !value.is_null()) {
                bail!(
                    "config.json: mixture-of-experts models ({key} is set) are not supported; only dense decoders are"
                );
            }
        }
    }
    Ok(())
}

fn validate_gpt2(config: &Gpt2Config) -> Result<()> {
    if config.n_embd == 0 {
        bail!("n_embd must be greater than 0");
    }
    if config.n_head == 0 || !config.n_embd.is_multiple_of(config.n_head) {
        bail!(
            "n_embd {} must be divisible by n_head {}",
            config.n_embd,
            config.n_head
        );
    }
    Ok(())
}

fn resolve_llama(raw: RawLlamaConfig) -> Result<LlamaConfig> {
    if raw.hidden_size == 0 {
        bail!("config.json: hidden_size must be greater than 0");
    }
    if raw.intermediate_size == 0 {
        bail!("config.json: intermediate_size must be greater than 0");
    }
    if raw.num_attention_heads == 0 {
        bail!("config.json: num_attention_heads must be greater than 0");
    }
    let head_dim = match raw.head_dim {
        Some(head_dim) => head_dim,
        None => {
            if !raw.hidden_size.is_multiple_of(raw.num_attention_heads) {
                bail!(
                    "config.json: hidden_size {} must be divisible by num_attention_heads {} (or set head_dim)",
                    raw.hidden_size,
                    raw.num_attention_heads
                );
            }
            raw.hidden_size / raw.num_attention_heads
        }
    };
    if head_dim == 0 || !head_dim.is_multiple_of(2) {
        bail!("config.json: head_dim must be an even number greater than 0, got {head_dim}");
    }
    let num_key_value_heads = raw.num_key_value_heads.unwrap_or(raw.num_attention_heads);
    if num_key_value_heads == 0 || !raw.num_attention_heads.is_multiple_of(num_key_value_heads) {
        bail!(
            "config.json: num_attention_heads {} must be divisible by num_key_value_heads {num_key_value_heads}",
            raw.num_attention_heads
        );
    }
    raw.num_attention_heads
        .checked_mul(head_dim)
        .context("config.json: num_attention_heads * head_dim overflows usize")?;
    num_key_value_heads
        .checked_mul(head_dim)
        .context("config.json: num_key_value_heads * head_dim overflows usize")?;
    if !raw.rms_norm_eps.is_finite() || raw.rms_norm_eps <= 0.0 {
        bail!(
            "config.json: rms_norm_eps must be a positive number, got {}",
            raw.rms_norm_eps
        );
    }
    let rope_theta = resolve_rope_theta(&raw)?;
    Ok(LlamaConfig {
        hidden_size: raw.hidden_size,
        num_attention_heads: raw.num_attention_heads,
        num_key_value_heads,
        num_hidden_layers: raw.num_hidden_layers,
        intermediate_size: raw.intermediate_size,
        vocab_size: raw.vocab_size,
        max_position_embeddings: raw.max_position_embeddings,
        head_dim,
        rms_norm_eps: raw.rms_norm_eps,
        rope_theta,
        tie_word_embeddings: raw.tie_word_embeddings,
    })
}

fn resolve_rope_theta(raw: &RawLlamaConfig) -> Result<f32> {
    let mut theta = raw.rope_theta;
    resolve_rope_object(raw.rope_parameters.as_ref(), "rope_parameters", &mut theta)?;
    resolve_rope_object(raw.rope_scaling.as_ref(), "rope_scaling", &mut theta)?;
    let theta = theta.unwrap_or(10_000.0);
    if !theta.is_finite() || theta <= 0.0 {
        bail!("config.json: rope_theta must be a positive number, got {theta}");
    }
    Ok(theta)
}

fn resolve_rope_object(
    value: Option<&serde_json::Value>,
    field: &str,
    theta: &mut Option<f32>,
) -> Result<()> {
    let Some(value) = value else {
        return Ok(());
    };
    if value.is_null() {
        return Ok(());
    }
    let object = value
        .as_object()
        .with_context(|| format!("config.json: {field} must be an object"))?;
    if object.is_empty() {
        return Ok(());
    }
    if let Some(rope_type) = object.get("rope_type").or_else(|| object.get("type")) {
        let rope_type = rope_type
            .as_str()
            .with_context(|| format!("config.json: {field}.rope_type must be a string"))?;
        if rope_type != "default" {
            bail!(
                "config.json: RoPE variant {rope_type:?} in {field} is not supported; only default RoPE is implemented"
            );
        }
    } else if object.keys().any(|key| key != "rope_theta") {
        bail!("config.json: unsupported RoPE settings in {field}");
    }
    if theta.is_none()
        && let Some(value) = object.get("rope_theta")
    {
        let value = value
            .as_f64()
            .with_context(|| format!("config.json: {field}.rope_theta must be a number"))?;
        *theta = Some(value as f32);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_config_reads_gpt2_fields() {
        let ModelConfig::Gpt2(config) = parse_config(
            r#"{"n_embd": 8, "n_head": 2, "n_layer": 1, "n_positions": 16, "vocab_size": 12}"#,
        )
        .unwrap() else {
            panic!("expected a GPT-2 config");
        };
        assert_eq!(config.n_embd, 8);
        assert_eq!(config.n_head, 2);
        assert_eq!(config.n_layer, 1);
        assert_eq!(config.n_positions, Some(16));
        assert_eq!(config.vocab_size, Some(12));
        let ModelConfig::Gpt2(minimal) =
            parse_config(r#"{"n_embd": 8, "n_head": 2, "n_layer": 1}"#).unwrap()
        else {
            panic!("expected a GPT-2 config");
        };
        assert_eq!(minimal.n_positions, None);
        assert_eq!(minimal.vocab_size, None);
    }

    #[test]
    fn parse_config_rejects_indivisible_heads() {
        let error = parse_config(r#"{"n_embd": 7, "n_head": 2, "n_layer": 1}"#)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("n_embd 7 must be divisible by n_head 2"),
            "{error}"
        );
    }

    #[test]
    fn parse_config_resolves_llama_defaults() {
        let ModelConfig::Llama(config) = parse_config(
            r#"{"hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 2, "intermediate_size": 16}"#,
        )
        .unwrap()
        else {
            panic!("expected a Llama config");
        };
        assert_eq!(config.num_key_value_heads, 4);
        assert_eq!(config.head_dim, 2);
        assert_eq!(config.rms_norm_eps, 1e-6);
        assert_eq!(config.rope_theta, 10_000.0);
        assert_eq!(config.vocab_size, None);
        assert_eq!(config.max_position_embeddings, None);
        assert_eq!(config.tie_word_embeddings, None);
    }

    #[test]
    fn parse_config_reads_qwen_style_fields() {
        let ModelConfig::Llama(config) = parse_config(
            r#"{"model_type": "qwen3", "hidden_size": 4096, "num_attention_heads": 32, "num_key_value_heads": 8, "num_hidden_layers": 36, "intermediate_size": 12288, "vocab_size": 151936, "max_position_embeddings": 40960, "head_dim": 128, "rms_norm_eps": 1e-06, "rope_theta": 1000000}"#,
        )
        .unwrap()
        else {
            panic!("expected a Llama config");
        };
        assert_eq!(config.hidden_size, 4096);
        assert_eq!(config.num_attention_heads, 32);
        assert_eq!(config.num_key_value_heads, 8);
        assert_eq!(config.num_hidden_layers, 36);
        assert_eq!(config.intermediate_size, 12288);
        assert_eq!(config.vocab_size, Some(151936));
        assert_eq!(config.max_position_embeddings, Some(40960));
        assert_eq!(config.head_dim, 128);
        assert_eq!(config.rope_theta, 1_000_000.0);
    }

    #[test]
    fn parse_config_rejects_bad_llama_shapes() {
        let error = parse_config(
            r#"{"hidden_size": 7, "num_attention_heads": 2, "num_hidden_layers": 1, "intermediate_size": 4}"#,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("hidden_size 7 must be divisible by num_attention_heads 2"),
            "{error}"
        );
        let error = parse_config(
            r#"{"hidden_size": 8, "num_attention_heads": 4, "num_key_value_heads": 3, "num_hidden_layers": 1, "intermediate_size": 4}"#,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("num_attention_heads 4 must be divisible by num_key_value_heads 3"),
            "{error}"
        );
        let error = parse_config(
            r#"{"hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 1, "intermediate_size": 4, "head_dim": 3}"#,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("head_dim must be an even number"), "{error}");
    }

    #[test]
    fn parse_config_rejects_mixture_of_experts() {
        let error = parse_config(
            r#"{"hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 1, "intermediate_size": 4, "num_experts": 8}"#,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("mixture-of-experts"), "{error}");
        let error = parse_config(
            r#"{"model_type": "qwen3_moe", "hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 1, "intermediate_size": 4}"#,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("mixture-of-experts"), "{error}");
        let error = parse_config(
            r#"{"hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 1, "intermediate_size": 4, "num_experts_per_tok": 2}"#,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("mixture-of-experts"), "{error}");
    }

    #[test]
    fn parse_config_rejects_unknown_architecture() {
        let error = parse_config(r#"{"model_type": "bert"}"#)
            .unwrap_err()
            .to_string();
        assert!(error.contains("unsupported model_type \"bert\""), "{error}");
        let error = parse_config(r#"{"n_layer": 1}"#).unwrap_err().to_string();
        assert!(error.contains("cannot detect architecture"), "{error}");
    }

    #[test]
    fn parse_config_rejects_incompatible_model_type_with_llama_fields() {
        let error = parse_config(
            r#"{"model_type": "bert", "hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 1, "intermediate_size": 4}"#,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("unsupported model_type \"bert\""), "{error}");
    }

    #[test]
    fn parse_config_rejects_zero_gpt2_embedding_width() {
        let error = parse_config(r#"{"n_embd": 0, "n_head": 1, "n_layer": 1}"#)
            .unwrap_err()
            .to_string();
        assert!(error.contains("n_embd must be greater than 0"), "{error}");
    }

    #[test]
    fn parse_config_rejects_overflowing_llama_derived_dimensions() {
        let error = parse_config(
            r#"{"hidden_size": 8, "num_attention_heads": 9223372036854775812, "head_dim": 2, "num_hidden_layers": 1, "intermediate_size": 4}"#,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("num_attention_heads * head_dim overflows usize"),
            "{error}"
        );
    }

    #[test]
    fn parse_config_reads_tie_word_embeddings() {
        let ModelConfig::Llama(config) = parse_config(
            r#"{"hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 1, "intermediate_size": 4, "tie_word_embeddings": false}"#,
        )
        .unwrap()
        else {
            panic!("expected a Llama config");
        };
        assert_eq!(config.tie_word_embeddings, Some(false));
    }

    #[test]
    fn parse_config_honors_nested_rope_parameters() {
        let ModelConfig::Llama(config) = parse_config(
            r#"{"hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 1, "intermediate_size": 4, "rope_parameters": {"rope_type": "default", "rope_theta": 64}}"#,
        )
        .unwrap()
        else {
            panic!("expected a Llama config");
        };
        assert_eq!(config.rope_theta, 64.0);
    }

    #[test]
    fn parse_config_rejects_unsupported_rope_variants() {
        for scaling in [
            r#""rope_scaling": {"rope_type": "linear", "factor": 2.0}"#,
            r#""rope_scaling": {"type": "dynamic", "factor": 2.0}"#,
            r#""rope_parameters": {"rope_type": "yarn", "rope_theta": 64}"#,
            r#""rope_scaling": {"factor": 2.0}"#,
        ] {
            let text = format!(
                r#"{{"hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 1, "intermediate_size": 4, {scaling}}}"#
            );
            let error = parse_config(&text).unwrap_err().to_string();
            assert!(
                error.contains("not supported") || error.contains("unsupported RoPE"),
                "{error}"
            );
        }
    }
}
