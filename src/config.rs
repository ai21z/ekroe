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
    #[serde(default = "default_rope_theta")]
    rope_theta: f32,
    #[serde(default)]
    num_experts: Option<usize>,
    #[serde(default)]
    num_local_experts: Option<usize>,
}

fn default_rms_norm_eps() -> f32 {
    1e-6
}

fn default_rope_theta() -> f32 {
    10_000.0
}

pub fn parse_config(text: &str) -> Result<ModelConfig> {
    let value: serde_json::Value =
        serde_json::from_str(text).context("config.json is not valid JSON")?;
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

fn validate_gpt2(config: &Gpt2Config) -> Result<()> {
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
    if raw.num_experts.is_some() || raw.num_local_experts.is_some() {
        bail!("config.json: mixture-of-experts models are not supported; only dense decoders are");
    }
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
    if !raw.rms_norm_eps.is_finite() || raw.rms_norm_eps <= 0.0 {
        bail!(
            "config.json: rms_norm_eps must be a positive number, got {}",
            raw.rms_norm_eps
        );
    }
    if !raw.rope_theta.is_finite() || raw.rope_theta <= 0.0 {
        bail!(
            "config.json: rope_theta must be a positive number, got {}",
            raw.rope_theta
        );
    }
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
        rope_theta: raw.rope_theta,
    })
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
    }

    #[test]
    fn parse_config_rejects_unknown_architecture() {
        let error = parse_config(r#"{"model_type": "bert"}"#)
            .unwrap_err()
            .to_string();
        assert!(error.contains("cannot detect architecture"), "{error}");
    }
}
