use std::fs;

use anyhow::{Context, Result, bail};
use serde::de::{self, MapAccess, Visitor};
use serde_json::{Value, json};

#[derive(Debug, Clone, serde::Deserialize)]
pub struct Gpt2Config {
    pub n_embd: usize,
    pub n_head: usize,
    pub n_layer: usize,
    #[serde(default)]
    pub n_inner: Option<usize>,
    #[serde(default)]
    pub n_positions: Option<usize>,
    #[serde(default)]
    pub vocab_size: Option<usize>,
}

impl Gpt2Config {
    pub fn qkv_width(&self) -> Result<usize> {
        if self.n_embd == 0 {
            bail!("n_embd must be greater than 0");
        }
        if self.n_head == 0 || !self.n_embd.is_multiple_of(self.n_head) {
            bail!(
                "n_embd {} must be divisible by n_head {}",
                self.n_embd,
                self.n_head
            );
        }
        self.n_embd.checked_mul(3).context("n_embd is too large")
    }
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
    pub attention_bias: Option<bool>,
    pub model_type: Option<String>,
    pub declared_architecture: bool,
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
    rope_theta: Option<f64>,
    #[serde(default)]
    rope_type: Option<String>,
    #[serde(default)]
    partial_rotary_factor: Option<f64>,
    #[serde(default)]
    rope_scaling: Option<serde_json::Value>,
    #[serde(default)]
    rope_parameters: Option<serde_json::Value>,
    #[serde(default)]
    tie_word_embeddings: Option<bool>,
    #[serde(default)]
    attention_bias: Option<bool>,
}

fn default_rms_norm_eps() -> f32 {
    1e-6
}

const LLAMA_MODEL_TYPES: [&str; 6] = ["llama", "qwen", "qwen2", "qwen2_5", "qwen2.5", "qwen3"];
const MOE_KEYS: [&str; 7] = [
    "num_experts",
    "num_local_experts",
    "num_experts_per_tok",
    "moe_intermediate_size",
    "shared_expert_intermediate_size",
    "n_routed_experts",
    "n_shared_experts",
];

// A plain Value would silently keep the last occurrence of a configuration key.
struct ConfigObject(Value);

impl<'de> serde::Deserialize<'de> for ConfigObject {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Fields;
        impl<'de> Visitor<'de> for Fields {
            type Value = ConfigObject;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a configuration object")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<ConfigObject, A::Error> {
                let mut fields = serde_json::Map::new();
                while let Some(key) = map.next_key::<String>()? {
                    if fields.contains_key(&key) {
                        return Err(de::Error::custom(format!("duplicate config key {key:?}")));
                    }
                    let value = match key.as_str() {
                        "rope_parameters" | "rope_scaling" => map
                            .next_value::<Option<ConfigObject>>()?
                            .map_or(Value::Null, |v| v.0),
                        _ => map.next_value()?,
                    };
                    fields.insert(key, value);
                }
                Ok(ConfigObject(Value::Object(fields)))
            }
        }
        deserializer.deserialize_map(Fields)
    }
}

fn require_setting(config: &Value, key: &str, supported: Value) -> Result<()> {
    if let Some(value) = config.get(key)
        && *value != supported
    {
        bail!("config.json: unsupported {key} {value}, expected {supported}");
    }
    Ok(())
}

fn declared_model_type(config: &Value) -> Result<Option<&'static str>> {
    let Some(names) = config.get("architectures").filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let Some([name]) = names.as_array().map(Vec::as_slice) else {
        bail!("config.json: architectures must list exactly one supported model class");
    };
    let kind = match name.as_str() {
        Some("GPT2LMHeadModel") => "gpt2",
        Some("LlamaForCausalLM") => "llama",
        Some("Qwen2ForCausalLM") => "qwen2",
        Some("Qwen3ForCausalLM") => "qwen3",
        _ => bail!("config.json: unsupported model class {name} in architectures"),
    };
    Ok(Some(kind))
}

pub fn parse_config(text: &str) -> Result<ModelConfig> {
    let ConfigObject(mut value) =
        serde_json::from_str(text).map_err(|e| anyhow::anyhow!("invalid config.json: {e}"))?;
    let model_type = value
        .get("model_type")
        .map(|v| {
            v.as_str()
                .map(str::to_ascii_lowercase)
                .with_context(|| format!("config.json: model_type must be a string, got {v}"))
        })
        .transpose()?;
    let kind = model_type.as_deref();
    if kind == Some("mistral") {
        bail!(
            "config.json: model_type \"mistral\" requires sliding-window attention, which is not supported"
        );
    }
    reject_moe(&value, kind)?;
    let gpt2 = match kind {
        Some("gpt2") => true,
        Some(t) if LLAMA_MODEL_TYPES.contains(&t) => false,
        Some(t) => bail!(
            "config.json: unsupported model_type {t:?}; supported model types: gpt2, llama, qwen, qwen2, qwen2_5, qwen2.5, qwen3"
        ),
        None if value.get("n_embd").is_some() => true,
        None if value.get("hidden_size").is_some() => false,
        None => bail!(
            "config.json: cannot detect architecture (expected n_embd for GPT-2 or hidden_size for Llama/Qwen)"
        ),
    };
    let declared = declared_model_type(&value)?;
    if let Some(family) = declared {
        let compatible = match kind {
            None => gpt2 == (family == "gpt2"),
            Some("qwen2_5" | "qwen2.5") => family == "qwen2",
            Some(t) => t == family,
        };
        if !compatible {
            let detected = kind.unwrap_or(if gpt2 { "gpt2" } else { "Llama/Qwen" });
            bail!("config.json: architectures specifies {family} but the model is {detected}");
        }
    }
    let kind = declared.or(kind);
    if kind != Some("gpt2") {
        reject_sliding_window(&value, kind)?;
    }
    for key in ["quantization_config", "quantization", "quant_method"] {
        if value.get(key).is_some_and(|v| !v.is_null()) {
            bail!("config.json: {key} is set but quantized models are not supported");
        }
    }
    for key in ["load_in_4bit", "load_in_8bit"] {
        require_setting(&value, key, json!(false))?;
    }
    require_setting(&value, "is_causal", json!(true))?;
    if gpt2 {
        require_setting(&value, "layer_norm_epsilon", json!(1e-5))?;
        require_setting(&value, "scale_attn_weights", json!(true))?;
        require_setting(&value, "scale_attn_by_inverse_layer_idx", json!(false))?;
        require_setting(&value, "reorder_and_upcast_attn", json!(false))?;
        require_setting(&value, "add_cross_attention", json!(false))?;
        require_setting(&value, "tie_word_embeddings", json!(true))?;
        if let Some(act) = value.get("activation_function")
            && !matches!(act.as_str(), Some("gelu_new" | "gelu_pytorch_tanh"))
        {
            bail!(
                "config.json: unsupported activation_function {act}, expected gelu_new or gelu_pytorch_tanh"
            );
        }
        for (name, alias) in [
            ("n_embd", "hidden_size"),
            ("n_head", "num_attention_heads"),
            ("n_layer", "num_hidden_layers"),
            ("n_positions", "max_position_embeddings"),
        ] {
            let Some(other) = value.get(alias) else {
                continue;
            };
            match value.get(name) {
                Some(v) if v != other => bail!("config.json: conflicting {name} and {alias}"),
                None => value[name] = other.clone(),
                _ => {}
            }
        }
        let config: Gpt2Config = serde_json::from_value(value)
            .context("config.json is not a valid GPT-2 config (needs n_embd, n_head, n_layer)")?;
        if config.n_inner == Some(0) {
            bail!("config.json: n_inner must be greater than 0");
        }
        config.qkv_width()?;
        Ok(ModelConfig::Gpt2(config))
    } else {
        if let Some(act) = value.get("hidden_act")
            && !matches!(act.as_str(), Some("silu" | "swish"))
        {
            bail!("config.json: unsupported hidden_act {act}, expected silu or swish");
        }
        require_setting(&value, "mlp_bias", json!(false))?;
        require_setting(&value, "rope_interleaved", json!(false))?;
        let raw: RawLlamaConfig = serde_json::from_value(value).context(
            "config.json is not a valid Llama/Qwen config (needs hidden_size, num_attention_heads, num_hidden_layers, intermediate_size)",
        )?;
        Ok(ModelConfig::Llama(resolve_llama(
            raw,
            kind,
            declared.is_some(),
        )?))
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

fn reject_sliding_window(value: &serde_json::Value, model_type: Option<&str>) -> Result<()> {
    let Some(object) = value.as_object() else {
        return Ok(());
    };
    let is_qwen_family = matches!(
        model_type,
        Some("qwen" | "qwen2" | "qwen2_5" | "qwen2.5" | "qwen3")
    );
    let explicit_switch = match object.get("use_sliding_window") {
        None => None,
        Some(value) if value.is_null() => None,
        Some(value) => Some(value.as_bool().with_context(|| {
            format!("config.json: use_sliding_window must be a boolean, got {value}")
        })?),
    };
    let window = match object.get("sliding_window") {
        None => None,
        Some(value) if value.is_null() => None,
        Some(value) => Some(value.as_u64().with_context(|| {
            format!("config.json: sliding_window must be a non-negative integer, got {value}")
        })?),
    };
    let mut all_full_attention_layers = false;
    if let Some(layer_types) = object.get("layer_types")
        && !layer_types.is_null()
    {
        let layer_types = layer_types.as_array().with_context(|| {
            format!("config.json: layer_types must be an array, got {layer_types}")
        })?;
        if let Some(num_hidden_layers) = object.get("num_hidden_layers") {
            let expected = num_hidden_layers.as_u64().with_context(|| {
                format!(
                    "config.json: num_hidden_layers must be a non-negative integer, got {num_hidden_layers}"
                )
            })?;
            let actual = u64::try_from(layer_types.len())
                .context("layer_types length does not fit in u64")?;
            if actual != expected {
                bail!(
                    "config.json: layer_types has {actual} entries but num_hidden_layers is {expected}"
                );
            }
        }
        for (index, layer_type) in layer_types.iter().enumerate() {
            let layer_type = layer_type.as_str().with_context(|| {
                format!("config.json: layer_types[{index}] must be a string, got {layer_type}")
            })?;
            match layer_type {
                "full_attention" => {}
                "sliding_attention" => {
                    bail!(
                        "config.json: sliding-window attention is not supported (layer_types[{index}] is sliding_attention)"
                    )
                }
                other => bail!("config.json: unsupported layer_types[{index}] value {other:?}"),
            }
        }
        all_full_attention_layers = true;
    }
    if explicit_switch == Some(true) && !(is_qwen_family && all_full_attention_layers) {
        bail!("config.json: sliding-window attention is not supported");
    }
    if explicit_switch.is_none()
        && !is_qwen_family
        && let Some(window) = window
        && window > 0
    {
        bail!(
            "config.json: sliding-window attention is not supported (sliding_window is {window})"
        );
    }
    Ok(())
}

fn resolve_llama(
    raw: RawLlamaConfig,
    model_type: Option<&str>,
    declared_architecture: bool,
) -> Result<LlamaConfig> {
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
    if let Some(rope_type) = raw.rope_type.as_deref()
        && rope_type != "default"
    {
        bail!(
            "config.json: RoPE variant {rope_type:?} is not supported; only default RoPE is implemented"
        );
    }
    if let Some(factor) = raw.partial_rotary_factor {
        validate_partial_rotary_factor(factor, "partial_rotary_factor")?;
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
        attention_bias: raw.attention_bias,
        model_type: model_type.map(str::to_owned),
        declared_architecture,
    })
}

fn validate_partial_rotary_factor(factor: f64, source: &str) -> Result<()> {
    if !factor.is_finite() {
        bail!("config.json: {source} must be finite, got {factor}");
    }
    if factor <= 0.0 || factor > 1.0 {
        bail!("config.json: {source} must be in (0, 1], got {factor}");
    }
    if factor != 1.0 {
        bail!(
            "config.json: partial rotary embeddings ({source} {factor}) are not supported; only full rotary embeddings are implemented"
        );
    }
    Ok(())
}

fn resolve_rope_theta(raw: &RawLlamaConfig) -> Result<f32> {
    let mut theta: Option<f64> = None;
    if let Some(top) = raw.rope_theta {
        validate_rope_theta(top, "rope_theta")?;
        theta = Some(top);
    }
    resolve_rope_object(raw.rope_parameters.as_ref(), "rope_parameters", &mut theta)?;
    resolve_rope_object(raw.rope_scaling.as_ref(), "rope_scaling", &mut theta)?;
    let fallback = raw.rope_theta.unwrap_or(10_000.0);
    let theta = theta.unwrap_or(fallback);
    if theta != fallback
        && let Some(scaling) = raw.rope_scaling.as_ref().and_then(Value::as_object)
        && !scaling.is_empty()
        && !scaling.contains_key("rope_theta")
    {
        bail!(
            "config.json: ambiguous rope_theta: rope_parameters sets {theta} but rope_scaling defaults to {fallback}"
        );
    }
    let narrowed = theta as f32;
    if !narrowed.is_finite() || narrowed <= 0.0 {
        bail!("config.json: rope_theta is out of range for f32: {theta}");
    }
    Ok(narrowed)
}

fn validate_rope_theta(value: f64, source: &str) -> Result<()> {
    if !value.is_finite() || value <= 0.0 {
        bail!("config.json: {source} must be a positive number, got {value}");
    }
    Ok(())
}

fn parse_rope_theta_field(value: &serde_json::Value, field: &str) -> Result<f64> {
    let parsed = value
        .as_f64()
        .with_context(|| format!("config.json: {field}.rope_theta must be a number"))?;
    validate_rope_theta(parsed, &format!("{field}.rope_theta"))?;
    Ok(parsed)
}

fn set_rope_theta(theta: &mut Option<f64>, value: f64, field: &str) -> Result<()> {
    match *theta {
        Some(existing) if existing != value => {
            bail!(
                "config.json: conflicting rope_theta values ({existing} and {value} from {field})"
            )
        }
        Some(_) => Ok(()),
        None => {
            *theta = Some(value);
            Ok(())
        }
    }
}

fn resolve_rope_object(
    value: Option<&serde_json::Value>,
    field: &str,
    theta: &mut Option<f64>,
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
    let mut rope_types = Vec::new();
    for key in ["rope_type", "type"] {
        if let Some(value) = object.get(key) {
            let rope_type = value
                .as_str()
                .with_context(|| format!("config.json: {field}.{key} must be a string"))?;
            rope_types.push(rope_type);
        }
    }
    if let Some(first) = rope_types.first() {
        if rope_types.iter().any(|rope_type| rope_type != first) {
            bail!("config.json: conflicting RoPE type aliases in {field}");
        }
        if *first != "default" {
            bail!(
                "config.json: RoPE variant {first:?} in {field} is not supported; only default RoPE is implemented"
            );
        }
    }
    for key in object.keys() {
        if !matches!(
            key.as_str(),
            "rope_type" | "type" | "rope_theta" | "partial_rotary_factor"
        ) {
            bail!("config.json: unsupported RoPE setting {key:?} in {field}");
        }
    }
    if let Some(value) = object.get("rope_theta") {
        let parsed = parse_rope_theta_field(value, field)?;
        set_rope_theta(theta, parsed, field)?;
    }
    if let Some(value) = object.get("partial_rotary_factor") {
        let factor = value.as_f64().with_context(|| {
            format!("config.json: {field}.partial_rotary_factor must be a number")
        })?;
        validate_partial_rotary_factor(factor, &format!("{field}.partial_rotary_factor"))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_rejects_unsupported_model_declarations() {
        let config: Value =
            serde_json::from_str(include_str!("../sample/llama/config.json")).unwrap();
        for (key, value) in [
            ("architectures", json!(["LlamaForCausalLM"])),
            ("architectures", json!(["Qwen3ForSequenceClassification"])),
            ("architectures", json!(["Qwen3ForCausalLM", "Other"])),
            ("architectures", json!("Qwen3ForCausalLM")),
            ("quantization_config", json!({"quant_method": "gptq"})),
            ("load_in_4bit", json!(true)),
        ] {
            let mut changed = config.clone();
            changed[key] = value;
            let error = parse_config(&changed.to_string()).unwrap_err().to_string();
            assert!(error.contains(key), "{error}");
        }
    }

    #[test]
    fn config_rejects_duplicate_fields_and_unsupported_math() {
        for text in [
            r#"{"model_type":"mixtral","model_\u0074ype":"gpt2"}"#,
            r#"{"rope_parameters":{"rope_theta":64,"rope_theta":32}}"#,
        ] {
            assert!(
                parse_config(text)
                    .unwrap_err()
                    .to_string()
                    .contains("duplicate config key")
            );
        }
        for (src, settings) in [
            (
                include_str!("../sample/config.json"),
                json!({
                    "activation_function":"relu", "layer_norm_epsilon":0.001,
                    "scale_attn_weights":false, "scale_attn_by_inverse_layer_idx":true,
                    "reorder_and_upcast_attn":true, "add_cross_attention":true,
                    "tie_word_embeddings":false
                }),
            ),
            (
                include_str!("../sample/llama/config.json"),
                json!({"hidden_act":"relu","mlp_bias":true}),
            ),
        ] {
            let config: Value = serde_json::from_str(src).unwrap();
            for (key, unsupported) in settings.as_object().unwrap() {
                let mut changed = config.clone();
                changed[key] = unsupported.clone();
                assert!(
                    parse_config(&changed.to_string())
                        .unwrap_err()
                        .to_string()
                        .contains(key)
                );
            }
        }
    }

    #[test]
    fn config_rejects_noncausal_and_malformed_attention_settings() {
        for src in [
            include_str!("../sample/config.json"),
            include_str!("../sample/llama/config.json"),
        ] {
            let mut config: Value = serde_json::from_str(src).unwrap();
            config["is_causal"] = json!(true);
            parse_config(&config.to_string()).unwrap();
            for value in [json!(false), json!("true"), Value::Null] {
                config["is_causal"] = value;
                let error = parse_config(&config.to_string()).unwrap_err();
                assert!(error.to_string().contains("is_causal"), "{error}");
            }
        }
    }

    #[test]
    fn gpt2_accepts_only_positive_or_null_inner_widths() {
        let mut config: Value =
            serde_json::from_str(include_str!("../sample/config.json")).unwrap();
        for width in [json!(0), json!(-1), json!("bad")] {
            config["n_inner"] = width;
            assert!(parse_config(&config.to_string()).is_err());
        }
        config["n_inner"] = Value::Null;
        assert!(parse_config(&config.to_string()).is_ok());
    }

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
    fn gpt2_rejects_conflicting_aliases_in_either_order() {
        let fields = r#""n_embd":8,"n_head":2,"n_layer":1,"n_positions":16"#;
        for (name, alias) in [
            ("n_embd", "hidden_size"),
            ("n_head", "num_attention_heads"),
            ("n_layer", "num_hidden_layers"),
            ("n_positions", "max_position_embeddings"),
        ] {
            let other = format!(r#""{alias}":4"#);
            for pair in [format!("{fields},{other}"), format!("{other},{fields}")] {
                let error = parse_config(&format!("{{{pair}}}"))
                    .unwrap_err()
                    .to_string();
                assert!(error.contains(name) && error.contains(alias), "{error}");
            }
        }
    }

    #[test]
    fn gpt2_accepts_aliases_alone_or_with_matching_fields() {
        let aliases = r#""hidden_size":8,"num_attention_heads":2,
                         "num_hidden_layers":1,"max_position_embeddings":16"#;
        for fields in [
            r#""model_type":"gpt2""#,
            r#""n_embd":8,"n_head":2,"n_layer":1,"n_positions":16"#,
        ] {
            let text = format!("{{{fields},{aliases}}}");
            let ModelConfig::Gpt2(config) = parse_config(&text).unwrap() else {
                panic!("expected a GPT-2 config");
            };
            assert_eq!(config.n_embd, 8);
            assert_eq!(config.n_head, 2);
            assert_eq!(config.n_layer, 1);
            assert_eq!(config.n_positions, Some(16));
        }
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
        assert_eq!(config.model_type.as_deref(), Some("qwen3"));
        assert_eq!(config.attention_bias, None);
    }

    #[test]
    fn parse_config_reads_attention_bias() {
        let ModelConfig::Llama(config) = parse_config(
            r#"{"model_type": "qwen3", "hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 1, "intermediate_size": 4, "attention_bias": true}"#,
        )
        .unwrap()
        else {
            panic!("expected a Llama config");
        };
        assert_eq!(config.attention_bias, Some(true));
        let ModelConfig::Llama(config) = parse_config(
            r#"{"model_type": "qwen3", "hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 1, "intermediate_size": 4, "attention_bias": false}"#,
        )
        .unwrap()
        else {
            panic!("expected a Llama config");
        };
        assert_eq!(config.attention_bias, Some(false));
        assert!(
            parse_config(
                r#"{"model_type": "qwen3", "hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 1, "intermediate_size": 4, "attention_bias": "junk"}"#,
            )
            .is_err()
        );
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
    fn parse_config_checks_rope_scaling_defaults() {
        let custom = json!({"rope_theta": 1_000_000});
        let default = json!({"rope_type": "default"});
        let parse = |parameters: &Value, scaling: &Value, top: Option<u32>| {
            let mut config = json!({
                "hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 1,
                "intermediate_size": 4, "rope_parameters": parameters, "rope_scaling": scaling
            });
            if let Some(theta) = top {
                config["rope_theta"] = json!(theta);
            }
            parse_config(&config.to_string())
        };
        let error = parse(&custom, &default, None).unwrap_err().to_string();
        assert!(error.contains("ambiguous rope_theta"), "{error}");

        for (parameters, scaling, top, expected) in [
            (&json!({"rope_theta": 10_000}), &default, None, 10_000.0),
            (&custom, &json!({}), None, 1_000_000.0),
            (&default, &custom, None, 1_000_000.0),
            (&custom, &custom, None, 1_000_000.0),
            (&custom, &default, Some(1_000_000), 1_000_000.0),
        ] {
            let ModelConfig::Llama(config) = parse(parameters, scaling, top).unwrap() else {
                panic!("expected a Llama config");
            };
            assert_eq!(config.rope_theta, expected);
        }
    }

    #[test]
    fn parse_config_rejects_interleaved_rope() {
        let mut config: Value =
            serde_json::from_str(include_str!("../sample/llama/config.json")).unwrap();
        config["rope_interleaved"] = json!(false);
        parse_config(&config.to_string()).unwrap();
        for value in [json!(true), json!("false"), Value::Null] {
            config["rope_interleaved"] = value;
            let error = parse_config(&config.to_string()).unwrap_err().to_string();
            assert!(error.contains("rope_interleaved"), "{error}");
        }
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

    #[test]
    fn parse_config_rejects_unsupported_rope_settings_with_default_type() {
        let text = r#"{"hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 1, "intermediate_size": 4, "rope_parameters": {"rope_type": "default", "partial_rotary_factor": 0.5}}"#;
        let error = parse_config(text).unwrap_err().to_string();
        assert!(
            error.contains("partial rotary embeddings")
                && error.contains("rope_parameters.partial_rotary_factor"),
            "{error}"
        );
        let text = r#"{"hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 1, "intermediate_size": 4, "rope_parameters": {"rope_type": "default", "partial_rotary_factor": 1.0}}"#;
        assert!(parse_config(text).is_ok());
        let text = r#"{"hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 1, "intermediate_size": 4, "rope_parameters": {"rope_type": "default", "type": "linear", "factor": 8}}"#;
        let error = parse_config(text).unwrap_err().to_string();
        assert!(error.contains("conflicting RoPE type aliases"), "{error}");
    }

    #[test]
    fn parse_config_rejects_top_level_partial_rotary_factor() {
        let text = r#"{"hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 1, "intermediate_size": 4, "partial_rotary_factor": 0.5}"#;
        let error = parse_config(text).unwrap_err().to_string();
        assert!(
            error.contains("partial rotary embeddings") && error.contains("0.5"),
            "{error}"
        );
        let text = r#"{"hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 1, "intermediate_size": 4, "partial_rotary_factor": 1.0}"#;
        assert!(parse_config(text).is_ok());
        let text = r#"{"hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 1, "intermediate_size": 4, "rope_type": "linear"}"#;
        let error = parse_config(text).unwrap_err().to_string();
        assert!(
            error.contains("RoPE variant \"linear\" is not supported"),
            "{error}"
        );
    }

    #[test]
    fn parse_config_validates_partial_rotary_factor_precision_and_range() {
        let text = r#"{"hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 1, "intermediate_size": 4, "partial_rotary_factor": 0.99999999}"#;
        let error = parse_config(text).unwrap_err().to_string();
        assert!(
            error.contains("partial rotary embeddings")
                && error.contains("partial_rotary_factor")
                && error.contains("0.99999999"),
            "{error}"
        );
        let text = r#"{"hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 1, "intermediate_size": 4, "partial_rotary_factor": 1.00000001}"#;
        let error = parse_config(text).unwrap_err().to_string();
        assert!(
            error.contains("partial_rotary_factor must be in (0, 1]")
                && error.contains("1.00000001"),
            "{error}"
        );
        for field in ["rope_parameters", "rope_scaling"] {
            let source = format!("{field}.partial_rotary_factor");
            let load = |value: &str| {
                parse_config(&format!(
                    r#"{{"hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 1, "intermediate_size": 4, "{field}": {{"partial_rotary_factor": {value}}}}}"#
                ))
            };
            let error = load("0.99999999").unwrap_err().to_string();
            assert!(
                error.contains("partial rotary embeddings") && error.contains(&source),
                "{error}"
            );
            assert!(load("1.0").is_ok(), "{source}");
        }
        for factor in ["0", "-0.5", "1.00000001", "1.5"] {
            let text = format!(
                r#"{{"hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 1, "intermediate_size": 4, "partial_rotary_factor": {factor}}}"#
            );
            let error = parse_config(&text).unwrap_err().to_string();
            assert!(
                error.contains("partial_rotary_factor") && error.contains(factor),
                "{error}"
            );
        }
        for factor in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let error = validate_partial_rotary_factor(factor, "partial_rotary_factor")
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("partial_rotary_factor must be finite"),
                "{error}"
            );
        }
    }

    #[test]
    fn parse_config_roundtrips_partial_rotary_factor_precision() {
        for value in ["0.9999999999999999", "1.0000000000000002"] {
            let text = format!(
                r#"{{"hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 1, "intermediate_size": 4, "partial_rotary_factor": {value}}}"#
            );
            let error = parse_config(&text).unwrap_err().to_string();
            assert!(
                error.contains("partial_rotary_factor") && error.contains(value),
                "{error}"
            );
            for field in ["rope_parameters", "rope_scaling"] {
                let source = format!("{field}.partial_rotary_factor");
                let text = format!(
                    r#"{{"hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 1, "intermediate_size": 4, "{field}": {{"partial_rotary_factor": {value}}}}}"#
                );
                let error = parse_config(&text).unwrap_err().to_string();
                assert!(error.contains(&source) && error.contains(value), "{error}");
            }
        }
        for text in [
            r#"{"hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 1, "intermediate_size": 4, "partial_rotary_factor": 1.0}"#,
            r#"{"hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 1, "intermediate_size": 4, "rope_parameters": {"partial_rotary_factor": 1.0}}"#,
            r#"{"hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 1, "intermediate_size": 4, "rope_scaling": {"partial_rotary_factor": 1.0}}"#,
        ] {
            assert!(parse_config(text).is_ok(), "{text}");
        }
    }

    #[test]
    fn parse_config_rejects_precision_conflicting_rope_theta() {
        let text = r#"{"hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 1, "intermediate_size": 4, "rope_theta": 10000, "rope_parameters": {"rope_theta": 10000.0001}}"#;
        let error = parse_config(text).unwrap_err().to_string();
        assert!(error.contains("conflicting rope_theta values"), "{error}");
        let text = r#"{"hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 1, "intermediate_size": 4, "rope_parameters": {"rope_theta": 10000}, "rope_scaling": {"rope_theta": 10000.0001}}"#;
        let error = parse_config(text).unwrap_err().to_string();
        assert!(error.contains("conflicting rope_theta values"), "{error}");
        let text = r#"{"hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 1, "intermediate_size": 4, "rope_theta": 10000, "rope_parameters": {"rope_theta": 10000.0}}"#;
        let ModelConfig::Llama(config) = parse_config(text).unwrap() else {
            panic!("expected a Llama config");
        };
        assert_eq!(config.rope_theta, 10_000.0);
    }

    #[test]
    fn parse_config_rejects_conflicting_or_malformed_nested_rope_theta() {
        let text = r#"{"hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 1, "intermediate_size": 4, "rope_theta": 10000, "rope_parameters": {"rope_type": "default", "rope_theta": 64}}"#;
        let error = parse_config(text).unwrap_err().to_string();
        assert!(error.contains("conflicting rope_theta values"), "{error}");
        let text = r#"{"hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 1, "intermediate_size": 4, "rope_theta": 10000, "rope_parameters": {"rope_type": "default", "rope_theta": "bad"}}"#;
        let error = parse_config(text).unwrap_err().to_string();
        assert!(
            error.contains("rope_parameters.rope_theta must be a number"),
            "{error}"
        );
    }

    #[test]
    fn parse_config_rejects_mistral_and_sliding_window_configs() {
        let error = parse_config(
            r#"{"model_type": "mistral", "hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 1, "intermediate_size": 4}"#,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("mistral") && error.contains("sliding-window attention"),
            "{error}"
        );
        let error = parse_config(
            r#"{"model_type": "llama", "hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 1, "intermediate_size": 4, "sliding_window": 1}"#,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("sliding-window attention is not supported"),
            "{error}"
        );
        let error = parse_config(
            r#"{"model_type": "qwen2", "hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 1, "intermediate_size": 4, "use_sliding_window": true, "sliding_window": 4096}"#,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("sliding-window attention is not supported"),
            "{error}"
        );
        let error = parse_config(
            r#"{"model_type": "qwen3", "hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 2, "intermediate_size": 4, "layer_types": ["full_attention", "sliding_attention"]}"#,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("layer_types[1] is sliding_attention"),
            "{error}"
        );
        let error = parse_config(
            r#"{"model_type": "llama", "hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 2, "intermediate_size": 4, "use_sliding_window": true, "sliding_window": 4096, "layer_types": ["full_attention", "full_attention"]}"#,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("sliding-window attention is not supported"),
            "{error}"
        );
    }

    #[test]
    fn parse_config_accepts_explicit_full_attention_layers_with_sliding_switch() {
        for model_type in ["qwen", "qwen2", "qwen2_5", "qwen2.5", "qwen3"] {
            let text = format!(
                r#"{{"model_type": "{model_type}", "hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 2, "intermediate_size": 4, "use_sliding_window": true, "sliding_window": 4096, "layer_types": ["full_attention", "full_attention"]}}"#
            );
            let ModelConfig::Llama(config) = parse_config(&text).unwrap() else {
                panic!("expected a Llama config");
            };
            assert_eq!(config.hidden_size, 8);
        }
        let error = parse_config(
            r#"{"model_type": "qwen3", "hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 2, "intermediate_size": 4, "use_sliding_window": true, "sliding_window": 4096, "layer_types": ["full_attention"]}"#,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("layer_types has 1 entries") && error.contains("num_hidden_layers is 2"),
            "{error}"
        );
        let error = parse_config(
            r#"{"model_type": "qwen3", "hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 2, "intermediate_size": 4, "use_sliding_window": true, "sliding_window": "bad", "layer_types": ["full_attention", "full_attention"]}"#,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("sliding_window must be a non-negative integer"),
            "{error}"
        );
    }

    #[test]
    fn parse_config_allows_inactive_sliding_window_metadata() {
        for text in [
            r#"{"model_type": "qwen2", "hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 1, "intermediate_size": 4, "use_sliding_window": false, "sliding_window": 32768}"#,
            r#"{"model_type": "qwen3", "hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 2, "intermediate_size": 4, "sliding_window": 4096, "layer_types": ["full_attention", "full_attention"]}"#,
            r#"{"model_type": "qwen3", "hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 2, "intermediate_size": 4, "sliding_window": 4096}"#,
        ] {
            let ModelConfig::Llama(config) = parse_config(text).unwrap() else {
                panic!("expected a Llama config");
            };
            assert_eq!(config.hidden_size, 8);
        }
    }

    #[test]
    fn parse_config_rejects_malformed_sliding_window_metadata() {
        for text in [
            r#"{"model_type": "qwen3", "hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 1, "intermediate_size": 4, "use_sliding_window": false, "sliding_window": "oops"}"#,
            r#"{"model_type": "qwen3", "hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 1, "intermediate_size": 4, "sliding_window": -1}"#,
            r#"{"model_type": "qwen2", "hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 1, "intermediate_size": 4, "sliding_window": "oops"}"#,
        ] {
            let error = parse_config(text).unwrap_err().to_string();
            assert!(
                error.contains("sliding_window must be a non-negative integer"),
                "{error}"
            );
        }
        for text in [
            r#"{"model_type": "qwen3", "hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 2, "intermediate_size": 4, "layer_types": ["full_attention"]}"#,
            r#"{"model_type": "qwen3", "hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 2, "intermediate_size": 4, "layer_types": []}"#,
        ] {
            let error = parse_config(text).unwrap_err().to_string();
            assert!(
                error.contains("layer_types has") && error.contains("num_hidden_layers is 2"),
                "{error}"
            );
        }
    }

    #[test]
    fn parse_config_rejects_non_string_model_type() {
        let error = parse_config(
            r#"{"model_type": 42, "hidden_size": 8, "num_attention_heads": 4, "num_hidden_layers": 1, "intermediate_size": 4}"#,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("model_type must be a string"), "{error}");
    }

    #[test]
    fn parse_config_rejects_overflowing_gpt2_embedding_width() {
        let text = format!(
            r#"{{"n_embd": {}, "n_head": {}, "n_layer": 1}}"#,
            usize::MAX,
            usize::MAX
        );
        let error = parse_config(&text).unwrap_err().to_string();
        assert!(error.contains("n_embd is too large"), "{error}");
    }
}
