use std::collections::HashMap;

use anyhow::{Context, Result, bail};

use crate::config::LlamaConfig;
use crate::math::{dot, linear_transposed, silu, softmax};
use crate::model::Model;
use crate::tensors::{Tensor, columns, row, row_count, tensor};

#[derive(Debug)]
struct LlamaLayerCache {
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

impl LlamaLayerCache {
    fn new(n_kv_heads: usize) -> Self {
        Self {
            keys: vec![Vec::new(); n_kv_heads],
            values: vec![Vec::new(); n_kv_heads],
        }
    }
}

fn rms_norm(values: &[f32], weight: &[f32], eps: f32) -> Result<Vec<f32>> {
    if values.len() != weight.len() {
        bail!(
            "rms norm expects {} weights, got {}",
            values.len(),
            weight.len()
        );
    }
    let mean_square = values.iter().map(|x| x * x).sum::<f32>() / values.len() as f32;
    let denom = (mean_square + eps).sqrt();
    Ok(values
        .iter()
        .zip(weight)
        .map(|(x, &w)| x / denom * w)
        .collect())
}

fn apply_rope(values: &mut [f32], position: usize, inv_freq: &[f32]) {
    let half = values.len() / 2;
    for (j, &freq) in inv_freq.iter().enumerate().take(half) {
        let angle = position as f32 * freq;
        let (sin, cos) = angle.sin_cos();
        let first = values[j];
        let second = values[j + half];
        values[j] = first * cos - second * sin;
        values[j + half] = second * cos + first * sin;
    }
}

fn expect_shape(tensors: &HashMap<String, Tensor>, name: &str, expected: &[usize]) -> Result<()> {
    let tensor = tensor(tensors, name)?;
    let shape: Vec<u64> = expected.iter().map(|&dim| dim as u64).collect();
    if tensor.shape != shape {
        bail!(
            "{name} has shape {:?} but expected {expected:?}",
            tensor.shape
        );
    }
    Ok(())
}

fn layer_forward(
    rows: &[Vec<f32>],
    positions: &[usize],
    layer: usize,
    config: &LlamaConfig,
    tensors: &HashMap<String, Tensor>,
    inv_freq: &[f32],
    cache: &mut LlamaLayerCache,
) -> Result<Vec<Vec<f32>>> {
    let prefix = format!("model.layers.{layer}");
    let attn_prefix = format!("{prefix}.self_attn");
    let ln1 = tensor(tensors, &format!("{prefix}.input_layernorm.weight"))?;
    let ln2 = tensor(
        tensors,
        &format!("{prefix}.post_attention_layernorm.weight"),
    )?;
    let q_proj = tensor(tensors, &format!("{attn_prefix}.q_proj.weight"))?;
    let k_proj = tensor(tensors, &format!("{attn_prefix}.k_proj.weight"))?;
    let v_proj = tensor(tensors, &format!("{attn_prefix}.v_proj.weight"))?;
    let o_proj = tensor(tensors, &format!("{attn_prefix}.o_proj.weight"))?;
    let q_bias = tensors.get(&format!("{attn_prefix}.q_proj.bias"));
    let k_bias = tensors.get(&format!("{attn_prefix}.k_proj.bias"));
    let v_bias = tensors.get(&format!("{attn_prefix}.v_proj.bias"));
    let q_norm = tensors.get(&format!("{attn_prefix}.q_norm.weight"));
    let k_norm = tensors.get(&format!("{attn_prefix}.k_norm.weight"));
    let gate_proj = tensor(tensors, &format!("{prefix}.mlp.gate_proj.weight"))?;
    let up_proj = tensor(tensors, &format!("{prefix}.mlp.up_proj.weight"))?;
    let down_proj = tensor(tensors, &format!("{prefix}.mlp.down_proj.weight"))?;
    let ln1_values = ln1.values()?;
    let ln2_values = ln2.values()?;
    let q_norm_values = q_norm.map(Tensor::values).transpose()?;
    let k_norm_values = k_norm.map(Tensor::values).transpose()?;
    let head_dim = config.head_dim;
    let n_heads = config.num_attention_heads;
    let n_kv = config.num_key_value_heads;
    let group = n_heads / n_kv;
    let scale = (head_dim as f32).sqrt();
    let mut outputs = Vec::with_capacity(rows.len());
    for (row_values, &position) in rows.iter().zip(positions) {
        let normed = rms_norm(row_values, ln1_values, config.rms_norm_eps)?;
        let mut q = linear_transposed(&normed, q_proj, q_bias)?;
        let mut k = linear_transposed(&normed, k_proj, k_bias)?;
        let v = linear_transposed(&normed, v_proj, v_bias)?;
        if let Some(weights) = q_norm_values {
            for head in 0..n_heads {
                let start = head * head_dim;
                let normalized =
                    rms_norm(&q[start..start + head_dim], weights, config.rms_norm_eps)?;
                q[start..start + head_dim].copy_from_slice(&normalized);
            }
        }
        if let Some(weights) = k_norm_values {
            for head in 0..n_kv {
                let start = head * head_dim;
                let normalized =
                    rms_norm(&k[start..start + head_dim], weights, config.rms_norm_eps)?;
                k[start..start + head_dim].copy_from_slice(&normalized);
            }
        }
        for head in 0..n_heads {
            let start = head * head_dim;
            apply_rope(&mut q[start..start + head_dim], position, inv_freq);
        }
        for head in 0..n_kv {
            let start = head * head_dim;
            apply_rope(&mut k[start..start + head_dim], position, inv_freq);
        }
        for kv_head in 0..n_kv {
            let start = kv_head * head_dim;
            cache.keys[kv_head].extend_from_slice(&k[start..start + head_dim]);
            cache.values[kv_head].extend_from_slice(&v[start..start + head_dim]);
        }
        let mut mixed = vec![0.0f32; n_heads * head_dim];
        for head in 0..n_heads {
            let start = head * head_dim;
            let q_head = &q[start..start + head_dim];
            let kv_head = head / group;
            let scores: Vec<f32> = cache.keys[kv_head]
                .chunks_exact(head_dim)
                .map(|key| dot(q_head, key) / scale)
                .collect();
            let weights = softmax(&scores);
            let mixed_head = &mut mixed[start..start + head_dim];
            for (weight, value) in weights
                .iter()
                .zip(cache.values[kv_head].chunks_exact(head_dim))
            {
                for (out, &component) in mixed_head.iter_mut().zip(value) {
                    *out += weight * component;
                }
            }
        }
        let projected = linear_transposed(&mixed, o_proj, None)?;
        let hidden: Vec<f32> = row_values
            .iter()
            .zip(&projected)
            .map(|(a, b)| a + b)
            .collect();
        let normed_2 = rms_norm(&hidden, ln2_values, config.rms_norm_eps)?;
        let gate = linear_transposed(&normed_2, gate_proj, None)?;
        let up = linear_transposed(&normed_2, up_proj, None)?;
        let activated: Vec<f32> = gate.iter().zip(&up).map(|(&g, &u)| silu(g) * u).collect();
        let mlp_out = linear_transposed(&activated, down_proj, None)?;
        outputs.push(
            hidden
                .iter()
                .zip(&mlp_out)
                .map(|(a, b)| a + b)
                .collect::<Vec<f32>>(),
        );
    }
    Ok(outputs)
}

pub struct LlamaModel {
    config: LlamaConfig,
    tensors: HashMap<String, Tensor>,
    caches: Vec<LlamaLayerCache>,
    inv_freq: Vec<f32>,
    vocab_size: usize,
    max_positions: usize,
}

impl LlamaModel {
    pub fn new(config: LlamaConfig, tensors: HashMap<String, Tensor>) -> Result<Self> {
        let embed = tensor(&tensors, "model.embed_tokens.weight")?;
        let vocabulary = row_count(embed)?;
        if columns(embed)? != config.hidden_size {
            bail!(
                "model.embed_tokens.weight has {} columns but hidden_size is {}",
                columns(embed)?,
                config.hidden_size
            );
        }
        if let Some(vocab_size) = config.vocab_size
            && vocab_size != vocabulary
        {
            bail!(
                "config vocab_size is {vocab_size} but model.embed_tokens.weight has {vocabulary} rows"
            );
        }
        if let Some(lm_head) = tensors.get("lm_head.weight")
            && (row_count(lm_head)? != vocabulary || columns(lm_head)? != config.hidden_size)
        {
            bail!(
                "lm_head.weight must have shape [{vocabulary}, {}]",
                config.hidden_size
            );
        }
        let q_dim = config.num_attention_heads * config.head_dim;
        let kv_dim = config.num_key_value_heads * config.head_dim;
        for layer in 0..config.num_hidden_layers {
            let prefix = format!("model.layers.{layer}");
            let attn = format!("{prefix}.self_attn");
            expect_shape(
                &tensors,
                &format!("{prefix}.input_layernorm.weight"),
                &[config.hidden_size],
            )?;
            expect_shape(
                &tensors,
                &format!("{prefix}.post_attention_layernorm.weight"),
                &[config.hidden_size],
            )?;
            expect_shape(
                &tensors,
                &format!("{attn}.q_proj.weight"),
                &[q_dim, config.hidden_size],
            )?;
            expect_shape(
                &tensors,
                &format!("{attn}.k_proj.weight"),
                &[kv_dim, config.hidden_size],
            )?;
            expect_shape(
                &tensors,
                &format!("{attn}.v_proj.weight"),
                &[kv_dim, config.hidden_size],
            )?;
            expect_shape(
                &tensors,
                &format!("{attn}.o_proj.weight"),
                &[config.hidden_size, q_dim],
            )?;
            for (name, dim) in [
                ("q_proj.bias", q_dim),
                ("k_proj.bias", kv_dim),
                ("v_proj.bias", kv_dim),
            ] {
                let tensor_name = format!("{attn}.{name}");
                if tensors.contains_key(&tensor_name) {
                    expect_shape(&tensors, &tensor_name, &[dim])?;
                }
            }
            for name in ["q_norm.weight", "k_norm.weight"] {
                let tensor_name = format!("{attn}.{name}");
                if tensors.contains_key(&tensor_name) {
                    expect_shape(&tensors, &tensor_name, &[config.head_dim])?;
                }
            }
            expect_shape(
                &tensors,
                &format!("{prefix}.mlp.gate_proj.weight"),
                &[config.intermediate_size, config.hidden_size],
            )?;
            expect_shape(
                &tensors,
                &format!("{prefix}.mlp.up_proj.weight"),
                &[config.intermediate_size, config.hidden_size],
            )?;
            expect_shape(
                &tensors,
                &format!("{prefix}.mlp.down_proj.weight"),
                &[config.hidden_size, config.intermediate_size],
            )?;
        }
        expect_shape(&tensors, "model.norm.weight", &[config.hidden_size])?;
        let inv_freq = (0..config.head_dim / 2)
            .map(|i| {
                1.0 / config
                    .rope_theta
                    .powf((2 * i) as f32 / config.head_dim as f32)
            })
            .collect();
        let max_positions = config.max_position_embeddings.unwrap_or(usize::MAX);
        Ok(Self {
            config,
            tensors,
            caches: Vec::new(),
            inv_freq,
            vocab_size: vocabulary,
            max_positions,
        })
    }

    fn reset_caches(&mut self) {
        self.caches = (0..self.config.num_hidden_layers)
            .map(|_| LlamaLayerCache::new(self.config.num_key_value_heads))
            .collect();
    }

    fn embedding_row(&self, token: usize) -> Result<Vec<f32>> {
        let embed = tensor(&self.tensors, "model.embed_tokens.weight")?;
        Ok(row(embed, token)
            .with_context(|| {
                format!(
                    "token id {token} is out of range for model.embed_tokens.weight with shape {:?}",
                    embed.shape
                )
            })?
            .to_vec())
    }

    fn logits_from_rows(&self, rows: &[Vec<f32>]) -> Result<Vec<f32>> {
        let last = rows
            .last()
            .context("ids.json must contain at least one token")?;
        let norm = tensor(&self.tensors, "model.norm.weight")?;
        let normalized = rms_norm(last, norm.values()?, self.config.rms_norm_eps)?;
        let head = match self.tensors.get("lm_head.weight") {
            Some(head) => head,
            None => tensor(&self.tensors, "model.embed_tokens.weight")?,
        };
        let vocabulary = row_count(head)?;
        let mut logits = Vec::with_capacity(vocabulary);
        for token in 0..vocabulary {
            logits.push(dot(&normalized, row(head, token)?));
        }
        Ok(logits)
    }

    fn forward_rows(&mut self, rows: &[Vec<f32>], positions: &[usize]) -> Result<Vec<f32>> {
        let mut rows = rows.to_vec();
        for (layer, cache) in self.caches.iter_mut().enumerate() {
            rows = layer_forward(
                &rows,
                positions,
                layer,
                &self.config,
                &self.tensors,
                &self.inv_freq,
                cache,
            )?;
        }
        self.logits_from_rows(&rows)
    }
}

impl Model for LlamaModel {
    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn max_positions(&self) -> usize {
        self.max_positions
    }

    fn logits(&mut self, ids: &[usize]) -> Result<Vec<f32>> {
        if ids.is_empty() {
            bail!("ids.json must contain at least one token");
        }
        self.reset_caches();
        let mut rows = Vec::with_capacity(ids.len());
        for &id in ids {
            rows.push(self.embedding_row(id)?);
        }
        let positions: Vec<usize> = (0..ids.len()).collect();
        self.forward_rows(&rows, &positions)
    }

    fn step(&mut self, token: usize, position: usize) -> Result<Vec<f32>> {
        let rows = vec![self.embedding_row(token)?];
        self.forward_rows(&rows, &[position])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::model::generate;
    use crate::sampling::parse_tokens;
    use crate::tensors::test_tensor as tensor;

    fn fill(len: usize, seed: usize) -> Vec<f32> {
        (0..len)
            .map(|i| ((i * 37 + seed * 11) % 19) as f32 / 19.0 - 0.5)
            .collect()
    }

    fn add(tensors: &mut HashMap<String, Tensor>, name: &str, shape: Vec<u64>, seed: usize) {
        let len = shape.iter().map(|&dim| dim as usize).product();
        tensors.insert(name.to_string(), tensor(shape, fill(len, seed)));
    }

    fn tiny_config() -> LlamaConfig {
        LlamaConfig {
            hidden_size: 4,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            num_hidden_layers: 1,
            intermediate_size: 8,
            vocab_size: Some(6),
            max_position_embeddings: Some(8),
            head_dim: 2,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
        }
    }

    fn tiny_tensors(qwen_features: bool) -> HashMap<String, Tensor> {
        let prefix = "model.layers.0";
        let attn = format!("{prefix}.self_attn");
        let mut tensors = HashMap::new();
        add(&mut tensors, "model.embed_tokens.weight", vec![6, 4], 1);
        add(&mut tensors, "model.norm.weight", vec![4], 2);
        add(
            &mut tensors,
            &format!("{prefix}.input_layernorm.weight"),
            vec![4],
            3,
        );
        add(
            &mut tensors,
            &format!("{prefix}.post_attention_layernorm.weight"),
            vec![4],
            4,
        );
        add(
            &mut tensors,
            &format!("{attn}.q_proj.weight"),
            vec![4, 4],
            5,
        );
        add(
            &mut tensors,
            &format!("{attn}.k_proj.weight"),
            vec![2, 4],
            6,
        );
        add(
            &mut tensors,
            &format!("{attn}.v_proj.weight"),
            vec![2, 4],
            7,
        );
        add(
            &mut tensors,
            &format!("{attn}.o_proj.weight"),
            vec![4, 4],
            8,
        );
        add(
            &mut tensors,
            &format!("{prefix}.mlp.gate_proj.weight"),
            vec![8, 4],
            9,
        );
        add(
            &mut tensors,
            &format!("{prefix}.mlp.up_proj.weight"),
            vec![8, 4],
            10,
        );
        add(
            &mut tensors,
            &format!("{prefix}.mlp.down_proj.weight"),
            vec![4, 8],
            11,
        );
        if qwen_features {
            add(&mut tensors, &format!("{attn}.q_proj.bias"), vec![4], 12);
            add(&mut tensors, &format!("{attn}.k_proj.bias"), vec![2], 13);
            add(&mut tensors, &format!("{attn}.v_proj.bias"), vec![2], 14);
            add(&mut tensors, &format!("{attn}.q_norm.weight"), vec![2], 15);
            add(&mut tensors, &format!("{attn}.k_norm.weight"), vec![2], 16);
            add(&mut tensors, "lm_head.weight", vec![6, 4], 17);
        }
        tensors
    }

    fn tiny_llama(qwen_features: bool) -> LlamaModel {
        LlamaModel::new(tiny_config(), tiny_tensors(qwen_features)).unwrap()
    }

    #[test]
    fn rms_norm_normalizes_and_scales() {
        let out = rms_norm(&[3.0, 4.0], &[1.0, 1.0], 0.0).unwrap();
        let denom = 12.5f32.sqrt();
        assert!((out[0] - 3.0 / denom).abs() < 1e-6);
        assert!((out[1] - 4.0 / denom).abs() < 1e-6);
    }

    #[test]
    fn rms_norm_applies_weight_and_eps() {
        let out = rms_norm(&[1.0, 1.0], &[2.0, 4.0], 1.0).unwrap();
        let denom = 2.0f32.sqrt();
        assert!((out[0] - 2.0 / denom).abs() < 1e-6);
        assert!((out[1] - 4.0 / denom).abs() < 1e-6);
    }

    #[test]
    fn rms_norm_rejects_mismatched_weight() {
        assert!(rms_norm(&[1.0, 2.0], &[1.0], 1e-6).is_err());
    }

    #[test]
    fn apply_rope_rotates_pairs_by_position() {
        let mut values = [1.0f32, 0.0];
        apply_rope(&mut values, 1, &[1.0]);
        assert!((values[0] - 1.0f32.cos()).abs() < 1e-6);
        assert!((values[1] - 1.0f32.sin()).abs() < 1e-6);
        let mut untouched = [0.3f32, -0.7];
        apply_rope(&mut untouched, 0, &[1.0]);
        assert_eq!(untouched, [0.3, -0.7]);
    }

    #[test]
    fn apply_rope_preserves_norm() {
        let mut values = [0.5f32, -0.25, 0.75, 0.1];
        let before: f32 = values.iter().map(|x| x * x).sum();
        apply_rope(&mut values, 7, &[0.5, 0.25]);
        let after: f32 = values.iter().map(|x| x * x).sum();
        assert!((before - after).abs() < 1e-5, "{before} != {after}");
    }

    #[test]
    fn llama_model_step_matches_full_forward() {
        for qwen_features in [false, true] {
            let mut direct = tiny_llama(qwen_features);
            let full = direct.logits(&[1, 2, 3]).unwrap();
            let mut stepped = tiny_llama(qwen_features);
            let _prompt = stepped.logits(&[1, 2]).unwrap();
            let step_logits = stepped.step(3, 2).unwrap();
            assert_eq!(full.len(), 6);
            for (a, b) in full.iter().zip(&step_logits) {
                assert!(
                    (a - b).abs() < 1e-5,
                    "qwen_features={qwen_features}: {a} != {b}"
                );
            }
        }
    }

    #[test]
    fn llama_model_generates_greedy_tokens() {
        let mut llama = tiny_llama(false);
        let tokens = parse_tokens(r#"{"count": 3}"#).unwrap();
        let generated = generate(&mut llama, &[0, 1], &tokens, &[0.0; 3]).unwrap();
        assert_eq!(generated.len(), 3);
        assert!(generated.iter().all(|&id| id < 6));
    }

    #[test]
    fn llama_model_reports_vocab_and_positions() {
        let llama = tiny_llama(false);
        assert_eq!(llama.vocab_size(), 6);
        assert_eq!(llama.max_positions(), 8);
    }

    #[test]
    fn llama_model_rejects_missing_tensors() {
        let mut tensors = tiny_tensors(false);
        tensors.remove("model.layers.0.mlp.gate_proj.weight");
        let error = LlamaModel::new(tiny_config(), tensors)
            .err()
            .expect("missing gate_proj should fail")
            .to_string();
        assert!(
            error.contains("missing model.layers.0.mlp.gate_proj.weight"),
            "{error}"
        );
    }

    #[test]
    fn llama_model_rejects_wrong_shapes() {
        let mut tensors = tiny_tensors(false);
        add(
            &mut tensors,
            "model.layers.0.self_attn.q_proj.weight",
            vec![3, 4],
            5,
        );
        let error = LlamaModel::new(tiny_config(), tensors)
            .err()
            .expect("wrong q_proj shape should fail")
            .to_string();
        assert!(
            error.contains("model.layers.0.self_attn.q_proj.weight has shape"),
            "{error}"
        );
    }

    #[test]
    fn llama_model_rejects_vocab_mismatch() {
        let mut config = tiny_config();
        config.vocab_size = Some(5);
        let error = LlamaModel::new(config, tiny_tensors(false))
            .err()
            .expect("vocab mismatch should fail")
            .to_string();
        assert!(
            error.contains("config vocab_size is 5 but model.embed_tokens.weight has 6 rows"),
            "{error}"
        );
    }
}
