use std::collections::HashMap;

use anyhow::{Context, Result, bail};

use crate::config::Gpt2Config;
use crate::math::{dot, linear, softmax};
use crate::model::Model;
use crate::tensors::{Tensor, columns, row, row_count, tensor};

#[derive(Debug)]
pub struct LayerCache {
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

impl LayerCache {
    pub fn new(n_head: usize) -> Self {
        Self {
            keys: vec![Vec::new(); n_head],
            values: vec![Vec::new(); n_head],
        }
    }
}

pub fn attention(
    rows: &[Vec<f32>],
    c_attn_weight: &Tensor,
    c_attn_bias: &Tensor,
    c_proj_weight: &Tensor,
    c_proj_bias: &Tensor,
    config: &Gpt2Config,
    cache: &mut LayerCache,
) -> Result<Vec<Vec<f32>>> {
    let n_embd = config.n_embd;
    let n_head = config.n_head;
    let head_size = n_embd / n_head;
    let qkv_width = columns(c_attn_weight)?;
    if qkv_width != 3 * n_embd {
        bail!(
            "c_attn.weight must have {} columns, found {qkv_width}",
            3 * n_embd
        );
    }
    let scale = (head_size as f32).sqrt();
    let mut outputs = Vec::with_capacity(rows.len());
    for row in rows {
        let projected = linear(row, c_attn_weight, c_attn_bias)?;
        let q = &projected[..n_embd];
        let mut mixed = vec![0.0; n_embd];
        for head in 0..n_head {
            let start = head * head_size;
            let q_head = &q[start..start + head_size];
            cache.keys[head]
                .extend_from_slice(&projected[n_embd + start..n_embd + start + head_size]);
            cache.values[head]
                .extend_from_slice(&projected[2 * n_embd + start..2 * n_embd + start + head_size]);
            let scores: Vec<f32> = cache.keys[head]
                .chunks_exact(head_size)
                .map(|key| dot(q_head, key) / scale)
                .collect();
            let weights = softmax(&scores);
            let mixed_head = &mut mixed[start..start + head_size];
            for (weight, value) in weights
                .iter()
                .zip(cache.values[head].chunks_exact(head_size))
            {
                for (out, &v) in mixed_head.iter_mut().zip(value) {
                    *out += weight * v;
                }
            }
        }
        outputs.push(linear(&mixed, c_proj_weight, c_proj_bias)?);
    }
    Ok(outputs)
}

fn layer_norm(row: &[f32], weight: &Tensor, bias: &Tensor) -> Result<Vec<f32>> {
    let n = row.len();
    let weight_values = weight.values()?;
    let bias_values = bias.values()?;
    if weight_values.len() != n || bias_values.len() != n {
        bail!(
            "layer norm expects {n} weights and {n} biases, got {} and {}",
            weight_values.len(),
            bias_values.len()
        );
    }
    let mean = row.iter().sum::<f32>() / n as f32;
    let variance = row.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / n as f32;
    let denom = (variance + 0.00001).sqrt();
    Ok(row
        .iter()
        .zip(weight_values)
        .zip(bias_values)
        .map(|((x, &w), &b)| (x - mean) / denom * w + b)
        .collect())
}

fn gelu(x: f32) -> f32 {
    let c = (2.0 / std::f32::consts::PI).sqrt();
    0.5 * x * (1.0 + (c * (x + 0.044715 * x * x * x)).tanh())
}

fn mlp(
    rows: &[Vec<f32>],
    c_fc_weight: &Tensor,
    c_fc_bias: &Tensor,
    c_proj_weight: &Tensor,
    c_proj_bias: &Tensor,
) -> Result<Vec<Vec<f32>>> {
    rows.iter()
        .map(|row| {
            let mut hidden = linear(row, c_fc_weight, c_fc_bias)?;
            for value in &mut hidden {
                *value = gelu(*value);
            }
            linear(&hidden, c_proj_weight, c_proj_bias)
        })
        .collect()
}

fn residual_add(rows: &[Vec<f32>], delta: Vec<Vec<f32>>) -> Vec<Vec<f32>> {
    rows.iter()
        .zip(delta)
        .map(|(row, out)| row.iter().zip(out).map(|(a, b)| a + b).collect())
        .collect()
}

pub fn block_layer(
    rows: &[Vec<f32>],
    tensors: &HashMap<String, Tensor>,
    layer: usize,
    config: &Gpt2Config,
    cache: &mut LayerCache,
) -> Result<Vec<Vec<f32>>> {
    let prefix = format!("h.{layer}");
    let ln1_weight = tensor(tensors, &format!("{prefix}.ln_1.weight"))?;
    let ln1_bias = tensor(tensors, &format!("{prefix}.ln_1.bias"))?;
    let attn_prefix = format!("{prefix}.attn");
    let c_attn_weight = tensor(tensors, &format!("{attn_prefix}.c_attn.weight"))?;
    let c_attn_bias = tensor(tensors, &format!("{attn_prefix}.c_attn.bias"))?;
    let c_proj_weight = tensor(tensors, &format!("{attn_prefix}.c_proj.weight"))?;
    let c_proj_bias = tensor(tensors, &format!("{attn_prefix}.c_proj.bias"))?;
    let ln2_weight = tensor(tensors, &format!("{prefix}.ln_2.weight"))?;
    let ln2_bias = tensor(tensors, &format!("{prefix}.ln_2.bias"))?;
    let mlp_prefix = format!("{prefix}.mlp");
    let c_fc_weight = tensor(tensors, &format!("{mlp_prefix}.c_fc.weight"))?;
    let c_fc_bias = tensor(tensors, &format!("{mlp_prefix}.c_fc.bias"))?;
    let mlp_proj_weight = tensor(tensors, &format!("{mlp_prefix}.c_proj.weight"))?;
    let mlp_proj_bias = tensor(tensors, &format!("{mlp_prefix}.c_proj.bias"))?;
    let normalized_1 = rows
        .iter()
        .map(|row| layer_norm(row, ln1_weight, ln1_bias))
        .collect::<Result<Vec<_>>>()?;
    let attended = attention(
        &normalized_1,
        c_attn_weight,
        c_attn_bias,
        c_proj_weight,
        c_proj_bias,
        config,
        cache,
    )?;
    let hidden = residual_add(rows, attended);
    let normalized_2 = hidden
        .iter()
        .map(|row| layer_norm(row, ln2_weight, ln2_bias))
        .collect::<Result<Vec<_>>>()?;
    let projected = mlp(
        &normalized_2,
        c_fc_weight,
        c_fc_bias,
        mlp_proj_weight,
        mlp_proj_bias,
    )?;
    Ok(residual_add(&hidden, projected))
}

fn block_row(
    row: Vec<f32>,
    tensors: &HashMap<String, Tensor>,
    layer: usize,
    config: &Gpt2Config,
    cache: &mut LayerCache,
) -> Result<Vec<f32>> {
    let mut rows = block_layer(&[row], tensors, layer, config, cache)?;
    rows.pop().context("block must return one row")
}

pub fn embed_row(id: usize, position: usize, wte: &Tensor, wpe: &Tensor) -> Result<Vec<f32>> {
    let token_row = row(wte, id).with_context(|| {
        format!(
            "token id {id} is out of range for wte with shape {:?}",
            wte.shape
        )
    })?;
    let position_row = row(wpe, position).with_context(|| {
        format!(
            "position {position} is out of range for wpe with shape {:?}",
            wpe.shape
        )
    })?;
    Ok(token_row
        .iter()
        .zip(position_row)
        .map(|(token, position)| token + position)
        .collect())
}

pub fn embedding_rows(ids: &[usize], wte: &Tensor, wpe: &Tensor) -> Result<Vec<Vec<f32>>> {
    let width = columns(wte)?;
    if columns(wpe)? != width {
        bail!("wte.weight and wpe.weight have different widths");
    }
    let mut embeddings = Vec::with_capacity(ids.len());
    for (position, &id) in ids.iter().enumerate() {
        embeddings.push(embed_row(id, position, wte, wpe)?);
    }
    Ok(embeddings)
}

pub fn row_logits(
    last: &[f32],
    wte: &Tensor,
    lnf_weight: &Tensor,
    lnf_bias: &Tensor,
) -> Result<Vec<f32>> {
    let normalized = layer_norm(last, lnf_weight, lnf_bias)?;
    let vocab_size = row_count(wte)?;
    let mut logits = Vec::with_capacity(vocab_size);
    for token in 0..vocab_size {
        logits.push(dot(&normalized, row(wte, token)?));
    }
    Ok(logits)
}

pub fn token_logits(
    rows: &[Vec<f32>],
    wte: &Tensor,
    lnf_weight: &Tensor,
    lnf_bias: &Tensor,
) -> Result<Vec<f32>> {
    let last = rows
        .last()
        .context("ids.json must contain at least one token")?;
    row_logits(last, wte, lnf_weight, lnf_bias)
}

pub fn check_config_matches(config: &Gpt2Config, wte: &Tensor, wpe: &Tensor) -> Result<()> {
    let vocabulary = row_count(wte)?;
    if let Some(vocab_size) = config.vocab_size
        && vocab_size != vocabulary
    {
        bail!("config vocab_size is {vocab_size} but wte.weight has {vocabulary} rows");
    }
    let positions = row_count(wpe)?;
    if let Some(n_positions) = config.n_positions
        && n_positions != positions
    {
        bail!("config n_positions is {n_positions} but wpe.weight has {positions} rows");
    }
    Ok(())
}

pub struct Gpt2Model {
    config: Gpt2Config,
    tensors: HashMap<String, Tensor>,
    caches: Vec<LayerCache>,
    vocab_size: usize,
    max_positions: usize,
}

impl Gpt2Model {
    pub fn new(config: Gpt2Config, tensors: HashMap<String, Tensor>) -> Result<Self> {
        let wte = tensor(&tensors, "wte.weight")?;
        let wpe = tensor(&tensors, "wpe.weight")?;
        check_config_matches(&config, wte, wpe)?;
        let vocab_size = row_count(wte)?;
        let max_positions = row_count(wpe)?;
        Ok(Self {
            config,
            tensors,
            caches: Vec::new(),
            vocab_size,
            max_positions,
        })
    }
}

impl Model for Gpt2Model {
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
        let wte = tensor(&self.tensors, "wte.weight")?;
        let wpe = tensor(&self.tensors, "wpe.weight")?;
        let lnf_weight = tensor(&self.tensors, "ln_f.weight")?;
        let lnf_bias = tensor(&self.tensors, "ln_f.bias")?;
        self.caches = (0..self.config.n_layer)
            .map(|_| LayerCache::new(self.config.n_head))
            .collect();
        let mut rows = embedding_rows(ids, wte, wpe)?;
        for (layer, cache) in self.caches.iter_mut().enumerate() {
            rows = block_layer(&rows, &self.tensors, layer, &self.config, cache)?;
        }
        token_logits(&rows, wte, lnf_weight, lnf_bias)
    }

    fn step(&mut self, token: usize, position: usize) -> Result<Vec<f32>> {
        let wte = tensor(&self.tensors, "wte.weight")?;
        let wpe = tensor(&self.tensors, "wpe.weight")?;
        let lnf_weight = tensor(&self.tensors, "ln_f.weight")?;
        let lnf_bias = tensor(&self.tensors, "ln_f.bias")?;
        let mut row = embed_row(token, position, wte, wpe)?;
        for (layer, cache) in self.caches.iter_mut().enumerate() {
            row = block_row(row, &self.tensors, layer, &self.config, cache)?;
        }
        row_logits(&row, wte, lnf_weight, lnf_bias)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::sampling::parse_tokens;
    use crate::tensors::test_tensor as tensor;

    #[test]
    fn layer_norm_matches_example_row() {
        let weight = tensor(vec![2], vec![1.0, 1.0]);
        let bias = tensor(vec![2], vec![0.0, 0.0]);
        let out = layer_norm(&[1.0, 2.0], &weight, &bias).unwrap();
        assert!((out[0] + 0.99998).abs() < 1e-4);
        assert!((out[1] - 0.99998).abs() < 1e-4);
    }

    #[test]
    fn layer_norm_matches_scaled_rows() {
        let weight = tensor(vec![4], vec![1.0; 4]);
        let bias = tensor(vec![4], vec![0.0; 4]);
        let small = layer_norm(&[2.0, 4.0, 6.0, 8.0], &weight, &bias).unwrap();
        let large = layer_norm(&[20.0, 40.0, 60.0, 80.0], &weight, &bias).unwrap();
        for (a, b) in small.iter().zip(&large) {
            assert!((a - b).abs() < 1e-3);
        }
        let expected = [-1.34164, -0.44721, 0.44721, 1.34164];
        for (got, want) in small.iter().zip(expected) {
            assert!((got - want).abs() < 1e-4);
        }
    }

    #[test]
    fn layer_norm_applies_weight_and_bias() {
        let weight = tensor(vec![2], vec![2.0, 2.0]);
        let bias = tensor(vec![2], vec![10.0, 20.0]);
        let out = layer_norm(&[1.0, 2.0], &weight, &bias).unwrap();
        assert!((out[0] - 8.00004).abs() < 1e-3);
        assert!((out[1] - 21.99996).abs() < 1e-3);
    }

    #[test]
    fn layer_norm_constant_row_returns_bias() {
        let weight = tensor(vec![2], vec![1.0, 1.0]);
        let bias = tensor(vec![2], vec![3.0, 4.0]);
        assert_eq!(
            layer_norm(&[5.0, 5.0], &weight, &bias).unwrap(),
            vec![3.0, 4.0]
        );
    }

    #[test]
    fn layer_norm_rejects_mismatched_weight() {
        let weight = tensor(vec![1], vec![1.0]);
        let bias = tensor(vec![2], vec![0.0, 0.0]);
        assert!(layer_norm(&[1.0, 2.0], &weight, &bias).is_err());
    }

    #[test]
    fn gelu_matches_reference_values() {
        assert_eq!(gelu(0.0), 0.0);
        assert!((gelu(1.0) - 0.841192).abs() < 1e-4);
        assert!((gelu(-1.0) + 0.158808).abs() < 1e-4);
        assert!((gelu(2.0) - 1.9546).abs() < 1e-4);
        assert!((gelu(-3.0) + 0.003637).abs() < 1e-4);
    }

    #[test]
    fn mlp_widens_then_projects_back() {
        let mut fc = vec![0.0; 16];
        fc[0] = 1.0;
        fc[9] = 1.0;
        let mut project = vec![0.0; 16];
        project[0] = 1.0;
        project[3] = 1.0;
        let out = mlp(
            &[vec![-0.99998, 0.99998]],
            &tensor(vec![2, 8], fc),
            &tensor(vec![8], vec![0.0; 8]),
            &tensor(vec![8, 2], project),
            &tensor(vec![2], vec![0.0; 2]),
        )
        .unwrap();
        assert_eq!(out.len(), 1);
        assert!((out[0][0] + 0.158808).abs() < 1e-4);
        assert!((out[0][1] - 0.84119).abs() < 1e-4);
    }

    #[test]
    fn mlp_rejects_wrong_input_width() {
        let c_fc_weight = tensor(vec![2, 8], vec![0.0; 16]);
        let c_fc_bias = tensor(vec![8], vec![0.0; 8]);
        let c_proj_weight = tensor(vec![8, 2], vec![0.0; 16]);
        let c_proj_bias = tensor(vec![2], vec![0.0; 2]);
        assert!(
            mlp(
                &[vec![1.0, 2.0, 3.0]],
                &c_fc_weight,
                &c_fc_bias,
                &c_proj_weight,
                &c_proj_bias
            )
            .is_err()
        );
    }

    #[test]
    fn token_logits_matches_example() {
        let wte = tensor(vec![2, 2], vec![1.0, 1.0, 1.0, -1.0]);
        let weight = tensor(vec![2], vec![0.0, 0.0]);
        let bias = tensor(vec![2], vec![1.0, -1.0]);
        let out = token_logits(&[vec![3.0, 4.0]], &wte, &weight, &bias).unwrap();
        assert_eq!(out, vec![0.0, 2.0]);
    }

    #[test]
    fn token_logits_scores_only_last_row() {
        let wte = tensor(vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]);
        let weight = tensor(vec![2], vec![1.0, 1.0]);
        let bias = tensor(vec![2], vec![0.0, 0.0]);
        let out =
            token_logits(&[vec![100.0, 100.0], vec![1.0, 2.0]], &wte, &weight, &bias).unwrap();
        assert!((out[0] + 0.99998).abs() < 1e-4);
        assert!((out[1] - 0.99998).abs() < 1e-4);
    }

    #[test]
    fn token_logits_rejects_empty_rows() {
        let wte = tensor(vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]);
        let weight = tensor(vec![2], vec![1.0, 1.0]);
        let bias = tensor(vec![2], vec![0.0, 0.0]);
        assert!(token_logits(&[], &wte, &weight, &bias).is_err());
    }

    #[test]
    fn greedy_example_picks_token_one_twice() {
        let mut tensors = HashMap::new();
        tensors.insert(
            "wte.weight".to_string(),
            tensor(vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]),
        );
        tensors.insert("wpe.weight".to_string(), tensor(vec![4, 2], vec![0.0; 8]));
        tensors.insert("ln_f.weight".to_string(), tensor(vec![2], vec![0.0, 0.0]));
        tensors.insert("ln_f.bias".to_string(), tensor(vec![2], vec![0.0, 1.0]));
        let config = Gpt2Config {
            n_embd: 2,
            n_head: 1,
            n_layer: 0,
            n_positions: None,
            vocab_size: None,
        };
        let mut model = Gpt2Model::new(config, tensors).unwrap();
        let tokens = parse_tokens(r#"{"count": 2}"#).unwrap();
        let generated = crate::model::generate(&mut model, &[0], &tokens, &[0.0; 2]).unwrap();
        assert_eq!(generated, vec![1, 1]);
    }

    #[test]
    fn cached_attention_matches_full_attention() {
        let config = Gpt2Config {
            n_embd: 2,
            n_head: 1,
            n_layer: 0,
            n_positions: None,
            vocab_size: None,
        };
        let c_attn_weight = tensor(
            vec![2, 6],
            vec![
                0.1, -0.2, 0.3, 0.4, -0.5, 0.6, 0.2, 0.1, -0.3, 0.5, 0.2, 0.7,
            ],
        );
        let c_attn_bias = tensor(vec![6], vec![0.05, -0.05, 0.1, 0.0, -0.1, 0.2]);
        let c_proj_weight = tensor(vec![2, 2], vec![0.5, -0.4, 0.3, 0.2]);
        let c_proj_bias = tensor(vec![2], vec![0.1, -0.1]);
        let rows = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![0.5, 0.5]];
        let mut full_cache = LayerCache::new(1);
        let full = attention(
            &rows,
            &c_attn_weight,
            &c_attn_bias,
            &c_proj_weight,
            &c_proj_bias,
            &config,
            &mut full_cache,
        )
        .unwrap();
        let mut cache = LayerCache::new(1);
        let first = attention(
            &rows[..2],
            &c_attn_weight,
            &c_attn_bias,
            &c_proj_weight,
            &c_proj_bias,
            &config,
            &mut cache,
        )
        .unwrap();
        let second = attention(
            &rows[2..],
            &c_attn_weight,
            &c_attn_bias,
            &c_proj_weight,
            &c_proj_bias,
            &config,
            &mut cache,
        )
        .unwrap();
        assert_eq!(first.as_slice(), &full[..2]);
        assert_eq!(second.as_slice(), &full[2..]);
    }

    #[test]
    fn embed_row_matches_embedding_rows() {
        let wte = tensor(vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]);
        let wpe = tensor(vec![4, 2], vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 3.0, 0.0]);
        let ids = [1, 0, 1];
        let rows = embedding_rows(&ids, &wte, &wpe).unwrap();
        for (position, &id) in ids.iter().enumerate() {
            assert_eq!(embed_row(id, position, &wte, &wpe).unwrap(), rows[position]);
        }
    }

    #[test]
    fn check_config_matches_compares_vocab_and_positions() {
        let wte = tensor(vec![12, 2], vec![0.0; 24]);
        let wpe = tensor(vec![16, 2], vec![0.0; 32]);
        let matching = Gpt2Config {
            n_embd: 2,
            n_head: 1,
            n_layer: 0,
            n_positions: Some(16),
            vocab_size: Some(12),
        };
        assert!(check_config_matches(&matching, &wte, &wpe).is_ok());
        let wrong_vocab = Gpt2Config {
            n_embd: 2,
            n_head: 1,
            n_layer: 0,
            n_positions: None,
            vocab_size: Some(99),
        };
        let error = check_config_matches(&wrong_vocab, &wte, &wpe)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("config vocab_size is 99 but wte.weight has 12 rows"),
            "{error}"
        );
        let wrong_positions = Gpt2Config {
            n_embd: 2,
            n_head: 1,
            n_layer: 0,
            n_positions: Some(99),
            vocab_size: None,
        };
        let error = check_config_matches(&wrong_positions, &wte, &wpe)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("config n_positions is 99 but wpe.weight has 16 rows"),
            "{error}"
        );
    }

    fn tiny_model() -> Gpt2Model {
        let mut tensors = HashMap::new();
        tensors.insert(
            "wte.weight".to_string(),
            tensor(vec![4, 2], vec![0.5, -0.5, 0.25, 0.75, -1.0, 0.5, 0.1, 0.2]),
        );
        tensors.insert(
            "wpe.weight".to_string(),
            tensor(vec![4, 2], vec![0.0, 0.0, 0.1, 0.0, 0.0, 0.1, 0.2, 0.2]),
        );
        tensors.insert("ln_f.weight".to_string(), tensor(vec![2], vec![1.0, 1.0]));
        tensors.insert("ln_f.bias".to_string(), tensor(vec![2], vec![0.0, 0.0]));
        let config = Gpt2Config {
            n_embd: 2,
            n_head: 1,
            n_layer: 1,
            n_positions: Some(4),
            vocab_size: Some(4),
        };
        let insert = |tensors: &mut HashMap<String, Tensor>,
                      name: &str,
                      shape: Vec<u64>,
                      values: Vec<f32>| {
            tensors.insert(name.to_string(), tensor(shape, values));
        };
        let prefix = "h.0";
        insert(
            &mut tensors,
            &format!("{prefix}.ln_1.weight"),
            vec![2],
            vec![1.0, 1.0],
        );
        insert(
            &mut tensors,
            &format!("{prefix}.ln_1.bias"),
            vec![2],
            vec![0.0, 0.0],
        );
        insert(
            &mut tensors,
            &format!("{prefix}.attn.c_attn.weight"),
            vec![2, 6],
            vec![0.1; 12],
        );
        insert(
            &mut tensors,
            &format!("{prefix}.attn.c_attn.bias"),
            vec![6],
            vec![0.0; 6],
        );
        insert(
            &mut tensors,
            &format!("{prefix}.attn.c_proj.weight"),
            vec![2, 2],
            vec![0.2, -0.1, 0.3, 0.4],
        );
        insert(
            &mut tensors,
            &format!("{prefix}.attn.c_proj.bias"),
            vec![2],
            vec![0.0, 0.0],
        );
        insert(
            &mut tensors,
            &format!("{prefix}.ln_2.weight"),
            vec![2],
            vec![1.0, 1.0],
        );
        insert(
            &mut tensors,
            &format!("{prefix}.ln_2.bias"),
            vec![2],
            vec![0.0, 0.0],
        );
        insert(
            &mut tensors,
            &format!("{prefix}.mlp.c_fc.weight"),
            vec![2, 8],
            vec![0.05; 16],
        );
        insert(
            &mut tensors,
            &format!("{prefix}.mlp.c_fc.bias"),
            vec![8],
            vec![0.0; 8],
        );
        insert(
            &mut tensors,
            &format!("{prefix}.mlp.c_proj.weight"),
            vec![8, 2],
            vec![0.05; 16],
        );
        insert(
            &mut tensors,
            &format!("{prefix}.mlp.c_proj.bias"),
            vec![2],
            vec![0.0, 0.0],
        );
        Gpt2Model::new(config, tensors).unwrap()
    }

    #[test]
    fn gpt2_model_step_matches_full_forward() {
        let mut direct = tiny_model();
        let full = direct.logits(&[1, 2, 3]).unwrap();
        let mut stepped = tiny_model();
        let _prompt = stepped.logits(&[1, 2]).unwrap();
        let step_logits = stepped.step(3, 2).unwrap();
        assert_eq!(full.len(), 4);
        for (a, b) in full.iter().zip(&step_logits) {
            assert!((a - b).abs() < 1e-6, "{a} != {b}");
        }
    }

    #[test]
    fn gpt2_model_reports_vocab_and_positions() {
        let model = tiny_model();
        assert_eq!(model.vocab_size(), 4);
        assert_eq!(model.max_positions(), 4);
    }
}
