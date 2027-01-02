use std::collections::HashMap;

use anyhow::{Context, Result, bail};

use crate::config::Gpt2Config;
use crate::math::{dot, dot_rows, linear, softmax_in_place};
use crate::model::Model;
use crate::tensors::{Tensor, TensorChecks, columns, row, row_count, tensor};

#[derive(Debug)]
pub struct LayerCache {
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

impl LayerCache {
    pub fn new(n_head: usize) -> Result<Self> {
        let mut keys = Vec::new();
        keys.try_reserve_exact(n_head)
            .with_context(|| format!("cannot allocate KV cache for {n_head} heads"))?;
        keys.resize_with(n_head, Vec::new);
        let mut values = Vec::new();
        values
            .try_reserve_exact(n_head)
            .with_context(|| format!("cannot allocate KV cache for {n_head} heads"))?;
        values.resize_with(n_head, Vec::new);
        Ok(Self { keys, values })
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
    let expected_qkv = config.qkv_width()?;
    let head_size = n_embd / n_head;
    let qkv_width = columns(c_attn_weight)?;
    if qkv_width != expected_qkv {
        bail!("c_attn.weight must have {expected_qkv} columns, found {qkv_width}");
    }
    let scale = (head_size as f32).sqrt();
    let mut outputs = Vec::with_capacity(rows.len());
    let mut scores = Vec::new();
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
            scores.clear();
            scores.extend(
                cache.keys[head]
                    .chunks_exact(head_size)
                    .map(|key| dot(q_head, key) / scale),
            );
            softmax_in_place(&mut scores);
            let mixed_head = &mut mixed[start..start + head_size];
            for (weight, value) in scores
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
    if !denom.is_finite() || denom <= 0.0 {
        bail!("LayerNorm denominator must be finite and positive, got {denom}");
    }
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

fn residual_add(rows: &[Vec<f32>], delta: Vec<Vec<f32>>) -> Result<Vec<Vec<f32>>> {
    if rows.len() != delta.len() {
        bail!(
            "residual addition expects {} rows, got {}",
            rows.len(),
            delta.len()
        );
    }
    rows.iter()
        .zip(delta)
        .map(|(row, out)| {
            if row.len() != out.len() {
                bail!(
                    "residual row width mismatch: {} and {}",
                    row.len(),
                    out.len()
                );
            }
            Ok(row.iter().zip(out).map(|(a, b)| a + b).collect())
        })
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
        .enumerate()
        .map(|(i, row)| {
            layer_norm(row, ln1_weight, ln1_bias).with_context(|| format!("{prefix}.ln_1 row {i}"))
        })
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
    let hidden = residual_add(rows, attended)?;
    let normalized_2 = hidden
        .iter()
        .enumerate()
        .map(|(i, row)| {
            layer_norm(row, ln2_weight, ln2_bias).with_context(|| format!("{prefix}.ln_2 row {i}"))
        })
        .collect::<Result<Vec<_>>>()?;
    let projected = mlp(
        &normalized_2,
        c_fc_weight,
        c_fc_bias,
        mlp_proj_weight,
        mlp_proj_bias,
    )?;
    residual_add(&hidden, projected)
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
        .zip(position_row.iter())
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
    dot_rows(&normalized, wte)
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

fn validate_attention_layer_with_qkv(
    config: &Gpt2Config,
    checks: &mut TensorChecks<'_>,
    layer: usize,
    qkv_width: usize,
) -> Result<()> {
    let attn = format!("h.{layer}.attn");
    checks.expect_shape(
        &format!("{attn}.c_attn.weight"),
        &[config.n_embd, qkv_width],
    )?;
    checks.expect_shape(&format!("{attn}.c_attn.bias"), &[qkv_width])?;
    checks.expect_shape(
        &format!("{attn}.c_proj.weight"),
        &[config.n_embd, config.n_embd],
    )?;
    checks.expect_shape(&format!("{attn}.c_proj.bias"), &[config.n_embd])?;
    Ok(())
}

pub fn validate_attention_layer(
    config: &Gpt2Config,
    tensors: &HashMap<String, Tensor>,
    layer: usize,
) -> Result<()> {
    let qkv_width = config.qkv_width()?;
    validate_attention_layer_with_qkv(config, &mut TensorChecks::new(tensors), layer, qkv_width)
}

pub fn validate_block_layer(
    config: &Gpt2Config,
    tensors: &HashMap<String, Tensor>,
    layer: usize,
) -> Result<()> {
    check_block(config, &mut TensorChecks::new(tensors), layer)
}

fn check_block(config: &Gpt2Config, checks: &mut TensorChecks<'_>, layer: usize) -> Result<()> {
    let qkv_width = config.qkv_width()?;
    let prefix = format!("h.{layer}");
    let mlp = format!("{prefix}.mlp");
    checks.expect_shape(&format!("{prefix}.ln_1.weight"), &[config.n_embd])?;
    checks.expect_shape(&format!("{prefix}.ln_1.bias"), &[config.n_embd])?;
    validate_attention_layer_with_qkv(config, checks, layer, qkv_width)?;
    checks.expect_shape(&format!("{prefix}.ln_2.weight"), &[config.n_embd])?;
    checks.expect_shape(&format!("{prefix}.ln_2.bias"), &[config.n_embd])?;
    let fc_weight = checks.take(&format!("{mlp}.c_fc.weight"))?;
    let [fc_rows, fc_cols] = fc_weight.shape.as_slice() else {
        bail!("{mlp}.c_fc.weight must have shape [in, out]");
    };
    let fc_rows =
        usize::try_from(*fc_rows).context("c_fc.weight row count does not fit in usize")?;
    if fc_rows != config.n_embd {
        bail!(
            "{mlp}.c_fc.weight has shape {:?} but expected first dimension {}",
            fc_weight.shape,
            config.n_embd
        );
    }
    let inner =
        usize::try_from(*fc_cols).context("c_fc.weight output width does not fit in usize")?;
    if inner == 0 {
        bail!("{mlp}.c_fc.weight must have a positive output width");
    }
    if let Some(expected) = config.n_inner
        && inner != expected
    {
        bail!("config n_inner is {expected} but {mlp}.c_fc.weight has output width {inner}");
    }
    checks.expect_shape(&format!("{mlp}.c_fc.bias"), &[inner])?;
    checks.expect_shape(&format!("{mlp}.c_proj.weight"), &[inner, config.n_embd])?;
    checks.expect_shape(&format!("{mlp}.c_proj.bias"), &[config.n_embd])?;
    Ok(())
}

pub struct Gpt2Model {
    config: Gpt2Config,
    tensors: HashMap<String, Tensor>,
    caches: Vec<LayerCache>,
    vocab_size: usize,
    max_positions: usize,
    next_position: Option<usize>,
}

impl Gpt2Model {
    pub fn new(config: Gpt2Config, tensors: HashMap<String, Tensor>) -> Result<Self> {
        let _qkv_width = config.qkv_width()?;
        let wte = tensor(&tensors, "wte.weight")?;
        let wpe = tensor(&tensors, "wpe.weight")?;
        check_config_matches(&config, wte, wpe)?;
        let vocab_size = row_count(wte)?;
        let max_positions = row_count(wpe)?;
        let mut checks = TensorChecks::new(&tensors);
        checks.expect_shape("wte.weight", &[vocab_size, config.n_embd])?;
        checks.expect_shape("wpe.weight", &[max_positions, config.n_embd])?;
        checks.expect_shape("ln_f.weight", &[config.n_embd])?;
        checks.expect_shape("ln_f.bias", &[config.n_embd])?;
        crate::tensors::check_layer_indices(&tensors, "h.", config.n_layer)?;
        if tensors.contains_key("lm_head.weight") {
            checks.expect_shape("lm_head.weight", &[vocab_size, config.n_embd])?;
        }
        for layer in 0..config.n_layer {
            check_block(&config, &mut checks, layer)?;
            let mask = format!("h.{layer}.attn.bias");
            if tensors.contains_key(&mask) {
                let bias = checks.expect_shape(&mask, &[1, 1, max_positions, max_positions])?;
                for (i, row) in bias
                    .values()?
                    .chunks_exact(max_positions.max(1))
                    .enumerate()
                {
                    if row[..=i].iter().any(|&v| v != 1.0) || row[i + 1..].iter().any(|&v| v != 0.0)
                    {
                        bail!("{mask} must be a causal mask");
                    }
                }
            }
        }
        checks.finish()?;
        Ok(Self {
            config,
            tensors,
            caches: Vec::new(),
            vocab_size,
            max_positions,
            next_position: None,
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

    fn validate_cache(&self, positions: usize) -> Result<()> {
        crate::model::validate_cache_size(
            positions,
            self.config.n_layer,
            self.config.n_head,
            self.config.n_embd / self.config.n_head,
        )
    }

    fn reset(&mut self) {
        self.next_position = None;
        self.caches.clear();
    }

    fn logits(&mut self, ids: &[usize]) -> Result<Vec<f32>> {
        self.reset();
        if ids.is_empty() {
            bail!("ids.json must contain at least one token");
        }
        let wte = tensor(&self.tensors, "wte.weight")?;
        let wpe = tensor(&self.tensors, "wpe.weight")?;
        let lnf_weight = tensor(&self.tensors, "ln_f.weight")?;
        let lnf_bias = tensor(&self.tensors, "ln_f.bias")?;
        let mut rows = embedding_rows(ids, wte, wpe)?;
        let mut caches = (0..self.config.n_layer)
            .map(|_| LayerCache::new(self.config.n_head))
            .collect::<Result<Vec<_>>>()?;
        for (layer, cache) in caches.iter_mut().enumerate() {
            rows = block_layer(&rows, &self.tensors, layer, &self.config, cache)?;
        }
        let logits = token_logits(&rows, wte, lnf_weight, lnf_bias)?;
        self.caches = caches;
        self.next_position = Some(ids.len());
        Ok(logits)
    }

    fn step(&mut self, token: usize) -> Result<Vec<f32>> {
        let position = self
            .next_position
            .context("step requires a prior logits call")?;
        if token >= self.vocab_size {
            bail!(
                "token id {token} is outside the vocabulary ({} tokens)",
                self.vocab_size
            );
        }
        if position >= self.max_positions {
            bail!(
                "position {position} exceeds the model's {} positions",
                self.max_positions
            );
        }
        let wte = tensor(&self.tensors, "wte.weight")?;
        let wpe = tensor(&self.tensors, "wpe.weight")?;
        let lnf_weight = tensor(&self.tensors, "ln_f.weight")?;
        let lnf_bias = tensor(&self.tensors, "ln_f.bias")?;
        let mut row = embed_row(token, position, wte, wpe)?;
        self.next_position = None;
        let mut caches = std::mem::take(&mut self.caches);
        for (layer, cache) in caches.iter_mut().enumerate() {
            row = block_row(row, &self.tensors, layer, &self.config, cache)?;
        }
        let logits = row_logits(&row, wte, lnf_weight, lnf_bias)?;
        self.caches = caches;
        self.next_position = Some(position + 1);
        Ok(logits)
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
    fn layer_norm_rejects_overflow_before_division() {
        let weight = tensor(vec![4], vec![1.0; 4]);
        let bias = tensor(vec![4], vec![0.0; 4]);
        let normalize = |x: f32| layer_norm(&[x, -x, x, -x], &weight, &bias);
        assert_eq!(normalize(1e12).unwrap(), [1.0, -1.0, 1.0, -1.0]);
        for x in [1e19, 1e20] {
            let error = normalize(x).unwrap_err();
            assert!(
                error.to_string().contains("LayerNorm denominator"),
                "{error}"
            );
        }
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
            n_inner: None,
            n_positions: None,
            vocab_size: None,
        };
        let mut model = Gpt2Model::new(config, tensors).unwrap();
        let tokens = parse_tokens(r#"{"count": 2}"#).unwrap();
        let vocab = model.vocab_size();
        let generated = crate::model::generate(&mut model, &[0], &tokens, &[], vocab).unwrap();
        assert_eq!(generated, vec![1, 1]);
    }

    #[test]
    fn cached_attention_matches_full_attention() {
        let config = Gpt2Config {
            n_embd: 2,
            n_head: 1,
            n_layer: 0,
            n_inner: None,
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
        let mut full_cache = LayerCache::new(1).unwrap();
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
        let mut cache = LayerCache::new(1).unwrap();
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
    fn embed_row_matches_explicit_embedding_sums() {
        let wte = tensor(vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]);
        let wpe = tensor(vec![4, 2], vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 3.0, 0.0]);
        let ids = [1, 0, 1];
        let rows = embedding_rows(&ids, &wte, &wpe).unwrap();
        assert_eq!(rows, vec![vec![0.0, 1.0], vec![2.0, 0.0], vec![0.0, 2.0]]);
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
            n_inner: None,
            n_positions: Some(16),
            vocab_size: Some(12),
        };
        assert!(check_config_matches(&matching, &wte, &wpe).is_ok());
        let wrong_vocab = Gpt2Config {
            n_embd: 2,
            n_head: 1,
            n_layer: 0,
            n_inner: None,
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
            n_inner: None,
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

    fn fill(len: usize, seed: usize) -> Vec<f32> {
        let mut state = (seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xDEAD_BEEF_CAFE_BABE;
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let value = ((state >> 33) as u32) as f32 / u32::MAX as f32;
                (value - 0.5) * 0.8
            })
            .collect()
    }

    fn add(tensors: &mut HashMap<String, Tensor>, name: &str, shape: Vec<u64>, seed: usize) {
        let len = shape.iter().map(|&dim| dim as usize).product();
        tensors.insert(name.to_string(), tensor(shape, fill(len, seed)));
    }

    fn tiny_config() -> Gpt2Config {
        Gpt2Config {
            n_embd: 4,
            n_head: 2,
            n_layer: 2,
            n_inner: None,
            n_positions: Some(8),
            vocab_size: Some(6),
        }
    }

    fn tiny_tensors() -> HashMap<String, Tensor> {
        let mut tensors = HashMap::new();
        add(&mut tensors, "wte.weight", vec![6, 4], 1);
        add(&mut tensors, "wpe.weight", vec![8, 4], 2);
        add(&mut tensors, "ln_f.weight", vec![4], 3);
        add(&mut tensors, "ln_f.bias", vec![4], 4);
        for layer in 0..2 {
            let prefix = format!("h.{layer}");
            let attn = format!("{prefix}.attn");
            let mlp = format!("{prefix}.mlp");
            let seed = 10 + layer * 10;
            add(
                &mut tensors,
                &format!("{prefix}.ln_1.weight"),
                vec![4],
                seed,
            );
            add(
                &mut tensors,
                &format!("{prefix}.ln_1.bias"),
                vec![4],
                seed + 1,
            );
            add(
                &mut tensors,
                &format!("{attn}.c_attn.weight"),
                vec![4, 12],
                seed + 2,
            );
            add(
                &mut tensors,
                &format!("{attn}.c_attn.bias"),
                vec![12],
                seed + 3,
            );
            add(
                &mut tensors,
                &format!("{attn}.c_proj.weight"),
                vec![4, 4],
                seed + 4,
            );
            add(
                &mut tensors,
                &format!("{attn}.c_proj.bias"),
                vec![4],
                seed + 5,
            );
            add(
                &mut tensors,
                &format!("{prefix}.ln_2.weight"),
                vec![4],
                seed + 6,
            );
            add(
                &mut tensors,
                &format!("{prefix}.ln_2.bias"),
                vec![4],
                seed + 7,
            );
            add(
                &mut tensors,
                &format!("{mlp}.c_fc.weight"),
                vec![4, 8],
                seed + 8,
            );
            add(&mut tensors, &format!("{mlp}.c_fc.bias"), vec![8], seed + 9);
            add(
                &mut tensors,
                &format!("{mlp}.c_proj.weight"),
                vec![8, 4],
                seed + 10,
            );
            add(
                &mut tensors,
                &format!("{mlp}.c_proj.bias"),
                vec![4],
                seed + 11,
            );
        }
        tensors
    }

    fn tiny_model() -> Gpt2Model {
        Gpt2Model::new(tiny_config(), tiny_tensors()).unwrap()
    }

    fn assert_logits_close(left: &[f32], right: &[f32], tolerance: f32) {
        assert_eq!(left.len(), right.len());
        for (a, b) in left.iter().zip(right) {
            assert!((a - b).abs() < tolerance, "{a} != {b}");
        }
    }

    #[test]
    fn gpt2_model_step_matches_full_forward() {
        let mut direct = tiny_model();
        let full = direct.logits(&[1, 2, 3]).unwrap();
        let mut stepped = tiny_model();
        let _prompt = stepped.logits(&[1, 2]).unwrap();
        let step_logits = stepped.step(3).unwrap();
        assert_eq!(full.len(), 6);
        assert_logits_close(&full, &step_logits, 1e-5);
    }

    #[test]
    fn gpt2_model_multiple_steps_match_full_forward() {
        let mut direct = tiny_model();
        let full = direct.logits(&[1, 2, 3, 4]).unwrap();
        let mut stepped = tiny_model();
        let _prompt = stepped.logits(&[1, 2]).unwrap();
        let _ = stepped.step(3).unwrap();
        let step4 = stepped.step(4).unwrap();
        assert_eq!(full.len(), 6);
        assert_logits_close(&full, &step4, 1e-5);
    }

    #[test]
    fn gpt2_model_prefix_changes_logits() {
        let mut model = tiny_model();
        let prefix_a = model.logits(&[1, 2]).unwrap();
        let prefix_b = model.logits(&[3, 2]).unwrap();
        let max_diff = prefix_a
            .iter()
            .zip(&prefix_b)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff > 1e-4,
            "prefix did not influence logits with the same final token: {max_diff}"
        );
    }

    #[test]
    fn gpt2_model_resets_state_for_new_prompts() {
        let mut reused = tiny_model();
        let _ = reused.logits(&[1, 2, 3]).unwrap();
        let after_reset = reused.logits(&[4, 5]).unwrap();
        let mut fresh = tiny_model();
        let fresh_logits = fresh.logits(&[4, 5]).unwrap();
        assert_logits_close(&after_reset, &fresh_logits, 1e-6);
    }

    #[test]
    fn gpt2_model_step_requires_prompt_logits() {
        let mut model = tiny_model();
        let error = model.step(1).unwrap_err().to_string();
        assert!(error.contains("prior logits call"), "{error}");
    }

    #[test]
    fn gpt2_failed_forward_requires_fresh_prefill() {
        let mut model = tiny_model();
        let name = "h.1.ln_1.weight";
        let expected = tiny_model().logits(&[1, 2, 3]).unwrap();
        for during_step in [true, false] {
            model.logits(&[1, 2]).unwrap();
            let weight = model.tensors.remove(name).unwrap();
            let result = if during_step {
                model.step(3)
            } else {
                model.logits(&[1, 2])
            };
            assert_eq!(result.unwrap_err().to_string(), format!("missing {name}"));
            model.tensors.insert(name.to_owned(), weight);

            let error = model.step(3).unwrap_err();
            assert!(error.to_string().contains("prior logits call"), "{error}");
            assert!(model.caches.is_empty());

            model.logits(&[1, 2]).unwrap();
            assert!(model.step(model.vocab_size()).is_err());
            assert_logits_close(&model.step(3).unwrap(), &expected, 1e-5);
        }
    }

    #[test]
    fn gpt2_model_failed_empty_prompt_clears_state() {
        let mut model = tiny_model();
        let _ = model.logits(&[1, 2]).unwrap();
        let error = model.logits(&[]).unwrap_err().to_string();
        assert!(error.contains("at least one token"), "{error}");
        assert!(model.caches.is_empty());
        let error = model.step(3).unwrap_err().to_string();
        assert!(error.contains("prior logits call"), "{error}");
    }

    #[test]
    fn gpt2_model_reports_vocab_and_positions() {
        let model = tiny_model();
        assert_eq!(model.vocab_size(), 6);
        assert_eq!(model.max_positions(), 8);
    }

    #[test]
    fn gpt2_rejects_undeclared_layers() {
        let mut config = tiny_config();
        config.n_layer = 0;
        assert!(Gpt2Model::new(config, tiny_tensors()).is_err());
    }

    #[test]
    fn gpt2_checks_configured_mlp_width() {
        let mut config = tiny_config();
        config.n_inner = Some(8);
        assert!(Gpt2Model::new(config.clone(), tiny_tensors()).is_ok());
        config.n_inner = Some(7);
        let error = Gpt2Model::new(config, tiny_tensors()).err().unwrap();
        assert!(error.to_string().contains("n_inner"), "{error}");
    }

    #[test]
    fn gpt2_model_rejects_bad_shapes() {
        let config = Gpt2Config {
            n_embd: 4,
            n_head: 2,
            n_layer: 1,
            n_inner: None,
            n_positions: Some(8),
            vocab_size: Some(6),
        };
        let mut tensors = HashMap::new();
        add(&mut tensors, "wte.weight", vec![6, 4], 1);
        add(&mut tensors, "wpe.weight", vec![8, 4], 2);
        add(&mut tensors, "ln_f.weight", vec![4], 3);
        add(&mut tensors, "ln_f.bias", vec![4], 4);
        let error = Gpt2Model::new(config, tensors)
            .err()
            .expect("missing layer tensors should fail")
            .to_string();
        assert!(error.contains("missing h.0.ln_1.weight"), "{error}");
    }

    #[test]
    fn gpt2_checks_auxiliary_and_unexpected_tensors() {
        let mut tensors = tiny_tensors();
        let mask = (0..64)
            .map(|i| if i % 8 <= i / 8 { 1.0 } else { 0.0 })
            .collect();
        tensors.insert("h.0.attn.bias".into(), tensor(vec![1, 1, 8, 8], mask));
        add(&mut tensors, "lm_head.weight", vec![6, 4], 20);
        let mut model = Gpt2Model::new(tiny_config(), tensors).unwrap();
        assert_eq!(
            model.logits(&[1, 2]).unwrap(),
            tiny_model().logits(&[1, 2]).unwrap()
        );

        let mut tensors = tiny_tensors();
        tensors.insert(
            "h.0.attn.bias".into(),
            tensor(vec![1, 1, 8, 8], vec![1.0; 64]),
        );
        let error = Gpt2Model::new(tiny_config(), tensors).err().unwrap();
        assert!(error.to_string().contains("causal mask"), "{error}");

        for name in [
            "h.00.ln_1.weight",
            "h.0.attn.bias",
            "lm_head.weight",
            "lm_head.bias",
        ] {
            let mut tensors = tiny_tensors();
            add(&mut tensors, name, vec![4], 20);
            let error = Gpt2Model::new(tiny_config(), tensors).err().unwrap();
            assert!(error.to_string().contains(name), "{error}");
        }
    }

    #[test]
    fn gpt2_model_rejects_truncated_mlp_projection() {
        let config = Gpt2Config {
            n_embd: 4,
            n_head: 2,
            n_layer: 1,
            n_inner: None,
            n_positions: Some(8),
            vocab_size: Some(6),
        };
        let mut tensors = HashMap::new();
        add(&mut tensors, "wte.weight", vec![6, 4], 1);
        add(&mut tensors, "wpe.weight", vec![8, 4], 2);
        add(&mut tensors, "ln_f.weight", vec![4], 3);
        add(&mut tensors, "ln_f.bias", vec![4], 4);
        add(&mut tensors, "h.0.ln_1.weight", vec![4], 5);
        add(&mut tensors, "h.0.ln_1.bias", vec![4], 6);
        add(&mut tensors, "h.0.attn.c_attn.weight", vec![4, 12], 7);
        add(&mut tensors, "h.0.attn.c_attn.bias", vec![12], 8);
        add(&mut tensors, "h.0.attn.c_proj.weight", vec![4, 4], 9);
        add(&mut tensors, "h.0.attn.c_proj.bias", vec![4], 10);
        add(&mut tensors, "h.0.ln_2.weight", vec![4], 11);
        add(&mut tensors, "h.0.ln_2.bias", vec![4], 12);
        add(&mut tensors, "h.0.mlp.c_fc.weight", vec![4, 8], 13);
        add(&mut tensors, "h.0.mlp.c_fc.bias", vec![8], 14);
        add(&mut tensors, "h.0.mlp.c_proj.weight", vec![8, 9], 15);
        add(&mut tensors, "h.0.mlp.c_proj.bias", vec![9], 16);
        let error = Gpt2Model::new(config, tensors)
            .err()
            .expect("mismatched MLP projection should fail")
            .to_string();
        assert!(error.contains("h.0.mlp.c_proj.weight has shape"), "{error}");
    }

    #[test]
    fn attention_validator_rejects_wrong_projection() {
        let mut tensors = tiny_tensors();
        tensors.insert(
            "h.0.attn.c_proj.weight".to_string(),
            tensor(vec![4, 5], vec![0.0; 20]),
        );
        let error = validate_attention_layer(&tiny_config(), &tensors, 0)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("h.0.attn.c_proj.weight has shape"),
            "{error}"
        );
    }

    #[test]
    fn block_validator_rejects_wrong_mlp_projection() {
        let mut tensors = tiny_tensors();
        tensors.insert(
            "h.0.mlp.c_proj.weight".to_string(),
            tensor(vec![8, 5], vec![0.0; 40]),
        );
        let error = validate_block_layer(&tiny_config(), &tensors, 0)
            .unwrap_err()
            .to_string();
        assert!(error.contains("h.0.mlp.c_proj.weight has shape"), "{error}");
    }

    #[test]
    fn layer_cache_rejects_unallocatable_head_counts() {
        assert!(LayerCache::new(usize::MAX).is_err());
    }

    #[test]
    fn gpt2_model_rejects_overflowing_config_dimensions() {
        let config = Gpt2Config {
            n_embd: usize::MAX,
            n_head: usize::MAX,
            n_layer: 0,
            n_inner: None,
            n_positions: None,
            vocab_size: None,
        };
        let mut tensors = HashMap::new();
        add(&mut tensors, "wte.weight", vec![2, 2], 1);
        add(&mut tensors, "wpe.weight", vec![2, 2], 2);
        add(&mut tensors, "ln_f.weight", vec![2], 3);
        add(&mut tensors, "ln_f.bias", vec![2], 4);
        let error = Gpt2Model::new(config, tensors)
            .err()
            .expect("overflowing n_embd should fail")
            .to_string();
        assert!(error.contains("n_embd is too large"), "{error}");
    }
}
