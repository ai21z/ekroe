use std::alloc::Layout;
use std::collections::HashMap;

use anyhow::{Context, Result, bail};

use crate::config::ModelConfig;
use crate::gpt2::Gpt2Model;
use crate::llama::LlamaModel;
use crate::sampling::{Tokens, argmax, sample_token};
use crate::tensors::Tensor;

pub trait Model {
    fn vocab_size(&self) -> usize;
    fn max_positions(&self) -> usize;
    fn validate_cache(&self, positions: usize) -> Result<()>;
    fn reset(&mut self);
    fn logits(&mut self, ids: &[usize]) -> Result<Vec<f32>>;
    fn step(&mut self, token: usize) -> Result<Vec<f32>>;
}

pub fn load_model(
    config: &ModelConfig,
    tensors: HashMap<String, Tensor>,
) -> Result<Box<dyn Model>> {
    match config {
        ModelConfig::Gpt2(config) => Ok(Box::new(Gpt2Model::new(config.clone(), tensors)?)),
        ModelConfig::Llama(config) => Ok(Box::new(LlamaModel::new(config.clone(), tensors)?)),
    }
}

pub fn validate_cache_size(
    positions: usize,
    layers: usize,
    heads: usize,
    head_dim: usize,
) -> Result<()> {
    if layers == 0 {
        return Ok(());
    }
    let elements = positions
        .checked_mul(head_dim)
        .context("KV cache is too large")?;
    let head = Layout::array::<f32>(elements)
        .ok()
        .context("KV cache is too large")?;
    head.size()
        .checked_mul(heads)
        .and_then(|bytes| bytes.checked_mul(layers))
        .and_then(|bytes| bytes.checked_mul(2))
        .context("KV cache is too large")?;
    Ok(())
}

pub fn validate_generation(model: &dyn Model, ids: &[usize], tokens: &Tokens) -> Result<()> {
    if ids.is_empty() {
        bail!("ids.json must contain at least one token");
    }
    for (index, &token) in ids.iter().enumerate() {
        if token >= model.vocab_size() {
            bail!(
                "token id {token} at index {index} is outside the vocabulary ({} tokens)",
                model.vocab_size()
            );
        }
    }
    if tokens.count == 0 {
        return Ok(());
    }
    let needed_positions = ids
        .len()
        .checked_add(tokens.count - 1)
        .context("generation request is too large")?;
    if needed_positions > model.max_positions() {
        bail!(
            "generation needs {needed_positions} positions ({} prompt tokens, {} generated) but the model only has {} positions",
            ids.len(),
            tokens.count,
            model.max_positions()
        );
    }
    if tokens.temperature.is_some() && Layout::array::<f64>(tokens.count).is_err() {
        bail!("generation request is too large");
    }
    model.validate_cache(needed_positions)
}

pub fn generate(
    model: &mut dyn Model,
    ids: &[usize],
    tokens: &Tokens,
    randoms: &[f64],
    output_vocab: usize,
) -> Result<Vec<usize>> {
    if Layout::array::<usize>(tokens.count).is_err() {
        model.reset();
        bail!("generation request is too large");
    }
    let mut generated = Vec::new();
    generate_into(model, ids, tokens, randoms, output_vocab, |_, id| {
        if generated.len() == generated.capacity() {
            let remaining = tokens.count - generated.len();
            generated
                .try_reserve(remaining.min(1024))
                .context("cannot allocate generated IDs")?;
        }
        generated.push(id);
        Ok(())
    })?;
    Ok(generated)
}

pub fn generate_into(
    model: &mut dyn Model,
    ids: &[usize],
    tokens: &Tokens,
    randoms: &[f64],
    output_vocab: usize,
    emit: impl FnMut(usize, usize) -> Result<()>,
) -> Result<()> {
    let result = generate_request(model, ids, tokens, randoms, output_vocab, emit);
    model.reset();
    result
}

fn generate_request(
    model: &mut dyn Model,
    ids: &[usize],
    tokens: &Tokens,
    randoms: &[f64],
    output_vocab: usize,
    mut emit: impl FnMut(usize, usize) -> Result<()>,
) -> Result<()> {
    validate_generation(model, ids, tokens)?;
    if tokens.temperature.is_some() && randoms.len() < tokens.count {
        bail!(
            "missing random number {} for sampling ({} random values for {} tokens)",
            randoms.len() + 1,
            randoms.len(),
            tokens.count
        );
    }
    if tokens.count == 0 {
        return Ok(());
    }
    let mut logits = model.logits(ids)?;
    for step in 0..tokens.count {
        // Padded output rows have no token in the checkpoint's tokenizer.
        let scores = logits
            .get(..output_vocab)
            .context("output vocabulary exceeds logits")?;
        let best = match tokens.temperature {
            Some(temperature) => {
                let random = randoms
                    .get(step)
                    .copied()
                    .with_context(|| format!("missing random number {} for sampling", step + 1))?;
                sample_token(scores, temperature, tokens.top_p, random)?
            }
            None => argmax(scores)?,
        };
        emit(step, best)?;
        if step + 1 == tokens.count {
            break;
        }
        logits = model.step(best)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::sampling::parse_tokens;

    struct StubModel {
        logits_per_position: Vec<Vec<f32>>,
        positions_seen: Vec<usize>,
        next_position: Option<usize>,
    }

    impl Model for StubModel {
        fn reset(&mut self) {
            self.next_position = None;
        }

        fn vocab_size(&self) -> usize {
            3
        }

        fn max_positions(&self) -> usize {
            8
        }

        fn validate_cache(&self, _: usize) -> Result<()> {
            Ok(())
        }

        fn logits(&mut self, ids: &[usize]) -> Result<Vec<f32>> {
            self.next_position = Some(ids.len());
            Ok(self.logits_per_position[ids.len() - 1].clone())
        }

        fn step(&mut self, _token: usize) -> Result<Vec<f32>> {
            let position = self
                .next_position
                .context("step requires a prior logits call")?;
            self.positions_seen.push(position);
            self.next_position = Some(position + 1);
            Ok(self.logits_per_position[position].clone())
        }
    }

    fn stub(logits: Vec<f32>) -> StubModel {
        StubModel {
            logits_per_position: vec![logits; 8],
            positions_seen: Vec::new(),
            next_position: None,
        }
    }

    #[test]
    fn padded_rows_are_excluded_before_selection_at_every_step() {
        let mut model = stub(vec![0.0, 1.0, 100.0]);
        let mut tokens = parse_tokens(r#"{"count": 2}"#).unwrap();
        assert_eq!(generate(&mut model, &[0], &tokens, &[], 3).unwrap(), [2, 2]);
        assert_eq!(generate(&mut model, &[0], &tokens, &[], 2).unwrap(), [1, 1]);
        tokens.temperature = Some(1.0);
        assert_eq!(
            generate(&mut model, &[0], &tokens, &[0.0, 0.9], 2).unwrap(),
            [1, 0]
        );
        tokens.top_p = 0.5;
        assert_eq!(
            generate(&mut model, &[0], &tokens, &[0.0, 0.9], 2).unwrap(),
            [1, 1]
        );
    }

    #[test]
    fn generate_advances_positions_after_the_prompt() {
        let mut model = stub(vec![0.0, 0.9, 0.1]);
        let tokens = parse_tokens(r#"{"count": 3}"#).unwrap();
        let generated = generate(&mut model, &[0, 1], &tokens, &[], 3).unwrap();
        assert_eq!(generated, vec![1, 1, 1]);
        assert_eq!(model.positions_seen, vec![2, 3]);
        assert!(model.step(1).is_err());
    }

    #[test]
    fn output_error_stops_generation_before_the_next_step() {
        let mut model = stub(vec![0.0, 0.9, 0.1]);
        let tokens = parse_tokens(r#"{"count": 3}"#).unwrap();
        let error = generate_into(&mut model, &[0], &tokens, &[], 3, |_, _| {
            bail!("output limit")
        })
        .unwrap_err();
        assert_eq!(error.to_string(), "output limit");
        assert!(model.positions_seen.is_empty());
        assert!(model.step(1).is_err());
    }

    #[test]
    fn generate_samples_with_temperature() {
        let mut model = stub(vec![0.0, 0.0, 0.0]);
        let tokens = parse_tokens(r#"{"count": 2, "temperature": 1.0, "top_p": 1.0}"#).unwrap();
        let generated = generate(&mut model, &[0], &tokens, &[0.1, 0.4], 3).unwrap();
        assert_eq!(generated, vec![0, 1]);
    }

    #[test]
    fn generate_rejects_short_randoms_for_sampling() {
        let mut model = stub(vec![0.0, 0.0, 0.0]);
        let tokens = parse_tokens(r#"{"count": 2, "temperature": 1.0, "top_p": 1.0}"#).unwrap();
        let error = generate(&mut model, &[0], &tokens, &[0.5], 3)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("missing random number 2 for sampling"),
            "{error}"
        );
        assert!(model.positions_seen.is_empty());
    }

    #[test]
    fn generate_rejects_overflowing_counts() {
        let mut model = stub(vec![0.0, 0.0, 0.0]);
        let tokens = Tokens {
            count: usize::MAX,
            temperature: None,
            top_p: 1.0,
        };
        let error = validate_generation(&model, &[0, 1], &tokens).unwrap_err();
        assert_eq!(error.to_string(), "generation request is too large");

        model.logits(&[0]).unwrap();
        let error = generate(&mut model, &[0], &tokens, &[], 3).unwrap_err();
        assert_eq!(error.to_string(), "generation request is too large");
        assert!(model.step(1).is_err());
        assert!(model.positions_seen.is_empty());
    }

    #[test]
    fn generate_zero_tokens_returns_empty_without_running() {
        let mut model = stub(vec![0.0, 0.0, 0.0]);
        model.logits(&[0]).unwrap();
        let tokens = parse_tokens(r#"{"count": 0}"#).unwrap();
        let generated = generate(&mut model, &[0, 1], &tokens, &[], 3).unwrap();
        assert!(generated.is_empty());
        assert!(model.positions_seen.is_empty());
        assert!(model.step(1).is_err());
    }

    #[test]
    fn generate_rejects_prompts_past_position_limit() {
        let mut model = stub(vec![0.0, 0.0, 0.0]);
        let tokens = parse_tokens(r#"{"count": 8}"#).unwrap();
        let error = generate(&mut model, &[0, 1], &tokens, &[0.0; 8], 3)
            .unwrap_err()
            .to_string();
        assert!(error.contains("needs 9 positions"), "{error}");
        assert!(model.positions_seen.is_empty());
    }

    #[test]
    fn generate_rejects_empty_prompt() {
        let mut model = stub(vec![0.0, 0.0, 0.0]);
        model.logits(&[0]).unwrap();
        let tokens = parse_tokens(r#"{"count": 1}"#).unwrap();
        let error = generate(&mut model, &[], &tokens, &[0.0], 3)
            .unwrap_err()
            .to_string();
        assert!(error.contains("at least one token"), "{error}");
        assert!(model.step(1).is_err());
    }

    #[test]
    fn generate_rejects_non_finite_model_logits() {
        let mut model = stub(vec![0.0, f32::NAN, 1.0]);
        let tokens = parse_tokens(r#"{"count": 1}"#).unwrap();
        let error = generate(&mut model, &[0], &tokens, &[], 3)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("non-finite logit") && error.contains("index 1"),
            "{error}"
        );
    }

    #[test]
    fn generate_rejects_token_ids_outside_the_vocabulary() {
        let mut model = stub(vec![0.0, 0.0, 0.0]);
        let tokens = parse_tokens(r#"{"count": 1}"#).unwrap();
        let error = generate(&mut model, &[0, 5], &tokens, &[0.0], 3)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("token id 5 at index 1 is outside the vocabulary (3 tokens)"),
            "{error}"
        );
    }
}
