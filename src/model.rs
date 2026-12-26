use std::collections::HashMap;

use anyhow::{Result, bail};

use crate::config::ModelConfig;
use crate::gpt2::Gpt2Model;
use crate::llama::LlamaModel;
use crate::sampling::{Tokens, argmax, sample_token};
use crate::tensors::Tensor;

pub trait Model {
    fn vocab_size(&self) -> usize;
    fn max_positions(&self) -> usize;
    fn logits(&mut self, ids: &[usize]) -> Result<Vec<f32>>;
    fn step(&mut self, token: usize, position: usize) -> Result<Vec<f32>>;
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

pub fn generate(
    model: &mut dyn Model,
    ids: &[usize],
    tokens: &Tokens,
    randoms: &[f32],
) -> Result<Vec<usize>> {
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
    let needed_positions = ids.len().saturating_add(tokens.count.saturating_sub(1));
    if needed_positions > model.max_positions() {
        bail!(
            "generation needs {needed_positions} positions ({} prompt tokens, {} generated) but the model only has {} positions",
            ids.len(),
            tokens.count,
            model.max_positions()
        );
    }
    let mut logits = model.logits(ids)?;
    let mut generated = Vec::with_capacity(tokens.count);
    for (position, (step, &r)) in (ids.len()..).zip(randoms.iter().enumerate()) {
        let best = match tokens.temperature {
            Some(temperature) => sample_token(&logits, temperature, tokens.top_p, r)?,
            None => argmax(&logits)?,
        };
        generated.push(best);
        if step + 1 == tokens.count {
            break;
        }
        logits = model.step(best, position)?;
    }
    Ok(generated)
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::sampling::parse_tokens;

    struct StubModel {
        logits_per_position: Vec<Vec<f32>>,
        positions_seen: Vec<usize>,
    }

    impl Model for StubModel {
        fn vocab_size(&self) -> usize {
            3
        }

        fn max_positions(&self) -> usize {
            8
        }

        fn logits(&mut self, ids: &[usize]) -> Result<Vec<f32>> {
            Ok(self.logits_per_position[ids.len() - 1].clone())
        }

        fn step(&mut self, _token: usize, position: usize) -> Result<Vec<f32>> {
            self.positions_seen.push(position);
            Ok(self.logits_per_position[position].clone())
        }
    }

    fn stub(logits: Vec<f32>) -> StubModel {
        StubModel {
            logits_per_position: vec![logits; 8],
            positions_seen: Vec::new(),
        }
    }

    #[test]
    fn generate_advances_positions_after_the_prompt() {
        let mut model = stub(vec![0.0, 0.9, 0.1]);
        let tokens = parse_tokens(r#"{"count": 3}"#).unwrap();
        let generated = generate(&mut model, &[0, 1], &tokens, &[0.0; 3]).unwrap();
        assert_eq!(generated, vec![1, 1, 1]);
        assert_eq!(model.positions_seen, vec![2, 3]);
    }

    #[test]
    fn generate_samples_with_temperature() {
        let mut model = stub(vec![0.0, 0.0, 0.0]);
        let tokens = parse_tokens(r#"{"count": 2, "temperature": 1.0, "top_p": 1.0}"#).unwrap();
        let generated = generate(&mut model, &[0], &tokens, &[0.1, 0.4]).unwrap();
        assert_eq!(generated, vec![0, 1]);
    }

    #[test]
    fn generate_rejects_prompts_past_position_limit() {
        let mut model = stub(vec![0.0, 0.0, 0.0]);
        let tokens = parse_tokens(r#"{"count": 8}"#).unwrap();
        let error = generate(&mut model, &[0, 1], &tokens, &[0.0; 8])
            .unwrap_err()
            .to_string();
        assert!(error.contains("needs 9 positions"), "{error}");
        assert!(model.positions_seen.is_empty());
    }

    #[test]
    fn generate_rejects_empty_prompt() {
        let mut model = stub(vec![0.0, 0.0, 0.0]);
        let tokens = parse_tokens(r#"{"count": 1}"#).unwrap();
        let error = generate(&mut model, &[], &tokens, &[0.0])
            .unwrap_err()
            .to_string();
        assert!(error.contains("at least one token"), "{error}");
    }

    #[test]
    fn generate_rejects_token_ids_outside_the_vocabulary() {
        let mut model = stub(vec![0.0, 0.0, 0.0]);
        let tokens = parse_tokens(r#"{"count": 1}"#).unwrap();
        let error = generate(&mut model, &[0, 5], &tokens, &[0.0])
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("token id 5 at index 1 is outside the vocabulary (3 tokens)"),
            "{error}"
        );
    }
}
