use anyhow::{Context, Result, bail};

use crate::config::ModelConfig;
use crate::model::{self, Model, load_model, validate_generation};
use crate::sampling::Tokens;
use crate::tensors::load_tensors;
use crate::tokenizer::{Profile, TextDecoder, Tokenizer};

pub struct Engine {
    config: ModelConfig,
    path: String,
    model: Option<Box<dyn Model>>,
    tokenizer: Option<Tokenizer>,
}

impl Engine {
    pub fn new(path: &str, config: ModelConfig, tokenizer: Option<Tokenizer>) -> Self {
        Self {
            config,
            path: path.to_owned(),
            model: None,
            tokenizer,
        }
    }

    pub fn load(&mut self) -> Result<()> {
        if self.model.is_none() {
            self.model = Some(load_model(&self.config, load_tensors(&self.path)?)?);
        }
        Ok(())
    }

    pub fn generate_ids(
        &mut self,
        ids: &[usize],
        tokens: &Tokens,
        randoms: impl FnOnce(usize) -> Result<Vec<f64>>,
    ) -> Result<Vec<usize>> {
        self.load()?;
        let model = self.model.as_deref_mut().context("missing model")?;
        let randoms = sampling_inputs(model, ids, tokens, randoms)?;
        let vocab = model.vocab_size();
        model::generate(model, ids, tokens, &randoms, vocab)
    }

    pub fn generate_text(
        &mut self,
        prompt: &str,
        tokens: &Tokens,
        literal_specials: bool,
        randoms: impl FnOnce(usize) -> Result<Vec<f64>>,
    ) -> Result<String> {
        let tokenizer = self.tokenizer.as_ref().context("missing tokenizer")?;
        let limit = tokenizer.max_decode_bytes;
        if tokens.count > limit {
            bail!("decoded text exceeds {limit} bytes");
        }
        if std::alloc::Layout::array::<u8>(tokens.count).is_err() {
            bail!("generation request is too large");
        }
        let expected = match &self.config {
            ModelConfig::Gpt2(_) => Profile::Gpt2,
            ModelConfig::Llama(c) if c.model_type.as_deref() == Some("llama") => {
                bail!("generate-text supports GPT-2 and Qwen, use generate with IDs for Llama");
            }
            ModelConfig::Llama(_) => Profile::Qwen,
        };
        if tokenizer.profile != expected {
            bail!("tokenizer.json does not match the model family in config.json");
        }
        let ids = tokenizer.encode(prompt, literal_specials)?;
        if ids.is_empty() {
            bail!("text prompt must contain at least one token");
        }
        self.load()?;
        let tokenizer = self.tokenizer.as_ref().context("missing tokenizer")?;
        let model = self.model.as_deref_mut().context("missing model")?;
        let vocab = tokenizer.vocab_size();
        if vocab > model.vocab_size() {
            bail!(
                "tokenizer has {vocab} tokens but the model only has {} vocabulary rows",
                model.vocab_size()
            );
        }
        let randoms = sampling_inputs(model, &ids, tokens, randoms)?;
        let mut decoder = TextDecoder::new(limit);
        model::generate_into(model, &ids, tokens, &randoms, vocab, |index, id| {
            decoder.push(tokenizer.piece(id, index)?, tokens.count - index - 1)
        })?;
        decoder.finish()
    }
}

fn sampling_inputs(
    model: &dyn Model,
    ids: &[usize],
    tokens: &Tokens,
    randoms: impl FnOnce(usize) -> Result<Vec<f64>>,
) -> Result<Vec<f64>> {
    if tokens.temperature.is_none() || tokens.count == 0 {
        return Ok(Vec::new());
    }
    validate_generation(model, ids, tokens)?;
    randoms(tokens.count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::read_config;
    use crate::sampling::{parse_tokens, sample_token};

    fn sample(dir: &str) -> Engine {
        let config = read_config(&format!("{dir}/config.json")).unwrap();
        let tokenizer = Tokenizer::load(&format!("{dir}/tokenizer.json")).unwrap();
        Engine::new(&format!("{dir}/model.safetensors"), config, Some(tokenizer))
    }

    fn no_randoms(_: usize) -> Result<Vec<f64>> {
        panic!("greedy or invalid requests must not read randoms")
    }

    #[test]
    fn missing_position_limit_still_rejects_impossible_requests_before_sampling() {
        let mut engine = sample("sample/llama");
        let ModelConfig::Llama(config) = &mut engine.config else {
            unreachable!();
        };
        config.max_position_embeddings = None;
        let bytes_per_position = 2
            * config.num_hidden_layers
            * config.num_key_value_heads
            * config.head_dim
            * size_of::<f32>();
        let max_positions = usize::MAX / bytes_per_position;
        let mut tokens = parse_tokens(r#"{"count":0,"temperature":1}"#).unwrap();
        assert!(
            engine
                .generate_ids(&[1], &tokens, no_randoms)
                .unwrap()
                .is_empty()
        );

        tokens.count = max_positions;
        validate_generation(engine.model.as_deref().unwrap(), &[1], &tokens).unwrap();
        for (count, expected) in [
            (max_positions + 1, "KV cache is too large"),
            (
                isize::MAX as usize / size_of::<f64>() + 1,
                "generation request is too large",
            ),
            (usize::MAX, "generation request is too large"),
        ] {
            tokens.count = count;
            let error = engine.generate_ids(&[1], &tokens, no_randoms).unwrap_err();
            assert_eq!(error.to_string(), expected);
        }

        tokens.count = 1;
        let ids = engine
            .generate_ids(&[1], &tokens, |_| Ok(vec![0.1]))
            .unwrap();
        assert_eq!(ids, [4]);
    }

    #[test]
    fn reuses_weights_across_independent_text_and_id_requests() {
        let tokens = parse_tokens(r#"{"count":4}"#).unwrap();
        for (dir, first, second, ids) in [
            ("sample", "hahaha.", "1111", [1, 1, 1, 4]),
            ("sample/llama", " ha...", "....", [2, 4, 4, 4]),
        ] {
            let mut engine = sample(dir);
            engine.load().unwrap();
            engine.path.clear();
            for (prompt, expected) in [("ha ha!", first), ("ha", second), ("ha ha!", first)] {
                let text = engine
                    .generate_text(prompt, &tokens, false, no_randoms)
                    .unwrap();
                assert_eq!(text, expected);
                assert!(engine.model.as_mut().unwrap().step(1).is_err());
            }
            assert_eq!(
                engine
                    .generate_ids(&[1, 2, 3], &tokens, no_randoms)
                    .unwrap(),
                ids
            );
        }
    }

    #[test]
    fn sampled_requests_match_fresh_full_prefixes() {
        let tokens = parse_tokens(r#"{"count":4,"temperature":0.83,"top_p":0.87}"#).unwrap();
        let short: &[usize] = &[1, 2, 3];
        let draws = [0.12, 0.33, 0.92, 0.61];
        for dir in ["sample", "sample/llama"] {
            let mut engine = sample(dir);
            // Four predictions consume only three more positions in the 16-token context.
            assert!(engine.generate_ids(&[4; 14], &tokens, no_randoms).is_err());
            for (prompt, randoms) in [
                (short, draws),
                (&[4; 13], [0.85, 0.28, 0.46, 0.04]),
                (short, draws),
            ] {
                let ids = engine
                    .generate_ids(prompt, &tokens, |n| {
                        assert_eq!(n, randoms.len());
                        Ok(randoms.to_vec())
                    })
                    .unwrap();
                let mut fresh =
                    load_model(&engine.config, load_tensors(&engine.path).unwrap()).unwrap();
                let mut prefix = prompt.to_vec();
                for r in randoms {
                    let logits = fresh.logits(&prefix).unwrap();
                    let id = sample_token(&logits, tokens.temperature.unwrap(), tokens.top_p, r)
                        .unwrap();
                    prefix.push(id);
                }
                assert_eq!(ids, &prefix[prompt.len()..], "{dir}: {prompt:?}");
            }
        }
    }

    #[test]
    fn decoder_error_discards_partial_output_and_resets_the_model() {
        let mut engine = sample("sample");
        let tokens = parse_tokens(r#"{"count":4}"#).unwrap();
        // The first "ha" fits, but the second leaves too little room for two more tokens.
        engine.tokenizer.as_mut().unwrap().max_decode_bytes = 5;
        let error = engine
            .generate_text("ha ha!", &tokens, false, no_randoms)
            .unwrap_err();
        assert_eq!(error.to_string(), "decoded text exceeds 5 bytes");
        assert!(engine.model.as_mut().unwrap().step(1).is_err());
        let text = engine
            .generate_text("ha", &tokens, false, no_randoms)
            .unwrap();
        assert_eq!(text, "1111");
    }

    #[test]
    fn oversized_tokenizer_only_blocks_text_requests() {
        let mut engine = sample("sample");
        let mut file: serde_json::Value =
            serde_json::from_str(include_str!("../sample/tokenizer.json")).unwrap();
        file["model"]["vocab"]["x"] = 12.into();
        engine.tokenizer = Some(Tokenizer::parse(&serde_json::to_vec(&file).unwrap()).unwrap());

        let tokens = parse_tokens(r#"{"count":1,"temperature":1}"#).unwrap();
        let ids = [1, 2, 3];
        let randoms = |_| Ok(vec![0.5]);
        let first = engine.generate_ids(&ids, &tokens, randoms).unwrap();
        let error = engine
            .generate_text("ha", &tokens, false, no_randoms)
            .unwrap_err();
        assert_eq!(
            error.to_string(),
            "tokenizer has 13 tokens but the model only has 12 vocabulary rows"
        );
        engine.path.clear();
        assert_eq!(engine.generate_ids(&ids, &tokens, randoms).unwrap(), first);
    }

    #[test]
    fn literal_specials_applies_to_one_request() {
        let mut engine = sample("sample/llama");
        let file =
            include_str!("../sample/llama/tokenizer.json").replace("<|endoftext|>", "ha ha!");
        engine.tokenizer = Some(Tokenizer::parse(file.as_bytes()).unwrap());
        let tokens = parse_tokens(r#"{"count":4}"#).unwrap();
        for (literal, expected) in [(false, "..\n ha"), (true, " ha..."), (false, "..\n ha")] {
            let text = engine
                .generate_text("ha ha!", &tokens, literal, no_randoms)
                .unwrap();
            assert_eq!(text, expected);
        }
    }

    #[test]
    fn failed_requests_do_not_affect_later_sampling_or_special_tokens() {
        let mut engine = sample("sample/llama");
        let tokens = parse_tokens(r#"{"count":1,"temperature":1}"#).unwrap();
        let special = "<|endoftext|>";
        assert!(
            engine
                .generate_text(special, &tokens, true, no_randoms)
                .is_err()
        );
        assert!(engine.model.is_none());
        let text = engine
            .generate_text("ha ha!", &tokens, false, |_| Ok(vec![0.9]))
            .unwrap();
        assert_eq!(text, special);
        assert!(engine.generate_ids(&[12], &tokens, no_randoms).is_err());
        assert!(engine.generate_ids(&[1], &tokens, |_| Ok(vec![])).is_err());
        let text = engine
            .generate_text(special, &tokens, false, |_| Ok(vec![0.0]))
            .unwrap();
        assert_eq!(text, ".");
        let text = engine
            .generate_text("ha ha!", &tokens, false, |_| Ok(vec![0.0]))
            .unwrap();
        assert_eq!(text, " ha");
    }
}
