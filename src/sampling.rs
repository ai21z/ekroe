use std::fs;
use std::io::{self, BufRead};

use anyhow::{Context, Result, bail};

#[derive(Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tokens {
    pub count: usize,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default = "full_top_p")]
    pub top_p: f64,
}

pub fn full_top_p() -> f64 {
    1.0
}

impl Tokens {
    pub fn validate(&self) -> Result<()> {
        if let Some(temperature) = self.temperature
            && (!temperature.is_finite() || temperature <= 0.0)
        {
            bail!("temperature must be a positive number, got {temperature}");
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            bail!("top_p must be in (0, 1], got {}", self.top_p);
        }
        Ok(())
    }
}

pub fn parse_tokens(text: &str) -> Result<Tokens> {
    if !text.trim_start().starts_with('{') {
        bail!("tokens.json must be a JSON object");
    }
    let tokens: Tokens = serde_json::from_str(text).context("invalid tokens.json")?;
    if let Err(error) = tokens.validate() {
        bail!("tokens.json: {error}");
    }
    Ok(tokens)
}

pub fn read_tokens(path: &str) -> Result<Tokens> {
    let text = fs::read_to_string(path).with_context(|| format!("reading {path}"))?;
    parse_tokens(&text)
}

pub fn parse_random(index: usize, line: &str) -> Result<f64> {
    let trimmed = line.trim();
    let value: f64 = trimmed
        .parse()
        .with_context(|| format!("stdin: invalid random number {trimmed:?}"))?;
    if !value.is_finite() || !(0.0..1.0).contains(&value) {
        bail!(
            "stdin: random number {} must be in [0, 1), got {value}",
            index + 1
        );
    }
    Ok(value)
}

pub fn read_randoms(count: usize) -> Result<Vec<f64>> {
    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();
    let mut randoms = Vec::new();
    for index in 0..count {
        let line = lines
            .next()
            .with_context(|| format!("stdin: missing random number {}", index + 1))?
            .context("reading stdin")?;
        let draw = parse_random(index, &line)?;
        randoms
            .try_reserve(1)
            .context("cannot allocate sampling draws")?;
        randoms.push(draw);
    }
    Ok(randoms)
}

pub fn ensure_finite_logits(scores: &[f32]) -> Result<()> {
    if let Some((index, value)) = scores
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        bail!("model produced a non-finite logit ({value}) at index {index}");
    }
    Ok(())
}

pub fn argmax(scores: &[f32]) -> Result<usize> {
    let mut best: Option<(usize, f32)> = None;
    for (id, &score) in scores.iter().enumerate() {
        if !score.is_finite() {
            bail!("model produced a non-finite logit ({score}) at index {id}");
        }
        if best.is_none_or(|(_, top)| score > top) {
            best = Some((id, score));
        }
    }
    best.map(|(id, _)| id)
        .context("vocabulary must not be empty")
}

pub fn sample_token(scores: &[f32], temperature: f64, top_p: f64, r: f64) -> Result<usize> {
    if !temperature.is_finite() || temperature <= 0.0 {
        bail!("temperature must be a positive number, got {temperature}");
    }
    if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
        bail!("top_p must be in (0, 1], got {top_p}");
    }
    if !r.is_finite() || !(0.0..1.0).contains(&r) {
        bail!("random number must be in [0, 1), got {r}");
    }
    if scores.is_empty() {
        bail!("vocabulary must not be empty");
    }
    let mut max = f32::NEG_INFINITY;
    for (id, &score) in scores.iter().enumerate() {
        if !score.is_finite() {
            bail!("model produced a non-finite logit ({score}) at index {id}");
        }
        max = max.max(score);
    }
    let max = max as f64;
    let weights: Vec<f64> = scores
        .iter()
        .map(|&score| ((score as f64 - max) / temperature).exp())
        .collect();
    let mut order: Vec<usize> = (0..weights.len()).collect();
    // Distinct logits can round to the same weight at high temperatures.
    order.sort_unstable_by(|&a, &b| {
        if scores[a] == scores[b] {
            a.cmp(&b)
        } else {
            scores[b].total_cmp(&scores[a])
        }
    });
    let (kept_len, kept_mass) = if top_p >= 1.0 {
        (order.len(), order.iter().map(|&id| weights[id]).sum())
    } else {
        let total: f64 = weights.iter().sum();
        let mut mass = 0.0f64;
        let mut kept_len = 0usize;
        for &id in &order {
            kept_len += 1;
            mass += weights[id];
            if mass >= top_p * total {
                break;
            }
        }
        (kept_len, mass)
    };
    let target = r * kept_mass;
    let mut cumulative = 0.0f64;
    for &id in &order[..kept_len] {
        cumulative += weights[id];
        if cumulative > target {
            return Ok(id);
        }
    }
    order[..kept_len]
        .last()
        .copied()
        .context("vocabulary must not be empty")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argmax_picks_highest_score() {
        assert_eq!(argmax(&[0.5, 2.0, 1.0]).unwrap(), 1);
    }

    #[test]
    fn argmax_keeps_lower_id_on_tie() {
        assert_eq!(argmax(&[1.0, 1.0, 1.0]).unwrap(), 0);
        assert_eq!(argmax(&[0.0, 3.0, 3.0]).unwrap(), 1);
    }

    #[test]
    fn argmax_rejects_empty_scores() {
        assert!(argmax(&[]).is_err());
    }

    #[test]
    fn sample_token_picks_example_token() {
        assert_eq!(sample_token(&[1.0, 1.0], 1.0, 1.0, 0.4).unwrap(), 0);
        assert_eq!(sample_token(&[1.0, 1.0], 1.0, 1.0, 0.5).unwrap(), 1);
        assert_eq!(sample_token(&[1.0, 1.0], 1.0, 1.0, 0.6).unwrap(), 1);
    }

    #[test]
    fn sample_token_breaks_ties_by_lower_id() {
        assert_eq!(sample_token(&[-0.0, 0.0], 1.0, 0.1, 0.0).unwrap(), 0);
        assert_eq!(sample_token(&[0.0, 1.0], 1e20, 0.1, 0.0).unwrap(), 1);
        assert_eq!(sample_token(&[0.0, 0.0, 0.0], 1.0, 1.0, 0.1).unwrap(), 0);
        assert_eq!(sample_token(&[0.0, 0.0, 0.0], 1.0, 1.0, 0.4).unwrap(), 1);
        assert_eq!(sample_token(&[0.0, 0.0, 0.0], 1.0, 1.0, 0.9).unwrap(), 2);
    }

    #[test]
    fn sample_token_applies_temperature() {
        assert_eq!(sample_token(&[0.0, 1.0], 1.0, 1.0, 0.8).unwrap(), 0);
        assert_eq!(sample_token(&[0.0, 1.0], 0.5, 1.0, 0.8).unwrap(), 1);
        assert_eq!(sample_token(&[0.0, 1.0], 1.0, 1.0, 0.5).unwrap(), 1);
    }

    #[test]
    fn sample_token_respects_top_p() {
        assert_eq!(sample_token(&[0.0, 0.0, 0.0], 1.0, 0.5, 0.4).unwrap(), 0);
        assert_eq!(sample_token(&[0.0, 0.0, 0.0], 1.0, 0.5, 0.6).unwrap(), 1);
        assert_eq!(sample_token(&[0.0, 0.0, 0.0], 1.0, 0.5, 0.9).unwrap(), 1);
    }

    #[test]
    fn sample_token_rejects_empty_scores() {
        assert!(sample_token(&[], 1.0, 1.0, 0.5).is_err());
    }

    #[test]
    fn parse_tokens_defaults_to_greedy_with_full_top_p() {
        let tokens = parse_tokens(r#"{"count": 4}"#).unwrap();
        assert_eq!(tokens.count, 4);
        assert_eq!(tokens.temperature, None);
        assert_eq!(tokens.top_p, 1.0);
    }

    #[test]
    fn parse_tokens_reads_sampling_options() {
        let tokens = parse_tokens(r#"{"count": 2, "temperature": 0.8, "top_p": 0.9}"#).unwrap();
        assert_eq!(tokens.count, 2);
        assert_eq!(tokens.temperature, Some(0.8));
        assert_eq!(tokens.top_p, 0.9);
    }

    #[test]
    fn parse_tokens_rejects_zero_temperature() {
        let error = parse_tokens(r#"{"count": 2, "temperature": 0}"#)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("temperature must be a positive number"),
            "{error}"
        );
    }

    #[test]
    fn parse_tokens_rejects_negative_temperature() {
        let error = parse_tokens(r#"{"count": 2, "temperature": -0.5}"#)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("temperature must be a positive number"),
            "{error}"
        );
    }

    #[test]
    fn parse_tokens_rejects_invalid_top_p() {
        for top_p in ["0", "1.5"] {
            let text = format!(r#"{{"count": 2, "temperature": 0.8, "top_p": {top_p}}}"#);
            let error = parse_tokens(&text).unwrap_err().to_string();
            assert!(error.contains("top_p must be in (0, 1]"), "{error}");
        }
    }

    #[test]
    fn token_settings_require_an_object_with_known_keys() {
        for text in [
            "[3]",
            r#"{"count":3,"temprature":1}"#,
            r#"{"count":1,"count":3}"#,
        ] {
            assert!(parse_tokens(text).is_err(), "{text}");
        }
    }

    #[test]
    fn parse_tokens_rejects_missing_count() {
        let error = parse_tokens(r#"{"temperature": 0.8}"#).unwrap_err();
        let error = format!("{error:#}");
        assert!(error.contains("missing field `count`"), "{error}");
    }

    #[test]
    fn parse_random_accepts_unit_interval_values() {
        assert_eq!(parse_random(0, "0").unwrap(), 0.0);
        assert_eq!(parse_random(1, " 0.5 ").unwrap(), 0.5);
        assert!((parse_random(2, "0.999999").unwrap() - 0.999999).abs() < 1e-12);
    }

    #[test]
    fn parse_random_rejects_out_of_range_and_non_finite_values() {
        for line in ["-1", "1", "1.5", "NaN", "inf", "-inf", "nope"] {
            let error = parse_random(3, line).unwrap_err().to_string();
            assert!(
                error.contains("random number 4") || error.contains("invalid random number"),
                "{line}: {error}"
            );
        }
    }

    #[test]
    fn argmax_rejects_non_finite_logits() {
        let error = argmax(&[1.0, f32::NAN, 0.0]).unwrap_err().to_string();
        assert!(
            error.contains("non-finite logit") && error.contains("index 1"),
            "{error}"
        );
    }

    #[test]
    fn sample_token_rejects_non_finite_logits_and_bad_randoms() {
        let logits = [1.0, f32::INFINITY, 0.0];
        let error = sample_token(&logits, 1.0, 1.0, 0.5)
            .unwrap_err()
            .to_string();
        assert!(error.contains("non-finite logit"), "{error}");
        let error = sample_token(&[0.0, 0.0], 1.0, 1.0, 1.0)
            .unwrap_err()
            .to_string();
        assert!(error.contains("random number must be in [0, 1)"), "{error}");
        let error = sample_token(&[0.0, 0.0], 1.0, 1.0, f64::NAN)
            .unwrap_err()
            .to_string();
        assert!(error.contains("random number must be in [0, 1)"), "{error}");
    }

    #[test]
    fn sample_token_handles_tiny_temperature_without_overflow() {
        let scores = [0.0f32, 1.0, 0.5];
        assert_eq!(sample_token(&scores, 1e-40, 1.0, 0.0).unwrap(), 1);
        assert_eq!(sample_token(&scores, 1e-40, 1.0, 0.99).unwrap(), 1);
    }

    #[test]
    fn sample_token_accumulates_large_uniform_vocabularies_in_f64() {
        let scores = vec![0.0f32; 50_257];
        assert_eq!(sample_token(&scores, 1.0, 1.0, 0.5).unwrap(), 25_128);
        assert_eq!(sample_token(&scores, 1.0, 1.0, 0.99999).unwrap(), 50_256);
        let scores = vec![0.0f32; 151_936];
        assert_eq!(sample_token(&scores, 1.0, 1.0, 0.5).unwrap(), 75_968);
        assert_eq!(sample_token(&scores, 1.0, 1.0, 0.99999).unwrap(), 151_934);
    }
}
