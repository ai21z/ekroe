use std::fs;
use std::io::{self, BufRead};

use anyhow::{Context, Result, bail};

use crate::math::softmax;

#[derive(Debug, serde::Deserialize)]
pub struct Tokens {
    pub count: usize,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default = "full_top_p")]
    pub top_p: f32,
}

fn full_top_p() -> f32 {
    1.0
}

pub fn parse_tokens(text: &str) -> Result<Tokens> {
    let tokens: Tokens = serde_json::from_str(text).context("tokens.json is not valid JSON")?;
    if let Some(temperature) = tokens.temperature
        && (!temperature.is_finite() || temperature <= 0.0)
    {
        bail!("tokens.json: temperature must be a positive number, got {temperature}");
    }
    if !tokens.top_p.is_finite() || tokens.top_p <= 0.0 || tokens.top_p > 1.0 {
        bail!("tokens.json: top_p must be in (0, 1], got {}", tokens.top_p);
    }
    Ok(tokens)
}

pub fn read_tokens(path: &str) -> Result<Tokens> {
    let text = fs::read_to_string(path).with_context(|| format!("reading {path}"))?;
    parse_tokens(&text)
}

pub fn read_randoms(count: usize) -> Result<Vec<f32>> {
    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();
    let mut randoms = Vec::with_capacity(count);
    for index in 0..count {
        let line = lines
            .next()
            .with_context(|| format!("stdin: missing random number {}", index + 1))?
            .context("reading stdin")?;
        let trimmed = line.trim();
        let value: f32 = trimmed
            .parse()
            .with_context(|| format!("stdin: invalid random number {trimmed:?}"))?;
        randoms.push(value);
    }
    Ok(randoms)
}

pub fn argmax(scores: &[f32]) -> Result<usize> {
    let mut best: Option<(usize, f32)> = None;
    for (id, &score) in scores.iter().enumerate() {
        if best.is_none_or(|(_, top)| score > top) {
            best = Some((id, score));
        }
    }
    best.map(|(id, _)| id)
        .context("vocabulary must not be empty")
}

pub fn sample_token(scores: &[f32], temperature: f32, top_p: f32, r: f32) -> Result<usize> {
    let scaled: Vec<f32> = scores.iter().map(|&score| score / temperature).collect();
    let probs = softmax(&scaled);
    let mut order: Vec<usize> = (0..probs.len()).collect();
    order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
    let mut kept = Vec::new();
    let mut mass = 0.0;
    for &id in &order {
        kept.push(id);
        mass += probs[id];
        if mass >= top_p {
            break;
        }
    }
    let kept_mass: f32 = kept.iter().map(|&id| probs[id]).sum();
    let last = *kept.last().context("vocabulary must not be empty")?;
    let mut total = 0.0;
    for &id in &kept {
        total += probs[id] / kept_mass;
        if total > r {
            return Ok(id);
        }
    }
    Ok(last)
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
    fn parse_tokens_rejects_missing_count() {
        let error = parse_tokens(r#"{"temperature": 0.8}"#).unwrap_err();
        let error = format!("{error:#}");
        assert!(error.contains("missing field `count`"), "{error}");
    }
}
