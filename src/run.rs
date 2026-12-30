use std::io::{self, BufRead, BufWriter, Read, Write};

use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Deserializer, Serialize};

use crate::config::read_config;
use crate::engine::Engine;
use crate::load_decoder;
use crate::sampling::{Tokens, full_top_p};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    #[serde(default, deserialize_with = "non_null")]
    prompt: Option<String>,
    #[serde(default, deserialize_with = "non_null")]
    ids: Option<Vec<usize>>,
    count: usize,
    temperature: Option<f64>,
    #[serde(default = "full_top_p")]
    top_p: f64,
    #[serde(default)]
    randoms: Vec<f64>,
    #[serde(default)]
    literal_specials: bool,
}

fn non_null<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
    deserializer: D,
) -> Result<Option<T>, D::Error> {
    T::deserialize(deserializer).map(Some)
}

#[derive(Serialize)]
#[serde(rename_all = "lowercase")]
enum Reply {
    Text(String),
    Ids(Vec<usize>),
    Error(String),
}

fn generate(engine: &mut Engine, line: &[u8], tokenizer_error: Option<&str>) -> Result<Reply> {
    ensure!(
        line.trim_ascii_start().starts_with(b"{"),
        "expected a JSON object"
    );
    let request: Request = serde_json::from_slice(line)?;
    let tokens = Tokens {
        count: request.count,
        temperature: request.temperature,
        top_p: request.top_p,
    };
    tokens.validate()?;
    if tokens.temperature.is_some() {
        ensure!(
            request.randoms.len() == tokens.count,
            "expected {} randoms",
            tokens.count
        );
        ensure!(
            request.randoms.iter().all(|r| (0.0..1.0).contains(r)),
            "randoms must be in [0, 1)"
        );
    } else {
        ensure!(request.randoms.is_empty(), "randoms require temperature");
    }
    let randoms = |_| Ok(request.randoms);
    match (request.prompt, request.ids) {
        (Some(prompt), None) => {
            if let Some(error) = tokenizer_error {
                bail!("{error}");
            }
            engine
                .generate_text(&prompt, &tokens, request.literal_specials, randoms)
                .map(Reply::Text)
        }
        (None, Some(ids)) => {
            ensure!(
                !request.literal_specials,
                "literal_specials requires a text prompt"
            );
            engine.generate_ids(&ids, &tokens, randoms).map(Reply::Ids)
        }
        _ => bail!("supply exactly one of prompt or ids"),
    }
}

pub fn requests(dir: &str) -> Result<()> {
    let config = read_config(&format!("{dir}/config.json"))?;
    let tokenizer = load_decoder(&format!("{dir}/tokenizer.json"));
    let tokenizer_error = tokenizer.as_ref().err().map(|e| format!("{e:#}"));
    let mut engine = Engine::new(&format!("{dir}/model.safetensors"), config, tokenizer.ok());
    engine.load()?;

    const MAX_LINE: usize = 16 * 1024 * 1024;
    let mut input = io::stdin().lock();
    let mut output = BufWriter::new(io::stdout().lock());
    let mut line = Vec::new();
    loop {
        line.clear();
        let n = input
            .by_ref()
            .take(MAX_LINE as u64 + 2)
            .read_until(b'\n', &mut line)?;
        if n == 0 {
            return Ok(());
        }
        let payload = line
            .strip_suffix(b"\r\n")
            .or_else(|| line.strip_suffix(b"\n"))
            .unwrap_or(&line);
        let reply = if payload.len() > MAX_LINE {
            if !line.ends_with(b"\n") {
                input.skip_until(b'\n')?;
            }
            Reply::Error(format!("request exceeds {MAX_LINE} bytes"))
        } else {
            generate(&mut engine, payload, tokenizer_error.as_deref())
                .unwrap_or_else(|e| Reply::Error(format!("{e:#}")))
        };
        serde_json::to_writer(&mut output, &reply)?;
        writeln!(output)?;
        output.flush()?;
    }
}
