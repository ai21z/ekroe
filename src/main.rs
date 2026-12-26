use std::collections::HashMap;
use std::env;
use std::fs;
use std::io::{self, BufRead};
use std::process;

use anyhow::{Context, Result, anyhow, bail};

#[derive(Debug)]
struct Tensor {
    dtype: String,
    shape: Vec<u64>,
    values: Vec<f32>,
}

fn load_tensors(path: &str) -> Result<HashMap<String, Tensor>> {
    let file = fs::read(path).with_context(|| format!("reading {path}"))?;
    parse_tensors(&file).with_context(|| format!("parsing {path}"))
}

fn parse_tensors(file: &[u8]) -> Result<HashMap<String, Tensor>> {
    let (len_bytes, rest) = file
        .split_first_chunk::<8>()
        .context("file shorter than the 8-byte header length")?;
    let header_len = usize::try_from(u64::from_le_bytes(*len_bytes))
        .context("header length does not fit in usize")?;
    let (header_bytes, data) = rest
        .split_at_checked(header_len)
        .context("file shorter than the declared header")?;
    let header: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(header_bytes).context("header is not valid JSON")?;

    let mut tensors = HashMap::new();
    for (name, info) in &header {
        if name == "__metadata__" {
            continue;
        }
        let dtype = info["dtype"]
            .as_str()
            .with_context(|| format!("tensor {name}: invalid dtype"))?
            .to_string();
        let shape = info["shape"]
            .as_array()
            .with_context(|| format!("tensor {name}: invalid shape"))?
            .iter()
            .map(|dim| dim.as_u64().context("shape dimension is not an integer"))
            .collect::<Result<Vec<u64>>>()?;
        let offsets = info["data_offsets"]
            .as_array()
            .with_context(|| format!("tensor {name}: invalid data_offsets"))?;
        let [start, end] = match offsets.as_slice() {
            [start, end] => [
                usize::try_from(start.as_u64().context("invalid start offset")?)
                    .context("start offset does not fit in usize")?,
                usize::try_from(end.as_u64().context("invalid end offset")?)
                    .context("end offset does not fit in usize")?,
            ],
            _ => bail!("tensor {name}: data_offsets must have two values"),
        };
        let bytes = data
            .get(start..end)
            .with_context(|| format!("tensor {name}: data range out of bounds"))?;
        let (chunks, remainder) = bytes.as_chunks::<4>();
        if !remainder.is_empty() {
            bail!("tensor {name}: data length is not a multiple of 4 bytes");
        }
        let values = match dtype.as_str() {
            "F32" => chunks
                .iter()
                .map(|chunk| f32::from_bits(u32::from_le_bytes(*chunk)))
                .collect(),
            "I32" => chunks
                .iter()
                .map(|chunk| (u32::from_le_bytes(*chunk) as i32) as f32)
                .collect(),
            other => bail!("tensor {name}: unsupported dtype {other}"),
        };
        tensors.insert(
            name.clone(),
            Tensor {
                dtype,
                shape,
                values,
            },
        );
    }
    Ok(tensors)
}

fn inspect(path: &str) -> Result<String> {
    let tensors = load_tensors(path)?;
    let mut entries: Vec<(&str, &Tensor)> = tensors
        .iter()
        .map(|(name, tensor)| (name.as_str(), tensor))
        .collect();
    entries.sort_unstable_by_key(|(name, _)| *name);
    let summaries: Vec<serde_json::Value> = entries
        .into_iter()
        .map(|(name, tensor)| {
            let first = &tensor.values[..tensor.values.len().min(4)];
            serde_json::json!({
                "name": name,
                "dtype": tensor.dtype,
                "shape": tensor.shape,
                "first": first,
            })
        })
        .collect();
    serde_json::to_string(&summaries).context("serializing tensor summary to JSON")
}

fn columns(tensor: &Tensor) -> Result<usize> {
    let [_, cols] = tensor.shape.as_slice() else {
        bail!("expected a two-dimensional tensor");
    };
    usize::try_from(*cols).context("column count does not fit in usize")
}

fn row_count(tensor: &Tensor) -> Result<usize> {
    let [rows, _] = tensor.shape.as_slice() else {
        bail!("expected a two-dimensional tensor");
    };
    usize::try_from(*rows).context("row count does not fit in usize")
}

fn row(tensor: &Tensor, index: usize) -> Result<&[f32]> {
    let width = columns(tensor)?;
    let start = index.checked_mul(width).context("row offset overflow")?;
    let end = start.checked_add(width).context("row end overflow")?;
    tensor
        .values
        .get(start..end)
        .with_context(|| format!("row {index} out of bounds"))
}

fn read_ids(path: &str) -> Result<Vec<usize>> {
    let text = fs::read_to_string(path).with_context(|| format!("reading {path}"))?;
    serde_json::from_str(&text).context("ids.json must be an array of token IDs")
}

#[derive(Debug)]
struct Tokens {
    count: usize,
    temperature: Option<f32>,
    top_p: f32,
}

fn parse_tokens(text: &str) -> Result<Tokens> {
    let tokens: serde_json::Value =
        serde_json::from_str(text).context("tokens.json is not valid JSON")?;
    let count = tokens
        .get("count")
        .and_then(serde_json::Value::as_u64)
        .context("tokens.json: missing count")?;
    let count = usize::try_from(count).context("tokens.json: count does not fit in usize")?;
    let temperature = tokens
        .get("temperature")
        .map(|value| {
            value
                .as_f64()
                .with_context(|| format!("tokens.json: invalid temperature {value}"))
        })
        .transpose()?
        .map(|value| value as f32);
    let top_p = tokens
        .get("top_p")
        .map(|value| {
            value
                .as_f64()
                .with_context(|| format!("tokens.json: invalid top_p {value}"))
        })
        .transpose()?
        .map_or(1.0, |value| value as f32);
    if let Some(temperature) = temperature
        && (!temperature.is_finite() || temperature <= 0.0)
    {
        bail!("tokens.json: temperature must be a positive number, got {temperature}");
    }
    if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
        bail!("tokens.json: top_p must be in (0, 1], got {top_p}");
    }
    Ok(Tokens {
        count,
        temperature,
        top_p,
    })
}

fn read_tokens(path: &str) -> Result<Tokens> {
    let text = fs::read_to_string(path).with_context(|| format!("reading {path}"))?;
    parse_tokens(&text)
}

fn read_randoms(count: usize) -> Result<Vec<f32>> {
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

fn embed_row(id: usize, position: usize, wte: &Tensor, wpe: &Tensor) -> Result<Vec<f32>> {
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

fn embedding_rows(ids: &[usize], wte: &Tensor, wpe: &Tensor) -> Result<Vec<Vec<f32>>> {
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

fn embed(model: &str, ids_path: &str) -> Result<String> {
    let tensors = load_tensors(model)?;
    let wte = tensor(&tensors, "wte.weight")?;
    let wpe = tensor(&tensors, "wpe.weight")?;
    let ids = read_ids(ids_path)?;
    let embeddings = embedding_rows(&ids, wte, wpe)?;
    serde_json::to_string(&embeddings).context("serializing embeddings to JSON")
}

fn linear(row: &[f32], weight: &Tensor, bias: &Tensor) -> Result<Vec<f32>> {
    let [in_dim, out_dim] = weight.shape.as_slice() else {
        bail!("weight must have shape [in, out]");
    };
    let in_dim = usize::try_from(*in_dim).context("input size does not fit in usize")?;
    let out_dim = usize::try_from(*out_dim).context("output size does not fit in usize")?;
    if row.len() != in_dim {
        bail!("row has {} numbers, weight expects {in_dim}", row.len());
    }
    if bias.values.len() != out_dim {
        bail!(
            "bias has {} numbers, weight produces {out_dim}",
            bias.values.len()
        );
    }
    let mut out = bias.values.clone();
    for (i, &input) in row.iter().enumerate() {
        let start = i * out_dim;
        let weight_row = weight
            .values
            .get(start..start + out_dim)
            .context("weight data does not match its shape")?;
        for (value, &w) in out.iter_mut().zip(weight_row) {
            *value += input * w;
        }
    }
    Ok(out)
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len().min(b.len());
    let a = &a[..len];
    let b = &b[..len];
    let (a_chunks, a_tail) = a.as_chunks::<8>();
    let (b_chunks, b_tail) = b.as_chunks::<8>();
    let mut sums = [0.0f32; 8];
    for (x, y) in a_chunks.iter().zip(b_chunks) {
        for (sum, (x, y)) in sums.iter_mut().zip(x.iter().zip(y)) {
            *sum += x * y;
        }
    }
    let mut total = sums.iter().sum::<f32>();
    for (x, y) in a_tail.iter().zip(b_tail) {
        total += x * y;
    }
    total
}

fn softmax(scores: &[f32]) -> Vec<f32> {
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = scores.iter().map(|score| (score - max).exp()).collect();
    let total: f32 = exps.iter().sum();
    exps.into_iter().map(|exp| exp / total).collect()
}

fn argmax(scores: &[f32]) -> Result<usize> {
    let mut best: Option<(usize, f32)> = None;
    for (id, &score) in scores.iter().enumerate() {
        if best.is_none_or(|(_, top)| score > top) {
            best = Some((id, score));
        }
    }
    best.map(|(id, _)| id)
        .context("vocabulary must not be empty")
}

fn sample_token(scores: &[f32], temperature: f32, top_p: f32, r: f32) -> Result<usize> {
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

#[derive(Debug)]
struct Config {
    n_embd: usize,
    n_head: usize,
    n_layer: usize,
}

fn read_config(path: &str) -> Result<Config> {
    let text = fs::read_to_string(path).with_context(|| format!("reading {path}"))?;
    let config: serde_json::Value =
        serde_json::from_str(&text).context("config.json is not valid JSON")?;
    let n_embd = config["n_embd"]
        .as_u64()
        .context("config.json: missing n_embd")?;
    let n_head = config["n_head"]
        .as_u64()
        .context("config.json: missing n_head")?;
    let n_layer = config["n_layer"]
        .as_u64()
        .context("config.json: missing n_layer")?;
    let n_embd = usize::try_from(n_embd).context("n_embd does not fit in usize")?;
    let n_head = usize::try_from(n_head).context("n_head does not fit in usize")?;
    let n_layer = usize::try_from(n_layer).context("n_layer does not fit in usize")?;
    if n_head == 0 || !n_embd.is_multiple_of(n_head) {
        bail!("n_embd {n_embd} must be divisible by n_head {n_head}");
    }
    Ok(Config {
        n_embd,
        n_head,
        n_layer,
    })
}

fn tensor<'a>(tensors: &'a HashMap<String, Tensor>, name: &str) -> Result<&'a Tensor> {
    tensors.get(name).with_context(|| format!("missing {name}"))
}

fn read_rows(path: &str) -> Result<Vec<Vec<f32>>> {
    let text = fs::read_to_string(path).with_context(|| format!("reading {path}"))?;
    serde_json::from_str(&text).context("input.json must be an array of rows")
}

fn parse_layer(layer: &str) -> Result<usize> {
    layer
        .parse::<usize>()
        .with_context(|| format!("layer must be a number, got {layer}"))
}

#[derive(Debug)]
struct LayerCache {
    keys: Vec<Vec<Vec<f32>>>,
    values: Vec<Vec<Vec<f32>>>,
}

impl LayerCache {
    fn new(n_head: usize) -> Self {
        Self {
            keys: vec![Vec::new(); n_head],
            values: vec![Vec::new(); n_head],
        }
    }
}

fn attention(
    rows: &[Vec<f32>],
    c_attn_weight: &Tensor,
    c_attn_bias: &Tensor,
    c_proj_weight: &Tensor,
    c_proj_bias: &Tensor,
    config: &Config,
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
            cache.keys[head].push(projected[n_embd + start..n_embd + start + head_size].to_vec());
            cache.values[head]
                .push(projected[2 * n_embd + start..2 * n_embd + start + head_size].to_vec());
            let scores: Vec<f32> = cache.keys[head]
                .iter()
                .map(|key| dot(q_head, key) / scale)
                .collect();
            let weights = softmax(&scores);
            let mixed_head = &mut mixed[start..start + head_size];
            for (weight, value) in weights.iter().zip(&cache.values[head]) {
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
    if weight.values.len() != n || bias.values.len() != n {
        bail!(
            "layer norm expects {n} weights and {n} biases, got {} and {}",
            weight.values.len(),
            bias.values.len()
        );
    }
    let mean = row.iter().sum::<f32>() / n as f32;
    let variance = row.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / n as f32;
    let denom = (variance + 0.00001).sqrt();
    Ok(row
        .iter()
        .zip(&weight.values)
        .zip(&bias.values)
        .map(|((x, &w), &b)| (x - mean) / denom * w + b)
        .collect())
}

fn attn(model: &str, config_path: &str, layer: &str, input_path: &str) -> Result<String> {
    let layer = parse_layer(layer)?;
    let config = read_config(config_path)?;
    let tensors = load_tensors(model)?;
    let prefix = format!("h.{layer}.attn");
    let c_attn_weight = tensor(&tensors, &format!("{prefix}.c_attn.weight"))?;
    let c_attn_bias = tensor(&tensors, &format!("{prefix}.c_attn.bias"))?;
    let c_proj_weight = tensor(&tensors, &format!("{prefix}.c_proj.weight"))?;
    let c_proj_bias = tensor(&tensors, &format!("{prefix}.c_proj.bias"))?;
    let rows = read_rows(input_path)?;
    let mut cache = LayerCache::new(config.n_head);
    let outputs = attention(
        &rows,
        c_attn_weight,
        c_attn_bias,
        c_proj_weight,
        c_proj_bias,
        &config,
        &mut cache,
    )?;
    serde_json::to_string(&outputs).context("serializing attention output to JSON")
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

fn block_layer(
    rows: &[Vec<f32>],
    tensors: &HashMap<String, Tensor>,
    layer: usize,
    config: &Config,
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
    config: &Config,
    cache: &mut LayerCache,
) -> Result<Vec<f32>> {
    let mut rows = block_layer(&[row], tensors, layer, config, cache)?;
    rows.pop().context("block must return one row")
}

fn block(model: &str, config_path: &str, layer: &str, input_path: &str) -> Result<String> {
    let layer = parse_layer(layer)?;
    let config = read_config(config_path)?;
    let tensors = load_tensors(model)?;
    let rows = read_rows(input_path)?;
    let mut cache = LayerCache::new(config.n_head);
    let outputs = block_layer(&rows, &tensors, layer, &config, &mut cache)?;
    serde_json::to_string(&outputs).context("serializing block output to JSON")
}

fn row_logits(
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

fn token_logits(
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

fn sequence_logits(
    ids: &[usize],
    wte: &Tensor,
    wpe: &Tensor,
    lnf_weight: &Tensor,
    lnf_bias: &Tensor,
    tensors: &HashMap<String, Tensor>,
    config: &Config,
) -> Result<Vec<f32>> {
    let mut rows = embedding_rows(ids, wte, wpe)?;
    for layer in 0..config.n_layer {
        let mut cache = LayerCache::new(config.n_head);
        rows = block_layer(&rows, tensors, layer, config, &mut cache)?;
    }
    token_logits(&rows, wte, lnf_weight, lnf_bias)
}

fn logits(model: &str, config_path: &str, ids_path: &str) -> Result<String> {
    let config = read_config(config_path)?;
    let tensors = load_tensors(model)?;
    let wte = tensor(&tensors, "wte.weight")?;
    let wpe = tensor(&tensors, "wpe.weight")?;
    let lnf_weight = tensor(&tensors, "ln_f.weight")?;
    let lnf_bias = tensor(&tensors, "ln_f.bias")?;
    let ids = read_ids(ids_path)?;
    let scores = sequence_logits(&ids, wte, wpe, lnf_weight, lnf_bias, &tensors, &config)?;
    serde_json::to_string(&scores).context("serializing logits to JSON")
}

fn generate(model: &str, config_path: &str, ids_path: &str, tokens_path: &str) -> Result<String> {
    let config = read_config(config_path)?;
    let tensors = load_tensors(model)?;
    let wte = tensor(&tensors, "wte.weight")?;
    let wpe = tensor(&tensors, "wpe.weight")?;
    let lnf_weight = tensor(&tensors, "ln_f.weight")?;
    let lnf_bias = tensor(&tensors, "ln_f.bias")?;
    let mut ids = read_ids(ids_path)?;
    let tokens = read_tokens(tokens_path)?;
    let needed_positions = ids.len().saturating_add(tokens.count.saturating_sub(1));
    let max_positions = row_count(wpe)?;
    if needed_positions > max_positions {
        bail!(
            "generation needs {needed_positions} positions ({} prompt tokens, {} generated) but wpe has {max_positions} rows",
            ids.len(),
            tokens.count
        );
    }
    let randoms = match tokens.temperature {
        Some(_) => read_randoms(tokens.count)?,
        None => vec![0.0; tokens.count],
    };
    let mut caches: Vec<LayerCache> = (0..config.n_layer)
        .map(|_| LayerCache::new(config.n_head))
        .collect();
    let mut rows = embedding_rows(&ids, wte, wpe)?;
    for (layer, cache) in caches.iter_mut().enumerate() {
        rows = block_layer(&rows, &tensors, layer, &config, cache)?;
    }
    let mut last = rows
        .pop()
        .context("ids.json must contain at least one token")?;
    let mut generated = Vec::with_capacity(tokens.count);
    for (step, &r) in randoms.iter().enumerate() {
        let scores = row_logits(&last, wte, lnf_weight, lnf_bias)?;
        let best = match tokens.temperature {
            Some(temperature) => sample_token(&scores, temperature, tokens.top_p, r)?,
            None => argmax(&scores)?,
        };
        ids.push(best);
        generated.push(best);
        if step + 1 == tokens.count {
            break;
        }
        let mut row = embed_row(best, ids.len() - 1, wte, wpe)?;
        for (layer, cache) in caches.iter_mut().enumerate() {
            row = block_row(row, &tensors, layer, &config, cache)?;
        }
        last = row;
    }
    serde_json::to_string(&generated).context("serializing generated ids to JSON")
}

const USAGE: &str = "usage: inspect <model.safetensors> | embed <model.safetensors> <ids.json> | attn <model.safetensors> <config.json> <layer> <input.json> | block <model.safetensors> <config.json> <layer> <input.json> | logits <model.safetensors> <config.json> <ids.json> | generate <model.safetensors> <config.json> <ids.json> <tokens.json>";

fn main() {
    let args: Vec<String> = env::args().collect();
    let result = match args.get(1).map(String::as_str) {
        Some("-h" | "--help") => {
            println!("{USAGE}");
            return;
        }
        Some("inspect") => args.get(2).context(USAGE).and_then(|path| inspect(path)),
        Some("embed") => match (args.get(2), args.get(3)) {
            (Some(model), Some(ids)) => embed(model, ids),
            _ => Err(anyhow!(USAGE)),
        },
        Some("attn") => match (args.get(2), args.get(3), args.get(4), args.get(5)) {
            (Some(model), Some(config), Some(layer), Some(input)) => {
                attn(model, config, layer, input)
            }
            _ => Err(anyhow!(USAGE)),
        },
        Some("block") => match (args.get(2), args.get(3), args.get(4), args.get(5)) {
            (Some(model), Some(config), Some(layer), Some(input)) => {
                block(model, config, layer, input)
            }
            _ => Err(anyhow!(USAGE)),
        },
        Some("logits") => match (args.get(2), args.get(3), args.get(4)) {
            (Some(model), Some(config), Some(ids)) => logits(model, config, ids),
            _ => Err(anyhow!(USAGE)),
        },
        Some("generate") => match (args.get(2), args.get(3), args.get(4), args.get(5)) {
            (Some(model), Some(config), Some(ids), Some(tokens)) => {
                generate(model, config, ids, tokens)
            }
            _ => Err(anyhow!(USAGE)),
        },
        Some(other) => Err(anyhow!("unknown command {other}")),
        None => Err(anyhow!(USAGE)),
    };
    match result {
        Ok(json) => println!("{json}"),
        Err(error) => {
            eprintln!("{error:#}");
            process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor(shape: Vec<u64>, values: Vec<f32>) -> Tensor {
        Tensor {
            dtype: "F32".to_string(),
            shape,
            values,
        }
    }

    #[test]
    fn columns_reads_second_dimension() {
        let t = tensor(vec![2, 3], vec![0.0; 6]);
        assert_eq!(columns(&t).unwrap(), 3);
    }

    #[test]
    fn columns_rejects_non_2d() {
        let t = tensor(vec![3], vec![0.0; 3]);
        assert!(columns(&t).is_err());
    }

    #[test]
    fn row_returns_expected_slice() {
        let t = tensor(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(row(&t, 1).unwrap(), &[3.0, 4.0]);
    }

    #[test]
    fn row_rejects_out_of_bounds() {
        let t = tensor(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        assert!(row(&t, 2).is_err());
    }

    #[test]
    fn row_rejects_overflow() {
        let t = tensor(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        assert!(row(&t, usize::MAX).is_err());
    }

    #[test]
    fn linear_multiplies_row_and_adds_bias() {
        let weight = tensor(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        let bias = tensor(vec![2], vec![10.0, 20.0]);
        assert_eq!(
            linear(&[1.0, 0.0], &weight, &bias).unwrap(),
            vec![11.0, 22.0]
        );
    }

    #[test]
    fn linear_rejects_mismatched_row() {
        let weight = tensor(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        let bias = tensor(vec![2], vec![0.0, 0.0]);
        assert!(linear(&[1.0], &weight, &bias).is_err());
    }

    #[test]
    fn linear_rejects_mismatched_bias() {
        let weight = tensor(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        let bias = tensor(vec![1], vec![0.0]);
        assert!(linear(&[1.0, 0.0], &weight, &bias).is_err());
    }

    #[test]
    fn dot_multiplies_and_sums() {
        assert_eq!(dot(&[1.0, 2.0], &[3.0, 4.0]), 11.0);
    }

    #[test]
    fn softmax_of_single_score_is_one() {
        assert_eq!(softmax(&[3.5]), vec![1.0]);
    }

    #[test]
    fn softmax_of_equal_scores_is_uniform() {
        assert_eq!(softmax(&[0.0, 0.0]), vec![0.5, 0.5]);
    }

    #[test]
    fn softmax_weights_follow_score_gaps() {
        let weights = softmax(&[2.0, 4.0]);
        assert!((weights.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!((weights[1] - 0.8808).abs() < 1e-3);
    }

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
    fn greedy_example_picks_token_one_twice() {
        let wte = tensor(vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]);
        let wpe = tensor(vec![4, 2], vec![0.0; 8]);
        let weight = tensor(vec![2], vec![0.0, 0.0]);
        let bias = tensor(vec![2], vec![0.0, 1.0]);
        let config = Config {
            n_embd: 2,
            n_head: 1,
            n_layer: 0,
        };
        let tensors = HashMap::new();
        let mut ids = vec![0];
        let mut generated = Vec::new();
        for _ in 0..2 {
            let scores =
                sequence_logits(&ids, &wte, &wpe, &weight, &bias, &tensors, &config).unwrap();
            let best = argmax(&scores).unwrap();
            ids.push(best);
            generated.push(best);
        }
        assert_eq!(generated, vec![1, 1]);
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
    fn cached_attention_matches_full_attention() {
        let config = Config {
            n_embd: 2,
            n_head: 1,
            n_layer: 0,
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

    fn safetensors_bytes(header: serde_json::Value, data: &[u8]) -> Vec<u8> {
        let header_bytes = serde_json::to_vec(&header).unwrap();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&header_bytes);
        bytes.extend_from_slice(data);
        bytes
    }

    #[test]
    fn parse_tensors_reads_f32_and_i32_tensors() {
        let mut data = Vec::new();
        for value in [1.0f32, 2.0, 3.0, 4.0] {
            data.extend_from_slice(&value.to_le_bytes());
        }
        for value in [1i32, -2, 3] {
            data.extend_from_slice(&value.to_le_bytes());
        }
        let header = serde_json::json!({
            "weights": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]},
            "ids": {"dtype": "I32", "shape": [1, 3], "data_offsets": [16, 28]},
        });
        let tensors = parse_tensors(&safetensors_bytes(header, &data)).unwrap();
        let weights = tensors.get("weights").unwrap();
        assert_eq!(weights.dtype, "F32");
        assert_eq!(weights.shape, vec![2, 2]);
        assert_eq!(row(weights, 1).unwrap(), &[3.0, 4.0]);
        let ids = tensors.get("ids").unwrap();
        assert_eq!(ids.dtype, "I32");
        assert_eq!(row(ids, 0).unwrap(), &[1.0, -2.0, 3.0]);
    }

    #[test]
    fn parse_tensors_rejects_short_file() {
        let error = parse_tensors(b"abc").unwrap_err().to_string();
        assert!(error.contains("8-byte header length"), "{error}");
    }

    #[test]
    fn parse_tensors_rejects_truncated_header() {
        let mut bytes = 100u64.to_le_bytes().to_vec();
        bytes.extend_from_slice(b"{}");
        let error = parse_tensors(&bytes).unwrap_err().to_string();
        assert!(
            error.contains("shorter than the declared header"),
            "{error}"
        );
    }

    #[test]
    fn parse_tensors_rejects_invalid_header_json() {
        let mut bytes = 2u64.to_le_bytes().to_vec();
        bytes.extend_from_slice(b"[]");
        let error = parse_tensors(&bytes).unwrap_err().to_string();
        assert!(error.contains("header is not valid JSON"), "{error}");
    }

    #[test]
    fn parse_tensors_rejects_unsupported_dtype() {
        let header = serde_json::json!({
            "weights": {"dtype": "F64", "shape": [1], "data_offsets": [0, 8]},
        });
        let error = parse_tensors(&safetensors_bytes(header, &[0u8; 8]))
            .unwrap_err()
            .to_string();
        assert!(error.contains("unsupported dtype F64"), "{error}");
    }

    #[test]
    fn parse_tensors_rejects_partial_f32_data() {
        let header = serde_json::json!({
            "weights": {"dtype": "F32", "shape": [1], "data_offsets": [0, 3]},
        });
        let error = parse_tensors(&safetensors_bytes(header, &[0u8; 3]))
            .unwrap_err()
            .to_string();
        assert!(error.contains("not a multiple of 4 bytes"), "{error}");
    }

    #[test]
    fn parse_tensors_rejects_out_of_bounds_offsets() {
        let header = serde_json::json!({
            "weights": {"dtype": "F32", "shape": [2], "data_offsets": [0, 16]},
        });
        let error = parse_tensors(&safetensors_bytes(header, &[0u8; 4]))
            .unwrap_err()
            .to_string();
        assert!(error.contains("data range out of bounds"), "{error}");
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
        let error = parse_tokens(r#"{"temperature": 0.8}"#)
            .unwrap_err()
            .to_string();
        assert!(error.contains("missing count"), "{error}");
    }
}
