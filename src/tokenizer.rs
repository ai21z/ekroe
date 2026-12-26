use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fmt;
use std::fs;

use anyhow::{Context, Result, bail, ensure};
use fancy_regex::Regex;
use serde::de::{self, MapAccess, SeqAccess, Visitor, value::SeqAccessDeserializer};
use serde::{Deserialize, Deserializer};
use serde_json::Value;
use unicode_normalization_alignments::{IsNormalized, UnicodeNormalization, is_nfc_quick};

const GPT2: &str = r"'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
const QWEN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

#[derive(Deserialize)]
struct TokenizerFile {
    model: Bpe,
    pre_tokenizer: Value,
    normalizer: Option<Value>,
    post_processor: Option<Value>,
    decoder: Value,
    padding: Option<Value>,
    truncation: Option<Value>,
    #[serde(default)]
    added_tokens: Vec<AddedToken>,
}

#[derive(Deserialize)]
struct Bpe {
    #[serde(rename = "type")]
    kind: Option<String>,
    #[serde(deserialize_with = "read_vocab")]
    vocab: HashMap<String, usize>,
    merges: Vec<Pair>,
    dropout: Option<f64>,
    unk_token: Option<String>,
    continuing_subword_prefix: Option<String>,
    end_of_word_suffix: Option<String>,
    #[serde(default)]
    byte_fallback: bool,
    #[serde(default)]
    ignore_merges: bool,
}

fn read_vocab<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<HashMap<String, usize>, D::Error> {
    struct Vocab;
    impl<'de> Visitor<'de> for Vocab {
        type Value = HashMap<String, usize>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a mapping of unique vocabulary symbols to IDs")
        }

        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
            let mut vocab = HashMap::new();
            while let Some((symbol, id)) = map.next_entry::<String, usize>()? {
                match vocab.entry(symbol) {
                    std::collections::hash_map::Entry::Vacant(slot) => {
                        slot.insert(id);
                    }
                    std::collections::hash_map::Entry::Occupied(slot) => {
                        return Err(de::Error::custom(format!(
                            "duplicate vocabulary symbol {:?}",
                            slot.key()
                        )));
                    }
                }
            }
            Ok(vocab)
        }
    }
    deserializer.deserialize_map(Vocab)
}

enum Pair {
    Line(String),
    Symbols([String; 2]),
}

// Choose the merge format from the JSON type without retrying every array as a string.
impl<'de> Deserialize<'de> for Pair {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct PairVisitor;
        impl<'de> Visitor<'de> for PairVisitor {
            type Value = Pair;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a merge string or a pair of symbols")
            }

            fn visit_str<E: de::Error>(self, line: &str) -> Result<Pair, E> {
                Ok(Pair::Line(line.to_owned()))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Pair, A::Error> {
                <[String; 2]>::deserialize(SeqAccessDeserializer::new(seq)).map(Pair::Symbols)
            }
        }
        deserializer.deserialize_any(PairVisitor)
    }
}

#[derive(Deserialize)]
struct AddedToken {
    id: usize,
    content: String,
    single_word: bool,
    lstrip: bool,
    rstrip: bool,
    normalized: bool,
    #[serde(default)]
    special: bool,
}

struct AddedTokens {
    tokens: Vec<AddedToken>,
    initials: [bool; 256],
}

impl AddedTokens {
    fn new(mut tokens: Vec<AddedToken>) -> Self {
        tokens.sort_by_key(|token| Reverse(token.content.len()));
        let mut initials = [false; 256];
        for token in &tokens {
            initials[token.content.as_bytes()[0] as usize] = true;
        }
        Self { tokens, initials }
    }

    // Consume the plain prefix and the first matching token, longest first at a tie.
    #[inline]
    fn take<'a>(&self, text: &mut &'a str, literal_specials: bool) -> (&'a str, Option<usize>) {
        let input = *text;
        if !self.tokens.is_empty() {
            for (i, byte) in input.bytes().enumerate() {
                // Only an initial byte can pass this check, so i is a UTF-8 boundary.
                if self.initials[byte as usize]
                    && let Some(token) = self.tokens.iter().find(|t| {
                        !(literal_specials && t.special) && input[i..].starts_with(&t.content)
                    })
                {
                    *text = &input[i + token.content.len()..];
                    return (&input[..i], Some(token.id));
                }
            }
        }
        *text = "";
        (input, None)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Profile {
    Gpt2,
    Qwen,
}

impl Profile {
    fn normalize(self, text: &str) -> Cow<'_, str> {
        if self == Self::Qwen && !text.is_ascii() && is_nfc_quick(text.chars()) != IsNormalized::Yes
        {
            Cow::Owned(text.nfc().map(|(ch, _)| ch).collect())
        } else {
            Cow::Borrowed(text)
        }
    }

    // Return zero when the Unicode matcher must decide the next boundary.
    fn ascii_prefix(self, text: &[u8]) -> usize {
        if text[0] == b'\'' {
            for suffix in ["s", "t", "d", "m", "ll", "ve", "re"] {
                if let Some(part) = text[1..].get(..suffix.len())
                    && (part == suffix.as_bytes()
                        || (self == Self::Qwen && part.eq_ignore_ascii_case(suffix.as_bytes())))
                {
                    return 1 + suffix.len();
                }
            }
            return 0;
        }
        let start = usize::from(text[0] == b' ');
        let Some(first) = text.get(start) else {
            return 1;
        };
        let mut end = start;
        if first.is_ascii_alphabetic() {
            while end < text.len() && text[end].is_ascii_alphabetic() {
                end += 1;
            }
        } else if first.is_ascii_digit() {
            if self == Self::Qwen {
                // Qwen splits each digit and leaves any leading space separate.
                return 1;
            }
            while end < text.len() && text[end].is_ascii_digit() {
                end += 1;
            }
        } else {
            return 0;
        }
        if end < text.len() && !text[end].is_ascii() {
            0
        } else {
            end
        }
    }
}

impl TokenizerFile {
    fn profile(&self) -> Result<Profile> {
        ensure!(
            self.padding.is_none() && self.truncation.is_none(),
            "tokenizer padding and truncation are unsupported"
        );
        ensure!(
            self.decoder["type"] == "ByteLevel"
                && self
                    .post_processor
                    .as_ref()
                    .is_none_or(|p| p["type"] == "ByteLevel"),
            "expected a ByteLevel decoder and optional ByteLevel post-processor"
        );
        let pre = &self.pre_tokenizer;
        if self.normalizer.is_none()
            && pre["type"] == "ByteLevel"
            && pre["add_prefix_space"] == false
            && (pre.get("use_regex").is_none() || pre["use_regex"] == true)
        {
            return Ok(Profile::Gpt2);
        }
        if self.normalizer.as_ref().is_some_and(|n| n["type"] == "NFC")
            && pre["type"] == "Sequence"
            && let Some([split, bytes]) = pre["pretokenizers"].as_array().map(Vec::as_slice)
            && split["type"] == "Split"
            && split["pattern"]["Regex"] == QWEN
            && split["behavior"] == "Isolated"
            && split["invert"] == false
            && bytes["type"] == "ByteLevel"
            && bytes["add_prefix_space"] == false
            && bytes["use_regex"] == false
        {
            return Ok(Profile::Qwen);
        }
        bail!("unsupported tokenizer, expected GPT-2 or Qwen byte-level BPE")
    }
}

// ByteLevel represents each byte with a printable character in the vocabulary.
fn byte_alphabet() -> HashMap<char, u8> {
    let mut extra = '\u{100}'..;
    (0..=u8::MAX)
        .map(|byte| {
            let symbol = match byte {
                33..=126 | 161..=172 | 174..=255 => char::from(byte),
                _ => extra.next().expect("68 extra byte symbols"),
            };
            (symbol, byte)
        })
        .collect()
}

struct Merge {
    pair: (usize, usize),
    id: usize,
}

const NO_MERGE: usize = usize::MAX;
const SHORT_LIMIT: usize = 32;

struct Merges {
    rules: Vec<Merge>,
    ranks: HashMap<(usize, usize), usize>,
    low_ids: Vec<usize>,
}

pub struct Tokenizer {
    pub profile: Profile,
    pub literal_specials: bool,
    pub max_decode_bytes: usize,
    split: Regex,
    raw: AddedTokens,
    normalized: AddedTokens,
    byte_ids: [Option<usize>; 256],
    merges: Merges,
    pieces: Vec<Vec<u8>>,
}

impl Bpe {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.kind.as_deref().is_none_or(|k| k == "BPE")
                && self.dropout.is_none_or(|v| v == 0.0)
                && self.unk_token.is_none()
                && self
                    .continuing_subword_prefix
                    .as_deref()
                    .is_none_or(str::is_empty)
                && self.end_of_word_suffix.as_deref().is_none_or(str::is_empty)
                && !self.byte_fallback
                && !self.ignore_merges,
            "unsupported BPE model or options"
        );
        ensure!(!self.vocab.is_empty(), "empty BPE vocabulary");
        Ok(())
    }

    fn merge_table(&self) -> Result<Merges> {
        let mut rules = Vec::with_capacity(self.merges.len());
        let mut ranks = HashMap::with_capacity(self.merges.len());
        // The standard GPT-2 and Qwen vocabularies put all single bytes first.
        let mut low_ids = if self.vocab.len() >= 256 {
            vec![NO_MERGE; 256 * 256]
        } else {
            Vec::new()
        };
        let mut joined = String::new();
        for (rank, pair) in self.merges.iter().enumerate() {
            let (left, right) = match pair {
                Pair::Line(line) => line
                    .split_once(' ')
                    .with_context(|| format!("invalid merge {rank}"))?,
                Pair::Symbols([a, b]) => (a.as_str(), b.as_str()),
            };
            let lookup = |s: &str| {
                self.vocab
                    .get(s)
                    .copied()
                    .with_context(|| format!("merge {rank}: missing {s:?} in vocabulary"))
            };
            let key = (lookup(left)?, lookup(right)?);
            joined.clear();
            joined.push_str(left);
            joined.push_str(right);
            let id = lookup(&joined)?;
            if !low_ids.is_empty() && key.0 < 256 && key.1 < 256 {
                let slot = &mut low_ids[key.0 * 256 + key.1];
                ensure!(*slot == NO_MERGE, "duplicate merge {rank}");
                *slot = rank;
            } else {
                ensure!(ranks.insert(key, rank).is_none(), "duplicate merge {rank}");
            }
            rules.push(Merge { pair: key, id });
        }
        Ok(Merges {
            rules,
            ranks,
            low_ids,
        })
    }
}

impl TokenizerFile {
    fn added_tokens(
        mut self,
        profile: Profile,
        pieces: &mut Vec<Vec<u8>>,
        alphabet: &[Option<u8>],
    ) -> Result<(AddedTokens, AddedTokens)> {
        let mut seen = HashSet::new();
        self.added_tokens.sort_by_key(|token| token.id);
        for (i, token) in self.added_tokens.iter().enumerate() {
            let id = token.id;
            let text = &token.content;
            ensure!(
                !text.is_empty() && !token.single_word && !token.lstrip && !token.rstrip,
                "unsupported added token at ID {id}"
            );
            ensure!(seen.insert(text), "duplicate added token {text:?}");
            ensure!(
                i == 0 || self.added_tokens[i - 1].id != id,
                "duplicate added token ID {id}"
            );
            if let Some(&known) = self.model.vocab.get(text) {
                ensure!(id == known, "conflicting added token {text:?}");
            } else {
                ensure!(id == pieces.len(), "unexpected added token ID {id}");
                // ByteLevel falls back to UTF-8 for the entire token if any symbol is unmapped.
                let piece = text
                    .chars()
                    .map(|ch| alphabet.get(ch as usize).copied().flatten())
                    .collect::<Option<Vec<_>>>()
                    .unwrap_or_else(|| text.as_bytes().to_vec());
                pieces.push(piece);
            }
        }
        let (mut normalized, raw): (Vec<_>, Vec<_>) = self
            .added_tokens
            .into_iter()
            .partition(|token| token.normalized);
        if profile == Profile::Qwen {
            let mut patterns = HashSet::new();
            for token in &mut normalized {
                if let Cow::Owned(pattern) = profile.normalize(&token.content) {
                    token.content = pattern;
                }
                ensure!(
                    patterns.insert(&token.content),
                    "duplicate normalized added token {:?}",
                    token.content
                );
            }
        }
        Ok((AddedTokens::new(raw), AddedTokens::new(normalized)))
    }
}

impl Tokenizer {
    pub fn load(path: &str) -> Result<Self> {
        let data = fs::read(path).with_context(|| format!("reading {path}"))?;
        Self::parse(&data).with_context(|| format!("invalid tokenizer in {path}"))
    }

    fn parse(data: &[u8]) -> Result<Self> {
        let file: TokenizerFile = serde_json::from_slice(data)?;
        let profile = file.profile()?;
        file.model.validate()?;
        let split = Regex::new(match profile {
            Profile::Gpt2 => GPT2,
            Profile::Qwen => QWEN,
        })?;
        let vocab = &file.model.vocab;
        let mut alphabet = [None; 256 + 68];
        for (symbol, byte) in byte_alphabet() {
            alphabet[symbol as usize] = Some(byte);
        }
        let mut pieces = vec![Vec::new(); vocab.len()];
        let mut byte_ids = [None; 256];
        for (symbol, &id) in vocab {
            let piece = pieces
                .get_mut(id)
                .with_context(|| format!("non-contiguous vocabulary ID {id}"))?;
            ensure!(piece.is_empty(), "duplicate vocabulary ID {id}");
            ensure!(!symbol.is_empty(), "empty symbol at ID {id}");
            piece.reserve_exact(symbol.len());
            for ch in symbol.chars() {
                piece.push(
                    alphabet
                        .get(ch as usize)
                        .copied()
                        .flatten()
                        .with_context(|| {
                            format!("invalid ByteLevel character {ch:?} at ID {id}")
                        })?,
                );
            }
            if let [byte] = piece.as_slice() {
                byte_ids[usize::from(*byte)] = Some(id);
            }
        }

        let merges = file.model.merge_table()?;
        let (raw, normalized) = file.added_tokens(profile, &mut pieces, &alphabet)?;
        Ok(Self {
            split,
            profile,
            literal_specials: false,
            max_decode_bytes: 16 * 1024 * 1024,
            raw,
            normalized,
            byte_ids,
            merges,
            pieces,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    pub fn encode(&self, mut text: &str) -> Result<Vec<usize>> {
        let mut ids = Vec::new();
        ids.try_reserve(text.len().div_ceil(4))?;
        let mut chunk = Vec::new();
        while !text.is_empty() {
            let (plain, raw_id) = self.raw.take(&mut text, self.literal_specials);
            let normalized = self.profile.normalize(plain);
            let mut rest = normalized.as_ref();
            while !rest.is_empty() {
                let (piece, id) = self.normalized.take(&mut rest, self.literal_specials);
                self.encode_plain(piece, &mut chunk, &mut ids)?;
                if let Some(id) = id {
                    ids.push(id);
                }
            }
            if let Some(id) = raw_id {
                ids.push(id);
            }
        }
        Ok(ids)
    }

    fn encode_plain(
        &self,
        mut rest: &str,
        chunk: &mut Vec<usize>,
        ids: &mut Vec<usize>,
    ) -> Result<()> {
        let mut encode_chunk = |piece: &str| -> Result<()> {
            let byte_id = |byte: u8| {
                self.byte_ids[usize::from(byte)]
                    .with_context(|| format!("missing byte {byte} in vocabulary"))
            };
            match piece.as_bytes() {
                [byte] => {
                    ids.push(byte_id(*byte)?);
                    return Ok(());
                }
                [a, b] => {
                    let (a, b) = (byte_id(*a)?, byte_id(*b)?);
                    if let Some(rule) = self.merges.rules.get(self.merges.rank(a, b)) {
                        ids.push(rule.id);
                    } else {
                        ids.extend([a, b]);
                    }
                    return Ok(());
                }
                _ => {}
            }
            chunk.reserve(piece.len().max(8));
            for byte in piece.bytes() {
                chunk.push(byte_id(byte)?);
            }
            self.merges.apply(chunk);
            ids.append(chunk);
            Ok(())
        };
        while !rest.is_empty() {
            let end = self.profile.ascii_prefix(rest.as_bytes());
            if end == 0 {
                break;
            }
            encode_chunk(&rest[..end])?;
            rest = &rest[end..];
        }
        if !rest.is_empty() {
            for found in self.split.find_iter(rest) {
                encode_chunk(found?.as_str())?;
            }
        }
        Ok(())
    }

    pub fn decode(&self, ids: &[usize]) -> Result<String> {
        let mut bytes = Vec::new();
        let limit = self.max_decode_bytes;
        bytes.try_reserve(ids.len().saturating_mul(4).min(limit))?;
        for (index, &id) in ids.iter().enumerate() {
            let piece = self
                .pieces
                .get(id)
                .with_context(|| format!("unknown token ID {id} at index {index}"))?;
            ensure!(
                piece.len() <= limit - bytes.len(),
                "decoded text exceeds {limit} bytes"
            );
            bytes.try_reserve(piece.len())?;
            bytes.extend_from_slice(piece);
        }
        match String::from_utf8(bytes) {
            Ok(text) => Ok(text),
            Err(error) => {
                // Incomplete or invalid sequences can expand to three UTF-8 bytes each.
                let mut text = String::new();
                for chunk in error.as_bytes().utf8_chunks() {
                    let replacement = if chunk.invalid().is_empty() {
                        ""
                    } else {
                        "\u{fffd}"
                    };
                    let len = chunk.valid().len() + replacement.len();
                    ensure!(
                        len <= limit - text.len(),
                        "decoded text exceeds {limit} bytes"
                    );
                    text.try_reserve(len)?;
                    text.push_str(chunk.valid());
                    text.push_str(replacement);
                }
                Ok(text)
            }
        }
    }
}

impl Merges {
    #[inline]
    fn rank(&self, a: usize, b: usize) -> usize {
        if (a | b) < 256 && !self.low_ids.is_empty() {
            self.low_ids[a * 256 + b]
        } else {
            self.ranks.get(&(a, b)).copied().unwrap_or(NO_MERGE)
        }
    }

    fn apply(&self, ids: &mut Vec<usize>) {
        if ids.len() <= 1 {
            return;
        }
        if ids.len() > SHORT_LIMIT {
            self.merge_long(ids);
            return;
        }
        let mut ranks = [NO_MERGE; SHORT_LIMIT];
        for (i, pair) in ids.windows(2).enumerate() {
            ranks[i] = self.rank(pair[0], pair[1]);
        }
        while ids.len() > 1 {
            let mut best = 0;
            for i in 1..ids.len() - 1 {
                if ranks[i] < ranks[best] {
                    best = i;
                }
            }
            let Some(rule) = self.rules.get(ranks[best]) else {
                break;
            };
            ids[best] = rule.id;
            ids.remove(best + 1);
            ranks.copy_within(best + 1..ids.len(), best);
            if best > 0 {
                ranks[best - 1] = self.rank(ids[best - 1], rule.id);
            }
            if best + 1 < ids.len() {
                ranks[best] = self.rank(rule.id, ids[best + 1]);
            }
        }
    }

    fn merge_long(&self, ids: &mut Vec<usize>) {
        // A uniform run can merge in rounds unless a new pair outranks the current one.
        if ids.iter().all(|&id| id == ids[0]) {
            while ids.len() > 1 {
                let a = ids[0];
                let rank = self.rank(a, a);
                let Some(rule) = self.rules.get(rank) else {
                    return;
                };
                let b = rule.id;
                if self.rank(b, a) < rank || self.rank(b, b) < rank {
                    break;
                }
                let odd = ids.len() % 2 == 1;
                ids.truncate(ids.len() / 2);
                ids.fill(b);
                if odd {
                    ids.push(a);
                    break;
                }
            }
        }
        let n = ids.len();
        let mut prev: Vec<_> = std::iter::once(n).chain(0..n - 1).collect();
        let mut next: Vec<_> = (1..=n).collect();
        let mut queue = BinaryHeap::with_capacity(n);
        let enqueue = |queue: &mut BinaryHeap<_>, i, a, b| {
            let rank = self.rank(a, b);
            if rank != NO_MERGE {
                queue.push(Reverse((rank, i)));
            }
        };
        for (i, pair) in ids.windows(2).enumerate() {
            enqueue(&mut queue, i, pair[0], pair[1]);
        }
        while let Some(Reverse((rank, i))) = queue.pop() {
            let j = next[i];
            let rule = &self.rules[rank];
            // A neighboring merge may have consumed or changed this pair.
            if j == n || (ids[i], ids[j]) != rule.pair {
                continue;
            }
            ids[i] = rule.id;
            ids[j] = usize::MAX;
            let left = prev[i];
            let right = next[j];
            next[i] = right;
            if left < n {
                enqueue(&mut queue, left, ids[left], rule.id);
            }
            if right < n {
                prev[right] = i;
                enqueue(&mut queue, i, rule.id, ids[right]);
            }
        }
        ids.retain(|&id| id != usize::MAX);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const GPT: &[u8] = include_bytes!("../sample/tokenizer.json");
    const QW: &[u8] = include_bytes!("../sample/llama/tokenizer.json");

    fn parse(value: &Value) -> Result<Tokenizer> {
        Tokenizer::parse(&serde_json::to_vec(value)?)
    }

    fn added(id: usize, content: &str, normalized: bool, special: bool) -> Value {
        json!({
            "id": id, "content": content, "normalized": normalized, "special": special,
            "single_word": false, "lstrip": false, "rstrip": false
        })
    }

    #[test]
    fn raw_added_tokens_take_precedence_even_when_they_start_later() {
        for data in [GPT, QW] {
            let mut file: Value = serde_json::from_slice(data).unwrap();
            file["added_tokens"] = json!([
                added(11, "<|endoftext|>", false, true),
                added(12, "ha!", true, false),
                added(13, "a!", false, false),
                added(14, "ha.", true, false),
                added(15, "ah", false, false),
                added(16, "ah!", true, false)
            ]);
            let tok = parse(&file).unwrap();
            assert_eq!(tok.encode("ha!").unwrap(), [5, 13]);
            assert_eq!(tok.encode("ah!").unwrap(), [15, 3]);
            assert_eq!(tok.encode("ha.ha!ha.").unwrap(), [14, 5, 13, 14]);
        }
    }

    #[test]
    fn qwen_normalizes_only_unmatched_spans_and_keeps_original_decode_pieces() {
        let mut file: Value = serde_json::from_slice(QW).unwrap();
        file["added_tokens"] = json!([
            added(11, "e\u{301}!", true, false),
            added(12, "e\u{301}.", false, false)
        ]);
        let tok = parse(&file).unwrap();
        assert_eq!(tok.encode("é!e\u{301}.e\u{301}!").unwrap(), [11, 12, 11]);
        assert_eq!(tok.decode(&[11, 12]).unwrap(), "e\u{301}!e\u{301}.");
        file["added_tokens"][1] = added(12, "é!", true, false);
        assert!(
            parse(&file)
                .err()
                .unwrap()
                .to_string()
                .contains("duplicate normalized")
        );
    }

    #[test]
    fn bytelevel_decodes_each_added_piece_before_joining_utf8() {
        let mut file: Value = serde_json::from_slice(QW).unwrap();
        file["added_tokens"] = json!([
            added(2, "Ġha", false, false),
            added(11, "ĠxĊ", false, true),
            added(12, "Ġ🦀", false, false),
            added(13, "Ã", false, false),
            added(14, "©", false, false)
        ]);
        let tok = parse(&file).unwrap();
        assert_eq!(tok.decode(&[2, 11, 12, 13, 14]).unwrap(), " ha x\nĠ🦀é");
        assert_eq!(tok.decode(&[13]).unwrap(), "\u{fffd}");
    }

    #[test]
    fn literal_specials_still_recognizes_ordinary_added_tokens() {
        for data in [GPT, QW] {
            let mut file: Value = serde_json::from_slice(data).unwrap();
            let normalized = file["added_tokens"][0]["normalized"].as_bool().unwrap();
            file["added_tokens"] = json!([
                added(11, "<|endoftext|>", normalized, true),
                added(12, "ha!", normalized, true),
                added(13, "<think>", normalized, false)
            ]);
            let mut tok = parse(&file).unwrap();
            let text = "ha!<think>ha!";
            assert_eq!(tok.encode(text).unwrap(), [12, 13, 12]);
            tok.literal_specials = true;
            assert_eq!(tok.encode(text).unwrap(), [1, 3, 13, 1, 3]);
            assert_eq!(tok.decode(&[12, 13, 12]).unwrap(), text);
        }
    }

    #[test]
    fn decode_limit_counts_the_final_utf8_bytes_including_replacements() {
        let mut file: Value = serde_json::from_slice(QW).unwrap();
        file["added_tokens"] = json!([
            added(11, "Ã", false, false),
            added(12, "©", false, false),
            added(13, &"x".repeat(4096), false, false)
        ]);
        let mut tok = parse(&file).unwrap();
        tok.max_decode_bytes = 2;
        assert_eq!(tok.decode(&[]).unwrap(), "");
        assert_eq!(tok.decode(&[11, 12]).unwrap(), "é");
        assert!(tok.decode(&[11]).is_err());
        tok.max_decode_bytes = 4;
        assert_eq!(tok.decode(&[11, 3]).unwrap(), "\u{fffd}!");
        assert!(tok.decode(&[3, 11, 3]).is_err());
        tok.max_decode_bytes = 8192;
        assert_eq!(tok.decode(&[13, 13]).unwrap().len(), 8192);
        assert!(tok.decode(&[13, 13, 13]).is_err());
    }

    #[test]
    fn whitespace_digits_and_special_tokens_use_checkpoint_rules() {
        let text = "ha\n\nha  ha!11<|endoftext|>";
        for (file, expected) in [
            (GPT, [1, 7, 7, 1, 0, 2, 3, 10, 11]),
            (QW, [1, 8, 1, 0, 2, 3, 9, 9, 11]),
        ] {
            let tok = Tokenizer::parse(file).unwrap();
            assert_eq!(tok.encode(text).unwrap(), expected);
            assert_eq!(tok.decode(&expected).unwrap(), text);
            assert!(tok.encode("").unwrap().is_empty());
            assert_eq!(tok.decode(&[]).unwrap(), "");
        }
    }

    #[test]
    fn two_byte_chunks_merge_only_when_the_pair_is_ranked() {
        for data in [GPT, QW] {
            let tok = Tokenizer::parse(data).unwrap();
            assert_eq!(tok.encode("ha!ah").unwrap(), [1, 3, 6, 5]);
            assert!(
                tok.encode("hz")
                    .unwrap_err()
                    .to_string()
                    .contains("missing byte 122")
            );
        }
    }

    #[test]
    fn rank_wins_over_position_and_overlapping_pairs_merge_once() {
        let mut file: Value = serde_json::from_slice(GPT).unwrap();
        file["added_tokens"] = json!([]);
        file["model"] = json!({
            "vocab": {"a":0, "b":1, "ab":2, "ba":3, "aa":4},
            "merges": ["b a", "a b", "a a"]
        });
        let tok = parse(&file).unwrap();
        assert_eq!(tok.encode("ababab").unwrap(), [0, 3, 3, 1]);
        assert_eq!(tok.encode("aaaaa").unwrap(), [4, 4, 0]);
    }

    #[test]
    fn unicode_normalization_and_utf8_split_across_tokens() {
        for (data, expected, decoded) in [
            (GPT, vec![2, 3, 4, 5, 6, 7, 8, 12], "e\u{301}👋中"),
            (QW, vec![0, 1, 5, 6, 7, 8, 12], "é👋中"),
        ] {
            let mut file: Value = serde_json::from_slice(data).unwrap();
            file["added_tokens"] = json!([]);
            file["model"] = json!({
                "vocab": {"Ã":0, "©":1, "e":2, "Ì":3, "ģ":4, "ð":5, "Ł":6,
                          "ĳ":7, "ĭ":8, "ä":9, "¸":10, "Ń":11, "ä¸Ń":12, "ä¸":13},
                "merges": ["ä ¸", "ä¸ Ń"]
            });
            let tok = parse(&file).unwrap();
            assert_eq!(tok.encode("e\u{301}👋中").unwrap(), expected);
            assert_eq!(tok.decode(&expected).unwrap(), decoded);
            assert_eq!(tok.decode(&[5, 6, 7]).unwrap(), "\u{fffd}");
        }
    }

    #[test]
    fn added_tokens_match_leftmost_longest_before_bpe() {
        let mut file: Value = serde_json::from_slice(QW).unwrap();
        let tokens = file["added_tokens"].as_array_mut().unwrap();
        for (id, name) in [(12, "<t"), (13, "<think>")] {
            let mut token = tokens[0].clone();
            token["id"] = json!(id);
            token["content"] = json!(name);
            token["special"] = json!(false);
            tokens.push(token);
        }
        let tok = parse(&file).unwrap();
        assert_eq!(tok.encode("ha<think><t!").unwrap(), [1, 13, 12, 3]);
        assert_eq!(tok.decode(&[13, 12]).unwrap(), "<think><t");
    }

    #[test]
    fn duplicate_symbols_are_rejected_after_json_unescaping() {
        let input = br#"{"vocab":{"a":999,"\u0061":0},"merges":[]}"#;
        let err = serde_json::from_slice::<Bpe>(input).err().unwrap();
        assert!(err.to_string().contains("duplicate vocabulary symbol"));
    }

    #[test]
    fn newly_created_pairs_compete_before_the_next_merge() {
        let mut file: Value = serde_json::from_slice(GPT).unwrap();
        file["added_tokens"] = json!([]);
        file["model"] = json!({
            "vocab": {"a":0, "aa":1, "aaa":2},
            "merges": ["aa a", "a a"]
        });
        let tok = parse(&file).unwrap();
        assert_eq!(tok.encode("aaaa").unwrap(), [2, 0]);
        let mut expected = vec![2; 100];
        expected.push(1);
        assert_eq!(tok.encode(&"a".repeat(302)).unwrap(), expected);
    }

    #[test]
    fn both_merge_paths_match_one_pair_at_a_time() {
        let mut file: Value = serde_json::from_slice(GPT).unwrap();
        file["added_tokens"] = json!([]);
        file["model"] = json!({
            "vocab": {"a":0,"b":1,"aa":2,"bb":3,"ab":4,"ba":5,"aab":6,"baa":7,"aaaa":8,"bba":9},
            "merges": ["aa b","b aa","b b","a a","aa aa","bb a","b a","a b"]
        });
        let tok = parse(&file).unwrap();
        let mut seed = 12_u32;
        for n in (1..=SHORT_LIMIT * 3).chain([511, 512, 513]) {
            let random: Vec<_> = (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 31) as usize
                })
                .collect();
            for mut ids in [vec![0; n], vec![1; n], random] {
                let mut slow = ids.clone();
                while let Some((i, rule)) = tok.merges.rules.iter().find_map(|rule| {
                    slow.windows(2)
                        .position(|w| (w[0], w[1]) == rule.pair)
                        .map(|i| (i, rule))
                }) {
                    slow[i] = rule.id;
                    slow.remove(i + 1);
                }
                tok.merges.apply(&mut ids);
                assert_eq!(ids, slow, "length {n}");
            }
        }
    }

    #[test]
    fn qwen_normalization_matches_tokenizers_0_22_2() {
        let mut file: Value = serde_json::from_slice(QW).unwrap();
        file["added_tokens"] = json!([]);
        file["model"] = json!({"vocab":byte_alphabet(), "merges":[]});
        let tok = parse(&file).unwrap();
        for (text, expected) in [
            ("e\u{301}", "é"),
            ("\u{105d2}\u{307}", "\u{105d2}\u{307}"),
            ("\u{11384}\u{113bb}", "\u{11384}\u{113bb}"),
            ("\u{1100}\u{1161}", "가"),
        ] {
            let ids = tok.encode(text).unwrap();
            assert_eq!(ids, expected.bytes().map(usize::from).collect::<Vec<_>>());
            assert_eq!(tok.decode(&ids).unwrap(), expected);
        }
    }

    #[test]
    fn fast_splits_match_the_checkpoint_patterns() {
        for data in [GPT, QW] {
            let tok = Tokenizer::parse(data).unwrap();
            for prefix in ["", " ", "we", "You ", "2", "42 ", "β", "you've"] {
                for middle in [
                    "", "hello", "'S", "'ll", "'VE", "'re", "42", "  ", " a", "\n",
                ] {
                    for tail in ["", "rs", "9", "!", "é", "٤", "\t", " "] {
                        let input = format!("{prefix}{middle}{tail}");
                        let mut rest = input.as_str();
                        while !rest.is_empty() {
                            let n = tok.profile.ascii_prefix(rest.as_bytes());
                            if n == 0 {
                                break;
                            }
                            let found = tok.split.find(rest).unwrap().unwrap();
                            assert_eq!(&rest[..n], found.as_str(), "{rest:?}");
                            rest = &rest[n..];
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn ascii_prefix_keeps_word_boundaries() {
        for data in [GPT, QW] {
            let mut file: Value = serde_json::from_slice(data).unwrap();
            file["added_tokens"] = json!([]);
            let mut vocab = json!(byte_alphabet());
            for (i, key) in ["aÃ", "aĠ", "a'", "a1", "Ġa", "ĠĠ"].iter().enumerate() {
                vocab[key] = json!(256 + i);
            }
            file["model"] = json!({"vocab":vocab,"merges":["a Ã","a Ġ","a '","a 1","Ġ a","Ġ Ġ"]});
            let tok = parse(&file).unwrap();
            for text in [
                "a a a", "a  a", " a aé", "a's", "a1", "a \n", "a 🦀", "a\t a",
            ] {
                let mut expected = Vec::new();
                for piece in tok.split.find_iter(text) {
                    let mut ids = piece.unwrap().as_str().bytes().map(usize::from).collect();
                    tok.merges.apply(&mut ids);
                    expected.append(&mut ids);
                }
                assert_eq!(tok.encode(text).unwrap(), expected, "{text:?}");
            }
        }
    }

    #[test]
    fn rejects_invalid_tables_and_unsupported_processing() {
        for (path, value) in [
            ("/model/type", json!("Unigram")),
            ("/model/vocab/ha", json!(5)),
            ("/model/vocab/ha", json!(usize::MAX)),
            ("/model/merges/0", json!("h !")),
            ("/model/merges/1", json!("h a")),
            ("/model/merges/1", json!("broken")),
            ("/model/merges/1", json!(["h", "a", "a"])),
            ("/model/merges/1", json!(["a"])),
            ("/added_tokens/0/content", json!("")),
            ("/added_tokens/0/id", json!(7)),
            ("/added_tokens/0/lstrip", json!(true)),
            ("/pre_tokenizer/add_prefix_space", json!(true)),
            ("/decoder/type", json!("WordPiece")),
        ] {
            let mut file: Value = serde_json::from_slice(GPT).unwrap();
            file["model"]["type"] = json!("BPE");
            *file.pointer_mut(path).unwrap() = value;
            assert!(parse(&file).is_err(), "{path}");
        }
        let mut file: Value = serde_json::from_slice(QW).unwrap();
        file["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = json!(".*");
        assert!(parse(&file).is_err());
    }
}
