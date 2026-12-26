use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fmt;

use anyhow::{Context, Result, bail, ensure};
use fancy_regex::Regex;
use serde::de::{self, MapAccess, SeqAccess, Visitor, value::SeqAccessDeserializer};
use serde::{Deserialize, Deserializer};
use serde_json::Value;

use super::{AddedTokens, Profile, Tokenizer, bpe::Merges};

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
pub(super) struct Bpe {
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
pub(super) struct AddedToken {
    pub(super) id: usize,
    pub(super) content: String,
    single_word: bool,
    lstrip: bool,
    rstrip: bool,
    normalized: bool,
    #[serde(default)]
    pub(super) special: bool,
}

// ByteLevel represents each byte with a printable character in the vocabulary.
pub(super) fn byte_alphabet() -> HashMap<char, u8> {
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
        let mut table = Merges::new(self.vocab.len(), self.merges.len());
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
            table.push(key, lookup(&joined)?)?;
        }
        Ok(table)
    }
}

impl Tokenizer {
    pub(super) fn parse(data: &[u8]) -> Result<Self> {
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
}
