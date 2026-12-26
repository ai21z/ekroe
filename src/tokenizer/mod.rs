mod bpe;
mod loader;
#[cfg(test)]
mod tests;

use std::borrow::Cow;
use std::cmp::Reverse;
use std::fs;

use anyhow::{Context, Result, ensure};
use fancy_regex::Regex;
use unicode_normalization_alignments::{IsNormalized, UnicodeNormalization, is_nfc_quick};

use bpe::Merges;
use loader::AddedToken;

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

struct AddedTokens {
    tokens: Vec<AddedToken>,
    prefix: Option<u8>,
    initials: [bool; 256],
    all_special: bool,
}

impl AddedTokens {
    fn new(mut tokens: Vec<AddedToken>) -> Self {
        tokens.sort_by_key(|token| Reverse(token.content.len()));
        // GPT-2 and Qwen markers share '<'. In that case filter on the next byte.
        let prefix = tokens
            .last()
            .filter(|t| t.content.len() > 1)
            .map(|t| t.content.as_bytes()[0])
            .filter(|&b| tokens.iter().all(|t| t.content.as_bytes()[0] == b));
        let offset = usize::from(prefix.is_some());
        let mut initials = [false; 256];
        for token in &tokens {
            initials[token.content.as_bytes()[offset] as usize] = true;
        }
        let all_special = tokens.iter().all(|t| t.special);
        Self {
            tokens,
            prefix,
            initials,
            all_special,
        }
    }

    // Consume the plain prefix and the first matching token, longest first at a tie.
    #[inline]
    fn take<'a>(&self, text: &mut &'a str, literal_specials: bool) -> (&'a str, Option<usize>) {
        let input = std::mem::take(text);
        if let Some((i, token)) = self.find(input.as_bytes(), literal_specials) {
            *text = &input[i + token.content.len()..];
            return (&input[..i], Some(token.id));
        }
        (input, None)
    }

    fn find(&self, input: &[u8], literal_specials: bool) -> Option<(usize, &AddedToken)> {
        let shortest = self.tokens.last()?.content.len();
        let last = input.len().checked_sub(shortest)?;
        if (literal_specials && self.all_special)
            || self.prefix.is_some_and(|b| !input[..=last].contains(&b))
        {
            return None;
        }
        let offset = usize::from(self.prefix.is_some());
        let mut i = 0;
        while i <= last {
            let byte = input[i + offset];
            if self.prefix.is_none_or(|b| input[i] == b)
                && self.initials[byte as usize]
                && let Some(token) = self.tokens.iter().find(|t| {
                    let marker = t.content.as_bytes();
                    marker[offset] == byte && input[i..].starts_with(marker)
                })
            {
                if literal_specials && token.special {
                    // Keep the marker in the plain text, but skip overlaps in this pass.
                    i += token.content.len();
                    continue;
                }
                return Some((i, token));
            }
            i += 1;
        }
        None
    }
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

impl Tokenizer {
    pub fn load(path: &str) -> Result<Self> {
        let data = fs::read(path).with_context(|| format!("reading {path}"))?;
        Self::parse(&data).with_context(|| format!("invalid tokenizer in {path}"))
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
        while !rest.is_empty() {
            let end = self.profile.ascii_prefix(rest.as_bytes());
            if end == 0 {
                break;
            }
            self.encode_chunk(&rest[..end], chunk, ids)?;
            rest = &rest[end..];
        }
        if !rest.is_empty() {
            for found in self.split.find_iter(rest) {
                self.encode_chunk(found?.as_str(), chunk, ids)?;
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
