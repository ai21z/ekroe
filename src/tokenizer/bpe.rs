use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use anyhow::{Context, Result, ensure};

use super::Tokenizer;

impl Tokenizer {
    #[inline]
    pub(super) fn encode_chunk(
        &self,
        piece: &str,
        chunk: &mut Vec<usize>,
        ids: &mut Vec<usize>,
    ) -> Result<()> {
        let byte_id = |byte: u8| {
            self.byte_ids[usize::from(byte)]
                .with_context(|| format!("missing byte {byte} in vocabulary"))
        };
        match piece.as_bytes() {
            [byte] => ids.push(byte_id(*byte)?),
            [a, b] => {
                let (a, b) = (byte_id(*a)?, byte_id(*b)?);
                if let Some(rule) = self.merges.rules.get(self.merges.rank(a, b)) {
                    ids.push(rule.id);
                } else {
                    ids.extend([a, b]);
                }
            }
            bytes if bytes.len() <= SHORT_LIMIT => {
                let mut short = [0; SHORT_LIMIT];
                let short = &mut short[..bytes.len()];
                for (id, &byte) in short.iter_mut().zip(bytes) {
                    *id = byte_id(byte)?;
                }
                ids.extend_from_slice(self.merges.merge_short(short));
            }
            bytes => {
                if bytes.iter().all(|&b| b == bytes[0]) {
                    chunk.resize(bytes.len(), byte_id(bytes[0])?);
                    self.merges.merge_run(chunk);
                } else {
                    chunk.reserve(bytes.len());
                    for &byte in bytes {
                        chunk.push(byte_id(byte)?);
                    }
                    self.merges.merge_long(chunk);
                }
                ids.append(chunk);
            }
        }
        Ok(())
    }
}

struct Merge {
    pair: (usize, usize),
    id: usize,
}

const NO_MERGE: usize = usize::MAX;
pub(super) const SHORT_LIMIT: usize = 32;

pub(super) struct Merges {
    rules: Vec<Merge>,
    ranks: HashMap<(usize, usize), usize>,
    low_ids: Vec<usize>,
}

impl Merges {
    pub(super) fn new(vocab_size: usize, rule_count: usize) -> Self {
        let rules = Vec::with_capacity(rule_count);
        let ranks = HashMap::with_capacity(rule_count);
        // The standard GPT-2 and Qwen vocabularies put all single bytes first.
        let low_ids = if vocab_size >= 256 {
            vec![NO_MERGE; 256 * 256]
        } else {
            Vec::new()
        };
        Self {
            rules,
            ranks,
            low_ids,
        }
    }

    pub(super) fn push(&mut self, pair: (usize, usize), id: usize) -> Result<()> {
        let rank = self.rules.len();
        if !self.low_ids.is_empty() && pair.0 < 256 && pair.1 < 256 {
            let slot = &mut self.low_ids[pair.0 * 256 + pair.1];
            ensure!(*slot == NO_MERGE, "duplicate merge {rank}");
            *slot = rank;
        } else {
            ensure!(
                self.ranks.insert(pair, rank).is_none(),
                "duplicate merge {rank}"
            );
        }
        self.rules.push(Merge { pair, id });
        Ok(())
    }

    #[inline]
    fn rank(&self, a: usize, b: usize) -> usize {
        if (a | b) < 256 && !self.low_ids.is_empty() {
            self.low_ids[a * 256 + b]
        } else {
            self.ranks.get(&(a, b)).copied().unwrap_or(NO_MERGE)
        }
    }

    fn merge_short<'a>(&self, mut ids: &'a mut [usize]) -> &'a [usize] {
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
            ids.copy_within(best + 2.., best + 1);
            let len = ids.len() - 1;
            ids = &mut ids[..len];
            ranks.copy_within(best + 1..ids.len(), best);
            if best > 0 {
                ranks[best - 1] = self.rank(ids[best - 1], rule.id);
            }
            if best + 1 < ids.len() {
                ranks[best] = self.rank(rule.id, ids[best + 1]);
            }
        }
        ids
    }

    fn merge_run(&self, ids: &mut Vec<usize>) {
        // A uniform run can merge in rounds unless a new pair outranks the current one.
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
        if ids.len() > 1 {
            self.merge_long(ids);
        }
    }

    fn merge_long(&self, ids: &mut Vec<usize>) {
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
