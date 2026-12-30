use anyhow::Result;
use serde_json::{Value, json};

use super::{
    Tokenizer,
    bpe::SHORT_LIMIT,
    loader::{Bpe, byte_alphabet},
};

const GPT: &[u8] = include_bytes!("../../sample/tokenizer.json");
const QW: &[u8] = include_bytes!("../../sample/llama/tokenizer.json");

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
fn new_added_tokens_must_follow_id_order() {
    let mut file: Value = serde_json::from_slice(GPT).unwrap();
    file["added_tokens"] = json!([
        added(12, "<one>", false, true),
        added(5, "h", false, false),
        added(13, "<two>", false, true)
    ]);
    let tok = parse(&file).unwrap();
    assert_eq!(tok.encode("<one><two>", false).unwrap(), [12, 13]);
    file["added_tokens"].as_array_mut().unwrap().swap(0, 2);
    assert!(parse(&file).is_err());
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
        assert_eq!(tok.encode("ha!", false).unwrap(), [5, 13]);
        assert_eq!(tok.encode("ah!", false).unwrap(), [15, 3]);
        assert_eq!(tok.encode("ha.ha!ha.", false).unwrap(), [14, 5, 13, 14]);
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
    assert_eq!(
        tok.encode("é!e\u{301}.e\u{301}!", false).unwrap(),
        [11, 12, 11]
    );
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
        let tok = parse(&file).unwrap();
        let text = "ha!<think>ha!";
        assert_eq!(tok.encode(text, false).unwrap(), [12, 13, 12]);
        assert_eq!(tok.encode(text, true).unwrap(), [1, 3, 13, 1, 3]);
        assert_eq!(tok.decode(&[12, 13, 12]).unwrap(), text);
    }
}

#[test]
fn literal_specials_skip_overlapping_matches_without_splitting_plain_text() {
    for (data, normalized) in [(GPT, true), (QW, false)] {
        let mut file: Value = serde_json::from_slice(data).unwrap();
        file["added_tokens"] = json!([
            added(5, "h", normalized, false),
            added(11, "<|endoftext|>", normalized, true),
            added(12, "ha!", normalized, true),
            added(13, "a!", normalized, false)
        ]);
        let tok = parse(&file).unwrap();
        assert_eq!(tok.encode(" ha!a!", false).unwrap(), [0, 12, 13]);
        assert_eq!(tok.encode("ha!", true).unwrap(), [1, 3]);
        assert_eq!(tok.encode("ha!ha!", true).unwrap(), [1, 3, 1, 3]);
        assert_eq!(tok.encode(" ha!a!", true).unwrap(), [2, 3, 13]);
    }
}

#[test]
fn shared_prefix_skips_false_starts_and_overlaps_but_keeps_adjacent_tokens() {
    let mut file: Value = serde_json::from_slice(QW).unwrap();
    file["added_tokens"] = json!([
        added(11, "<<ha>", false, true),
        added(12, "<ha>", false, false)
    ]);
    let tok = parse(&file).unwrap();
    let mut text = "<é <<ha><ha><";
    assert_eq!(tok.raw.take(&mut text, true), ("<é <<ha>", Some(12)));
    assert_eq!(tok.raw.take(&mut text, true), ("<", None));
    assert!(text.is_empty());
}

#[test]
fn literal_raw_specials_still_go_through_normalized_matching() {
    let mut file: Value = serde_json::from_slice(QW).unwrap();
    file["added_tokens"] = json!([added(11, "ha!", false, true), added(12, "a!", true, false)]);
    let tok = parse(&file).unwrap();
    assert_eq!(tok.encode("ha!", false).unwrap(), [11]);
    assert_eq!(tok.encode("ha!", true).unwrap(), [5, 12]);
}

#[test]
fn generated_text_counts_split_characters_and_invalid_bytes() {
    let mut decoder = super::TextDecoder::new(5);
    decoder.push(&[0xc3], 1).unwrap();
    decoder.push(&[0xa9, 0xff], 0).unwrap();
    assert_eq!(decoder.finish().unwrap(), "é\u{fffd}");
    let mut decoder = super::TextDecoder::new(3);
    assert!(decoder.push(&[0xff], 1).is_err());
    let mut decoder = super::TextDecoder::new(2);
    decoder.push(&[0xc3], 0).unwrap();
    assert!(decoder.finish().is_err());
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
        assert_eq!(tok.encode(text, false).unwrap(), expected);
        assert_eq!(tok.decode(&expected).unwrap(), text);
        assert!(tok.encode("", false).unwrap().is_empty());
        assert_eq!(tok.decode(&[]).unwrap(), "");
    }
}

#[test]
fn two_byte_chunks_merge_only_when_the_pair_is_ranked() {
    for data in [GPT, QW] {
        let tok = Tokenizer::parse(data).unwrap();
        assert_eq!(tok.encode("ha!ah", false).unwrap(), [1, 3, 6, 5]);
        assert!(
            tok.encode("hz", false)
                .unwrap_err()
                .to_string()
                .contains("missing byte 122")
        );
    }
}

#[test]
fn merges_cross_the_direct_lookup_boundary_on_either_side() {
    let mut file: Value = serde_json::from_slice(GPT).unwrap();
    let mut vocab = json!(byte_alphabet());
    // Swap the IDs for h and byte 255 so the first merge uses the last direct row.
    vocab["ÿ"] = vocab["h"].clone();
    vocab["h"] = json!(255);
    for (id, symbol) in [(256, "ha"), (257, "hah"), (258, "aha"), (259, "haha")] {
        vocab[symbol] = json!(id);
    }
    file["added_tokens"] = json!([]);
    file["model"] = json!({"vocab": vocab, "merges": ["h a", "ha h", "a ha", "ha ha"]});
    let tok = parse(&file).unwrap();
    assert_eq!(tok.encode("h", false).unwrap(), [255]);
    assert_eq!(tok.encode("ha", false).unwrap(), [256]);
    assert_eq!(tok.encode("hah", false).unwrap(), [257]);
    assert_eq!(tok.encode("aha", false).unwrap(), [258]);
    assert_eq!(tok.encode("haha", false).unwrap(), [259]);
    assert_eq!(tok.encode(&"hah".repeat(12), false).unwrap(), [257; 12]);
    assert_eq!(tok.encode(&"ha".repeat(18), false).unwrap(), [259; 9]);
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
    assert_eq!(tok.encode("ababab", false).unwrap(), [0, 3, 3, 1]);
    assert_eq!(tok.encode("aaaaa", false).unwrap(), [4, 4, 0]);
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
        assert_eq!(tok.encode("e\u{301}👋中", false).unwrap(), expected);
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
    assert_eq!(tok.encode("ha<think><t!", false).unwrap(), [1, 13, 12, 3]);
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
    assert_eq!(tok.encode("aaaa", false).unwrap(), [2, 0]);
    let mut expected = vec![2; 100];
    expected.push(1);
    assert_eq!(tok.encode(&"a".repeat(302), false).unwrap(), expected);
}

#[test]
fn consecutive_chunks_keep_short_and_long_merge_results_separate() {
    let text = [
        "ha".repeat(16),
        "a".repeat(33),
        "ha".repeat(17),
        "ha".repeat(2),
    ]
    .join("\n");
    let expected = [
        vec![1; 16],
        vec![7],
        vec![6; 33],
        vec![7],
        vec![1; 17],
        vec![7],
        vec![1; 2],
    ]
    .concat();
    for data in [GPT, QW] {
        let tok = Tokenizer::parse(data).unwrap();
        assert_eq!(tok.encode(&text, false).unwrap(), expected);
        assert_eq!(tok.decode(&expected).unwrap(), text);
        assert!(
            tok.encode(&"z".repeat(33), false)
                .unwrap_err()
                .to_string()
                .contains("missing byte 122")
        );
    }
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
    // Read the reference ranks from the fixture, independently of the optimized table.
    let model = &file["model"];
    let id = |symbol: &str| model["vocab"][symbol].as_u64().unwrap() as usize;
    let rules: Vec<_> = model["merges"]
        .as_array()
        .unwrap()
        .iter()
        .map(|line| {
            let (a, b) = line.as_str().unwrap().split_once(' ').unwrap();
            ([id(a), id(b)], id(&format!("{a}{b}")))
        })
        .collect();
    let mut seed = 12_u32;
    for n in (1..=SHORT_LIMIT * 3).chain([511, 512, 513]) {
        let random: Vec<_> = (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 31) as usize
            })
            .collect();
        for mut slow in [vec![0; n], vec![1; n], random] {
            let text: String = slow
                .iter()
                .map(|&id| if id == 0 { 'a' } else { 'b' })
                .collect();
            while let Some((i, merged)) = rules.iter().find_map(|&(pair, merged)| {
                slow.windows(2).position(|w| w == pair).map(|i| (i, merged))
            }) {
                slow[i] = merged;
                slow.remove(i + 1);
            }
            assert_eq!(
                tok.encode(&text, false).unwrap(),
                slow,
                "encoding length {n}"
            );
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
        let ids = tok.encode(text, false).unwrap();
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
            let mut chunk = Vec::new();
            for piece in tok.split.find_iter(text) {
                tok.encode_chunk(piece.unwrap().as_str(), &mut chunk, &mut expected)
                    .unwrap();
            }
            assert_eq!(tok.encode(text, false).unwrap(), expected, "{text:?}");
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
