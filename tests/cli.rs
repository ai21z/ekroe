use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

const SAMPLE_LOGITS: [f32; 12] = [
    -0.004482819,
    0.07773431,
    -0.019233413,
    0.07343622,
    0.0706746,
    -0.006751338,
    -0.035331942,
    0.04374883,
    -0.11800191,
    -0.14339525,
    0.018103,
    0.033231378,
];

const LLAMA_SAMPLE_LOGITS: [f32; 12] = [
    -2.4824624,
    -3.378154,
    0.14083329,
    -0.084011175,
    -0.4033228,
    -2.804176,
    -1.4524046,
    -0.9104563,
    -0.48396945,
    -1.5194889,
    -2.5378606,
    -1.5331166,
];

fn sample(name: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("sample")
        .join(name)
        .to_str()
        .expect("sample path is UTF-8")
        .to_string()
}

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ekroe"))
        .args(args)
        .output()
        .expect("running the engine binary")
}

fn run_with_stdin(args: &[&str], input: &str) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_ekroe"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawning the engine binary");
    child
        .stdin
        .take()
        .expect("stdin pipe")
        .write_all(input.as_bytes())
        .expect("writing stdin");
    child.wait_with_output().expect("waiting for the engine")
}

fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).trim().to_string()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).trim().to_string()
}

fn temp_file(name: &str, contents: &str) -> String {
    let path: PathBuf =
        std::env::temp_dir().join(format!("ekroe-cli-{}-{name}.json", std::process::id()));
    fs::write(&path, contents).expect("writing temp file");
    path.to_str().expect("temp path is UTF-8").to_string()
}

fn run_requests(dir: &str, input: &str) -> Vec<serde_json::Value> {
    let out = run_with_stdin(&["run", dir], input);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(out.stderr.is_empty());
    assert!(out.stdout.ends_with(b"\n"));
    let replies: Vec<_> = std::str::from_utf8(&out.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(replies.len(), input.lines().count());
    replies
}

#[test]
fn run_keeps_sampling_and_special_tokens_local_to_each_request() {
    let input = r#"{"prompt":"ha ha!","count":1,"temperature":1,"randoms":[0.9]}
{"ids":[1,2,3],"count":4}
{"prompt":"ha ha!","count":1,"temperature":1,"top_p":0.1,"randoms":[0.9]}
{"prompt":"<|endoftext|>","count":1,"literal_specials":true}
{"prompt":"<|endoftext|>","count":1}
{"prompt":"ha ha!","count":4}"#;
    let replies = run_requests(&sample("llama"), input);
    assert_eq!(replies[0]["text"], "<|endoftext|>");
    assert_eq!(replies[1]["ids"], serde_json::json!([2, 4, 4, 4]));
    assert_eq!(replies[2]["text"], " ha");
    assert!(replies[3]["error"].is_string());
    assert_eq!(replies[4]["text"], ".");
    assert_eq!(replies[5]["text"], " ha...");
}

#[test]
fn run_rejects_bad_requests_without_consuming_the_next_line() {
    let invalid = [
        "{",
        r#"{"prompt":"ha","ids":[1],"count":1}"#,
        r#"{"prompt":null,"ids":[1],"count":1}"#,
        r#"{"prompt":"ha","ids":null,"count":1}"#,
        r#"{"ids":[12],"count":1}"#,
        r#"{"ids":[1],"count":1,"count":2}"#,
        r#"{"ids":[1],"count":1,"temprature":1}"#,
        r#"{"ids":[1],"count":1,"temperature":1}"#,
        r#"{"ids":[1],"count":1,"temperature":1,"randoms":[1]}"#,
        r#"{"ids":[1],"count":1,"randoms":[0.5]}"#,
    ];
    let input = invalid.join("\r\n") + "\r\n{\"prompt\":\"ha ha!\",\"count\":4}\r\n";
    let replies = run_requests(&sample(""), &input);
    for (request, reply) in invalid.iter().zip(&replies) {
        assert!(reply["error"].is_string(), "{request}: {reply}");
    }
    assert_eq!(replies[invalid.len()]["text"], "hahaha.");
}

#[test]
fn run_excludes_line_endings_from_the_request_limit() {
    let request = r#"{"prompt":"ha ha!","count":4}"#;
    let limit = 16 * 1024 * 1024;
    let oversized = request.to_owned() + &" ".repeat(limit + 1 - request.len());
    let at_limit = &oversized[..limit];
    for ending in ["\n", "\r\n"] {
        let input = format!("{at_limit}{ending}{oversized}{ending}{request}");
        let replies = run_requests(&sample(""), &input);
        assert_eq!(replies[0]["text"], "hahaha.");
        assert!(replies[1]["error"].is_string());
        assert_eq!(replies[2]["text"], "hahaha.");
    }
}

#[test]
fn run_accepts_ids_without_a_tokenizer() {
    let dir = std::env::temp_dir().join(format!("ekroe-run-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    for file in ["config.json", "model.safetensors"] {
        fs::copy(sample(file), dir.join(file)).unwrap();
    }
    let replies = run_requests(
        dir.to_str().unwrap(),
        r#"{"prompt":"ha","count":1}
{"ids":[1,2,3],"count":4}"#,
    );
    fs::remove_dir_all(dir).unwrap();
    assert!(
        replies[0]["error"]
            .as_str()
            .unwrap()
            .contains("tokenizer.json")
    );
    assert_eq!(replies[1]["ids"], serde_json::json!([1, 1, 1, 4]));
}

#[test]
fn text_commands_match_sample_ids_and_return_only_the_continuation() {
    for (dir, completion) in [("", "hahaha."), ("llama/", " ha...")] {
        let path = |name| sample(&format!("{dir}{name}"));
        let tokenizer = path("tokenizer.json");
        let encoded = run(&["encode", &tokenizer, "ha ha!"]);
        assert!(encoded.status.success(), "{}", stderr(&encoded));
        assert_eq!(stdout(&encoded), "[1,2,3]");
        let decoded = run(&["decode", &tokenizer, &path("ids.json")]);
        assert!(decoded.status.success(), "{}", stderr(&decoded));
        assert_eq!(stdout(&decoded), r#""ha ha!""#);
        let generated = run(&[
            "generate-text",
            &sample(dir),
            "ha ha!",
            &path("tokens.json"),
        ]);
        assert!(generated.status.success(), "{}", stderr(&generated));
        assert_eq!(
            serde_json::from_slice::<String>(&generated.stdout).unwrap(),
            completion
        );
    }
}

#[test]
fn text_commands_can_treat_special_markers_as_ordinary_text() {
    let dir = std::env::temp_dir().join(format!("ekroe-literal-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    for file in ["config.json", "model.safetensors"] {
        fs::copy(sample(file), dir.join(file)).unwrap();
    }
    let mut tokenizer: serde_json::Value =
        serde_json::from_slice(include_bytes!("../sample/tokenizer.json")).unwrap();
    tokenizer["added_tokens"][0]["content"] = serde_json::json!("ha ha!");
    tokenizer["model"]["vocab"]
        .as_object_mut()
        .unwrap()
        .remove("<|endoftext|>");
    let path = dir.join("tokenizer.json");
    fs::write(&path, tokenizer.to_string()).unwrap();
    let path = path.to_str().unwrap();
    let default = run(&["encode", path, "ha ha!"]);
    let literal = run(&["encode", path, "ha ha!", "--literal-specials"]);
    let generated = run(&[
        "generate-text",
        dir.to_str().unwrap(),
        "ha ha!",
        &sample("tokens.json"),
        "--literal-specials",
    ]);
    let invalid = run(&["encode", path, "ha ha!", "--unknown"]);
    fs::remove_dir_all(dir).unwrap();
    assert_eq!(stdout(&default), "[11]", "{}", stderr(&default));
    assert_eq!(stdout(&literal), "[1,2,3]", "{}", stderr(&literal));
    assert_eq!(stdout(&generated), r#""hahaha.""#, "{}", stderr(&generated));
    assert!(!invalid.status.success());
}

#[test]
fn decode_limit_applies_to_both_text_outputs_before_json_escaping() {
    let run_limited = |args: &[&str], limit: &str| {
        Command::new(env!("CARGO_BIN_EXE_ekroe"))
            .args(args)
            .env("EKROE_MAX_DECODE_BYTES", limit)
            .output()
            .unwrap()
    };
    let ids = temp_file("newline-ids", "[7,7]");
    let args = ["decode", &sample("tokenizer.json"), &ids];
    let exact = run_limited(&args, "2");
    assert_eq!(stdout(&exact), r#""\n\n""#, "{}", stderr(&exact));
    let sampled = temp_file("over-budget", r#"{"count":2,"temperature":1}"#);
    for output in [
        run_limited(&args, "1"),
        run_limited(&["generate-text", &sample(""), "ha!", &sampled], "1"),
        run_limited(
            &[
                "generate-text",
                &sample(""),
                "ha ha!",
                &sample("tokens.json"),
            ],
            "6",
        ),
    ] {
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
        assert!(
            stderr(&output).contains("decoded text exceeds"),
            "{}",
            stderr(&output)
        );
    }
    for limit in ["", "0", "-1", "huge", "18446744073709551616"] {
        let output = run_limited(&args, limit);
        assert!(!output.status.success());
        assert!(stderr(&output).contains("EKROE_MAX_DECODE_BYTES"));
    }
    fs::remove_file(sampled).unwrap();
    fs::remove_file(ids).unwrap();
}

#[test]
fn text_sampling_preserves_special_tokens_and_uses_stdin() {
    let tokens = temp_file("sample-text", r#"{"count": 1, "temperature": 1.0}"#);
    let args = ["generate-text", &sample("llama"), "ha ha!", &tokens];
    for (random, expected) in [("0.0", " ha"), ("0.9", "<|endoftext|>")] {
        let output = run_with_stdin(&args, &format!("{random}\n"));
        assert!(output.status.success(), "{}", stderr(&output));
        assert_eq!(
            serde_json::from_slice::<String>(&output.stdout).unwrap(),
            expected
        );
    }
}

#[test]
fn text_sampling_excludes_padded_rows_but_id_sampling_keeps_them() {
    let dir = std::env::temp_dir().join(format!("ekroe-padded-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    for file in ["config.json", "model.safetensors"] {
        fs::copy(sample(&format!("llama/{file}")), dir.join(file)).unwrap();
    }
    let mut tokenizer: serde_json::Value =
        serde_json::from_slice(include_bytes!("../sample/llama/tokenizer.json")).unwrap();
    tokenizer["added_tokens"] = serde_json::json!([]);
    fs::write(dir.join("tokenizer.json"), tokenizer.to_string()).unwrap();

    let tokens = temp_file("padded", r#"{"count": 1, "temperature": 1.0}"#);
    let raw = run_with_stdin(
        &[
            "generate",
            &sample("llama/model.safetensors"),
            &sample("llama/config.json"),
            &sample("llama/ids.json"),
            &tokens,
        ],
        "0.9\n",
    );
    let text = run_with_stdin(
        &["generate-text", dir.to_str().unwrap(), "ha ha!", &tokens],
        "0.9\n",
    );
    fs::remove_dir_all(dir).unwrap();
    assert_eq!(stdout(&raw), "[11]", "{}", stderr(&raw));
    assert_eq!(stdout(&text), r#""1""#, "{}", stderr(&text));
}

#[test]
fn text_commands_reject_bad_inputs() {
    let ids = temp_file("unknown-token", "[1,12]");
    let output = run(&["decode", &sample("tokenizer.json"), &ids]);
    assert!(!output.status.success());
    assert!(stderr(&output).contains("unknown token ID 12 at index 1"));
    for (text, error) in [
        ("", "at least one token"),
        ("z", "missing byte"),
        ("!!!!!!!!!!!!!!!!", "positions"),
    ] {
        let output = run(&["generate-text", &sample(""), text, &sample("tokens.json")]);
        assert!(!output.status.success());
        assert!(stderr(&output).contains(error), "{}", stderr(&output));
    }
}

#[test]
fn logits_match_sample_model() {
    let output = run(&[
        "logits",
        &sample("model.safetensors"),
        &sample("config.json"),
        &sample("ids.json"),
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let logits: Vec<f32> = serde_json::from_str(&stdout(&output)).expect("logits JSON");
    assert_eq!(logits.len(), SAMPLE_LOGITS.len());
    for (got, want) in logits.iter().zip(SAMPLE_LOGITS) {
        assert!((got - want).abs() < 1e-6, "got {got}, want {want}");
    }
}

#[test]
fn generate_greedy_matches_sample_model() {
    let output = run(&[
        "generate",
        &sample("model.safetensors"),
        &sample("config.json"),
        &sample("ids.json"),
        &sample("tokens.json"),
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let generated: Vec<usize> = serde_json::from_str(&stdout(&output)).expect("generated JSON");
    assert_eq!(generated, vec![1, 1, 1, 4]);
}

#[test]
fn logits_match_llama_sample_model() {
    let output = run(&[
        "logits",
        &sample("llama/model.safetensors"),
        &sample("llama/config.json"),
        &sample("llama/ids.json"),
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let logits: Vec<f32> = serde_json::from_str(&stdout(&output)).expect("logits JSON");
    assert_eq!(logits.len(), LLAMA_SAMPLE_LOGITS.len());
    for (got, want) in logits.iter().zip(LLAMA_SAMPLE_LOGITS) {
        assert!((got - want).abs() < 1e-5, "got {got}, want {want}");
    }
}

#[test]
fn generate_greedy_matches_llama_sample_model() {
    let output = run(&[
        "generate",
        &sample("llama/model.safetensors"),
        &sample("llama/config.json"),
        &sample("llama/ids.json"),
        &sample("llama/tokens.json"),
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let generated: Vec<usize> = serde_json::from_str(&stdout(&output)).expect("generated JSON");
    assert_eq!(generated, vec![2, 4, 4, 4]);
}

#[test]
fn gpt2_only_commands_reject_llama_configs() {
    let output = run(&[
        "attn",
        &sample("llama/model.safetensors"),
        &sample("llama/config.json"),
        "0",
        &sample("llama/ids.json"),
    ]);
    assert!(!output.status.success());
    assert!(
        stderr(&output).contains("only supports GPT-2 configs"),
        "stderr: {}",
        stderr(&output)
    );
}

#[test]
fn rejects_overflowing_generation_count_without_panicking() {
    let tokens = temp_file("huge-count", r#"{"count": 18446744073709551615}"#);
    let output = run(&[
        "generate",
        &sample("model.safetensors"),
        &sample("config.json"),
        &sample("ids.json"),
        &tokens,
    ]);
    let _ = fs::remove_file(&tokens);
    assert_eq!(output.status.code(), Some(1), "stderr: {}", stderr(&output));
    assert!(
        stderr(&output).contains("generation request is too large"),
        "stderr: {}",
        stderr(&output)
    );
}

#[test]
fn rejects_position_overflow_before_reading_randoms() {
    let tokens = temp_file("overflow-positions", r#"{"count": 15, "temperature": 1.0}"#);
    let output = run(&[
        "generate",
        &sample("model.safetensors"),
        &sample("config.json"),
        &sample("ids.json"),
        &tokens,
    ]);
    let _ = fs::remove_file(&tokens);
    assert_eq!(output.status.code(), Some(1), "stderr: {}", stderr(&output));
    assert!(
        stderr(&output).contains("needs 17 positions"),
        "stderr: {}",
        stderr(&output)
    );
}

#[test]
fn sampling_reads_randoms_from_stdin() {
    let tokens = temp_file("sample-one", r#"{"count": 1, "temperature": 1.0}"#);
    for (random, expected) in [("0.0", 2usize), ("0.9", 11), ("0.99999", 1)] {
        let output = run_with_stdin(
            &[
                "generate",
                &sample("llama/model.safetensors"),
                &sample("llama/config.json"),
                &sample("llama/ids.json"),
                &tokens,
            ],
            &format!("{random}\n"),
        );
        assert!(output.status.success(), "stderr: {}", stderr(&output));
        let values: Vec<usize> = serde_json::from_str(&stdout(&output)).expect("generated JSON");
        assert_eq!(values, vec![expected], "random {random}");
    }
    let _ = fs::remove_file(&tokens);
}

#[test]
fn rejects_out_of_range_random_numbers() {
    let tokens = temp_file("sample-bad-random", r#"{"count": 1, "temperature": 1.0}"#);
    for random in ["-1", "1", "NaN", "inf"] {
        let output = run_with_stdin(
            &[
                "generate",
                &sample("llama/model.safetensors"),
                &sample("llama/config.json"),
                &sample("llama/ids.json"),
                &tokens,
            ],
            &format!("{random}\n"),
        );
        assert!(
            !output.status.success(),
            "random {random} unexpectedly succeeded"
        );
        assert!(
            stderr(&output).contains("random number 1 must be in [0, 1)"),
            "random {random}: {}",
            stderr(&output)
        );
    }
    let _ = fs::remove_file(&tokens);
}

#[test]
fn rejects_missing_random_numbers() {
    let tokens = temp_file(
        "sample-missing-random",
        r#"{"count": 2, "temperature": 1.0}"#,
    );
    let output = run_with_stdin(
        &[
            "generate",
            &sample("llama/model.safetensors"),
            &sample("llama/config.json"),
            &sample("llama/ids.json"),
            &tokens,
        ],
        "0.5\n",
    );
    let _ = fs::remove_file(&tokens);
    assert!(!output.status.success());
    assert!(
        stderr(&output).contains("missing random number 2"),
        "stderr: {}",
        stderr(&output)
    );
}

#[test]
fn rejects_layers_outside_declared_model() {
    let output = run(&[
        "attn",
        &sample("model.safetensors"),
        &sample("config.json"),
        "1",
        &sample("ids.json"),
    ]);
    assert!(!output.status.success());
    assert!(
        stderr(&output).contains("layer 1 is out of range for n_layer 1"),
        "stderr: {}",
        stderr(&output)
    );
}

#[test]
fn inspection_commands_reject_oversized_gpt2_configs() {
    let config = temp_file(
        "huge-gpt2-config",
        &format!(
            r#"{{"n_embd": {}, "n_head": {}, "n_layer": 1}}"#,
            usize::MAX,
            usize::MAX
        ),
    );
    for command in ["attn", "block"] {
        let output = run(&[
            command,
            &sample("model.safetensors"),
            &config,
            "0",
            &sample("ids.json"),
        ]);
        assert_eq!(
            output.status.code(),
            Some(1),
            "{command} stderr: {}",
            stderr(&output)
        );
        assert!(
            stderr(&output).contains("n_embd is too large"),
            "{command} stderr: {}",
            stderr(&output)
        );
    }
    let _ = fs::remove_file(&config);
}

#[test]
fn inspection_commands_reject_non_finite_inputs_and_outputs() {
    let nonfinite_input = temp_file("nonfinite-input", "[[1e40,1,1,1,1,1,1,1]]");
    let overflow_input = temp_file(
        "overflow-input",
        "[[3e38,3e38,3e38,3e38,3e38,3e38,3e38,3e38]]",
    );
    for command in ["attn", "block"] {
        let output = run(&[
            command,
            &sample("model.safetensors"),
            &sample("config.json"),
            "0",
            &nonfinite_input,
        ]);
        assert_eq!(
            output.status.code(),
            Some(1),
            "{command} stderr: {}",
            stderr(&output)
        );
        assert!(
            stderr(&output).contains("input.json: row 0 column 0 is not finite"),
            "{command} stderr: {}",
            stderr(&output)
        );
        let output = run(&[
            command,
            &sample("model.safetensors"),
            &sample("config.json"),
            "0",
            &overflow_input,
        ]);
        assert_eq!(
            output.status.code(),
            Some(1),
            "{command} stderr: {}",
            stderr(&output)
        );
        let expected = if command == "block" {
            "h.0.ln_1 row 0: LayerNorm denominator"
        } else {
            "row 0 column 0 is not finite"
        };
        assert!(
            stderr(&output).contains(expected),
            "{command} stderr: {}",
            stderr(&output)
        );
    }
    let _ = fs::remove_file(&nonfinite_input);
    let _ = fs::remove_file(&overflow_input);
}

#[test]
fn inspection_commands_reject_wrong_width_input_rows() {
    let wide = temp_file("oversized-row", "[[0,0,0,0,0,0,0,0,0]]");
    let short = temp_file("short-row", "[[0,0,0,0,0,0,0]]");
    for input in [&wide, &short] {
        for command in ["attn", "block"] {
            let output = run(&[
                command,
                &sample("model.safetensors"),
                &sample("config.json"),
                "0",
                input,
            ]);
            assert_eq!(
                output.status.code(),
                Some(1),
                "{command} stderr: {}",
                stderr(&output)
            );
            assert!(
                stderr(&output).contains("row 0 has"),
                "{command} stderr: {}",
                stderr(&output)
            );
        }
    }
    let _ = fs::remove_file(&wide);
    let _ = fs::remove_file(&short);
}

#[test]
fn bench_reports_six_prefill_and_decode_trials() {
    let output = run(&[
        "bench",
        &sample("llama/model.safetensors"),
        &sample("llama/config.json"),
        &sample("llama/ids.json"),
        "4",
    ]);
    assert!(output.status.success(), "{}", stderr(&output));
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["prompt_tokens"], 3);
    assert_eq!(report["steps"], 4);
    assert_eq!(report["threads"], 1);
    assert_eq!(report["packed_bf16"], false);
    assert!(report["first_prompt_ms"].as_f64().unwrap() > 0.0);
    for field in ["prefill_ms", "tokens_per_second"] {
        let mut samples: Vec<f64> = serde_json::from_value(report[field].clone()).unwrap();
        assert_eq!(samples.len(), 6);
        assert!(samples.iter().all(|&v| v.is_finite() && v > 0.0));
        samples.sort_by(f64::total_cmp);
        assert_eq!(
            report[format!("median_{field}")],
            (samples[2] + samples[3]) / 2.0
        );
    }
}

#[test]
fn bench_checks_steps_before_decoding() {
    for (steps, expected) in [("0", "positive integer"), ("14", "position limit")] {
        let output = run(&[
            "bench",
            &sample("model.safetensors"),
            &sample("config.json"),
            &sample("ids.json"),
            steps,
        ]);
        assert!(!output.status.success());
        assert!(stderr(&output).contains(expected));
    }
}

#[test]
fn help_flag_prints_usage() {
    for flag in ["-h", "--help"] {
        let output = run(&[flag]);
        assert!(output.status.success());
        assert!(stdout(&output).starts_with("usage: ekroe "));
    }
}

#[test]
fn version_matches_cargo_package() {
    let expected = format!("ekroe {}", env!("CARGO_PKG_VERSION"));
    for flag in ["-V", "--version"] {
        let output = run(&[flag]);
        assert!(output.status.success());
        assert_eq!(stdout(&output), expected);
        assert!(output.stderr.is_empty());
    }
}

#[test]
fn rejects_trailing_arguments_before_opening_files() {
    for (command, arity) in [
        ("inspect", 1),
        ("embed", 2),
        ("attn", 4),
        ("block", 4),
        ("logits", 3),
        ("generate", 4),
        ("run", 1),
        ("--help", 0),
        ("--version", 0),
    ] {
        let mut args = vec![command];
        args.extend(std::iter::repeat_n("file", arity));
        args.push("--bogus");
        let out = run(&args);
        assert_eq!(out.status.code(), Some(1));
        assert!(out.stdout.is_empty());
        assert!(
            stderr(&out).contains("usage: ekroe "),
            "{command}: {}",
            stderr(&out)
        );
    }
}

#[test]
fn closed_stdout_is_a_regular_io_error() {
    let tokens = temp_file("pipe", r#"{"count":1,"temperature":1}"#);
    let mut child = Command::new(env!("CARGO_BIN_EXE_ekroe"))
        .args([
            "generate",
            &sample("model.safetensors"),
            &sample("config.json"),
            &sample("ids.json"),
            &tokens,
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // Hold generation at stdin until the read end of stdout is closed.
    drop(child.stdout.take());
    child.stdin.take().unwrap().write_all(b"0.5\n").unwrap();
    let out = child.wait_with_output().unwrap();
    fs::remove_file(tokens).unwrap();
    assert_eq!(out.status.code(), Some(1), "{}", stderr(&out));
    assert!(!stderr(&out).contains("panicked"));
}

#[cfg(any(unix, windows))]
#[test]
fn rejects_non_unicode_arguments_without_panicking() {
    #[cfg(unix)]
    use std::os::unix::ffi::OsStringExt;
    #[cfg(windows)]
    use std::os::windows::ffi::OsStringExt;
    #[cfg(unix)]
    let invalid = std::ffi::OsString::from_vec(vec![0xff]);
    #[cfg(windows)]
    let invalid = std::ffi::OsString::from_wide(&[0xd800]);
    let out = Command::new(env!("CARGO_BIN_EXE_ekroe"))
        .arg(invalid)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1), "{}", stderr(&out));
    assert!(stderr(&out).contains("Unicode"));
}

#[test]
fn rejects_zero_temperature() {
    let tokens = temp_file("zero-temperature", r#"{"count": 2, "temperature": 0}"#);
    let output = run(&[
        "generate",
        &sample("model.safetensors"),
        &sample("config.json"),
        &sample("ids.json"),
        &tokens,
    ]);
    let _ = fs::remove_file(&tokens);
    assert!(!output.status.success());
    assert!(
        stderr(&output).contains("temperature must be a positive number"),
        "stderr: {}",
        stderr(&output)
    );
}

#[test]
fn rejects_generation_past_position_limit() {
    let tokens = temp_file("too-many-tokens", r#"{"count": 15}"#);
    let output = run(&[
        "generate",
        &sample("model.safetensors"),
        &sample("config.json"),
        &sample("ids.json"),
        &tokens,
    ]);
    let _ = fs::remove_file(&tokens);
    assert!(!output.status.success());
    assert!(
        stderr(&output).contains("needs 17 positions"),
        "stderr: {}",
        stderr(&output)
    );
}

#[test]
fn names_position_when_prompt_exceeds_positions() {
    let ids = temp_file("long-prompt", "[0,1,2,3,4,5,6,7,8,9,10,11,0,1,2,3,4]");
    let output = run(&[
        "logits",
        &sample("model.safetensors"),
        &sample("config.json"),
        &ids,
    ]);
    let _ = fs::remove_file(&ids);
    assert!(!output.status.success());
    assert!(
        stderr(&output).contains("position 16 is out of range for wpe"),
        "stderr: {}",
        stderr(&output)
    );
}
