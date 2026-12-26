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
    Command::new(env!("CARGO_BIN_EXE_tinfer"))
        .args(args)
        .output()
        .expect("running the engine binary")
}

fn run_with_stdin(args: &[&str], input: &str) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_tinfer"))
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
        std::env::temp_dir().join(format!("tinfer-cli-{}-{name}.json", std::process::id()));
    fs::write(&path, contents).expect("writing temp file");
    path.to_str().expect("temp path is UTF-8").to_string()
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
        assert!(
            stderr(&output).contains("row 0 column 0 is not finite"),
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
fn bench_reports_six_decode_trials_and_median() {
    let output = run(&[
        "bench",
        &sample("llama/model.safetensors"),
        &sample("llama/config.json"),
        &sample("llama/ids.json"),
        "4",
    ]);
    assert!(output.status.success(), "{}", stderr(&output));
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["steps"], 4);
    assert_eq!(report["threads"], 1);
    assert_eq!(report["packed_bf16"], false);
    let mut rates: Vec<f64> = serde_json::from_value(report["tokens_per_second"].clone()).unwrap();
    assert_eq!(rates.len(), 6);
    assert!(rates.iter().all(|&v| v.is_finite() && v > 0.0));
    rates.sort_by(f64::total_cmp);
    assert_eq!(
        report["median_tokens_per_second"],
        (rates[2] + rates[3]) / 2.0
    );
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
        assert!(stdout(&output).starts_with("usage: tinfer "));
    }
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
