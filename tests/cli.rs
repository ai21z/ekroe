use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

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
    3.0613587,
    1.8224746,
    -0.042746305,
    -2.8513837,
    0.61215746,
    -1.611825,
    -0.66464454,
    -1.791574,
    2.7510638,
    1.9294745,
    -0.18231425,
    -0.09020532,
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
    Command::new(env!("CARGO_BIN_EXE_gpt2-inference-engine"))
        .args(args)
        .output()
        .expect("running the engine binary")
}

fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).trim().to_string()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).trim().to_string()
}

fn temp_file(name: &str, contents: &str) -> String {
    let path: PathBuf =
        std::env::temp_dir().join(format!("gpt2-cli-{}-{name}.json", std::process::id()));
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
    assert_eq!(generated, vec![0, 0, 0, 0]);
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
fn help_flag_prints_usage() {
    for flag in ["-h", "--help"] {
        let output = run(&[flag]);
        assert!(output.status.success());
        assert!(stdout(&output).contains("usage:"));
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
