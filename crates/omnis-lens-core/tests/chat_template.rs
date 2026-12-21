//! T022: our minijinja rendering of the real Qwen chat templates must equal Jinja2's (as
//! transformers configures it) byte for byte. Fixtures come from
//! `scripts/fixtures/make-chat-fixtures.py`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use omnis_lens_core::tokenizer::{ChatMessage, ChatTemplate, RenderOptions};
use serde::Deserialize;

#[derive(Deserialize)]
struct Case {
    messages: Vec<ChatMessage>,
    add_generation_prompt: bool,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    tools: Option<serde_json::Value>,
}

fn dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/chat")
}

fn read(name: &str) -> String {
    let path = dir().join(name);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn check(template: &str) {
    let tmpl = ChatTemplate::new(read(&format!("{template}.jinja"))).expect("template compiles");
    let cases: BTreeMap<String, Case> = serde_json::from_str(&read("cases.json")).unwrap();
    assert!(cases.len() >= 8);
    let mut failures = Vec::new();
    for (name, case) in &cases {
        let opts = RenderOptions {
            add_generation_prompt: case.add_generation_prompt,
            enable_thinking: case.enable_thinking,
            tools: case.tools.clone(),
        };
        let ours = tmpl
            .render(&case.messages, &opts)
            .unwrap_or_else(|e| panic!("{template}/{name}: {e}"));
        let expected = read(&format!("{template}__{name}.txt"));
        if ours != expected {
            failures.push(format!("--- {name}\n[ours]\n{ours}\n[jinja2]\n{expected}"));
        }
    }
    assert!(failures.is_empty(), "{template}:\n{}", failures.join("\n"));
}

#[test]
fn qwen35_0_8b_template() {
    check("qwen35-0.8b");
}

#[test]
fn qwen35_4b_template() {
    check("qwen35-4b");
}

#[test]
fn qwen25_template() {
    check("qwen25-0.5b");
}

#[test]
fn thinking_defaults_differ_between_templates() {
    // The 0.8B template treats an unset enable_thinking as off, the 4B one as on.
    let msgs = [ChatMessage::new("user", "hi")];
    let opts = RenderOptions {
        add_generation_prompt: true,
        ..Default::default()
    };
    let small = ChatTemplate::new(read("qwen35-0.8b.jinja"))
        .unwrap()
        .render(&msgs, &opts)
        .unwrap();
    let big = ChatTemplate::new(read("qwen35-4b.jinja"))
        .unwrap()
        .render(&msgs, &opts)
        .unwrap();
    assert!(small.ends_with("<think>\n\n</think>\n\n"), "{small:?}");
    assert!(big.ends_with("<|im_start|>assistant\n<think>\n"), "{big:?}");
}

#[test]
fn template_errors_surface() {
    let tmpl = ChatTemplate::new(read("qwen35-4b.jinja")).unwrap();
    let err = tmpl.render(&[], &RenderOptions::default()).unwrap_err();
    assert!(err.to_string().contains("No messages provided"), "{err}");
}
