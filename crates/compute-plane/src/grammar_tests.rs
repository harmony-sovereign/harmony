//! Unit tests for incremental JSON / JSON-Schema / ToolCall PDA grammar masking.

use super::*;
use crate::load_tokenizer;
use std::collections::HashMap;
use tokenizers::decoders::fuse::Fuse;
use tokenizers::models::wordlevel::WordLevel;
use tokenizers::pre_tokenizers::whitespace::Whitespace;
use tokenizers::AddedToken;

fn build_test_json_tokenizer() -> (Arc<dyn SwarmTokenizer>, std::path::PathBuf) {
    static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let tokens = [
        "[UNK]",
        "{",
        "}",
        ":",
        ",",
        "\"city\"",
        "\"temp_c\"",
        "\"Paris\"",
        "\"Tokyo\"",
        "\"name\"",
        "\"arguments\"",
        "\"get_weather\"",
        "\"other_tool\"",
        "\"location\"",
        "21",
        "18.5",
        "true",
        "hello",
        "world",
        "invalid",
        "prose",
        "garbage",
        " ",
    ];
    let mut vocab: HashMap<String, u32> = HashMap::new();
    for (idx, tok) in tokens.iter().enumerate() {
        vocab.insert((*tok).to_string(), idx as u32);
    }
    let eos_id = tokens.len() as u32;
    vocab.insert("<|im_start|>".to_string(), eos_id);
    vocab.insert("<|im_end|>".to_string(), eos_id + 1);

    let model = WordLevel::builder()
        .vocab(vocab.into_iter().collect())
        .unk_token("[UNK]".into())
        .build()
        .expect("word-level model");
    let mut tk = tokenizers::Tokenizer::new(model);
    tk.with_pre_tokenizer(Some(Whitespace {}));
    tk.with_decoder(Some(Fuse::default()));
    tk.add_special_tokens(&[
        AddedToken::from("<|im_start|>", true),
        AddedToken::from("<|im_end|>", true),
    ]);
    let seq = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "harmony-grammar-test-{}-{}.json",
        std::process::id(),
        seq
    ));
    tk.save(&path, false).expect("save tokenizer");
    let loaded = load_tokenizer(Some(&path)).expect("load tokenizer");
    (loaded, path)
}

fn seeded_logits(vocab_size: usize, step: usize, seed: u64, prose_bias_ids: &[usize]) -> Vec<f32> {
    let mut state = seed.wrapping_add((step as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) | 1;
    let mut logits = Vec::with_capacity(vocab_size);
    for id in 0..vocab_size {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let unit = ((state & 0xFFFF) as f32) / 65535.0;
        let mut val = unit * 2.0 - 1.0;
        if prose_bias_ids.contains(&id) {
            val += 5.0;
        }
        logits.push(val);
    }
    logits
}

#[test]
fn test_json_grammar_masker_forces_valid_json_schema_on_random_logits() {
    let (tokenizer, tok_path) = build_test_json_tokenizer();
    let table = VocabMaskTable::from_tokenizer(tokenizer.as_ref());
    let schema = r#"{"type":"object","required":["city","temp_c"],"properties":{"city":{"type":"string"},"temp_c":{"type":"number"}}}"#;
    let masker = JsonGrammarMasker::from_constraint(GrammarConstraint::JsonSchema {
        name: "weather".to_string(),
        schema_json: schema.to_string(),
    })
    .expect("valid schema");

    let prose_ids = [17usize, 18, 19, 20, 21]; // "hello", "world", "invalid", "prose", "garbage"
    let vocab_size = tokenizer.vocab_size();

    // Unmasked argmax emits garbage prose.
    let unmasked_logits = seeded_logits(vocab_size, 0, 0xCAFE_BABE, &prose_ids);
    let unmasked_best = unmasked_logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    assert!(prose_ids.contains(&unmasked_best));

    // Masked decoding produces schema-valid JSON on pass 1 within 48 steps.
    let mut generated_tokens = Vec::new();
    let mut generated_so_far = String::new();
    let eos_ids = tokenizer.stop_token_ids();
    for step in 0..48 {
        let mut logits = seeded_logits(vocab_size, step, 0xCAFE_BABE, &prose_ids);
        masker.mask_logits(&table, &generated_so_far, &mut logits);
        let next_id = logits
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_finite())
            .max_by(|a, b| a.1.total_cmp(b.1))
            .expect("at least one finite logit")
            .0 as u32;
        if eos_ids.contains(&next_id) {
            break;
        }
        generated_tokens.push(next_id);
        generated_so_far = tokenizer
            .decode(&generated_tokens)
            .expect("decode generated");
    }

    let parsed: serde_json::Value =
        serde_json::from_str(&generated_so_far).expect("output must parse as valid JSON");
    assert!(
        parsed.is_object(),
        "expected JSON object: {generated_so_far}"
    );
    assert!(
        parsed["city"].is_string(),
        "expected string city: {generated_so_far}"
    );
    assert!(
        parsed["temp_c"].is_number(),
        "expected numeric temp_c: {generated_so_far}"
    );

    let _ = std::fs::remove_file(tok_path);
}

#[test]
fn test_tool_call_grammar_masker_restricts_function_name_and_required_arguments() {
    let (tokenizer, tok_path) = build_test_json_tokenizer();
    let table = VocabMaskTable::from_tokenizer(tokenizer.as_ref());
    let tools_json = serde_json::json!([
        {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "required": ["location"],
                "properties": {
                    "location": { "type": "string" }
                }
            }
        },
        {
            "name": "other_tool",
            "parameters": {
                "type": "object",
                "required": ["city"],
                "properties": {
                    "city": { "type": "string" }
                }
            }
        }
    ])
    .to_string();
    let masker = JsonGrammarMasker::from_constraint(GrammarConstraint::ToolCall {
        tools_json,
        forced_tool_name: Some("get_weather".to_string()),
    })
    .expect("valid tool call grammar");

    let vocab_size = tokenizer.vocab_size();
    let mut logits = vec![1.0f32; vocab_size];
    masker.mask_logits(&table, "{\"name\":", &mut logits);

    // Non-matching tool name `"other_tool"` (id 12) must be masked out, while `"get_weather"` (id 11) stays finite.
    assert!(
        logits[12].is_infinite() && logits[12].is_sign_negative(),
        "expected other_tool token masked out"
    );
    assert!(
        logits[11].is_finite(),
        "expected get_weather token to remain unmasked"
    );

    // Once complete, only EOS tokens remain finite.
    let complete = r#"{"name":"get_weather","arguments":{"location":"Paris"}}"#;
    assert_eq!(masker.check_prefix(complete), PrefixValidity::Complete);
    let mut complete_logits = vec![1.0f32; vocab_size];
    masker.mask_logits(&table, complete, &mut complete_logits);
    let eos_ids = tokenizer.stop_token_ids();
    for (idx, val) in complete_logits.iter().enumerate() {
        if eos_ids.contains(&(idx as u32)) {
            assert!(val.is_finite(), "EOS token {idx} must remain finite");
        } else {
            assert!(
                val.is_infinite() && val.is_sign_negative(),
                "non-EOS token {idx} must be masked once JSON is complete"
            );
        }
    }

    let _ = std::fs::remove_file(tok_path);
}
