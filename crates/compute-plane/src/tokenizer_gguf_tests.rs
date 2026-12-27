//! Unit tests for `SafeGgufVocabularyValidator` and `GgufEmbeddedTokenizer`.

use super::*;
use crate::path_safety::ModelLoadSecurity;
use candle_core::quantized::{gguf_file, GgmlDType, QTensor};
use candle_core::{Device, Tensor};
use std::fs::File;

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!(
        "harmony-gguf-tok-{tag}-{}-{nanos}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn safe_gguf_vocabulary_validator_rejects_bad_byte_tokens_and_parity_mismatch() {
    for bad in ["<0x-1>", "<0x100>", "<0xZZ>", "<0x>", "<0x1>"] {
        assert!(SafeGgufVocabularyValidator::validate_byte_token(bad).is_err());
    }
    for good in ["<0x00>", "<0x0A>", "<0xff>", "hello", "<|im_start|>"] {
        assert!(SafeGgufVocabularyValidator::validate_byte_token(good).is_ok());
    }

    let tokens = vec!["<unk>".to_string(), "hello".to_string()];
    assert!(SafeGgufVocabularyValidator::validate_arrays(&tokens, Some(&[0.0]), None).is_err());
    assert!(SafeGgufVocabularyValidator::validate_arrays(&tokens, None, Some(&[1, 1, 1])).is_err());
    assert!(SafeGgufVocabularyValidator::validate_arrays(
        &tokens,
        Some(&[0.0, -1.0]),
        Some(&[2, 1])
    )
    .is_ok());
}

#[test]
fn gguf_embedded_tokenizer_round_trips_without_tokenizer_json_and_detects_chat_format() {
    let dir = temp_dir("embed");
    let gguf_path = dir.join("model.gguf");
    let emb = Tensor::zeros((8, 32), candle_core::DType::F32, &Device::Cpu).unwrap();
    let qt = QTensor::quantize(&emb, GgmlDType::Q4_0).unwrap();

    let tokens = vec![
        gguf_file::Value::String("<unk>".into()),
        gguf_file::Value::String("<s>".into()),
        gguf_file::Value::String("</s>".into()),
        gguf_file::Value::String("<|im_start|>".into()),
        gguf_file::Value::String("<|im_end|>".into()),
        gguf_file::Value::String("▁hello".into()),
        gguf_file::Value::String("▁world".into()),
        gguf_file::Value::String("<0x21>".into()),
    ];
    let token_types = vec![
        gguf_file::Value::I32(2),
        gguf_file::Value::I32(3),
        gguf_file::Value::I32(3),
        gguf_file::Value::I32(3),
        gguf_file::Value::I32(3),
        gguf_file::Value::I32(1),
        gguf_file::Value::I32(1),
        gguf_file::Value::I32(6),
    ];
    let md = [
        (
            "general.architecture",
            gguf_file::Value::String("qwen2".into()),
        ),
        (
            "tokenizer.ggml.model",
            gguf_file::Value::String("llama".into()),
        ),
        ("tokenizer.ggml.tokens", gguf_file::Value::Array(tokens)),
        (
            "tokenizer.ggml.token_type",
            gguf_file::Value::Array(token_types),
        ),
        ("tokenizer.ggml.bos_token_id", gguf_file::Value::U32(1)),
        ("tokenizer.ggml.eos_token_id", gguf_file::Value::U32(2)),
    ];
    let md_refs: Vec<(&str, &gguf_file::Value)> = md.iter().map(|(k, v)| (*k, v)).collect();
    gguf_file::write(
        &mut File::create(&gguf_path).unwrap(),
        &md_refs,
        &[("token_embd.weight", &qt)],
    )
    .unwrap();

    let tok =
        GgufEmbeddedTokenizer::from_gguf_path(&gguf_path, &ModelLoadSecurity::default()).unwrap();
    assert_eq!(tok.vocab_size(), 8);
    assert_ne!(tok.vocab_fingerprint(), 0);
    assert_eq!(tok.chat_prompt_format(), ChatPromptFormat::ChatMl);
    assert!(tok.stop_token_ids().contains(&4));

    let ids = tok.encode("hello world!").unwrap();
    assert_eq!(ids, vec![5, 6, 7]);
    let decoded = tok.decode(&ids).unwrap();
    assert_eq!(decoded.trim(), "hello world!");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn gguf_embedded_tokenizer_covers_gpt2_bpe_errors_and_security_branches() {
    let dir = temp_dir("gpt2-sec");
    let gguf_path = dir.join("gpt2.gguf");
    let emb = Tensor::zeros((4, 32), candle_core::DType::F32, &Device::Cpu).unwrap();
    let qt = QTensor::quantize(&emb, GgmlDType::Q4_0).unwrap();

    let tokens = vec![
        gguf_file::Value::String("<unk>".into()),
        gguf_file::Value::String("Ġhi".into()),
        gguf_file::Value::String("Ċ".into()),
        gguf_file::Value::String("<|eot_id|>".into()),
    ];
    let scores = vec![
        gguf_file::Value::F32(0.0),
        gguf_file::Value::F32(-1.0),
        gguf_file::Value::F32(-1.0),
        gguf_file::Value::F32(0.0),
    ];
    let md = [
        (
            "general.architecture",
            gguf_file::Value::String("llama".into()),
        ),
        (
            "tokenizer.ggml.model",
            gguf_file::Value::String("gpt2".into()),
        ),
        ("tokenizer.ggml.tokens", gguf_file::Value::Array(tokens)),
        ("tokenizer.ggml.scores", gguf_file::Value::Array(scores)),
        ("tokenizer.ggml.eos_token_id", gguf_file::Value::U32(3)),
    ];
    let md_refs: Vec<(&str, &gguf_file::Value)> = md.iter().map(|(k, v)| (*k, v)).collect();
    gguf_file::write(
        &mut File::create(&gguf_path).unwrap(),
        &md_refs,
        &[("token_embd.weight", &qt)],
    )
    .unwrap();

    // Missing SHA256SUMS when require_checksums = true fails.
    let strict_sec = ModelLoadSecurity::default().with_require_checksums(true);
    assert!(GgufEmbeddedTokenizer::from_gguf_path(&gguf_path, &strict_sec).is_err());

    let tok =
        GgufEmbeddedTokenizer::from_gguf_path(&gguf_path, &ModelLoadSecurity::default()).unwrap();
    assert!(tok.encode("").unwrap().is_empty());
    assert_eq!(tok.encode("<|eot_id|>").unwrap(), vec![3]);
    assert_eq!(tok.encode(" hi\n?").unwrap(), vec![1, 2, 0]);
    assert_eq!(tok.decode(&[1, 2]).unwrap(), " hi\n");
    assert!(tok.decode(&[999]).is_err());

    // validate_metadata error paths
    let mut bad_md = std::collections::HashMap::new();
    assert!(SafeGgufVocabularyValidator::validate_metadata(&bad_md).is_err());
    bad_md.insert(
        "tokenizer.ggml.tokens".to_string(),
        gguf_file::Value::U32(1),
    );
    assert!(SafeGgufVocabularyValidator::validate_metadata(&bad_md).is_err());
    bad_md.insert(
        "tokenizer.ggml.tokens".to_string(),
        gguf_file::Value::Array(vec![gguf_file::Value::U32(1)]),
    );
    assert!(SafeGgufVocabularyValidator::validate_metadata(&bad_md).is_err());
    bad_md.insert(
        "tokenizer.ggml.tokens".to_string(),
        gguf_file::Value::Array(vec![gguf_file::Value::String("ok".into())]),
    );
    bad_md.insert(
        "tokenizer.ggml.scores".to_string(),
        gguf_file::Value::U32(1),
    );
    assert!(SafeGgufVocabularyValidator::validate_metadata(&bad_md).is_err());
    bad_md.insert(
        "tokenizer.ggml.scores".to_string(),
        gguf_file::Value::Array(vec![gguf_file::Value::String("bad".into())]),
    );
    assert!(SafeGgufVocabularyValidator::validate_metadata(&bad_md).is_err());
    bad_md.remove("tokenizer.ggml.scores");
    bad_md.insert(
        "tokenizer.ggml.token_type".to_string(),
        gguf_file::Value::U32(1),
    );
    assert!(SafeGgufVocabularyValidator::validate_metadata(&bad_md).is_err());
    bad_md.insert(
        "tokenizer.ggml.token_type".to_string(),
        gguf_file::Value::Array(vec![gguf_file::Value::String("bad".into())]),
    );
    assert!(SafeGgufVocabularyValidator::validate_metadata(&bad_md).is_err());
    assert!(SafeGgufVocabularyValidator::validate_arrays(&[], None, None).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}
