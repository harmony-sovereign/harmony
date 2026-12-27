use super::{sanitize_peer_error, MAX_SANITIZED_PEER_ERROR_LEN};

#[test]
fn sanitize_peer_error_strips_unix_and_windows_paths() {
    let msg = sanitize_peer_error(
        "Internal",
        "failed to open /home/karlito/models/qwen.gguf and C:\\harmony\\identity.key (os error 2)",
    );
    assert!(!msg.contains("/home/karlito"));
    assert!(!msg.contains("C:\\harmony"));
    assert!(!msg.contains("os error 2"));
    assert!(msg.contains("[REDACTED_PATH]"));
}

#[test]
fn sanitize_peer_error_strips_secrets_and_backtraces() {
    let msg = sanitize_peer_error(
        "Rejected",
        "auth failed for Bearer sk-secret-12345 token=abc123 cluster_secret=xyz stack backtrace:\n  0: foo",
    );
    assert!(!msg.contains("sk-secret-12345"));
    assert!(!msg.contains("abc123"));
    assert!(!msg.contains("xyz"));
    assert!(!msg.contains("stack backtrace"));
    assert!(msg.contains("Bearer [REDACTED]"));
    assert!(msg.contains("token=[REDACTED]"));
    assert!(msg.contains("cluster_secret=[REDACTED]"));
}

#[test]
fn sanitize_peer_error_handles_empty_and_truncates_long_messages() {
    let empty = sanitize_peer_error("Internal", "panicked at src/main.rs:10");
    assert_eq!(empty, "Internal: internal error");

    let long = "x".repeat(MAX_SANITIZED_PEER_ERROR_LEN + 100);
    let truncated = sanitize_peer_error("BadRequest", &long);
    assert_eq!(truncated.len(), MAX_SANITIZED_PEER_ERROR_LEN);
    assert!(truncated.ends_with("..."));
}
