use super::*;

#[test]
fn test_normalize_and_blake3_deduplicates_crlf_bom_and_trailing_spaces() {
    let a = normalize_document_text(" \u{FEFF}Hello  \r\nWorld\r\n\n");
    let b = normalize_document_text("Hello\nWorld");
    assert_eq!(a, "Hello\nWorld");
    assert_eq!(a, b);

    let (id_a, hex_a, bytes_a) = compute_normalized_blake3(&a);
    let (id_b, hex_b, bytes_b) = compute_normalized_blake3(&b);
    assert_eq!(id_a.len(), 16);
    assert_eq!(hex_a.len(), 64);
    assert_eq!(id_a, id_b);
    assert_eq!(hex_a, hex_b);
    assert_eq!(bytes_a, bytes_b);
    assert_eq!(id_a, &hex_a[..16]);
}

#[test]
fn test_zstd_chunk_round_trip_and_compression_savings() {
    let passage = "QUIC mTLS pipeline streaming keeps distributed inference sessions alive under \
                   WAN packet loss and peer churn while TurboQuant compresses KV cache entries. "
        .repeat(16);
    assert!(passage.len() > 2000);
    let (compressed, raw_len) = compress_chunk_zstd(&passage).unwrap();
    assert_eq!(raw_len as usize, passage.len());
    assert!(
        compressed.len() < passage.len() / 2,
        "expected >2x zstd savings, got {} vs {}",
        compressed.len(),
        passage.len()
    );
    let decoded = decompress_chunk_zstd(&compressed, raw_len).unwrap();
    assert_eq!(decoded, passage);
}
