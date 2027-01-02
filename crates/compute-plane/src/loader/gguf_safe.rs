//! Bounds-checked GGUF v2/v3 header pre-validation before `candle_core` parsing or `mmap`.

use crate::candle_backend::{CResult, CandleError};
use candle_core::quantized::GgmlDType;
use std::io::{Read, Seek, SeekFrom};

/// Maximum number of tensors allowed in a single GGUF file.
pub const MAX_GGUF_TENSORS: u64 = 16_384;
/// Maximum number of metadata key-value pairs allowed in a single GGUF file.
pub const MAX_GGUF_METADATA_KV: u64 = 8_192;
/// Maximum length in bytes of any single GGUF string (key, tensor name, or metadata value).
pub const MAX_GGUF_STRING_BYTES: u64 = 16 * 1024 * 1024;
/// Maximum total GGUF header size (magic + metadata + tensor table) in bytes.
pub const MAX_GGUF_HEADER_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum cumulative heap allocation permitted for GGUF metadata keys, strings, and arrays.
pub const MAX_GGUF_METADATA_ALLOC_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum number of elements in any GGUF metadata array.
pub const MAX_GGUF_ARRAY_ELEMENTS: u64 = 1_048_576;

const GGUF_MAGIC_LE: u32 = 0x4655_4747; // "GGUF"
const MAX_GGUF_TENSOR_DIMS: u32 = 4;
const MAX_GGUF_VALUE_DEPTH: usize = 64;
const DEFAULT_ALIGNMENT: u64 = 32;
const MAX_ALIGNMENT: u64 = 4096;

/// Validated metadata for a single GGUF tensor entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedGgufTensor {
    pub name: String,
    pub ggml_dtype: GgmlDType,
    pub dims: Vec<usize>,
    pub offset: u64,
    pub byte_len: u64,
}

/// Validated GGUF v2/v3 header summary produced by [`SafeGgufHeaderParser`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedGgufHeader {
    pub version: u32,
    pub tensor_count: u64,
    pub metadata_kv_count: u64,
    pub alignment: u64,
    pub data_start: u64,
    pub file_len: u64,
    pub tensors: Vec<ValidatedGgufTensor>,
}

/// Pre-validates GGUF headers with strict caps and checked arithmetic before
/// `candle_core::quantized::gguf_file::Content::read` or `mmap` is invoked.
pub struct SafeGgufHeaderParser;

impl SafeGgufHeaderParser {
    /// Validate a GGUF stream from byte offset `0` up to `file_len`, then rewind to `0`.
    pub fn validate_reader<R: Read + Seek>(
        r: &mut R,
        file_len: u64,
    ) -> CResult<ValidatedGgufHeader> {
        Self::validate_reader_with_budget(r, file_len, MAX_GGUF_METADATA_ALLOC_BYTES)
    }

    /// Validate a GGUF stream with an explicit cumulative metadata allocation budget in bytes.
    pub fn validate_reader_with_budget<R: Read + Seek>(
        r: &mut R,
        file_len: u64,
        max_metadata_alloc_bytes: u64,
    ) -> CResult<ValidatedGgufHeader> {
        let gguf_err = |msg: String| CandleError::Weights(format!("invalid GGUF header: {msg}"));
        r.seek(SeekFrom::Start(0))?;
        if file_len < 24 {
            return Err(gguf_err(format!(
                "file length {file_len} is smaller than 24-byte GGUF header"
            )));
        }

        let magic = read_u32(r)?;
        if magic != GGUF_MAGIC_LE {
            return Err(gguf_err(format!("bad magic 0x{magic:08x} (expected GGUF)")));
        }
        let version = read_u32(r)?;
        if !matches!(version, 2 | 3) {
            return Err(gguf_err(format!(
                "unsupported GGUF version {version} (expected 2 or 3)"
            )));
        }

        let tensor_count = read_u64(r)?;
        if tensor_count > MAX_GGUF_TENSORS {
            return Err(gguf_err(format!(
                "tensor_count {tensor_count} exceeds cap {MAX_GGUF_TENSORS}"
            )));
        }
        let metadata_kv_count = read_u64(r)?;
        if metadata_kv_count > MAX_GGUF_METADATA_KV {
            return Err(gguf_err(format!(
                "metadata_kv_count {metadata_kv_count} exceeds cap {MAX_GGUF_METADATA_KV}"
            )));
        }

        // Minimum per-entry bytes: kv = 8 (key len) + 4 (type) + 1 (val); tensor = 8 + 4 + 4 + 8.
        let min_needed = metadata_kv_count
            .checked_mul(13)
            .and_then(|v| tensor_count.checked_mul(24).and_then(|t| v.checked_add(t)))
            .ok_or_else(|| gguf_err("header entry count arithmetic overflow".into()))?;
        let header_limit = file_len.min(MAX_GGUF_HEADER_BYTES);
        let pos = r.stream_position()?;
        if min_needed > header_limit.saturating_sub(pos) {
            return Err(gguf_err(format!(
                "declared {tensor_count} tensors and {metadata_kv_count} metadata entries exceed remaining header budget"
            )));
        }

        let mut alignment = DEFAULT_ALIGNMENT;
        let mut meta_alloc_bytes = 0u64;
        let mut vocab_tokens_len: Option<u64> = None;
        let mut vocab_scores_len: Option<u64> = None;
        let mut vocab_token_type_len: Option<u64> = None;

        for _ in 0..metadata_kv_count {
            let key = read_bounded_string(r, header_limit)?;
            charge_meta_alloc(
                &mut meta_alloc_bytes,
                key.len() as u64,
                max_metadata_alloc_bytes,
            )?;
            let vtype = read_u32(r)?;
            if key == "general.alignment" {
                let parsed = read_alignment_value(r, vtype)?;
                if !parsed.is_power_of_two() || parsed == 0 || parsed > MAX_ALIGNMENT {
                    return Err(gguf_err(format!(
                        "invalid general.alignment {parsed} (must be power of two in 1..={MAX_ALIGNMENT})"
                    )));
                }
                alignment = parsed;
            } else if key == "tokenizer.ggml.tokens" {
                let count = validate_gguf_string_array_and_byte_tokens(
                    r,
                    vtype,
                    header_limit,
                    &mut meta_alloc_bytes,
                    max_metadata_alloc_bytes,
                )?;
                vocab_tokens_len = Some(count);
            } else if key == "tokenizer.ggml.scores" {
                let count = validate_gguf_primitive_array(
                    r,
                    vtype,
                    6,
                    "tokenizer.ggml.scores",
                    header_limit,
                    &mut meta_alloc_bytes,
                    max_metadata_alloc_bytes,
                )?;
                vocab_scores_len = Some(count);
            } else if key == "tokenizer.ggml.token_type" {
                let count = validate_gguf_int_array(
                    r,
                    vtype,
                    "tokenizer.ggml.token_type",
                    header_limit,
                    &mut meta_alloc_bytes,
                    max_metadata_alloc_bytes,
                )?;
                vocab_token_type_len = Some(count);
            } else {
                skip_metadata_value(
                    r,
                    vtype,
                    0,
                    header_limit,
                    &mut meta_alloc_bytes,
                    max_metadata_alloc_bytes,
                )?;
            }
            check_header_pos(r, header_limit)?;
        }
        if let Some(tok_len) = vocab_tokens_len {
            if let Some(scores_len) = vocab_scores_len {
                if scores_len != tok_len {
                    return Err(gguf_err(format!(
                        "tokenizer.ggml array parity mismatch: tokens={tok_len}, scores={scores_len}"
                    )));
                }
            }
            if let Some(tt_len) = vocab_token_type_len {
                if tt_len != tok_len {
                    return Err(gguf_err(format!(
                        "tokenizer.ggml array parity mismatch: tokens={tok_len}, token_type={tt_len}"
                    )));
                }
            }
        }

        let mut tensors = Vec::with_capacity(usize::try_from(tensor_count).unwrap_or(0));
        for _ in 0..tensor_count {
            let name = read_bounded_string(r, header_limit)?;
            let n_dims = read_u32(r)?;
            if n_dims == 0 || n_dims > MAX_GGUF_TENSOR_DIMS {
                return Err(gguf_err(format!(
                    "tensor '{name}' has invalid n_dims {n_dims} (expected 1..={MAX_GGUF_TENSOR_DIMS})"
                )));
            }
            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                let d = read_u64(r)?;
                let d_usize = usize::try_from(d).map_err(|_| {
                    gguf_err(format!("tensor '{name}' dimension {d} overflows usize"))
                })?;
                dims.push(d_usize);
            }
            dims.reverse();
            let dtype_u32 = read_u32(r)?;
            let ggml_dtype = ggml_dtype_from_u32(dtype_u32).ok_or_else(|| {
                gguf_err(format!(
                    "tensor '{name}' has unsupported ggml_type {dtype_u32} (only standard GGML types F32/F16/BF16/Q4_0..Q8_K are supported; use Q4_K_M or Q8_0 instead of IQ*/UD-* quants)"
                ))
            })?;
            let offset = read_u64(r)?;

            let elem_count = dims
                .iter()
                .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))
                .ok_or_else(|| gguf_err(format!("tensor '{name}' element count overflow")))?;
            let block_size = ggml_dtype.block_size() as u64;
            let type_size = ggml_dtype.type_size() as u64;
            if block_size == 0 || !elem_count.is_multiple_of(block_size) {
                return Err(gguf_err(format!(
                    "tensor '{name}' elements {elem_count} not divisible by block size {block_size}"
                )));
            }
            let byte_len = (elem_count / block_size)
                .checked_mul(type_size)
                .ok_or_else(|| gguf_err(format!("tensor '{name}' byte length overflow")))?;

            check_header_pos(r, header_limit)?;
            tensors.push(ValidatedGgufTensor {
                name,
                ggml_dtype,
                dims,
                offset,
                byte_len,
            });
        }

        let header_end = check_header_pos(r, header_limit)?;
        let data_start = header_end
            .checked_add(alignment - 1)
            .map(|v| (v / alignment) * alignment)
            .ok_or_else(|| gguf_err("data_start alignment overflow".into()))?;
        if data_start > file_len {
            return Err(gguf_err(format!(
                "aligned data_start {data_start} exceeds file length {file_len}"
            )));
        }

        let mut extents: Vec<(u64, u64, &str)> = Vec::with_capacity(tensors.len());
        for t in &tensors {
            if alignment > 1 && !t.offset.is_multiple_of(alignment) {
                return Err(gguf_err(format!(
                    "tensor '{}' offset {} is not aligned to {alignment}",
                    t.name, t.offset
                )));
            }
            let abs_start = data_start
                .checked_add(t.offset)
                .ok_or_else(|| gguf_err(format!("tensor '{}' start offset overflow", t.name)))?;
            let abs_end = abs_start
                .checked_add(t.byte_len)
                .ok_or_else(|| gguf_err(format!("tensor '{}' end offset overflow", t.name)))?;
            if abs_end > file_len {
                return Err(gguf_err(format!(
                    "tensor '{}' extent [{abs_start}..{abs_end}) exceeds file length {file_len}",
                    t.name
                )));
            }
            if t.byte_len > 0 {
                extents.push((abs_start, abs_end, t.name.as_str()));
            }
        }

        extents.sort_unstable_by_key(|&(start, end, _)| (start, end));
        for pair in extents.windows(2) {
            let (s0, e0, n0) = pair[0];
            let (s1, _e1, n1) = pair[1];
            if e0 > s1 {
                return Err(gguf_err(format!(
                    "overlapping tensor extents: '{n0}' [{s0}..{e0}) overlaps '{n1}' starting at {s1}"
                )));
            }
        }

        fn ggml_dtype_from_u32(u: u32) -> Option<GgmlDType> {
            match u {
                0 => Some(GgmlDType::F32),
                1 => Some(GgmlDType::F16),
                2 => Some(GgmlDType::Q4_0),
                3 => Some(GgmlDType::Q4_1),
                6 => Some(GgmlDType::Q5_0),
                7 => Some(GgmlDType::Q5_1),
                8 => Some(GgmlDType::Q8_0),
                9 => Some(GgmlDType::Q8_1),
                10 => Some(GgmlDType::Q2K),
                11 => Some(GgmlDType::Q3K),
                12 => Some(GgmlDType::Q4K),
                13 => Some(GgmlDType::Q5K),
                14 => Some(GgmlDType::Q6K),
                15 => Some(GgmlDType::Q8K),
                30 => Some(GgmlDType::BF16),
                _ => None,
            }
        }

        fn read_u32<R: Read>(r: &mut R) -> CResult<u32> {
            let mut buf = [0u8; 4];
            r.read_exact(&mut buf)?;
            Ok(u32::from_le_bytes(buf))
        }

        fn read_u64<R: Read>(r: &mut R) -> CResult<u64> {
            let mut buf = [0u8; 8];
            r.read_exact(&mut buf)?;
            Ok(u64::from_le_bytes(buf))
        }

        fn check_header_pos<R: Seek>(r: &mut R, header_limit: u64) -> CResult<u64> {
            let pos = r.stream_position()?;
            if pos > header_limit {
                return Err(CandleError::Weights(format!(
                    "invalid GGUF header: header position {pos} exceeds limit {header_limit}"
                )));
            }
            Ok(pos)
        }

        fn read_bounded_string<R: Read + Seek>(r: &mut R, header_limit: u64) -> CResult<String> {
            let len = read_u64(r)?;
            if len > MAX_GGUF_STRING_BYTES {
                return Err(CandleError::Weights(format!(
                    "invalid GGUF header: string length {len} exceeds cap {MAX_GGUF_STRING_BYTES}"
                )));
            }
            let pos = check_header_pos(r, header_limit)?;
            let remaining = header_limit.saturating_sub(pos);
            if len > remaining {
                return Err(CandleError::Weights(format!(
            "invalid GGUF header: string length {len} exceeds remaining header bytes {remaining}"
        )));
            }
            let len_usize = usize::try_from(len).map_err(|_| {
                CandleError::Weights(format!(
                    "invalid GGUF header: string length {len} overflows usize"
                ))
            })?;
            let mut buf = vec![0u8; len_usize];
            r.read_exact(&mut buf)?;
            while buf.last() == Some(&0) {
                buf.pop();
            }
            Ok(String::from_utf8_lossy(&buf).into_owned())
        }

        fn read_alignment_value<R: Read>(r: &mut R, vtype: u32) -> CResult<u64> {
            let mut buf8 = [0u8; 8];
            match vtype {
                0 => {
                    r.read_exact(&mut buf8[..1])?;
                    Ok(u64::from(buf8[0]))
                }
                1 => {
                    r.read_exact(&mut buf8[..1])?;
                    let v = buf8[0] as i8;
                    u64::try_from(v)
                        .map_err(|_| CandleError::Weights("negative general.alignment".into()))
                }
                2 => {
                    r.read_exact(&mut buf8[..2])?;
                    Ok(u64::from(u16::from_le_bytes([buf8[0], buf8[1]])))
                }
                3 => {
                    r.read_exact(&mut buf8[..2])?;
                    let v = i16::from_le_bytes([buf8[0], buf8[1]]);
                    u64::try_from(v)
                        .map_err(|_| CandleError::Weights("negative general.alignment".into()))
                }
                4 => Ok(u64::from(read_u32(r)?)),
                5 => {
                    let v = read_u32(r)? as i32;
                    u64::try_from(v)
                        .map_err(|_| CandleError::Weights("negative general.alignment".into()))
                }
                10 => read_u64(r),
                11 => {
                    let v = read_u64(r)? as i64;
                    u64::try_from(v)
                        .map_err(|_| CandleError::Weights("negative general.alignment".into()))
                }
                other => Err(CandleError::Weights(format!(
                    "invalid GGUF header: unsupported general.alignment value type {other}"
                ))),
            }
        }

        fn primitive_value_size(vtype: u32) -> Option<u64> {
            match vtype {
                0 | 1 | 7 => Some(1),
                2 | 3 => Some(2),
                4..=6 => Some(4),
                10..=12 => Some(8),
                _ => None,
            }
        }

        fn charge_meta_alloc(used: &mut u64, bytes: u64, budget: u64) -> CResult<()> {
            let next = used.checked_add(bytes).ok_or_else(|| {
                CandleError::Weights(
                    "invalid GGUF header: metadata allocation arithmetic overflow".into(),
                )
            })?;
            if next > budget {
                return Err(CandleError::Weights(format!(
                    "invalid GGUF header: cumulative metadata allocation {next} exceeds budget {budget}"
                )));
            }
            *used = next;
            Ok(())
        }

        fn validate_gguf_string_array_and_byte_tokens<R: Read + Seek>(
            r: &mut R,
            vtype: u32,
            header_limit: u64,
            meta_alloc: &mut u64,
            budget: u64,
        ) -> CResult<u64> {
            if vtype != 9 {
                return Err(CandleError::Weights(format!(
                    "invalid GGUF header: tokenizer.ggml.tokens has type {vtype}, expected array (9)"
                )));
            }
            let elem_type = read_u32(r)?;
            if elem_type != 8 {
                return Err(CandleError::Weights(format!(
                    "invalid GGUF header: tokenizer.ggml.tokens element type {elem_type}, expected string (8)"
                )));
            }
            let count = read_u64(r)?;
            if count > MAX_GGUF_ARRAY_ELEMENTS {
                return Err(CandleError::Weights(format!(
                    "invalid GGUF header: array count {count} exceeds cap {MAX_GGUF_ARRAY_ELEMENTS}"
                )));
            }
            let min_total = count.checked_mul(8).ok_or_else(|| {
                CandleError::Weights("invalid GGUF header: array size overflow".into())
            })?;
            let pos = check_header_pos(r, header_limit)?;
            if min_total > header_limit.saturating_sub(pos) {
                return Err(CandleError::Weights(
                    "invalid GGUF header: array elements exceed header bounds".into(),
                ));
            }
            for _ in 0..count {
                let tok = read_bounded_string(r, header_limit)?;
                charge_meta_alloc(meta_alloc, (tok.len() as u64).saturating_add(24), budget)?;
                crate::tokenizer_gguf::SafeGgufVocabularyValidator::validate_byte_token(&tok)
                    .map_err(|e| CandleError::Weights(format!("invalid GGUF header: {e}")))?;
            }
            Ok(count)
        }

        fn validate_gguf_primitive_array<R: Read + Seek>(
            r: &mut R,
            vtype: u32,
            expected_elem_type: u32,
            key: &str,
            header_limit: u64,
            meta_alloc: &mut u64,
            budget: u64,
        ) -> CResult<u64> {
            if vtype != 9 {
                return Err(CandleError::Weights(format!(
                    "invalid GGUF header: {key} has type {vtype}, expected array (9)"
                )));
            }
            let elem_type = read_u32(r)?;
            if elem_type != expected_elem_type {
                return Err(CandleError::Weights(format!(
                    "invalid GGUF header: {key} element type {elem_type}, expected {expected_elem_type}"
                )));
            }
            let count = read_u64(r)?;
            if count > MAX_GGUF_ARRAY_ELEMENTS {
                return Err(CandleError::Weights(format!(
                    "invalid GGUF header: array count {count} exceeds cap {MAX_GGUF_ARRAY_ELEMENTS}"
                )));
            }
            let elem_sz = primitive_value_size(elem_type).unwrap_or(4);
            let total = count.checked_mul(elem_sz).ok_or_else(|| {
                CandleError::Weights("invalid GGUF header: array byte size overflow".into())
            })?;
            charge_meta_alloc(meta_alloc, total, budget)?;
            let pos = check_header_pos(r, header_limit)?;
            if total > header_limit.saturating_sub(pos) {
                return Err(CandleError::Weights(
                    "invalid GGUF header: array exceeds header bounds".into(),
                ));
            }
            r.seek(SeekFrom::Current(total as i64))?;
            Ok(count)
        }

        fn validate_gguf_int_array<R: Read + Seek>(
            r: &mut R,
            vtype: u32,
            key: &str,
            header_limit: u64,
            meta_alloc: &mut u64,
            budget: u64,
        ) -> CResult<u64> {
            if vtype != 9 {
                return Err(CandleError::Weights(format!(
                    "invalid GGUF header: {key} has type {vtype}, expected array (9)"
                )));
            }
            let elem_type = read_u32(r)?;
            if !matches!(elem_type, 4 | 5) {
                return Err(CandleError::Weights(format!(
                    "invalid GGUF header: {key} element type {elem_type}, expected i32/u32"
                )));
            }
            let count = read_u64(r)?;
            if count > MAX_GGUF_ARRAY_ELEMENTS {
                return Err(CandleError::Weights(format!(
                    "invalid GGUF header: array count {count} exceeds cap {MAX_GGUF_ARRAY_ELEMENTS}"
                )));
            }
            let total = count.checked_mul(4).ok_or_else(|| {
                CandleError::Weights("invalid GGUF header: array byte size overflow".into())
            })?;
            charge_meta_alloc(meta_alloc, total, budget)?;
            let pos = check_header_pos(r, header_limit)?;
            if total > header_limit.saturating_sub(pos) {
                return Err(CandleError::Weights(
                    "invalid GGUF header: array exceeds header bounds".into(),
                ));
            }
            r.seek(SeekFrom::Current(total as i64))?;
            Ok(count)
        }

        fn skip_metadata_value<R: Read + Seek>(
            r: &mut R,
            vtype: u32,
            depth: usize,
            header_limit: u64,
            meta_alloc: &mut u64,
            budget: u64,
        ) -> CResult<()> {
            if depth > MAX_GGUF_VALUE_DEPTH {
                return Err(CandleError::Weights(format!(
            "invalid GGUF header: metadata array nesting exceeds depth {MAX_GGUF_VALUE_DEPTH}"
        )));
            }
            if let Some(sz) = primitive_value_size(vtype) {
                charge_meta_alloc(meta_alloc, sz, budget)?;
                let pos = check_header_pos(r, header_limit)?;
                if sz > header_limit.saturating_sub(pos) {
                    return Err(CandleError::Weights(
                        "invalid GGUF header: truncated metadata value".into(),
                    ));
                }
                r.seek(SeekFrom::Current(sz as i64))?;
                return Ok(());
            }
            match vtype {
                8 => {
                    let len = read_u64(r)?;
                    if len > MAX_GGUF_STRING_BYTES {
                        return Err(CandleError::Weights(format!(
                    "invalid GGUF header: string length {len} exceeds cap {MAX_GGUF_STRING_BYTES}"
                )));
                    }
                    charge_meta_alloc(meta_alloc, len, budget)?;
                    let pos = check_header_pos(r, header_limit)?;
                    if len > header_limit.saturating_sub(pos) {
                        return Err(CandleError::Weights(
                            "invalid GGUF header: metadata string exceeds header bounds".into(),
                        ));
                    }
                    r.seek(SeekFrom::Current(len as i64))?;
                    Ok(())
                }
                9 => {
                    let elem_type = read_u32(r)?;
                    let count = read_u64(r)?;
                    if count > MAX_GGUF_ARRAY_ELEMENTS {
                        return Err(CandleError::Weights(format!(
                    "invalid GGUF header: array count {count} exceeds cap {MAX_GGUF_ARRAY_ELEMENTS}"
                )));
                    }
                    if let Some(elem_sz) = primitive_value_size(elem_type) {
                        let total = count.checked_mul(elem_sz).ok_or_else(|| {
                            CandleError::Weights(
                                "invalid GGUF header: array byte size overflow".into(),
                            )
                        })?;
                        charge_meta_alloc(meta_alloc, total, budget)?;
                        let pos = check_header_pos(r, header_limit)?;
                        if total > header_limit.saturating_sub(pos) {
                            return Err(CandleError::Weights(
                                "invalid GGUF header: array exceeds header bounds".into(),
                            ));
                        }
                        r.seek(SeekFrom::Current(total as i64))?;
                        return Ok(());
                    }
                    let pos = check_header_pos(r, header_limit)?;
                    let min_elem = match elem_type {
                        8 => 8u64,
                        9 => 12u64,
                        other => {
                            return Err(CandleError::Weights(format!(
                                "invalid GGUF header: unknown array element type {other}"
                            )))
                        }
                    };
                    let min_total = count.checked_mul(min_elem).ok_or_else(|| {
                        CandleError::Weights("invalid GGUF header: array size overflow".into())
                    })?;
                    if min_total > header_limit.saturating_sub(pos) {
                        return Err(CandleError::Weights(
                            "invalid GGUF header: array elements exceed header bounds".into(),
                        ));
                    }
                    for _ in 0..count {
                        skip_metadata_value(
                            r,
                            elem_type,
                            depth + 1,
                            header_limit,
                            meta_alloc,
                            budget,
                        )?;
                    }
                    Ok(())
                }
                other => Err(CandleError::Weights(format!(
                    "invalid GGUF header: unknown metadata value type {other}"
                ))),
            }
        }

        r.seek(SeekFrom::Start(0))?;
        Ok(ValidatedGgufHeader {
            version,
            tensor_count,
            metadata_kv_count,
            alignment,
            data_start,
            file_len,
            tensors,
        })
    }
}
