use serde::Serialize;
use serde_json::json;

use super::{canonicalize_jcs, to_jcs_bytes};
use crate::signing::SigningError;

#[test]
fn jcs_primitives_and_numbers_rfc8785() {
    assert_eq!(canonicalize_jcs(&json!(null)).unwrap(), b"null");
    assert_eq!(canonicalize_jcs(&json!(true)).unwrap(), b"true");
    assert_eq!(canonicalize_jcs(&json!(false)).unwrap(), b"false");
    assert_eq!(canonicalize_jcs(&json!(0)).unwrap(), b"0");
    assert_eq!(canonicalize_jcs(&json!(-0.0)).unwrap(), b"0");
    assert_eq!(canonicalize_jcs(&json!(100.0)).unwrap(), b"100");
    assert_eq!(canonicalize_jcs(&json!(-42)).unwrap(), b"-42");
    assert_eq!(
        canonicalize_jcs(&json!(i64::MIN)).unwrap(),
        i64::MIN.to_string().as_bytes()
    );
    assert_eq!(
        canonicalize_jcs(&json!(u64::MAX)).unwrap(),
        u64::MAX.to_string().as_bytes()
    );

    // RFC 8785 §3.2.2.3 ECMAScript Number::toString boundary cases
    assert_eq!(canonicalize_jcs(&json!(1e-6)).unwrap(), b"0.000001");
    assert_eq!(canonicalize_jcs(&json!(1e-7)).unwrap(), b"1e-7");
    assert_eq!(canonicalize_jcs(&json!(-1e-6)).unwrap(), b"-0.000001");
    assert_eq!(canonicalize_jcs(&json!(-1e-7)).unwrap(), b"-1e-7");
    assert_eq!(
        canonicalize_jcs(&json!(1e20_f64)).unwrap(),
        b"100000000000000000000"
    );
    assert_eq!(canonicalize_jcs(&json!(1e21_f64)).unwrap(), b"1e+21");
    assert_eq!(canonicalize_jcs(&json!(1.5e21_f64)).unwrap(), b"1.5e+21");
    assert_eq!(
        canonicalize_jcs(&json!(333_333_333.333_333_3)).unwrap(),
        b"333333333.3333333"
    );
    assert_eq!(
        super::canonicalize_jcs_raw(b"333333333.33333329").unwrap(),
        b"333333333.33333325"
    );
    assert_eq!(canonicalize_jcs(&json!(1.23e-5)).unwrap(), b"0.0000123");
    assert_eq!(canonicalize_jcs(&json!(1.23e5)).unwrap(), b"123000");
    assert_eq!(canonicalize_jcs(&json!(1.23e-10)).unwrap(), b"1.23e-10");
}

#[test]
fn jcs_utf16_key_sorting_rfc8785_section_3_2_3() {
    // \u{10000} encodes in UTF-16 as surrogate pair [0xD800, 0xDC00],
    // which MUST sort before \u{E000} ([0xE000]) in UTF-16 code-unit order.
    let val = json!({
        "\u{E000}": 1,
        "\u{10000}": 2,
        "\u{F900}": 3,
        "a": 4,
        "B": 5,
        "": 0
    });
    let canonical = String::from_utf8(canonicalize_jcs(&val).unwrap()).unwrap();
    assert_eq!(
        canonical,
        "{\"\":0,\"B\":5,\"a\":4,\"\u{10000}\":2,\"\u{E000}\":1,\"\u{F900}\":3}"
    );
}

#[test]
fn jcs_string_escaping_rfc8785_section_3_2_2_2() {
    let val = json!({
        "s": "a\"b\\c/d\u{0008}\u{000C}\n\r\t\u{0000}\u{001F}é🚀"
    });
    let canonical = String::from_utf8(canonicalize_jcs(&val).unwrap()).unwrap();
    assert_eq!(canonical, r#"{"s":"a\"b\\c/d\b\f\n\r\t\u0000\u001fé🚀"}"#);
}

#[test]
fn jcs_nested_arrays_and_objects() {
    let val = json!({
        "z": [true, null, {"b": 2, "a": 1}],
        "a": []
    });
    let canonical = String::from_utf8(canonicalize_jcs(&val).unwrap()).unwrap();
    assert_eq!(canonical, r#"{"a":[],"z":[true,null,{"a":1,"b":2}]}"#);
}

#[test]
fn jcs_to_jcs_bytes_covers_all_rust_serde_types() {
    use std::collections::BTreeMap;

    #[derive(Serialize)]
    struct UnitStruct;

    #[derive(Serialize)]
    struct NewtypeStruct(u16);

    #[derive(Serialize)]
    struct TupleStruct(u8, i8);

    #[derive(Serialize)]
    enum SampleEnum {
        Unit,
        Newtype(i16),
        Tuple(i32, u32),
        Struct { flag: bool },
    }

    #[derive(Serialize)]
    struct AllTypes {
        b: bool,
        i8v: i8,
        i16v: i16,
        i32v: i32,
        i64v: i64,
        u8v: u8,
        u16v: u16,
        u32v: u32,
        u64v: u64,
        f32v: f32,
        f64v: f64,
        ch: char,
        none_v: Option<u8>,
        some_v: Option<u8>,
        unit: (),
        unit_s: UnitStruct,
        newtype_s: NewtypeStruct,
        tuple_s: TupleStruct,
        tup: (u8, bool),
        e_unit: SampleEnum,
        e_newtype: SampleEnum,
        e_tuple: SampleEnum,
        e_struct: SampleEnum,
        map: BTreeMap<String, u8>,
        bytes: serde_bytes_wrapper::Bytes,
    }

    mod serde_bytes_wrapper {
        use serde::{Serialize, Serializer};
        pub struct Bytes(pub &'static [u8]);
        impl Serialize for Bytes {
            fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                s.serialize_bytes(self.0)
            }
        }
    }

    let mut map = BTreeMap::new();
    map.insert("k".to_string(), 7);

    let sample = AllTypes {
        b: true,
        i8v: -1,
        i16v: -2,
        i32v: -3,
        i64v: -4,
        u8v: 1,
        u16v: 2,
        u32v: 3,
        u64v: 4,
        f32v: 1.5,
        f64v: 2.5,
        ch: 'z',
        none_v: None,
        some_v: Some(9),
        unit: (),
        unit_s: UnitStruct,
        newtype_s: NewtypeStruct(12),
        tuple_s: TupleStruct(3, -4),
        tup: (5, false),
        e_unit: SampleEnum::Unit,
        e_newtype: SampleEnum::Newtype(-10),
        e_tuple: SampleEnum::Tuple(-20, 20),
        e_struct: SampleEnum::Struct { flag: true },
        map,
        bytes: serde_bytes_wrapper::Bytes(&[1, 2]),
    };

    let bytes = to_jcs_bytes(&sample).unwrap();
    let parsed: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(parsed["f32v"], 1.5);
    assert_eq!(parsed["bytes"], serde_json::json!([1, 2]));

    // f32 NaN rejected
    #[derive(Serialize)]
    struct BadF32 {
        v: f32,
    }
    assert_eq!(
        to_jcs_bytes(&BadF32 { v: f32::NAN }),
        Err(SigningError::JcsNonFiniteNumber)
    );

    // Non-string map key rejected
    let mut bad_map = BTreeMap::new();
    bad_map.insert(1u8, 2u8);
    assert!(matches!(
        to_jcs_bytes(&bad_map),
        Err(SigningError::JsonSerialize(_))
    ));

    // Custom serde error propagates cleanly
    struct CustomErr;
    impl Serialize for CustomErr {
        fn serialize<S: serde::Serializer>(&self, _s: S) -> Result<S::Ok, S::Error> {
            Err(serde::ser::Error::custom("custom boom"))
        }
    }
    assert_eq!(
        to_jcs_bytes(&CustomErr),
        Err(SigningError::JsonSerialize("custom boom".to_string()))
    );
}

#[test]
fn jcs_rejects_non_finite_floats() {
    #[derive(Serialize)]
    struct Bad {
        x: f64,
    }
    assert_eq!(
        to_jcs_bytes(&Bad { x: f64::NAN }),
        Err(SigningError::JcsNonFiniteNumber)
    );
    assert_eq!(
        to_jcs_bytes(&Bad { x: f64::INFINITY }),
        Err(SigningError::JcsNonFiniteNumber)
    );
    assert_eq!(
        to_jcs_bytes(&Bad {
            x: f64::NEG_INFINITY
        }),
        Err(SigningError::JcsNonFiniteNumber)
    );
}

#[test]
fn jcs_raw_rejects_duplicate_keys_and_canonicalizes_nested_values() {
    use super::canonicalize_jcs_raw;

    let ok_raw = br#"{"b":[true,null,-5,1.5,{"y":"ok","x":10}],"a":0}"#;
    let canonical = canonicalize_jcs_raw(ok_raw).unwrap();
    assert_eq!(
        canonical,
        br#"{"a":0,"b":[true,null,-5,1.5,{"x":10,"y":"ok"}]}"#
    );

    // Top-level duplicate key
    assert_eq!(
        canonicalize_jcs_raw(br#"{"a":1,"a":2}"#),
        Err(SigningError::DuplicateJsonKey("a".to_string()))
    );

    // Nested duplicate key
    assert_eq!(
        canonicalize_jcs_raw(br#"{"outer":[{"k":1,"k":2}]}"#),
        Err(SigningError::DuplicateJsonKey("k".to_string()))
    );

    // Trailing garbage rejected
    assert!(matches!(
        canonicalize_jcs_raw(br#"{"a":1} trailing"#),
        Err(SigningError::InvalidHeader(_))
    ));
}

#[test]
fn jcs_workspace_arbitrary_precision_floats_and_nested_maps() {
    assert_eq!(to_jcs_bytes(&1.5_f64).unwrap(), b"1.5");
    assert_eq!(to_jcs_bytes(&serde_json::json!(1.5_f64)).unwrap(), b"1.5");
    assert_eq!(
        to_jcs_bytes(&serde_json::json!({"b": 1.5_f64, "a": -0.0_f64})).unwrap(),
        br#"{"a":0,"b":1.5}"#
    );
    assert_eq!(
        to_jcs_bytes(&f64::NAN),
        Err(SigningError::JcsNonFiniteNumber)
    );
    assert_eq!(
        to_jcs_bytes(&f64::INFINITY),
        Err(SigningError::JcsNonFiniteNumber)
    );
    assert_eq!(
        super::canonicalize_jcs_raw(br#"{"b":1.5,"a":-0.0}"#).unwrap(),
        br#"{"a":0,"b":1.5}"#
    );
}
