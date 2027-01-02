//! RFC 8785 JSON Canonicalization Scheme (JCS).

use std::fmt::Write as _;

use serde::de::{self, DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};
use serde::ser::{
    Error as SerError, Serialize, SerializeMap, SerializeSeq, SerializeStruct,
    SerializeStructVariant, SerializeTuple, SerializeTupleStruct, SerializeTupleVariant,
    Serializer,
};
use serde_json::Value;

use super::SigningError;

/// Canonicalize a [`serde_json::Value`] into deterministic UTF-8 bytes per RFC 8785.
pub fn canonicalize_jcs(value: &Value) -> Result<Vec<u8>, SigningError> {
    let mut out = Vec::new();
    write_jcs_value(value, &mut out)?;
    Ok(out)
}

/// Serialize a value to JSON (rejecting non-finite floats) and canonicalize it per RFC 8785.
pub fn to_jcs_bytes<T: Serialize>(value: &T) -> Result<Vec<u8>, SigningError> {
    let val = value
        .serialize(FiniteValueSerializer)
        .map_err(|e| match e {
            FiniteSerError::NonFinite => SigningError::JcsNonFiniteNumber,
            other @ FiniteSerError::Message(_) => SigningError::JsonSerialize(other.to_string()),
        })?;
    canonicalize_jcs(&val)
}

/// Parse raw JSON bytes into a [`serde_json::Value`], rejecting any duplicate object keys.
pub fn parse_json_no_duplicates(raw: &[u8]) -> Result<Value, SigningError> {
    let mut de = serde_json::Deserializer::from_slice(raw);
    let val = NoDupValueSeed
        .deserialize(&mut de)
        .map_err(map_no_dup_error)?;
    de.end().map_err(map_no_dup_error)?;
    Ok(val)
}

/// Parse raw JSON bytes (rejecting duplicate object keys) and canonicalize per RFC 8785.
pub fn canonicalize_jcs_raw(raw: &[u8]) -> Result<Vec<u8>, SigningError> {
    let val = parse_json_no_duplicates(raw)?;
    canonicalize_jcs(&val)
}

const DUP_KEY_PREFIX: &str = "__harmony_dup_key__:";

fn map_no_dup_error(err: serde_json::Error) -> SigningError {
    let msg = err.to_string();
    if let Some(rest) = msg.strip_prefix(DUP_KEY_PREFIX) {
        let key = rest.split(" at line ").next().unwrap_or(rest);
        return SigningError::DuplicateJsonKey(key.to_string());
    }
    SigningError::InvalidHeader(msg)
}

struct NoDupValueSeed;

impl<'de> DeserializeSeed<'de> for NoDupValueSeed {
    type Value = Value;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Value, D::Error> {
        deserializer.deserialize_any(NoDupVisitor)
    }
}

struct NoDupVisitor;

impl<'de> Visitor<'de> for NoDupVisitor {
    type Value = Value;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("any valid JSON value without duplicate object keys")
    }

    fn visit_bool<E: de::Error>(self, v: bool) -> Result<Value, E> {
        Ok(Value::Bool(v))
    }

    fn visit_i64<E: de::Error>(self, v: i64) -> Result<Value, E> {
        Ok(Value::from(v))
    }

    fn visit_u64<E: de::Error>(self, v: u64) -> Result<Value, E> {
        Ok(Value::from(v))
    }

    fn visit_f64<E: de::Error>(self, v: f64) -> Result<Value, E> {
        serde_json::Number::from_f64(v)
            .map(Value::Number)
            .ok_or_else(|| de::Error::custom("non-finite JSON number"))
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<Value, E> {
        Ok(Value::String(v.to_string()))
    }

    fn visit_unit<E: de::Error>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Value, A::Error> {
        let mut vec = Vec::new();
        while let Some(elem) = seq.next_element_seed(NoDupValueSeed)? {
            vec.push(elem);
        }
        Ok(Value::Array(vec))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Value, A::Error> {
        let mut obj = serde_json::Map::new();
        while let Some(key) = map.next_key::<String>()? {
            if obj.is_empty() && key == "$serde_json::private::Number" {
                let num_str: String = map.next_value()?;
                if map.next_key::<String>()?.is_some() {
                    return Err(de::Error::custom(
                        "unexpected extra key in serde_json arbitrary_precision number",
                    ));
                }
                if num_str.contains(['.', 'e', 'E']) {
                    let f: f64 = serde_json::from_str(&num_str)
                        .map_err(|_| de::Error::custom("non-finite JSON number"))?;
                    let num = serde_json::Number::from_f64(f)
                        .ok_or_else(|| de::Error::custom("non-finite JSON number"))?;
                    return Ok(Value::Number(num));
                }
                let num: serde_json::Number = num_str
                    .parse()
                    .map_err(|_| de::Error::custom("invalid JSON number"))?;
                return Ok(Value::Number(num));
            }
            if obj.contains_key(&key) {
                return Err(de::Error::custom(format!("{DUP_KEY_PREFIX}{key}")));
            }
            let val = map.next_value_seed(NoDupValueSeed)?;
            obj.insert(key, val);
        }
        Ok(Value::Object(obj))
    }
}

fn write_jcs_value(value: &Value, out: &mut Vec<u8>) -> Result<(), SigningError> {
    match value {
        Value::Null => out.extend_from_slice(b"null"),
        Value::Bool(true) => out.extend_from_slice(b"true"),
        Value::Bool(false) => out.extend_from_slice(b"false"),
        Value::Number(num) => write_jcs_number(num, out)?,
        Value::String(s) => write_jcs_string(s, out),
        Value::Array(arr) => {
            out.push(b'[');
            for (idx, item) in arr.iter().enumerate() {
                if idx > 0 {
                    out.push(b',');
                }
                write_jcs_value(item, out)?;
            }
            out.push(b']');
        }
        Value::Object(map) => {
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            entries.sort_by(|(a, _), (b, _)| a.encode_utf16().cmp(b.encode_utf16()));
            out.push(b'{');
            for (idx, (k, v)) in entries.into_iter().enumerate() {
                if idx > 0 {
                    out.push(b',');
                }
                write_jcs_string(k, out);
                out.push(b':');
                write_jcs_value(v, out)?;
            }
            out.push(b'}');
        }
    }
    Ok(())
}

fn write_jcs_string(s: &str, out: &mut Vec<u8>) {
    out.push(b'"');
    for ch in s.chars() {
        match ch {
            '"' => out.extend_from_slice(br#"\""#),
            '\\' => out.extend_from_slice(br"\\"),
            '\u{0008}' => out.extend_from_slice(br"\b"),
            '\u{0009}' => out.extend_from_slice(br"\t"),
            '\u{000A}' => out.extend_from_slice(br"\n"),
            '\u{000C}' => out.extend_from_slice(br"\f"),
            '\u{000D}' => out.extend_from_slice(br"\r"),
            c if (c as u32) < 0x20 => {
                let code = c as u8;
                let hex = b"0123456789abcdef";
                out.extend_from_slice(&[
                    b'\\',
                    b'u',
                    b'0',
                    b'0',
                    hex[(code >> 4) as usize],
                    hex[(code & 0x0f) as usize],
                ]);
            }
            c => {
                let mut utf8 = [0u8; 4];
                out.extend_from_slice(c.encode_utf8(&mut utf8).as_bytes());
            }
        }
    }
    out.push(b'"');
}

fn write_jcs_number(num: &serde_json::Number, out: &mut Vec<u8>) -> Result<(), SigningError> {
    if let Some(u) = num.as_u64() {
        let mut s = String::new();
        let _ = write!(&mut s, "{u}");
        out.extend_from_slice(s.as_bytes());
        return Ok(());
    }
    if let Some(i) = num.as_i64() {
        let mut s = String::new();
        let _ = write!(&mut s, "{i}");
        out.extend_from_slice(s.as_bytes());
        return Ok(());
    }
    let f = num.as_f64().ok_or(SigningError::JcsNonFiniteNumber)?;
    if !f.is_finite() {
        return Err(SigningError::JcsNonFiniteNumber);
    }
    if f == 0.0 {
        out.push(b'0');
        return Ok(());
    }

    let ryu_str =
        serde_json::to_string(&f).map_err(|e| SigningError::JsonSerialize(e.to_string()))?;
    format_ecmascript_number(&ryu_str, out)
}

fn format_ecmascript_number(ryu_str: &str, out: &mut Vec<u8>) -> Result<(), SigningError> {
    let (negative, rest) = match ryu_str.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, ryu_str),
    };
    if negative {
        out.push(b'-');
    }

    let (mantissa, exp10) = match rest.split_once(['e', 'E']) {
        Some((m, e)) => {
            let parsed_exp: isize = e
                .parse()
                .map_err(|err| SigningError::JsonSerialize(format!("bad exponent: {err}")))?;
            (m, parsed_exp)
        }
        None => (rest, 0),
    };

    let (int_part, frac_part) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let mut digits = String::with_capacity(int_part.len() + frac_part.len());
    digits.push_str(int_part);
    digits.push_str(frac_part);

    let leading_zeros = digits.bytes().take_while(|&b| b == b'0').count();
    let trimmed = digits[leading_zeros..].trim_end_matches('0');
    if trimmed.is_empty() {
        out.push(b'0');
        return Ok(());
    }

    let n = (int_part.len() as isize) + exp10 - (leading_zeros as isize);
    let k = trimmed.len() as isize;

    if k <= n && n <= 21 {
        out.extend_from_slice(trimmed.as_bytes());
        for _ in 0..(n - k) {
            out.push(b'0');
        }
    } else if 0 < n && n <= 21 {
        let split = n as usize;
        out.extend_from_slice(&trimmed.as_bytes()[..split]);
        out.push(b'.');
        out.extend_from_slice(&trimmed.as_bytes()[split..]);
    } else if -6 < n && n <= 0 {
        out.extend_from_slice(b"0.");
        for _ in 0..(-n) {
            out.push(b'0');
        }
        out.extend_from_slice(trimmed.as_bytes());
    } else {
        out.push(trimmed.as_bytes()[0]);
        if k > 1 {
            out.push(b'.');
            out.extend_from_slice(&trimmed.as_bytes()[1..]);
        }
        out.push(b'e');
        let exp = n - 1;
        if exp >= 0 {
            out.push(b'+');
        }
        let mut exp_buf = String::new();
        let _ = write!(&mut exp_buf, "{exp}");
        out.extend_from_slice(exp_buf.as_bytes());
    }
    Ok(())
}

#[derive(Debug)]
enum FiniteSerError {
    NonFinite,
    Message(String),
}

impl std::fmt::Display for FiniteSerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NonFinite => write!(f, "non-finite float"),
            Self::Message(m) => write!(f, "{m}"),
        }
    }
}

impl std::error::Error for FiniteSerError {}

impl SerError for FiniteSerError {
    fn custom<T: std::fmt::Display>(msg: T) -> Self {
        Self::Message(msg.to_string())
    }
}

struct FiniteValueSerializer;

impl Serializer for FiniteValueSerializer {
    type Ok = Value;
    type Error = FiniteSerError;
    type SerializeSeq = FiniteSeqSerializer;
    type SerializeTuple = FiniteSeqSerializer;
    type SerializeTupleStruct = FiniteSeqSerializer;
    type SerializeTupleVariant = FiniteVariantSeqSerializer;
    type SerializeMap = FiniteMapSerializer;
    type SerializeStruct = FiniteStructSerializer;
    type SerializeStructVariant = FiniteStructVariantSerializer;

    fn serialize_bool(self, v: bool) -> Result<Value, Self::Error> {
        Ok(Value::Bool(v))
    }
    fn serialize_i8(self, v: i8) -> Result<Value, Self::Error> {
        Ok(Value::from(v))
    }
    fn serialize_i16(self, v: i16) -> Result<Value, Self::Error> {
        Ok(Value::from(v))
    }
    fn serialize_i32(self, v: i32) -> Result<Value, Self::Error> {
        Ok(Value::from(v))
    }
    fn serialize_i64(self, v: i64) -> Result<Value, Self::Error> {
        Ok(Value::from(v))
    }
    fn serialize_u8(self, v: u8) -> Result<Value, Self::Error> {
        Ok(Value::from(v))
    }
    fn serialize_u16(self, v: u16) -> Result<Value, Self::Error> {
        Ok(Value::from(v))
    }
    fn serialize_u32(self, v: u32) -> Result<Value, Self::Error> {
        Ok(Value::from(v))
    }
    fn serialize_u64(self, v: u64) -> Result<Value, Self::Error> {
        Ok(Value::from(v))
    }
    fn serialize_f32(self, v: f32) -> Result<Value, Self::Error> {
        if !v.is_finite() {
            return Err(FiniteSerError::NonFinite);
        }
        serde_json::Number::from_f64(f64::from(v))
            .map(Value::Number)
            .ok_or(FiniteSerError::NonFinite)
    }
    fn serialize_f64(self, v: f64) -> Result<Value, Self::Error> {
        if !v.is_finite() {
            return Err(FiniteSerError::NonFinite);
        }
        serde_json::Number::from_f64(v)
            .map(Value::Number)
            .ok_or(FiniteSerError::NonFinite)
    }
    fn serialize_char(self, v: char) -> Result<Value, Self::Error> {
        Ok(Value::String(v.to_string()))
    }
    fn serialize_str(self, v: &str) -> Result<Value, Self::Error> {
        Ok(Value::String(v.to_string()))
    }
    fn serialize_bytes(self, v: &[u8]) -> Result<Value, Self::Error> {
        Ok(Value::Array(v.iter().map(|&b| Value::from(b)).collect()))
    }
    fn serialize_none(self) -> Result<Value, Self::Error> {
        Ok(Value::Null)
    }
    fn serialize_some<T: ?Sized + Serialize>(self, value: &T) -> Result<Value, Self::Error> {
        value.serialize(self)
    }
    fn serialize_unit(self) -> Result<Value, Self::Error> {
        Ok(Value::Null)
    }
    fn serialize_unit_struct(self, _name: &'static str) -> Result<Value, Self::Error> {
        Ok(Value::Null)
    }
    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
    ) -> Result<Value, Self::Error> {
        Ok(Value::String(variant.to_string()))
    }
    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        value: &T,
    ) -> Result<Value, Self::Error> {
        value.serialize(self)
    }
    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        value: &T,
    ) -> Result<Value, Self::Error> {
        let mut map = serde_json::Map::new();
        map.insert(variant.to_string(), value.serialize(Self)?);
        Ok(Value::Object(map))
    }
    fn serialize_seq(self, len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
        Ok(FiniteSeqSerializer {
            vec: Vec::with_capacity(len.unwrap_or(0)),
        })
    }
    fn serialize_tuple(self, len: usize) -> Result<Self::SerializeTuple, Self::Error> {
        self.serialize_seq(Some(len))
    }
    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        len: usize,
    ) -> Result<Self::SerializeTupleStruct, Self::Error> {
        self.serialize_seq(Some(len))
    }
    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        len: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        Ok(FiniteVariantSeqSerializer {
            name: variant.to_string(),
            vec: Vec::with_capacity(len),
        })
    }
    fn serialize_map(self, _len: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
        Ok(FiniteMapSerializer {
            map: serde_json::Map::new(),
            next_key: None,
        })
    }
    fn serialize_struct(
        self,
        name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        Ok(FiniteStructSerializer {
            map: serde_json::Map::new(),
            is_arbitrary_precision_number: name == "$serde_json::private::Number",
            arbitrary_number: None,
        })
    }
    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        Ok(FiniteStructVariantSerializer {
            name: variant.to_string(),
            map: serde_json::Map::new(),
        })
    }
}

struct FiniteSeqSerializer {
    vec: Vec<Value>,
}

impl SerializeSeq for FiniteSeqSerializer {
    type Ok = Value;
    type Error = FiniteSerError;
    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        self.vec.push(value.serialize(FiniteValueSerializer)?);
        Ok(())
    }
    fn end(self) -> Result<Value, Self::Error> {
        Ok(Value::Array(self.vec))
    }
}

impl SerializeTuple for FiniteSeqSerializer {
    type Ok = Value;
    type Error = FiniteSerError;
    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        SerializeSeq::serialize_element(self, value)
    }
    fn end(self) -> Result<Value, Self::Error> {
        SerializeSeq::end(self)
    }
}

impl SerializeTupleStruct for FiniteSeqSerializer {
    type Ok = Value;
    type Error = FiniteSerError;
    fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        SerializeSeq::serialize_element(self, value)
    }
    fn end(self) -> Result<Value, Self::Error> {
        SerializeSeq::end(self)
    }
}

struct FiniteVariantSeqSerializer {
    name: String,
    vec: Vec<Value>,
}

impl SerializeTupleVariant for FiniteVariantSeqSerializer {
    type Ok = Value;
    type Error = FiniteSerError;
    fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        self.vec.push(value.serialize(FiniteValueSerializer)?);
        Ok(())
    }
    fn end(self) -> Result<Value, Self::Error> {
        let mut map = serde_json::Map::new();
        map.insert(self.name, Value::Array(self.vec));
        Ok(Value::Object(map))
    }
}

struct FiniteMapSerializer {
    map: serde_json::Map<String, Value>,
    next_key: Option<String>,
}

impl SerializeMap for FiniteMapSerializer {
    type Ok = Value;
    type Error = FiniteSerError;
    fn serialize_key<T: ?Sized + Serialize>(&mut self, key: &T) -> Result<(), Self::Error> {
        match key.serialize(FiniteValueSerializer)? {
            Value::String(s) => {
                self.next_key = Some(s);
                Ok(())
            }
            _ => Err(FiniteSerError::Message(
                "map key must be a string".to_string(),
            )),
        }
    }
    fn serialize_value<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        let key = self.next_key.take().ok_or_else(|| {
            FiniteSerError::Message("serialize_value called before serialize_key".to_string())
        })?;
        self.map
            .insert(key, value.serialize(FiniteValueSerializer)?);
        Ok(())
    }
    fn end(self) -> Result<Value, Self::Error> {
        Ok(Value::Object(self.map))
    }
}

struct FiniteStructSerializer {
    map: serde_json::Map<String, Value>,
    is_arbitrary_precision_number: bool,
    arbitrary_number: Option<serde_json::Number>,
}

impl SerializeStruct for FiniteStructSerializer {
    type Ok = Value;
    type Error = FiniteSerError;
    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        if self.is_arbitrary_precision_number && key == "$serde_json::private::Number" {
            let val = value.serialize(FiniteValueSerializer)?;
            let Value::String(s) = val else {
                return Err(FiniteSerError::Message(
                    "expected string for arbitrary_precision number".to_string(),
                ));
            };
            let num: serde_json::Number = s
                .parse()
                .map_err(|e| FiniteSerError::Message(format!("invalid JSON number: {e}")))?;
            if num.as_u64().is_none()
                && num.as_i64().is_none()
                && !num.as_f64().is_some_and(f64::is_finite)
            {
                return Err(FiniteSerError::NonFinite);
            }
            self.arbitrary_number = Some(num);
            return Ok(());
        }
        self.map
            .insert(key.to_string(), value.serialize(FiniteValueSerializer)?);
        Ok(())
    }
    fn end(self) -> Result<Value, Self::Error> {
        if let Some(num) = self.arbitrary_number {
            return Ok(Value::Number(num));
        }
        Ok(Value::Object(self.map))
    }
}

struct FiniteStructVariantSerializer {
    name: String,
    map: serde_json::Map<String, Value>,
}

impl SerializeStructVariant for FiniteStructVariantSerializer {
    type Ok = Value;
    type Error = FiniteSerError;
    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        self.map
            .insert(key.to_string(), value.serialize(FiniteValueSerializer)?);
        Ok(())
    }
    fn end(self) -> Result<Value, Self::Error> {
        let mut outer = serde_json::Map::new();
        outer.insert(self.name, Value::Object(self.map));
        Ok(Value::Object(outer))
    }
}

#[cfg(test)]
#[path = "jcs_tests.rs"]
mod tests;
