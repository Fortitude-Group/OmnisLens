//! A small GGUF writer for tests (T017). Included with `#[path]` by the tests that need it.
#![allow(dead_code)]

use omnis_lens_core::gguf::reader::MetaValue;

/// A value to write. Arrays carry their element type id so empty arrays stay typed.
pub enum W {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Arr(u32, Vec<W>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl W {
    pub fn s(v: &str) -> W {
        W::Str(v.to_string())
    }

    fn type_id(&self) -> u32 {
        match self {
            W::U8(_) => 0,
            W::I8(_) => 1,
            W::U16(_) => 2,
            W::I16(_) => 3,
            W::U32(_) => 4,
            W::I32(_) => 5,
            W::F32(_) => 6,
            W::Bool(_) => 7,
            W::Str(_) => 8,
            W::Arr(..) => 9,
            W::U64(_) => 10,
            W::I64(_) => 11,
            W::F64(_) => 12,
        }
    }

    fn write_payload(&self, o: &mut Vec<u8>) {
        match self {
            W::U8(v) => o.push(*v),
            W::I8(v) => o.extend(v.to_le_bytes()),
            W::U16(v) => o.extend(v.to_le_bytes()),
            W::I16(v) => o.extend(v.to_le_bytes()),
            W::U32(v) => o.extend(v.to_le_bytes()),
            W::I32(v) => o.extend(v.to_le_bytes()),
            W::F32(v) => o.extend(v.to_le_bytes()),
            W::Bool(v) => o.push(*v as u8),
            W::Str(s) => put_str(o, s),
            W::Arr(elem, items) => {
                o.extend(elem.to_le_bytes());
                o.extend((items.len() as u64).to_le_bytes());
                for i in items {
                    i.write_payload(o);
                }
            }
            W::U64(v) => o.extend(v.to_le_bytes()),
            W::I64(v) => o.extend(v.to_le_bytes()),
            W::F64(v) => o.extend(v.to_le_bytes()),
        }
    }

    /// What the reader should return for this value.
    pub fn expected(&self) -> MetaValue {
        use omnis_lens_core::gguf::reader::ValueType;
        match self {
            W::U8(v) => MetaValue::U8(*v),
            W::I8(v) => MetaValue::I8(*v),
            W::U16(v) => MetaValue::U16(*v),
            W::I16(v) => MetaValue::I16(*v),
            W::U32(v) => MetaValue::U32(*v),
            W::I32(v) => MetaValue::I32(*v),
            W::F32(v) => MetaValue::F32(*v),
            W::Bool(v) => MetaValue::Bool(*v),
            W::Str(s) => MetaValue::String(s.clone()),
            W::Arr(elem, items) => MetaValue::Array(
                ValueType::from_id(*elem).expect("valid element type"),
                items.iter().map(W::expected).collect(),
            ),
            W::U64(v) => MetaValue::U64(*v),
            W::I64(v) => MetaValue::I64(*v),
            W::F64(v) => MetaValue::F64(*v),
        }
    }
}

fn put_str(o: &mut Vec<u8>, s: &str) {
    o.extend((s.len() as u64).to_le_bytes());
    o.extend(s.as_bytes());
}

/// One tensor: name, ggml shape, ggml type id and its raw data.
pub struct Tensor {
    pub name: String,
    pub shape: Vec<u64>,
    pub ggml_type: u32,
    pub data: Vec<u8>,
}

/// Builds a GGUF file in memory.
pub struct Gguf {
    pub version: u32,
    pub kv: Vec<(String, W)>,
    pub tensors: Vec<Tensor>,
    pub alignment: u64,
}

impl Default for Gguf {
    fn default() -> Self {
        Gguf {
            version: 3,
            kv: Vec::new(),
            tensors: Vec::new(),
            alignment: 32,
        }
    }
}

impl Gguf {
    pub fn kv(mut self, key: &str, v: W) -> Self {
        self.kv.push((key.to_string(), v));
        self
    }

    /// Adds a tensor whose data is `n_bytes` of a repeating pattern.
    pub fn tensor(mut self, name: &str, shape: &[u64], ggml_type: u32, n_bytes: usize) -> Self {
        let data = (0..n_bytes).map(|i| (i % 251) as u8).collect();
        self.tensors.push(Tensor {
            name: name.to_string(),
            shape: shape.to_vec(),
            ggml_type,
            data,
        });
        self
    }

    /// Adds an F32 tensor holding `values`.
    pub fn f32_tensor(mut self, name: &str, shape: &[u64], values: &[f32]) -> Self {
        self.tensors.push(Tensor {
            name: name.to_string(),
            shape: shape.to_vec(),
            ggml_type: 0,
            data: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        });
        self
    }

    /// The bytes of the whole file. `header_only` stops after the tensor infos.
    pub fn build(&self, header_only: bool) -> Vec<u8> {
        let mut o = Vec::new();
        o.extend(b"GGUF");
        o.extend(self.version.to_le_bytes());
        o.extend((self.tensors.len() as u64).to_le_bytes());
        o.extend((self.kv.len() as u64).to_le_bytes());
        for (k, v) in &self.kv {
            put_str(&mut o, k);
            o.extend(v.type_id().to_le_bytes());
            v.write_payload(&mut o);
        }
        let a = self.alignment as usize;
        let mut offset = 0usize;
        let mut offsets = Vec::new();
        for t in &self.tensors {
            put_str(&mut o, &t.name);
            o.extend((t.shape.len() as u32).to_le_bytes());
            for d in &t.shape {
                o.extend(d.to_le_bytes());
            }
            o.extend(t.ggml_type.to_le_bytes());
            o.extend((offset as u64).to_le_bytes());
            offsets.push(offset);
            offset = (offset + t.data.len()).div_ceil(a) * a;
        }
        if header_only || self.tensors.is_empty() {
            return o;
        }
        o.resize(o.len().div_ceil(a) * a, 0);
        let base = o.len();
        for (t, off) in self.tensors.iter().zip(offsets) {
            o.resize(base + off, 0);
            o.extend(&t.data);
        }
        o
    }
}
