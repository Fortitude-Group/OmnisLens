//! GGUF v2/v3 reader (T017).
//!
//! [`GgufHeader::parse`] reads the header, every metadata key/value and the tensor infos from a
//! byte slice, so it works the same in WASM (the caller holds the bytes) and natively.
//! [`GgufFile::open`] memory-maps a file through `memmap2` (or [`GgufFile::from_bytes`] takes
//! bytes already in memory) and checks that every tensor's bytes are inside it. Errors are [`Error::BadFile`], naming the file and the problem.
//!
//! Layout (little-endian): `"GGUF"`, `u32 version`, `u64 n_tensors`, `u64 n_kv`, then the
//! key/values, then per tensor `string name, u32 n_dims, u64 dims[n_dims], u32 ggml_type,
//! u64 offset`; tensor data starts at the next multiple of `general.alignment` (default 32).

use std::collections::HashMap;

use crate::gguf::quant::GgmlType;
pub use crate::gguf::value::{MetaValue, ValueType};
use crate::{Error, Result};

/// The four magic bytes every GGUF file starts with.
pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";
/// Alignment of the tensor data section when `general.alignment` is absent.
pub const DEFAULT_ALIGNMENT: u64 = 32;
/// ggml supports at most four dimensions per tensor.
pub const MAX_DIMS: u32 = 4;
/// Most elements one metadata array may hold. Real files top out near 300k (a vocabulary);
/// each element costs about 32 bytes in memory, so this bounds one array to about 64 MiB.
pub const MAX_ARRAY_LEN: u64 = 1 << 21;
/// Most metadata array elements in the whole header, nested arrays included (about 128 MiB).
pub const MAX_ARRAY_ELEMENTS: u64 = 1 << 22;
/// Largest capacity reserved up front from a count in the file; bigger counts grow as they go.
const MAX_RESERVE: u64 = 1 << 16;

fn reserve(n: u64) -> usize {
    n.min(MAX_RESERVE) as usize
}

/// One tensor's description. `offset` is relative to the start of the data section.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorInfo {
    pub name: String,
    /// ggml order: `shape[0]` is the contiguous (row) dimension.
    pub shape: Vec<u64>,
    pub ggml_type: GgmlType,
    pub offset: u64,
    pub n_bytes: u64,
}

impl TensorInfo {
    pub fn n_elements(&self) -> u64 {
        self.shape.iter().product()
    }
}

/// Everything before the tensor data: version, metadata and tensor infos.
#[derive(Debug, Clone)]
pub struct GgufHeader {
    /// The file name or label used in error messages.
    pub path: String,
    pub version: u32,
    /// Metadata in file order.
    pub metadata: Vec<(String, MetaValue)>,
    pub tensors: Vec<TensorInfo>,
    pub alignment: u64,
    /// Absolute byte offset where the tensor data section starts.
    pub data_offset: u64,
    meta_index: HashMap<String, usize>,
    tensor_index: HashMap<String, usize>,
}

impl GgufHeader {
    /// Parses a GGUF header from `bytes`. Tensor data need not be present (header-only files
    /// parse); [`GgufHeader::check_data`] checks it against a file length.
    pub fn parse(path: &str, bytes: &[u8]) -> Result<Self> {
        let mut c = Cursor {
            b: bytes,
            pos: 0,
            path,
            array_elements: 0,
        };
        let magic = c.take(4, "the magic bytes")?;
        if magic != GGUF_MAGIC {
            return Err(c.bad(format!(
                "not a GGUF file: magic is {magic:02x?}, expected \"GGUF\""
            )));
        }
        let version = c.u32("the version")?;
        if version != 2 && version != 3 {
            return Err(c.bad(format!("GGUF version {version} is not supported (2 or 3 only)")));
        }
        let n_tensors = c.u64("the tensor count")?;
        let n_kv = c.u64("the metadata count")?;
        c.check_count(n_kv, 9, "metadata entries")?;
        c.check_count(n_tensors, 24, "tensor infos")?;

        let mut metadata = Vec::with_capacity(reserve(n_kv));
        let mut meta_index = HashMap::with_capacity(reserve(n_kv));
        for _ in 0..n_kv {
            let key = c.string("a metadata key")?;
            let ty = c.value_type(&key)?;
            let value = c.value(ty, &key, 0)?;
            if meta_index.insert(key.clone(), metadata.len()).is_some() {
                return Err(c.bad(format!("duplicate metadata key {key}")));
            }
            metadata.push((key, value));
        }

        let alignment = match metadata.iter().find(|(k, _)| k == "general.alignment") {
            None => DEFAULT_ALIGNMENT,
            Some((_, v)) => match v.as_u64() {
                Some(a) if a > 0 && a.is_power_of_two() => a,
                _ => return Err(c.bad(format!("general.alignment {v:?} is not a power of two"))),
            },
        };

        let mut tensors = Vec::with_capacity(reserve(n_tensors));
        let mut tensor_index = HashMap::with_capacity(reserve(n_tensors));
        for _ in 0..n_tensors {
            let t = c.tensor_info(alignment)?;
            if tensor_index.insert(t.name.clone(), tensors.len()).is_some() {
                return Err(c.bad(format!("duplicate tensor name {}", t.name)));
            }
            tensors.push(t);
        }
        let data_offset = (c.pos as u64).div_ceil(alignment) * alignment;
        Ok(GgufHeader {
            path: path.to_string(),
            version,
            metadata,
            tensors,
            alignment,
            data_offset,
            meta_index,
            tensor_index,
        })
    }

    pub fn get(&self, key: &str) -> Option<&MetaValue> {
        self.meta_index.get(key).map(|&i| &self.metadata[i].1)
    }

    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.get(key).and_then(MetaValue::as_u64)
    }

    pub fn get_f64(&self, key: &str) -> Option<f64> {
        self.get(key).and_then(MetaValue::as_f64)
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(MetaValue::as_str)
    }

    /// `general.architecture`, if present.
    pub fn architecture(&self) -> Option<&str> {
        self.get_str("general.architecture")
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor_index.get(name).map(|&i| &self.tensors[i])
    }

    /// Bytes the data section needs: the end of the furthest tensor. Parsing already checked
    /// that no tensor's end overflows; this saturates rather than trusting that.
    pub fn data_len(&self) -> u64 {
        self.tensors
            .iter()
            .map(|t| t.offset.saturating_add(t.n_bytes))
            .max()
            .unwrap_or(0)
    }

    /// Checks every tensor lies inside a file of `file_len` bytes.
    pub fn check_data(&self, file_len: u64) -> Result<()> {
        let need = self.data_offset.checked_add(self.data_len()).ok_or_else(|| {
            bad(
                &self.path,
                "corrupt: tensor data runs past the largest possible file".into(),
            )
        })?;
        if need > file_len {
            let t = self
                .tensors
                .iter()
                .max_by_key(|t| t.offset.saturating_add(t.n_bytes))
                .map(|t| t.name.as_str())
                .unwrap_or("?");
            return Err(bad(
                &self.path,
                format!("truncated: tensor data needs {need} bytes (up to tensor {t}), file has {file_len}"),
            ));
        }
        Ok(())
    }

    /// The bytes of tensor `t` inside `file` (the whole file's bytes).
    pub fn tensor_bytes<'a>(&self, file: &'a [u8], t: &TensorInfo) -> Result<&'a [u8]> {
        let end = self
            .data_offset
            .checked_add(t.offset)
            .and_then(|start| start.checked_add(t.n_bytes));
        let Some(end) = end.filter(|&e| e <= file.len() as u64) else {
            return Err(bad(
                &self.path,
                format!(
                    "truncated: tensor {} at offset {} ({} bytes) ends past the file's {} bytes",
                    t.name,
                    t.offset,
                    t.n_bytes,
                    file.len()
                ),
            ));
        };
        let start = end - t.n_bytes;
        Ok(&file[start as usize..end as usize])
    }
}

/// The bytes behind a [`GgufFile`]: a memory map natively, or bytes the caller handed over
/// (WASM, where there is no file system).
enum Backing {
    #[cfg(not(target_arch = "wasm32"))]
    Map(memmap2::Mmap),
    Owned(Vec<u8>),
}

impl std::ops::Deref for Backing {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Backing::Map(m) => m,
            Backing::Owned(v) => v,
        }
    }
}

/// A GGUF file: memory-mapped from disk natively, or held in memory ([`GgufFile::from_bytes`]).
pub struct GgufFile {
    pub header: GgufHeader,
    map: Backing,
}

impl GgufFile {
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let path = path.as_ref();
        let label = path.display().to_string();
        let file = std::fs::File::open(path).map_err(|e| bad(&label, format!("cannot open: {e}")))?;
        // SAFETY: the map is read-only. Changing a model file while it is loaded is not supported,
        // as with every mmap-based loader (llama.cpp included).
        let map =
            unsafe { memmap2::Mmap::map(&file) }.map_err(|e| bad(&label, format!("cannot map: {e}")))?;
        let header = GgufHeader::parse(&label, &map)?;
        header.check_data(map.len() as u64)?;
        Ok(GgufFile {
            header,
            map: Backing::Map(map),
        })
    }

    /// A GGUF held in memory (the browser fetched or read it); `label` names it in errors.
    pub fn from_bytes(label: &str, bytes: Vec<u8>) -> Result<Self> {
        let header = GgufHeader::parse(label, &bytes)?;
        header.check_data(bytes.len() as u64)?;
        Ok(GgufFile {
            header,
            map: Backing::Owned(bytes),
        })
    }

    /// The whole file.
    pub fn bytes(&self) -> &[u8] {
        &self.map
    }

    /// The raw bytes of the named tensor.
    pub fn tensor_data(&self, name: &str) -> Result<&[u8]> {
        let t = self
            .header
            .tensor(name)
            .ok_or_else(|| bad(&self.header.path, format!("no tensor named {name}")))?;
        self.header.tensor_bytes(&self.map, t)
    }

    pub fn size_bytes(&self) -> u64 {
        self.map.len() as u64
    }
}

fn bad(path: &str, problem: String) -> Error {
    Error::BadFile {
        path: path.to_string(),
        problem,
    }
}

/// Arrays nest at most this deep; real files use one level.
const MAX_NESTING: u32 = 8;

struct Cursor<'a> {
    b: &'a [u8],
    pos: usize,
    path: &'a str,
    /// Metadata array elements read so far, checked against [`MAX_ARRAY_ELEMENTS`].
    array_elements: u64,
}

impl<'a> Cursor<'a> {
    fn bad(&self, problem: String) -> Error {
        bad(self.path, problem)
    }

    fn take(&mut self, n: u64, what: &str) -> Result<&'a [u8]> {
        let left = (self.b.len() - self.pos) as u64;
        if n > left {
            return Err(self.bad(format!(
                "truncated at byte {} reading {what}: needs {n} bytes, {left} left",
                self.pos
            )));
        }
        let s = &self.b[self.pos..self.pos + n as usize];
        self.pos += n as usize;
        Ok(s)
    }

    /// Refuses counts that cannot fit in the bytes left (each item takes `min_bytes`), so a
    /// corrupt count cannot trigger a huge allocation.
    fn check_count(&self, n: u64, min_bytes: u64, what: &str) -> Result<()> {
        let left = (self.b.len() - self.pos) as u64;
        if n.saturating_mul(min_bytes) > left {
            return Err(self.bad(format!(
                "truncated or corrupt: {n} {what} cannot fit in the {left} bytes left at byte {}",
                self.pos
            )));
        }
        Ok(())
    }

    fn arr<const N: usize>(&mut self, what: &str) -> Result<[u8; N]> {
        let s = self.take(N as u64, what)?;
        Ok(s.try_into().expect("take returned N bytes"))
    }

    fn u32(&mut self, what: &str) -> Result<u32> {
        Ok(u32::from_le_bytes(self.arr(what)?))
    }

    fn u64(&mut self, what: &str) -> Result<u64> {
        Ok(u64::from_le_bytes(self.arr(what)?))
    }

    fn string(&mut self, what: &str) -> Result<String> {
        let at = self.pos;
        let n = self.u64(what)?;
        let s = self.take(n, what)?;
        String::from_utf8(s.to_vec()).map_err(|_| self.bad(format!("{what} at byte {at} is not valid UTF-8")))
    }

    fn value_type(&mut self, key: &str) -> Result<ValueType> {
        let at = self.pos;
        let id = self.u32(&format!("the type of {key}"))?;
        ValueType::from_id(id)
            .ok_or_else(|| self.bad(format!("unknown metadata value type {id} for {key} at byte {at}")))
    }

    fn value(&mut self, ty: ValueType, key: &str, depth: u32) -> Result<MetaValue> {
        let what = key;
        Ok(match ty {
            ValueType::U8 => MetaValue::U8(self.arr::<1>(what)?[0]),
            ValueType::I8 => MetaValue::I8(i8::from_le_bytes(self.arr(what)?)),
            ValueType::U16 => MetaValue::U16(u16::from_le_bytes(self.arr(what)?)),
            ValueType::I16 => MetaValue::I16(i16::from_le_bytes(self.arr(what)?)),
            ValueType::U32 => MetaValue::U32(self.u32(what)?),
            ValueType::I32 => MetaValue::I32(i32::from_le_bytes(self.arr(what)?)),
            ValueType::F32 => MetaValue::F32(f32::from_le_bytes(self.arr(what)?)),
            ValueType::Bool => {
                let at = self.pos;
                match self.arr::<1>(what)?[0] {
                    0 => MetaValue::Bool(false),
                    1 => MetaValue::Bool(true),
                    b => return Err(self.bad(format!("bool {key} at byte {at} has value {b}"))),
                }
            }
            ValueType::String => MetaValue::String(self.string(what)?),
            ValueType::U64 => MetaValue::U64(self.u64(what)?),
            ValueType::I64 => MetaValue::I64(i64::from_le_bytes(self.arr(what)?)),
            ValueType::F64 => MetaValue::F64(f64::from_le_bytes(self.arr(what)?)),
            ValueType::Array => {
                if depth >= MAX_NESTING {
                    return Err(self.bad(format!("array {key} nests deeper than {MAX_NESTING}")));
                }
                let elem = self.value_type(key)?;
                let n = self.u64(what)?;
                self.check_count(n, elem_min_bytes(elem), &format!("elements of {key}"))?;
                self.array_elements = self.array_elements.saturating_add(n);
                if n > MAX_ARRAY_LEN || self.array_elements > MAX_ARRAY_ELEMENTS {
                    return Err(self.bad(format!(
                        "array {key} has {n} elements; metadata arrays are limited to {MAX_ARRAY_LEN} each and {MAX_ARRAY_ELEMENTS} in all"
                    )));
                }
                let mut items = Vec::with_capacity(reserve(n));
                for _ in 0..n {
                    items.push(self.value(elem, key, depth + 1)?);
                }
                MetaValue::Array(elem, items)
            }
        })
    }

    fn tensor_info(&mut self, alignment: u64) -> Result<TensorInfo> {
        let name = self.string("a tensor name")?;
        let n_dims = self.u32(&format!("the dimension count of {name}"))?;
        if n_dims == 0 || n_dims > MAX_DIMS {
            return Err(self.bad(format!("tensor {name} has {n_dims} dimensions (1 to {MAX_DIMS})")));
        }
        let mut shape = Vec::with_capacity(MAX_DIMS as usize);
        for _ in 0..n_dims {
            shape.push(self.u64(&format!("the shape of {name}"))?);
        }
        let type_id = self.u32(&format!("the type of {name}"))?;
        let ggml_type = GgmlType::from_id(type_id)
            .ok_or_else(|| self.bad(format!("tensor {name} has unknown ggml type {type_id}")))?;
        let offset = self.u64(&format!("the offset of {name}"))?;
        if !offset.is_multiple_of(alignment) {
            return Err(self.bad(format!(
                "tensor {name} offset {offset} is not a multiple of {alignment}"
            )));
        }
        let n_elements = shape
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| self.bad(format!("tensor {name} shape {shape:?} overflows")))?;
        let block = ggml_type.block_size() as u64;
        if !shape[0].is_multiple_of(block) {
            return Err(self.bad(format!(
                "tensor {name} row length {} is not a multiple of the {} block size {block}",
                shape[0],
                ggml_type.name()
            )));
        }
        let n_bytes = (n_elements / block)
            .checked_mul(ggml_type.bytes_per_block() as u64)
            .ok_or_else(|| self.bad(format!("tensor {name} shape {shape:?} is too large")))?;
        if offset.checked_add(n_bytes).is_none() {
            return Err(self.bad(format!(
                "tensor {name} at offset {offset} with {n_bytes} bytes runs past the largest possible file"
            )));
        }
        Ok(TensorInfo {
            name,
            shape,
            ggml_type,
            offset,
            n_bytes,
        })
    }
}

fn elem_min_bytes(t: ValueType) -> u64 {
    match t {
        ValueType::U8 | ValueType::I8 | ValueType::Bool => 1,
        ValueType::U16 | ValueType::I16 => 2,
        ValueType::U32 | ValueType::I32 | ValueType::F32 => 4,
        ValueType::U64 | ValueType::I64 | ValueType::F64 | ValueType::String => 8,
        ValueType::Array => 12,
    }
}
