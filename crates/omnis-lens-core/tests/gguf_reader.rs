//! GGUF reader tests (T017): a synthetic file covering every value type, corrupt and truncated
//! files, and (ignored by default) the real local Ollama qwen3.5 blobs.

#[path = "fixtures/gguf/writer.rs"]
mod writer;

use omnis_lens_core::Error;
use omnis_lens_core::gguf::quant::GgmlType;
use omnis_lens_core::gguf::reader::{GgufFile, GgufHeader, MetaValue, ValueType};
use writer::{Gguf, W};

fn every_type() -> Gguf {
    Gguf::default()
        .kv("general.architecture", W::s("qwen35"))
        .kv("t.u8", W::U8(250))
        .kv("t.i8", W::I8(-7))
        .kv("t.u16", W::U16(65000))
        .kv("t.i16", W::I16(-32000))
        .kv("t.u32", W::U32(4_000_000_000))
        .kv("t.i32", W::I32(-2_000_000_000))
        .kv("t.f32", W::F32(1e7))
        .kv("t.bool", W::Bool(true))
        .kv("t.str", W::s("héllo ✓"))
        .kv("t.u64", W::U64(u64::MAX))
        .kv("t.i64", W::I64(i64::MIN))
        .kv("t.f64", W::F64(-0.125))
        .kv("t.empty", W::Arr(8, vec![]))
        .kv("t.bools", W::Arr(7, vec![W::Bool(true), W::Bool(false)]))
        .kv("t.strs", W::Arr(8, vec![W::s("a"), W::s(""), W::s("ccc")]))
        .kv(
            "t.nested",
            W::Arr(
                9,
                vec![
                    W::Arr(5, vec![W::I32(1), W::I32(-2)]),
                    W::Arr(8, vec![W::s("x")]),
                    W::Arr(4, vec![]),
                ],
            ),
        )
        .f32_tensor("a.weight", &[4, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        .tensor("b.weight", &[256, 3], GgmlType::Q4_K.id(), 3 * 144)
        .tensor("c.weight", &[64], GgmlType::Q8_0.id(), 2 * 34)
}

fn bad_problem(r: Result<GgufHeader, Error>) -> String {
    match r {
        Err(Error::BadFile { path, problem }) => {
            assert_eq!(path, "test.gguf", "the error names the file");
            problem
        }
        Err(e) => panic!("expected BadFile, got {e}"),
        Ok(_) => panic!("expected an error"),
    }
}

#[test]
fn reads_every_metadata_type_and_nested_arrays() {
    let g = every_type();
    let bytes = g.build(false);
    let h = GgufHeader::parse("test.gguf", &bytes).unwrap();
    assert_eq!(h.version, 3);
    assert_eq!(h.metadata.len(), g.kv.len());
    for ((k, w), (rk, rv)) in g.kv.iter().zip(&h.metadata) {
        assert_eq!(k, rk, "metadata keeps file order");
        assert_eq!(&w.expected(), rv, "{k}");
        assert_eq!(h.get(k), Some(rv));
    }
    assert_eq!(h.architecture(), Some("qwen35"));
    assert_eq!(h.get_u64("t.u32"), Some(4_000_000_000));
    assert_eq!(h.get_u64("t.i8"), None, "negative values are not u64");
    assert_eq!(h.get_f64("t.f32"), Some(1e7));
    assert_eq!(
        h.get("t.empty"),
        Some(&MetaValue::Array(ValueType::String, vec![]))
    );
    assert_eq!(h.get("missing"), None);
    let nested = h.get("t.nested").unwrap().as_array().unwrap();
    assert_eq!(nested[0].as_array().unwrap()[1].as_i64(), Some(-2));
}

#[test]
fn reads_tensor_infos_and_data() {
    let bytes = every_type().build(false);
    let h = GgufHeader::parse("test.gguf", &bytes).unwrap();
    assert_eq!(h.alignment, 32);
    assert_eq!(h.data_offset % 32, 0);
    assert_eq!(h.tensors.len(), 3);
    let a = h.tensor("a.weight").unwrap();
    assert_eq!(
        (a.shape.as_slice(), a.ggml_type, a.n_bytes),
        (&[4u64, 2][..], GgmlType::F32, 32)
    );
    assert_eq!(a.n_elements(), 8);
    let b = h.tensor("b.weight").unwrap();
    assert_eq!((b.ggml_type, b.offset, b.n_bytes), (GgmlType::Q4_K, 32, 432));
    let c = h.tensor("c.weight").unwrap();
    assert_eq!((c.ggml_type, c.n_bytes), (GgmlType::Q8_0, 68));
    let data = h.tensor_bytes(&bytes, a).unwrap();
    let vals: Vec<f32> = data
        .chunks_exact(4)
        .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
        .collect();
    assert_eq!(vals, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    h.check_data(bytes.len() as u64).unwrap();
}

#[test]
fn honours_general_alignment_and_version_2() {
    let mut g = every_type().kv("general.alignment", W::U32(64));
    g.alignment = 64;
    g.version = 2;
    let bytes = g.build(false);
    let h = GgufHeader::parse("test.gguf", &bytes).unwrap();
    assert_eq!((h.version, h.alignment), (2, 64));
    assert_eq!(h.data_offset % 64, 0);
    assert_eq!(h.tensor("b.weight").unwrap().offset, 64);
    let a = h.tensor("a.weight").unwrap();
    assert_eq!(&h.tensor_bytes(&bytes, a).unwrap()[..4], &1.0f32.to_le_bytes());
}

#[test]
fn header_only_file_parses_but_fails_the_data_check() {
    let bytes = every_type().build(true);
    let h = GgufHeader::parse("test.gguf", &bytes).unwrap();
    assert_eq!(h.tensors.len(), 3);
    let err = h.check_data(bytes.len() as u64).unwrap_err();
    assert!(err.to_string().contains("truncated"), "{err}");
    assert!(
        err.to_string().contains("c.weight"),
        "names the last tensor: {err}"
    );
}

#[test]
fn rejects_bad_magic() {
    let mut bytes = every_type().build(false);
    bytes[..4].copy_from_slice(b"GGML");
    let p = bad_problem(GgufHeader::parse("test.gguf", &bytes));
    assert!(p.contains("not a GGUF file"), "{p}");
}

#[test]
fn rejects_unsupported_versions() {
    for v in [1u32, 4] {
        let mut g = every_type();
        g.version = v;
        let p = bad_problem(GgufHeader::parse("test.gguf", &g.build(false)));
        assert!(p.contains(&format!("version {v}")), "{p}");
    }
}

#[test]
fn every_truncation_of_the_header_is_an_error_not_a_panic() {
    let bytes = every_type().build(true);
    for n in 0..bytes.len() {
        let p = bad_problem(GgufHeader::parse("test.gguf", &bytes[..n]));
        assert!(p.contains("truncated") || p.contains("magic"), "cut at {n}: {p}");
    }
}

#[test]
fn rejects_unknown_value_type() {
    let g = Gguf::default().kv("x", W::U8(1));
    let mut bytes = g.build(false);
    // magic 4 + version 4 + counts 16 + key (8 + 1) = 33: the value type id.
    bytes[33..37].copy_from_slice(&99u32.to_le_bytes());
    let p = bad_problem(GgufHeader::parse("test.gguf", &bytes));
    assert!(p.contains("unknown metadata value type 99"), "{p}");
}

#[test]
fn rejects_unknown_tensor_type_and_bad_shapes() {
    let p = bad_problem(GgufHeader::parse(
        "test.gguf",
        &Gguf::default().tensor("w", &[32], 4, 18).build(false),
    ));
    assert!(p.contains("unknown ggml type 4"), "{p}");
    let p = bad_problem(GgufHeader::parse(
        "test.gguf",
        &Gguf::default()
            .tensor("w", &[100], GgmlType::Q4_K.id(), 144)
            .build(false),
    ));
    assert!(p.contains("not a multiple"), "{p}");
    let p = bad_problem(GgufHeader::parse(
        "test.gguf",
        &Gguf::default().tensor("w", &[1, 1, 1, 1, 1], 0, 4).build(false),
    ));
    assert!(p.contains("5 dimensions"), "{p}");
}

#[test]
fn rejects_huge_counts_without_allocating() {
    let mut bytes = Gguf::default().kv("x", W::Arr(8, vec![])).build(false);
    // The array length field: after key "x" (8 + 1), value type (4) and element type (4).
    let at = 24 + 9 + 4 + 4;
    bytes[at..at + 8].copy_from_slice(&(u64::MAX / 2).to_le_bytes());
    let p = bad_problem(GgufHeader::parse("test.gguf", &bytes));
    assert!(p.contains("cannot fit"), "{p}");
    let mut bytes = Gguf::default().build(false);
    bytes[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(bad_problem(GgufHeader::parse("test.gguf", &bytes)).contains("cannot fit"));
}

/// Security review T105: a tensor offset near `u64::MAX` (2^64 - 32, still aligned) used to
/// wrap `offset + n_bytes` and pass the size check, then panic slicing the file.
#[test]
fn an_offset_near_u64_max_is_a_bad_file_not_a_wrap() {
    let g = Gguf::default().f32_tensor("t", &[16], &[0.0; 16]);
    let mut bytes = g.build(true);
    // The header-only build ends with the only tensor's offset field.
    let at = bytes.len() - 8;
    bytes[at..].copy_from_slice(&(u64::MAX - 31).to_le_bytes());
    let p = bad_problem(GgufHeader::parse("test.gguf", &bytes));
    assert!(p.contains("largest possible file"), "{p}");
    // The full file (header plus data) fails the same way through `from_bytes`.
    let mut full = g.build(false);
    full[at..at + 8].copy_from_slice(&(u64::MAX - 31).to_le_bytes());
    assert!(matches!(
        GgufFile::from_bytes("t.gguf", full),
        Err(Error::BadFile { .. })
    ));
}

/// Security review T105: an F32 tensor of shape [2^62] has 2^64 bytes, which wrapped to 0 and
/// passed the size check with a tensor the loader would then try to allocate.
#[test]
fn a_tensor_whose_byte_size_overflows_is_a_bad_file() {
    let g = Gguf::default().tensor("t", &[1 << 62], 0, 0);
    let p = bad_problem(GgufHeader::parse("test.gguf", &g.build(true)));
    assert!(p.contains("too large"), "{p}");
    assert!(matches!(
        GgufFile::from_bytes("t.gguf", g.build(false)),
        Err(Error::BadFile { .. })
    ));
}

/// A header-only GGUF holding one `u8` array of each length in `lens` (raw bytes, so the test
/// doesn't build millions of writer values).
fn u8_arrays(lens: &[u64]) -> Vec<u8> {
    let mut o = Vec::new();
    o.extend(b"GGUF");
    o.extend(3u32.to_le_bytes());
    o.extend(0u64.to_le_bytes());
    o.extend((lens.len() as u64).to_le_bytes());
    for (i, &n) in lens.iter().enumerate() {
        let key = format!("x{i}");
        o.extend((key.len() as u64).to_le_bytes());
        o.extend(key.as_bytes());
        o.extend(9u32.to_le_bytes());
        o.extend(0u32.to_le_bytes());
        o.extend(n.to_le_bytes());
        o.resize(o.len() + n as usize, 0);
    }
    o
}

/// Each metadata element costs about 32 bytes in memory, so arrays are capped rather than
/// letting a file claim 32 times its size in memory.
#[test]
fn metadata_arrays_are_capped() {
    use omnis_lens_core::gguf::reader::{MAX_ARRAY_ELEMENTS, MAX_ARRAY_LEN};
    let p = bad_problem(GgufHeader::parse("test.gguf", &u8_arrays(&[MAX_ARRAY_LEN + 1])));
    assert!(p.contains("limited to"), "{p}");
    // Each array under the cap, but more than the total between them.
    let n = (MAX_ARRAY_ELEMENTS / MAX_ARRAY_LEN) as usize + 1;
    let p = bad_problem(GgufHeader::parse(
        "test.gguf",
        &u8_arrays(&vec![MAX_ARRAY_LEN; n]),
    ));
    assert!(p.contains("in all"), "{p}");
    // A vocabulary-sized array is fine.
    let vocab = Gguf::default().kv("v", W::Arr(4, (0..300_000).map(W::U32).collect()));
    assert!(GgufHeader::parse("test.gguf", &vocab.build(true)).is_ok());
}

#[test]
fn rejects_invalid_utf8_bad_bool_and_duplicates() {
    let mut bytes = Gguf::default().kv("x", W::s("ab")).build(false);
    let n = bytes.len();
    bytes[n - 1] = 0xFF;
    assert!(bad_problem(GgufHeader::parse("test.gguf", &bytes)).contains("UTF-8"));

    let mut bytes = Gguf::default().kv("x", W::Bool(true)).build(false);
    let n = bytes.len();
    bytes[n - 1] = 2;
    assert!(bad_problem(GgufHeader::parse("test.gguf", &bytes)).contains("bool"));

    let g = Gguf::default().kv("x", W::U8(1)).kv("x", W::U8(2));
    assert!(bad_problem(GgufHeader::parse("test.gguf", &g.build(false))).contains("duplicate"));

    let g = Gguf::default().kv("general.alignment", W::U32(48));
    assert!(bad_problem(GgufHeader::parse("test.gguf", &g.build(false))).contains("power of two"));
}

#[test]
fn opens_a_file_through_mmap_and_checks_truncation() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.gguf");
    let bytes = every_type().build(false);
    std::fs::write(&path, &bytes).unwrap();
    let f = GgufFile::open(&path).unwrap();
    assert_eq!(f.size_bytes(), bytes.len() as u64);
    assert_eq!(f.tensor_data("c.weight").unwrap().len(), 68);
    assert!(f.tensor_data("nope").is_err());
    drop(f); // Windows refuses to rewrite a mapped file.

    std::fs::write(&path, &bytes[..bytes.len() - 1]).unwrap();
    match GgufFile::open(&path) {
        Err(Error::BadFile { path: p, problem }) => {
            assert!(p.ends_with("m.gguf"), "{p}");
            assert!(problem.contains("truncated"), "{problem}");
        }
        Err(e) => panic!("{e}"),
        Ok(_) => panic!("truncated file opened"),
    }
    let missing = GgufFile::open(dir.path().join("none.gguf")).err().unwrap();
    assert!(matches!(missing, Error::BadFile { .. }), "{missing}");
}

/// Resolves an Ollama model name to its GGUF blob, or `None` if it is not pulled.
fn ollama_blob(name: &str, tag: &str) -> Option<std::path::PathBuf> {
    let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"))?;
    let root = std::env::var_os("OLLAMA_MODELS")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::Path::new(&home).join(".ollama").join("models"));
    let manifest = root
        .join("manifests/registry.ollama.ai/library")
        .join(name)
        .join(tag);
    let json: serde_json::Value = serde_json::from_slice(&std::fs::read(manifest).ok()?).ok()?;
    let digest = json["layers"]
        .as_array()?
        .iter()
        .find(|l| l["mediaType"] == "application/vnd.ollama.image.model")?["digest"]
        .as_str()?
        .replace(':', "-");
    Some(root.join("blobs").join(digest))
}

#[test]
#[ignore = "needs the local Ollama qwen3.5:0.8b and qwen3.5:4b blobs"]
fn reads_real_ollama_qwen35_blobs() {
    for (tag, layers, n_tensors) in [("0.8b", 24u64, 320usize), ("4b", 32, 426)] {
        let Some(path) = ollama_blob("qwen3.5", tag) else {
            eprintln!("SKIP: qwen3.5:{tag} is not pulled");
            continue;
        };
        let f = GgufFile::open(&path).unwrap();
        let h = &f.header;
        assert_eq!(h.architecture(), Some("qwen35"), "{tag}");
        assert_eq!(h.get_u64("qwen35.block_count"), Some(layers));
        assert_eq!(h.tensors.len(), n_tensors);
        let tokens = h.get("tokenizer.ggml.tokens").unwrap().as_array().unwrap();
        assert_eq!(tokens.len(), 248_320);
        let recurrent = h
            .get("qwen35.attention.recurrent_layers")
            .unwrap()
            .as_array()
            .unwrap();
        assert_eq!(recurrent.len() as u64, layers);
        for (i, r) in recurrent.iter().enumerate() {
            assert_eq!(r.as_bool(), Some((i + 1) % 4 != 0), "{tag} layer {i}");
        }
        let embd = h.tensor("token_embd.weight").unwrap();
        assert_eq!(embd.shape[1], 248_320);
        assert_eq!(
            f.tensor_data("output_norm.weight").unwrap().len() as u64,
            embd.shape[0] * 4
        );
        eprintln!(
            "qwen3.5:{tag}: {} tensors, data at {}",
            h.tensors.len(),
            h.data_offset
        );
    }
}
