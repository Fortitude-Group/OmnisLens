//! ModelConfig tests (T019) on header-only fixtures cut from the real qwen3.5 0.8B and 4B GGUFs
//! by `scripts/fixtures/cut-gguf-header.py`, plus synthetic variants built from them.

#[path = "fixtures/gguf/writer.rs"]
mod writer;

use omnis_lens_core::Error;
use omnis_lens_core::gguf::quant::GgmlType;
use omnis_lens_core::gguf::reader::{GgufHeader, MetaValue};
use omnis_lens_core::model::config::{Arch, LayerKind, ModelConfig, TensorNaming};
use writer::{Gguf, Tensor, W};

fn fixture(name: &str) -> GgufHeader {
    let p = format!("{}/tests/fixtures/model/{name}", env!("CARGO_MANIFEST_DIR"));
    let bytes = std::fs::read(&p).unwrap_or_else(|e| panic!("{p}: {e}"));
    GgufHeader::parse(name, &bytes).unwrap()
}

fn to_w(v: &MetaValue) -> W {
    match v {
        MetaValue::U8(x) => W::U8(*x),
        MetaValue::I8(x) => W::I8(*x),
        MetaValue::U16(x) => W::U16(*x),
        MetaValue::I16(x) => W::I16(*x),
        MetaValue::U32(x) => W::U32(*x),
        MetaValue::I32(x) => W::I32(*x),
        MetaValue::F32(x) => W::F32(*x),
        MetaValue::Bool(x) => W::Bool(*x),
        MetaValue::String(x) => W::s(x),
        MetaValue::Array(t, xs) => W::Arr(*t as u32, xs.iter().map(to_w).collect()),
        MetaValue::U64(x) => W::U64(*x),
        MetaValue::I64(x) => W::I64(*x),
        MetaValue::F64(x) => W::F64(*x),
    }
}

/// A writable copy of a parsed header (tensor data left empty).
fn rebuild(h: &GgufHeader) -> Gguf {
    Gguf {
        kv: h.metadata.iter().map(|(k, v)| (k.clone(), to_w(v))).collect(),
        tensors: h
            .tensors
            .iter()
            .map(|t| Tensor {
                name: t.name.clone(),
                shape: t.shape.clone(),
                ggml_type: t.ggml_type.id(),
                data: Vec::new(),
            })
            .collect(),
        ..Gguf::default()
    }
}

fn reparse(g: &Gguf) -> GgufHeader {
    GgufHeader::parse("synthetic.gguf", &g.build(true)).unwrap()
}

fn set_kv(g: &mut Gguf, key: &str, v: W) {
    match g.kv.iter_mut().find(|(k, _)| k == key) {
        Some(slot) => slot.1 = v,
        None => g.kv.push((key.to_string(), v)),
    }
}

fn assert_qwen35_pattern(c: &ModelConfig) {
    for (i, k) in c.layer_kind.iter().enumerate() {
        let want = if (i + 1) % 4 == 0 {
            LayerKind::Full
        } else {
            LayerKind::Linear
        };
        assert_eq!(*k, want, "layer {i}");
    }
}

#[test]
fn qwen35_0_8b_from_the_real_header() {
    let c = ModelConfig::from_gguf(&fixture("qwen35-0.8b.header.gguf")).unwrap();
    assert_eq!(c.arch, Arch::Qwen35);
    assert_eq!((c.n_layers, c.hidden, c.ffn), (24, 1024, 3584));
    assert_eq!(
        (c.n_head, c.n_head_kv, c.head_dim, c.head_dim_v),
        (8, 2, 256, 256)
    );
    assert_eq!((c.vocab, c.tied, c.context_max), (248_320, true, 262_144));
    assert_eq!((c.rope_theta, c.n_rot), (1e7, 64));
    assert_eq!(c.rope_sections.as_deref(), Some(&[11i64, 11, 10, 0][..]));
    assert_eq!(c.rms_eps, 1e-6);
    let l = c.linear.unwrap();
    assert_eq!(
        (l.n_k_heads, l.n_v_heads, l.d_k, l.d_v, l.conv_k),
        (16, 16, 128, 128, 4)
    );
    assert_eq!(l.conv_dim(), 6144);
    assert_eq!(c.tensor_naming, TensorNaming::Split);
    assert_eq!(c.full_attn_interval, Some(4));
    assert_eq!(c.file_type, Some(7), "the local 0.8B blob is Q8_0");
    assert_qwen35_pattern(&c);
    assert_eq!(c.full_layers().collect::<Vec<_>>(), [3, 7, 11, 15, 19, 23]);
}

#[test]
fn qwen35_4b_from_the_real_header() {
    let c = ModelConfig::from_gguf(&fixture("qwen35-4b.header.gguf")).unwrap();
    assert_eq!((c.n_layers, c.hidden, c.ffn), (32, 2560, 9216));
    assert_eq!((c.n_head, c.n_head_kv, c.head_dim), (16, 4, 256));
    assert_eq!((c.vocab, c.tied), (248_320, true));
    let l = c.linear.unwrap();
    assert_eq!((l.n_k_heads, l.n_v_heads, l.d_k, l.d_v), (16, 32, 128, 128));
    assert_eq!(l.k_head_for(17), 1, "value heads tile over key heads");
    assert_eq!(c.file_type, Some(15), "Q4_K_M");
    assert_qwen35_pattern(&c);
    assert_eq!(c.full_layers().count(), 8);
}

#[test]
fn interval_is_used_when_recurrent_layers_is_absent() {
    let mut g = rebuild(&fixture("qwen35-0.8b.header.gguf"));
    g.kv.retain(|(k, _)| k != "qwen35.attention.recurrent_layers");
    let c = ModelConfig::from_gguf(&reparse(&g)).unwrap();
    assert_qwen35_pattern(&c);

    // The bool array wins over the interval when both are present.
    let mut g = rebuild(&fixture("qwen35-0.8b.header.gguf"));
    set_kv(&mut g, "qwen35.full_attention_interval", W::U32(2));
    let c = ModelConfig::from_gguf(&reparse(&g)).unwrap();
    assert_qwen35_pattern(&c);
}

#[test]
fn merged_tensor_naming_is_detected() {
    let h = fixture("qwen35-0.8b.header.gguf");
    let mut g = rebuild(&h);
    let mut merged = Vec::new();
    g.tensors.retain(|t| {
        for (old, new, cols) in [
            ("attn_qkv", "attn_qkv_gate", 6144 + 2048),
            ("ssm_beta", "ssm_beta_alpha_cat", 32),
        ] {
            if let Some(blk) = t.name.strip_suffix(&format!("{old}.weight")) {
                merged.push(Tensor {
                    name: format!("{blk}{new}.weight"),
                    shape: vec![1024, cols],
                    ggml_type: t.ggml_type,
                    data: Vec::new(),
                });
            }
        }
        ![
            "attn_qkv.weight",
            "attn_gate.weight",
            "ssm_beta.weight",
            "ssm_alpha.weight",
        ]
        .iter()
        .any(|s| t.name.ends_with(&format!(".{s}")))
    });
    g.tensors.extend(merged);
    let c = ModelConfig::from_gguf(&reparse(&g)).unwrap();
    assert_eq!(c.tensor_naming, TensorNaming::Merged);
}

#[test]
fn untied_output_is_detected_and_checked() {
    let mut g = rebuild(&fixture("qwen35-0.8b.header.gguf"));
    g.tensors.push(Tensor {
        name: "output.weight".into(),
        shape: vec![1024, 248_320],
        ggml_type: GgmlType::Q8_0.id(),
        data: Vec::new(),
    });
    assert!(!ModelConfig::from_gguf(&reparse(&g)).unwrap().tied);
    g.tensors.last_mut().unwrap().shape = vec![1024, 1000];
    let err = ModelConfig::from_gguf(&reparse(&g)).unwrap_err().to_string();
    assert!(err.contains("output.weight"), "{err}");
}

#[test]
fn unsupported_architecture_is_named() {
    let mut g = rebuild(&fixture("qwen35-0.8b.header.gguf"));
    set_kv(&mut g, "general.architecture", W::s("llama"));
    let err = ModelConfig::from_gguf(&reparse(&g)).unwrap_err();
    assert!(
        matches!(&err, Error::Unsupported(m) if m.contains("llama") && m.contains("qwen35")),
        "{err}"
    );
    assert_eq!(err.exit_code(), 3);
}

/// Security review T105: `block_count` sizes per-layer vectors, so a huge value is refused
/// before anything is allocated from it.
#[test]
fn an_absurd_block_count_is_refused_before_allocating() {
    for name in ["qwen35-0.8b.header.gguf", "qwen35-4b.header.gguf"] {
        let mut g = rebuild(&fixture(name));
        set_kv(&mut g, "qwen35.block_count", W::U32(u32::MAX));
        let err = ModelConfig::from_gguf(&reparse(&g)).unwrap_err();
        assert!(
            matches!(&err, Error::BadFile { problem, .. } if problem.contains("block_count")),
            "{err}"
        );
    }
}

/// 65536 heads of width 65536 multiply to 0 in u32, which would let zero-sized attention
/// tensors pass the shape checks; the caps refuse the file first.
#[test]
fn head_counts_and_widths_that_would_wrap_are_refused() {
    for name in ["qwen35-0.8b.header.gguf", "qwen35-4b.header.gguf"] {
        let mut g = rebuild(&fixture(name));
        set_kv(&mut g, "qwen35.attention.head_count", W::U32(65536));
        set_kv(&mut g, "qwen35.attention.head_count_kv", W::U32(65536));
        set_kv(&mut g, "qwen35.attention.key_length", W::U32(65536));
        let err = ModelConfig::from_gguf(&reparse(&g)).unwrap_err();
        assert!(
            matches!(&err, Error::BadFile { problem, .. } if problem.contains("head_count")),
            "{err}"
        );
    }
}

#[test]
fn unsupported_quant_type_is_named() {
    let mut g = rebuild(&fixture("qwen35-4b.header.gguf"));
    let t = g
        .tensors
        .iter_mut()
        .find(|t| t.name == "blk.0.ffn_up.weight")
        .unwrap();
    t.ggml_type = GgmlType::IQ4_XS.id();
    let err = ModelConfig::from_gguf(&reparse(&g)).unwrap_err();
    let msg = err.to_string();
    assert!(matches!(err, Error::Unsupported(_)), "{msg}");
    assert!(
        msg.contains("blk.0.ffn_up.weight") && msg.contains("IQ4_XS"),
        "{msg}"
    );
}

#[test]
fn value_heads_must_group_over_key_heads() {
    let mut g = rebuild(&fixture("qwen35-4b.header.gguf"));
    set_kv(&mut g, "qwen35.ssm.time_step_rank", W::U32(24));
    set_kv(&mut g, "qwen35.ssm.group_count", W::U32(16));
    let err = ModelConfig::from_gguf(&reparse(&g)).unwrap_err().to_string();
    assert!(err.contains("n_v_heads % n_k_heads"), "{err}");
}

#[test]
fn missing_key_and_missing_tensor_name_the_problem() {
    let mut g = rebuild(&fixture("qwen35-0.8b.header.gguf"));
    g.kv.retain(|(k, _)| k != "qwen35.feed_forward_length");
    let err = ModelConfig::from_gguf(&reparse(&g)).unwrap_err().to_string();
    assert!(err.contains("qwen35.feed_forward_length is missing"), "{err}");

    let mut g = rebuild(&fixture("qwen35-0.8b.header.gguf"));
    g.tensors.retain(|t| t.name != "blk.5.ssm_a");
    let err = ModelConfig::from_gguf(&reparse(&g)).unwrap_err();
    assert!(
        matches!(&err, Error::BadFile { problem, .. } if problem.contains("blk.5.ssm_a")),
        "{err}"
    );
}

fn qwen2_tiny() -> Gguf {
    let (hd, ffn, vocab, heads, kv, layers) = (64u64, 128u64, 100u64, 4u64, 2u64, 2u32);
    let dh = hd / heads;
    let mut g = Gguf::default()
        .kv("general.architecture", W::s("qwen2"))
        .kv("qwen2.block_count", W::U32(layers))
        .kv("qwen2.context_length", W::U32(32768))
        .kv("qwen2.embedding_length", W::U32(hd as u32))
        .kv("qwen2.feed_forward_length", W::U32(ffn as u32))
        .kv("qwen2.attention.head_count", W::U32(heads as u32))
        .kv("qwen2.attention.head_count_kv", W::U32(kv as u32))
        .kv("qwen2.rope.freq_base", W::F32(1e6))
        .kv("qwen2.attention.layer_norm_rms_epsilon", W::F32(1e-6))
        .tensor("token_embd.weight", &[hd, vocab], 0, 0)
        .tensor("output_norm.weight", &[hd], 0, 0);
    for i in 0..layers {
        for (name, shape) in [
            ("attn_norm.weight", vec![hd]),
            ("ffn_norm.weight", vec![hd]),
            ("attn_q.weight", vec![hd, heads * dh]),
            ("attn_q.bias", vec![heads * dh]),
            ("attn_k.weight", vec![hd, kv * dh]),
            ("attn_v.weight", vec![hd, kv * dh]),
            ("attn_output.weight", vec![heads * dh, hd]),
            ("ffn_gate.weight", vec![hd, ffn]),
            ("ffn_up.weight", vec![hd, ffn]),
            ("ffn_down.weight", vec![ffn, hd]),
        ] {
            g = g.tensor(&format!("blk.{i}.{name}"), &shape, 0, 0);
        }
    }
    g
}

#[test]
fn qwen2_is_all_full_attention() {
    let c = ModelConfig::from_gguf(&reparse(&qwen2_tiny())).unwrap();
    assert_eq!(c.arch, Arch::Qwen2);
    assert_eq!((c.n_layers, c.hidden, c.ffn, c.vocab), (2, 64, 128, 100));
    assert_eq!((c.n_head, c.n_head_kv, c.head_dim, c.n_rot), (4, 2, 16, 16));
    assert_eq!(c.rope_theta, 1e6);
    assert!(c.tied && c.linear.is_none() && c.rope_sections.is_none());
    assert_eq!(c.layer_kind, [LayerKind::Full, LayerKind::Full]);
    assert_eq!(c.tensor_naming, TensorNaming::Split);
}

#[test]
fn heads_must_group_over_kv_heads() {
    let mut g = qwen2_tiny();
    set_kv(&mut g, "qwen2.attention.head_count_kv", W::U32(3));
    let err = ModelConfig::from_gguf(&reparse(&g)).unwrap_err().to_string();
    assert!(err.contains("KV heads"), "{err}");
}
