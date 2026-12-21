//! CPU reference dequantisation against gguf-py (T018).
//!
//! Fixtures come from `scripts/fixtures/make-quant-fixtures.py`: raw blocks plus the values
//! gguf-py dequantises them to.

use omnis_lens_core::Error;
use omnis_lens_core::gguf::quant::{GgmlType, SUPPORTED, dequantize, get_scale_min_k4, row_bytes};

fn fixture(name: &str) -> Vec<u8> {
    let p = format!("{}/tests/fixtures/quant/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&p).unwrap_or_else(|e| panic!("{p}: {e}"))
}

fn check(t: GgmlType) {
    let blocks = fixture(&format!("{}.blocks.bin", t.name()));
    let expected: Vec<f32> = fixture(&format!("{}.f32.bin", t.name()))
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let got = dequantize(t, &blocks).unwrap();
    assert_eq!(got.len(), expected.len(), "{}: weight count", t.name());
    let mut worst = 0.0f32;
    for (i, (g, e)) in got.iter().zip(&expected).enumerate() {
        // Same layout and the same float operations as ggml; allow one f32 rounding step in
        // case numpy fused or reordered an operation.
        let tol = e.abs() * f32::EPSILON * 2.0 + f32::MIN_POSITIVE;
        assert!(
            (g - e).abs() <= tol,
            "{} weight {i}: got {g}, gguf-py says {e}",
            t.name()
        );
        worst = worst.max((g - e).abs());
    }
    eprintln!("{}: {} weights, max |diff| {worst:e}", t.name(), got.len());
}

#[test]
fn f32_matches_gguf_py() {
    check(GgmlType::F32);
}

#[test]
fn f16_matches_gguf_py() {
    check(GgmlType::F16);
}

#[test]
fn bf16_matches_gguf_py() {
    check(GgmlType::BF16);
}

#[test]
fn q8_0_matches_gguf_py() {
    check(GgmlType::Q8_0);
}

#[test]
fn q4_k_matches_gguf_py() {
    check(GgmlType::Q4_K);
}

#[test]
fn q5_k_matches_gguf_py() {
    check(GgmlType::Q5_K);
}

#[test]
fn q6_k_matches_gguf_py() {
    check(GgmlType::Q6_K);
}

#[test]
fn block_sizes_match_ggml_common_h() {
    let table = [
        (GgmlType::F32, 0, 1, 4),
        (GgmlType::F16, 1, 1, 2),
        (GgmlType::Q8_0, 8, 32, 34),
        (GgmlType::Q4_K, 12, 256, 144),
        (GgmlType::Q5_K, 13, 256, 176),
        (GgmlType::Q6_K, 14, 256, 210),
        (GgmlType::BF16, 30, 1, 2),
    ];
    for (t, id, block, bytes) in table {
        assert_eq!(t.id(), id, "{}", t.name());
        assert_eq!(GgmlType::from_id(id), Some(t));
        assert_eq!(
            (t.block_size(), t.bytes_per_block()),
            (block, bytes),
            "{}",
            t.name()
        );
        assert!(t.is_supported());
    }
    assert_eq!(SUPPORTED.len(), table.len());
    assert_eq!(GgmlType::from_id(4), None, "Q4_2 was removed from ggml");
    assert!(!GgmlType::Q4_0.is_supported());
}

#[test]
fn row_bytes_counts_whole_blocks() {
    assert_eq!(row_bytes(GgmlType::Q4_K, 2560).unwrap(), 10 * 144);
    assert_eq!(row_bytes(GgmlType::Q8_0, 1024).unwrap(), 32 * 34);
    assert_eq!(row_bytes(GgmlType::Q6_K, 9216).unwrap(), 36 * 210);
    assert_eq!(GgmlType::F32.row_bytes(7).unwrap(), 28);
    assert!(row_bytes(GgmlType::Q4_K, 100).is_err());
}

#[test]
fn scale_min_k4_unpacks_six_bit_fields() {
    // Scales 0-3 = low 6 bits of bytes 0-3, mins 0-3 = low 6 bits of bytes 4-7.
    // Sub-block 4+: low nibble / high nibble of bytes 8-11, top bits from bytes 0-3 / 4-7.
    let q = [
        0b11_000001,
        0b01_000010,
        3,
        4,
        0b10_000101,
        6,
        7,
        8,
        0x9A,
        0xBC,
        0xDE,
        0xF0,
    ];
    assert_eq!(get_scale_min_k4(0, &q), (1, 5));
    assert_eq!(get_scale_min_k4(1, &q), (2, 6));
    assert_eq!(get_scale_min_k4(4, &q), (0xA | (0b11 << 4), 0x9 | (0b10 << 4)));
    assert_eq!(get_scale_min_k4(5, &q), (0xC | (0b01 << 4), 0xB));
    assert_eq!(get_scale_min_k4(7, &q), (0x0, 0xF));
}

#[test]
fn unsupported_type_is_named() {
    let err = dequantize(GgmlType::IQ2_XS, &[0u8; 74]).unwrap_err();
    assert!(
        matches!(&err, Error::Unsupported(m) if m.contains("IQ2_XS")),
        "{err}"
    );
    assert_eq!(err.exit_code(), 3);
}

#[test]
fn partial_block_is_an_error() {
    assert!(dequantize(GgmlType::Q4_K, &[0u8; 143]).is_err());
}
