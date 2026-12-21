//! Steering files (T059, contracts/steering-vector.md): the safetensors + JSON pair round-trips,
//! malformed pairs are refused with a message, the fingerprint check refuses another model's
//! vector, and strengths clamp to the control's range.

use omnis_lens_core::steer::{self, ModelSignature, SCHEMA, SteeringControl, SteeringMeta, SteeringVector};

fn sig() -> ModelSignature {
    ModelSignature {
        arch: "qwen35".into(),
        hidden: 64,
        n_layers: 24,
        fingerprint: steer::fingerprint("qwen35", 64, 24, 14, b"token_embd bytes"),
    }
}

fn vector() -> SteeringVector {
    SteeringVector {
        meta: SteeringMeta {
            schema: SCHEMA.into(),
            id: "formal-casual".into(),
            name: "Formal ↔ casual".into(),
            description: "Positive makes replies more formal; negative makes them chattier.".into(),
            layer: 12,
            range: [-6.0, 6.0],
            recommended: 3.0,
            model: sig(),
            method: Some("CAA mean difference".into()),
            pairs_file: Some("pairs/formal-casual.jsonl".into()),
            pairs: Some(200),
            created_by: Some("oil steer compute 0.1.0".into()),
        },
        vector: (0..64).map(|i| (i as f32 - 31.5) / 10.0).collect(),
    }
}

#[test]
fn round_trips_through_the_file_pair() {
    let dir = tempfile::tempdir().unwrap();
    let v = vector();
    v.save(dir.path(), "formal-casual").unwrap();
    assert!(dir.path().join("formal-casual.safetensors").is_file());
    let back = SteeringVector::load(dir.path(), "formal-casual").unwrap();
    assert_eq!(back, v);
    assert_eq!(
        steer::list(dir.path()).unwrap(),
        vec!["formal-casual".to_string()]
    );
    // The JSON is the contract's shape.
    let j: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.path().join("formal-casual.json")).unwrap()).unwrap();
    assert_eq!(j["schema"], SCHEMA);
    assert_eq!(j["model"]["fingerprint"], sig().fingerprint.as_str());
    assert_eq!(j["range"][1], 6.0);
}

#[test]
fn minimal_json_without_optional_fields_loads() {
    let dir = tempfile::tempdir().unwrap();
    let mut v = vector();
    v.meta.method = None;
    v.meta.pairs_file = None;
    v.meta.pairs = None;
    v.meta.created_by = None;
    v.save(dir.path(), "m").unwrap();
    let text = std::fs::read_to_string(dir.path().join("m.json")).unwrap();
    assert!(!text.contains("pairs_file"));
    assert_eq!(SteeringVector::load(dir.path(), "m").unwrap(), v);
}

fn refused(edit: impl FnOnce(&mut serde_json::Value)) -> String {
    let dir = tempfile::tempdir().unwrap();
    vector().save(dir.path(), "v").unwrap();
    let p = dir.path().join("v.json");
    let mut j: serde_json::Value = serde_json::from_slice(&std::fs::read(&p).unwrap()).unwrap();
    edit(&mut j);
    std::fs::write(&p, serde_json::to_vec(&j).unwrap()).unwrap();
    SteeringVector::load(dir.path(), "v").unwrap_err().to_string()
}

#[test]
fn malformed_sidecars_are_refused() {
    assert!(refused(|j| j["schema"] = "omnis-lens/steering@2.0.0".into()).contains("schema"));
    assert!(refused(|j| j["layer"] = 24.into()).contains("layer 24"));
    assert!(refused(|j| j["recommended"] = 9.0.into()).contains("recommended"));
    assert!(refused(|j| j["range"] = serde_json::json!([1.0, 6.0])).contains("contain 0"));
    // hidden in the JSON no longer matches the tensor's shape.
    assert!(refused(|j| j["model"]["hidden"] = 128.into()).contains("shape"));
    assert!(refused(|j| j.as_object_mut().unwrap().remove("id").map(|_| ()).unwrap()).contains("id"));
}

#[test]
fn wrong_tensor_dtype_or_name_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    vector().save(dir.path(), "v").unwrap();
    let st = dir.path().join("v.safetensors");
    let halves = vec![0u8; 64 * 2];
    let view = safetensors::tensor::TensorView::new(safetensors::Dtype::F16, vec![64], &halves).unwrap();
    std::fs::write(&st, safetensors::serialize([("vector", view)], None).unwrap()).unwrap();
    let e = SteeringVector::load(dir.path(), "v").unwrap_err().to_string();
    assert!(e.contains("F16"), "{e}");
    let floats = vec![0u8; 64 * 4];
    let view = safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![64], &floats).unwrap();
    std::fs::write(&st, safetensors::serialize([("direction", view)], None).unwrap()).unwrap();
    assert!(SteeringVector::load(dir.path(), "v").is_err());
    assert!(SteeringVector::load(dir.path(), "missing").is_err());
}

#[test]
fn another_models_vector_is_refused() {
    let v = vector();
    v.check_model(&sig()).unwrap();
    let mut other = sig();
    other.fingerprint = steer::fingerprint("qwen35", 64, 24, 14, b"token_embd bytez");
    let e = v.check_model(&other).unwrap_err().to_string();
    assert!(
        e.contains("formal-casual") && e.contains("different model"),
        "{e}"
    );
    let mut deeper = sig();
    deeper.n_layers = 32;
    assert!(v.check_model(&deeper).is_err());
}

#[test]
fn fingerprint_covers_arch_shapes_type_and_bytes() {
    let base = steer::fingerprint("qwen35", 1024, 24, 14, b"abc");
    assert!(base.starts_with("sha256:") && base.len() == 7 + 64);
    assert_eq!(base, steer::fingerprint("qwen35", 1024, 24, 14, b"abc"));
    for other in [
        steer::fingerprint("qwen2", 1024, 24, 14, b"abc"),
        steer::fingerprint("qwen35", 1025, 24, 14, b"abc"),
        steer::fingerprint("qwen35", 1024, 25, 14, b"abc"),
        steer::fingerprint("qwen35", 1024, 24, 8, b"abc"),
        steer::fingerprint("qwen35", 1024, 24, 14, b"abd"),
    ] {
        assert_ne!(base, other);
    }
}

#[test]
fn strength_clamps_to_the_range_and_defaults_to_zero() {
    let mut c = SteeringControl::new(vector());
    assert_eq!(c.strength(), 0.0);
    assert_eq!(c.set_strength(2.5), 2.5);
    assert_eq!(c.set_strength(100.0), 6.0);
    assert_eq!(c.set_strength(-100.0), -6.0);
    assert_eq!(c.set_strength(f32::NAN), 0.0);
    assert_eq!(c.id(), "formal-casual");
}
