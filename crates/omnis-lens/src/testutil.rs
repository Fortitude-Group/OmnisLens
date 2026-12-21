//! Helpers shared by unit tests.

use std::path::Path;

use omnis_lens_core::models_dir::ModelRoots;

use crate::cmd::model_arg::Locations;

/// A header-only GGUF file with just `general.architecture` set.
pub fn gguf_bytes(arch: &str) -> Vec<u8> {
    let mut b = b"GGUF".to_vec();
    b.extend(3u32.to_le_bytes());
    b.extend(0u64.to_le_bytes()); // tensors
    b.extend(1u64.to_le_bytes()); // metadata entries
    let key = b"general.architecture";
    b.extend((key.len() as u64).to_le_bytes());
    b.extend(key);
    b.extend(8u32.to_le_bytes()); // string
    b.extend((arch.len() as u64).to_le_bytes());
    b.extend(arch.as_bytes());
    b.resize(b.len().next_multiple_of(32), 0); // the data section starts aligned
    b
}

/// Model folders under `dir`: LM Studio at `dir/lm`, no Ollama, downloads at `dir/cache`.
pub fn locations_with_lmstudio(dir: &Path) -> Locations {
    Locations {
        roots: ModelRoots {
            lmstudio: vec![dir.join("lm")],
            ollama: None,
        },
        cache_dir: dir.join("cache"),
    }
}
