//! Opening the GPU and loading a model, with the contract's load timeout (Constitution XIII).

use std::sync::mpsc;
use std::time::Duration;

use omnis_lens_core::device::{AdapterChoice, open_blocking};
use omnis_lens_core::models_dir::ModelRef;
use omnis_lens_core::session::{Session, SessionOptions};

use crate::errors::Failure;

/// 120 s plus 30 s per GB of model file (contracts/cli.md).
pub fn load_timeout(size_bytes: u64) -> Duration {
    let gb = size_bytes.div_ceil(1 << 30);
    Duration::from_secs(120 + 30 * gb)
}

/// Opens the chosen GPU and loads `model` on it. The load runs on its own thread so a hung
/// driver ends in a timeout error instead of a frozen terminal.
pub fn load_session(
    choice: &AdapterChoice,
    model: &ModelRef,
    opts: &SessionOptions,
) -> Result<Session, Failure> {
    let gpu = open_blocking(choice)?;
    let limit = load_timeout(model.size_bytes);
    let (tx, rx) = mpsc::channel();
    let path = model.path.clone();
    let opts = opts.clone();
    std::thread::Builder::new()
        .name("oil-load".into())
        .spawn(move || {
            // The receiver may have given up already; nothing to do then.
            let _ = tx.send(Session::load(gpu, &path, &opts));
        })?;
    match rx.recv_timeout(limit) {
        Ok(r) => Ok(r?),
        Err(mpsc::RecvTimeoutError::Timeout) => Err(Failure::timeout(
            &format!("loading {} (still uploading weights)", model.display),
            limit.as_secs(),
        )),
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            Err(Failure::runtime("the model loader stopped unexpectedly"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timeout_grows_with_size() {
        assert_eq!(load_timeout(0), Duration::from_secs(120));
        assert_eq!(load_timeout(500 << 20), Duration::from_secs(150));
        assert_eq!(load_timeout(5 << 30), Duration::from_secs(270));
    }
}
