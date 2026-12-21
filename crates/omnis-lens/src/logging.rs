//! Log output for `oil`: plain text or JSON lines on stderr. `RUST_LOG` overrides `--log`.

use tracing_subscriber::{EnvFilter, fmt};

pub fn init(level: &str, json: bool) {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(level));
    let builder = fmt().with_env_filter(filter).with_writer(std::io::stderr);
    if json {
        builder.json().init();
    } else {
        builder.init();
    }
}
