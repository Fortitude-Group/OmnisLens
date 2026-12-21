//! `oil serve`: the OpenAI-style API, the internals websocket and the visualiser (T064).

use std::sync::Arc;

use omnis_lens_core::device::AdapterChoice;
use omnis_lens_core::model::config::{LayerKind, ModelConfig};
use omnis_lens_core::models_dir::ModelRef;
use omnis_lens_core::session::{Session, SessionOptions};
use omnis_lens_server::internals_ws::wire::{DeviceInfo, Hello, ModelInfo, SteeringControl};
use omnis_lens_server::internals_ws::{self, HubConfig, InternalsHub};
use omnis_lens_server::{AppState, ServerConfig, assets};

use super::load::load_session;
use crate::adapters::engine::SessionEngine;
use crate::adapters::internals::{Bridge, InternalsAdapter};
use crate::errors::Failure;
use crate::steering_pack;

/// Requests held at once (the running one included); more get 503.
const QUEUE: usize = 16;

/// What `oil serve` was asked to do.
pub struct ServeArgs<'a> {
    pub model: Option<&'a str>,
    pub config: ServerConfig,
    pub yes: bool,
}

/// The model description the visualiser's `hello` carries.
pub fn model_info(id: &str, cfg: &ModelConfig) -> ModelInfo {
    ModelInfo {
        id: id.to_string(),
        arch: cfg.arch.gguf_name().to_string(),
        n_layers: cfg.n_layers,
        layer_kinds: cfg
            .layer_kind
            .iter()
            .map(|k| match k {
                LayerKind::Full => "full_attention".to_string(),
                LayerKind::Linear => "linear_attention".to_string(),
            })
            .collect(),
        n_heads: cfg.n_head,
        n_kv_heads: cfg.n_head_kv,
        n_v_heads: cfg.linear.map_or(0, |l| l.n_v_heads),
        hidden: cfg.hidden,
        vocab: cfg.vocab,
    }
}

/// The start-up banner: URLs, model, GPU and how to allow remote access.
pub fn banner(
    model: &str,
    gpu: &str,
    backend: &str,
    host: &str,
    port: u16,
    visualiser: Visualiser,
    remote: bool,
) -> String {
    let h = if host.contains(':') {
        format!("[{host}]")
    } else {
        host.to_string()
    };
    let base = format!("http://{h}:{port}");
    let vis = match visualiser {
        Visualiser::On => format!("{base}/"),
        Visualiser::Off => "off (--no-visualiser)".into(),
        Visualiser::NotBuilt => {
            "not built into this binary. Run `pnpm build:visualiser`, then rebuild oil.".into()
        }
    };
    let mut s = format!(
        "OmnisLens {} is serving {model}\n\
         \x20 GPU         {gpu} ({backend})\n\
         \x20 API         {base}/v1\n\
         \x20 Visualiser  {vis}\n\
         \x20 Internals   ws://{h}:{port}/v1/internals\n",
        env!("CARGO_PKG_VERSION")
    );
    if remote {
        s.push_str("Reachable from the network. The API has no authentication.\n");
    } else {
        s.push_str("Only this computer can connect. To allow others, add --host 0.0.0.0 --allow-remote.\n");
    }
    s.push_str("Press Ctrl-C to stop.");
    s
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Visualiser {
    On,
    Off,
    NotBuilt,
}

/// The `hello` entries for the steering controls loaded with the model.
fn steering_controls(session: &Session) -> Vec<SteeringControl> {
    session
        .steering()
        .map(|(m, strength)| SteeringControl {
            id: m.id.clone(),
            name: m.name.clone(),
            description: m.description.clone(),
            layer: m.layer,
            range: m.range,
            strength,
        })
        .collect()
}

pub fn run(choice: &AdapterChoice, args: ServeArgs) -> Result<(), Failure> {
    let mut config = args.config;
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    // Fail fast on a taken port or a bad address, before a model is fetched or loaded.
    let listener = rt.block_on(omnis_lens_server::bind(&config))?;
    // With `--port 0` the system picked the port. The origin checks need the real one, or
    // they would take any loopback port as the server's own.
    if let Ok(addr) = listener.local_addr() {
        config.port = addr.port();
    }
    let model: ModelRef = super::prepare_model(args.model, args.yes)?;
    eprintln!("Loading {}...", model.display);
    let sig = steering_pack::signature(&model.path)?;
    let steering: Vec<_> = steering_pack::matching(&steering_pack::root(), &sig)
        .into_iter()
        .map(|f| f.vector)
        .collect();
    let opts = SessionOptions {
        trace: true,
        steering,
        ..SessionOptions::default()
    };
    let session = load_session(choice, &model, &opts)?;
    if !session.can_trace() {
        eprintln!("The glass box can't trace this model's internals yet; the API works as usual.");
    }
    let (gpu, backend) = (
        session.gpu().report.name.clone(),
        session.gpu().report.backend.clone(),
    );
    let hello = Hello {
        model: model_info(&model.display, &session.cfg),
        device: DeviceInfo {
            name: gpu.clone(),
            backend: backend.clone(),
        },
        steering_controls: steering_controls(&session),
    };
    let bridge = Bridge::new(hello);
    let aliases = model
        .path
        .file_stem()
        .map(|s| vec![s.to_string_lossy().into_owned()])
        .unwrap_or_default();
    let engine = Arc::new(SessionEngine::new(
        session,
        &model.path,
        model.display.clone(),
        aliases,
        bridge.clone(),
    )?);
    let visualiser = match (config.visualiser, assets::has_index()) {
        (false, _) => Visualiser::Off,
        (true, true) => Visualiser::On,
        (true, false) => Visualiser::NotBuilt,
    };
    let port = config.port;
    println!(
        "{}",
        banner(
            &model.display,
            &gpu,
            &backend,
            &config.host,
            port,
            visualiser,
            config.allow_remote
        )
    );
    rt.block_on(async move {
        let state =
            AppState::new(config.clone(), model.display.clone(), gpu).with_engine(engine.clone(), QUEUE);
        let api = state
            .api
            .clone()
            .ok_or_else(|| Failure::runtime("the engine did not start"))?;
        // Visualiser chats wait in the API's queue.
        let source = InternalsAdapter::new(bridge, engine, api);
        let hub = InternalsHub::with_config(
            source,
            HubConfig {
                server: config,
                ..HubConfig::default()
            },
        );
        let app = omnis_lens_server::router_with(state, internals_ws::routes(hub));
        axum_serve(listener, app).await
    })
}

async fn axum_serve(listener: tokio::net::TcpListener, app: axum::Router) -> Result<(), Failure> {
    let shutdown = async {
        let _ = tokio::signal::ctrl_c().await;
        eprintln!("Stopping.");
    };
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown)
        .await
        .map_err(|e| Failure::runtime(format!("The server stopped: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn banner_names_urls_model_gpu_and_remote_access() {
        let b = banner(
            "qwen3.5:0.8b",
            "RTX 3080 Ti",
            "Vulkan",
            "127.0.0.1",
            8080,
            Visualiser::On,
            false,
        );
        for want in [
            "qwen3.5:0.8b",
            "RTX 3080 Ti (Vulkan)",
            "http://127.0.0.1:8080/v1",
            "http://127.0.0.1:8080/",
            "ws://127.0.0.1:8080/v1/internals",
            "--allow-remote",
        ] {
            assert!(b.contains(want), "{want} missing from\n{b}");
        }
        assert!(!b.contains('\u{2014}'), "no em dashes");
        let b = banner("m", "g", "b", "::1", 1, Visualiser::NotBuilt, false);
        assert!(b.contains("http://[::1]:1/v1") && b.contains("pnpm build:visualiser"));
    }
}
