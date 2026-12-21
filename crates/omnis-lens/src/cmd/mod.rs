//! Command handlers. Each returns `Ok(())` or a [`Failure`] carrying the exit code from
//! contracts/cli.md.

use std::sync::Arc;

use omnis_lens_core::device::{AdapterChoice, parse_backend};
use omnis_lens_core::models_dir::ModelRef;
use omnis_lens_server::ServerConfig;

use crate::errors::Failure;
use crate::{Backend, Cli, Command, GlobalOpts, SteerCmd};

pub mod bench;
mod bench_runner;
pub mod download;
pub mod info;
pub mod load;
pub mod model_arg;
pub mod models;
pub mod run;
pub mod serve;
pub mod steer;

use model_arg::{Locations, Request, resolve_model};

/// Turns `--gpu` and `--backend` into the choice the device code takes.
pub fn adapter_choice(g: &GlobalOpts) -> Result<AdapterChoice, Failure> {
    let backend = g
        .backend
        .map(|b| {
            parse_backend(match b {
                Backend::Vulkan => "vulkan",
                Backend::Metal => "metal",
                Backend::Dx12 => "dx12",
            })
        })
        .transpose()?;
    Ok(AdapterChoice {
        gpu: g.gpu.clone(),
        backend,
    })
}

/// Finds the model a command asked for (downloading an alias after a yes) and checks the engine
/// can run it. `run`, `serve` and `bench` start here.
pub fn prepare_model(arg: Option<&str>, yes: bool) -> Result<ModelRef, Failure> {
    let model = resolve_model(
        &Request { arg, yes },
        &Locations::from_env(),
        &download::HfDownloader,
        &download::TerminalConfirm,
        Arc::new(download::terminal_progress()),
    )?;
    models::ensure_supported(&model)?;
    Ok(model)
}

pub fn dispatch(cli: Cli) -> Result<(), Failure> {
    let choice = adapter_choice(&cli.global)?;
    match &cli.command {
        Command::Models => models::run(&Locations::from_env(), cli.global.json),
        Command::Info => info::run(&choice, cli.global.json),
        Command::Run {
            model,
            system,
            think,
            no_think,
            sampling,
            yes,
        } => run::run(
            &choice,
            &run::RunArgs {
                model: model.as_deref(),
                system: system.as_deref(),
                think: match (*think, *no_think) {
                    (true, _) => Some(true),
                    (_, true) => Some(false),
                    _ => None,
                },
                sampling,
                yes: *yes,
            },
        ),
        Command::Serve {
            model,
            host,
            port,
            allow_remote,
            cors,
            allowed_host,
            no_visualiser,
            yes,
        } => serve::run(
            &choice,
            serve::ServeArgs {
                model: model.as_deref(),
                config: ServerConfig {
                    host: host.clone(),
                    port: *port,
                    allow_remote: *allow_remote,
                    cors_origins: cors.clone(),
                    allowed_hosts: allowed_host.clone(),
                    visualiser: !*no_visualiser,
                },
                yes: *yes,
            },
        ),
        Command::Bench(o) => bench::run(&choice, o, cli.global.json),
        Command::Steer { action } => match action {
            SteerCmd::Compute {
                model,
                pairs,
                layer,
                name,
                out,
            } => steer::compute(
                &choice,
                &steer::ComputeArgs {
                    model,
                    pairs,
                    layers: layer,
                    name: name.as_deref(),
                    out: out.as_deref(),
                },
            ),
            SteerCmd::List { model } => steer::list(model, cli.global.json),
        },
    }
}
