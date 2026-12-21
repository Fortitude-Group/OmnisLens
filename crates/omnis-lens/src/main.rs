//! `oil`, the Omnis Inference Lens command line (contracts/cli.md v1.0.0).

use clap::{Args, Parser, Subcommand, ValueEnum};

mod adapters;
mod chat;
mod cmd;
mod errors;
mod logging;
mod steering_pack;
#[cfg(test)]
mod testutil;

#[derive(Parser, Debug)]
#[command(
    name = "oil",
    version,
    about = "OmnisLens: run GGUF models on any GPU and watch them think.",
    after_help = "By Fortitude Omnis Group  https://fortitude-omnis.group"
)]
pub struct Cli {
    #[command(flatten)]
    pub global: GlobalOpts,
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Args, Debug, Clone)]
pub struct GlobalOpts {
    /// GPU to use, by index (see `oil info`) or by a part of its name.
    #[arg(long, global = true)]
    pub gpu: Option<String>,
    /// Graphics backend to use.
    #[arg(long, global = true, value_enum)]
    pub backend: Option<Backend>,
    /// Log level (error, warn, info, debug, trace).
    #[arg(long, global = true, default_value = "warn")]
    pub log: String,
    /// Machine-readable output where the command supports it.
    #[arg(long, global = true)]
    pub json: bool,
}

#[derive(ValueEnum, Clone, Copy, Debug)]
pub enum Backend {
    Vulkan,
    Metal,
    Dx12,
}

#[derive(Args, Debug, Clone)]
pub struct SamplingOpts {
    /// Sampling temperature (0 = greedy).
    #[arg(long)]
    pub temp: Option<f32>,
    #[arg(long)]
    pub top_p: Option<f32>,
    #[arg(long)]
    pub top_k: Option<u32>,
    #[arg(long)]
    pub seed: Option<u64>,
    #[arg(long)]
    pub max_tokens: Option<u32>,
}

#[derive(Subcommand, Debug)]
pub enum Command {
    /// Chat with a model in the terminal.
    Run {
        /// A .gguf path, an Ollama name (qwen3.5:4b), an LM Studio path or an alias.
        model: Option<String>,
        #[arg(long)]
        system: Option<String>,
        /// Turn the model's thinking on.
        #[arg(long, overrides_with = "no_think")]
        think: bool,
        /// Turn the model's thinking off.
        #[arg(long)]
        no_think: bool,
        #[command(flatten)]
        sampling: SamplingOpts,
        /// Answer yes to a download prompt.
        #[arg(long)]
        yes: bool,
    },
    /// Start the OpenAI-style server, the internals stream and the visualiser.
    Serve {
        model: Option<String>,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        /// Required to listen on anything other than loopback.
        #[arg(long)]
        allow_remote: bool,
        #[arg(long)]
        no_visualiser: bool,
        /// Extra origin allowed by CORS (repeatable).
        #[arg(long)]
        cors: Vec<String>,
        /// Extra host name the server answers to, such as this machine's LAN name (repeatable).
        /// Loopback names, the --host address and, with --allow-remote, IP addresses always work.
        #[arg(long = "allowed-host")]
        allowed_host: Vec<String>,
        #[arg(long)]
        yes: bool,
    },
    /// List models found in LM Studio and Ollama.
    Models,
    /// Reproducible benchmark against llama.cpp and transformers.js.
    Bench(BenchOpts),
    /// Build or list steering controls.
    Steer {
        #[command(subcommand)]
        action: SteerCmd,
    },
    /// Show the GPU, backend, granted features and limits.
    Info,
}

#[derive(Args, Debug)]
pub struct BenchOpts {
    pub models: Vec<String>,
    /// Engines to compare against, e.g. llamacpp:cuda,llamacpp:vulkan,transformersjs
    #[arg(long, value_delimiter = ',')]
    pub against: Vec<String>,
    #[arg(long, default_value = "b13435")]
    pub llamacpp_build: String,
    #[arg(long, default_value_t = 10)]
    pub runs: u32,
    #[arg(long, default_value_t = 3)]
    pub warmup: u32,
    #[arg(long, value_delimiter = ',', default_value = "0,512,2048")]
    pub depths: Vec<u32>,
    /// Measure with the internals trace off, on, both, idle (loaded, nobody watching) or all three.
    #[arg(long, default_value = "off")]
    pub trace: String,
    /// Per-kernel GPU timestamps.
    #[arg(long)]
    pub profile: bool,
    #[arg(long)]
    pub out: Option<std::path::PathBuf>,
}

#[derive(Subcommand, Debug)]
pub enum SteerCmd {
    /// Build a steering vector from contrastive prompt pairs.
    Compute {
        model: String,
        pairs: std::path::PathBuf,
        /// Layer to read (default: two fifths of the way up). Several, comma separated, write
        /// one vector per layer from a single capture, named `<name>-l<layer>`.
        #[arg(long, value_delimiter = ',')]
        layer: Vec<u32>,
        #[arg(long)]
        name: Option<String>,
        #[arg(long)]
        out: Option<std::path::PathBuf>,
    },
    /// List ready-made steering controls that match a model.
    List { model: String },
}

fn main() {
    let cli = Cli::parse();
    logging::init(&cli.global.log, cli.global.json);
    match cmd::dispatch(cli) {
        Ok(()) => {}
        Err(failure) => {
            eprintln!("oil: {}", failure.message);
            std::process::exit(failure.code);
        }
    }
}
