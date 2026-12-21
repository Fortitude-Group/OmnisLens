//! The real download side of `model_arg`: Hugging Face through `hf-hub`, a terminal question
//! and a progress line. Nothing here runs in the unit tests; they use fakes.

use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use hf_hub::HFClient;
use hf_hub::progress::{DownloadEvent, ProgressEvent, ProgressHandler};
use hf_hub::repository::RepoTreeEntry;

use crate::cmd::model_arg::{Alias, Confirm, Downloader, ProgressFn, RemoteInfo};
use crate::cmd::models::human_size;
use crate::errors::Failure;

/// A download that hasn't finished in this long is stopped (contracts/cli.md).
pub const DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(15 * 60);

pub struct HfDownloader;

fn hf_failure(what: &str, e: impl std::fmt::Display) -> Failure {
    Failure::runtime(format!(
        "Couldn't {what} from Hugging Face: {e}. Check your internet connection and try again."
    ))
}

fn runtime() -> Result<tokio::runtime::Runtime, Failure> {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(Failure::from)
}

fn repo_parts(repo: &str) -> (&str, &str) {
    repo.split_once('/').unwrap_or(("", repo))
}

impl Downloader for HfDownloader {
    fn remote_info(&self, alias: &Alias) -> Result<RemoteInfo, Failure> {
        let (owner, name) = repo_parts(alias.repo);
        let rt = runtime()?;
        let entries = rt.block_on(async {
            let client = HFClient::new().map_err(|e| hf_failure("start the download", e))?;
            let repo = client.model(owner, name);
            let fut = repo.get_paths_info().paths(vec![alias.file.to_string()]).send();
            tokio::time::timeout(Duration::from_secs(60), fut)
                .await
                .map_err(|_| Failure::timeout("asking Hugging Face how big the model is", 60))?
                .map_err(|e| hf_failure("look up the model", e))
        })?;
        let found = entries.into_iter().find_map(|e| match e {
            RepoTreeEntry::File { size, lfs, .. } => Some((size, lfs.and_then(|l| l.sha256))),
            RepoTreeEntry::Directory { .. } => None,
        });
        let Some((size_bytes, sha256)) = found else {
            return Err(Failure::runtime(format!(
                "{} isn't in huggingface.co/{} any more. Update oil, or download the model by hand.",
                alias.file, alias.repo
            )));
        };
        Ok(RemoteInfo { size_bytes, sha256 })
    }

    fn download(&self, alias: &Alias, staging: &Path, progress: Arc<ProgressFn>) -> Result<PathBuf, Failure> {
        let (owner, name) = repo_parts(alias.repo);
        let done = Arc::new(AtomicU64::new(0));
        let total = Arc::new(AtomicU64::new(0));
        let handler = Handler {
            done: done.clone(),
            total: total.clone(),
            report: progress,
        };
        let rt = runtime()?;
        let secs = DOWNLOAD_TIMEOUT.as_secs();
        rt.block_on(async {
            let client = HFClient::builder()
                .cache_dir(staging.join("hf-cache"))
                .build()
                .map_err(|e| hf_failure("start the download", e))?;
            let repo = client.model(owner, name);
            let fut = repo
                .download_file()
                .filename(alias.file)
                .local_dir(staging)
                .progress(handler)
                .send();
            match tokio::time::timeout(DOWNLOAD_TIMEOUT, fut).await {
                Ok(r) => r.map_err(|e| hf_failure("download the model", e)),
                Err(_) => Err(Failure::new(
                    crate::errors::EXIT_TIMEOUT,
                    format!(
                        "Timed out after {secs} s while downloading {}: {} of {} received. Run again to retry.",
                        alias.file,
                        human_size(done.load(Ordering::Relaxed)),
                        human_size(total.load(Ordering::Relaxed)),
                    ),
                )),
            }
        })
    }
}

struct Handler {
    done: Arc<AtomicU64>,
    total: Arc<AtomicU64>,
    report: Arc<ProgressFn>,
}

impl ProgressHandler for Handler {
    fn on_progress(&self, event: &ProgressEvent) {
        let ProgressEvent::Download(ev) = event else {
            return;
        };
        match ev {
            DownloadEvent::Start { total_bytes, .. } => self.total.store(*total_bytes, Ordering::Relaxed),
            DownloadEvent::Progress { files } => {
                if let Some(f) = files.last() {
                    self.done.store(f.bytes_completed, Ordering::Relaxed);
                    if f.total_bytes > 0 {
                        self.total.store(f.total_bytes, Ordering::Relaxed);
                    }
                }
            }
            DownloadEvent::AggregateProgress {
                bytes_completed,
                total_bytes,
                ..
            } => {
                self.done.store(*bytes_completed, Ordering::Relaxed);
                self.total.store(*total_bytes, Ordering::Relaxed);
            }
            DownloadEvent::Complete => return,
        }
        (self.report)(
            self.done.load(Ordering::Relaxed),
            self.total.load(Ordering::Relaxed),
        );
    }
}

/// Asks on the terminal. When stdin is piped there is nobody to ask, so the answer is no and
/// the error tells the person to pass `--yes`.
pub struct TerminalConfirm;

impl Confirm for TerminalConfirm {
    fn confirm(&self, question: &str) -> bool {
        let stdin = std::io::stdin();
        if !stdin.is_terminal() {
            return false;
        }
        eprint!("{question} [y/N] ");
        let _ = std::io::stderr().flush();
        let mut line = String::new();
        if stdin.read_line(&mut line).is_err() {
            return false;
        }
        matches!(line.trim().to_lowercase().as_str(), "y" | "yes")
    }
}

/// A one-line progress readout on stderr, redrawn at most every 2 percent.
pub fn terminal_progress() -> impl Fn(u64, u64) + Send + Sync {
    let last = AtomicU64::new(u64::MAX);
    move |done, total| {
        let pct = (done * 100).checked_div(total).unwrap_or(0);
        if last.swap(pct / 2, Ordering::Relaxed) == pct / 2 && done < total {
            return;
        }
        eprint!(
            "\rDownloading {} of {} ({pct}%)   ",
            human_size(done),
            human_size(total)
        );
        if done >= total && total > 0 {
            eprintln!();
        }
    }
}
