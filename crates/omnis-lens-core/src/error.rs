//! Engine errors. Each variant maps to one `oil` exit code (contracts/cli.md).

use thiserror::Error;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Error)]
pub enum Error {
    /// Exit code 1.
    #[error("{0}")]
    Runtime(String),
    /// Exit code 2.
    #[error("{0}")]
    Usage(String),
    /// Exit code 3: names the unsupported architecture, tensor or quant type.
    #[error("unsupported model: {0}")]
    Unsupported(String),
    /// Exit code 4: no usable GPU or the driver is too old; the message says how to fix it.
    #[error("no usable GPU: {0}")]
    NoGpu(String),
    /// Exit code 5. `free_mb` 0 means the driver refused an allocation without saying what's free.
    #[error("not enough GPU memory: needs {needed_mb} MB, {}. {hint}", free_note(*.free_mb))]
    OutOfMemory {
        needed_mb: u64,
        free_mb: u64,
        hint: String,
    },
    /// Exit code 2; the server answers 409 `context_length_exceeded` (contracts/openai-api.md).
    #[error(
        "the prompt ({prompt} tokens) plus max_tokens ({max_tokens}) is longer than the context ({context} tokens)"
    )]
    ContextLength {
        prompt: u32,
        max_tokens: u32,
        context: u32,
    },
    /// Exit code 7.
    #[error("timed out after {seconds} s while {what}")]
    Timeout { what: String, seconds: u64 },
    /// A malformed or truncated model file (exit code 3, names the file and the problem).
    #[error("bad model file {path}: {problem}")]
    BadFile { path: String, problem: String },
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
}

fn free_note(free_mb: u64) -> String {
    if free_mb == 0 {
        "and the driver ran out before it was all loaded".into()
    } else {
        format!("{free_mb} MB free")
    }
}

impl Error {
    /// The `oil` process exit code for this error (contracts/cli.md).
    pub fn exit_code(&self) -> i32 {
        match self {
            Error::Runtime(_) | Error::Io(_) => 1,
            Error::Usage(_) | Error::ContextLength { .. } => 2,
            Error::Unsupported(_) | Error::BadFile { .. } => 3,
            Error::NoGpu(_) => 4,
            Error::OutOfMemory { .. } => 5,
            Error::Timeout { .. } => 7,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn out_of_memory_says_what_is_known_about_free_memory() {
        let known = Error::OutOfMemory {
            needed_mb: 9000,
            free_mb: 6000,
            hint: "Try a smaller model.".into(),
        };
        assert_eq!(
            known.to_string(),
            "not enough GPU memory: needs 9000 MB, 6000 MB free. Try a smaller model."
        );
        let refused = Error::OutOfMemory {
            needed_mb: 14936,
            free_mb: 0,
            hint: "the driver refused the buffer w[0].".into(),
        };
        let msg = refused.to_string();
        assert!(msg.contains("needs 14936 MB, and the driver ran out before it was all loaded"));
        assert!(!msg.contains("0 MB free"));
        assert_eq!(refused.exit_code(), 5);
    }
}
