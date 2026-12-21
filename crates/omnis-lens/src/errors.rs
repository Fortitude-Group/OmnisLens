//! What `oil` says and which exit code it uses when something goes wrong (contracts/cli.md).
//!
//! | Code | Meaning |
//! |---|---|
//! | 1 | runtime error |
//! | 2 | usage, or an ambiguous model |
//! | 3 | unsupported model, architecture or quant |
//! | 4 | no usable GPU, or the driver is too old |
//! | 5 | not enough GPU memory |
//! | 6 | port in use |
//! | 7 | timeout |
//!
//! Every command returns `Result<_, Failure>`; `main` prints the message and exits with the code.

use omnis_lens_core::Error;
use omnis_lens_server::ServerError;

pub const EXIT_RUNTIME: i32 = 1;
pub const EXIT_USAGE: i32 = 2;
pub const EXIT_UNSUPPORTED: i32 = 3;
pub const EXIT_TIMEOUT: i32 = 7;

/// A failed command: the exit code and the message to show a person.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Failure {
    pub code: i32,
    pub message: String,
}

impl Failure {
    pub fn new(code: i32, message: impl Into<String>) -> Self {
        Failure {
            code,
            message: message.into(),
        }
    }

    pub fn runtime(message: impl Into<String>) -> Self {
        Self::new(EXIT_RUNTIME, message)
    }

    pub fn usage(message: impl Into<String>) -> Self {
        Self::new(EXIT_USAGE, message)
    }

    pub fn timeout(what: &str, seconds: u64) -> Self {
        Self::new(EXIT_TIMEOUT, format!("Timed out after {seconds} s while {what}."))
    }
}

impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Failure {}

impl From<Error> for Failure {
    fn from(e: Error) -> Self {
        let code = e.exit_code();
        let message = match &e {
            Error::Runtime(m) | Error::Usage(m) => m.clone(),
            Error::Unsupported(m) => format!(
                "OmnisLens can't run this model yet: {m}. Run `oil models` to see which of your models it can run."
            ),
            Error::BadFile { path, problem } => format!(
                "{path} isn't a model file OmnisLens can read: {problem}. A fresh download usually fixes a damaged file."
            ),
            Error::NoGpu(m) => format!("No usable GPU. {m}"),
            Error::OutOfMemory { .. } | Error::ContextLength { .. } => format!("{e}"),
            Error::Timeout { what, seconds } => {
                format!("Timed out after {seconds} s while {what}.")
            }
            Error::Io(io) => format!("Couldn't read or write a file: {io}."),
        };
        Failure { code, message }
    }
}

impl From<ServerError> for Failure {
    fn from(e: ServerError) -> Self {
        let message = match &e {
            ServerError::PortInUse { port } => format!(
                "Port {port} is already in use. Stop whatever is using it, or pick another with --port."
            ),
            other => other.to_string(),
        };
        Failure {
            code: e.exit_code(),
            message,
        }
    }
}

impl From<std::io::Error> for Failure {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e).into()
    }
}

impl From<serde_json::Error> for Failure {
    fn from(e: serde_json::Error) -> Self {
        Failure::runtime(format!("Couldn't write the JSON output: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn code(e: Error) -> i32 {
        Failure::from(e).code
    }

    #[test]
    fn every_core_error_gets_the_contract_code() {
        assert_eq!(code(Error::Runtime("x".into())), 1);
        assert_eq!(code(Error::Usage("x".into())), 2);
        assert_eq!(code(Error::Unsupported("architecture llama".into())), 3);
        assert_eq!(
            code(Error::BadFile {
                path: "m.gguf".into(),
                problem: "short".into()
            }),
            3
        );
        assert_eq!(code(Error::NoGpu("none".into())), 4);
        assert_eq!(
            code(Error::OutOfMemory {
                needed_mb: 9000,
                free_mb: 4000,
                hint: "Try qwen3.5-2b.".into()
            }),
            5
        );
        assert_eq!(
            code(Error::Timeout {
                what: "loading".into(),
                seconds: 120
            }),
            7
        );
        assert_eq!(code(Error::Io(std::io::Error::other("disk"))), 1);
    }

    #[test]
    fn server_errors_map_and_port_message_says_what_to_do() {
        let f = Failure::from(ServerError::PortInUse { port: 8080 });
        assert_eq!(f.code, 6);
        assert!(f.message.contains("8080") && f.message.contains("--port"));
        assert_eq!(Failure::from(ServerError::BadAddress("x".into())).code, 2);
        assert_eq!(
            Failure::from(ServerError::RemoteNotAllowed("0.0.0.0".into())).code,
            2
        );
    }

    #[test]
    fn messages_name_the_problem() {
        let f = Failure::from(Error::Unsupported(
            "architecture llama; supported: qwen35, qwen2".into(),
        ));
        assert!(f.message.contains("llama"));
        let f = Failure::from(Error::OutOfMemory {
            needed_mb: 9000,
            free_mb: 4000,
            hint: "Try qwen3.5-2b.".into(),
        });
        assert!(f.message.contains("9000") && f.message.contains("4000") && f.message.contains("qwen3.5-2b"));
        assert!(
            Failure::from(Error::NoGpu("update your driver".into()))
                .message
                .contains("update your driver")
        );
    }
}
