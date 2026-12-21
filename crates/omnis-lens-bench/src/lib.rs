//! OmnisLens benchmark harness, `contracts/benchmark-result.md` 2.0.0.
//!
//! Measures OmnisLens and its rivals the same way and writes one result file that says what was
//! measured, on what, and what could not be. The rules in the contract are enforced in code, and
//! each has a test: the same GGUF (by sha256) for every GGUF engine, at least one warm-up and five
//! runs, a timeout on every run with timeouts and errors kept in the result, the exact command line
//! recorded, and a loss shown exactly like a win.
//!
//! - [`harness`]: the protocol, the result types and [`harness::EngineRunner`], the trait an
//!   engine implements. `run_matrix` interleaves engines run by run so thermal drift hits everyone
//!   alike.
//! - [`ours`]: OmnisLens in process, timed through `Session::bench` with no tokenisation involved.
//! - [`llamacpp`]: a pinned llama.cpp build (downloaded, checked against a sha256, identified by
//!   `--version`) driven through `llama-bench`. [`llamacpp::parity`] scores parity against
//!   `llama-server` at temperature 0, teacher-forced, as SC-002 defines it.
//! - [`transformersjs`]: the browser engine, driven in Chrome with WebGPU.
//! - [`machine`]: the machine record (GPU, VRAM, driver, backend API, OS, CPU, RAM, power, clocks).
//! - [`report`]: Markdown and a self-contained HTML page rendered from one result file.
//! - [`proc`]: every child process runs through here, with a hard timeout and a kill on expiry.
//!
//! Anything an engine cannot measure goes into `not_measured` with the reason, and is never
//! reported as zero.

pub mod harness;
pub mod llamacpp;
pub mod machine;
pub mod ours;
pub mod proc;
pub mod report;
pub mod transformersjs;
