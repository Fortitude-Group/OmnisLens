//! `oil run`: chat with a model in the terminal (T048, Story 1).
//!
//! Reads turns with rustyline at a terminal, or one turn per line from piped stdin. Replies
//! stream as they are generated, thinking text dimmed, and each ends with a dim stats line
//! `TTFT 312 ms · 187.4 tok/s · 412 tokens`. Ctrl-C stops the current reply, not the program.

use std::io::{BufRead, IsTerminal, Write};
use std::sync::{Arc, Mutex};

use omnis_lens_core::Error;
use omnis_lens_core::device::AdapterChoice;
use omnis_lens_core::session::{
    Cancel, Event, Finish, FinishReason, GenerateRequest, Session, SessionOptions,
};
use omnis_lens_core::tokenizer::ChatMessage;
use rustyline::error::ReadlineError;

use super::load::load_session;
use crate::SamplingOpts;
use crate::chat::{Chat, SamplingOverrides};
use crate::errors::Failure;

const DIM: &str = "\x1b[2m";
const RESET: &str = "\x1b[0m";

/// What `oil run` was asked to do.
pub struct RunArgs<'a> {
    pub model: Option<&'a str>,
    pub system: Option<&'a str>,
    /// `Some(true)` for `--think`, `Some(false)` for `--no-think`, `None` for the model default.
    pub think: Option<bool>,
    pub sampling: &'a SamplingOpts,
    pub yes: bool,
}

/// The stats line printed after every reply. Each figure carries its unit (Constitution XII).
pub fn stats_line(f: &Finish) -> String {
    format!(
        "TTFT {} ms · {:.1} tok/s · {} tokens",
        f.ttft.as_millis(),
        f.decode_tok_s,
        f.completion_tokens
    )
}

/// Writes one streamed reply: reasoning dimmed, the answer's leading blank lines dropped.
pub struct ReplyWriter<W: Write> {
    out: W,
    colour: bool,
    /// Inside reasoning text (dimmed when `colour`).
    in_dim: bool,
    answer_started: bool,
    /// The answer text (no reasoning), kept for the conversation history.
    pub answer: String,
}

impl<W: Write> ReplyWriter<W> {
    pub fn new(out: W, colour: bool) -> Self {
        ReplyWriter {
            out,
            colour,
            in_dim: false,
            answer_started: false,
            answer: String::new(),
        }
    }

    pub fn token(&mut self, text: &str, reasoning: bool) -> std::io::Result<()> {
        if reasoning {
            if !self.in_dim {
                if self.colour {
                    self.out.write_all(DIM.as_bytes())?;
                }
                self.in_dim = true;
            }
            self.out.write_all(text.as_bytes())?;
        } else {
            let text = if self.answer_started {
                text
            } else {
                text.trim_start()
            };
            if text.is_empty() {
                return Ok(());
            }
            if self.in_dim {
                self.end_dim()?;
                self.out.write_all(b"\n")?;
            }
            self.answer_started = true;
            self.answer.push_str(text);
            self.out.write_all(text.as_bytes())?;
        }
        self.out.flush()
    }

    fn end_dim(&mut self) -> std::io::Result<()> {
        if self.colour {
            self.out.write_all(RESET.as_bytes())?;
        }
        self.in_dim = false;
        Ok(())
    }

    /// Ends the reply with the stats line (and a note if it was stopped early).
    pub fn finish(&mut self, f: &Finish) -> std::io::Result<()> {
        if self.in_dim {
            self.end_dim()?;
        }
        let note = match f.reason {
            FinishReason::Cancelled => " · stopped",
            FinishReason::ContextFull => " · context full",
            FinishReason::Length => " · token limit",
            FinishReason::Stop => "",
        };
        let line = format!("{}{note}", stats_line(f));
        if self.colour {
            writeln!(self.out, "\n{DIM}{line}{RESET}")?;
        } else {
            writeln!(self.out, "\n{line}")?;
        }
        self.out.flush()
    }
}

/// Ctrl-C handling: cancels the reply in progress, or quits when there isn't one.
#[derive(Clone, Default)]
struct Interrupt(Arc<Mutex<Option<Cancel>>>);

impl Interrupt {
    fn install() -> Self {
        let me = Interrupt::default();
        let slot = me.0.clone();
        let spawned = std::thread::Builder::new()
            .name("oil-ctrl-c".into())
            .spawn(move || {
                let Ok(rt) = tokio::runtime::Builder::new_current_thread().enable_all().build() else {
                    return;
                };
                rt.block_on(async move {
                    while tokio::signal::ctrl_c().await.is_ok() {
                        let cur = slot.lock().map(|g| g.clone()).unwrap_or(None);
                        match cur {
                            Some(c) => c.cancel(),
                            None => std::process::exit(130),
                        }
                    }
                });
            });
        if let Err(e) = spawned {
            tracing::warn!("Ctrl-C handler not installed: {e}");
        }
        me
    }

    fn arm(&self) -> Cancel {
        let c = Cancel::new();
        if let Ok(mut g) = self.0.lock() {
            *g = Some(c.clone());
        }
        c
    }

    fn disarm(&self) {
        if let Ok(mut g) = self.0.lock() {
            *g = None;
        }
    }
}

/// One conversation over a loaded session.
struct Conversation<'a> {
    session: &'a mut Session,
    chat: Chat,
    thinking: bool,
    overrides: SamplingOverrides,
    max_tokens: Option<u32>,
    system: Option<String>,
    history: Vec<ChatMessage>,
}

impl Conversation<'_> {
    fn clear(&mut self) {
        self.history.clear();
        if let Some(s) = &self.system {
            self.history.push(ChatMessage::new("system", s.clone()));
        }
    }

    /// Runs one user turn, streaming to `out`. Problems that only affect this turn (too long
    /// for the context) are reported and the turn dropped; the chat goes on.
    fn turn(
        &mut self,
        text: &str,
        cancel: &Cancel,
        out: &mut ReplyWriter<impl Write>,
    ) -> Result<(), Failure> {
        self.history.push(ChatMessage::new("user", text));
        let prompt = self.chat.render(&self.history, self.thinking)?;
        let ids = self.session.tokenizer.encode(&prompt, true)?;
        let ctx = self.session.max_ctx();
        let room = ctx.saturating_sub(ids.len() as u32);
        if room == 0 {
            self.history.pop();
            eprintln!(
                "That doesn't fit the context ({ctx} tokens) with the conversation so far. Type /clear to start again."
            );
            return Ok(());
        }
        let req = GenerateRequest {
            prompt_ids: ids,
            max_tokens: self.max_tokens.map_or(room, |m| m.clamp(1, room)),
            sampling: self.chat.sampling(self.thinking, &self.overrides),
            stop: Vec::new(),
            seed: None,
        };
        let mut io_err = None;
        let r = self
            .session
            .generate(&req, cancel, &mut |Event::Token { text, reasoning, .. }| {
                if io_err.is_none() {
                    io_err = out.token(&text, reasoning).err();
                }
            });
        if let Some(e) = io_err {
            return Err(e.into());
        }
        match r {
            Ok(f) => {
                out.finish(&f)?;
                self.history
                    .push(ChatMessage::new("assistant", out.answer.clone()));
                Ok(())
            }
            Err(Error::ContextLength { .. }) => {
                self.history.pop();
                eprintln!("That doesn't fit the context ({ctx} tokens). Type /clear to start again.");
                Ok(())
            }
            Err(e) => Err(e.into()),
        }
    }
}

/// Where the turns come from.
enum Input {
    Terminal(Box<rustyline::DefaultEditor>),
    Piped(std::io::StdinLock<'static>),
}

impl Input {
    /// The next turn, or `None` at the end of input.
    fn next(&mut self) -> Result<Option<String>, Failure> {
        loop {
            match self {
                Input::Terminal(ed) => match ed.readline(">>> ") {
                    Ok(line) => {
                        let _ = ed.add_history_entry(line.as_str());
                        return Ok(Some(line));
                    }
                    // Ctrl-C at the prompt clears the line; Ctrl-D quits.
                    Err(ReadlineError::Interrupted) => continue,
                    Err(ReadlineError::Eof) => return Ok(None),
                    Err(e) => return Err(Failure::runtime(format!("Couldn't read the terminal: {e}"))),
                },
                Input::Piped(lock) => {
                    let mut line = String::new();
                    if lock.read_line(&mut line)? == 0 {
                        return Ok(None);
                    }
                    return Ok(Some(line.trim_end_matches(['\r', '\n']).to_string()));
                }
            }
        }
    }
}

pub fn run(choice: &AdapterChoice, args: &RunArgs) -> Result<(), Failure> {
    let model = super::prepare_model(args.model, args.yes)?;
    let interactive = std::io::stdin().is_terminal();
    let colour = std::io::stdout().is_terminal();
    eprintln!("Loading {}...", model.display);
    let mut session = load_session(choice, &model, &SessionOptions::default())?;
    let chat = Chat::new(session.chat_template.as_deref(), session.size_label.as_deref())?;
    let thinking = args.think.unwrap_or_else(|| chat.default_thinking());
    let s = args.sampling;
    let overrides = SamplingOverrides {
        temperature: s.temp,
        top_p: s.top_p,
        top_k: s.top_k,
        seed: s.seed,
        ..Default::default()
    };
    eprintln!(
        "{} on {} · context {} tokens · thinking {}",
        model.display,
        session.gpu().report.name,
        session.max_ctx(),
        if thinking { "on" } else { "off" }
    );
    let mut input = if interactive {
        eprintln!("Type /bye to quit and /clear to start over. Ctrl-C stops a reply.");
        let ed = rustyline::DefaultEditor::new()
            .map_err(|e| Failure::runtime(format!("Couldn't open the terminal: {e}")))?;
        Input::Terminal(Box::new(ed))
    } else {
        Input::Piped(std::io::stdin().lock())
    };
    let interrupt = Interrupt::install();
    let mut convo = Conversation {
        session: &mut session,
        chat,
        thinking,
        overrides,
        max_tokens: s.max_tokens,
        system: args.system.map(str::to_owned),
        history: Vec::new(),
    };
    convo.clear();
    while let Some(line) = input.next()? {
        let text = line.trim();
        match text {
            "" => continue,
            "/bye" | "/exit" | "/quit" => break,
            "/clear" => {
                convo.clear();
                eprintln!("Cleared.");
                continue;
            }
            _ => {}
        }
        let cancel = interrupt.arm();
        let mut out = ReplyWriter::new(std::io::stdout().lock(), colour);
        let r = convo.turn(text, &cancel, &mut out);
        interrupt.disarm();
        r?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    fn finish(reason: FinishReason) -> Finish {
        Finish {
            reason,
            prompt_tokens: 10,
            completion_tokens: 412,
            ttft: Duration::from_millis(312),
            decode_tok_s: 187.44,
            dispatches_per_token: 0,
        }
    }

    #[test]
    fn stats_line_has_labelled_figures() {
        assert_eq!(
            stats_line(&finish(FinishReason::Stop)),
            "TTFT 312 ms · 187.4 tok/s · 412 tokens"
        );
    }

    #[test]
    fn reasoning_is_dimmed_and_left_out_of_the_answer() {
        let mut buf = Vec::new();
        let mut w = ReplyWriter::new(&mut buf, true);
        w.token("plan", true).unwrap();
        w.token("\n\n", false).unwrap();
        w.token("Hi", false).unwrap();
        w.token(" there", false).unwrap();
        w.finish(&finish(FinishReason::Cancelled)).unwrap();
        let answer = w.answer.clone();
        let s = String::from_utf8(buf).unwrap();
        assert_eq!(answer, "Hi there");
        assert!(s.starts_with("\x1b[2mplan\x1b[0m\nHi there\n"), "{s:?}");
        assert!(s.contains("412 tokens · stopped"));
    }

    #[test]
    fn plain_output_has_no_escape_codes() {
        let mut buf = Vec::new();
        let mut w = ReplyWriter::new(&mut buf, false);
        w.token("think", true).unwrap();
        w.token("ok", false).unwrap();
        w.finish(&finish(FinishReason::Stop)).unwrap();
        let s = String::from_utf8(buf).unwrap();
        assert!(!s.contains('\x1b'));
        assert!(
            s.ends_with("think\nok\nTTFT 312 ms · 187.4 tok/s · 412 tokens\n"),
            "{s:?}"
        );
    }
}
