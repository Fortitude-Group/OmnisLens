//! The `ablate` analysis, ported from the AttentionSpan app's `scoreSteering`.
//!
//! Remove one prompt token at a time, re-score the answer, and report how far its total
//! log-probability fell. The first-order estimate: each token is removed on its own.

use std::time::Duration;

use super::source::{InternalsSource, SourceError};
use super::wire::{AblationEntry, ServerMsg};

/// Longest a single scoring pass may take before the analysis gives up.
const SCORE_TIMEOUT: Duration = Duration::from_secs(120);

/// Most prompt tokens one request may ablate. Each is a full forward pass outside the API
/// queue; the visualiser asks for the user's own tokens, which are tens to a few hundred.
pub const MAX_ABLATED: usize = 512;

/// One ablation at a time across the server, however many connections ask, so a client
/// can't crowd out API requests by opening more of them.
static ONE_AT_A_TIME: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(1);

async fn score(
    source: &dyn InternalsSource,
    context: Vec<u32>,
    answer: Vec<u32>,
) -> Result<f64, SourceError> {
    tokio::time::timeout(SCORE_TIMEOUT, source.score_answer(context, answer))
        .await
        .map_err(|_| SourceError::Failed("scoring timed out".into()))?
}

pub async fn run(
    source: &dyn InternalsSource,
    request_id: &str,
    token_indexes: &[u32],
) -> Result<ServerMsg, SourceError> {
    let inputs = source
        .ablation_inputs(request_id)
        .ok_or_else(|| SourceError::UnknownRequest(request_id.into()))?;
    let context = inputs.context_ids;
    let mut answer = inputs.answer_ids;
    let empty = ServerMsg::AblationResult {
        request_id: request_id.into(),
        base_logp: 0.0,
        tokens: Vec::new(),
    };
    if context.is_empty() || answer.is_empty() {
        return Ok(empty);
    }
    // An answer shorter than the limit ended on its own, so score the stop token too: that is
    // how length and format directives show their pull.
    if (answer.len() as u32) < inputs.max_new_tokens {
        answer.push(inputs.eos_id);
    }
    if token_indexes.len() > MAX_ABLATED {
        return Err(SourceError::Invalid(format!(
            "{} token indexes asked for; at most {MAX_ABLATED} at once",
            token_indexes.len()
        )));
    }
    if let Some(bad) = token_indexes.iter().find(|i| **i as usize >= context.len()) {
        return Err(SourceError::Invalid(format!(
            "token index {bad} is outside the {} prompt tokens",
            context.len()
        )));
    }
    let _turn = ONE_AT_A_TIME
        .acquire()
        .await
        .map_err(|_| SourceError::Failed("ablation closed".into()))?;
    let base = score(source, context.clone(), answer.clone()).await?;
    let mut seen = std::collections::BTreeSet::new();
    let mut tokens = Vec::new();
    for &i in token_indexes {
        if !seen.insert(i) {
            continue;
        }
        let mut ablated = context.clone();
        ablated.remove(i as usize);
        let s = score(source, ablated, answer.clone()).await?;
        tokens.push(AblationEntry {
            index: i,
            drop: (base - s).max(0.0),
        });
    }
    Ok(ServerMsg::AblationResult {
        request_id: request_id.into(),
        base_logp: base,
        tokens,
    })
}
