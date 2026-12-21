//! One websocket client's commands: `subscribe`, `steer`, `chat`, `lens_request`, `ablate`.
//!
//! The connection loop calls [`Client::handle`] for each text message. A reply that can be given
//! at once is returned, and the loop writes it to the socket itself: it never goes through the
//! connection's own bounded channel, because the loop is the only reader of that channel and
//! waiting on it from inside the loop could deadlock. Work that takes time runs as a task and
//! sends its reply on the channel.
//!
//! Limits per connection: one `chat` and one `ablate` at a time, and at most
//! `HubConfig::max_lens_in_flight` `lens_request`s. A `chat` goes through the API's queue (the
//! source sees to that) and is cancelled when the connection closes.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use tokio::sync::mpsc;
use tokio::task::JoinSet;

use super::source::LensQuery;
use super::wire::{ClientMsg, ServerMsg};
use super::{HubInner, Subscription, ablate};
use crate::queue::CancelToken;

/// Clears a busy flag when the task holding it ends, aborted included.
struct Release(Arc<AtomicBool>);

impl Drop for Release {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Frees a lens slot when the task holding it ends, aborted included.
struct Slot(Arc<AtomicUsize>);

impl Drop for Slot {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Take `flag` if it is free.
fn take(flag: &Arc<AtomicBool>) -> Option<Release> {
    (!flag.swap(true, Ordering::AcqRel)).then(|| Release(flag.clone()))
}

pub(super) struct Client {
    pub(super) id: u64,
    pub(super) sub: Option<Subscription>,
    out: mpsc::Sender<ServerMsg>,
    tasks: JoinSet<()>,
    ablating: Arc<AtomicBool>,
    chatting: Arc<AtomicBool>,
    lenses: Arc<AtomicUsize>,
    /// Cancelled when the connection ends, which stops this client's chat.
    cancel: CancelToken,
}

impl Client {
    pub(super) fn new(id: u64, out: mpsc::Sender<ServerMsg>) -> Self {
        Self {
            id,
            sub: None,
            out,
            tasks: JoinSet::new(),
            ablating: Arc::new(AtomicBool::new(false)),
            chatting: Arc::new(AtomicBool::new(false)),
            lenses: Arc::new(AtomicUsize::new(0)),
            cancel: CancelToken::new(),
        }
    }

    /// The connection is over: cancel its chat and stop its tasks.
    pub(super) fn close(&mut self) {
        self.cancel.cancel();
        self.tasks.abort_all();
    }

    /// Handle one text message. Returns a reply for the caller to write straight away.
    pub(super) fn handle(&mut self, hub: &Arc<HubInner>, text: &str) -> Option<ServerMsg> {
        while self.tasks.try_join_next().is_some() {}
        let msg = match serde_json::from_str::<ClientMsg>(text) {
            Ok(m) => m,
            Err(e) => return Some(ServerMsg::error("bad_message", e.to_string())),
        };
        match msg {
            ClientMsg::Subscribe {
                attention_layers,
                full_rows,
            } => {
                let s = Subscription {
                    layers: attention_layers.into_iter().collect(),
                    full_rows,
                };
                hub.set_subscription(self.id, Some(s.clone()));
                self.sub = Some(s);
                None
            }
            ClientMsg::Steer {
                id: control,
                strength,
            } => {
                let applied = hub
                    .clamp(&control, strength)
                    .and_then(|s| hub.source.steer(&control, s));
                match applied {
                    Ok(state) => {
                        let _ = hub.state_tx.send(state);
                        None
                    }
                    Err(e) => Some(e.into()),
                }
            }
            ClientMsg::Chat { body } => {
                let Some(busy) = take(&self.chatting) else {
                    return Some(ServerMsg::error(
                        "busy",
                        "a chat from this connection is already running; wait for it to finish",
                    ));
                };
                let (hub, out, cancel) = (hub.clone(), self.out.clone(), self.cancel.clone());
                self.tasks.spawn(async move {
                    let r = hub.source.chat(body, cancel).await;
                    drop(busy);
                    if let Err(e) = r {
                        let _ = out.send(e.into()).await;
                    }
                });
                None
            }
            ClientMsg::LensRequest {
                request_id,
                index,
                layer,
            } => {
                let max = hub.cfg.max_lens_in_flight.max(1);
                if self.lenses.fetch_add(1, Ordering::AcqRel) >= max {
                    self.lenses.fetch_sub(1, Ordering::AcqRel);
                    return Some(ServerMsg::Error {
                        code: "busy".into(),
                        message: format!(
                            "{max} lens requests are already running on this connection; wait for a reply"
                        ),
                        request_id: Some(request_id),
                        index: Some(index),
                    });
                }
                let slot = Slot(self.lenses.clone());
                let (hub, out) = (hub.clone(), self.out.clone());
                self.tasks.spawn(async move {
                    let _slot = slot;
                    let q = LensQuery {
                        request_id: &request_id,
                        index,
                        layer,
                    };
                    let reply = match hub.source.lens(q).await {
                        Ok(top) => ServerMsg::LensFull {
                            request_id: request_id.clone(),
                            index,
                            layer,
                            top,
                        },
                        Err(e) => match ServerMsg::from(e) {
                            ServerMsg::Error { code, message, .. } => ServerMsg::Error {
                                code,
                                message,
                                request_id: Some(request_id.clone()),
                                index: Some(index),
                            },
                            other => other,
                        },
                    };
                    let _ = out.send(reply).await;
                });
                None
            }
            ClientMsg::Ablate {
                request_id,
                token_indexes,
            } => {
                let Some(busy) = take(&self.ablating) else {
                    return Some(ServerMsg::error(
                        "busy",
                        "an ablation is already running on this connection",
                    ));
                };
                let (hub, out) = (hub.clone(), self.out.clone());
                self.tasks.spawn(async move {
                    let reply = match ablate::run(&*hub.source, &request_id, &token_indexes).await {
                        Ok(m) => m,
                        Err(e) => e.into(),
                    };
                    drop(busy);
                    let _ = out.send(reply).await;
                });
                None
            }
        }
    }
}
