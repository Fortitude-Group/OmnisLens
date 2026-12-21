//! Single-generation FIFO queue with cancellation (T047).
//!
//! One job runs at a time; the rest wait in arrival order. The queue is generic over the job
//! type so it does not depend on the engine. A worker loop calls [`Queue::next`], runs the job
//! and drops the returned [`Running`] guard, which frees the slot for the next waiter.
//!
//! Cancellation: a waiting job leaves the queue at once; a running job gets its
//! [`CancelToken`] flag set, which the worker polls once per token.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use thiserror::Error;
use tokio::sync::Notify;

/// Returned by [`Queue::submit`] when the queue already holds its maximum number of jobs.
#[derive(Debug, Error, PartialEq, Eq)]
#[error("server busy: {capacity} request(s) already queued or running")]
pub struct Busy {
    pub capacity: usize,
}

/// Where a submitted job is right now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Position {
    /// Being generated.
    Running,
    /// Waiting; `ahead` jobs (running one included) will finish first.
    Waiting { ahead: usize },
    /// Finished or cancelled and gone from the queue.
    Gone,
}

/// A cheap, clonable cancel flag the generation loop polls each token. Async code can also
/// wait for it with [`CancelToken::cancelled`].
#[derive(Debug, Clone, Default)]
pub struct CancelToken(Arc<CancelInner>);

#[derive(Debug, Default)]
struct CancelInner {
    flag: AtomicBool,
    wake: Notify,
}

impl CancelToken {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn cancel(&self) {
        self.0.flag.store(true, Ordering::Release);
        self.0.wake.notify_waiters();
    }
    pub fn is_cancelled(&self) -> bool {
        self.0.flag.load(Ordering::Acquire)
    }
    /// Resolves once [`CancelToken::cancel`] has been called (at once if it already has).
    pub async fn cancelled(&self) {
        loop {
            let notified = self.0.wake.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.is_cancelled() {
                return;
            }
            notified.await;
        }
    }
}

struct Entry<J> {
    id: u64,
    job: J,
    token: CancelToken,
}

struct Inner<J> {
    waiting: VecDeque<Entry<J>>,
    running: Option<(u64, CancelToken)>,
    next_id: u64,
}

struct Shared<J> {
    state: Mutex<Inner<J>>,
    wake: Notify,
    capacity: usize,
}

impl<J> Shared<J> {
    fn lock(&self) -> MutexGuard<'_, Inner<J>> {
        // A panic while holding the lock cannot leave the queue half-updated in a way that
        // matters (every mutation is a single push/pop/assign), so recover from poisoning.
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// The FIFO queue. Clone it to share between request handlers and the worker.
pub struct Queue<J> {
    shared: Arc<Shared<J>>,
}

impl<J> Clone for Queue<J> {
    fn clone(&self) -> Self {
        Self {
            shared: Arc::clone(&self.shared),
        }
    }
}

impl<J> Queue<J> {
    /// `capacity` is the most jobs held at once, the running one included (minimum 1).
    pub fn new(capacity: usize) -> Self {
        Self {
            shared: Arc::new(Shared {
                state: Mutex::new(Inner {
                    waiting: VecDeque::new(),
                    running: None,
                    next_id: 0,
                }),
                wake: Notify::new(),
                capacity: capacity.max(1),
            }),
        }
    }

    /// Add a job at the back, or fail with [`Busy`] when the queue is full.
    pub fn submit(&self, job: J) -> Result<Handle<J>, Busy> {
        let mut st = self.shared.lock();
        let held = st.waiting.len() + usize::from(st.running.is_some());
        if held >= self.shared.capacity {
            return Err(Busy {
                capacity: self.shared.capacity,
            });
        }
        let id = st.next_id;
        st.next_id += 1;
        let token = CancelToken::new();
        st.waiting.push_back(Entry {
            id,
            job,
            token: token.clone(),
        });
        drop(st);
        self.shared.wake.notify_one();
        Ok(Handle {
            id,
            token,
            shared: Arc::clone(&self.shared),
        })
    }

    /// Wait for the next job and mark it running. Jobs cancelled while waiting never appear.
    /// Only one job runs at a time: this waits until the previous [`Running`] guard is dropped.
    pub async fn next(&self) -> Running<J> {
        loop {
            let notified = self.shared.wake.notified();
            {
                let mut st = self.shared.lock();
                if st.running.is_none() {
                    if let Some(entry) = st.waiting.pop_front() {
                        st.running = Some((entry.id, entry.token.clone()));
                        return Running {
                            id: entry.id,
                            job: Some(entry.job),
                            token: entry.token,
                            shared: Arc::clone(&self.shared),
                        };
                    }
                }
            }
            notified.await;
        }
    }

    /// Jobs waiting (not counting the running one).
    pub fn waiting_len(&self) -> usize {
        self.shared.lock().waiting.len()
    }

    /// True while a job is running.
    pub fn is_running(&self) -> bool {
        self.shared.lock().running.is_some()
    }
}

/// The submitter's side: query position, cancel.
pub struct Handle<J> {
    id: u64,
    token: CancelToken,
    shared: Arc<Shared<J>>,
}

impl<J> Handle<J> {
    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn token(&self) -> CancelToken {
        self.token.clone()
    }

    pub fn position(&self) -> Position {
        let st = self.shared.lock();
        if matches!(st.running, Some((id, _)) if id == self.id) {
            return Position::Running;
        }
        match st.waiting.iter().position(|e| e.id == self.id) {
            Some(idx) => Position::Waiting {
                ahead: idx + usize::from(st.running.is_some()),
            },
            None => Position::Gone,
        }
    }

    /// Waiting: leave the queue now. Running: set the cancel flag for the generation loop.
    pub fn cancel(&self) {
        self.token.cancel();
        let mut st = self.shared.lock();
        st.waiting.retain(|e| e.id != self.id);
    }
}

/// Held by the worker while a job runs. Dropping it frees the slot.
pub struct Running<J> {
    id: u64,
    job: Option<J>,
    token: CancelToken,
    shared: Arc<Shared<J>>,
}

impl<J> Running<J> {
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Take the job out to run it (once).
    pub fn take_job(&mut self) -> Option<J> {
        self.job.take()
    }

    pub fn token(&self) -> CancelToken {
        self.token.clone()
    }

    pub fn is_cancelled(&self) -> bool {
        self.token.is_cancelled()
    }
}

impl<J> Drop for Running<J> {
    fn drop(&mut self) {
        self.shared.lock().running = None;
        self.shared.wake.notify_one();
    }
}
