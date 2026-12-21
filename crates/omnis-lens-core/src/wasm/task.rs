//! Drives a future from JavaScript without an async runtime.
//!
//! The browser can't block, and the core has no executor in WASM. wgpu's web futures settle
//! when their JavaScript promise resolves and keep the result until polled, so polling them
//! with a no-op waker each time the page has yielded to its event loop is enough: the page
//! calls [`PollTask::poll`] in a loop with an `await` between calls.

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

pub(crate) struct PollTask<T> {
    fut: Option<Pin<Box<dyn Future<Output = T>>>>,
    out: Option<T>,
}

impl<T> PollTask<T> {
    pub(crate) fn new(fut: impl Future<Output = T> + 'static) -> Self {
        PollTask {
            fut: Some(Box::pin(fut)),
            out: None,
        }
    }

    /// Polls once; true when the output is ready (and stays true until it is taken).
    pub(crate) fn poll(&mut self) -> bool {
        if self.out.is_some() {
            return true;
        }
        let Some(fut) = self.fut.as_mut() else {
            return false;
        };
        let mut cx = Context::from_waker(Waker::noop());
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(v) => {
                self.out = Some(v);
                self.fut = None;
                true
            }
            Poll::Pending => false,
        }
    }

    /// The output, once [`PollTask::poll`] has returned true.
    pub(crate) fn take(&mut self) -> Option<T> {
        self.out.take()
    }
}
