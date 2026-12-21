use std::time::Duration;

use omnis_lens_server::queue::{Busy, Position, Queue};
use tokio::time::timeout;

const T: Duration = Duration::from_secs(2);

#[tokio::test]
async fn runs_in_fifo_order_one_at_a_time() {
    let q: Queue<&'static str> = Queue::new(8);
    let _a = q.submit("a").unwrap();
    let b = q.submit("b").unwrap();
    let c = q.submit("c").unwrap();

    let mut ra = timeout(T, q.next()).await.unwrap();
    assert_eq!(ra.take_job(), Some("a"));
    assert_eq!(b.position(), Position::Waiting { ahead: 1 });
    assert_eq!(c.position(), Position::Waiting { ahead: 2 });
    // The slot is taken: the next job must not start until a finishes.
    assert!(timeout(Duration::from_millis(100), q.next()).await.is_err());

    drop(ra);
    let mut rb = timeout(T, q.next()).await.unwrap();
    assert_eq!(rb.take_job(), Some("b"));
    assert_eq!(b.position(), Position::Running);
    assert_eq!(c.position(), Position::Waiting { ahead: 1 });
    drop(rb);
    let mut rc = timeout(T, q.next()).await.unwrap();
    assert_eq!(rc.take_job(), Some("c"));
    drop(rc);
    assert_eq!(c.position(), Position::Gone);
}

#[tokio::test]
async fn cancel_while_waiting_removes_the_job() {
    let q: Queue<u32> = Queue::new(8);
    let _a = q.submit(1).unwrap();
    let b = q.submit(2).unwrap();
    let _c = q.submit(3).unwrap();
    let mut ra = q.next().await;
    assert_eq!(ra.take_job(), Some(1));

    b.cancel();
    assert_eq!(b.position(), Position::Gone);
    assert!(b.token().is_cancelled());
    assert_eq!(q.waiting_len(), 1);
    drop(ra);
    let mut next = timeout(T, q.next()).await.unwrap();
    assert_eq!(next.take_job(), Some(3));
}

#[tokio::test]
async fn cancel_while_running_sets_the_flag() {
    let q: Queue<u32> = Queue::new(8);
    let h = q.submit(1).unwrap();
    let running = q.next().await;
    let token = running.token();
    assert!(!token.is_cancelled());
    assert!(!running.is_cancelled());
    h.cancel();
    assert!(token.is_cancelled());
    assert!(running.is_cancelled());
    // Still counted as running until the worker drops it.
    assert_eq!(h.position(), Position::Running);
    drop(running);
    assert_eq!(h.position(), Position::Gone);
    assert!(!q.is_running());
}

#[tokio::test]
async fn full_queue_returns_busy_and_frees_up_again() {
    let q: Queue<u32> = Queue::new(2);
    let _a = q.submit(1).unwrap();
    let b = q.submit(2).unwrap();
    assert_eq!(q.submit(3).err(), Some(Busy { capacity: 2 }));
    b.cancel();
    assert!(q.submit(4).is_ok());
    // A running job also counts toward capacity.
    let running = q.next().await;
    assert_eq!(q.submit(5).err(), Some(Busy { capacity: 2 }));
    drop(running);
    assert!(q.submit(5).is_ok());
}

#[tokio::test]
async fn worker_wakes_when_job_arrives_later() {
    let q: Queue<u32> = Queue::new(2);
    let q2 = q.clone();
    let worker = tokio::spawn(async move { q2.next().await.take_job() });
    tokio::time::sleep(Duration::from_millis(50)).await;
    let _h = q.submit(7).unwrap();
    assert_eq!(timeout(T, worker).await.unwrap().unwrap(), Some(7));
}
