use super::*;
use std::sync::{Arc, Mutex};
use tokio::sync::Notify;

#[tokio::test]
async fn test_contributor_priority_queue_dispatches_contributors_before_consumers_under_contention()
{
    let scheduler = Arc::new(ContributorPriorityScheduler::new(1, true));
    let held_permit = scheduler.acquire(false).await;
    assert_eq!(held_permit.tier(), QueueTier::Consumer);

    let order = Arc::new(Mutex::new(Vec::<&'static str>::new()));
    let release_gate = Arc::new(Notify::new());
    let mut handles = Vec::new();

    for label in ["consumer-1", "consumer-2"] {
        let sched = scheduler.clone();
        let order = order.clone();
        let gate = release_gate.clone();
        handles.push(tokio::spawn(async move {
            let permit = sched.acquire(false).await;
            assert_eq!(permit.tier(), QueueTier::Consumer);
            order.lock().unwrap().push(label);
            gate.notified().await;
            drop(permit);
        }));
        tokio::task::yield_now().await;
    }

    for label in ["contributor-1", "contributor-2"] {
        let sched = scheduler.clone();
        let order = order.clone();
        let gate = release_gate.clone();
        handles.push(tokio::spawn(async move {
            let permit = sched.acquire(true).await;
            assert_eq!(permit.tier(), QueueTier::Contributor);
            order.lock().unwrap().push(label);
            gate.notified().await;
            drop(permit);
        }));
        tokio::task::yield_now().await;
    }

    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    drop(held_permit);

    for _ in 0..4 {
        tokio::time::sleep(std::time::Duration::from_millis(15)).await;
        release_gate.notify_one();
    }
    for handle in handles {
        handle.await.unwrap();
    }

    assert_eq!(
        *order.lock().unwrap(),
        vec!["contributor-1", "contributor-2", "consumer-1", "consumer-2"]
    );
}
