//! Tit-for-tat `ContributorPriorityScheduler` prioritizing verified `WorkReceipt` / layer / RAG contributors ahead of pure consumers under contention.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};
use tokio::sync::oneshot;

const CONSUMER_AGING_WINDOW: Duration = Duration::from_secs(30);

/// Caller priority tier assigned after authenticating `X-Swarm-Peer-Id` against `PeerRegistry`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum QueueTier {
    Contributor,
    #[default]
    Consumer,
}

impl QueueTier {
    /// Wire/telemetry string representation (`"contributor"` or `"consumer"`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Contributor => "contributor",
            Self::Consumer => "consumer",
        }
    }
}

#[derive(Debug)]
struct WaitingCaller {
    enqueued_at: Instant,
    tx: oneshot::Sender<SchedulerPermit>,
}

#[derive(Debug)]
struct SchedulerInner {
    max_concurrent: usize,
    active: usize,
    contributor_waiters: VecDeque<WaitingCaller>,
    consumer_waiters: VecDeque<WaitingCaller>,
}

/// RAII concurrency permit returned by [`ContributorPriorityScheduler::acquire`].
#[derive(Debug)]
pub struct SchedulerPermit {
    inner: Arc<Mutex<SchedulerInner>>,
    tier: QueueTier,
    armed: bool,
}

impl SchedulerPermit {
    /// Return the resolved priority tier for this permit.
    pub fn tier(&self) -> QueueTier {
        self.tier
    }
}

fn try_dispatch(
    queue: &mut VecDeque<WaitingCaller>,
    inner: &Arc<Mutex<SchedulerInner>>,
    tier: QueueTier,
) -> bool {
    while let Some(waiter) = queue.pop_front() {
        let permit = SchedulerPermit {
            inner: inner.clone(),
            tier,
            armed: true,
        };
        match waiter.tx.send(permit) {
            Ok(()) => return true,
            Err(mut unused) => unused.armed = false,
        }
    }
    false
}

impl Drop for SchedulerPermit {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let now = Instant::now();
        let aged_consumer = guard
            .consumer_waiters
            .front()
            .is_some_and(|w| now.duration_since(w.enqueued_at) >= CONSUMER_AGING_WINDOW);

        if aged_consumer
            && try_dispatch(
                &mut guard.consumer_waiters,
                &self.inner,
                QueueTier::Consumer,
            )
        {
            return;
        }
        if try_dispatch(
            &mut guard.contributor_waiters,
            &self.inner,
            QueueTier::Contributor,
        ) {
            return;
        }
        if try_dispatch(
            &mut guard.consumer_waiters,
            &self.inner,
            QueueTier::Consumer,
        ) {
            return;
        }
        guard.active = guard.active.saturating_sub(1);
    }
}

/// Bounded concurrency gate enforcing tit-for-tat priority for verified contributors.
#[derive(Debug, Clone)]
pub struct ContributorPriorityScheduler {
    inner: Arc<Mutex<SchedulerInner>>,
    contributor_priority_enabled: bool,
}

impl ContributorPriorityScheduler {
    /// Construct a scheduler permitting up to `max_concurrent` active generations.
    pub fn new(max_concurrent: usize, contributor_priority_enabled: bool) -> Self {
        Self {
            inner: Arc::new(Mutex::new(SchedulerInner {
                max_concurrent: max_concurrent.max(1),
                active: 0,
                contributor_waiters: VecDeque::new(),
                consumer_waiters: VecDeque::new(),
            })),
            contributor_priority_enabled,
        }
    }

    /// Acquire a generation slot, prioritizing verified contributors ahead of pure consumers under contention.
    pub async fn acquire(&self, is_verified_contributor: bool) -> SchedulerPermit {
        let tier = if is_verified_contributor {
            QueueTier::Contributor
        } else {
            QueueTier::Consumer
        };
        let rx = {
            let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            if guard.active < guard.max_concurrent
                && guard.contributor_waiters.is_empty()
                && guard.consumer_waiters.is_empty()
            {
                guard.active += 1;
                return SchedulerPermit {
                    inner: self.inner.clone(),
                    tier,
                    armed: true,
                };
            }
            let (tx, rx) = oneshot::channel();
            let waiter = WaitingCaller {
                enqueued_at: Instant::now(),
                tx,
            };
            if self.contributor_priority_enabled && is_verified_contributor {
                guard.contributor_waiters.push_back(waiter);
            } else {
                guard.consumer_waiters.push_back(waiter);
            }
            rx
        };

        match rx.await {
            Ok(mut permit) => {
                permit.tier = tier;
                permit
            }
            Err(_) => {
                let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
                guard.active += 1;
                SchedulerPermit {
                    inner: self.inner.clone(),
                    tier,
                    armed: true,
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "scheduler_tests.rs"]
mod tests;
