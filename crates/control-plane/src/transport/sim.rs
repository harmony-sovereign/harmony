//! Deterministic WAN delay simulation and silent-crash UDP socket fault injection
//! for reproducible chaos and latency benchmarks.

use super::{lock, TransportConfig};
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::Duration;

/// Deterministic WAN delay generator (xorshift64*, fixed seed) so simulated
/// benchmarks are reproducible.
pub(super) struct WanSim {
    half_rtt_ms: f64,
    jitter_ms: f64,
    rng: Mutex<u64>,
}

impl WanSim {
    pub(super) fn from_config(cfg: &TransportConfig) -> Option<Self> {
        if cfg.simulated_rtt_ms == 0 && cfg.simulated_jitter_ms == 0 {
            return None;
        }
        Some(Self {
            half_rtt_ms: cfg.simulated_rtt_ms as f64 / 2.0,
            jitter_ms: cfg.simulated_jitter_ms as f64,
            rng: Mutex::new(0x9E37_79B9_7F4A_7C15),
        })
    }

    /// Uniform sample in `[0, 1)`.
    fn unit(&self) -> f64 {
        let mut state = lock(&self.rng);
        let mut x = *state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        *state = x;
        (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Delay for one direction of one exchange.
    pub(super) fn leg(&self) -> Duration {
        let ms = self.half_rtt_ms + (self.unit() - 0.5) * self.jitter_ms;
        Duration::from_secs_f64(ms.max(0.0) / 1000.0)
    }
}

/// UDP socket wrapper that can be told to go silent: while `blackhole` is set
/// every outgoing datagram is discarded and every incoming one is read and
/// dropped. To the rest of the swarm that is a crashed process or a cut cable:
/// no packets and, crucially, no `CONNECTION_CLOSE`.
#[derive(Debug)]
pub(super) struct FaultySocket {
    pub(super) inner: Arc<dyn quinn::AsyncUdpSocket>,
    pub(super) blackhole: Arc<AtomicBool>,
}

impl quinn::AsyncUdpSocket for FaultySocket {
    fn create_io_poller(self: Arc<Self>) -> Pin<Box<dyn quinn::UdpPoller>> {
        self.inner.clone().create_io_poller()
    }

    fn try_send(&self, transmit: &quinn::udp::Transmit) -> std::io::Result<()> {
        if self.blackhole.load(Ordering::Relaxed) {
            return Ok(());
        }
        self.inner.try_send(transmit)
    }

    fn poll_recv(
        &self,
        cx: &mut Context,
        bufs: &mut [std::io::IoSliceMut<'_>],
        meta: &mut [quinn::udp::RecvMeta],
    ) -> Poll<std::io::Result<usize>> {
        loop {
            match self.inner.poll_recv(cx, bufs, meta) {
                Poll::Ready(Ok(_)) if self.blackhole.load(Ordering::Relaxed) => continue,
                other => return other,
            }
        }
    }

    fn local_addr(&self) -> std::io::Result<SocketAddr> {
        self.inner.local_addr()
    }

    fn max_transmit_segments(&self) -> usize {
        self.inner.max_transmit_segments()
    }

    fn max_receive_segments(&self) -> usize {
        self.inner.max_receive_segments()
    }

    fn may_fragment(&self) -> bool {
        self.inner.may_fragment()
    }
}
