//! RTT / RFC-6298 jitter probing, heartbeat & stale-peer eviction loops, and
//! bounded background Ed25519 `WorkReceipt` signing and emission.

use super::{lock, short, ControlPlaneNetwork, MAX_PING_FAILURES};
use crate::discovery::{DiscoveryError, Result as DiscoveryResult};
use crate::transport::TransportError;
use protocol::{LayerRange, Message, PeerHeartbeat, Ping, RpcErrorCode, SessionId, WorkReceipt};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::{mpsc, watch};
use tokio::task::{JoinHandle, JoinSet};
use tracing::{debug, warn};

pub(super) type WorkReceiptObserver = Arc<dyn Fn(WorkReceipt) + Send + Sync>;

pub(super) struct PendingWorkReceipt {
    pub(super) peer_id: String,
    pub(super) session_id: SessionId,
    pub(super) layer_range: LayerRange,
    pub(super) verified_tokens: u32,
    pub(super) timestamp_ms: u64,
}

/// Smoothed RTT, RFC-6298 jitter, and QUIC link-quality stats for one peer.
#[derive(Debug, Clone, Copy)]
pub(super) struct RttStats {
    pub(super) latest: Duration,
    pub(super) ewma: Duration,
    pub(super) jitter: Duration,
    pub(super) samples: u64,
    pub(super) consecutive_failures: u32,
    pub(super) loss_rate: f32,
    pub(super) retransmit_rate: f32,
    pub(super) estimated_bw_mbps: f64,
    pub(super) effective_mtu: u16,
    pub(super) lost_packets: u64,
    pub(super) sent_packets: u64,
}

pub(super) fn spawn_receipt_worker(
    receipt_net: Arc<ControlPlaneNetwork>,
    mut receipt_rx: mpsc::Receiver<PendingWorkReceipt>,
    mut receipt_shutdown: watch::Receiver<bool>,
) -> JoinHandle<()> {
    let emit_pending = |net: &ControlPlaneNetwork, pending: PendingWorkReceipt| {
        let mut receipt = WorkReceipt::unsigned(
            pending.peer_id,
            pending.session_id,
            pending.layer_range,
            pending.verified_tokens,
            pending.timestamp_ms,
        );
        receipt.sign(&net.receipt_signing_key);
        if !receipt.verify(&net.receipt_verifying_key) {
            warn!(peer = %short(&receipt.peer_id), "work receipt verification failed locally");
            return;
        }
        if let Ok(observer) = net.work_receipt_observer.read() {
            if let Some(notify) = observer.as_ref() {
                notify(receipt);
            }
        }
    };
    tokio::spawn(async move {
        loop {
            tokio::select! {
                biased;
                maybe = receipt_rx.recv() => {
                    let Some(pending) = maybe else {
                        break;
                    };
                    emit_pending(&receipt_net, pending);
                }
                _ = receipt_shutdown.changed() => {
                    // Drain queued receipts on shutdown so verified token accounting is not lost.
                    while let Ok(pending) = receipt_rx.try_recv() {
                        emit_pending(&receipt_net, pending);
                    }
                    break;
                }
            }
        }
    })
}
impl ControlPlaneNetwork {
    /// Credit `verified_tokens` immediately and offload Ed25519 signing + audit
    /// persistence onto the bounded background receipt worker so the decode loop
    /// never blocks on cryptographic signing or disk I/O.
    pub fn record_work_receipt(
        &self,
        peer_id: &str,
        session_id: SessionId,
        layer_range: LayerRange,
        verified_tokens: u32,
    ) -> bool {
        if verified_tokens == 0 {
            return false;
        }
        let timestamp_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        if let Err(reason) = self
            .registry
            .credit_verified_tokens(peer_id, verified_tokens)
        {
            warn!(peer = %short(peer_id), %reason, "could not apply work receipt credit");
            return false;
        }
        if let Err(e) = self.receipt_tx.try_send(PendingWorkReceipt {
            peer_id: peer_id.to_string(),
            session_id,
            layer_range,
            verified_tokens,
            timestamp_ms,
        }) {
            warn!(peer = %short(peer_id), error = %e, "receipt worker queue full; dropping async audit emission");
            return false;
        }
        true
    }

    /// Install or clear a local observer for newly issued work receipts.
    pub fn set_work_receipt_observer(&self, observer: Option<WorkReceiptObserver>) {
        if let Ok(mut slot) = self.work_receipt_observer.write() {
            *slot = observer;
        }
    }

    /// Verify a receipt against this node's configured Ed25519 public key.
    pub fn verify_work_receipt(&self, receipt: &WorkReceipt) -> bool {
        receipt.verify(&self.receipt_verifying_key)
    }

    /// Hex-encoded Ed25519 public key used to sign work receipts.
    pub fn work_receipt_verifying_key_hex(&self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let bytes = self.receipt_verifying_key.to_bytes();
        let mut out = String::with_capacity(bytes.len() * 2);
        for b in bytes {
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
        out
    }

    /// Latest and smoothed RTT to `peer`.
    pub fn peer_rtt(&self, peer: &str) -> Option<(Duration, Duration)> {
        self.rtts.read().ok()?.get(peer).map(|s| (s.latest, s.ewma))
    }

    /// Effective RTT (in milliseconds) for adaptive WAN quantization decisions.
    /// Respects `simulated_rtt_ms` immediately and requires >=2 ping samples with both
    /// `ewma` and `latest` elevated before treating measured jitter as a WAN link.
    pub fn effective_wan_rtt_ms(&self, peer: &str) -> f64 {
        let sim = self.transport.simulated_rtt_ms() as f64;
        let measured = self
            .rtts
            .read()
            .ok()
            .and_then(|map| {
                map.get(peer).map(|s| {
                    if s.samples >= 2 {
                        let ewma = s.ewma.as_secs_f64() * 1000.0;
                        let latest = s.latest.as_secs_f64() * 1000.0;
                        ewma.min(latest)
                    } else {
                        0.0
                    }
                })
            })
            .unwrap_or(0.0);
        sim.max(measured)
    }

    /// Measure one round trip to `peer` and fold it into the RTT table.
    pub async fn ping_peer(&self, peer: &str) -> DiscoveryResult<Duration> {
        let nonce = self.nonce.fetch_add(1, Ordering::Relaxed);
        // Short, but never shorter than a few simulated WAN round trips.
        let timeout = self
            .cfg
            .transport
            .request_timeout
            .min(Duration::from_secs(2))
            .max(Duration::from_millis(
                self.cfg.transport.simulated_rtt_ms * 4,
            ));
        let started = Instant::now();
        let outcome = self
            .transport
            .request_with_timeout(peer, &Message::Ping(Ping { nonce }), timeout)
            .await;

        match outcome {
            Ok(Message::Pong(p)) if p.nonce == nonce => {
                let rtt = started.elapsed();
                self.record_rtt(peer, rtt);
                self.registry.touch(peer);
                Ok(rtt)
            }
            Ok(_) => {
                self.record_ping_failure(peer);
                Err(DiscoveryError::Transport(
                    "ping answered with wrong message".into(),
                ))
            }
            Err(e) => {
                self.record_ping_failure(peer);
                Err(e.into())
            }
        }
    }

    pub(super) fn record_rtt(&self, peer: &str, rtt: Duration) {
        let link_stat = self.transport.peer_link_stat(peer);
        if let Ok(mut rtts) = self.rtts.write() {
            let stats = rtts.entry(peer.to_string()).or_insert(RttStats {
                latest: rtt,
                ewma: rtt,
                jitter: Duration::ZERO,
                samples: 0,
                consecutive_failures: 0,
                loss_rate: 0.0,
                retransmit_rate: 0.0,
                estimated_bw_mbps: 0.0,
                effective_mtu: 0,
                lost_packets: 0,
                sent_packets: 0,
            });
            stats.latest = rtt;
            if stats.samples == 0 {
                stats.ewma = rtt;
                stats.jitter = Duration::ZERO;
            } else {
                let diff = stats.ewma.abs_diff(rtt);
                stats.jitter = stats.jitter.mul_f64(0.75) + diff.mul_f64(0.25);
                stats.ewma = stats.ewma.mul_f64(0.8) + rtt.mul_f64(0.2);
            }
            stats.samples += 1;
            stats.consecutive_failures = 0;
            if let Some(snap) = link_stat {
                stats.loss_rate = snap.loss_rate;
                stats.retransmit_rate = snap.retransmit_rate;
                stats.estimated_bw_mbps = snap.estimated_bw_mbps;
                stats.effective_mtu = snap.current_mtu;
                stats.lost_packets = snap.lost_packets;
                stats.sent_packets = snap.sent_packets;
            }
            let effective = stats.ewma + stats.jitter.mul_f64(1.5);
            self.registry
                .update_rtt_with_jitter(peer, stats.ewma, effective);
        }
    }

    /// Combined QUIC path + RTT snapshot for `peer`, if measured.
    pub fn peer_path_snapshot(&self, peer: &str) -> Option<crate::transport::PeerPathSnapshot> {
        if let Some(snap) = self.transport.peer_link_stat(peer) {
            return Some(snap);
        }
        let rtts = self.rtts.read().ok()?;
        let s = rtts.get(peer)?;
        Some(crate::transport::PeerPathSnapshot {
            rtt_ms: s.ewma.as_secs_f64() * 1000.0,
            jitter_ms: s.jitter.as_secs_f64() * 1000.0,
            loss_rate: s.loss_rate,
            retransmit_rate: s.retransmit_rate,
            congestion_events: 0,
            current_mtu: s.effective_mtu,
            estimated_bw_mbps: s.estimated_bw_mbps,
            lost_packets: s.lost_packets,
            sent_packets: s.sent_packets,
        })
    }

    /// Smoothed jitter (mean deviation) to `peer` in milliseconds, if measured.
    pub fn peer_jitter_ms(&self, peer: &str) -> Option<f64> {
        self.rtts
            .read()
            .ok()?
            .get(peer)
            .map(|s| s.jitter.as_secs_f64() * 1000.0)
    }

    fn record_ping_failure(&self, peer: &str) {
        let failures = match self.rtts.write() {
            Ok(mut rtts) => {
                let stats = rtts.entry(peer.to_string()).or_insert(RttStats {
                    latest: Duration::ZERO,
                    ewma: Duration::ZERO,
                    jitter: Duration::ZERO,
                    samples: 0,
                    consecutive_failures: 0,
                    loss_rate: 0.0,
                    retransmit_rate: 0.0,
                    estimated_bw_mbps: 0.0,
                    effective_mtu: 0,
                    lost_packets: 0,
                    sent_packets: 0,
                });
                stats.consecutive_failures += 1;
                stats.consecutive_failures
            }
            Err(_) => return,
        };
        // Seeds are kept: we must be able to re-register when they return.
        let is_bootstrap = lock(&self.bootstrap).iter().any(|p| p == peer);
        if failures >= MAX_PING_FAILURES && !is_bootstrap {
            warn!(peer = %short(peer), failures, "peer unresponsive; dropping");
            self.forget_peer(peer);
            if let Ok(mut rtts) = self.rtts.write() {
                rtts.remove(peer);
            }
        }
    }

    pub(super) async fn ping_loop(net: Arc<Self>, mut shutdown: watch::Receiver<bool>) {
        let mut ticker = tokio::time::interval(net.cfg.ping_interval);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                _ = ticker.tick() => {}
                _ = shutdown.changed() => return,
            }
            let mut round = JoinSet::new();
            for peer in net.transport.connected_peers() {
                let net = net.clone();
                round.spawn(async move {
                    let _ = net.ping_peer(&peer).await;
                });
            }
            while round.join_next().await.is_some() {}
        }
    }

    pub(super) async fn heartbeat_loop(net: Arc<Self>, mut shutdown: watch::Receiver<bool>) {
        let mut ticker = tokio::time::interval(net.cfg.heartbeat_interval);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                _ = ticker.tick() => {}
                _ = shutdown.changed() => return,
            }
            let Some(register) = net.local_register() else {
                continue;
            };
            if net.host_locally.load(Ordering::Relaxed) {
                let local = PeerHeartbeat {
                    capability: register.capability.clone(),
                    load: register.load.clone(),
                    kv_prefix_bloom: register.kv_prefix_bloom.clone(),
                    kv_block_tokens: register.kv_block_tokens,
                    hardware: register.hardware.clone(),
                    link_rtt_ms: register.link_rtt_ms,
                };
                let _ = net.registry.heartbeat(net.local_peer_id(), local);
            }

            let mut round = JoinSet::new();
            for peer in net.mesh_peers() {
                let net = net.clone();
                let heartbeat = Message::PeerHeartbeat(PeerHeartbeat {
                    capability: register.capability.clone(),
                    load: register.load.clone(),
                    kv_prefix_bloom: register.kv_prefix_bloom.clone(),
                    kv_block_tokens: register.kv_block_tokens,
                    hardware: register.hardware.clone(),
                    link_rtt_ms: net
                        .transport
                        .peer_link_stats()
                        .get(&peer)
                        .map(|s| s.rtt_ms as f32),
                });
                round.spawn(async move {
                    let bootstrap_addr = lock(&net.bootstrap_addrs).get(&peer).copied();
                    let is_bootstrap = bootstrap_addr.is_some();
                    // With a short idle timeout a seed link can drop on a network
                    // blip and is not re-dialed on demand once gone; make it again.
                    if !net.transport.is_connected(&peer) {
                        let addr = bootstrap_addr.or_else(|| {
                            net.registry
                                .capability_of(&peer)
                                .and_then(|c| super::dialable_addr(&c.listen_addr))
                        });
                        let Some(addr) = addr else {
                            if !is_bootstrap {
                                lock(&net.mesh).remove(&peer);
                                lock(&net.mesh_conn_ids).remove(&peer);
                            }
                            return;
                        };
                        // Non-bootstrap peers that hung up on purpose have shut down for good;
                        // persistent-identity bootstrap / DNS-seed nodes may restart on the same PeerId.
                        if (!is_bootstrap && net.transport.has_departed(&peer))
                            || !net.try_claim_dial(&peer)
                        {
                            return;
                        }
                        let redial = net.cfg.transport.redial_timeout;
                        if net
                            .transport
                            .connect_within(addr, Some(&peer), redial)
                            .await
                            .is_err()
                        {
                            return;
                        }
                        debug!(peer = %short(&peer), "re-established the seed connection");
                        let _ = net.register_with(&peer).await;
                        return;
                    }
                    let current_cid = net.transport.connection_stable_id(&peer);
                    let registered_on_conn = current_cid.is_some()
                        && lock(&net.mesh_conn_ids).get(&peer).copied() == current_cid;
                    if !registered_on_conn || !net.registry.contains(&peer) {
                        let _ = net.register_with(&peer).await;
                        return;
                    }
                    match net.transport.request(&peer, &heartbeat).await {
                        Ok(Message::PeerDirectorySync(sync)) => net.discover(sync.peers),
                        Ok(_) => {}
                        // The peer restarted or evicted us: join again.
                        Err(TransportError::Remote {
                            code: RpcErrorCode::Rejected,
                            ..
                        }) => {
                            let _ = net.register_with(&peer).await;
                        }
                        Err(TransportError::Io(e)) => {
                            if !net.transport.is_connected(&peer) {
                                lock(&net.mesh_conn_ids).remove(&peer);
                            }
                            debug!(peer = %short(&peer), error = %e, "heartbeat failed");
                        }
                        Err(e) => debug!(peer = %short(&peer), error = %e, "heartbeat failed"),
                    }
                });
            }
            tokio::select! {
                _ = async { while round.join_next().await.is_some() {} } => {}
                _ = shutdown.changed() => {
                    round.abort_all();
                    return;
                }
            }
        }
    }

    pub(super) async fn eviction_loop(net: Arc<Self>, mut shutdown: watch::Receiver<bool>) {
        let mut ticker = tokio::time::interval(net.cfg.stale_after / 2);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                _ = ticker.tick() => {}
                _ = shutdown.changed() => return,
            }
            for peer in net.registry.evict_stale(net.cfg.stale_after) {
                if peer == *net.local_peer_id() {
                    continue;
                }
                warn!(peer = %short(&peer), "evicted stale peer");
                net.revoke_peer_admission(&peer);
                lock(&net.mesh).remove(&peer);
                lock(&net.mesh_conn_ids).remove(&peer);
                net.transport.disconnect(&peer);
            }
        }
    }
}
