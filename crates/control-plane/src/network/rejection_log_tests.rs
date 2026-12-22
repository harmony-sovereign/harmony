use super::rejection_log::{RejectionLogLimiter, RejectionReason, RejectionStage};
use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Level, Metadata, Subscriber};

#[derive(Debug, Clone)]
pub(crate) struct CapturedWarnEvent {
    pub(crate) fields: BTreeMap<String, String>,
    pub(crate) message: String,
}

#[derive(Default)]
struct FieldVisitor {
    fields: BTreeMap<String, String>,
    message: String,
}

impl Visit for FieldVisitor {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        let formatted = format!("{value:?}");
        if field.name() == "message" {
            self.message = formatted;
        } else {
            self.fields.insert(field.name().to_string(), formatted);
        }
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "message" {
            self.message = value.to_string();
        } else {
            self.fields
                .insert(field.name().to_string(), value.to_string());
        }
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        self.fields
            .insert(field.name().to_string(), value.to_string());
    }
}

#[derive(Clone, Default)]
pub(crate) struct WarnCaptureSubscriber {
    events: Arc<Mutex<Vec<CapturedWarnEvent>>>,
}

impl WarnCaptureSubscriber {
    pub(crate) fn events(&self) -> Vec<CapturedWarnEvent> {
        self.events.lock().unwrap().clone()
    }
}

impl Subscriber for WarnCaptureSubscriber {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        *metadata.level() <= Level::WARN
    }

    fn new_span(&self, _span: &Attributes<'_>) -> Id {
        Id::from_u64(1)
    }

    fn record(&self, _span: &Id, _values: &Record<'_>) {}

    fn record_follows_from(&self, _span: &Id, _follows: &Id) {}

    fn event(&self, event: &Event<'_>) {
        if *event.metadata().level() != Level::WARN {
            return;
        }
        let mut visitor = FieldVisitor::default();
        event.record(&mut visitor);
        self.events.lock().unwrap().push(CapturedWarnEvent {
            fields: visitor.fields,
            message: visitor.message,
        });
    }

    fn enter(&self, _span: &Id) {}

    fn exit(&self, _span: &Id) {}
}

#[test]
fn test_limiter_emits_first_event_and_suppresses_within_window() {
    let limiter = RejectionLogLimiter::new(Duration::from_secs(30), 1024);
    let t0 = Instant::now();

    assert_eq!(
        limiter.check_at(
            "peer-a",
            RejectionStage::TlsHandshake,
            RejectionReason::PeerNotInAllowlist,
            t0
        ),
        Some(0)
    );
    assert_eq!(
        limiter.check_at(
            "peer-a",
            RejectionStage::TlsHandshake,
            RejectionReason::PeerNotInAllowlist,
            t0 + Duration::from_secs(1)
        ),
        None
    );
    assert_eq!(
        limiter.check_at(
            "peer-a",
            RejectionStage::TlsHandshake,
            RejectionReason::PeerNotInAllowlist,
            t0 + Duration::from_secs(29)
        ),
        None
    );
}

#[test]
fn test_limiter_reports_suppressed_count_after_window_expires() {
    let limiter = RejectionLogLimiter::new(Duration::from_secs(30), 1024);
    let t0 = Instant::now();

    assert_eq!(
        limiter.check_at(
            "192.168.0.179",
            RejectionStage::LanBeacon,
            RejectionReason::PeerNotInAllowlist,
            t0
        ),
        Some(0)
    );
    for secs in [5, 10, 15, 20] {
        assert_eq!(
            limiter.check_at(
                "192.168.0.179",
                RejectionStage::LanBeacon,
                RejectionReason::PeerNotInAllowlist,
                t0 + Duration::from_secs(secs)
            ),
            None
        );
    }
    assert_eq!(
        limiter.check_at(
            "192.168.0.179",
            RejectionStage::LanBeacon,
            RejectionReason::PeerNotInAllowlist,
            t0 + Duration::from_secs(30)
        ),
        Some(4)
    );
    assert_eq!(
        limiter.check_at(
            "192.168.0.179",
            RejectionStage::LanBeacon,
            RejectionReason::PeerNotInAllowlist,
            t0 + Duration::from_secs(35)
        ),
        None
    );
    assert_eq!(
        limiter.check_at(
            "192.168.0.179",
            RejectionStage::LanBeacon,
            RejectionReason::PeerNotInAllowlist,
            t0 + Duration::from_secs(60)
        ),
        Some(1)
    );
}

#[test]
fn test_limiter_isolates_distinct_peers_and_reasons() {
    let limiter = RejectionLogLimiter::new(Duration::from_secs(30), 1024);
    let t0 = Instant::now();

    assert_eq!(
        limiter.check_at(
            "peer-a",
            RejectionStage::RpcAllowlist,
            RejectionReason::PeerNotInAllowlist,
            t0
        ),
        Some(0)
    );
    assert_eq!(
        limiter.check_at(
            "peer-b",
            RejectionStage::RpcAllowlist,
            RejectionReason::PeerNotInAllowlist,
            t0 + Duration::from_secs(1)
        ),
        Some(0)
    );
    assert_eq!(
        limiter.check_at(
            "peer-a",
            RejectionStage::RpcAdmission,
            RejectionReason::AdmissionProofInvalid,
            t0 + Duration::from_secs(2)
        ),
        Some(0)
    );
}

#[test]
fn test_limiter_evicts_oldest_entry_at_capacity_bound() {
    let limiter = RejectionLogLimiter::new(Duration::from_secs(30), 1024);
    let t0 = Instant::now();

    for i in 0..1025u64 {
        let key = format!("10.0.{}.{}", i / 256, i % 256);
        assert_eq!(
            limiter.check_at(
                &key,
                RejectionStage::TlsHandshake,
                RejectionReason::PeerNotInAllowlist,
                t0 + Duration::from_millis(i)
            ),
            Some(0)
        );
    }
    assert_eq!(limiter.tracked_len(), 1024);
    assert_eq!(
        limiter.check_at(
            "10.0.0.0",
            RejectionStage::TlsHandshake,
            RejectionReason::PeerNotInAllowlist,
            t0 + Duration::from_millis(1025)
        ),
        Some(0)
    );
    assert_eq!(limiter.tracked_len(), 1024);
}

#[test]
fn test_emit_rejection_warn_formats_structured_fields_without_secrets() {
    let capture = WarnCaptureSubscriber::default();
    let limiter = RejectionLogLimiter::new(Duration::from_secs(30), 1024);
    let t0 = Instant::now();
    let addr: SocketAddr = "192.168.0.179:7777".parse().unwrap();
    let peer_fp = "9b9b336fc2f70000000000000000000000000000000000000000000000000000";

    tracing::subscriber::with_default(capture.clone(), || {
        limiter.emit_rejection_warn_at(
            Some(peer_fp),
            Some(addr),
            RejectionStage::TlsHandshake,
            RejectionReason::PeerNotInAllowlist,
            t0,
        );
        limiter.emit_rejection_warn_at(
            Some(peer_fp),
            Some(addr),
            RejectionStage::TlsHandshake,
            RejectionReason::PeerNotInAllowlist,
            t0 + Duration::from_secs(5),
        );
        limiter.emit_rejection_warn_at(
            Some(peer_fp),
            Some(addr),
            RejectionStage::TlsHandshake,
            RejectionReason::PeerNotInAllowlist,
            t0 + Duration::from_secs(31),
        );
    });

    let events = capture.events();
    assert_eq!(events.len(), 2);
    assert!(events[0]
        .message
        .contains("rejected unauthorized peer connection"));
    assert_eq!(
        events[0].fields.get("peer_id").map(String::as_str),
        Some(peer_fp)
    );
    assert_eq!(
        events[0].fields.get("remote_addr").map(String::as_str),
        Some("192.168.0.179:7777")
    );
    assert_eq!(
        events[0].fields.get("stage").map(String::as_str),
        Some("tls_handshake")
    );
    assert_eq!(
        events[0].fields.get("reason").map(String::as_str),
        Some("peer_not_in_allowlist")
    );
    assert_eq!(
        events[0].fields.get("suppressed_count").map(String::as_str),
        Some("0")
    );
    assert_eq!(
        events[1].fields.get("suppressed_count").map(String::as_str),
        Some("1")
    );
}
