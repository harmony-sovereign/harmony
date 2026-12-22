//! CA-less mutual TLS 1.3 identity setup for QUIC endpoints.
//!
//! Each node generates an ephemeral self-signed certificate whose SHA-256
//! digest becomes its [`PeerId`]. [`PeerCertVerifier`] skips CA chain
//! validation while enforcing TLS 1.3 handshake signature verification plus
//! live allowlist / revocation checks so a remote peer cannot claim an identity
//! without holding its private key and unauthorized/revoked peers are rejected
//! during the TLS handshake.

use super::{tls_err, TransportConfig, TransportResult};
use protocol::PeerId;
use quinn::crypto::rustls::{QuicClientConfig, QuicServerConfig};
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::{
    verify_tls12_signature, verify_tls13_signature, CryptoProvider, WebPkiSupportedAlgorithms,
};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer, ServerName, UnixTime};
use rustls::server::danger::{ClientCertVerified, ClientCertVerifier};
use rustls::{DigitallySignedStruct, DistinguishedName, SignatureScheme};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::sync::{Arc, RwLock};
use std::time::Duration;
use zeroize::{Zeroize, Zeroizing};

const ALPN: &[u8] = b"harmony/1";
/// Server name presented on dial; the verifier ignores it (identity is the cert hash).
pub(super) const SERVER_NAME: &str = "harmony.peer";
const IDENTITY_FILE_MAGIC: &[u8; 16] = b"HARMONY_ID_V1\0\0\0";

/// Live TLS-layer peer allowlist and revocation denylist shared with [`PeerCertVerifier`].
#[derive(Debug, Clone, Default)]
pub struct PeerTlsAcl {
    /// Optional exact allowlist of permitted [`PeerId`]s (`None` allows any non-revoked peer).
    pub allowed_peers: Arc<RwLock<Option<HashSet<PeerId>>>>,
    /// Explicitly revoked [`PeerId`]s rejected during TLS handshakes.
    pub revoked_peers: Arc<RwLock<HashSet<PeerId>>>,
}

/// Enforces possession of the matching private key plus live allowlist and revocation state.
#[derive(Debug)]
struct PeerCertVerifier {
    algs: WebPkiSupportedAlgorithms,
    acl: PeerTlsAcl,
}

impl PeerCertVerifier {
    fn verify_peer_acl(&self, end_entity: &CertificateDer<'_>) -> Result<(), rustls::Error> {
        let peer_id = peer_id_from_cert(end_entity);
        match self.acl.revoked_peers.read() {
            Ok(revoked) => {
                if revoked.contains(&peer_id) {
                    super::rejection::record_tls_rejection(
                        &peer_id,
                        super::rejection::TlsRejectionReason::PeerRevoked,
                    );
                    return Err(rustls::Error::InvalidCertificate(
                        rustls::CertificateError::Revoked,
                    ));
                }
            }
            Err(_) => {
                return Err(rustls::Error::General("revoked_peers lock poisoned".into()));
            }
        }
        match self.acl.allowed_peers.read() {
            Ok(allowed) => {
                if let Some(set) = allowed.as_ref() {
                    if !set.contains(&peer_id) {
                        super::rejection::record_tls_rejection(
                            &peer_id,
                            super::rejection::TlsRejectionReason::PeerNotInAllowlist,
                        );
                        return Err(rustls::Error::InvalidCertificate(
                            rustls::CertificateError::ApplicationVerificationFailure,
                        ));
                    }
                }
                Ok(())
            }
            Err(_) => Err(rustls::Error::General("allowed_peers lock poisoned".into())),
        }
    }
}

impl ServerCertVerifier for PeerCertVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        self.verify_peer_acl(end_entity)?;
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        verify_tls12_signature(message, cert, dss, &self.algs)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        verify_tls13_signature(message, cert, dss, &self.algs)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.algs.supported_schemes()
    }
}

impl ClientCertVerifier for PeerCertVerifier {
    fn root_hint_subjects(&self) -> &[DistinguishedName] {
        &[]
    }

    fn verify_client_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _now: UnixTime,
    ) -> Result<ClientCertVerified, rustls::Error> {
        self.verify_peer_acl(end_entity)?;
        Ok(ClientCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        verify_tls12_signature(message, cert, dss, &self.algs)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        verify_tls13_signature(message, cert, dss, &self.algs)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.algs.supported_schemes()
    }
}

/// Derive a node's canonical 64-char hex [`PeerId`] from its DER certificate.
pub(super) fn peer_id_from_cert(cert: &CertificateDer<'_>) -> PeerId {
    let digest = Sha256::digest(cert.as_ref());
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// Extract and hash the remote peer's leaf certificate from an established QUIC connection.
pub(super) fn peer_id_of(conn: &quinn::Connection) -> TransportResult<PeerId> {
    let identity = conn
        .peer_identity()
        .ok_or_else(|| tls_err("peer presented no certificate"))?;
    let certs = identity
        .downcast::<Vec<CertificateDer<'static>>>()
        .map_err(|_| tls_err("unexpected peer identity type"))?;
    let leaf = certs
        .first()
        .ok_or_else(|| tls_err("empty peer certificate chain"))?;
    Ok(peer_id_from_cert(leaf))
}

/// Ephemeral TLS 1.3 identity paired with preconfigured server/client QUIC configs.
pub(super) struct Identity {
    pub(super) peer_id: PeerId,
    pub(super) server: quinn::ServerConfig,
    pub(super) client: quinn::ClientConfig,
}

fn parse_identity_file_bytes(
    bytes: &[u8],
) -> Option<(CertificateDer<'static>, Zeroizing<Vec<u8>>)> {
    if bytes.len() < IDENTITY_FILE_MAGIC.len() + 8 {
        return None;
    }
    if &bytes[..IDENTITY_FILE_MAGIC.len()] != IDENTITY_FILE_MAGIC {
        return None;
    }
    let mut offset = IDENTITY_FILE_MAGIC.len();
    let cert_len = u32::from_le_bytes(bytes.get(offset..offset + 4)?.try_into().ok()?) as usize;
    offset += 4;
    if cert_len == 0 || bytes.len() < offset.checked_add(cert_len)?.checked_add(4)? {
        return None;
    }
    let cert_bytes = bytes[offset..offset + cert_len].to_vec();
    offset += cert_len;
    let key_len = u32::from_le_bytes(bytes.get(offset..offset + 4)?.try_into().ok()?) as usize;
    offset += 4;
    if key_len == 0 || bytes.len() != offset.checked_add(key_len)? {
        return None;
    }
    let key_bytes = Zeroizing::new(bytes[offset..offset + key_len].to_vec());
    Some((CertificateDer::from(cert_bytes), key_bytes))
}

fn load_or_create_identity_file_cert_and_key(
    path: &std::path::Path,
) -> TransportResult<(CertificateDer<'static>, Zeroizing<Vec<u8>>)> {
    if path.is_file() {
        let bytes = Zeroizing::new(std::fs::read(path).map_err(tls_err)?);
        if let Some(pair) = parse_identity_file_bytes(&bytes) {
            return Ok(pair);
        }
    }
    let generated =
        rcgen::generate_simple_self_signed(vec![SERVER_NAME.to_string()]).map_err(tls_err)?;
    let cert = generated.cert.der().clone();
    let key_der = Zeroizing::new(generated.key_pair.serialize_der());
    let cert_len = u32::try_from(cert.as_ref().len())
        .map_err(|_| tls_err("generated certificate exceeds u32 length"))?;
    let key_len = u32::try_from(key_der.len())
        .map_err(|_| tls_err("generated private key exceeds u32 length"))?;

    let mut buf = Zeroizing::new(Vec::with_capacity(
        IDENTITY_FILE_MAGIC.len() + 8 + cert.as_ref().len() + key_der.len(),
    ));
    buf.extend_from_slice(IDENTITY_FILE_MAGIC);
    buf.extend_from_slice(&cert_len.to_le_bytes());
    buf.extend_from_slice(cert.as_ref());
    buf.extend_from_slice(&key_len.to_le_bytes());
    buf.extend_from_slice(&key_der);

    crate::secret_fs::write_secret_file_atomic(path, &buf).map_err(tls_err)?;
    buf.zeroize();
    Ok((cert, key_der))
}

fn load_or_create_identity_file_material(
    path: &std::path::Path,
) -> TransportResult<(CertificateDer<'static>, PrivateKeyDer<'static>)> {
    let (cert, mut key_der) = load_or_create_identity_file_cert_and_key(path)?;
    let key = PrivateKeyDer::from(PrivatePkcs8KeyDer::from(key_der.as_slice().to_vec()));
    key_der.zeroize();
    Ok((cert, key))
}

/// Load a persistent single-file TLS identity or create it atomically, returning its [`PeerId`].
pub fn load_or_create_identity_file(path: &std::path::Path) -> TransportResult<PeerId> {
    let (cert, mut key_der) = load_or_create_identity_file_cert_and_key(path)?;
    key_der.zeroize();
    Ok(peer_id_from_cert(&cert))
}

/// Load a persistent directory-based TLS identity (`node-identity.{cert,key}.der`) or create it,
/// returning the exact [`PeerId`] used by [`QuicTransport`](super::QuicTransport).
pub fn load_or_create_identity_dir(dir: &std::path::Path) -> TransportResult<PeerId> {
    let cfg = TransportConfig {
        identity_dir: Some(dir.to_path_buf()),
        ..TransportConfig::default()
    };
    let (cert, _key) = load_or_create_identity_material(&cfg)?;
    Ok(peer_id_from_cert(&cert))
}

fn load_or_create_identity_material(
    cfg: &TransportConfig,
) -> TransportResult<(CertificateDer<'static>, PrivateKeyDer<'static>)> {
    if let Some(path) = cfg.identity_file.as_deref() {
        return load_or_create_identity_file_material(path);
    }
    if let Some(dir) = cfg.identity_dir.as_deref() {
        let cert_path = dir.join("node-identity.cert.der");
        let key_path = dir.join("node-identity.key.der");
        if cert_path.is_file() && key_path.is_file() {
            let cert_bytes = std::fs::read(&cert_path).map_err(tls_err)?;
            let mut key_bytes = Zeroizing::new(std::fs::read(&key_path).map_err(tls_err)?);
            if !cert_bytes.is_empty() && !key_bytes.is_empty() {
                let cert = CertificateDer::from(cert_bytes);
                let key =
                    PrivateKeyDer::from(PrivatePkcs8KeyDer::from(key_bytes.as_slice().to_vec()));
                key_bytes.zeroize();
                return Ok((cert, key));
            }
        }
        crate::secret_fs::ensure_secret_parent_dir(dir).map_err(tls_err)?;
        let generated =
            rcgen::generate_simple_self_signed(vec![SERVER_NAME.to_string()]).map_err(tls_err)?;
        let cert = generated.cert.der().clone();
        let mut key_der = Zeroizing::new(generated.key_pair.serialize_der());
        std::fs::write(&cert_path, cert.as_ref()).map_err(tls_err)?;
        crate::secret_fs::write_secret_file_atomic(&key_path, &key_der).map_err(tls_err)?;
        let key = PrivateKeyDer::from(PrivatePkcs8KeyDer::from(key_der.as_slice().to_vec()));
        key_der.zeroize();
        return Ok((cert, key));
    }

    let generated =
        rcgen::generate_simple_self_signed(vec![SERVER_NAME.to_string()]).map_err(tls_err)?;
    let cert = generated.cert.der().clone();
    let mut key_der = Zeroizing::new(generated.key_pair.serialize_der());
    let key = PrivateKeyDer::from(PrivatePkcs8KeyDer::from(key_der.as_slice().to_vec()));
    key_der.zeroize();
    Ok((cert, key))
}

/// Generate or reload a self-signed identity and configure QUIC + BBR/flow-control windows.
pub(super) fn build_identity(
    cfg: &TransportConfig,
    acl: Option<PeerTlsAcl>,
) -> TransportResult<Identity> {
    let (cert, key) = load_or_create_identity_material(cfg)?;
    let peer_id = peer_id_from_cert(&cert);

    let provider: Arc<CryptoProvider> = Arc::new(rustls::crypto::ring::default_provider());
    let verifier = Arc::new(PeerCertVerifier {
        algs: provider.signature_verification_algorithms,
        acl: acl.unwrap_or_default(),
    });

    let mut server_tls = rustls::ServerConfig::builder_with_provider(provider.clone())
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(tls_err)?
        .with_client_cert_verifier(verifier.clone())
        .with_single_cert(vec![cert.clone()], key.clone_key())
        .map_err(tls_err)?;
    server_tls.alpn_protocols = vec![ALPN.to_vec()];
    server_tls.send_tls13_tickets = 0;
    server_tls.session_storage = Arc::new(rustls::server::NoServerSessionStorage {});

    let mut client_tls = rustls::ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(tls_err)?
        .dangerous()
        .with_custom_certificate_verifier(verifier)
        .with_client_auth_cert(vec![cert], key)
        .map_err(tls_err)?;
    client_tls.alpn_protocols = vec![ALPN.to_vec()];
    client_tls.resumption = rustls::client::Resumption::disabled();

    let mut transport = quinn::TransportConfig::default();
    transport.max_idle_timeout(Some(
        quinn::IdleTimeout::try_from(cfg.max_idle_timeout).map_err(tls_err)?,
    ));
    transport.keep_alive_interval(Some(cfg.keep_alive_interval));
    transport.max_concurrent_bidi_streams(cfg.max_concurrent_streams.into());
    transport.max_concurrent_uni_streams(0u32.into());
    transport.stream_receive_window(quinn::VarInt::from_u32(cfg.stream_receive_window_bytes));
    transport.receive_window(quinn::VarInt::from_u32(cfg.connection_receive_window_bytes));
    transport.send_window(cfg.send_window_bytes);
    let init_rtt = if cfg.simulated_rtt_ms > 0 {
        Duration::from_millis(cfg.simulated_rtt_ms)
    } else {
        cfg.initial_rtt
    };
    transport.initial_rtt(init_rtt.max(Duration::from_millis(1)));
    if cfg.mtu_discovery_upper_bound == 0 {
        transport.mtu_discovery_config(None);
    } else if cfg.mtu_discovery_upper_bound >= super::MIN_QUIC_MTU_UPPER_BOUND {
        let mut mtu = quinn::MtuDiscoveryConfig::default();
        mtu.upper_bound(cfg.mtu_discovery_upper_bound);
        transport.mtu_discovery_config(Some(mtu));
    }
    if cfg.enable_bbr {
        transport.congestion_controller_factory(Arc::new(quinn::congestion::BbrConfig::default()));
    }
    let transport = Arc::new(transport);

    let mut server = quinn::ServerConfig::with_crypto(Arc::new(
        QuicServerConfig::try_from(Arc::new(server_tls)).map_err(tls_err)?,
    ));
    server.transport_config(transport.clone());

    let mut client = quinn::ClientConfig::new(Arc::new(
        QuicClientConfig::try_from(Arc::new(client_tls)).map_err(tls_err)?,
    ));
    client.transport_config(transport);

    Ok(Identity {
        peer_id,
        server,
        client,
    })
}
