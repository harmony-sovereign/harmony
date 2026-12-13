//! Native HTTPS (`rustls`) PEM loader and bounded-concurrency TLS acceptor
//! for the Harmony Sovereign HTTP gateway.

use anyhow::{bail, Context, Result};
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{mpsc, Semaphore};
use tokio_rustls::server::TlsStream;
use tokio_rustls::TlsAcceptor;
use tracing::debug;

const MAX_CONCURRENT_TLS_HANDSHAKES: usize = 128;
const TLS_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);

/// Validated `rustls` TLS server configuration for the HTTP gateway.
#[derive(Clone)]
pub struct HttpTlsConfig {
    acceptor: TlsAcceptor,
}

impl HttpTlsConfig {
    /// Load a PEM certificate chain and matching private key (PKCS#8, PKCS#1 RSA, or SEC1 EC)
    /// into a `rustls` TLS 1.2/1.3 server acceptor configured for `http/1.1` ALPN.
    pub fn from_pem_files(cert_path: &Path, key_path: &Path) -> Result<Self> {
        let cert_bytes = std::fs::read(cert_path)
            .with_context(|| format!("reading HTTP TLS certificate {}", cert_path.display()))?;
        let certs: Vec<CertificateDer<'static>> = CertificateDer::pem_slice_iter(&cert_bytes)
            .collect::<std::result::Result<Vec<_>, _>>()
            .with_context(|| format!("parsing PEM certificate(s) in {}", cert_path.display()))?;
        if certs.is_empty() {
            bail!(
                "HTTP TLS certificate file {} contains no PEM certificates",
                cert_path.display()
            );
        }

        let key_bytes = std::fs::read(key_path)
            .with_context(|| format!("reading HTTP TLS private key {}", key_path.display()))?;
        let key = PrivateKeyDer::from_pem_slice(&key_bytes)
            .with_context(|| format!("parsing PEM private key in {}", key_path.display()))?;

        let provider = Arc::new(rustls::crypto::ring::default_provider());
        let mut server_cfg = rustls::ServerConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .context("configuring TLS protocol versions for HTTP gateway")?
            .with_no_client_auth()
            .with_single_cert(certs, key)
            .context("configuring HTTP gateway TLS certificate and private key")?;
        server_cfg.alpn_protocols = vec![b"http/1.1".to_vec()];

        Ok(Self {
            acceptor: TlsAcceptor::from(Arc::new(server_cfg)),
        })
    }

    pub(super) fn acceptor(&self) -> TlsAcceptor {
        self.acceptor.clone()
    }
}

/// [`axum::serve::Listener`] wrapping a [`TcpListener`] with bounded-concurrency
/// non-blocking TLS handshakes so slow clients cannot stall other connections.
pub(super) struct TlsTcpListener {
    local_addr: SocketAddr,
    rx: mpsc::Receiver<(TlsStream<TcpStream>, SocketAddr)>,
    accept_task: tokio::task::JoinHandle<()>,
}

impl TlsTcpListener {
    pub(super) fn new(listener: TcpListener, tls: HttpTlsConfig) -> std::io::Result<Self> {
        let local_addr = listener.local_addr()?;
        let (tx, rx) = mpsc::channel(MAX_CONCURRENT_TLS_HANDSHAKES);
        let acceptor = tls.acceptor();
        let permits = Arc::new(Semaphore::new(MAX_CONCURRENT_TLS_HANDSHAKES));

        let accept_task = tokio::spawn(async move {
            loop {
                let (stream, addr) = tokio::select! {
                    _ = tx.closed() => break,
                    res = listener.accept() => match res {
                        Ok(pair) => pair,
                        Err(_) => {
                            tokio::time::sleep(Duration::from_millis(25)).await;
                            continue;
                        }
                    }
                };
                let _ = stream.set_nodelay(true);

                let Ok(permit) = permits.clone().try_acquire_owned() else {
                    debug!(%addr, "dropping HTTP TLS connection: concurrent handshake limit reached");
                    continue;
                };
                let tx_conn = tx.clone();
                let acceptor_conn = acceptor.clone();
                tokio::spawn(async move {
                    let _permit = permit;
                    match tokio::time::timeout(TLS_HANDSHAKE_TIMEOUT, acceptor_conn.accept(stream))
                        .await
                    {
                        Ok(Ok(tls_stream)) => {
                            let _ = tx_conn.send((tls_stream, addr)).await;
                        }
                        Ok(Err(err)) => {
                            debug!(%addr, error = %err, "HTTP TLS handshake failed");
                        }
                        Err(_) => {
                            debug!(%addr, "HTTP TLS handshake timed out");
                        }
                    }
                });
            }
        });

        Ok(Self {
            local_addr,
            rx,
            accept_task,
        })
    }
}

impl Drop for TlsTcpListener {
    fn drop(&mut self) {
        self.accept_task.abort();
    }
}

impl axum::serve::Listener for TlsTcpListener {
    type Io = TlsStream<TcpStream>;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        match self.rx.recv().await {
            Some(pair) => pair,
            None => std::future::pending().await,
        }
    }

    fn local_addr(&self) -> std::io::Result<Self::Addr> {
        Ok(self.local_addr)
    }
}
