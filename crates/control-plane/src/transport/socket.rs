//! Cross-platform `socket2` UDP socket builder with `16 MiB` socket buffer
//! negotiation and Linux-only `SO_BUSY_POLL` low-latency polling.

use super::{TransportError, TransportResult};
use socket2::{Domain, Protocol, Socket, Type};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use tracing::{debug, warn};

const FALLBACK_BUFFER_BYTES: &[usize] = &[
    8 * 1024 * 1024,
    4 * 1024 * 1024,
    2 * 1024 * 1024,
    1024 * 1024,
];

static WARNED_BUFFER_CAP: AtomicBool = AtomicBool::new(false);

/// Effective UDP socket buffer sizes observed after OS negotiation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct UdpSocketStats {
    pub granted_recv_bytes: usize,
    pub granted_send_bytes: usize,
}

fn negotiate_socket_buffer(target: usize, mut setter: impl FnMut(usize) -> std::io::Result<()>) {
    if target == 0 {
        return;
    }
    if setter(target).is_ok() {
        return;
    }
    for &fallback in FALLBACK_BUFFER_BYTES {
        if fallback < target && setter(fallback).is_ok() {
            return;
        }
    }
}

fn effective_os_buffer_bytes(reported: usize) -> usize {
    #[cfg(target_os = "linux")]
    {
        // Linux doubles SO_RCVBUF / SO_SNDBUF in getsockopt() for kernel bookkeeping.
        reported / 2
    }
    #[cfg(not(target_os = "linux"))]
    {
        reported
    }
}

fn apply_busy_poll(socket: &Socket, busy_poll_us: u32) {
    #[cfg(target_os = "linux")]
    if busy_poll_us > 0 {
        use std::os::unix::io::AsRawFd;
        let val: libc::c_int = busy_poll_us.min(i32::MAX as u32) as libc::c_int;
        // SAFETY: `socket` owns a valid UDP file descriptor and `val` points to a valid `c_int`.
        let rc = unsafe {
            libc::setsockopt(
                socket.as_raw_fd(),
                libc::SOL_SOCKET,
                libc::SO_BUSY_POLL,
                (&val as *const libc::c_int).cast::<libc::c_void>(),
                std::mem::size_of::<libc::c_int>() as libc::socklen_t,
            )
        };
        if rc != 0 {
            let err = std::io::Error::last_os_error();
            match err.raw_os_error() {
                Some(libc::EPERM) | Some(libc::EACCES) => {
                    debug!(
                        busy_poll_us,
                        "SO_BUSY_POLL requires CAP_NET_ADMIN; continuing without busy polling"
                    );
                }
                _ => {
                    warn!(
                        busy_poll_us,
                        error = %err,
                        "setsockopt(SO_BUSY_POLL) failed; continuing"
                    );
                }
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (socket, busy_poll_us);
    }
}

/// Bind a non-blocking UDP socket with `16 MiB` receive/send buffer fallback and
/// optional Linux `SO_BUSY_POLL`. Never fails due to OS buffer caps or missing `CAP_NET_ADMIN`.
pub(super) fn bind_tuned_udp_socket(
    listen: SocketAddr,
    target_recv_bytes: usize,
    target_send_bytes: usize,
    busy_poll_us: u32,
) -> TransportResult<(std::net::UdpSocket, UdpSocketStats)> {
    let bind_err = |e: std::io::Error| TransportError::Bind(e.to_string());
    let domain = Domain::for_address(listen);
    let socket = Socket::new(domain, Type::DGRAM, Some(Protocol::UDP)).map_err(bind_err)?;
    if listen.is_ipv6() {
        let _ = socket.set_only_v6(false);
    }

    negotiate_socket_buffer(target_recv_bytes, |sz| socket.set_recv_buffer_size(sz));
    negotiate_socket_buffer(target_send_bytes, |sz| socket.set_send_buffer_size(sz));

    let granted_recv_bytes = socket.recv_buffer_size().unwrap_or(0);
    let granted_send_bytes = socket.send_buffer_size().unwrap_or(0);
    let eff_recv = effective_os_buffer_bytes(granted_recv_bytes);
    let eff_send = effective_os_buffer_bytes(granted_send_bytes);

    let recv_capped = target_recv_bytes > 0 && eff_recv < target_recv_bytes / 2;
    let send_capped = target_send_bytes > 0 && eff_send < target_send_bytes / 2;
    if recv_capped || send_capped {
        if WARNED_BUFFER_CAP
            .compare_exchange(false, true, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            warn!(
                requested_recv_bytes = target_recv_bytes,
                granted_recv_bytes = eff_recv,
                requested_send_bytes = target_send_bytes,
                granted_send_bytes = eff_send,
                "OS capped UDP socket buffers below target; run deploy/scripts/tune-host-network.sh on bare-metal Linux hosts"
            );
        } else {
            debug!(
                requested_recv_bytes = target_recv_bytes,
                granted_recv_bytes = eff_recv,
                requested_send_bytes = target_send_bytes,
                granted_send_bytes = eff_send,
                "OS capped UDP socket buffers below target"
            );
        }
    }

    apply_busy_poll(&socket, busy_poll_us);
    socket.bind(&listen.into()).map_err(bind_err)?;
    socket.set_nonblocking(true).map_err(bind_err)?;

    Ok((
        socket.into(),
        UdpSocketStats {
            granted_recv_bytes,
            granted_send_bytes,
        },
    ))
}

#[cfg(test)]
#[path = "socket_tests.rs"]
mod tests;
