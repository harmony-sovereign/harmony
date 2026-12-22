//! Dynamic / ephemeral free UDP port allocator for supervised multi-GPU workers.

use std::collections::HashSet;
use std::net::{SocketAddr, UdpSocket};
use tracing::info;

const MAX_SEQUENTIAL_PROBES: u16 = 64;

/// Allocate `worker_count` distinct free UDP listen addresses preserving `base_listen.ip()`.
///
/// Temporary `UdpSocket` reservations are held until all ports are chosen so concurrent
/// workers never collide on the same port.
pub fn allocate_worker_listen_addrs(
    base_listen: SocketAddr,
    worker_count: usize,
) -> std::io::Result<Vec<SocketAddr>> {
    if worker_count == 0 {
        return Ok(Vec::new());
    }

    let ip = base_listen.ip();
    let base_port = base_listen.port();
    let mut reservations: Vec<UdpSocket> = Vec::with_capacity(worker_count);
    let mut addrs: Vec<SocketAddr> = Vec::with_capacity(worker_count);
    let mut used_ports: HashSet<u16> = HashSet::with_capacity(worker_count);

    for worker_idx in 0..worker_count {
        let mut bound_sock: Option<UdpSocket> = None;

        if base_port > 0 {
            let start_offset = u16::try_from(worker_idx).unwrap_or(u16::MAX);
            for step in 0..MAX_SEQUENTIAL_PROBES {
                let Some(candidate) = base_port.checked_add(start_offset.saturating_add(step))
                else {
                    break;
                };
                if candidate == 0 || used_ports.contains(&candidate) {
                    continue;
                }
                if let Ok(sock) = UdpSocket::bind(SocketAddr::new(ip, candidate)) {
                    if worker_idx == 0 && candidate != base_port {
                        info!(
                            requested = %base_listen,
                            fallback_port = candidate,
                            "default UDP port occupied; falling back to next free port"
                        );
                    }
                    bound_sock = Some(sock);
                    break;
                }
            }
        }

        let sock = match bound_sock {
            Some(s) => s,
            None => UdpSocket::bind(SocketAddr::new(ip, 0))?,
        };
        let actual_addr = sock.local_addr()?;
        if worker_idx == 0
            && base_port > 0
            && actual_addr.port() != base_port
            && bound_sock_was_ephemeral(base_port, actual_addr.port())
        {
            info!(
                requested = %base_listen,
                fallback_addr = %actual_addr,
                "sequential UDP ports occupied; allocated ephemeral port"
            );
        }
        used_ports.insert(actual_addr.port());
        addrs.push(actual_addr);
        reservations.push(sock);
    }

    drop(reservations);
    Ok(addrs)
}

fn bound_sock_was_ephemeral(base_port: u16, actual_port: u16) -> bool {
    actual_port < base_port || actual_port.saturating_sub(base_port) >= MAX_SEQUENTIAL_PROBES
}
