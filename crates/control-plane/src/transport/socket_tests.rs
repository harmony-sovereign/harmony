use super::*;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};

#[test]
fn bind_tuned_udp_socket_binds_ipv4_and_ipv6_with_buffer_and_busy_poll_options() {
    let v4_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
    let (sock_v4, stats_v4) =
        bind_tuned_udp_socket(v4_addr, 16 * 1024 * 1024, 16 * 1024 * 1024, 50)
            .expect("bind tuned IPv4 UDP socket");
    let bound_v4 = sock_v4.local_addr().expect("v4 local_addr");
    assert_eq!(bound_v4.ip(), IpAddr::V4(Ipv4Addr::LOCALHOST));
    assert_ne!(bound_v4.port(), 0);
    assert!(stats_v4.granted_recv_bytes > 0);
    assert!(stats_v4.granted_send_bytes > 0);

    // udp_busy_poll_us = 0 disables busy polling cleanly
    let (sock_v4_off, _) = bind_tuned_udp_socket(v4_addr, 16 * 1024 * 1024, 16 * 1024 * 1024, 0)
        .expect("bind tuned IPv4 UDP socket with busy_poll=0");
    assert_ne!(sock_v4_off.local_addr().unwrap().port(), 0);

    // IPv6 loopback (best-effort if host has IPv6 enabled)
    let v6_addr = SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), 0);
    if let Ok((sock_v6, stats_v6)) =
        bind_tuned_udp_socket(v6_addr, 16 * 1024 * 1024, 16 * 1024 * 1024, 50)
    {
        let bound_v6 = sock_v6.local_addr().expect("v6 local_addr");
        assert_eq!(bound_v6.ip(), IpAddr::V6(Ipv6Addr::LOCALHOST));
        assert_ne!(bound_v6.port(), 0);
        assert!(stats_v6.granted_recv_bytes > 0);
    }
}
