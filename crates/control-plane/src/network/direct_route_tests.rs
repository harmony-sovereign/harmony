use super::{DirectRouteResolver, DEFAULT_HOP_DIAL_TIMEOUT};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::time::Duration;

#[test]
fn direct_route_resolver_prefers_loopback_shortcut_for_same_host_multi_gpu() {
    let resolver = DirectRouteResolver::new(
        SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 7777),
        Some(SocketAddr::new(
            IpAddr::V4(Ipv4Addr::new(192, 168, 1, 50)),
            7777,
        )),
        DEFAULT_HOP_DIAL_TIMEOUT,
    );
    let candidates = resolver.resolve_candidates(
        Some("192.168.1.50:7778"),
        Some("192.168.1.50:7778"),
        None,
        None,
    );
    assert_eq!(
        candidates,
        vec![
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 7778),
            SocketAddr::new(IpAddr::V4(Ipv4Addr::new(192, 168, 1, 50)), 7778),
        ]
    );
}

#[test]
fn direct_route_resolver_falls_back_to_hop_hint_before_gossip_converges() {
    let resolver = DirectRouteResolver::new(
        SocketAddr::new(IpAddr::V4(Ipv4Addr::new(10, 42, 0, 10)), 7777),
        None,
        Duration::from_millis(1200),
    );
    assert_eq!(resolver.hop_dial_timeout(), Duration::from_millis(1200));

    let candidates = resolver.resolve_candidates(
        None,
        Some("10.42.0.11:7777"),
        Some(SocketAddr::new(
            IpAddr::V4(Ipv4Addr::new(10, 42, 0, 12)),
            7777,
        )),
        None,
    );
    assert_eq!(
        candidates,
        vec![
            SocketAddr::new(IpAddr::V4(Ipv4Addr::new(10, 42, 0, 11)), 7777),
            SocketAddr::new(IpAddr::V4(Ipv4Addr::new(10, 42, 0, 12)), 7777),
        ]
    );
}

#[test]
fn direct_route_resolver_filters_unspecified_multicast_and_zero_port_and_supports_v6() {
    let resolver = DirectRouteResolver::new(
        SocketAddr::new(IpAddr::V6(Ipv6Addr::new(0xfe80, 0, 0, 0, 0, 0, 0, 1)), 7777),
        None,
        Duration::from_millis(10),
    );
    // Clamped to >= 100ms
    assert_eq!(resolver.hop_dial_timeout(), Duration::from_millis(100));

    let candidates = resolver.resolve_candidates(
        Some("0.0.0.0:7777"),
        Some("224.0.0.1:7777"),
        Some(SocketAddr::new(
            IpAddr::V6(Ipv6Addr::new(0xfe80, 0, 0, 0, 0, 0, 0, 1)),
            7779,
        )),
        Some(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0)),
    );
    assert_eq!(
        candidates,
        vec![
            SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), 7779),
            SocketAddr::new(IpAddr::V6(Ipv6Addr::new(0xfe80, 0, 0, 0, 0, 0, 0, 1)), 7779),
        ]
    );
}
