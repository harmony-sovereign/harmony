#!/usr/bin/env bash
set -euo pipefail

SYSCTL_CONF="/etc/sysctl.d/99-harmony-quic.conf"
DRY_RUN=0
NO_PERSIST=0
IFACE=""
MTU=""

usage() {
  cat <<'EOF'
Usage: tune-host-network.sh [--dry-run] [--no-persist] [--iface <IFACE> --mtu <MTU>]

Configures bare-metal / VM Linux UDP socket buffers, backlog, and busy-poll
sysctls for low-latency Harmony Sovereign QUIC activation transport.

Options:
  --dry-run           Print planned changes without modifying the host
  --no-persist        Apply live sysctl values only (skip /etc/sysctl.d drop-in)
  --iface <IFACE>     Optional network interface for MTU tuning (requires --mtu)
  --mtu <MTU>         Optional interface MTU (e.g. 9000 for Jumbo frames)
  -h, --help          Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --no-persist)
      NO_PERSIST=1
      shift
      ;;
    --iface)
      IFACE="${2:-}"
      shift 2
      ;;
    --mtu)
      MTU="${2:-}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "Error: tune-host-network.sh is intended for Linux hosts only." >&2
  exit 1
fi

if [[ -n "$IFACE" && -z "$MTU" ]] || [[ -z "$IFACE" && -n "$MTU" ]]; then
  echo "Error: --iface and --mtu must be provided together." >&2
  exit 2
fi

if [[ "$DRY_RUN" -eq 0 && "${EUID:-$(id -u)}" -ne 0 ]]; then
  echo "Error: root privileges required. Re-run with: sudo $0 $*" >&2
  exit 1
fi

read -r -d '' DESIRED_SYSCTL <<'EOF' || true
# Harmony Sovereign low-latency QUIC / UDP activation transport tuning
net.core.rmem_max = 33554432
net.core.wmem_max = 33554432
net.core.rmem_default = 4194304
net.core.wmem_default = 4194304
net.core.netdev_max_backlog = 16384
net.core.busy_read = 50
net.core.busy_poll = 50
EOF

SYSCTL_PAIRS=(
  "net.core.rmem_max=33554432"
  "net.core.wmem_max=33554432"
  "net.core.rmem_default=4194304"
  "net.core.wmem_default=4194304"
  "net.core.netdev_max_backlog=16384"
  "net.core.busy_read=50"
  "net.core.busy_poll=50"
)

if [[ "$NO_PERSIST" -eq 0 ]]; then
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] Would ensure ${SYSCTL_CONF} contains:"
    printf '%s\n' "$DESIRED_SYSCTL"
    echo "[dry-run] Would run: sysctl -p ${SYSCTL_CONF}"
  else
    EXISTING=""
    if [[ -f "$SYSCTL_CONF" ]]; then
      EXISTING="$(cat "$SYSCTL_CONF")"
    fi
    if [[ "$EXISTING" != "$DESIRED_SYSCTL" ]]; then
      install -d -m 0755 "$(dirname "$SYSCTL_CONF")"
      printf '%s\n' "$DESIRED_SYSCTL" > "$SYSCTL_CONF"
      echo "Updated ${SYSCTL_CONF}"
    else
      echo "${SYSCTL_CONF} is already up to date"
    fi
    sysctl -p "$SYSCTL_CONF"
  fi
else
  for kv in "${SYSCTL_PAIRS[@]}"; do
    if [[ "$DRY_RUN" -eq 1 ]]; then
      echo "[dry-run] sysctl -w ${kv}"
    else
      sysctl -w "$kv"
    fi
  done
fi

if [[ -n "$IFACE" ]]; then
  if [[ ! -d "/sys/class/net/${IFACE}" ]]; then
    echo "Error: network interface '${IFACE}' not found under /sys/class/net/" >&2
    exit 1
  fi
  if ! [[ "$MTU" =~ ^[0-9]+$ ]] || [[ "$MTU" -lt 1280 || "$MTU" -gt 9216 ]]; then
    echo "Error: invalid MTU '${MTU}' (expected 1280..9216)" >&2
    exit 2
  fi
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] ip link set dev \"${IFACE}\" mtu ${MTU}"
  else
    ip link set dev "$IFACE" mtu "$MTU"
    echo "Set ${IFACE} MTU to ${MTU}"
  fi
  PAYLOAD_SIZE=$((MTU - 28))
  cat <<EOF

To persist MTU ${MTU} on ${IFACE}:
  # Netplan (/etc/netplan/99-harmony-mtu.yaml):
  network:
    version: 2
    ethernets:
      ${IFACE}:
        mtu: ${MTU}

  # NetworkManager (nmcli):
  sudo nmcli connection modify "<CON_NAME>" 802-3-ethernet.mtu ${MTU}

  # systemd-networkd (/etc/systemd/network/10-${IFACE}.link):
  [Match]
  OriginalName=${IFACE}
  [Link]
  MTUBytes=${MTU}

Verify end-to-end L2 switch Jumbo path (no fragmentation):
  ping -M do -s ${PAYLOAD_SIZE} -c 3 <PEER_IP>
EOF
fi
