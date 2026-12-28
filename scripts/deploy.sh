#!/usr/bin/env bash
set -euo pipefail

OPTIPLEX="root@192.168.0.235"
IMAGE="localhost/harmony"
SHA="${1:-$(git rev-parse --short HEAD)}"
TAR_PATH="/tmp/harmony-${SHA}.tar"
CTL_SOCK="/tmp/ssh-mux-optiplex-$$"
SSH_OPTS=(-o ControlMaster=auto -o ControlPath="${CTL_SOCK}" -o ControlPersist=60)

cleanup() {
  rm -f "${TAR_PATH}"
  ssh -O exit "${SSH_OPTS[@]}" "${OPTIPLEX}" 2>/dev/null || true
}
trap cleanup EXIT

echo "==> Deploying ${IMAGE}:${SHA}"

echo "==> Building image..."
podman build -t "${IMAGE}:${SHA}" .

echo "==> Importing into Lenovo K3s..."
podman save "${IMAGE}:${SHA}" | sudo k3s ctr images import -

echo "==> Connecting to OptiPlex (enter password once)..."
podman save -o "${TAR_PATH}" "${IMAGE}:${SHA}"
scp "${SSH_OPTS[@]}" "${TAR_PATH}" "${OPTIPLEX}:/tmp/"
ssh "${SSH_OPTS[@]}" "${OPTIPLEX}" "k3s ctr images import ${TAR_PATH} && rm -f ${TAR_PATH}"

echo "==> Verifying images on both nodes..."
sudo k3s ctr images list | grep "${SHA}"
ssh "${SSH_OPTS[@]}" "${OPTIPLEX}" "k3s ctr images list | grep ${SHA}"

echo "==> Updating Kubernetes workloads..."
kubectl set image deploy/harmony-gateway "gateway=${IMAGE}:${SHA}"
kubectl set image statefulset/harmony-worker "worker=${IMAGE}:${SHA}"

kubectl rollout status deploy/harmony-gateway
kubectl rollout status statefulset/harmony-worker

kubectl get pods -o wide
