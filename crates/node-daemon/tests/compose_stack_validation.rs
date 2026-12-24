//! Phase 1 Docker Compose quickstart & observability artifact verification.

use std::fs;
use std::path::{Path, PathBuf};

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn must_read(path: &Path) -> String {
    assert!(
        path.is_file(),
        "expected compose stack file to exist: {}",
        path.display()
    );
    fs::read_to_string(path).unwrap_or_else(|e| panic!("failed reading {}: {e}", path.display()))
}

#[test]
fn test_docker_compose_stack_and_observability_files() {
    let root = workspace_root();

    let compose = must_read(&root.join("docker-compose.yml"));
    for required in [
        "worker-1:",
        "worker-2:",
        "gateway:",
        "prometheus:",
        "grafana:",
        "0-14",
        "14-28",
        "7777",
        "7778",
        "7779",
        "8000",
        "HARMONY_CLUSTER_SECRET",
        "HARMONY_API_KEY",
        "--audit-log-path",
        "/models:ro",
        "healthcheck:",
        "deploy/grafana/prometheus.yml",
        "deploy/grafana/harmony-dashboard.json",
    ] {
        assert!(
            compose.contains(required),
            "docker-compose.yml missing required token `{required}`"
        );
    }
    assert!(
        !compose.contains("dev-swarm-cluster-secret")
            && !compose.contains("harmony-dev-cluster-secret"),
        "docker-compose.yml must not contain a hardcoded default cluster secret"
    );
    assert!(
        compose.contains("HARMONY_CLUSTER_SECRET:?"),
        "docker-compose.yml must require HARMONY_CLUSTER_SECRET to be set explicitly"
    );
    assert!(
        compose.contains("${GATEWAY_BIND_IP:-127.0.0.1}:${GATEWAY_PORT:-8000}:8000/tcp")
            && !compose.contains("\"8000:8000/tcp\""),
        "docker-compose.yml must bind the gateway HTTP port to 127.0.0.1 by default"
    );

    let gpu_compose = must_read(&root.join("deploy/compose/docker-compose.gpu.yml"));
    assert!(
        gpu_compose.contains("driver: nvidia") && gpu_compose.contains("devices:"),
        "GPU override must configure NVIDIA Container Toolkit device reservations"
    );

    let env_example = must_read(&root.join(".env.example"));
    for var in [
        "MODEL_DIR",
        "HARMONY_CLUSTER_SECRET",
        "HARMONY_API_KEY",
        "RAYON_NUM_THREADS",
        "WORKER_1_LAYERS",
        "WORKER_2_LAYERS",
    ] {
        assert!(
            env_example.contains(var),
            ".env.example must document `{var}`"
        );
    }

    assert!(
        !root.join("deploy/compose/prometheus.yml").exists(),
        "duplicate deploy/compose/prometheus.yml must be removed"
    );
    assert!(
        !root
            .join("deploy/compose/grafana/dashboards/harmony-dashboard.json")
            .exists(),
        "duplicate deploy/compose/grafana/dashboards/harmony-dashboard.json must be removed"
    );

    let prom = must_read(&root.join("deploy/grafana/prometheus.yml"));
    assert!(
        prom.contains("2s") && prom.contains("gateway:8000") && prom.contains("/metrics"),
        "deploy/grafana/prometheus.yml must scrape gateway:8000/metrics every 2s"
    );

    let ds = must_read(&root.join("deploy/grafana/provisioning/datasources/prometheus.yml"));
    assert!(
        ds.contains("http://prometheus:9090"),
        "Grafana datasource must target http://prometheus:9090"
    );

    let dash_prov = must_read(&root.join("deploy/grafana/provisioning/dashboards/dashboards.yml"));
    assert!(dash_prov.contains("/var/lib/grafana/dashboards"));

    let dash_json = must_read(&root.join("deploy/grafana/harmony-dashboard.json"));
    assert!(
        dash_json.contains("harmony_active_peers")
            && dash_json.contains("harmony_verified_tokens_total")
            && dash_json.contains("harmony_stage_forward_steps_total")
            && dash_json.contains("harmony_rag_indexed_documents"),
        "Grafana dashboard JSON must expose Harmony Sovereign Prometheus panels"
    );

    let smoke_sh = must_read(&root.join("deploy/compose/smoke_test.sh"));
    let smoke_ps1 = must_read(&root.join("deploy/compose/smoke_test.ps1"));
    for (name, script) in [("smoke_test.sh", &smoke_sh), ("smoke_test.ps1", &smoke_ps1)] {
        assert!(
            script.contains("/v1/swarm/status")
                && script.contains("total_layers")
                && script.contains("/metrics")
                && script.contains("work_receipts.jsonl"),
            "{name} must validate /v1/swarm/status, total_layers coverage, /metrics, and work_receipts.jsonl"
        );
    }
}

#[test]
fn test_dockerfile_ci_and_k8s_readiness_manifests() {
    let root = workspace_root();

    let dockerfile = must_read(&root.join("Dockerfile"));
    assert!(
        dockerfile.contains("FROM rust:1.100-bookworm AS builder"),
        "Dockerfile must use a verified Bookworm Rust builder image matching workspace MSRV / Cargo.lock v4"
    );
    assert!(
        dockerfile.contains("FROM debian:bookworm-slim AS runtime")
            && dockerfile.contains("ca-certificates")
            && dockerfile.contains("USER 10001:10001"),
        "Dockerfile runtime stage must keep debian:bookworm-slim, ca-certificates, and non-root execution"
    );

    let ci = must_read(&root.join(".github/workflows/ci.yml"));
    assert!(
        ci.contains("docker build --target runtime"),
        ".github/workflows/ci.yml must include a `docker build --target runtime` smoke check"
    );

    let gw = must_read(&root.join("deploy/k8s/gateway-deployment.yaml"));
    assert!(
        gw.contains("path: /readyz") && !gw.contains("path: /v1/models"),
        "gateway-deployment.yaml readinessProbe must target unauthenticated /readyz rather than auth-gated /v1/models"
    );
    assert!(
        gw.contains("path: /healthz"),
        "gateway-deployment.yaml livenessProbe must target /healthz"
    );
    assert!(
        gw.contains("scheme: HTTPS")
            && gw.contains("--http-tls-cert")
            && gw.contains("--http-tls-key")
            && gw.contains("harmony-gateway-tls"),
        "gateway-deployment.yaml must enable HTTPS TLS and configure HTTPS probes"
    );
    assert!(
        gw.contains("HARMONY_API_KEY")
            && gw.contains("name: harmony-cluster")
            && gw.contains("key: api-key")
            && gw.contains("optional: false"),
        "gateway-deployment.yaml must mount required HARMONY_API_KEY from harmony-cluster secret"
    );
    assert!(
        gw.contains("--hf-revision") && gw.contains("2e1fd397ee46e1388853d2af2c993145b0f1098a"),
        "gateway-deployment.yaml must pin --hf-revision to an immutable 40-char commit SHA"
    );

    let worker = must_read(&root.join("deploy/k8s/worker-statefulset.yaml"));
    assert!(
        worker.contains("--hf-revision")
            && worker.contains("2e1fd397ee46e1388853d2af2c993145b0f1098a"),
        "worker-statefulset.yaml must pin --hf-revision to an immutable 40-char commit SHA"
    );

    let secret = must_read(&root.join("deploy/k8s/secret.example.yaml"));
    assert!(
        secret.contains("cluster-secret:") && secret.contains("api-key:"),
        "deploy/k8s/secret.example.yaml must define both cluster-secret and api-key"
    );

    let sm = must_read(&root.join("deploy/k8s/servicemonitor.yaml"));
    assert!(
        sm.contains("type: Bearer")
            && sm.contains("name: harmony-cluster")
            && sm.contains("key: api-key"),
        "deploy/k8s/servicemonitor.yaml must configure Bearer secret credentials for authenticated /metrics scrapes"
    );
}

#[test]
fn test_k8s_and_compose_security_hardening() {
    let root = workspace_root();

    for (name, rel_path) in [
        (
            "gateway-deployment.yaml",
            "deploy/k8s/gateway-deployment.yaml",
        ),
        (
            "worker-statefulset.yaml",
            "deploy/k8s/worker-statefulset.yaml",
        ),
    ] {
        let manifest = must_read(&root.join(rel_path));
        assert!(
            !manifest.contains("ghcr.io/harmony-sovereign/harmony:latest"),
            "{name} must pin release image tag instead of mutable :latest"
        );
        assert!(
            manifest.contains("ghcr.io/harmony-sovereign/harmony:v0.1.0"),
            "{name} must pin ghcr.io/harmony-sovereign/harmony:v0.1.0"
        );
        for required in [
            "runAsNonRoot: true",
            "runAsUser: 10001",
            "runAsGroup: 10001",
            "allowPrivilegeEscalation: false",
            "readOnlyRootFilesystem: true",
            "type: RuntimeDefault",
            "capabilities:",
            "- ALL",
            "--no-lan-discovery",
            "mountPath: /tmp",
            "emptyDir: {}",
        ] {
            assert!(
                manifest.contains(required),
                "{name} missing security hardening token `{required}`"
            );
        }
    }

    let gw = must_read(&root.join("deploy/k8s/gateway-deployment.yaml"));
    assert!(
        gw.contains("--hf-cache-dir") && gw.contains("/data/hf-cache"),
        "gateway-deployment.yaml must place --hf-cache-dir on writable /data volume when readOnlyRootFilesystem is enabled"
    );

    let netpol = must_read(&root.join("deploy/k8s/networkpolicy.yaml"));
    for required in [
        "kind: NetworkPolicy",
        "harmony-worker",
        "harmony-gateway",
        "protocol: UDP",
        "port: 7777",
    ] {
        assert!(
            netpol.contains(required),
            "deploy/k8s/networkpolicy.yaml missing `{required}`"
        );
    }

    let kustomization = must_read(&root.join("deploy/k8s/kustomization.yaml"));
    assert!(
        kustomization.contains("networkpolicy.yaml"),
        "deploy/k8s/kustomization.yaml must include networkpolicy.yaml"
    );

    let compose = must_read(&root.join("docker-compose.yml"));
    let cap_drop_count = compose.matches("cap_drop:").count();
    let all_cap_count = compose.matches("- ALL").count();
    let no_new_priv_count = compose.matches("- no-new-privileges:true").count();
    assert!(
        cap_drop_count >= 5 && all_cap_count >= 5 && no_new_priv_count >= 5,
        "docker-compose.yml must enforce cap_drop: [ALL] and no-new-privileges:true across all services"
    );
}
