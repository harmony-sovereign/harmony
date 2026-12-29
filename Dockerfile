# syntax=docker/dockerfile:1.7

# Verified multi-arch Bookworm Rust toolchain (Cargo.lock v4 + workspace crate MSRV >= 1.90).
FROM rust:1.100-bookworm AS builder

ARG FEATURES=""
ARG HARMONY_GIT_SHA=unknown
ARG TARGETARCH
ENV HARMONY_GIT_SHA=${HARMONY_GIT_SHA}
WORKDIR /src

# Pre-copy manifests to maximize Docker layer caching for dependency builds.
COPY Cargo.toml Cargo.lock ./
COPY crates/protocol/Cargo.toml crates/protocol/Cargo.toml
COPY crates/control-plane/Cargo.toml crates/control-plane/Cargo.toml
COPY crates/knowledge-plane/Cargo.toml crates/knowledge-plane/Cargo.toml
COPY crates/compute-plane/Cargo.toml crates/compute-plane/Cargo.toml
COPY crates/latency-engine/Cargo.toml crates/latency-engine/Cargo.toml
COPY crates/node-daemon/Cargo.toml crates/node-daemon/Cargo.toml
COPY crates/harmony-node/Cargo.toml crates/harmony-node/Cargo.toml
COPY vendor ./vendor
COPY vendor-crates ./vendor-crates

# Copy full source and build release binary 100% offline from vendored sources.
COPY . .
RUN --mount=type=cache,id=cargo-target-${TARGETARCH},target=/src/target \
    set -eux; \
    if [ -n "$FEATURES" ]; then \
      cargo --config .cargo/config.offline.toml build --release --locked --offline --bin harmony --features "$FEATURES"; \
    else \
      cargo --config .cargo/config.offline.toml build --release --locked --offline --bin harmony; \
    fi; \
    cp /src/target/release/harmony /usr/local/bin/harmony

FROM debian:bookworm-slim AS runtime

RUN set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends ca-certificates; \
    rm -rf /var/lib/apt/lists/*; \
    groupadd --system --gid 10001 harmony; \
    useradd --system --uid 10001 --gid 10001 --home-dir /var/lib/harmony --create-home --shell /usr/sbin/nologin harmony; \
    mkdir -p /var/lib/harmony; \
    chown -R 10001:10001 /var/lib/harmony

WORKDIR /var/lib/harmony
COPY --from=builder /usr/local/bin/harmony /usr/local/bin/harmony

USER 10001:10001
EXPOSE 7777/udp 8787/tcp
ENTRYPOINT ["/usr/local/bin/harmony"]