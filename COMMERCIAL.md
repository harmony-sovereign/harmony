# Harmony Sovereign Commercial & Enterprise Licensing

Harmony Sovereign follows a transparent **open-core licensing model** designed so developers and organizations can adopt client SDKs and wire protocols with zero copyleft friction while sustaining core distributed runtime engineering.

---

## 1. Open-Source vs. Permissive Boundary

| Component | Path | Open-Source License | Proprietary Embedding Allowed? |
|-----------|------|---------------------|--------------------------------|
| Core Daemon & Planes (`node-daemon`, `compute-plane`, `latency-engine`) | `crates/node-daemon`, `crates/compute-plane`, `crates/latency-engine` | **AGPL-3.0** ([LICENSE-AGPL](./LICENSE-AGPL)) | Requires AGPL-3.0 compliance when offered over a network, **or** a Commercial License |
| Wire Protocol & Schemas (`protocol`) | `crates/protocol` | **Apache-2.0** ([crates/protocol/LICENSE-APACHE](./crates/protocol/LICENSE-APACHE)) | Yes (zero copyleft friction) |
| Embeddable Rust Contributor SDK (`harmony-node`) | `crates/harmony-node` | **Apache-2.0** ([crates/harmony-node/LICENSE-APACHE](./crates/harmony-node/LICENSE-APACHE)) | Yes (embed in proprietary Rust services) |
| TypeScript SDK (`@harmony-sovereign/sdk`) | `sdks/typescript` | **Apache-2.0** ([sdks/LICENSE-APACHE](./sdks/LICENSE-APACHE)) | Yes |
| Python SDK (`harmony-sovereign`) | `sdks/python` | **Apache-2.0** ([sdks/LICENSE-APACHE](./sdks/LICENSE-APACHE)) | Yes |
| MCP Server (`@harmony-sovereign/mcp-server`) | `sdks/mcp-server` | **Apache-2.0** ([sdks/LICENSE-APACHE](./sdks/LICENSE-APACHE)) | Yes |

### What You Can Do for Free Under Open Source
- Embed `@harmony-sovereign/sdk`, `harmony-sovereign` (Python), `@harmony-sovereign/mcp-server`, `protocol`, or `harmony-node` inside closed-source commercial applications under **Apache-2.0**.
- Run unmodified `harmony` clusters internally inside your company, home lab, or research team.
- Modify `node-daemon` / core planes under **AGPL-3.0**, provided network users of the modified service have access to the corresponding source code under AGPL-3.0.

---

## 2. When You Need a Commercial Enterprise License

A Commercial License from the Harmony Sovereign maintainers exempts your organization from AGPL-3.0 source-disclosure obligations and unlocks enterprise capabilities when you:

1. **Offer Managed / Hosted Inference SaaS** built on modified `node-daemon`, `compute-plane`, or `latency-engine` binaries without disclosing proprietary modifications under AGPL-3.0.
2. **Ship Proprietary On-Premises Appliances or OEM Products** bundling customized Harmony Sovereign runtime binaries to third-party customers.
3. **Require Legal Indemnification, Enterprise SLAs, or Air-Gapped Distribution Bundles.**

---

## 3. Enterprise Edition Capabilities & Offerings

### Proprietary Enterprise Extensions
- **SSO / OIDC & RBAC Gateway Integration:** Microsoft Entra ID, Okta, and SAML/OIDC token validation, tenant-scoped rate policies, and fine-grained model/knowledge ACLs.
- **Enterprise Chargeback & Ledger Export:** Automated signed `WorkReceipt` aggregation pipelines into Snowflake, BigQuery, Datadog, and internal FinOps billing systems.
- **Hardware Security & Attestation:** PKCS#11 / HSM peer identity keys, automated mTLS certificate rotation, and FIPS-aligned cryptographic builds.
- **Multi-Cluster Federation Controller:** Cross-region Kubernetes operator managing dynamic stage autoscaling and geo-pinned data residency.

### SLA & Production Support Tiers
- **Business Tier:** 8x5 engineering support, prioritized bug fixes, architecture sizing review, and commercial AGPL exemption.
- **Mission-Critical Enterprise Tier:** 24x7x365 incident response SLA (P1 < 1 hour response), dedicated Slack/Teams engineering channel, custom Candle/CUDA kernel tuning, and quarterly resilience drills.

### Air-Gapped & Regulated Environment Bundles
- Signed offline release tarballs containing multi-arch `harmony` binaries (CPU + CUDA), container OCI archives, Helm/Kustomize charts, verified CycloneDX SBOMs, and SHA-256 provenance manifests for SCIF, defense, healthcare, and financial networks with zero internet egress.

---

## 4. Licensing & Inquiry Contact

To request a Commercial License quote, Corporate CLA countersignature, or Air-Gapped evaluation bundle:

- **Enterprise Licensing Inquiries:** `licensing@harmonysovereign.com` (or open a confidential Enterprise Inquiry discussion/issue in the repository)
- **Security & Compliance Team:** `security@harmonysovereign.com`

Please include your organization name, deployment topology (SaaS, OEM, or internal regulated cluster), approximate node/GPU count, and required SLA tier.
