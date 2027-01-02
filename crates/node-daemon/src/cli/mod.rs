//! Command-line interface and the validated runtime `Config`.

pub mod banner;
pub(crate) mod config;
pub mod launch;
mod launch_anim;
pub mod moe_args;
pub mod print_config;
pub mod runtime_schema;
pub mod swarm_config;
pub mod verify_cmd;
pub mod wizard;
pub mod worker_toml;

/// Short Git SHA embedded at compile time (`HARMONY_GIT_SHA`).
pub const HARMONY_GIT_SHA: &str = env!("HARMONY_GIT_SHA");
/// Full 40-character Git SHA embedded at compile time (`HARMONY_GIT_SHA_FULL`).
pub const HARMONY_GIT_SHA_FULL: &str = env!("HARMONY_GIT_SHA_FULL");
/// Comma-separated compiled compute backends (`HARMONY_BACKENDS`).
pub const HARMONY_BACKENDS: &str = env!("HARMONY_BACKENDS");
/// Cargo build profile (`HARMONY_BUILD_PROFILE`).
pub const HARMONY_BUILD_PROFILE: &str = env!("HARMONY_BUILD_PROFILE");
/// Rust target triple (`HARMONY_TARGET`).
pub const HARMONY_TARGET: &str = env!("HARMONY_TARGET");
/// Formatted version banner printed by `harmony --version`.
pub const HARMONY_VERSION_BANNER: &str = concat!(
    env!("CARGO_PKG_VERSION"),
    " (",
    env!("HARMONY_GIT_SHA"),
    " | backends: ",
    env!("HARMONY_BACKENDS"),
    " | ",
    env!("HARMONY_TARGET"),
    " ",
    env!("HARMONY_BUILD_PROFILE"),
    ")"
);

/// Return the compiled compute backends as a `Vec<String>`.
pub fn compiled_backends_list() -> Vec<String> {
    HARMONY_BACKENDS
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .collect()
}

pub use config::Config;
pub use moe_args::MoeCliConfig;

use crate::orchestrator::model_catalog::WorkloadKind;
use crate::orchestrator::scanner::ResourcePreset;
use clap::{ArgAction, Parser, Subcommand, ValueEnum};
use protocol::{KvQuantMode, NodeRole, WireDType, WireQuantMode};
use std::net::{IpAddr, SocketAddr};
use std::path::PathBuf;

/// Wire-level activation quantization dtype (`--wire-dtype <f16|bf16|int8|f32>`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum)]
pub enum WireDTypeArg {
    #[default]
    F16,
    Bf16,
    Int8,
    F32,
}

impl From<WireDTypeArg> for WireDType {
    fn from(arg: WireDTypeArg) -> Self {
        match arg {
            WireDTypeArg::F16 => WireDType::F16,
            WireDTypeArg::Bf16 => WireDType::Bf16,
            WireDTypeArg::Int8 => WireDType::Int8PerToken,
            WireDTypeArg::F32 => WireDType::F32,
        }
    }
}

/// Hardware-aware Prefill / Decode role override for P/D disaggregation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum)]
pub enum NodeRoleArg {
    #[default]
    Auto,
    Prefill,
    Decode,
    Balanced,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum NodeMode {
    /// Host layers / serve inference; never drives queries.
    #[value(name = "swarm-node")]
    SwarmNode,
    /// Drive queries against the swarm; hosts no layers.
    #[value(name = "client")]
    Client,
    /// Both.
    #[value(name = "hybrid")]
    Hybrid,
}

impl NodeMode {
    pub fn role(self) -> NodeRole {
        match self {
            NodeMode::SwarmNode => NodeRole::ComputeWorker,
            NodeMode::Client => NodeRole::ClientEdge,
            NodeMode::Hybrid => NodeRole::Hybrid,
        }
    }

    /// Whether this mode contributes compute (hosts layers).
    pub fn hosts_layers(self) -> bool {
        !matches!(self, NodeMode::Client)
    }

    /// Whether this mode drives generation queries.
    pub fn drives_queries(self) -> bool {
        !matches!(self, NodeMode::SwarmNode)
    }
}

#[derive(Debug, Clone, Subcommand)]
pub enum CliCommand {
    /// Contribute compute/knowledge only (equivalent to --mode swarm-node).
    Contribute,
    /// Ask one question as a client (equivalent to --mode client + --query).
    Chat {
        /// Question text. Falls back to --query when omitted.
        #[arg(value_name = "TEXT")]
        prompt: Option<String>,
    },
    /// Serve the OpenAI-compatible HTTP API.
    Serve {
        /// HTTP address for the API server.
        #[arg(long, default_value = "127.0.0.1:8787", value_name = "HOST:PORT")]
        http_listen_addr: String,
    },
    /// Run a reproducible swarm benchmark and print summary + JSON report.
    Bench {
        /// Number of benchmark prompts to run.
        #[arg(long, default_value_t = 8, value_parser = clap::value_parser!(u32).range(1..), value_name = "N")]
        prompts: u32,
        /// Max generated tokens per benchmark prompt.
        #[arg(long, default_value_t = 64, value_parser = clap::value_parser!(u32).range(1..), value_name = "T")]
        max_tokens: u32,
    },
    /// Scan local hardware & LAN mesh capacity, rank verified models, and print launch commands.
    Scan {
        /// Primary workload to optimize model and context recommendations for.
        #[arg(long, value_enum, default_value_t = WorkloadKind::AllRounder)]
        workload: WorkloadKind,
        /// Resource donation preset (`light`, `balanced`, `dedicated`).
        #[arg(long, value_enum, default_value_t = ResourcePreset::Balanced)]
        preset: ResourcePreset,
        /// Emit machine-readable `SetupRecommendation` JSON instead of formatted text.
        #[arg(long, action = ArgAction::SetTrue)]
        json: bool,
        /// Persist the top recommended setup to `<data-dir>/node-profile.json`.
        #[arg(long, action = ArgAction::SetTrue)]
        apply: bool,
    },
    /// Interactive onboarding wizard (2-step Simple quick-start by default, or `--detailed`).
    Setup {
        /// Open full customization prompts (preset, RAM/VRAM caps, threads, layers, providers).
        #[arg(long, action = ArgAction::SetTrue)]
        detailed: bool,
        /// Launch the configured node immediately after saving `<data-dir>/node-profile.json`.
        #[arg(long, action = ArgAction::SetTrue)]
        start: bool,
    },
    /// Generate a time-bounded signed `swarm://` join invite URI without exposing the raw cluster secret.
    Invite {
        /// Invite lifetime (e.g. `15m`, `1h`, `24h`, `7d`, or integer seconds).
        #[arg(long, default_value = "1h", value_name = "DURATION")]
        ttl: String,
        /// Override advertised host/IP in the generated `swarm://` URI (defaults to primary LAN IP).
        #[arg(long, value_name = "HOST")]
        host: Option<String>,
        /// Override advertised QUIC port (defaults to saved `config.toml` port or 7777).
        #[arg(long, value_name = "PORT")]
        port: Option<u16>,
    },
    /// Verify a signed inference receipt offline against output bytes or a JSON response.
    VerifyReceipt(verify_cmd::VerifyReceiptArgs),
    /// Verify a signed A2A v1.0 AgentCard JSON file offline.
    VerifyCard(verify_cmd::VerifyCardArgs),
}

/// Parsed value for `--layers`: either `"auto"` or a half-open `"START-END"` slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerSpec {
    Auto,
    Range(u16, u16),
}

/// Parse `"auto"` or `"START-END"` into [`LayerSpec`].
pub fn parse_layer_spec(s: &str) -> Result<LayerSpec, String> {
    if s.trim().eq_ignore_ascii_case("auto") {
        return Ok(LayerSpec::Auto);
    }
    let (start, end) = parse_layer_range(s)?;
    Ok(LayerSpec::Range(start, end))
}

/// Parse `"START-END"` into a half-open layer range.
pub fn parse_layer_range(s: &str) -> Result<(u16, u16), String> {
    let (start, end) = s
        .split_once('-')
        .ok_or_else(|| format!("expected START-END (e.g. 0-8), got '{s}'"))?;
    let start: u16 = start
        .trim()
        .parse()
        .map_err(|_| format!("invalid start layer '{start}'"))?;
    let end: u16 = end
        .trim()
        .parse()
        .map_err(|_| format!("invalid end layer '{end}'"))?;
    if start >= end {
        return Err(format!(
            "layer range must satisfy START < END, got {start}-{end}"
        ));
    }
    Ok((start, end))
}

fn parse_gb(s: &str) -> Result<f64, String> {
    let v: f64 = s.parse().map_err(|_| format!("'{s}' is not a number"))?;
    if !v.is_finite() || v < 0.0 {
        return Err(format!("must be a non-negative number, got '{s}'"));
    }
    Ok(v)
}

fn parse_rate(s: &str) -> Result<f64, String> {
    let v: f64 = s.parse().map_err(|_| format!("'{s}' is not a number"))?;
    if !(0.0..=1.0).contains(&v) {
        return Err(format!("must be between 0 and 1, got '{s}'"));
    }
    Ok(v)
}

fn parse_rag_route_top_peers(s: &str) -> Result<usize, String> {
    let v: usize = s.parse().map_err(|_| format!("'{s}' is not an integer"))?;
    if !(1..=64).contains(&v) {
        return Err(format!("must be between 1 and 64, got {v}"));
    }
    Ok(v)
}

fn parse_rag_rerank_top_k(s: &str) -> Result<usize, String> {
    let v: usize = s.parse().map_err(|_| format!("'{s}' is not an integer"))?;
    if !(1..=32).contains(&v) {
        return Err(format!("must be between 1 and 32, got {v}"));
    }
    Ok(v)
}

fn parse_positive_usize(s: &str) -> Result<usize, String> {
    let v: usize = s.parse().map_err(|_| format!("'{s}' is not an integer"))?;
    if v == 0 {
        return Err("must be >= 1, got 0".to_string());
    }
    Ok(v)
}

fn parse_pld_ngram(s: &str) -> Result<usize, String> {
    let v: usize = s.parse().map_err(|_| format!("'{s}' is not an integer"))?;
    if !(1..=16).contains(&v) {
        return Err(format!("must be between 1 and 16, got {v}"));
    }
    Ok(v)
}

fn parse_pld_draft_tokens(s: &str) -> Result<usize, String> {
    let v: usize = s.parse().map_err(|_| format!("'{s}' is not an integer"))?;
    if !(1..=64).contains(&v) {
        return Err(format!("must be between 1 and 64, got {v}"));
    }
    Ok(v)
}

fn parse_semantic_cache_threshold(s: &str) -> Result<f32, String> {
    let v: f32 = s.parse().map_err(|_| format!("'{s}' is not a number"))?;
    if !v.is_finite() || !(v > 0.0 && v <= 1.0) {
        return Err(format!("must be in (0.0..=1.0], got '{s}'"));
    }
    Ok(v)
}

fn parse_early_exit_threshold(s: &str) -> Result<f32, String> {
    let v: f32 = s.parse().map_err(|_| format!("'{s}' is not a number"))?;
    if !v.is_finite() || !(0.0..=1.0).contains(&v) {
        return Err(format!("must be between 0.0 and 1.0, got '{s}'"));
    }
    Ok(v)
}

fn parse_mtu_upper_bound(s: &str) -> Result<u16, String> {
    let v: u16 = s.parse().map_err(|_| format!("'{s}' is not a valid u16"))?;
    if v != 0 && !(1200..=65527).contains(&v) {
        return Err(format!(
            "--mtu-upper-bound must be 0 (disable DPLPMTUD) or >= 1200 (RFC 9000 QUIC minimum, max 65527), got {v}"
        ));
    }
    Ok(v)
}

pub(super) fn listen_addr_is_local_or_private(addr: &str) -> bool {
    let Ok(sock) = addr.parse::<SocketAddr>() else {
        return false;
    };
    match sock.ip() {
        IpAddr::V4(ip) => {
            ip.is_loopback() || ip.is_private() || ip.is_link_local() || ip.is_unspecified()
        }
        IpAddr::V6(ip) => ip.is_loopback() || ip.is_unique_local() || ip.is_unspecified(),
    }
}

#[derive(Parser, Debug, Clone)]
#[command(name = "harmony", version = HARMONY_VERSION_BANNER, long_version = HARMONY_VERSION_BANNER)]
#[command(about = "Decentralized Peer-to-Peer Generative AI & Federated Knowledge Network")]
pub struct CliArgs {
    #[command(subcommand)]
    pub command: Option<CliCommand>,

    /// Node mode.
    #[arg(long, value_enum, default_value_t = NodeMode::Hybrid)]
    pub mode: NodeMode,

    /// Layer range this node hosts, e.g. "0-8" (half-open), or "auto" to
    /// size and claim an uncovered slice from the node's memory budget.
    #[arg(long, value_parser = parse_layer_spec, value_name = "START-END|auto", global = true)]
    pub layers: Option<LayerSpec>,

    /// UDP address to listen on for QUIC.
    #[arg(long, default_value = "0.0.0.0:7777", value_name = "HOST:PORT")]
    pub listen_addr: String,

    /// Explicit `HOST:PORT` advertised to peers for direct Stage `i -> i+1` dialing
    /// (also `HARMONY_ADVERTISE_ADDR`; overrides `0.0.0.0` in K3s CNI / LAN / NAT).
    #[arg(long, value_name = "HOST:PORT", global = true)]
    pub advertise_addr: Option<String>,

    /// Join an existing swarm using a `swarm://<PEER_ID>@<HOST>:<PORT>?token=<CLUSTER_SECRET>` URI.
    #[arg(long, value_name = "SWARM_URI", global = true)]
    pub join: Option<String>,

    /// Bootstrap peers, comma-separated. Each is `HOST:PORT` or, to pin the
    /// peer's identity, `PEER_ID@HOST:PORT`.
    #[arg(long, value_delimiter = ',', value_name = "[PEER_ID@]HOST:PORT")]
    pub bootstrap_peers: Vec<String>,

    /// KV-cache compression mode (`auto`, `turboquant`, or `fp16`).
    /// `auto` enables TurboQuant (~5x KV capacity) on RAM-constrained CPU workers
    /// while keeping GPU-resident attention in FP16.
    #[arg(long, default_value = "auto", value_name = "MODE", global = true)]
    pub kv_quant: KvQuantMode,

    /// Runtime Key KV-cache format (`f16`, `q8_0`, or `q4_0`; also `HARMONY_KV_CACHE_TYPE_K` / `HARMONY_KV_CACHE_TYPE`, default: `f16`).
    #[arg(long, value_name = "DTYPE", global = true)]
    pub cache_type_k: Option<protocol::KvCacheDType>,

    /// Runtime Value KV-cache format (`f16`, `q8_0`, or `q4_0`; also `HARMONY_KV_CACHE_TYPE_V` / `HARMONY_KV_CACHE_TYPE`, default: `f16`).
    #[arg(long, value_name = "DTYPE", global = true)]
    pub cache_type_v: Option<protocol::KvCacheDType>,

    /// Compress activations to block-scaled INT8 / Hadamard-INT4 on the wire
    /// (`--enable-quantization=false` to send FP32).
    #[arg(long, default_value_t = true, action = ArgAction::Set, value_name = "BOOL")]
    pub enable_quantization: bool,

    /// Wire activation dtype (`f16`, `bf16`, `int8`, `f32`; also `HARMONY_WIRE_DTYPE`, default: `f16`).
    #[arg(long, value_enum, value_name = "DTYPE", global = true)]
    pub wire_dtype: Option<WireDTypeArg>,

    /// Wire activation quantization policy (`fp16`, `aswt-int8`, `int8`, `auto`; also `HARMONY_WIRE_QUANT`, default: `fp16`).
    #[arg(long, value_name = "MODE", global = true)]
    pub wire_quant: Option<WireQuantMode>,

    /// Hardware spillover policy (`gpu-preferred`, `allow-cpu`, `gpu-only`; also `HARMONY_SPILLOVER_POLICY`, default: `gpu-preferred`).
    #[arg(long, value_name = "POLICY", global = true)]
    pub spillover_policy: Option<protocol::SpilloverPolicy>,

    /// Allow CPU-only workers in the active pipeline hot path even when GPUs cover all layers (`HARMONY_ALLOW_CPU_HOT_PATH=1`).
    #[arg(long, global = true)]
    pub allow_cpu_hot_path: bool,

    /// Testing override forcing a minimum number of pipeline stages (`HARMONY_FORCE_PIPELINE_STAGES`).
    #[arg(long, value_parser = clap::value_parser!(u16).range(1..), value_name = "N", global = true)]
    pub force_pipeline_stages: Option<u16>,

    /// Linux `SO_BUSY_POLL` UDP socket polling hint in microseconds (`0` disables; also `HARMONY_UDP_BUSY_POLL_US`).
    #[arg(long, value_name = "US", global = true)]
    pub udp_busy_poll_us: Option<u32>,

    /// DPLPMTUD maximum UDP payload probe bound in bytes (`0` disables DPLPMTUD, `1200..=65527` enables; also `HARMONY_MTU_UPPER_BOUND`, default: `1452`).
    #[arg(long, value_parser = parse_mtu_upper_bound, value_name = "BYTES", global = true)]
    pub mtu_upper_bound: Option<u16>,

    /// Network MTU profile (`lan`, `wifi`, or `vpn-overlay`; also `HARMONY_MTU_PROFILE`, default: `lan`).
    #[arg(long, value_name = "PROFILE", global = true)]
    pub mtu_profile: Option<control_plane::MtuProfile>,

    /// Per-hop QUIC request timeout in milliseconds.
    #[arg(long, default_value_t = 5000)]
    pub quic_timeout_ms: u32,

    /// Stage forward/prefill RPC timeout in seconds (defaults to 60s chained / 45s single-stage; also `HARMONY_STAGE_TIMEOUT_SECS`).
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..), value_name = "SECS", global = true)]
    pub stage_timeout_secs: Option<u64>,

    /// QUIC idle timeout in milliseconds.
    #[arg(long, default_value_t = 5000)]
    pub quic_idle_timeout_ms: u32,

    /// QUIC keep-alive interval in milliseconds.
    #[arg(long, default_value_t = 1000)]
    pub quic_keep_alive_ms: u32,

    /// Speculative decoding draft length K.
    #[arg(long, default_value_t = 5)]
    pub specu_draft_k: u32,

    /// Enable progressive RTT- and confidence-adaptive lookahead starting at gamma = 2.
    #[arg(long, default_value_t = true, action = ArgAction::Set, value_name = "BOOL")]
    pub specu_progressive: bool,

    /// Maximum speculative lookahead depth gamma when progressive speculation scales up.
    #[arg(long, default_value_t = 8, value_parser = clap::value_parser!(u32).range(1..=16))]
    pub specu_max_lookahead: u32,

    /// Minimum per-token draft probability before halting speculative drafting early.
    #[arg(long, default_value_t = 0.25)]
    pub specu_min_draft_prob: f32,

    /// Enable zero-VRAM Prompt Lookup Decoding (PLD) using context n-grams (`HARMONY_PROMPT_LOOKUP=1`).
    #[arg(long, default_value_t = false, action = ArgAction::SetTrue, global = true)]
    pub prompt_lookup: bool,

    /// Minimum n-gram length for Prompt Lookup Decoding (`1..=16`).
    #[arg(long, default_value_t = 1, value_parser = parse_pld_ngram, global = true)]
    pub pld_min_ngram: usize,

    /// Maximum n-gram length for Prompt Lookup Decoding (`1..=16`).
    #[arg(long, default_value_t = 3, value_parser = parse_pld_ngram, global = true)]
    pub pld_max_ngram: usize,

    /// Maximum draft tokens proposed per step by Prompt Lookup Decoding (`1..=64`).
    #[arg(long, default_value_t = 6, value_parser = parse_pld_draft_tokens, global = true)]
    pub pld_max_draft_tokens: usize,

    /// Minimum rolling acceptance rate before PLD auto-throttles (`0.0..=1.0`).
    #[arg(long, default_value_t = 0.25, value_parser = parse_rate, global = true)]
    pub pld_min_accept_rate: f64,

    /// Bounded backward lookup window (tokens) for Prompt Lookup Decoding (`>= 1`).
    #[arg(long, default_value_t = 4096, value_parser = parse_positive_usize, global = true)]
    pub pld_max_lookup_window: usize,

    /// RAM to donate, in GB. Defaults to 50% of currently available RAM and
    /// is capped at what is available.
    #[arg(long, value_parser = parse_gb, value_name = "GB")]
    pub contribute_ram_gb: Option<f64>,

    /// VRAM to donate, in GB. Defaults to 0 (opt in); capped at free VRAM.
    #[arg(long, value_parser = parse_gb, value_name = "GB")]
    pub contribute_vram_gb: Option<f64>,

    /// Use an already-running local AI runtime (Ollama, llama-server, LM
    /// Studio) at this loopback URL, e.g. http://127.0.0.1:11434.
    #[arg(long, value_name = "URL", conflicts_with = "model_path")]
    pub local_runtime_url: Option<String>,

    /// Load this GGUF natively as a *whole-model* worker (requires building
    /// with `--features llama-cpp`, which needs cmake and a C++ toolchain).
    /// Prefer `--candle-model`, which is pure Rust and can host a layer slice.
    #[arg(long, value_name = "PATH", conflicts_with = "candle_model")]
    pub model_path: Option<PathBuf>,

    /// Run a Llama / Qwen2 model with the pure-Rust candle engine: a `.gguf`
    /// file, a `.safetensors` file next to its `config.json`, or a directory
    /// of safetensors shards. Only the weights of this node's layer range are
    /// loaded. Every node must be given the same model.
    #[arg(long, value_name = "PATH", conflicts_with = "local_runtime_url")]
    pub candle_model: Option<PathBuf>,

    /// A small candle model (same file formats) used as the local draft model
    /// for speculative decoding. Needs the same vocabulary as `--tokenizer-path`.
    #[arg(long, value_name = "PATH")]
    pub candle_draft_model: Option<PathBuf>,

    /// Ask the bootstrap peer for the highest-priority uncovered layer slice
    /// that fits the pledged memory budget.
    #[arg(
        long = "auto-layers",
        visible_alias = "auto-assign-layers",
        conflicts_with = "layers"
    )]
    pub auto_assign_layers: bool,

    /// Hugging Face model repository id, e.g. `Qwen/Qwen2.5-1.5B-Instruct`
    /// (or `org/repo@<40-hex-sha>` to pin an immutable commit).
    #[arg(long, value_name = "REPO_ID", conflicts_with_all = ["candle_model", "model_path", "local_runtime_url"])]
    pub hf_model: Option<String>,

    /// Optional Hugging Face git revision (40-hex commit SHA, tag, or branch; also `HARMONY_HF_REVISION`).
    #[arg(long, value_name = "REV", requires = "hf_model")]
    pub hf_revision: Option<String>,

    /// Specific `.gguf` filename to fetch from `--hf-model` (for GGUF repositories without `config.json`).
    #[arg(long, value_name = "FILENAME", requires = "hf_model")]
    pub hf_gguf_file: Option<String>,

    /// Cache directory for `--hf-model` downloads.
    #[arg(long, value_name = "PATH", requires = "hf_model")]
    pub hf_cache_dir: Option<PathBuf>,

    /// Allow symlinked model, tokenizer, and LoRA files when their canonical target
    /// stays inside the model or cache root (also `HARMONY_ALLOW_MODEL_SYMLINKS`).
    #[arg(long, action = ArgAction::SetTrue, global = true)]
    pub allow_model_symlinks: bool,

    /// Require SHA-256 verification via `SHA256SUMS` manifest or Hugging Face LFS
    /// `X-Linked-Etag` headers for all loaded model artifacts (also `HARMONY_REQUIRE_MODEL_CHECKSUMS`).
    #[arg(long, action = ArgAction::SetTrue, global = true)]
    pub require_model_checksums: bool,

    /// Disable `mmap` for GGUF weight loading and use pure safe `std::fs::File`
    /// seek+read (`PureSafeReader`) instead (also `HARMONY_NO_MMAP`).
    #[arg(long, action = ArgAction::SetTrue, global = true)]
    pub no_mmap: bool,

    /// Layers in the model being served. Optional in client mode: inferred
    /// from registered peers when omitted.
    #[arg(long)]
    pub total_layers: Option<u16>,

    /// Enable zero-config LAN discovery beacons for peer bootstrap.
    #[arg(long, action = ArgAction::SetTrue, global = true)]
    pub lan_discovery: bool,

    /// Disable LAN discovery beacons and listener.
    #[arg(
        long,
        action = ArgAction::SetTrue,
        conflicts_with = "lan_discovery",
        global = true
    )]
    pub no_lan_discovery: bool,

    /// Estimated memory per layer in MB (used by layer auto-assignment).
    #[arg(long, default_value_t = 512)]
    pub layer_mem_mb: u32,

    /// Largest slice of layers a single node is asked to host (default: 8 when omitted).
    #[arg(long)]
    pub max_slice_layers: Option<u16>,

    /// RTT ping / heartbeat interval in milliseconds.
    #[arg(long, default_value_t = 2000)]
    pub ping_interval_ms: u64,

    /// Seconds of inactivity before a session KV cache is evicted.
    #[arg(long, default_value_t = 600)]
    pub session_ttl_secs: u64,

    /// Tokens to generate in the demo speculative-decoding run (client and
    /// hybrid modes). 0 disables the demo.
    #[arg(long, default_value_t = 32)]
    pub generate_tokens: u32,

    /// Seconds a client waits for the swarm to cover every layer.
    #[arg(long, default_value_t = 120)]
    pub swarm_wait_secs: u64,

    /// Simulate a WAN: add this round-trip delay (ms) to every outbound QUIC
    /// request. 0 disables it.
    #[arg(long, default_value_t = 0, value_name = "MS")]
    pub simulate_wan_rtt_ms: u64,

    /// Jitter (ms, peak to peak) around the simulated round trip.
    #[arg(long, default_value_t = 0, value_name = "MS")]
    pub simulate_wan_jitter_ms: u64,

    /// Contribute knowledge: chunk, embed and index the `.md` / `.txt` files
    /// in this directory, then advertise LSH centroids to the swarm.
    #[arg(long, value_name = "PATH")]
    pub knowledge_dir: Option<PathBuf>,

    /// Answer this prompt with federated RAG: retrieve context chunks from
    /// peers over QUIC, prefill them, and run distributed inference.
    /// (Needs `--mode client` or `hybrid`.)
    #[arg(long, value_name = "TEXT")]
    pub query: Option<String>,

    /// Context chunks to retrieve for `--query`.
    #[arg(long, default_value_t = 3, value_name = "K")]
    pub rag_top_k: u32,

    /// Maximum top knowledge silos queried per `RAGRoute` federated lookup.
    #[arg(long, default_value_t = 3, value_parser = parse_rag_route_top_peers, value_name = "N")]
    pub rag_route_top_peers: usize,

    /// Enable ingestion-time local-LLM contextual chunk summary enrichment.
    #[arg(long, default_value_t = false)]
    pub rag_contextual_enrichment: bool,

    /// Maximum reranked chunks kept by the gateway `ChunkReranker` before prompt assembly.
    #[arg(long, default_value_t = 5, value_parser = parse_rag_rerank_top_k, value_name = "K")]
    pub rag_rerank_top_k: usize,

    /// Maximum context token budget retained after extractive sentence pruning before RAG generation.
    #[arg(long, value_parser = parse_positive_usize, value_name = "TOKENS", global = true)]
    pub rag_max_context_tokens: Option<usize>,

    /// Allow remote peers to mutate this node's RAG store via QUIC (`RagIngestRequest` /
    /// `RagDocDeleteRequest`). Disabled by default (`false`) so documents can only be
    /// modified via the local HTTP gateway or `--knowledge-dir` (also `HARMONY_ALLOW_REMOTE_RAG_WRITE`).
    #[arg(long, action = ArgAction::SetTrue, global = true)]
    pub allow_remote_rag_write: bool,

    /// Keep this node's RAG corpus private: suppresses LSH centroid/Bloom filter
    /// publication (`PublishCentroids`) and rejects remote QUIC `RagQueryRequest` /
    /// `RagDocListRequest` from peers outside `--rag-allowed-peers`
    /// (defaults to `true` under `--air-gapped` or gateway-only local corpus, `false` otherwise;
    /// pass `--rag-private` or `--rag-private=false`; also `HARMONY_RAG_PRIVATE`).
    #[arg(
        long,
        action = ArgAction::Set,
        num_args = 0..=1,
        require_equals = true,
        default_missing_value = "true",
        value_name = "BOOL",
        global = true
    )]
    pub rag_private: Option<bool>,

    /// Comma-separated allowlist of `PeerId`s permitted to query/list (and, when
    /// `--allow-remote-rag-write` is enabled, mutate) this node's RAG store over QUIC
    /// (also `HARMONY_RAG_ALLOWED_PEERS`).
    #[arg(long, value_delimiter = ',', value_name = "PEER_ID", global = true)]
    pub rag_allowed_peers: Vec<String>,

    /// Embedding model for the local runtime (default: its first listed
    /// model). All contributors must use the same one.
    #[arg(long, value_name = "NAME", requires = "local_runtime_url")]
    pub embedding_model: Option<String>,

    /// Draft model on the local runtime for speculative decoding (default:
    /// its first listed model), e.g. qwen2.5-coder:1.5b.
    #[arg(long, value_name = "NAME", requires = "local_runtime_url")]
    pub draft_model: Option<String>,

    /// HuggingFace `tokenizer.json` used to turn `--query` text into token ids
    /// and generated ids back into text. Every node in a swarm must use the
    /// same vocabulary; peers with a different one are refused at
    /// registration. Without it a built-in byte-level tokenizer is used.
    #[arg(long, value_name = "PATH")]
    pub tokenizer_path: Option<PathBuf>,

    /// Fraction (0..=1) of decode rounds whose stage output is re-verified on
    /// a shadow peer. A peer that disagrees is quarantined. 0 disables.
    #[arg(long, default_value_t = 0.05, value_parser = parse_rate, value_name = "RATE")]
    pub audit_rate: f64,

    /// Let the terminal pipeline stage verify drafts inside its forward call
    /// instead of costing a separate round trip
    /// (`--fused-verify=false` restores the extra verify hop).
    #[arg(long, default_value_t = true, action = ArgAction::Set, value_name = "BOOL")]
    pub fused_verify: bool,

    /// Let pipeline stages forward activations straight to the next stage
    /// instead of bouncing every hop through the client
    /// (`--direct-chaining=false` forces the client-relay path).
    #[arg(long, default_value_t = true, action = ArgAction::Set, value_name = "BOOL")]
    pub direct_chaining: bool,

    /// Answer `--query` with the recursive planner: a sandboxed Starlark
    /// script splits the retrieved context into sub-queries that are fanned
    /// out to the swarm in parallel, then the answers are synthesised.
    #[arg(long)]
    pub deep_research: bool,

    /// Retrieved context longer than this many characters is routed through
    /// the recursive planner automatically.
    #[arg(long, default_value_t = 16_000, value_name = "CHARS")]
    pub rlm_context_threshold_chars: usize,

    /// Planner iterations: each runs the Starlark script once, dispatches the
    /// sub-queries it queued, and feeds the answers back as `history`.
    /// Clamped to 1..=5.
    #[arg(long, default_value_t = 3, value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
    pub max_rlm_iterations: u32,

    /// Hard cap on sub-queries one planner script may issue (cumulative over
    /// all iterations).
    #[arg(long, default_value_t = 16, value_name = "N")]
    pub max_sub_queries: usize,

    /// Maximum concurrent sub-queries dispatched in parallel (`None` auto-sizes
    /// to active healthy pipeline/answerer replicas, avoiding 1-replica CPU stampedes).
    #[arg(long, value_parser = parse_positive_usize, value_name = "N")]
    pub rlm_max_concurrency: Option<usize>,

    /// Starlark planner script replacing the built-in one. It sees `context`,
    /// `question`, `sections`, and `llm_query(chunk, question)`, and must set
    /// `result`.
    #[arg(long, value_name = "PATH")]
    pub rlm_script: Option<PathBuf>,

    /// Require this bearer token on `/v1/models` and `/v1/chat/completions`.
    #[arg(long, value_name = "SECRET", global = true)]
    pub api_key: Option<String>,

    /// Read the HTTP gateway bearer token from this file (also `HARMONY_API_KEY_FILE`).
    #[arg(long, value_name = "PATH", global = true)]
    pub api_key_file: Option<PathBuf>,

    /// Path to a PEM-encoded X.509 certificate chain enabling native HTTPS (`rustls`) on the HTTP gateway.
    #[arg(
        long,
        value_name = "PEM_PATH",
        requires = "http_tls_key",
        global = true
    )]
    pub http_tls_cert: Option<PathBuf>,

    /// Path to the PEM-encoded private key matching `--http-tls-cert` for native gateway HTTPS.
    #[arg(
        long,
        value_name = "PEM_PATH",
        requires = "http_tls_cert",
        global = true
    )]
    pub http_tls_key: Option<PathBuf>,

    /// Explicitly allow `/v1/swarm/credentials/reveal` and `/v1/swarm/token/rotate` over cleartext non-loopback HTTP (not recommended).
    #[arg(long, action = ArgAction::SetTrue, global = true)]
    pub allow_remote_credential_reveal: bool,

    /// Require Bearer authentication + rate limiting on `GET /.well-known/agent-card.json` and `/.well-known/agent.json`
    /// (also enforced automatically under `--air-gapped` or `HARMONY_REQUIRE_AUTH_AGENT_CARD=1`).
    #[arg(long, action = ArgAction::SetTrue, global = true)]
    pub require_auth_agent_card: bool,

    /// Optional gRPC endpoint URL advertised as a `GRPC` interface in A2A `AgentCard.supportedInterfaces[]`.
    #[arg(long, global = true, value_name = "URL")]
    pub a2a_grpc_url: Option<String>,

    /// Allow absent or `0.3` `A2A-Version` on A2A v1.0 routes (backward-compatibility mode).
    #[arg(long, action = ArgAction::SetTrue, global = true)]
    pub a2a_compat_v03: bool,

    /// Enable opt-in outbound A2A push-notification webhooks (hard-blocked under `--air-gapped`).
    #[arg(long, action = ArgAction::SetTrue, global = true)]
    pub a2a_webhooks: bool,

    /// Attach cryptographically signed `InferenceReceipt` (`H-03`) to HTTP completion, RAG, and research responses.
    #[arg(long, action = ArgAction::SetTrue, global = true)]
    pub inference_receipts: bool,

    /// Attach EU AI Act Article 50 provenance metadata to generated `InferenceReceipt` payloads.
    #[arg(long, action = ArgAction::SetTrue, global = true)]
    pub eu_ai_act_provenance: bool,

    /// Print the active Dashboard API token from `<data-dir>/node-profile.json` (generating one if absent) and exit.
    #[arg(long, action = ArgAction::SetTrue, global = true)]
    pub print_token: bool,

    /// Rotate (regenerate) the 256-bit Dashboard API token in `<data-dir>/node-profile.json`.
    #[arg(long, action = ArgAction::SetTrue, global = true)]
    pub rotate_token: bool,

    /// Rotate (regenerate) both the 256-bit Dashboard API token and the auto-managed cluster secret.
    #[arg(long, action = ArgAction::SetTrue, global = true)]
    pub rotate_all_secrets: bool,

    /// Export newly generated or rotated credentials to PATH (default: ./harmony-credentials.env;
    /// writes JSON when PATH ends in .json). Refuses if credentials were already revealed unless
    /// paired with --rotate-token or --rotate-all-secrets.
    #[arg(
        long,
        num_args = 0..=1,
        default_missing_value = "harmony-credentials.env",
        value_name = "PATH",
        global = true
    )]
    pub export_credentials: Option<PathBuf>,

    /// Per-client sliding-window request limit (requests per minute).
    #[arg(
        long,
        value_name = "N",
        value_parser = clap::value_parser!(u32).range(1..),
        global = true
    )]
    pub rate_limit_rpm: Option<u32>,

    /// Comma-separated CIDR ranges (or single IPs) of reverse proxies trusted to
    /// supply `X-Forwarded-For` / `X-Real-IP` client IP headers (also `HARMONY_TRUSTED_PROXIES`).
    #[arg(long, value_delimiter = ',', value_name = "CIDR", global = true)]
    pub trusted_proxies: Vec<String>,

    /// Comma-separated allowlist of browser `Origin` URLs permitted for cross-origin
    /// CORS requests (default: empty, denying cross-origin browser access; also `HARMONY_CORS_ORIGINS`).
    #[arg(long, value_delimiter = ',', value_name = "ORIGIN", global = true)]
    pub cors_allow_origins: Vec<String>,

    /// Optional JSONL path for persisting signed `WorkReceipt` audit records.
    #[arg(long, value_name = "FILE", global = true)]
    pub audit_log_path: Option<PathBuf>,

    /// Shared cluster secret enabling admission tags for registrations and
    /// LAN beacons. Can also be set via HARMONY_CLUSTER_SECRET.
    #[arg(long, value_name = "SECRET", global = true)]
    pub cluster_secret: Option<String>,

    /// Read the shared cluster secret from this file (also `HARMONY_CLUSTER_SECRET_FILE`).
    #[arg(long, value_name = "PATH", global = true)]
    pub cluster_secret_file: Option<PathBuf>,

    /// Explicitly allow binding without a shared `cluster_secret` or peer allowlist
    /// (not recommended outside isolated local testing).
    #[arg(long, action = ArgAction::SetTrue, global = true)]
    pub allow_unauthenticated_cluster: bool,

    /// Comma-separated allowlist of exact peer identities allowed to join.
    #[arg(long, value_delimiter = ',', value_name = "PEER_ID", global = true)]
    pub allowed_peers: Vec<String>,

    /// File containing one allowed peer id per line (supports comments with #; also `HARMONY_ALLOWED_PEERS_FILE`).
    #[arg(long, value_name = "PATH", global = true)]
    pub allowed_peers_file: Option<PathBuf>,

    /// DNS seed for service discovery. Repeatable; supports headless service
    /// names (`HOST[:PORT]`) and SRV labels (also `HARMONY_DNS_SEEDS`).
    #[arg(long, value_name = "HOST[:PORT]", global = true)]
    pub dns_seed: Vec<String>,

    /// Maximum cached completions in the gateway BLAKE3 exact-match LRU (`0` disables).
    #[arg(long, default_value_t = 256, value_name = "N", global = true)]
    pub response_cache_entries: usize,

    /// Opt-in TurboQuant QJL cosine similarity threshold in `(0.0..=1.0]` for gateway
    /// semantic response caching (disabled by default).
    #[arg(
        long,
        value_parser = parse_semantic_cache_threshold,
        value_name = "THRESHOLD",
        global = true
    )]
    pub semantic_cache_threshold: Option<f32>,

    /// Hardware specialization for asymmetric Prefill/Decode scheduling (`auto`, `prefill`, `decode`, `balanced`).
    #[arg(long, value_enum, default_value_t = NodeRoleArg::Auto, global = true)]
    pub node_role: NodeRoleArg,

    /// Prompt token threshold at or above which disaggregated P/D prefill runs (`0` disables).
    #[arg(long, default_value_t = 256, value_name = "TOKENS", global = true)]
    pub prefill_disagg_threshold: u32,

    /// Optional directory containing hot-swappable LoRA / DoRA Safetensors adapters.
    #[arg(long, value_name = "PATH", global = true)]
    pub lora_dir: Option<PathBuf>,

    /// Maximum resident LoRA / DoRA adapter cache size in MB.
    #[arg(long, default_value_t = 512, value_name = "MB", global = true)]
    pub lora_cache_mb: u32,

    /// Confidence threshold in `[0.0..=1.0]` for stage-boundary early exit (`1.0` = disabled).
    #[arg(
        long,
        default_value_t = 1.0,
        value_parser = parse_early_exit_threshold,
        value_name = "THRESHOLD",
        global = true
    )]
    pub early_exit_threshold: f32,

    /// Minimum risk-adaptive shadow audit probability for high-reputation peers.
    #[arg(
        long,
        default_value_t = 0.05,
        value_parser = parse_rate,
        value_name = "RATE",
        global = true
    )]
    pub audit_min_sample_rate: f64,

    /// Prioritize verified contributors ahead of pure consumers under gateway contention.
    #[arg(long, default_value_t = true, action = ArgAction::Set, value_name = "BOOL", global = true)]
    pub contributor_priority: bool,

    /// Maximum concurrent gateway generations admitted before queuing.
    #[arg(
        long,
        default_value_t = 4,
        value_parser = parse_positive_usize,
        value_name = "N",
        global = true
    )]
    pub max_concurrent_generations: usize,

    /// Stream `.safetensors` model shards from mesh peers over QUIC with BLAKE3 verification before Hugging Face HTTP fallback.
    #[arg(long, default_value_t = false, action = ArgAction::SetTrue, global = true)]
    pub p2p_weights: bool,

    /// Dynamically split the most-loaded worker's layer slice when a `--layers auto` worker joins a 100%-covered cluster.
    #[arg(long, default_value_t = false, action = ArgAction::Set, value_name = "BOOL", global = true)]
    pub rebalance_on_join: bool,

    /// Path to a `worker.toml` configuration file (also `HARMONY_CONFIG`).
    #[arg(long = "config", value_name = "PATH", global = true)]
    pub config: Option<PathBuf>,

    /// Expected compute worker count on the coordinator to finalize planning immediately without waiting for debounce.
    #[arg(long, value_name = "N", global = true)]
    pub expected_peers: Option<usize>,

    /// Coordinator join debounce window in milliseconds (default `5000`; also `HARMONY_PLAN_DEBOUNCE_MS`).
    #[arg(long, value_name = "MS", global = true)]
    pub plan_debounce_ms: Option<u64>,

    /// Maximum seconds an `auto` worker waits for coordinator layer assignment (default `30`; also `HARMONY_PLAN_WAIT_TIMEOUT_SECS`).
    #[arg(long, value_name = "SECS", global = true)]
    pub plan_wait_timeout_secs: Option<u64>,

    /// Opt-in to allow overlapping manual layer ranges instead of failing closed (`Conflict`).
    #[arg(long, default_value_t = false, action = ArgAction::SetTrue, global = true)]
    pub allow_layer_overlap: bool,

    /// Global cluster planner optimization objective (`latency`, `throughput`, or `capacity`; also `HARMONY_PLANNER_OBJECTIVE`, default: `latency`).
    #[arg(long, value_name = "OBJECTIVE", global = true)]
    pub planner_objective: Option<protocol::AllocationObjective>,

    /// Directory for persistent node state (`node-profile.json`) and disk capacity checks.
    #[arg(long, value_name = "PATH", global = true)]
    pub data_dir: Option<PathBuf>,

    /// Comma-separated allowlist of trusted model providers (default: `huggingface`).
    #[arg(
        long,
        value_delimiter = ',',
        default_value = "huggingface",
        value_name = "PROVIDER",
        global = true
    )]
    pub trusted_providers: Vec<String>,

    /// Enforce strict air-gapped enclave mode (`HARMONY_AIR_GAPPED=1`): blocks outbound
    /// Hugging Face HTTP fetches, disables UDP LAN discovery broadcasts, restricts
    /// providers to local-only sources, and rejects external DNS seed resolution.
    #[arg(
        long,
        action = ArgAction::SetTrue,
        conflicts_with = "lan_discovery",
        global = true
    )]
    pub air_gapped: bool,

    /// Auto-open the web dashboard in the default browser once ready.
    #[arg(long, action = ArgAction::SetTrue, global = true)]
    pub open: bool,

    /// Disable the animated CLI startup display and render a single static frame.
    #[arg(long, action = ArgAction::SetTrue, global = true)]
    pub no_anim: bool,

    /// Comma-separated PCI-ordered CUDA GPU indices to use (e.g. `1` or `0,1`; also `HARMONY_GPU_INDEX`).
    #[arg(long, value_delimiter = ',', value_name = "INDICES", global = true)]
    pub gpu_index: Vec<usize>,

    /// Disable automatic multi-GPU supervisor fan-out when >= 2 GPUs are detected (also `HARMONY_NO_MULTI_GPU=1`).
    #[arg(long, action = ArgAction::SetTrue, global = true)]
    pub no_multi_gpu: bool,

    /// VRAM headroom in MB reserved per GPU for WDDM/OS/CUDA context before layer partitioning (also `HARMONY_VRAM_HEADROOM_MB`).
    #[arg(long, value_name = "MB", global = true)]
    pub vram_headroom_mb: Option<u32>,

    /// Explicit usable GPU VRAM budget in MB (overrides auto-probed free VRAM minus 350 MB display reserve; also `HARMONY_VRAM_BUDGET_MB`).
    #[arg(long, value_name = "MB", global = true)]
    pub vram_budget_mb: Option<u32>,

    /// Host system-RAM ceiling in MB for overflow layers and cold TurboQuant KV blocks (`0` = strict VRAM-only; also `HARMONY_RAM_OFFLOAD_MB`).
    #[arg(long, value_name = "MB", global = true)]
    pub ram_offload_mb: Option<u32>,

    /// Explicit GPU VRAM reserve in MB for resident KV cache (also `HARMONY_KV_VRAM_RESERVE_MB`).
    #[arg(long, value_name = "MB", global = true)]
    pub kv_vram_reserve_mb: Option<u32>,

    /// Phase-aware offload execution mode: `auto` (default), `always-cpu-ram`, or `always-gpu-prefetch` (also `HARMONY_OFFLOAD_MODE`).
    #[arg(long, value_name = "MODE", global = true)]
    pub offload_mode: Option<String>,

    /// Number of temporal DMA staging ring slots per device (`2..=16`, default `2`; also `HARMONY_OFFLOAD_RING_SLOTS`).
    #[arg(long, value_name = "N", global = true)]
    pub offload_ring_slots: Option<usize>,

    /// Maximum staging pool cap in MB for RAM-offloaded layers (also `HARMONY_OFFLOAD_MAX_STAGING_MB`).
    #[arg(long, value_name = "MB", global = true)]
    pub offload_max_staging_mb: Option<u32>,

    /// Effective PCIe H2D bandwidth in GB/s for the offload-cliff cost model (default `6.5`; also `HARMONY_PCIE_H2D_GBPS`).
    #[arg(long, value_name = "GBPS", global = true)]
    pub pcie_h2d_gbps: Option<f64>,

    /// MoE tensor partitioning mode: `auto` (default), `layer`, or `role-aware` (also `HARMONY_MOE_SPLIT_MODE`).
    #[arg(long, value_parser = moe_args::parse_moe_split_mode, value_name = "MODE", global = true)]
    pub moe_split_mode: Option<protocol::moe::MoeSplitMode>,

    /// MoE CPU cache-line repacking policy: `auto` (default), `off`, or `force` (also `HARMONY_MOE_CPU_REPACK`).
    #[arg(long, value_parser = moe_args::parse_moe_cpu_repack, value_name = "MODE", global = true)]
    pub moe_cpu_repack: Option<protocol::moe::CpuRepackMode>,

    /// Maximum hot-expert replica slots per layer (`1..=16`, default `2`; also `HARMONY_MOE_EXPERT_REPLICAS`).
    #[arg(long, value_parser = moe_args::parse_moe_expert_replicas, value_name = "N", global = true)]
    pub moe_expert_replicas: Option<u16>,

    /// EWMA activation decay factor in `(0.0, 1.0]` for MoE routing stats (default `0.25`; also `HARMONY_MOE_ACTIVATION_DECAY`).
    #[arg(long, value_parser = moe_args::parse_moe_activation_decay, value_name = "DECAY", global = true)]
    pub moe_activation_decay: Option<f64>,

    /// Maximum MoE expert migration budget per window in MiB (`>= 1`, default `512`; also `HARMONY_MOE_MAX_MIGRATION_MB`).
    #[arg(long, value_parser = moe_args::parse_moe_max_migration_mb, value_name = "MB", global = true)]
    pub moe_max_migration_mb: Option<u64>,

    /// Host-RAM budget in MiB for the CPU MoE expert LRU cache (default: auto-sized from available host RAM; also `HARMONY_MOE_CPU_CACHE_MB`).
    #[arg(long, value_parser = moe_args::parse_moe_max_migration_mb, value_name = "MB", global = true)]
    pub moe_cpu_cache_mb: Option<u64>,

    /// MoE VRAM expert caching policy: `adaptive` (default) or `legacy` (also `HARMONY_MOE_VRAM_POLICY`).
    #[arg(long, value_parser = runtime_schema::parse_moe_vram_policy, value_name = "POLICY", global = true)]
    pub moe_vram_policy: Option<compute_plane::moe::placement_policy::MoeVramPolicyKind>,

    /// Explicit prefill chunk size in tokens (`>= 1`, default: auto; also `HARMONY_PREFILL_CHUNK_SIZE`).
    #[arg(long, value_parser = runtime_schema::parse_prefill_chunk_size, value_name = "TOKENS", global = true)]
    pub prefill_chunk_size: Option<usize>,

    /// Opt-in GPU keepalive pulse mode: `off` (default), `auto`, or `on` (also `HARMONY_GPU_KEEPALIVE`).
    #[arg(long, value_parser = runtime_schema::parse_gpu_keepalive, value_name = "MODE", global = true)]
    pub gpu_keepalive: Option<crate::gpu_power::GpuKeepaliveMode>,

    /// Enable or disable bounded startup hardware micro-calibration (`true`/`false`, default: `true`; also `HARMONY_CALIBRATE_STARTUP`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true", value_parser = runtime_schema::parse_bool_flag, value_name = "BOOL", global = true)]
    pub calibrate_startup: Option<bool>,

    /// Override OS mmap page-cache reserve in MiB when `no_mmap` is false (default: auto; also `HARMONY_RAM_PAGE_CACHE_RESERVE_MB`).
    #[arg(long, value_name = "MB", global = true)]
    pub ram_page_cache_reserve_mb: Option<u64>,

    /// Internal guard flag set by the multi-GPU supervisor when spawning per-GPU child workers.
    #[arg(long, hide = true, action = ArgAction::SetTrue, global = true)]
    pub supervisor_child: bool,

    /// Print the redacted effective configuration and exit 0 without binding sockets or downloading models.
    #[arg(long, action = ArgAction::SetTrue, global = true)]
    pub print_config: bool,
}

impl CliArgs {
    /// True when `--air-gapped`, `HARMONY_AIR_GAPPED`, or `HARMONY_AIRGAP` is active.
    pub fn effective_air_gapped(&self) -> bool {
        self.air_gapped
            || config::env_flag_is_true("HARMONY_AIR_GAPPED")
            || config::env_flag_is_true("HARMONY_AIRGAP")
    }

    /// True when invoked with no subcommand and no operational overrides,
    /// allowing interactive TTY launches to enter the unified swarm wizard.
    pub fn is_bare_invocation(&self) -> bool {
        self.command.is_none()
            && self.mode == NodeMode::Hybrid
            && self.layers.is_none()
            && !self.auto_assign_layers
            && self.listen_addr == "0.0.0.0:7777"
            && self.join.is_none()
            && self.bootstrap_peers.is_empty()
            && self.contribute_ram_gb.is_none()
            && self.contribute_vram_gb.is_none()
            && self.local_runtime_url.is_none()
            && self.model_path.is_none()
            && self.candle_model.is_none()
            && self.candle_draft_model.is_none()
            && self.hf_model.is_none()
            && self.total_layers.is_none()
            && self.knowledge_dir.is_none()
            && self.query.is_none()
            && self.tokenizer_path.is_none()
            && self.api_key.is_none()
            && self.api_key_file.is_none()
            && self.cluster_secret.is_none()
            && self.cluster_secret_file.is_none()
            && !self.allow_unauthenticated_cluster
            && self.allowed_peers.is_empty()
            && self.allowed_peers_file.is_none()
            && !self.allow_remote_rag_write
            && self.rag_private.is_none()
            && self.rag_allowed_peers.is_empty()
            && self.dns_seed.is_empty()
            && self.generate_tokens == 32
            && !self.print_token
            && !self.rotate_token
            && !self.rotate_all_secrets
            && self.export_credentials.is_none()
            && !self.print_config
    }
}

/// Detect whether `--api-key` or `--cluster-secret` was passed directly on the CLI
/// argument vector (which exposes secrets in OS process tables).
pub fn detect_cli_secret_flags(args: &[String]) -> (bool, bool) {
    let mut api_key_in_argv = false;
    let mut cluster_secret_in_argv = false;
    for arg in args.iter().skip(1) {
        if arg == "--" {
            break;
        }
        if arg == "--api-key" || arg.starts_with("--api-key=") {
            api_key_in_argv = true;
        } else if arg == "--cluster-secret" || arg.starts_with("--cluster-secret=") {
            cluster_secret_in_argv = true;
        }
    }
    (api_key_in_argv, cluster_secret_in_argv)
}

/// Log a startup warning whenever `--api-key` or `--cluster-secret` was supplied
/// directly on the command line rather than via `*_FILE` or an environment variable.
pub fn warn_if_cli_secret_args(args: &[String]) {
    let (api_key_in_argv, cluster_secret_in_argv) = detect_cli_secret_flags(args);
    if api_key_in_argv {
        tracing::warn!(
            target: "harmony::security_audit",
            event = "cli_secret_in_argv",
            flag = "--api-key",
            "passing --api-key on the command line exposes the secret in OS process tables (ps / /proc/<pid>/cmdline); prefer --api-key-file or HARMONY_API_KEY_FILE"
        );
    }
    if cluster_secret_in_argv {
        tracing::warn!(
            target: "harmony::security_audit",
            event = "cli_secret_in_argv",
            flag = "--cluster-secret",
            "passing --cluster-secret on the command line exposes the secret in OS process tables (ps / /proc/<pid>/cmdline); prefer --cluster-secret-file or HARMONY_CLUSTER_SECRET_FILE"
        );
    }
}

/// Parse CLI arguments into a [`Config`].
pub fn parse_args() -> Config {
    CliArgs::parse().into()
}

#[cfg(test)]
#[path = "tests.rs"]
pub(crate) mod tests;
