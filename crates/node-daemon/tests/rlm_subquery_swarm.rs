//! Recursive (Starlark-planned) sub-query fan-out over real localhost QUIC.
//!
//! A knowledge node holds a corpus of eight sections. The client retrieves them
//! over QUIC, the planner script turns them into eight sub-queries, and those
//! are spread across four answerer peers (each takes 150 ms per answer, like a
//! slow model), so the fan-out must finish far faster than a sequential run.
//!
//! Answers here come from the deterministic mock answerer, which echoes the
//! first line of the slice it was given, so the test can prove that every
//! section was answered, by whom, and in what order the answers were merged.

use compute_plane::MockBackend;
use node_daemon::orchestrator::EngineKind;
use node_daemon::rlm_dispatch::Served;
use node_daemon::{Config, NodeMode, Orchestrator};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

const SECTIONS: usize = 8;
const ANSWER_DELAY: Duration = Duration::from_millis(150);
const QUESTION: &str = "What does the swarm do when a peer fails during failover?";

fn node_config(mode: NodeMode) -> Config {
    Config {
        mode,
        listen_addr: "127.0.0.1:0".into(),
        ping_interval_ms: 100,
        quic_timeout_ms: 2000,
        probe_environment: false,
        contribute_ram_gb: Some(1.0),
        layer_mem_mb: 16,
        total_layers: Some(32),
        generate_tokens: 8,
        swarm_wait_secs: 10,
        rag_top_k: 3,
        ..Config::default()
    }
}

fn pinned(node: &Orchestrator) -> String {
    format!("{}@{}", node.peer_id(), node.local_addr().expect("addr"))
}

async fn wait_until(what: &str, mut cond: impl FnMut() -> bool) {
    for _ in 0..200 {
        if cond() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("timed out waiting for: {what}");
}

/// One ~800 character file per section, so each becomes exactly one chunk.
fn corpus_dir(name: &str) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "harmony-rlm-{}-{}-{name}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create corpus dir");
    for n in 0..SECTIONS {
        let body = format!(
            "# Section {n}: failover notes\n\nWhen a peer fails the swarm detects the failure, \
             promotes a warm standby for the same layer range and rebuilds the key value cache by \
             replaying the committed context. Section {n} covers the part of the failover design \
             about peer {n}: heartbeats stop, the registry marks the peer unhealthy, the client \
             recomputes the pipeline route and the session continues without dropping tokens. {}",
            "The standby already holds the weights, so nothing has to move. ".repeat(6)
        );
        std::fs::write(dir.join(format!("section_{n}.md")), body).expect("write section");
    }
    dir
}

struct Swarm {
    answerers: Vec<(Orchestrator, Arc<MockBackend>)>,
    knowledge: Orchestrator,
    client: Orchestrator,
    dir: PathBuf,
}

impl Swarm {
    async fn spawn(configure_client: impl FnOnce(&mut Config)) -> Swarm {
        let mut answerers: Vec<(Orchestrator, Arc<MockBackend>)> = Vec::new();
        for _ in 0..4 {
            let mut cfg = node_config(NodeMode::SwarmNode);
            if let Some((seed, _)) = answerers.first() {
                cfg.bootstrap_peers = vec![pinned(seed)];
            }
            let answerer = Arc::new(MockBackend::new().with_answer_delay(ANSWER_DELAY));
            let node = Orchestrator::start_with_answerer(
                cfg,
                Box::new(MockBackend::new().with_reference_target()),
                EngineKind::WholeModel,
                Some(answerer.clone()),
            )
            .await
            .expect("answerer");
            answerers.push((node, answerer));
        }
        let seed = pinned(&answerers[0].0);

        let dir = corpus_dir("fanout");
        let mut k_cfg = node_config(NodeMode::Client);
        k_cfg.bootstrap_peers = vec![seed.clone()];
        k_cfg.knowledge_dir = Some(dir.clone());
        let knowledge = Orchestrator::start(k_cfg).await.expect("knowledge node");
        assert_eq!(knowledge.local_chunk_count(), SECTIONS);

        let mut c_cfg = node_config(NodeMode::Client);
        c_cfg.bootstrap_peers = vec![seed];
        configure_client(&mut c_cfg);
        let client = Orchestrator::start(c_cfg).await.expect("client");

        let embedder = client.embedder_id();
        let net = client.network().clone();
        wait_until("client sees the knowledge node and every answerer", || {
            net.knowledge_peers(&embedder).len() == 1 && net.subquery_peers().len() == 4
        })
        .await;
        Swarm {
            answerers,
            knowledge,
            client,
            dir,
        }
    }

    fn answers_served(&self) -> u32 {
        self.answerers.iter().map(|(_, a)| a.answers_served()).sum()
    }

    async fn shutdown(self) {
        self.client.shutdown().await;
        self.knowledge.shutdown().await;
        for (node, _) in self.answerers {
            node.shutdown().await;
        }
        let _ = std::fs::remove_dir_all(self.dir);
    }
}

/// Write a planner script next to the test binary's temp dir.
fn script_file(name: &str, body: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("harmony-rlm-{}-{name}.star", std::process::id()));
    std::fs::write(&path, body).expect("write script");
    path
}

#[tokio::test]
async fn deep_research_fans_sub_queries_out_in_parallel_across_peers() {
    let swarm = Swarm::spawn(|c| c.deep_research = true).await;
    let report = swarm
        .client
        .answer_query(QUESTION)
        .await
        .expect("deep research");
    let deep = report.deep_research.as_ref().expect("planner path");

    assert_eq!(report.chunks.len(), SECTIONS, "every section was retrieved");
    // Default planner: iteration 0 maps over the sections, iteration 1 follows up once.
    assert_eq!(deep.iterations.len(), 2);
    assert_eq!(
        (
            deep.iterations[0].sub_queries,
            deep.iterations[1].sub_queries
        ),
        (SECTIONS, 1)
    );
    let first: Vec<_> = deep
        .sub_answers
        .iter()
        .filter(|a| a.iteration == 0)
        .collect();
    assert_eq!(first.len(), SECTIONS);
    for n in 0..SECTIONS {
        assert!(
            first
                .iter()
                .any(|a| a.answer.contains(&format!("[Section {n}"))),
            "section {n} was not answered"
        );
    }
    // The follow-up read the combined findings: its slice starts with section 0's answer.
    assert!(deep.aggregate.contains("[[Section 0"), "{}", deep.aggregate);

    // Every sub-query ran on a remote answerer, spread across the peers.
    assert!(deep
        .sub_answers
        .iter()
        .all(|a| matches!(a.served_by, Served::Peer(_))));
    assert_eq!(deep.peers_used(), 4, "round-robin used every answerer");
    for (i, (_, answerer)) in swarm.answerers.iter().enumerate() {
        assert!(
            answerer.answers_served() >= 2,
            "answerer {i} served {}",
            answerer.answers_served()
        );
    }
    // Eight section queries, the follow-up, and the final synthesis.
    assert_eq!(swarm.answers_served(), SECTIONS as u32 + 2);

    // Parallel: the first batch's own latencies add up to a sequential run.
    let first_busy: Duration = first.iter().map(|a| a.latency).sum();
    assert!(first_busy >= ANSWER_DELAY * SECTIONS as u32);
    assert!(
        deep.iterations[0].fan_out_wall < first_busy.mul_f64(0.6),
        "wall {:?} vs sequential {first_busy:?}",
        deep.iterations[0].fan_out_wall
    );

    let answer = report.answer.as_deref().expect("synthesised answer");
    assert!(answer.contains("Using only these notes"), "{answer}");
    assert!(report.generation.is_none() && deep.plan_ticks > 0);

    println!(
        "\n=== deep research: {} sections -> {} sub-queries in {} iterations over {} peers ===\n\
         planner: {} ticks in {:.1?}\n\
         iteration 0 fan-out: {:.0?} wall vs {:.0?} sequential ({:.1}x)\n\
         synthesis: {:?}",
        SECTIONS,
        deep.sub_answers.len(),
        deep.iterations.len(),
        deep.peers_used(),
        deep.plan_ticks,
        deep.plan_time,
        deep.iterations[0].fan_out_wall,
        first_busy,
        first_busy.as_secs_f64() / deep.iterations[0].fan_out_wall.as_secs_f64(),
        answer
    );
    swarm.shutdown().await;
}

#[tokio::test]
async fn a_two_iteration_script_branches_on_the_first_answer() {
    let script = script_file(
        "branch",
        r#"
if iteration == 0:
    first = llm_query(sections[0], "Which section is this?")
else:
    previous = history[0]["answer"]
    if "Section 0" in previous:
        final_answer = llm_query("Earlier finding: " + previous, "Follow up on the failover mechanism")
    else:
        final_answer = "unexpected: " + previous
synthesize = False
"#,
    );
    let for_cfg = script.clone();
    let swarm = Swarm::spawn(move |c| {
        c.deep_research = true;
        c.rlm_script = Some(for_cfg);
    })
    .await;

    let report = swarm.client.answer_query(QUESTION).await.expect("query");
    let deep = report.deep_research.as_ref().expect("planner path");

    // One query per iteration, the second chosen by looking at the first answer.
    assert_eq!(deep.iterations.len(), 2);
    assert_eq!(deep.sub_answers.len(), 2);
    assert_eq!(
        deep.sub_answers
            .iter()
            .map(|a| a.iteration)
            .collect::<Vec<_>>(),
        [0, 1]
    );
    assert!(deep.sub_answers[0].answer.contains("Section 0"));
    // The follow-up crossed QUIC carrying the first answer as its context...
    let followed_up = &deep.sub_answers[1].answer;
    assert!(
        followed_up.contains("Earlier finding: [Section 0"),
        "{followed_up}"
    );
    assert!(
        followed_up.contains("Follow up on the failover mechanism"),
        "{followed_up}"
    );
    // ...and `synthesize = False` returned it directly: no third call.
    assert!(deep.synthesis.is_none());
    assert_eq!(report.answer.as_deref(), Some(deep.aggregate.as_str()));
    assert_eq!(deep.aggregate, *followed_up);
    assert_eq!(swarm.answers_served(), 2);
    assert!(deep
        .sub_answers
        .iter()
        .all(|a| matches!(a.served_by, Served::Peer(_))));

    println!(
        "\n=== iterative planner: iteration 0 asked about section 0; its answer steered iteration 1 ===\n\
         [0] {}\n[1] {followed_up}",
        deep.sub_answers[0].answer
    );
    swarm.shutdown().await;
    let _ = std::fs::remove_file(script);
}

#[tokio::test]
async fn the_sub_query_budget_is_cumulative_across_iterations() {
    let script = script_file(
        "cumulative",
        r#"
if iteration == 0:
    first = [llm_query(sections[0], "a" + str(i)) for i in range(10)]
else:
    more = [llm_query(sections[1], "b" + str(i)) for i in range(10)]
"#,
    );
    let for_cfg = script.clone();
    let swarm = Swarm::spawn(move |c| {
        c.deep_research = true;
        c.max_sub_queries = 16;
        c.rlm_script = Some(for_cfg);
    })
    .await;

    let err = swarm
        .client
        .answer_query(QUESTION)
        .await
        .expect_err("10 + 10 exceeds the budget of 16");
    let text = format!("{err:#}");
    assert!(
        text.contains("budget of 16") && text.contains("10 used in earlier iterations"),
        "{text}"
    );
    // The first iteration ran; nothing from the offending one was dispatched.
    assert_eq!(swarm.answers_served(), 10);
    swarm.shutdown().await;
    let _ = std::fs::remove_file(script);
}

#[tokio::test]
async fn a_single_iteration_cap_finishes_the_default_planner_without_a_follow_up() {
    let swarm = Swarm::spawn(|c| {
        c.deep_research = true;
        c.max_rlm_iterations = 1;
    })
    .await;
    let report = swarm.client.answer_query(QUESTION).await.expect("query");
    let deep = report.deep_research.as_ref().expect("planner path");
    assert_eq!(deep.iterations.len(), 1);
    assert_eq!(deep.sub_answers.len(), SECTIONS);
    for n in 0..SECTIONS {
        assert!(
            deep.aggregate.contains(&format!("[Section {n}")),
            "{}",
            deep.aggregate
        );
    }
    assert_eq!(
        swarm.answers_served(),
        SECTIONS as u32 + 1,
        "sections + synthesis"
    );
    swarm.shutdown().await;
}

#[tokio::test]
async fn a_planner_script_over_budget_aborts_before_dispatching_anything() {
    let script =
        std::env::temp_dir().join(format!("harmony-rlm-{}-greedy.star", std::process::id()));
    std::fs::write(
        &script,
        "result = [llm_query(sections[0], question + str(i)) for i in range(20)]",
    )
    .expect("write script");
    let script_for_cfg = script.clone();
    let swarm = Swarm::spawn(move |c| {
        c.deep_research = true;
        c.max_sub_queries = 16;
        c.rlm_script = Some(script_for_cfg);
    })
    .await;

    let err = swarm
        .client
        .answer_query(QUESTION)
        .await
        .expect_err("20 calls exceed the budget of 16");
    let text = format!("{err:#}");
    assert!(text.contains("budget of 16"), "{text}");
    assert_eq!(swarm.answers_served(), 0, "nothing was dispatched");

    swarm.shutdown().await;
    let _ = std::fs::remove_file(script);
}

#[tokio::test]
async fn oversized_context_is_routed_to_the_planner_automatically() {
    let swarm = Swarm::spawn(|c| {
        c.rlm_context_threshold_chars = 500;
        c.rag_top_k = 4;
    })
    .await;
    let report = swarm.client.answer_query(QUESTION).await.expect("query");
    let deep = report.deep_research.as_ref().expect("threshold tripped");
    assert_eq!(
        deep.sub_answers.iter().filter(|a| a.iteration == 0).count(),
        4
    );
    swarm.shutdown().await;

    // Under the threshold the ordinary pipeline answers, in readable text.
    let swarm = Swarm::spawn(|c| {
        c.rlm_context_threshold_chars = 1_000_000;
        c.rag_top_k = 2;
    })
    .await;
    let report = swarm.client.answer_query(QUESTION).await.expect("query");
    assert!(report.deep_research.is_none());
    let generation = report.generation.as_ref().expect("generated");
    assert_eq!(generation.tokens.len(), 8);
    let answer = report.answer.as_deref().expect("decoded answer");
    assert!(
        !answer.is_empty() && answer.chars().all(|c| !c.is_control()),
        "{answer:?}"
    );
    swarm.shutdown().await;
}

#[tokio::test]
async fn a_dead_answerer_is_skipped_by_retrying_on_another_peer() {
    let mut swarm = Swarm::spawn(|c| c.deep_research = true).await;
    // Never the seed: the other nodes bootstrapped through it.
    let (dead, _) = swarm.answerers.remove(3);
    let dead_id = dead.peer_id().clone();
    dead.shutdown().await;

    let report = swarm
        .client
        .answer_query(QUESTION)
        .await
        .expect("answers despite the dead peer");
    let deep = report.deep_research.as_ref().expect("planner path");
    assert_eq!(
        deep.sub_answers.len(),
        SECTIONS + 1,
        "sections plus the follow-up"
    );
    assert!(deep
        .sub_answers
        .iter()
        .all(|a| a.served_by != Served::Peer(dead_id.clone())));
    swarm.shutdown().await;
}
