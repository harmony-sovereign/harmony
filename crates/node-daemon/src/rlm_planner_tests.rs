use super::*;

fn input(sections: &[&str]) -> PlannerInput {
    PlannerInput::new(
        "what matters?",
        sections.iter().map(|s| s.to_string()).collect(),
    )
}

fn run(script: &str, sections: &[&str], limits: &PlannerLimits) -> Result<Plan> {
    plan(script, &input(sections), limits)
}

fn text(p: &Plan, answers: &[String]) -> String {
    p.fill(p.result.as_deref().unwrap_or_default(), answers)
}

#[test]
fn default_script_fans_out_one_query_per_section_first() {
    let p = run(
        DEFAULT_SCRIPT,
        &["alpha", "beta", "gamma"],
        &PlannerLimits::default(),
    )
    .unwrap();
    assert_eq!(p.specs.len(), 3);
    assert_eq!(p.specs[1].chunk, "beta");
    assert_eq!(p.specs[2].question, "what matters?");
    assert!(p.ticks > 0 && p.final_answer.is_none() && p.synthesize);
    let answers: Vec<String> = ["A", "B", "C"].map(String::from).to_vec();
    assert_eq!(text(&p, &answers), "A\n\nB\n\nC");
    // Unanswered placeholders stay visible rather than vanishing.
    assert!(text(&p, &answers[..1]).contains("<<answer:1>>"));
}

#[test]
fn default_script_follows_up_over_the_findings_on_iteration_one() {
    let mut second = input(&["alpha", "beta"]);
    second.iteration = 1;
    second.sub_queries_used = 2;
    second.history = ["one", "two"]
        .iter()
        .map(|a| HistoryEntry {
            question: "q".into(),
            chunk: "c".into(),
            answer: a.to_string(),
        })
        .collect();
    let p = plan(DEFAULT_SCRIPT, &second, &PlannerLimits::default()).unwrap();
    assert_eq!(p.specs.len(), 1);
    assert_eq!(
        p.specs[0].chunk, "one\n\ntwo",
        "the follow-up reads every finding"
    );
    assert!(p.specs[0].question.ends_with("what matters?"));
    let fin = p.final_answer.as_deref().unwrap();
    assert_eq!(p.fill(fin, &["done".into()]), "done");
}

#[test]
fn scripts_see_iteration_and_history_and_can_branch_on_answers() {
    let script = r#"
if iteration == 0:
    queued = llm_query(sections[0], "first")
elif "yes" in history[0]["answer"]:
    final_answer = "took the yes branch after " + history[0]["question"]
else:
    final_answer = "took the no branch"
synthesize = False
"#;
    let mut second = input(&["x"]);
    second.iteration = 1;
    for (answer, want) in [
        ("yes!", "took the yes branch after first"),
        ("nope", "took the no branch"),
    ] {
        second.history = vec![HistoryEntry {
            question: "first".into(),
            chunk: "x".into(),
            answer: answer.into(),
        }];
        let p = plan(script, &second, &PlannerLimits::default()).unwrap();
        assert_eq!(p.final_answer.as_deref(), Some(want));
        assert!(p.specs.is_empty() && !p.synthesize);
    }
    // Iteration 0 queues, sets no result, and that is fine.
    let p = run(script, &["x"], &PlannerLimits::default()).unwrap();
    assert_eq!(
        (p.specs.len(), p.result.is_none(), p.final_answer.is_none()),
        (1, true, true)
    );
}

#[test]
fn render_does_not_confuse_ids_sharing_a_prefix() {
    let sections: Vec<String> = (0..12).map(|i| format!("s{i}")).collect();
    let refs: Vec<&str> = sections.iter().map(String::as_str).collect();
    let p = run(DEFAULT_SCRIPT, &refs, &PlannerLimits::default()).unwrap();
    let answers: Vec<String> = (0..12).map(|i| format!("a{i}")).collect();
    let rendered = text(&p, &answers);
    assert!(rendered.contains("a10") && rendered.contains("a11"));
    assert!(!rendered.contains("<<"));
}

#[test]
fn custom_scripts_can_batch_sections_and_use_helpers() {
    let script = r#"
def pairs(xs):
    out = []
    for i in range(0, len(xs), 2):
        out.append("\n".join(xs[i:i + 2]))
    return out

result = [llm_query(c, "summarise: " + question) for c in pairs(sections)]
"#;
    let p = run(
        script,
        &["a", "b", "c", "d", "e"],
        &PlannerLimits::default(),
    )
    .unwrap();
    assert_eq!(p.specs.len(), 3);
    assert_eq!(p.specs[0].chunk, "a\nb");
    assert_eq!(p.specs[2].chunk, "e");
    assert_eq!(p.specs[0].question, "summarise: what matters?");
}
#[test]
fn budget_is_cumulative_across_iterations() {
    let limits = PlannerLimits {
        max_sub_queries: 16,
        ..PlannerLimits::default()
    };
    let script = r#"result = [llm_query(str(i), question) for i in range(20)]"#;
    let err = run(script, &["x"], &limits).unwrap_err().to_string();
    assert!(err.contains("budget of 16"), "{err}");

    // 10 already spent leaves room for 6, not 7.
    let script = r#"result = [llm_query(str(i), question) for i in range(7)]"#;
    let mut later = input(&["x"]);
    later.iteration = 1;
    later.sub_queries_used = 10;
    let err = plan(script, &later, &limits).unwrap_err().to_string();
    assert!(err.contains("10 used in earlier iterations"), "{err}");
    let ok = r#"result = [llm_query(str(i), question) for i in range(6)]"#;
    assert_eq!(plan(ok, &later, &limits).unwrap().specs.len(), 6);
}

#[test]
fn runaway_loops_are_stopped_by_the_tick_limit() {
    let limits = PlannerLimits {
        max_ticks: 10_000,
        ..PlannerLimits::default()
    };
    let script = "def spin():\n    for i in range(100000000):\n        pass\nspin()\nresult = ''";
    let started = std::time::Instant::now();
    let err = run(script, &["x"], &limits).unwrap_err().to_string();
    assert!(started.elapsed() < std::time::Duration::from_secs(5));
    assert!(err.to_lowercase().contains("tick"), "{err}");
}

#[test]
fn deep_recursion_is_stopped_by_the_stack_limit() {
    let script = "def f(n):\n    return f(n + 1)\nf(0)\nresult = ''";
    let err = run(script, &["x"], &PlannerLimits::default())
        .unwrap_err()
        .to_string();
    assert!(!err.is_empty());
}

#[test]
fn scripts_are_hermetic() {
    let limits = PlannerLimits::default();
    for script in [
        "load('other.star', 'x')\nresult = ''",
        "result = open('/etc/passwd').read()",
        "result = __import__('os').getcwd()",
        "result = http_get('http://example.com')",
    ] {
        assert!(run(script, &["x"], &limits).is_err(), "{script}");
    }
}

#[test]
fn bad_values_and_oversized_inputs_are_rejected() {
    let limits = PlannerLimits::default();
    assert!(run("result = 5", &["x"], &limits).is_err());
    assert!(run("result = ['a', 3]", &["x"], &limits).is_err());
    assert!(run("final_answer = 7", &["x"], &limits).is_err());
    assert!(run("synthesize = 'no'", &["x"], &limits).is_err());
    assert!(run("result = (", &["x"], &limits).is_err(), "syntax error");

    let long = "x".repeat(limits.max_script_bytes + 1);
    assert!(run(&format!("result = '{long}'"), &["x"], &limits).is_err());

    let huge = "y".repeat(MAX_SUBQUERY_CONTEXT_BYTES + 1);
    let script = "result = llm_query(sections[0], question)";
    assert!(run(script, &[huge.as_str()], &limits).is_err());
}

#[test]
fn a_script_with_no_queries_is_just_a_template() {
    let p = run(
        "result = 'nothing to ask'",
        &["x"],
        &PlannerLimits::default(),
    )
    .unwrap();
    assert!(p.specs.is_empty());
    assert_eq!(text(&p, &[]), "nothing to ask");
    // No result and no final answer is the dispatcher's problem, not the planner's.
    assert!(run("x = 1", &["x"], &PlannerLimits::default())
        .unwrap()
        .result
        .is_none());
}
