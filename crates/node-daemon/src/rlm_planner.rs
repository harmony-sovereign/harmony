//! Recursive-language-model planner.
//!
//! For corpora too large to prefill into one pipeline, the client writes (or
//! is given) a short **Starlark** script that decides how to split the work.
//! It sees the retrieved `context`, the `question`, the `sections` list, and
//! calls `llm_query(chunk, question)` once per sub-question.
//!
//! The script runs once per *iteration* (up to `--max-rlm-iterations`, hard
//! capped at [`MAX_RLM_ITERATIONS`]). It also sees `iteration` (0-based) and
//! `history`, a list of `{"question", "chunk", "answer"}` dicts for every
//! sub-query answered in earlier iterations, so it can branch on what came
//! back. After each run:
//!
//! * `final_answer` set: done. Its placeholders are filled and the result is
//!   synthesised into the final answer (or returned as is when the script
//!   sets `synthesize = False`);
//! * otherwise, if `llm_query` calls were queued and this is not the last
//!   iteration: they are dispatched in parallel, their answers join `history`,
//!   and the script runs again;
//! * otherwise `result` is the outcome (the last iteration, or nothing left to ask).
//!
//! The script is untrusted code, so the sandbox is deliberately narrow:
//! * Starlark has no file, network, clock or process access, and `load` is
//!   disabled, so a script can only compute over the data it is handed;
//! * evaluation is bounded by tick count (function calls + loop iterations),
//!   heap size and call-stack depth, and the script size is capped;
//! * `llm_query` does not call anything. A synchronous host call cannot await
//!   the network, so it only *queues* a sub-query and returns a placeholder
//!   string; the runner dispatches the queue between iterations and
//!   substitutes the answers into the final text. A script therefore reacts
//!   to answers one iteration later, never inside the same run;
//! * the sub-query budget (`--max-sub-queries`) is cumulative over all
//!   iterations and is checked before any sub-query of the offending
//!   iteration is dispatched.
//!
//! Tick and heap limits are best-effort (starlark documents them as
//! protection against accidents, not a security boundary against a hostile
//! script), so the planner runs on `spawn_blocking` and callers should still
//! treat scripts from other people as untrusted.

use crate::handler::{MAX_SUBQUERY_CONTEXT_BYTES, MAX_SUBQUERY_PROMPT_BYTES};
use anyhow::{anyhow, bail, Result};
use starlark::any::ProvidesStaticType;
use starlark::environment::{GlobalsBuilder, Module};
use starlark::eval::Evaluator;
use starlark::starlark_module;
use starlark::syntax::{AstModule, Dialect};
use starlark::values::dict::AllocDict;
use starlark::values::list::{AllocList, ListRef};
use starlark::values::Value;
use std::cell::RefCell;

/// Most planner iterations, whatever the caller asks for.
pub const MAX_RLM_ITERATIONS: usize = 5;

/// Planner used when `--deep-research` is set without `--rlm-script`.
/// Iteration 0 asks one sub-query per retrieved section (or breaks the question
/// into two analytical aspects when 0 sections matched). Iteration 1 asks one
/// targeted follow-up over the combined findings and finishes with it. With a
/// single iteration allowed there is no follow-up, so the findings themselves
/// are the result.
pub const DEFAULT_SCRIPT: &str = r#"
if len(sections) == 0:
    if iteration == 0:
        aspects = [
            llm_query("", "Break down the core principles and mechanisms to answer: " + question),
            llm_query("", "Analyze edge cases, constraints, and practical implications for: " + question),
        ]
        result = "\n\n".join(aspects)
    else:
        findings = "\n\n".join([h["answer"] for h in history])
        final_answer = llm_query(
            findings,
            "Synthesize a clear, comprehensive answer to: " + question,
        )
elif iteration == 0:
    answers = [llm_query(s, question) for s in sections]
    result = "\n\n".join(answers)
else:
    findings = "\n\n".join([h["answer"] for h in history])
    final_answer = llm_query(
        findings,
        "Using these findings, give the most specific answer to: " + question,
    )
"#;

/// Resource bounds for one planner run.
#[derive(Debug, Clone)]
pub struct PlannerLimits {
    /// Most `llm_query` calls over *all* iterations of one planning session.
    pub max_sub_queries: usize,
    /// Function calls plus loop iterations.
    pub max_ticks: u64,
    pub max_heap_bytes: usize,
    pub max_callstack: usize,
    pub max_script_bytes: usize,
}

impl Default for PlannerLimits {
    fn default() -> Self {
        Self {
            max_sub_queries: 16,
            max_ticks: 200_000,
            max_heap_bytes: 64 * 1024 * 1024,
            max_callstack: 64,
            max_script_bytes: 16 * 1024,
        }
    }
}

/// One answered sub-query, as the script sees it in `history`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HistoryEntry {
    pub question: String,
    pub chunk: String,
    pub answer: String,
}

/// Data the script can read.
#[derive(Debug, Clone)]
pub struct PlannerInput {
    pub context: String,
    pub question: String,
    pub sections: Vec<String>,
    /// Explicit `[filename#chunk]` citation identifiers aligned 1:1 with `sections`.
    pub section_citations: Vec<String>,
    /// 1-based numeric citation alias map (`[1]`, `[2]`, ...) -> `(source_name, doc_hash, chunk_index)`.
    pub citation_aliases: knowledge_plane::CitationAliasRegistry,
    /// 0-based planner iteration.
    pub iteration: usize,
    /// Sub-queries answered in earlier iterations, oldest first.
    pub history: Vec<HistoryEntry>,
    /// Sub-queries already spent against the cumulative budget.
    pub sub_queries_used: usize,
}

impl PlannerInput {
    /// First-iteration input over `sections`.
    pub fn new(question: impl Into<String>, sections: Vec<String>) -> Self {
        Self {
            context: sections.join("\n\n"),
            question: question.into(),
            sections,
            section_citations: Vec::new(),
            citation_aliases: knowledge_plane::CitationAliasRegistry::default(),
            iteration: 0,
            history: Vec::new(),
            sub_queries_used: 0,
        }
    }

    /// First-iteration input over isolated, pruned `(citation_id, section_text)` pairs.
    ///
    /// `context` stores only a compact citation index manifest (`"[0] [notes.md#0]"`)
    /// so raw unpruned document bodies never leak into `result` or `synthesize`.
    pub fn new_isolated(
        question: impl Into<String>,
        isolated_sections_with_citations: Vec<(String, String)>,
    ) -> Self {
        let mut section_citations = Vec::with_capacity(isolated_sections_with_citations.len());
        let mut sections = Vec::with_capacity(isolated_sections_with_citations.len());
        let mut manifest_lines = Vec::with_capacity(isolated_sections_with_citations.len());
        let mut citation_aliases = knowledge_plane::CitationAliasRegistry::default();
        for (idx, (citation, section)) in isolated_sections_with_citations.into_iter().enumerate() {
            let label = if citation.trim().is_empty() {
                format!("chunk#{idx}")
            } else {
                citation.trim().to_string()
            };
            for part in label.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                citation_aliases.register(part);
            }
            manifest_lines.push(format!("[{idx}] [{label}]"));
            section_citations.push(label);
            sections.push(section);
        }
        Self {
            context: manifest_lines.join("\n"),
            question: question.into(),
            sections,
            section_citations,
            citation_aliases,
            iteration: 0,
            history: Vec::new(),
            sub_queries_used: 0,
        }
    }
}

/// One queued sub-query.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubQuerySpec {
    pub id: usize,
    pub chunk: String,
    pub question: String,
}

/// What one planner iteration decided.
#[derive(Debug, Clone)]
pub struct Plan {
    pub specs: Vec<SubQuerySpec>,
    /// The script's `result`, if it set one.
    pub result: Option<String>,
    /// The script's `final_answer`, if it set one: the planner is done.
    pub final_answer: Option<String>,
    /// Whether the outcome still goes through a synthesis call (script
    /// variable `synthesize`, default true).
    pub synthesize: bool,
    /// Starlark ticks the script consumed.
    pub ticks: u64,
}

fn placeholder(id: usize) -> String {
    format!("<<answer:{id}>>")
}

impl Plan {
    /// `text` with every placeholder replaced by its answer (`answers[id]`).
    /// Missing answers leave their placeholder in place.
    pub fn fill(&self, text: &str, answers: &[String]) -> String {
        let mut out = text.to_string();
        // Highest id first so `<<answer:1>>` never clobbers `<<answer:10>>`.
        for (id, answer) in answers.iter().enumerate().rev() {
            out = out.replace(&placeholder(id), answer);
        }
        out
    }
}

/// Per-run state the `llm_query` host function writes into.
#[derive(Debug, ProvidesStaticType)]
struct PlannerCtx {
    queue: RefCell<Vec<SubQuerySpec>>,
    /// What this iteration may still queue.
    remaining: usize,
    total: usize,
    used: usize,
}

#[starlark_module]
fn planner_functions(builder: &mut GlobalsBuilder) {
    /// Queue a sub-query over `chunk`; returns a placeholder that `result`
    /// may embed and that is replaced by the answer after dispatch.
    fn llm_query(chunk: &str, question: &str, eval: &mut Evaluator) -> anyhow::Result<String> {
        let ctx = eval
            .extra
            .and_then(|e| e.downcast_ref::<PlannerCtx>())
            .ok_or_else(|| anyhow!("planner context missing"))?;
        if chunk.len() > MAX_SUBQUERY_CONTEXT_BYTES {
            bail!(
                "llm_query chunk is {} bytes; the limit is {MAX_SUBQUERY_CONTEXT_BYTES}",
                chunk.len()
            );
        }
        if question.len() > MAX_SUBQUERY_PROMPT_BYTES {
            bail!(
                "llm_query question is {} bytes; the limit is {MAX_SUBQUERY_PROMPT_BYTES}",
                question.len()
            );
        }
        let mut queue = ctx.queue.borrow_mut();
        if queue.len() >= ctx.remaining {
            bail!(
                "sub-query budget of {} exceeded ({} used in earlier iterations); \
                 no sub-query of this iteration was dispatched",
                ctx.total,
                ctx.used
            );
        }
        let id = queue.len();
        queue.push(SubQuerySpec {
            id,
            chunk: chunk.to_string(),
            question: question.to_string(),
        });
        Ok(placeholder(id))
    }
}

/// Run one iteration of `script` over `input` and return what it decided. Pure
/// and synchronous: call it from `spawn_blocking`.
pub fn plan(script: &str, input: &PlannerInput, limits: &PlannerLimits) -> Result<Plan> {
    if script.len() > limits.max_script_bytes {
        bail!(
            "planner script is {} bytes; the limit is {}",
            script.len(),
            limits.max_script_bytes
        );
    }
    let dialect = Dialect {
        enable_load: false,
        enable_top_level_stmt: true,
        ..Dialect::Standard
    };
    let ast = AstModule::parse("rlm_plan.star", script.to_owned(), &dialect)
        .map_err(|e| anyhow!("planner script rejected: {e}"))?;
    let globals = GlobalsBuilder::standard().with(planner_functions).build();
    let ctx = PlannerCtx {
        queue: RefCell::new(Vec::new()),
        remaining: limits
            .max_sub_queries
            .saturating_sub(input.sub_queries_used),
        total: limits.max_sub_queries,
        used: input.sub_queries_used,
    };

    let (result, final_answer, synthesize, ticks) = Module::with_temp_heap(|module| {
        let heap = module.heap();
        module.set("context", heap.alloc(input.context.as_str()));
        module.set("question", heap.alloc(input.question.as_str()));
        module.set("iteration", heap.alloc(input.iteration as i32));
        module.set(
            "history",
            heap.alloc(AllocList(input.history.iter().map(|h| {
                heap.alloc(AllocDict([
                    ("question", h.question.as_str()),
                    ("chunk", h.chunk.as_str()),
                    ("answer", h.answer.as_str()),
                ]))
            }))),
        );
        module.set(
            "sections",
            heap.alloc(
                input
                    .sections
                    .iter()
                    .map(String::as_str)
                    .collect::<Vec<&str>>(),
            ),
        );

        let mut eval = Evaluator::new(&module);
        eval.set_max_tick_count(limits.max_ticks.max(1))?;
        eval.set_max_heap_size(limits.max_heap_bytes.max(1))?;
        eval.set_max_callstack_size(limits.max_callstack.max(1))?;
        eval.extra = Some(&ctx);
        eval.eval_module(ast, &globals)
            .map_err(|e| anyhow!("planner script failed: {e}"))?;
        let ticks = eval.get_total_tick_count();

        let text_of = |name: &str| -> anyhow::Result<Option<String>> {
            let Some(value) = module.get(name) else {
                return Ok(None);
            };
            if let Some(s) = value.unpack_str() {
                Ok(Some(s.to_string()))
            } else if let Some(list) = ListRef::from_value(value) {
                let parts: Option<Vec<&str>> = list.iter().map(Value::unpack_str).collect();
                Ok(Some(
                    parts
                        .ok_or_else(|| anyhow!("`{name}` list must contain only strings"))?
                        .join("\n\n"),
                ))
            } else {
                bail!("`{name}` must be a string or a list of strings");
            }
        };
        let result = text_of("result")?;
        let final_answer = text_of("final_answer")?;
        let synthesize = match module.get("synthesize") {
            None => true,
            Some(v) => v
                .unpack_bool()
                .ok_or_else(|| anyhow!("`synthesize` must be True or False"))?,
        };
        Ok::<_, anyhow::Error>((result, final_answer, synthesize, ticks))
    })?;

    Ok(Plan {
        specs: ctx.queue.into_inner(),
        result,
        final_answer,
        synthesize,
        ticks,
    })
}

#[cfg(test)]
#[path = "rlm_planner_tests.rs"]
mod tests;
