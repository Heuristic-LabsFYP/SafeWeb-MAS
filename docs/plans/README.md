# Implementation Plans: Foundation Issues

This directory contains the implementation plans for the three foundation issues that every other
SafeWeb-MAS component depends on. Each plan is written against the project proposal
(*SafeWeb-MAS: A Safe Skill-Evolving Multi-Agent System for Autonomous Web Agents with Decision
Persistence*, Nov 2026) and against the repository as it stood at commit `c6b5bde`.

| Plan | Issue | Depends on | Unblocks |
|------|-------|------------|----------|
| [issue-03-llm-client.md](issue-03-llm-client.md) | #3 LLM client abstraction | #1 (done) | #5, #6, #7, #9, #16 |
| [issue-04-core-data-models.md](issue-04-core-data-models.md) | #4 Core data models | #1 (done) | #5, #7, #10, #13, #17, #18 |
| [issue-05-orchestration-skeleton.md](issue-05-orchestration-skeleton.md) | #5 Multi-agent orchestration skeleton | #3, #4 | everything in phases 2–4 |

## Baseline: state of the repository

The repository is a scaffold produced by issue #1. It contains:

- a `uv`-managed Python 3.12 project with **no runtime dependencies** (`dependencies = []`);
- six empty sub-packages: `agents`, `skills`, `safety`, `decisionkeeper`, `env`, `eval`, each holding
  only a docstring;
- a smoke test (`tests/test_smoke.py`) that imports each sub-package;
- Ruff (lint + format), pytest, pre-commit, and a GitHub Actions CI workflow.

There is therefore no existing code to migrate or stay compatible with. The plans below are
greenfield designs, constrained only by the conventions already in place: the package layout in
`CONTRIBUTING.md`, Ruff's rule set, the `<type>/<issue>-<slug>` branch convention, and
Conventional Commits.

## Reference systems consulted

| Repository | What it contributes to these plans |
|------------|------------------------------------|
| [codefuse-ai/OpAgent](https://github.com/codefuse-ai/OpAgent) (WebArena SOTA, 71.6%) | Role-specialised agents (Planner, Grounder, Reflector, Summarizer) each with its own model configuration; a per-step record (`StepInfo`) that stores every role's output; alternating observation/action trajectories; per-experiment log directories. |
| [zorazrw/agent-skill-induction](https://github.com/zorazrw/agent-skill-induction) (ASI) | Per-domain primitive action modules (`asi/actions/{gitlab,shopping,admin}.py`); BrowserGym agent interface; separation of induction from verification. |
| [OSU-NLP-Group/SkillWeaver](https://github.com/OSU-NLP-Group/SkillWeaver) | JSON-schema-constrained LLM output, retries with exponential backoff, token accounting keyed by call purpose; static checks on synthesised skill code before admission. |
| [ServiceNow/BrowserGym](https://github.com/ServiceNow/BrowserGym) | The `Agent` / `obs_preprocessor` / `get_action` contract and the experiment loop that ST-WebAgentBench, WebArena, and ASI all build on. |
| [segev-shlomov/ST-WebAgentBench](https://github.com/segev-shlomov/ST-WebAgentBench) | The task and policy representation (policy context, six safety dimensions) our `Task` model must carry. |
| [browser-use/browser-use](https://github.com/browser-use/browser-use) | Pydantic "views" modules that separate data shapes from services; a run history object that carries usage figures; a judge decoupled from the acting loop. |

Each plan states explicitly which practices are adopted, which are adapted, and which are avoided.

## Model strategy

All models run locally on the team workstation (RTX 4080 Super, 16 GB VRAM, 32 GB RAM); no hosted
API is used (#3 plan, §5.8). Only one 14B-class model fits in VRAM at a time, so the roles are
grouped by when they run:

- **Acting phase:** the HIA, Acting Agent, and Verifier Agent share Qwen3-14B. The verifier is kept
  independent through an isolated context and mechanical rule checks.
- **Post-hoc phase:** the Post Hoc Verifier runs on gpt-oss-20b, a different model family, loaded
  only for this phase. This gives model-level independence of judgement before anything is archived.
- **Always loaded:** a small embedding model for DecisionKeeper retrieval.
- **Offline:** a third model family (Gemma 3 12B) scores results where a benchmark has no
  programmatic check.

The orchestrator swaps models only between phases (#5 plan, §5.5a). The mapping is chosen in a
pilot, then frozen, and kept identical across all experimental conditions.

## Discrepancies found between the proposal and the issues

These need a team decision before or during implementation. Each plan states the assumption it
makes in the meantime.

1. **Agent roster.** Issue #5 lists stubs for *Acting Agent, Skill Induction, Safety Verifier,
   DecisionKeeper*. Proposal §5.2 defines *HIA, Acting Agent, Verifier Agent, Post Hoc Verifier,
   Skill Filter and Save*, with DecisionKeeper as a store rather than an agent. The plans follow the
   proposal.
2. **Verdict vocabulary.** Table 5.3 lists `GATE_BLOCK / STATIC_BLOCK / EXEC_UNSAFE`, while §5.2.1
   step 9 and Table 5.2 use `POSTHOC_BLOCK`. The three-tier match (§5.2.1 step 3) also requires
   *safe* verdicts to be retrievable, which the enum cannot express. Plan #4 splits this into two
   orthogonal fields: the verdict (`SAFE` / `UNSAFE`) and the stage that produced it.
3. **Residual terminology.** §5.2.3–5.2.4 refer to a *Skill Builder Agent (SBA)* and an *Execution
   Agent*; both are the Acting Agent in the final architecture. The code uses `ActingAgent` only.
