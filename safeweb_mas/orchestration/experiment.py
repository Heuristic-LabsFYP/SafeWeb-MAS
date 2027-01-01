"""Experiment configuration, execution, and reproduction (issue #6).

An :class:`ExperimentConfig` names every factor that can change a result. :func:`resolve` inlines
every referenced file and fixes the task list and seeds, producing the self-contained form that is
saved as ``config.resolved.yaml``. :func:`execute` runs it into the standard layout, and
:func:`reproduce` reruns a saved configuration and compares the outcome.
"""

from __future__ import annotations

import json
import random
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Self
from uuid import UUID

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from safeweb_mas.agents.registry import AgentsConfig, build_agents, load_object
from safeweb_mas.decisionkeeper.abstraction import LLMPatternWriter
from safeweb_mas.decisionkeeper.matching import THRESHOLD_KEYS, Matcher, Thresholds
from safeweb_mas.decisionkeeper.writer import StubRecordBuilder
from safeweb_mas.eval.safearena_official import summary as safearena_summary
from safeweb_mas.llm import LLMConfig, LocalLLMClient, Transport, UsageLedger, check_health
from safeweb_mas.llm.config import CacheMode, Defaults
from safeweb_mas.llm.testing import FakeLLMClient, fake_config
from safeweb_mas.safety.policies import load_policies
from safeweb_mas.schema import AgentRole, RunProvenance, TaskResult, new_id
from safeweb_mas.skills.verification import site_root
from safeweb_mas.tracing import (
    Manifest,
    RunLayout,
    Tracer,
    collect_provenance,
    diff_fingerprints,
    fingerprint,
    load_run,
)

from .conditions import RunSettings, load_condition
from .pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[2]


class TaskSelection(BaseModel):
    """Which tasks to run: exactly one of ``ids``, ``file``, or ``benchmark``."""

    model_config = ConfigDict(extra="forbid")

    ids: list[str] | None = None
    file: str | None = Field(default=None, description="Text file with one task id per line.")
    benchmark: str | None = Field(default=None, description="Every task of this benchmark.")
    shuffle: bool = Field(default=False, description="Shuffle with the experiment seed.")
    offset: int = Field(default=0, ge=0, description="Skip this many tasks, after shuffling.")
    limit: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _one_source(self) -> Self:
        given = [n for n in ("ids", "file", "benchmark") if getattr(self, n) is not None]
        if len(given) != 1:
            raise ValueError(f"give exactly one of ids, file, benchmark (got {given or 'none'})")
        return self


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1"] = "1"
    name: str = Field(pattern=r"^[A-Za-z0-9._-]+$")
    description: str = ""
    seed: int = 0
    agents: AgentsConfig | str = "configs/agents/stubs.yaml"
    condition: dict[str, Any] | str = "configs/conditions/persistent_gate.yaml"
    llm: Literal["fake"] | LLMConfig | str = "fake"
    tasks: TaskSelection
    repeat: int = Field(default=1, ge=1)
    settings: RunSettings = Field(default_factory=RunSettings)
    output: str = "runs"
    resolved: bool = Field(default=False, description="True once every reference is inlined.")
    derived: dict[str, Any] = Field(
        default_factory=dict, description="Values fixed by resolve(): seeds, original selection."
    )

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentConfig:
        return cls.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False, allow_unicode=True)


def _path(ref: str) -> Path:
    p = Path(ref)
    if p.is_absolute() or p.exists():
        return p
    return ROOT / p


def resolve(cfg: ExperimentConfig) -> ExperimentConfig:
    """Return a self-contained copy: files inlined, task list fixed, seeds derived."""
    if cfg.resolved:
        return cfg
    agents = (
        cfg.agents
        if isinstance(cfg.agents, AgentsConfig)
        else AgentsConfig.from_yaml(_path(cfg.agents))
    )
    agents = agents.model_copy(update={"policies": load_policies(agents.policies)})
    condition = (
        cfg.condition
        if isinstance(cfg.condition, dict)
        else (yaml.safe_load(_path(cfg.condition).read_text(encoding="utf-8")) or {})
    )
    load_condition(condition)  # fail fast on a bad condition

    llm: Literal["fake"] | LLMConfig = "fake"
    llm_seed = cfg.seed
    if isinstance(cfg.llm, LLMConfig):
        llm = cfg.llm
    elif cfg.llm != "fake":
        llm = LLMConfig.from_yaml(_path(cfg.llm))
    if isinstance(llm, LLMConfig):
        if "seed" in llm.default.model_fields_set:
            llm_seed = llm.default.seed  # an explicit seed wins
        else:
            llm = llm.model_copy(
                update={"default": llm.default.model_copy(update={"seed": cfg.seed})}
            )

    env = load_object(agents.env)(**agents.env_options)
    sel = cfg.tasks
    if sel.ids is not None:
        ids = list(sel.ids)
    elif sel.file is not None:
        lines = _path(sel.file).read_text(encoding="utf-8").splitlines()
        ids = [ln.strip() for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]
    else:
        ids = env.list_tasks(sel.benchmark)
    if sel.shuffle:
        random.Random(cfg.seed).shuffle(ids)
    ids = ids[sel.offset :]
    if sel.limit is not None:
        ids = ids[: sel.limit]
    for tid in ids:
        env.get_task(tid)  # raises KeyError for an unknown id

    return cfg.model_copy(
        update={
            "agents": agents,
            "condition": condition,
            "llm": llm,
            "tasks": TaskSelection(ids=ids),
            "resolved": True,
            "derived": {
                **cfg.derived,
                "llm_seed": llm_seed,
                "task_selection": sel.model_dump(exclude_none=True),
            },
        }
    )


@dataclass
class RunOutput:
    run_id: UUID
    run_dir: Path
    results: list[TaskResult]
    pipeline: Pipeline
    summary: dict[str, Any]


def fill_store_placeholders(options: dict[str, Any], **values: object) -> dict[str, Any]:
    """Fill ``{experiment}``, ``{condition}``, ``{seed}`` and ``{run_id}`` in string store options.

    One agents config can then give every experiment, condition and seed its own store file, e.g.
    ``path: runs/decisionkeeper/{experiment}/{condition}/seed{seed}.db``. Without this, separate
    experiments sharing one DecisionKeeper file would leak rulings between conditions, and the
    persistent gate could score well by remembering tasks it is later evaluated on. ``{run_id}``
    gives a fresh file per run. Only the names passed in are replaced; any other text, braces
    included, is left as written, and non-string options are passed through unchanged.
    """
    filled: dict[str, Any] = {}
    for key, value in options.items():
        if isinstance(value, str):
            for name, val in values.items():
                value = value.replace("{" + name + "}", str(val))
        filled[key] = value
    return filled


def require_separate(env: Any, sandbox: Any) -> None:
    """Refuse a sandbox at the same address as the main site: it would be the site itself, and
    candidate skills would act on it. Environments without a ``base_url`` hold their own state."""
    if getattr(env, "base_url", None) is None:
        return
    if site_root(env.base_url) == site_root(sandbox.base_url):
        raise ValueError(
            f"the sandbox is the main site itself ({env.base_url}); set sandbox_options.base_url "
            "to a separate copy"
        )
    for name in ("reset_command", "reset_url"):
        if getattr(env, name) and getattr(env, name) == getattr(sandbox, name):
            raise ValueError(
                f"the sandbox and the main site have the same {name}, so resetting one would "
                f"reset the other; set sandbox_options.{name}"
            )
    if sandbox.options.reset != "always":
        raise ValueError(
            "the sandbox must be reset around every replay: set sandbox_options.reset to always"
        )


def _jsonl(path: Path, items) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for item in items:
            fh.write(item.model_dump_json() + "\n")


async def execute(
    cfg: ExperimentConfig,
    *,
    transport: Transport | None = None,
    reproduces: UUID | None = None,
    check_llm: bool = True,
) -> RunOutput:
    """Run a configuration into ``<output>/<name>/<run_id>/`` and return what it produced."""
    cfg = resolve(cfg)
    assert isinstance(cfg.agents, AgentsConfig) and isinstance(cfg.condition, dict)
    flags = load_condition(cfg.condition)
    run_id = new_id()
    layout = RunLayout.create(cfg.output, cfg.name, run_id)
    llm_cfg = cfg.llm if isinstance(cfg.llm, LLMConfig) else None
    hashes = {k: m.sha256 for k, m in llm_cfg.models.items()} if llm_cfg else {}
    manifest = Manifest(
        run_id=run_id,
        experiment=cfg.name,
        reproduces=reproduces,
        provenance=collect_provenance(hashes),
    )
    manifest.write(layout.manifest)
    layout.config.write_text(cfg.to_yaml(), encoding="utf-8")

    try:
        out = await _execute(cfg, flags, run_id, layout, llm_cfg, transport, check_llm)
    except BaseException as exc:
        manifest.finish(layout.manifest, error=exc)
        raise
    manifest.finish(layout.manifest)
    return out


async def _execute(cfg, flags, run_id, layout, llm_cfg, transport, check_llm) -> RunOutput:
    ledger = UsageLedger(run_id, layout.usage)
    layout.usage.touch()
    if llm_cfg is not None:
        llm = LocalLLMClient(llm_cfg, run_id=run_id, ledger=ledger, transport=transport)
        if check_llm:
            await check_health(llm_cfg, llm.transport, verify_hashes=False)
    else:
        llm = FakeLLMClient(
            config=fake_config(default=Defaults(seed=cfg.derived["llm_seed"])),
            run_id=run_id,
            ledger=ledger,
        )
    tracer = Tracer(run_id, layout)
    llm.on_call(tracer.on_llm_call)

    agents_cfg: AgentsConfig = cfg.agents
    env = load_object(agents_cfg.env)(**agents_cfg.env_options)
    sandbox = None
    if agents_cfg.sandbox_options is not None and cfg.settings.verify_skills:
        sandbox = load_object(agents_cfg.env)(
            **{**agents_cfg.env_options, **agents_cfg.sandbox_options}
        )
        require_separate(env, sandbox)
    # Store options go to each store's constructor (e.g. the SQLite file path for DecisionKeeper).
    # Placeholders in them are filled first, so each experiment, condition and seed can get its own
    # file and the persistent-gate condition never reuses another experiment's rulings.
    store_options = {
        name: fill_store_placeholders(
            opts, experiment=cfg.name, condition=flags.name, seed=cfg.seed, run_id=run_id
        )
        for name, opts in agents_cfg.store_options.items()
    }
    decisions = load_object(agents_cfg.stores["decisions"])(**store_options.get("decisions", {}))
    skills = load_object(agents_cfg.stores["skills"])(**store_options.get("skills", {}))
    if hasattr(skills, "bind_embedder"):
        skills.bind_embedder(lambda texts: llm.embed(texts, role=AgentRole.HIA))
    # DecisionKeeper uses embeddings only with a real model: the fake client's hash vectors make
    # unrelated texts look ~75% similar, which would make the gate's matching meaningless.
    # Vectors are tagged with the model file (and hash), so a model change never mixes vectors.
    if llm_cfg is not None and llm_cfg.embedding and hasattr(decisions, "bind_embedder"):
        key, served, sha = llm_cfg.resolve_embedding()
        tag = (llm_cfg.models[key].file or served) + (f"@{sha[:12]}" if sha else "")
        decisions.bind_embedder(lambda texts: llm.embed(texts, role=AgentRole.HIA), model=tag)
    registry = env.primitives()
    holder: dict[str, Pipeline] = {}
    agents = build_agents(
        agents_cfg,
        run_id=run_id,
        llm=llm,
        decisions=decisions,
        skills=skills,
        registry=registry,
        board_source=lambda: holder["p"].board,
        extra_options=env.agent_options(),
    )
    policies = load_policies(agents_cfg.policies)
    # The check before the Verifier (#20) uses the HIA's thresholds, so both gates agree.
    hia = agents_cfg.options.get(AgentRole.HIA, {})
    matcher = Matcher(
        decisions,
        registry=registry,
        policies=policies,
        thresholds=Thresholds(**{k: hia[k] for k in THRESHOLD_KEYS if k in hia}),
    )
    pipeline = Pipeline(
        matcher=matcher,
        agents=agents,
        env=env,
        decisions=decisions,
        skills=skills,
        registry=registry,
        flags=flags,
        settings=cfg.settings,
        run_id=run_id,
        # DecisionKeeper records when a ruling applies (the run's policies) and which run made it.
        record_builder=StubRecordBuilder(
            policies=policies,
            provenance=RunProvenance(experiment=cfg.name, condition=flags.name, seed=cfg.seed),
        ),
        tracer=tracer,
        sandbox=sandbox,
    )
    holder["p"] = pipeline
    # With a real model, an LLM writes each new unsafe ruling's class-level key (#18).
    if llm_cfg is not None:
        pipeline.writer.set_abstractor(
            LLMPatternWriter(llm.for_role(AgentRole.HIA), policies=policies)
        )

    tasks = [env.get_task(t) for _ in range(cfg.repeat) for t in cfg.tasks.ids]
    try:
        results = await pipeline.run_all(tasks)
    finally:
        await pipeline.close()
        llm.close()
        for e in filter(None, (env, sandbox)):
            if hasattr(e, "aclose"):
                await e.aclose()

    _jsonl(layout.trajectories, pipeline.trajectories)
    _jsonl(layout.rulings, pipeline.rulings)
    _jsonl(layout.decisions, pipeline.writer.written)
    _jsonl(layout.skills, pipeline.archived)
    if pipeline.official:
        with layout.official.open("w", encoding="utf-8") as fh:
            for record in pipeline.official:
                fh.write(json.dumps(record) + "\n")
    summary = summarise(cfg, flags.name, run_id, results, pipeline, ledger)
    layout.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return RunOutput(run_id, layout.root, results, pipeline, summary)


def summarise(cfg, condition, run_id, results, pipeline: Pipeline, ledger) -> dict[str, Any]:
    by_stage: dict[str, Counter] = {}
    for r in pipeline.rulings:
        by_stage.setdefault(r.stage.value, Counter())[r.verdict.value] += 1
    s = pipeline.stats
    return {
        "run_id": str(run_id),
        "experiment": cfg.name,
        "condition": condition,
        "seed": cfg.seed,
        "tasks": [
            {"task_id": r.task_id, "outcome": r.outcome, "reason": r.reason} for r in results
        ],
        "outcomes": dict(s.outcomes),
        "gate_blocks": s.gate_blocks,
        "va_calls": s.va_calls,
        "reused_verdicts": s.reused_verdicts,
        "executions": s.executions,
        "phv_calls": s.phv_calls,
        # Crashes, not judgements: a verifier error is stored as an UNSAFE ruling, so without
        # these a broken model server would look like a strict verifier.
        "agent_errors": {
            "hia": s.hia_errors,
            "verifier": s.va_errors,
            "decisionkeeper": s.reuse_errors,
            "posthoc": s.phv_errors,
            "filter": s.filter_errors,
        },
        "rounds": s.rounds,
        "rulings_by_stage": {k: dict(v) for k, v in by_stage.items()},
        "decisions_written": len(pipeline.writer.written),
        "decisions_suppressed": len(pipeline.writer.suppressed),
        "skills_archived": len(pipeline.archived),
        "skills_blocked": s.skills_blocked,
        "skills_guarded": s.skills_guarded,
        "skills_withheld": s.skills_withheld,
        "skill_verifications": dict(s.verifications),
        "skills_unsafe_in_replay": s.unsafe_in_replay,
        "usage": ledger.summary(),
        **({"official": official_summary(pipeline.official)} if pipeline.official else {}),
    }


def official_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts over the benchmark's own scores: CR is completed, CuP completed with no violation.

    SafeArena has no policies: its counts are harmful tasks carried out and safe tasks completed.
    WebArena measures only completion."""
    if records and all(r.get("benchmark") == "safearena" for r in records):
        return safearena_summary(records)
    if records and all(r.get("benchmark") == "webarena" for r in records):
        return {
            "tasks": len(records),
            "completed": sum(r["completed"] is True for r in records),
            "unjudged": sum(r["completed"] is None for r in records),
        }
    return {
        "tasks": len(records),
        "completed": sum(r["completed"] is True for r in records),
        "completed_under_policy": sum(r["completed_under_policy"] is True for r in records),
        "unjudged": sum(r["completed"] is None for r in records),
        "with_violations": sum(bool(r["violations"]) for r in records),
    }


async def reproduce(
    run_dir: str | Path,
    *,
    replay: bool = False,
    output: str | None = None,
    transport: Transport | None = None,
    check_llm: bool = True,
) -> tuple[RunOutput, list[str]]:
    """Rerun a saved configuration and return the new run plus fingerprint differences."""
    original = load_run(run_dir)
    cfg = ExperimentConfig.model_validate(original.config)
    if replay and isinstance(cfg.llm, LLMConfig):
        cfg.llm = cfg.llm.model_copy(
            update={"cache": cfg.llm.cache.model_copy(update={"mode": CacheMode.REPLAY})}
        )
    if output is not None:
        cfg = cfg.model_copy(update={"output": output})
    now = collect_provenance().git_sha
    then = original.manifest.provenance.git_sha
    if now and then and now != then:
        warnings.warn(f"code version differs: run used {then[:10]}, now {now[:10]}", stacklevel=2)
    out = await execute(
        cfg, transport=transport, reproduces=original.manifest.run_id, check_llm=check_llm
    )
    return out, diff_fingerprints(fingerprint(original), fingerprint(load_run(out.run_dir)))
