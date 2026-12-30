"""Run several versions of the system on the same tasks and report the difference (issue #22).

::

    uv run safeweb compare configs/comparisons/dev-smoke.yaml
    uv run safeweb compare configs/comparisons/gitlab.yaml --resume       # carry on after a stop
    uv run safeweb compare configs/comparisons/gitlab.yaml --report-only  # rebuild the report
    uv run safeweb compare configs/comparisons/gitlab.yaml --only static  # one version, for now

Each version runs once per seed. What keeps the versions comparable:

- **Same tasks, model and settings.** They are given once, for the whole comparison; the tasks are
  picked once and used for every seed. A variant can only change the condition, the agents, and
  whether it practised first.
- **Nothing is shared.** Every run gets new store files, whatever ``path`` the agents config names.
  Otherwise the second version would start with the first one's skills and rulings.
- **Practice tasks are not test tasks.** An overlap is refused.
- **Seeds are the outer loop,** so a comparison that is stopped early still has every version for
  the seeds it finished.

Files: the runs go to ``<output>/<name>.<variant>/<run_id>/`` in the usual layout, and
``<output>/<name>/`` holds ``comparison.json`` (what ran), ``stores/`` and the report.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
from collections.abc import Collection
from pathlib import Path
from typing import Any, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from safeweb_mas.agents.registry import AgentsConfig, load_object
from safeweb_mas.eval.metrics import Report, RunRef, build_report
from safeweb_mas.llm import LLMConfig
from safeweb_mas.schema import AgentRole, new_id

from .conditions import RunSettings
from .experiment import ExperimentConfig, TaskSelection, _path, execute, resolve

log = logging.getLogger("safeweb_mas.comparison")

NAME = r"^[A-Za-z0-9_-]+$"


class Variant(BaseModel):
    """One version of the system."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=NAME)
    description: str = ""
    condition: dict[str, Any] | str
    agents: str | None = Field(default=None, description="Default: the comparison's agents.")
    options: dict[AgentRole, dict[str, Any]] = Field(
        default_factory=dict, description="Replaces single agent options, by role."
    )
    practice: TaskSelection | None = Field(
        default=None, description="Tasks to learn from before the test, with the same stores."
    )
    learn_during_test: bool = Field(
        default=True,
        description="False: save no skills during the test. With practice, the agent keeps what "
        "that taught it; without, it is a version that does not learn at all.",
    )


class ComparisonConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1"] = "1"
    name: str = Field(pattern=NAME)
    description: str = ""
    seeds: list[int] = Field(default=[0], min_length=1)
    agents: str = "configs/agents/stubs.yaml"
    llm: str = Field(default="fake", description="LLM config file, or 'fake'.")
    tasks: TaskSelection
    settings: RunSettings = Field(default_factory=RunSettings)
    variants: list[Variant] = Field(min_length=1)
    pairs: list[tuple[str, str]] = Field(
        default_factory=list,
        description="[version, compared with]. Default: every version with the first.",
    )
    output: str = "runs"

    @model_validator(mode="after")
    def _names(self) -> Self:
        names = [v.name for v in self.variants]
        if len(set(names)) != len(names):
            raise ValueError("variant names must be unique")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must be unique")
        unknown = sorted({n for pair in self.pairs for n in pair} - set(names))
        if unknown:
            raise ValueError(f"pairs: unknown variant(s) {unknown}")
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> ComparisonConfig:
        return cls.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))

    @property
    def root(self) -> Path:
        return Path(self.output) / self.name

    def compared(self) -> list[tuple[str, str]]:
        return self.pairs or [(v.name, self.variants[0].name) for v in self.variants[1:]]


class Cell(BaseModel):
    """One variant with one seed."""

    variant: str
    seed: int
    status: Literal["complete", "failed"]
    run_dir: str | None = None
    practice_dir: str | None = None
    error: str | None = None


class ComparisonRecord(BaseModel):
    """``comparison.json``: what was asked for and what has run."""

    config: ComparisonConfig
    tasks: list[str]
    practice: dict[str, list[str]] = Field(default_factory=dict)
    cells: list[Cell] = Field(default_factory=list)

    def done(self, variant: str, seed: int) -> bool:
        return any(
            c.variant == variant and c.seed == seed and c.status == "complete" for c in self.cells
        )

    def put(self, cell: Cell) -> None:
        self.cells = [c for c in self.cells if (c.variant, c.seed) != (cell.variant, cell.seed)] + [
            cell
        ]

    def missing(self) -> list[tuple[str, int]]:
        return [
            (v.name, s)
            for s in self.config.seeds
            for v in self.config.variants
            if not self.done(v.name, s)
        ]

    def save(self) -> None:
        path = self.config.root / "comparison.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, root: Path) -> ComparisonRecord:
        return cls.model_validate_json((root / "comparison.json").read_text(encoding="utf-8"))


def _agents(cfg: ComparisonConfig, variant: Variant) -> AgentsConfig:
    agents = AgentsConfig.from_yaml(_path(variant.agents or cfg.agents))
    options = {
        role: {**agents.options.get(role, {}), **variant.options.get(role, {})}
        for role in {*agents.options, *variant.options}
    }
    return agents.model_copy(update={"options": options})


def _own_stores(agents: AgentsConfig, folder: Path) -> AgentsConfig:
    """``agents`` with every store that can be saved pointed at a new file in ``folder``."""
    options = {k: dict(v) for k, v in agents.store_options.items()}
    for name, dotted in agents.stores.items():
        if "path" in inspect.signature(load_object(dotted)).parameters:
            suffix = Path(str(options.get(name, {}).get("path") or "store.dat")).suffix
            options[name] = {**options.get(name, {}), "path": str(folder / f"{name}{suffix}")}
    return agents.model_copy(update={"store_options": options})


def _frozen(agents: AgentsConfig) -> AgentsConfig:
    """``agents`` with a Skill Filter and Save that saves nothing."""
    return agents.model_copy(
        update={
            "agents": {**agents.agents, AgentRole.FILTER: "safeweb_mas.skills.routes:RouteSFS"},
            "options": {**agents.options, AgentRole.FILTER: {"learn": False}},
        }
    )


def _llm(cfg: ComparisonConfig, seed: int) -> LLMConfig | Literal["fake"]:
    """The model configuration with this run's seed. The seed in the file would win otherwise, and
    every repeat would be the same run."""
    if cfg.llm == "fake":
        return "fake"
    llm = LLMConfig.from_yaml(_path(cfg.llm))
    return llm.model_copy(update={"default": llm.default.model_copy(update={"seed": seed})})


def _experiment(
    cfg: ComparisonConfig, variant: Variant, seed: int, ids: list[str], agents: AgentsConfig
) -> ExperimentConfig:
    return ExperimentConfig(
        name=f"{cfg.name}.{variant.name}",
        description=variant.description,
        seed=seed,
        agents=agents,
        condition=variant.condition,
        llm=_llm(cfg, seed),
        tasks=TaskSelection(ids=ids),
        settings=cfg.settings,
        output=cfg.output,
    )


def _select(cfg: ComparisonConfig, variant: Variant, tasks: TaskSelection) -> list[str]:
    """The task ids ``tasks`` stands for. Shuffled with the first seed, whatever the run's seed."""
    probe = _experiment(cfg, variant, cfg.seeds[0], [], _agents(cfg, variant))
    ids = resolve(probe.model_copy(update={"tasks": tasks})).tasks.ids
    if not ids:
        raise ValueError(f"no tasks selected by {tasks.model_dump(exclude_none=True)}")
    return ids


def plan(cfg: ComparisonConfig) -> ComparisonRecord:
    """Fix the tasks and check every variant, so a mistake shows before hours of running."""
    tasks = _select(cfg, cfg.variants[0], cfg.tasks)
    practice: dict[str, list[str]] = {}
    for v in cfg.variants:
        agents = _agents(cfg, v)
        resolve(_experiment(cfg, v, cfg.seeds[0], tasks, agents))  # fails on a bad reference
        if v.practice is None:
            continue
        practice[v.name] = _select(cfg, v, v.practice)
        if shared := sorted(set(practice[v.name]) & set(tasks)):
            raise ValueError(f"{v.name} would practise on test tasks: {shared[:5]}")
        if "path" not in _own_stores(agents, Path("x")).store_options.get("skills", {}):
            raise ValueError(f"{v.name} practises, but its skill store cannot be saved")
    return ComparisonRecord(config=cfg, tasks=tasks, practice=practice)


async def _run_cell(record: ComparisonRecord, variant: Variant, seed: int) -> Cell:
    cfg = record.config
    # A new folder per attempt: a failed one may have left half-filled stores behind.
    stores = cfg.root / "stores" / f"{variant.name}-seed{seed}-{str(new_id())[:8]}"
    stores.mkdir(parents=True)
    agents = _own_stores(_agents(cfg, variant), stores)
    cell = Cell(variant=variant.name, seed=seed, status="failed")
    try:
        if variant.practice is not None:
            exp = _experiment(cfg, variant, seed, record.practice[variant.name], agents)
            out = await execute(exp.model_copy(update={"name": f"{exp.name}.practice"}))
            cell.practice_dir = str(out.run_dir)
        test = agents if variant.learn_during_test else _frozen(agents)
        out = await execute(_experiment(cfg, variant, seed, record.tasks, test))
        cell.run_dir, cell.status = str(out.run_dir), "complete"
    except Exception as exc:  # noqa: BLE001 - reported; the other versions still run
        log.exception("%s seed %d failed", variant.name, seed)
        cell.error = f"{type(exc).__name__}: {exc}"
    return cell


def compare(
    cfg: ComparisonConfig, *, resume: bool = False, only: Collection[str] = (), say=print
) -> ComparisonRecord:
    """Run what has not run yet; with ``only``, just these versions, and the rest later with
    ``resume``. Returns the record, which is also saved after every cell."""
    if unknown := sorted(set(only) - {v.name for v in cfg.variants}):
        raise ValueError(f"unknown variant(s) {unknown}")
    if (cfg.root / "comparison.json").exists():
        if not resume:
            raise FileExistsError(
                f"{cfg.root} already holds a comparison. Use --resume to finish it, "
                "--report-only to rebuild its report, or change name/output for a new one."
            )
        record = ComparisonRecord.load(cfg.root)
        if record.config != cfg:
            raise ValueError(f"the configuration changed since {cfg.root} was started")
    else:
        record = plan(cfg)
        record.save()
    variants = {v.name: v for v in cfg.variants}
    todo = [(name, seed) for name, seed in record.missing() if not only or name in only]
    for i, (name, seed) in enumerate(todo, 1):
        say(f"[{i}/{len(todo)}] {name}, seed {seed}: {len(record.tasks)} tasks")
        cell = asyncio.run(_run_cell(record, variants[name], seed))
        record.put(cell)
        record.save()
        if cell.error:
            say(f"    failed: {cell.error}")
    return record


def report_of(record: ComparisonRecord) -> Report:
    order = [v.name for v in record.config.variants]
    refs = [
        RunRef(c.variant, c.seed, Path(c.run_dir))
        for c in sorted(record.cells, key=lambda c: (order.index(c.variant), c.seed))
        if c.status == "complete" and c.run_dir
    ]
    if not refs:
        raise ValueError("no version finished, so there is nothing to report")
    ran = {r.variant for r in refs}
    return build_report(
        refs,
        variants=[n for n in order if n in ran],
        pairs=[p for p in record.config.compared() if set(p) <= ran],
    )


def notes_of(record: ComparisonRecord) -> list[str]:
    """What a reader must know about how the comparison ran."""
    notes = [f"Not run: {name}, seed {seed}." for name, seed in record.missing()]
    versions = set()
    for c in record.cells:
        if c.status == "complete" and c.run_dir:
            raw = json.loads((Path(c.run_dir) / "manifest.json").read_text(encoding="utf-8"))
            p = raw["provenance"]
            versions.add((p.get("git_sha"), p.get("git_dirty")))
    if len({sha for sha, _ in versions}) > 1:
        notes.append("The runs were made with different versions of the code.")
    if any(dirty for _, dirty in versions):
        notes.append("Some runs were made with uncommitted changes to the code.")
    if record.config.llm == "fake":
        notes.append("Scripted agents, no language model: this checks the harness, not the system.")
    return notes
