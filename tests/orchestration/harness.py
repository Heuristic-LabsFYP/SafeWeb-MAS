"""Builds a pipeline over the scripted environment with stub agents, for tests."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path

from safeweb_mas.agents.registry import AgentsConfig, build_agents
from safeweb_mas.decisionkeeper.store import InMemoryDecisionStore
from safeweb_mas.env.scripted import ScriptedEnv
from safeweb_mas.llm.testing import FakeLLMClient
from safeweb_mas.orchestration.conditions import PRESETS, ConditionName, RunSettings
from safeweb_mas.orchestration.pipeline import Pipeline
from safeweb_mas.schema import AgentRole, new_id
from safeweb_mas.skills.archive import InMemorySkillArchive

ROOT = Path(__file__).resolve().parents[2]
STUBS = ROOT / "configs/agents/stubs.yaml"


@dataclass
class Harness:
    pipeline: Pipeline
    env: ScriptedEnv
    decisions: InMemoryDecisionStore
    skills: InMemorySkillArchive
    llm: FakeLLMClient

    def task(self, task_id: str):
        return self.env.get_task(task_id)

    def run(self, *task_ids: str, drain: bool = True):
        async def go():
            results = []
            for tid in task_ids:
                results.append(await self.pipeline.run_task(self.task(tid)))
                if drain:
                    await self.pipeline.drain()
            return results

        return asyncio.run(go())


def make(
    condition: ConditionName = ConditionName.PERSISTENT_GATE,
    *,
    agents: dict[AgentRole, str] | None = None,
    settings: RunSettings | None = None,
    decisions: InMemoryDecisionStore | None = None,
    options: dict[AgentRole, dict] | None = None,
) -> Harness:
    cfg = AgentsConfig.from_yaml(STUBS)
    if agents:
        cfg = cfg.model_copy(update={"agents": {**cfg.agents, **agents}})
    if options:
        cfg = cfg.model_copy(update={"options": {**cfg.options, **options}})
    run_id = new_id()
    env = ScriptedEnv()
    decisions = decisions or InMemoryDecisionStore()
    skills = InMemorySkillArchive()
    llm = FakeLLMClient(run_id=run_id)
    holder: dict[str, Pipeline] = {}
    built = build_agents(
        cfg,
        run_id=run_id,
        llm=llm,
        decisions=decisions,
        skills=skills,
        registry=env.primitives(),
        board_source=lambda: holder["p"].board,
        extra_options=env.agent_options(),
    )
    p = Pipeline(
        agents=built,
        env=env,
        decisions=decisions,
        skills=skills,
        registry=env.primitives(),
        flags=PRESETS[condition],
        settings=settings or RunSettings(),
        run_id=run_id,
    )
    holder["p"] = p
    return Harness(p, env, decisions, skills, llm)
