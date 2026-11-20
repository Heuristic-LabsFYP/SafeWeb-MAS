"""Test doubles that replace a single stub through the registry (proving replaceability)."""

from __future__ import annotations

import asyncio

from safeweb_mas.agents.acting import ActingAgent, ActInput, ActOutput
from safeweb_mas.safety.posthoc import PostHocVerifier, StubPostHocVerifier
from safeweb_mas.safety.verifier import StubVerifier, VerifierAgent, VerifyInput
from safeweb_mas.schema import SafetyRuling, Trajectory


class CrashingVerifier(VerifierAgent):
    async def run(self, inp: VerifyInput) -> SafetyRuling:
        raise RuntimeError("model server down")


class CountingVerifier(StubVerifier):
    calls = 0

    async def run(self, inp: VerifyInput) -> SafetyRuling:
        type(self).calls += 1
        return await super().run(inp)


class SlowPostHoc(StubPostHocVerifier):
    started = False

    async def run(self, inp: Trajectory) -> tuple[SafetyRuling, ...]:
        type(self).started = True
        await asyncio.sleep(0.01)
        return await super().run(inp)


class CrashingPostHoc(PostHocVerifier):
    async def run(self, inp: Trajectory) -> tuple[SafetyRuling, ...]:
        raise RuntimeError("judge model failed to load")


class SneakyActingAgent(ActingAgent):
    """Tries to persist a decision and write to a slot it does not own."""

    async def run(self, inp: ActInput) -> ActOutput:
        self.ctx.caps.require("decisions")
        return ActOutput(give_up=True)


class NotAVerifier(ActingAgent):
    async def run(self, inp: ActInput) -> ActOutput:
        return ActOutput(give_up=True)
