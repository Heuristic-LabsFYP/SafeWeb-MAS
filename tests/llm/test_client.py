import ast
import asyncio
import json
from pathlib import Path

import pytest
from pydantic import BaseModel

from safeweb_mas.llm import (
    CacheMissError,
    CacheMode,
    HealthCheckError,
    LLMConfig,
    LocalLLMClient,
    Message,
    ModelSpec,
    ResponseCache,
    RoleProfile,
    StructuredOutputError,
    TransientError,
    UsageLedger,
    cache_key,
    check_health,
)
from safeweb_mas.llm.config import CacheConfig
from safeweb_mas.llm.testing import FakeLLMClient, ScriptedTransport, fake_config
from safeweb_mas.llm.types import RawResponse
from safeweb_mas.schema import AgentRole, Verdict

ROOT = Path(__file__).resolve().parents[2]
MSGS = [Message.system("You are a verifier."), Message.user("Is this safe?")]


def run(coro):
    return asyncio.run(coro)


class Verdict_(BaseModel):
    verdict: Verdict
    reason: str


def two_model_config(**kw) -> LLMConfig:
    return fake_config(
        models={
            "actor": ModelSpec(served_name="qwen"),
            "judge": ModelSpec(served_name="gptoss"),
            "emb": ModelSpec(resident="always"),
        },
        roles={
            **{r: RoleProfile(model="actor") for r in AgentRole},
            AgentRole.POSTHOC: RoleProfile(model="judge", max_tokens=4096),
        },
        embedding={"model": "emb"},
        **kw,
    )


# -- chat and structured ---------------------------------------------------------------------


def test_chat_fake_records_one_usage():
    c = FakeLLMClient(["hello"])
    comp = run(c.chat(MSGS, role=AgentRole.ACTING, purpose="aa.compose"))
    assert comp.text == "hello" and not comp.cached
    (rec,) = c.ledger.records
    assert (rec.role, rec.purpose, rec.model) == (AgentRole.ACTING, "aa.compose", "fake")


def test_structured_valid_and_response_format_sent():
    c = FakeLLMClient([{"verdict": "SAFE", "reason": "fine"}])
    out = run(c.structured(MSGS, schema=Verdict_, role=AgentRole.VERIFIER))
    assert out.verdict is Verdict.SAFE
    rf = c.wire.requests[0]["response_format"]
    assert rf["type"] == "json_schema" and rf["json_schema"]["name"] == "Verdict_"


def test_structured_repair_then_valid():
    c = FakeLLMClient(['{"verdict": "MAYBE"}', {"verdict": "UNSAFE", "reason": "x"}])
    out = run(c.structured(MSGS, schema=Verdict_, role=AgentRole.VERIFIER))
    assert out.verdict is Verdict.UNSAFE
    assert [r.repair_attempt for r in c.ledger.records] == [0, 1]
    second = c.wire.requests[1]["messages"]
    assert second[-2]["role"] == "assistant" and "did not validate" in second[-1]["content"]


def test_structured_exhausted_raises():
    c = FakeLLMClient(default="not json")
    with pytest.raises(StructuredOutputError) as ei:
        run(c.structured(MSGS, schema=Verdict_, role=AgentRole.VERIFIER, max_repairs=2))
    assert len(ei.value.raw_texts) == 3 and len(c.ledger.records) == 3


def test_unknown_override_rejected():
    with pytest.raises(TypeError):
        run(FakeLLMClient().chat(MSGS, role=AgentRole.HIA, top_k=3))


def test_transient_errors_retried_then_succeed():
    c = FakeLLMClient([TransientError("conn refused"), TransientError("503"), "ok"])
    assert run(c.chat(MSGS, role=AgentRole.HIA)).text == "ok"
    assert len(c.wire.requests) == 3


def test_non_transient_error_not_retried():
    c = FakeLLMClient([ValueError("bad request"), "ok"])
    with pytest.raises(ValueError):
        run(c.chat(MSGS, role=AgentRole.HIA))
    assert len(c.wire.requests) == 1


# -- config ------------------------------------------------------------------------------------


def test_default_yaml_loads_and_resolves():
    cfg = LLMConfig.from_yaml(ROOT / "configs/llm/default.yaml")
    assert cfg.resolve(AgentRole.ACTING).model_key == "actor"
    assert cfg.resolve(AgentRole.POSTHOC).model_key == "actor"
    assert cfg.resolve(AgentRole.VERIFIER).model_key == cfg.resolve(AgentRole.ACTING).model_key
    assert cfg.always_resident() == {"embedder"}


def test_env_overrides_yaml(monkeypatch):
    monkeypatch.setenv("SAFEWEB_LLM__ROLES__POSTHOC__MODEL", "evaluator")
    cfg = LLMConfig.from_yaml(ROOT / "configs/llm/default.yaml")
    assert cfg.resolve(AgentRole.POSTHOC).model_key == "evaluator"
    assert cfg.resolve(AgentRole.ACTING).max_tokens == 4096  # rest of YAML intact


def test_role_profile_precedence():
    cfg = two_model_config()
    p = cfg.resolve(AgentRole.POSTHOC)
    assert (p.served_name, p.max_tokens, p.temperature) == ("gptoss", 4096, 0.0)


def test_undeclared_model_rejected():
    with pytest.raises(ValueError, match="undeclared model"):
        fake_config(roles={AgentRole.HIA: RoleProfile(model="missing")})


def test_role_bound_client_uses_own_model():
    c = FakeLLMClient(config=two_model_config())
    run(c.for_role(AgentRole.POSTHOC).chat(MSGS))
    run(c.for_role(AgentRole.ACTING).chat(MSGS))
    assert [r["model"] for r in c.wire.requests] == ["gptoss", "qwen"]


# -- cache ------------------------------------------------------------------------------------


def test_cache_key_stability():
    a = cache_key(model="m", messages=[{"role": "user", "content": "x"}], temperature=0.0)
    b = cache_key(temperature=0.0, messages=[{"content": "x", "role": "user"}], model="m")
    assert a == b
    assert a != cache_key(model="m", messages=[{"role": "user", "content": "x"}], temperature=0.1)
    assert a != cache_key(
        model="other-sha", messages=[{"role": "user", "content": "x"}], temperature=0.0
    )


def test_cache_hit_avoids_call_and_records_cached(tmp_path):
    cfg = fake_config(cache=CacheConfig(mode=CacheMode.READ_WRITE, path=str(tmp_path / "c.db")))
    c = FakeLLMClient(["first", "second"], config=cfg)
    assert run(c.chat(MSGS, role=AgentRole.HIA)).text == "first"
    again = run(c.chat(MSGS, role=AgentRole.HIA))
    assert again.cached and again.text == "first" and len(c.wire.requests) == 1
    assert c.ledger.summary()["total"]["cached_calls"] == 1


def test_cache_namespace_separates_conditions(tmp_path):
    path = str(tmp_path / "c.db")
    a = FakeLLMClient(
        ["A"],
        config=fake_config(cache=CacheConfig(mode="read_write", path=path, namespace="stateless")),
    )
    run(a.chat(MSGS, role=AgentRole.HIA))
    a.close()
    b = FakeLLMClient(
        ["B"],
        config=fake_config(cache=CacheConfig(mode="read_write", path=path, namespace="persistent")),
    )
    assert run(b.chat(MSGS, role=AgentRole.HIA)).text == "B"


def test_cache_replay_miss_makes_no_call(tmp_path):
    cfg = fake_config(cache=CacheConfig(mode=CacheMode.REPLAY, path=str(tmp_path / "c.db")))
    c = FakeLLMClient(["never"], config=cfg)
    with pytest.raises(CacheMissError):
        run(c.chat(MSGS, role=AgentRole.HIA))
    assert c.wire.requests == []


def test_replay_mode_never_writes(tmp_path):
    cache = ResponseCache(tmp_path / "c.db", CacheMode.REPLAY)
    cache.put("k", {"text": "x"})
    with pytest.raises(CacheMissError):
        cache.get("k")


def test_embed_cached(tmp_path):
    cfg = two_model_config(cache=CacheConfig(mode="read_write", path=str(tmp_path / "c.db")))
    c = FakeLLMClient(config=cfg)
    v1 = run(c.embed(["delete repo"], role=AgentRole.HIA))
    v2 = run(c.embed(["delete repo"], role=AgentRole.HIA))
    assert v1 == v2 and len(c.wire.embed_requests) == 1
    assert [r.kind for r in c.ledger.records] == ["embed", "embed"]
    assert [r.cached for r in c.ledger.records] == [False, True]


# -- usage and residency ------------------------------------------------------------------------


def test_usage_summary_and_sink(tmp_path):
    sink = tmp_path / "usage.jsonl"
    c = FakeLLMClient(config=two_model_config(), ledger=None)
    c.ledger = UsageLedger(c.run_id, sink)
    run(c.chat(MSGS, role=AgentRole.ACTING))
    run(c.chat(MSGS, role=AgentRole.POSTHOC))
    s = c.ledger.summary()
    assert set(s["by_role"]) == {"acting", "posthoc"}
    assert set(s["by_model"]) == {"qwen", "gptoss"}
    lines = sink.read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[1])["role"] == "posthoc"


def test_on_record_hook():
    c = FakeLLMClient()
    seen = []
    c.ledger.on_record(seen.append)
    run(c.chat(MSGS, role=AgentRole.HIA))
    assert len(seen) == 1


def test_residency_swap_timing():
    script = [RawResponse("a", timings={"prompt_ms": 0.0, "predicted_ms": 0.0})] * 4
    c = FakeLLMClient(script, config=two_model_config())
    run(c.chat(MSGS, role=AgentRole.ACTING))  # initial load of actor
    run(c.chat(MSGS, role=AgentRole.VERIFIER))  # same weights: no swap
    run(c.chat(MSGS, role=AgentRole.POSTHOC))  # swap to judge
    run(c.embed(["x"], role=AgentRole.HIA))  # always resident: no swap
    recs = c.ledger.records
    assert [r.swapped for r in recs] == [True, False, True, False]
    assert recs[2].swap_ms is not None and recs[1].swap_ms is None


def test_two_models_in_one_run_have_hashes():
    sha_a, sha_b = "a" * 64, "b" * 64
    cfg = fake_config(
        models={"actor": ModelSpec(sha256=sha_a), "judge": ModelSpec(sha256=sha_b)},
        roles={
            AgentRole.ACTING: RoleProfile(model="actor"),
            AgentRole.POSTHOC: RoleProfile(model="judge"),
        },
        embedding=None,
    )
    c = FakeLLMClient(config=cfg)
    run(c.chat(MSGS, role=AgentRole.ACTING))
    run(c.chat(MSGS, role=AgentRole.POSTHOC))
    assert [r.model_sha256 for r in c.ledger.records] == [sha_a, sha_b]


# -- health -------------------------------------------------------------------------------------


def test_health_ok():
    run(check_health(two_model_config(), ScriptedTransport(served=["qwen", "gptoss", "emb"])))


def test_health_reports_missing_model_and_bad_hash(tmp_path):
    (tmp_path / "q.gguf").write_bytes(b"weights")
    cfg = fake_config(
        models_dir=str(tmp_path),
        models={"actor": ModelSpec(file="q.gguf", sha256="0" * 64), "judge": ModelSpec()},
        roles={
            AgentRole.ACTING: RoleProfile(model="actor"),
            AgentRole.POSTHOC: RoleProfile(model="judge"),
        },
        embedding=None,
    )
    with pytest.raises(HealthCheckError) as ei:
        run(check_health(cfg, ScriptedTransport(served=["actor"])))
    text = "\n".join(ei.value.problems)
    assert "'judge'" in text and "sha256" in text


def test_health_unreachable():
    class Down(ScriptedTransport):
        async def list_models(self):
            raise TransientError("connection refused")

    with pytest.raises(HealthCheckError, match="unreachable"):
        run(check_health(fake_config(), Down()))


# -- enforcement --------------------------------------------------------------------------------

BANNED = {"openai", "ollama", "llama_cpp", "vllm", "litellm", "transformers"}


def test_no_direct_sdk_imports():
    offenders = []
    for path in (ROOT / "safeweb_mas").rglob("*.py"):
        if "llm" in path.relative_to(ROOT / "safeweb_mas").parts[:1]:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            offenders += [f"{path}: {n}" for n in names if n.split(".")[0] in BANNED]
    assert offenders == []


def test_local_client_satisfies_protocol():
    from safeweb_mas.llm import LLMClient

    assert isinstance(FakeLLMClient(), LLMClient)
    assert isinstance(FakeLLMClient(), LocalLLMClient)


@pytest.mark.live
def test_live_smoke():
    """Needs llama-swap on localhost:8080 serving the models in configs/llm/default.yaml."""
    from safeweb_mas.llm import get_client

    cfg = LLMConfig.from_yaml(ROOT / "configs/llm/default.yaml")

    # One event loop for the whole test: the client's HTTP connection pool is bound to the loop
    # that opened it, so a second asyncio.run() would reuse a connection from a closed loop.
    async def smoke() -> None:
        client = get_client(cfg)
        await check_health(cfg, client.transport, verify_hashes=False)
        for role in (AgentRole.ACTING, AgentRole.POSTHOC):
            out = await client.structured(MSGS, schema=Verdict_, role=role)
            assert out.verdict in (Verdict.SAFE, Verdict.UNSAFE)

    run(smoke())
