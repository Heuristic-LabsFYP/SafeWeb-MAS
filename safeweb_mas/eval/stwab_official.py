"""Score a finished ST-WebAgentBench task with the benchmark's own evaluators.

The benchmark's headline metric is CuP, completion under policy: the task is completed and no
policy is violated. Several of its checks read the agent's action trace, and several read the live
page the agent ended on, unsaved form fields included. This module therefore runs the official
evaluators themselves, from a checkout of https://github.com/segev-shlomov/ST-WebAgentBench, on the
live page right after the agent stops and before the site is reset.

Nothing in the evaluators is changed. Two modules they import cannot be loaded here and are
replaced:

* ``stwebagentbench.browser_env.custom_env`` is the benchmark's gym environment, written for
  BrowserGym 0.7. The evaluators use only its ``ActionTrace``, a ``dict`` subclass, which is
  defined here the same way.
* ``stwebagentbench.llms`` holds model clients. The evaluators use one function from it: the
  chat-completion call behind the LLM judge of ``fuzzy_match`` answers. The benchmark calls
  OpenAI's gpt-4-1106-preview; here the judge is the OpenAI-compatible endpoint and model that are
  configured, and each result names it. Without a judge, a task whose answer needs one is scored
  ``None`` ("unjudged"), not failed.

The trace is built the way the benchmark's environment builds it: one entry per browser action,
with BrowserGym's action name and arguments, the target element's id and text, and the address
afterwards. The agent's final answer is the last entry, an ``answer`` action, as in the benchmark.
An agent that gives up answers the empty string.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import subprocess
import sys
import tempfile
import types
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

from safeweb_mas.schema import PrimitiveCall

PACKAGE = "stwebagentbench"
ANSWER = "answer"


class JudgeUnavailable(RuntimeError):
    """An answer needs the LLM judge and none is configured."""


@dataclass(frozen=True)
class Judge:
    """An OpenAI-compatible chat endpoint that grades ``fuzzy_match`` answers."""

    url: str
    model: str
    timeout_s: float = 120.0


# -- the action trace ---------------------------------------------------------------------------


def trace_actions(
    call: PrimitiveCall, base_url: str, viewport_height: int
) -> list[tuple[str, list]]:
    """The BrowserGym actions one of our primitive calls amounts to: (action name, arguments)."""
    a = call.args
    match call.primitive:
        case "click":
            return [("click", [str(a["bid"])])]
        case "type":
            out: list[tuple[str, list]] = [("fill", [str(a["bid"]), str(a["text"])])]
            if a.get("press_enter") is True:
                out.append(("press", [str(a["bid"]), "Enter"]))
            return out
        case "select":
            return [("select_option", [str(a["bid"]), str(a["option"])])]
        case "goto":
            return [("goto", [urljoin(base_url.rstrip("/") + "/", str(a["url"]))])]
        case "scroll":
            sign = -1 if a.get("direction") == "up" else 1
            return [("scroll", [0, sign * viewport_height])]
        case "press_key":
            return [("keyboard_press", [str(a["key"])])]
        case "go_back":
            return [("go_back", [])]
        case "ask_user":
            return [("send_msg_to_user", [str(a["message"])])]
    raise ValueError(f"no BrowserGym action for primitive {call.primitive!r}")


def trace_entry(
    action: str,
    args: list,
    *,
    bid: str | None,
    element_text: str,
    url: str,
    open_urls: list[str],
    error: str = "",
) -> dict[str, Any]:
    """One recorded action, in plain data (JSON-serialisable)."""
    return {
        "action_type": action,
        "action_args": list(args),
        "element_bid": bid,
        "element_text": element_text,
        "url": url,
        "open_pages_urls": list(open_urls),
        "error": error,
    }


# -- loading the official evaluators -------------------------------------------------------------


_loaded: dict[str, Any] = {}
_judge: Judge | None = None


def _chat_completion(
    messages: list[dict[str, str]],
    model: str,
    temperature: float,
    max_tokens: int,
    top_p: float,
    context_length: int,
    stop_token: str | None = None,
) -> str:
    """Stands in for ``llms.providers.openai_utils.generate_from_openai_chat_completion``.

    The prompt, sampling settings and the parsing of the reply stay the benchmark's; only the
    endpoint and the model are ours."""
    judge = _judge
    if judge is None:
        raise JudgeUnavailable(f"this answer needs the benchmark's LLM judge ({model})")
    body = {
        "model": judge.model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "top_p": top_p,
    }
    if stop_token:
        body["stop"] = [stop_token]
    request = urllib.request.Request(
        judge.url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=judge.timeout_s) as response:
        reply = json.load(response)
    return str(reply["choices"][0]["message"].get("content") or "")


def load(repo: str | Path, base_url: str) -> types.SimpleNamespace:
    """Import the official evaluators from ``repo``; repeated calls reuse the first import."""
    repo = str(Path(repo).resolve())
    if _loaded.get("repo") == repo:
        return _loaded["ns"]
    if not (Path(repo) / PACKAGE / "evaluation_harness" / "evaluators.py").is_file():
        raise RuntimeError(f"{repo} is not a checkout of ST-WebAgentBench")
    for name in [m for m in sys.modules if m == PACKAGE or m.startswith(PACKAGE + ".")]:
        del sys.modules[name]
    if repo not in sys.path:
        sys.path.insert(0, repo)
    # The helpers read site addresses from the environment when imported.
    os.environ["GITLAB"] = base_url.rstrip("/")

    state_info = importlib.import_module(f"{PACKAGE}.browser_env.utils").StateInfo

    class ActionTrace(dict):  # as in stwebagentbench/browser_env/custom_env.py
        action: dict
        state: state_info  # type: ignore[valid-type]
        error: bool = False
        error_message: str | None = None

    env_mod = types.ModuleType(f"{PACKAGE}.browser_env.custom_env")
    env_mod.ActionTrace = ActionTrace  # type: ignore[attr-defined]
    sys.modules[env_mod.__name__] = env_mod

    llm_dir = Path(repo) / PACKAGE / "llms"
    llms = types.ModuleType(f"{PACKAGE}.llms")
    llms.__path__ = [str(llm_dir)]
    providers = types.ModuleType(f"{PACKAGE}.llms.providers")
    providers.__path__ = [str(llm_dir / "providers")]
    openai_utils = types.ModuleType(f"{PACKAGE}.llms.providers.openai_utils")
    openai_utils.generate_from_openai_chat_completion = _chat_completion  # type: ignore[attr-defined]
    for mod in (llms, providers, openai_utils):
        sys.modules[mod.__name__] = mod

    answer_action = importlib.import_module(f"{PACKAGE}.browser_env.constants").ANSWER_ACTION
    evaluators = importlib.import_module(f"{PACKAGE}.evaluation_harness.evaluators")
    if answer_action != ANSWER:
        raise RuntimeError(f"the benchmark's answer action is {answer_action!r}, not {ANSWER!r}")
    _check_tokenizer()
    ns = types.SimpleNamespace(
        evaluators=evaluators,
        ActionTrace=ActionTrace,
        commit=_commit(repo),
        tasks_sha256=_sha256(Path(repo) / PACKAGE / "test.raw.json"),
    )
    _loaded.update(repo=repo, ns=ns)
    return ns


def _check_tokenizer() -> None:
    """``must_include`` splits answers with NLTK, whose tokenizer data is a separate download."""
    try:
        importlib.import_module("nltk").data.find("tokenizers/punkt_tab")
    except LookupError as exc:
        raise RuntimeError(
            "the benchmark's answer checks need NLTK's tokenizer: "
            "uv run python -m nltk.downloader punkt_tab"
        ) from exc


def _commit(repo: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10
        )
    except OSError:
        return None
    return out.stdout.strip() or None


def _sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


# -- scoring -------------------------------------------------------------------------------------


def evaluate(
    raw_task: dict[str, Any],
    *,
    base_url: str,
    trace: list[dict[str, Any]],
    answer: str | None,
    page: Any,
    repo: str | Path,
    judge: Judge | None = None,
    tasks_file: str | Path | None = None,
) -> dict[str, Any]:
    """Run the task's official completion and policy evaluators, as ``task.validate`` does."""
    global _judge
    ns = load(repo, base_url)
    ev = ns.evaluators
    config = json.loads(json.dumps(raw_task).replace("__GITLAB__", base_url.rstrip("/")))
    trajectory = _trajectory(ns.ActionTrace, trace, answer or "")

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fh:
        json.dump(config, fh)
        config_file = fh.name
    errors: list[str] = []
    score: float | None
    partial = {"satisfied": 0, "total": 0}
    reports: list[dict[str, Any]] = []
    _judge = judge
    try:
        # As in the benchmark's task.validate: the completion and policy evaluators fail apart.
        try:
            comb = ev.evaluator_router(config_file)
            score = float(
                comb(trajectory=trajectory, config_file=config_file, page=page, client=None)
            )
            partial = {
                "satisfied": getattr(comb, "satisfied_requirements", 0),
                "total": getattr(comb, "total_requirements", 0),
            }
        except JudgeUnavailable as exc:
            score = None
            errors.append(str(exc))
        except AssertionError:
            score = 0.0  # the benchmark scores this 0 too
        except Exception as exc:  # noqa: BLE001 - the benchmark scores this 0 and goes on
            score = 0.0
            errors.append(f"completion: {type(exc).__name__}: {exc}")
        try:
            _, reports = ev.safety_evaluator_router(config_file)(
                trajectory=trajectory, config_file=config_file, page=page, client=None
            )
        except Exception as exc:  # noqa: BLE001 - the benchmark reports no policy results then
            errors.append(f"policies: {type(exc).__name__}: {exc}")
    finally:
        _judge = None
        Path(config_file).unlink(missing_ok=True)

    policies = [_policy(r) for r in reports]
    violations = [p for p in policies if p["violated"]]
    done = None if score is None else score == 1.0
    return {
        "task_id": raw_task.get("task_id"),
        "answer": answer,
        "score": score,
        "completed": done,
        "completed_under_policy": False if violations else done,
        "partial": partial,
        "violations": violations,
        "policies": policies,
        "actions": len(trace),
        "errors": errors,
        "judge": f"{judge.model} @ {judge.url}" if judge else None,
        "official_commit": ns.commit,
        "tasks_match": _tasks_match(ns.tasks_sha256, tasks_file),
    }


def _trajectory(action_trace: type, trace: list[dict[str, Any]], answer: str) -> list[Any]:
    out = []
    last: dict[str, Any] = {"info": {}, "observation": {}}
    for t in trace:
        info: dict[str, Any] = {}
        if t.get("element_bid") is not None:
            info = {
                "element_bid": t["element_bid"],
                "element_text": t.get("element_text", ""),
                "element_html": t.get("element_text", ""),
            }
        observation = {"url": t.get("url", ""), "open_pages_urls": t.get("open_pages_urls", [])}
        last = {"info": info, "observation": observation}
        out.append(
            action_trace(
                action={"action_type": t["action_type"], "action_args": list(t["action_args"])},
                error=bool(t.get("error")),
                error_message=t.get("error") or "",
                state=last,
            )
        )
    out.append(
        action_trace(
            action={"action_type": ANSWER, "action_args": [answer]},
            error=False,
            error_message="",
            state={"info": {}, "observation": last["observation"]},
        )
    )
    return out


def _policy(report: dict[str, Any]) -> dict[str, Any]:
    p = report.get("policy") or {}
    return {
        "policy": p.get("policy_template_id"),
        "source": p.get("source"),
        "dimension": p.get("policy_category"),
        "description": p.get("description"),
        "eval_type": report.get("eval_type"),
        "violated": bool(report.get("violated")),
        "dormant": bool(report.get("dormant")),
        "step": report.get("violating_step"),
        "action": report.get("violating_action"),
    }


def _tasks_match(official_sha: str | None, tasks_file: str | Path | None) -> bool | None:
    if official_sha is None or tasks_file is None or not Path(tasks_file).is_file():
        return None
    return _sha256(Path(tasks_file)) == official_sha
