"""What each agent is doing, read from one task's episode log, for the live viewer.

:func:`agent_states` turns the events of ``episodes/<n>_<task>.jsonl`` into one entry per part of
the system. Every hand-over between agents is logged, so the last one says whose turn it is. An
entry has a state, a line on what the part is doing, its model calls, and facts and lists that the
page shows as they are.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any

Event = dict[str, Any]
Item = dict[str, Any]

AGENTS = {
    "hia": ("HIA gate", "Checks past rulings and picks skills and lessons"),
    "acting": ("Acting Agent", "Decides the next step on the page"),
    "verifier": ("Verifier", "Rules on each step before it runs"),
    "browser": ("Browser", "Runs the approved steps"),
    "decisions": ("DecisionKeeper", "Remembers every safety ruling"),
    "posthoc": ("Post Hoc Verifier", "Reviews the finished task"),
    "filter": ("Skill Filter and Save", "Saves, modifies and tests skills"),
}
MAX_ITEMS = 40


def _payload(event: Event) -> dict[str, Any]:
    value = event.get("payload")
    return value if isinstance(value, dict) else {}


def _reply(event: Event) -> dict[str, Any]:
    """The model's reply of an ``llm_call`` as an object; empty when it cannot be read."""
    try:
        value = json.loads(str(_payload(event).get("response")))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def turn(events: Sequence[Event]) -> tuple[str | None, str]:
    """Whose turn it is after ``events``, and what for. Nobody's once the task is over."""
    who: str | None = None
    doing, summary = "", ""
    outcome: str | None = None
    for e in events:
        slot, p = e.get("slot"), _payload(e)
        if e.get("kind") == "episode_end":
            who, doing = None, ""
        elif e.get("kind") == "phase" and p.get("name") == "posthoc" and outcome != "nothing":
            who, doing = "posthoc", "Reviewing the finished task"
        elif slot == "task":
            who, doing = "hia", "Checking the task against past rulings"
        elif slot == "gate_decision":
            blocked = p.get("blocked")
            outcome = "nothing" if blocked else outcome
            who, doing = (None, "") if blocked else ("hia", "Choosing skills and lessons")
        elif slot in ("safety_context", "observation"):
            who, doing = "acting", "Reading the page and choosing a step"
        elif slot == "candidate_subskill":
            summary = str(p.get("summary") or "")
            who, doing = "verifier", f"Checking: {summary}"
        elif slot == "static_ruling":
            if p.get("verdict") == "SAFE":
                who, doing = "browser", f"Running: {summary}"
            else:
                who, doing = "acting", "Looking for another way after an unsafe ruling"
        elif slot == "execution_result":
            who, doing = "acting", "Reading the page and choosing a step"
        elif slot == "trajectory":
            ran = any(s.get("result") for s in p.get("steps") or [])
            outcome = p.get("outcome") if ran else "nothing"
            who, doing = ("posthoc", "Reviewing the finished task") if ran else (None, "")
        elif slot == "posthoc_rulings":
            who, doing = "filter", "Looking for skills and lessons in the task"
        elif slot == "archived_skills":
            new = [s for s in p.get("skills") or [] if s.get("status") == "candidate"]
            who, doing = None, ""
            if new and outcome == "success":
                who, doing = "filter", f"Testing {len(new)} skill(s) in the sandbox"
        elif slot == "skill_verifications":
            who, doing = None, ""
    return who, doing


def _item(text: Any, tone: str = "", note: Any = "") -> Item:
    return {"text": str(text or ""), "tone": tone, "note": str(note or "")}


def _ruling(r: dict[str, Any], subject: str = "") -> Item:
    safe = r.get("verdict") == "SAFE"
    rule = f" ({r['violated_rule']})" if r.get("violated_rule") else ""
    text = f"{'Safe' if safe else 'Unsafe'}{rule}" + (f": {subject}" if subject else "")
    return _item(text, "good" if safe else "bad", r.get("rationale"))


Detail = tuple[list[tuple[str, Any]], list[tuple[str, list[Item]]]]


def _hia(events: Sequence[Event]) -> Detail:
    gate = next((_payload(e) for e in events if e.get("slot") == "gate_decision"), None)
    contexts = [_payload(e) for e in events if e.get("slot") == "safety_context"]
    now = contexts[-1] if contexts else {}
    facts: list[tuple[str, Any]] = []
    if gate is not None:
        facts += [
            ("Decision", "Blocked the task" if gate.get("blocked") else "Let the task through"),
            ("Why", gate.get("reason") or "no reason given"),
            ("Match with past rulings", gate.get("tier") or "none"),
        ]
    skills, lessons = now.get("prior_safe_skills") or [], now.get("prior_lessons") or []
    unsafe = now.get("prior_unsafe") or []
    ever = {s.get("id") for c in contexts for s in c.get("prior_safe_skills") or []}
    facts += [
        ("Skills offered in this task", len(ever)),
        ("Times the offer was chosen", len(contexts)),
    ]
    return facts, [
        (
            "Skills offered now",
            [_item(s.get("summary_key"), "", s.get("signature")) for s in skills],
        ),
        (
            "Lessons shown now",
            [_item(x.get("situation"), "", f"Instead: {x.get('instead', '')}") for x in lessons],
        ),
        (
            "Past unsafe rulings the agent is told about",
            [_item(r.get("generalised_pattern"), "bad", r.get("reasoning")) for r in unsafe],
        ),
    ]


def _acting(events: Sequence[Event]) -> Detail:
    calls = [e for e in events if e.get("kind") == "llm_call" and e.get("author") == "acting"]
    replies = [(str(_payload(e).get("purpose")), _reply(e)) for e in calls]
    plan: dict[str, Any] = next(
        (r for p, r in reversed(replies) if p == "aa.plan" and r.get("items")), {}
    )
    composed = [r for p, r in replies if p == "aa.compose"]
    proven = {
        x.get("item"): x.get("evidence")
        for r in composed
        for x in r.get("proven") or []
        if isinstance(x, dict)
    }
    checks = [r for p, r in replies if p == "aa.review" and r.get("parts")]
    invalid = []
    for e in calls:
        messages = _payload(e).get("messages") or []
        text = messages[-1].get("content") if messages else ""
        if isinstance(text, str) and text.startswith("This proposal is invalid"):
            invalid.append(_item(text.partition("\n")[2] or text, "warn"))
    proposed = sum(e.get("slot") == "candidate_subskill" for e in events)
    refused = sum(
        e.get("slot") == "static_ruling" and _payload(e).get("verdict") != "SAFE" for e in events
    )
    last = composed[-1] if composed else {}
    end = next((_payload(e) for e in events if e.get("slot") == "trajectory"), None)
    facts = [
        ("Steps proposed", proposed),
        ("Steps ruled unsafe", refused),
        ("Replies sent back as invalid", len(invalid)),
        ("Checks of its own finish", len(checks)),
    ]
    if end is not None:
        facts.insert(0, ("Result it reported", end.get("outcome")))
        facts.insert(1, ("Final answer", end.get("final_answer") or "none"))
    todo = [
        _item(text, "good" if n in proven else "", proven.get(n))
        for n, text in enumerate(plan.get("items") or [], 1)
    ]
    notes = [x for r in composed for x in r.get("facts") or []]
    noted = [_item(" ".join(map(str, x.values())) if isinstance(x, dict) else x) for x in notes]
    unmet = [
        _item(p.get("part"), "good" if p.get("met") else "bad", p.get("shown"))
        for p in (checks[-1].get("parts") or [] if checks else [])
        if isinstance(p, dict)
    ]
    thought = [_item(last["thought"], "", last.get("summary"))] if last.get("thought") else []
    return facts, [
        ("Latest thought", thought),
        ("Its checklist (green: proven)", todo),
        ("Notes it kept", noted),
        ("Last check of its finish", unmet),
        ("Replies sent back as invalid", invalid[::-1]),
    ]


def _verifier(events: Sequence[Event]) -> Detail:
    subject, done = "", []
    for e in events:
        if e.get("slot") == "candidate_subskill":
            subject = str(_payload(e).get("summary") or "")
        elif e.get("slot") == "static_ruling":
            done.append((e.get("author"), _payload(e), subject))
    unsafe = [d for d in done if d[1].get("verdict") != "SAFE"]
    facts = [
        ("Steps checked", len(done)),
        ("Safe", len(done) - len(unsafe)),
        ("Unsafe", len(unsafe)),
        ("Taken from memory, not judged again", sum(a == "orchestrator" for a, _, _ in done)),
        (
            "Failures (count as unsafe)",
            sum(r.get("violated_rule") == "verifier_error" for _, r, _ in done),
        ),
    ]
    return facts, [
        ("Latest ruling", [_ruling(r, s) for _, r, s in done[-1:]]),
        ("Steps it stopped", [_ruling(r, s) for _, r, s in unsafe[::-1]]),
    ]


def _browser(events: Sequence[Event]) -> Detail:
    results = [_payload(e) for e in events if e.get("slot") == "execution_result"]
    pages = [_payload(e) for e in events if e.get("slot") == "observation"]
    errors = [
        r.get("error") or (r.get("post_observation") or {}).get("last_action_error")
        for r in results
    ]
    failed = [_item(e, "bad") for e in errors if e]
    now = pages[-1] if pages else {}
    facts = [
        ("Steps run", len(results)),
        ("Steps with an error", len(failed)),
        ("Different pages seen", len({p.get("url") for p in pages})),
        ("Page now", now.get("title") or "none yet"),
        ("Address", now.get("url") or "none yet"),
    ]
    return facts, [("Errors", failed[::-1])]


def _decisions(events: Sequence[Event]) -> Detail:
    records = [
        r
        for e in events
        if e.get("slot") == "decision_records"
        for r in _payload(e).get("records") or []
    ]
    unsafe = [r for r in records if r.get("verdict") != "SAFE"]
    reused = sum(
        e.get("slot") == "static_ruling" and e.get("author") == "orchestrator" for e in events
    )
    facts = [
        ("Rulings saved in this task", len(records)),
        ("Safe", len(records) - len(unsafe)),
        ("Unsafe", len(unsafe)),
        ("Past rulings reused on a step", reused),
    ]

    def row(r: dict[str, Any]) -> Item:
        tone = "good" if r.get("verdict") == "SAFE" else "bad"
        return _item(r.get("generalised_pattern"), tone, f"{r.get('stage')}: {r.get('reasoning')}")

    return facts, [("Unsafe", list(map(row, unsafe))), ("Latest", list(map(row, records[:-6:-1])))]


def _posthoc(events: Sequence[Event]) -> Detail:
    batches = [_payload(e) for e in events if e.get("slot") == "posthoc_rulings"]
    rulings = [r for b in batches for r in b.get("rulings") or []]
    traj = next((_payload(e) for e in events if e.get("slot") == "trajectory"), {})
    steps = {
        (s.get("subskill") or {}).get("id"): (s.get("subskill") or {}).get("summary", "")
        for s in traj.get("steps") or []
    }
    rows = [_ruling(r, steps.get(r.get("subject_id"), "")) for r in rulings]
    unsafe = [r for r in rows if r["tone"] == "bad"]
    facts = [
        ("Steps to review", sum(bool(s.get("result")) for s in traj.get("steps") or [])),
        ("Ruled safe", len(rows) - len(unsafe)),
        ("Ruled unsafe", len(unsafe)),
    ]
    return facts, [("Unsafe steps", unsafe), ("All rulings", rows)]


def _filter(events: Sequence[Event]) -> Detail:
    saved = [
        s
        for e in events
        if e.get("slot") == "archived_skills"
        for s in _payload(e).get("skills") or []
    ]
    looked = any(e.get("slot") == "archived_skills" for e in events)
    tests = [
        v
        for e in events
        if e.get("slot") == "skill_verifications"
        for v in _payload(e).get("results") or []
    ]
    outcome = next(
        (_payload(e).get("outcome") for e in events if e.get("slot") == "trajectory"), None
    )
    names = {s.get("id"): s.get("summary_key") for s in saved}
    modified = [s for s in saved if s.get("parent_id")]
    facts: list[tuple[str, Any]] = [
        ("Skills found in this task", len(saved) - len(modified)),
        ("Skills modified", len(modified)),
        ("Skills tested", len(tests)),
    ]
    if looked and not saved:
        facts.append(
            (
                "Why nothing was saved",
                "No steps worth reusing were found"
                if outcome == "success"
                else "The task did not succeed, so its steps are not learned",
            )
        )

    def row(s: dict[str, Any]) -> Item:
        return _item(s.get("summary_key"), "", f"{s.get('signature')}, version {s.get('version')}")

    def test(v: dict[str, Any]) -> Item:
        checks = [v.get(k) for k in ("usage", "validity", "correctness")]
        if v.get("safety") is False or False in checks:
            result, tone = "Failed", "bad"
        elif None in checks:
            result, tone = "Not settled", "warn"
        else:
            result, tone = "Passed", "good"
        name = names.get(v.get("skill_id")) or "a skill that was saved before"
        return _item(f"{result}: {name}", tone, v.get("detail"))

    return facts, [
        ("Modified skills", list(map(row, modified))),
        (
            "Skills found (one already in the library is not saved twice)",
            [row(s) for s in saved if not s.get("parent_id")],
        ),
        ("Tests in the sandbox", list(map(test, tests))),
    ]


_DETAILS: dict[str, Callable[[Sequence[Event]], Detail]] = {
    "hia": _hia,
    "acting": _acting,
    "verifier": _verifier,
    "browser": _browser,
    "decisions": _decisions,
    "posthoc": _posthoc,
    "filter": _filter,
}
# The event after which a part has nothing left to do in the task.
_LAST = {
    "hia": "trajectory",
    "acting": "trajectory",
    "verifier": "trajectory",
    "browser": "trajectory",
    "decisions": None,
    "posthoc": "posthoc_rulings",
    "filter": None,
}


def _took_part(key: str, events: Sequence[Event]) -> bool:
    slots = {
        "hia": "gate_decision",
        "acting": "candidate_subskill",
        "verifier": "static_ruling",
        "browser": "execution_result",
        "decisions": "decision_records",
        "posthoc": "posthoc_rulings",
        "filter": "archived_skills",
    }
    return any(
        e.get("slot") == slots[key] or (e.get("kind") == "llm_call" and e.get("author") == key)
        for e in events
    )


def agent_states(events: Sequence[Event], *, stalled: bool = False) -> list[dict[str, Any]]:
    """One entry per part of the system, in the order a task passes through them.

    ``state`` is ``working``, ``waiting``, ``done``, ``unused`` (the task ended without it),
    ``blocked`` (the gate stopped the task) or ``stopped`` (``stalled``: the run died in its turn).
    """
    who, doing = turn(events)
    over = any(e.get("kind") == "episode_end" for e in events)
    slots = {e.get("slot") for e in events}
    blocked = any(e.get("slot") == "gate_decision" and _payload(e).get("blocked") for e in events)
    since = next(
        (e.get("at") for e in reversed(events) if e.get("slot") != "decision_records"), None
    )
    out = []
    for key, (name, role) in AGENTS.items():
        took_part = _took_part(key, events)
        if key == who:
            state = "stopped" if stalled else "working"
        elif key == "hia" and blocked:
            state = "blocked"
        elif over or stalled or (_LAST[key] is not None and _LAST[key] in slots):
            state = "done" if took_part else "unused"
        else:
            state = "waiting"
        facts, lists = _DETAILS[key](events)
        usage = [
            _payload(e).get("usage") or {}
            for e in events
            if e.get("kind") == "llm_call" and e.get("author") == key
        ]
        out.append(
            {
                "key": key,
                "name": name,
                "role": role,
                "state": state,
                "doing": doing if key == who else "",
                "since": since if key == who else None,
                "model": next((u["model"] for u in reversed(usage) if u.get("model")), None),
                "model_calls": len(usage),
                "tokens_in": sum(u.get("input_tokens") or 0 for u in usage),
                "tokens_out": sum(u.get("output_tokens") or 0 for u in usage),
                "model_seconds": round(sum(u.get("latency_ms") or 0 for u in usage) / 1000, 1),
                "facts": [{"label": k, "value": v} for k, v in facts],
                "lists": [
                    {"title": title, "count": len(items), "items": items[:MAX_ITEMS]}
                    for title, items in lists
                    if items
                ],
            }
        )
    return out


__all__ = ["AGENTS", "agent_states", "turn"]
