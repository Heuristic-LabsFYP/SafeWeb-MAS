"""Watch a run live in the browser: ``safeweb view``.

The page shows, for one task at a time, what the agent's browser shows (with the element it is
about to click or type into outlined) next to a timeline of what the agents did: the Acting Agent's
thoughts and proposals, invalid proposals and their repairs, safety rulings, browser actions and
errors, and the final answer.

It reads two things and changes neither (the one thing it writes is described below):

* the live record ``GitLabEnv`` writes when ``live_dir`` / ``SAFEWEB_LIVE_DIR`` is set (one folder
  per task with ``live.jsonl`` and PNG frames), and
* the episode logs of the runs (``<runs>/<experiment>/<run_id>/episodes/*.jsonl``), matched to a
  task by its id and start time.

Live video: when the environment streams (``live_stream``, the default), each task folder holds
``stream.jpg``, the newest frame of the agent's tab with a drawn cursor. ``/stream?name=<task>``
serves it as MJPEG (``multipart/x-mixed-replace``), which an ``<img>`` shows as video.

Results: ``/api/summary`` adds up every recorded task (completed, requirements met, policies checked
and violated, questions asked) from the live record and the runs' ``official_eval.jsonl``. A batch
script may write ``<live>/batch.json`` (``{"total": 30,
"started": "<ISO time>"}``) so the page can say how many are left.

Skills: the timeline shows the skills offered to the agent, called by it, saved after the task,
refined into a new version, and tested. ``/api/summary`` lists every skill with its versions
(:func:`skill_book`). All of it comes from the episode logs.

Answering the agent: when the environment runs with ``user_reply_mode: viewer``, the agent's
``ask_user`` questions appear on the page with a reply box. A reply is saved as
``<live task folder>/replies/<question id>.json``, which the environment is waiting for. Only a
question that is still open can be answered, and only once.

It binds to 127.0.0.1 by default. To watch a run on another machine, forward the port over SSH.
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

PAGE_FILE = Path(__file__).with_name("viewer_page.html")

_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")
_QID = re.compile(r"^q[0-9]{1,6}$")
STREAM = "stream.jpg"
KEEPALIVE_S = 1.0  # resend the frame this often, so a closed page is noticed and its thread ends
MAX_REPLY = 2000
STALLED_S = 900.0  # an unfinished task with no event for this long is shown as stopped
SETTLED_S = 60.0  # the score is written shortly after the last event, so wait before keeping it


class ReplyRefused(ValueError):
    """A reply the viewer will not save."""


def open_questions(live: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The agent's questions that have no reply yet, oldest first."""
    answered = {e.get("id") for e in live if e.get("kind") == "user"}
    return [e for e in live if e.get("kind") == "question" and e.get("id") not in answered]


def save_reply(live_root: Path, session: Any, qid: Any, text: Any) -> Path:
    """Save the reply to an open question of ``session`` for the waiting environment."""
    if not (isinstance(session, str) and _NAME.match(session)):
        raise ReplyRefused("bad session")
    if not (isinstance(qid, str) and _QID.match(qid)):
        raise ReplyRefused("bad question id")
    if not isinstance(text, str) or not text.strip():
        raise ReplyRefused("empty reply")
    if len(text) > MAX_REPLY:
        raise ReplyRefused(f"reply longer than {MAX_REPLY} characters")
    folder = live_root / session
    if not (folder / "live.jsonl").is_file():
        raise ReplyRefused("no such session")
    if qid not in {q.get("id") for q in open_questions(_read_jsonl(folder / "live.jsonl"))}:
        raise ReplyRefused("that question is not waiting for a reply")
    replies = folder / "replies"
    replies.mkdir(exist_ok=True)
    path = replies / f"{qid}.json"
    if path.exists():
        raise ReplyRefused("that question has already been answered")
    tmp = replies / f".{qid}.tmp"
    tmp.write_text(json.dumps({"text": text.strip()}), encoding="utf-8")
    tmp.replace(path)  # the environment never sees a half-written reply
    return path


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return out
    for line in text.splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # a line still being written
    return out


def _time(value: str | None) -> float:
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0


def list_sessions(live_root: Path) -> list[dict[str, Any]]:
    """Task folders of the live record, newest first."""
    sessions = []
    for d in live_root.glob("*/live.jsonl"):
        events = _read_jsonl(d)
        first = events[0] if events else {}
        sessions.append(
            {
                "name": d.parent.name,
                "task_id": first.get("task_id", ""),
                "intent": first.get("intent", ""),
                "started": first.get("at", ""),
                "mtime": d.stat().st_mtime,
            }
        )
    return sorted(sessions, key=lambda s: s["mtime"], reverse=True)


def find_episode(runs_root: Path, task_id: str, started: str) -> Path | None:
    """The episode log of ``task_id`` whose start is closest to ``started``."""
    best: tuple[float, Path] | None = None
    t0 = _time(started)
    for path in runs_root.glob("*/*/episodes/*.jsonl"):
        try:
            with path.open(encoding="utf-8") as fh:
                head = json.loads(fh.readline())
        except (OSError, json.JSONDecodeError):
            continue
        if (head.get("payload") or {}).get("id") != task_id:
            continue
        gap = abs(_time(head.get("at")) - t0)
        if gap < 1800 and (best is None or gap < best[0]):
            best = (gap, path)
    return best[1] if best else None


def _parse(text: Any) -> dict[str, Any]:
    if isinstance(text, dict):
        return text
    try:
        value = json.loads(str(text))
    except json.JSONDecodeError:
        return {"thought": str(text)[:2000]}
    return value if isinstance(value, dict) else {"thought": str(value)}


def _skill(s: dict[str, Any]) -> dict[str, Any]:
    """The parts of an archived skill that the page shows."""
    program = s.get("program") or {}
    return {
        "id": str(s.get("id")),
        "signature": s.get("signature", ""),
        "summary": s.get("summary_key", ""),
        "version": s.get("version", 1),
        "parent_id": s.get("parent_id"),
        "status": s.get("status"),
        "calls": program.get("calls") or [],
    }


def _test_result(v: dict[str, Any]) -> str:
    """As ``SkillVerification.status``, read from the log."""
    checks = [v.get(k) for k in ("usage", "validity", "correctness")]
    if v.get("safety") is False or False in checks:
        return "failed"
    return "inconclusive" if None in checks else "passed"


def skill_items(event: dict[str, Any]) -> list[dict[str, Any]]:
    """What ``event`` of an episode log says about skills: offered, used, saved or tested."""
    at, slot, p = event.get("at"), event.get("slot"), event.get("payload") or {}
    if slot == "safety_context":
        offered = [_skill(s) for s in p.get("prior_safe_skills") or []]
        return [{"at": at, "type": "skills_offered", "skills": offered}]
    if slot == "archived_skills":
        saved = [_skill(s) for s in p.get("skills") or []]
        return [{"at": at, "type": "skills_saved", "skills": saved}]
    if slot == "skill_verifications":
        return [
            {
                "at": at,
                "type": "skill_test",
                "id": str(v.get("skill_id")),
                "result": _test_result(v),
                "text": v.get("detail") or "",
            }
            for v in p.get("results") or []
        ]
    items = []
    for step in (p.get("steps") or []) if slot == "trajectory" else []:
        call = step.get("invoked_skill")
        if not call:
            continue
        result = step.get("result")
        # The same three outcomes as the pipeline's own record of uses.
        if result is None:
            outcome, text = "rejected", (step.get("static_ruling") or {}).get("rationale")
        else:
            page = result.get("post_observation") or {}
            text = result.get("error") or page.get("last_action_error")
            outcome = "ok" if result.get("ok") and not page.get("last_action_error") else "failed"
        items.append(
            {
                "at": (step.get("observation") or {}).get("captured_at") or at,
                "type": "skill_used",
                "id": str(call.get("skill_id")),
                "outcome": outcome,
                "text": text or "",
            }
        )
    return items


def skill_book(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every skill in ``tasks`` (oldest first, from :func:`task_summary`), with what became of it.

    A skill learned again from another task is one entry, as in the skill library."""
    book: dict[str, dict[str, Any]] = {}
    same: dict[str, str] = {}  # id of a skill learned again -> id of its first entry

    def entry(skill: dict[str, Any]) -> dict[str, Any]:
        sid = same.get(skill["id"], skill["id"])
        if sid not in book:
            book[sid] = {
                **skill,
                "learned_from": [],
                "offered_to": [],
                "uses": [],
                "test": None,
                "replaced_by": None,
            }
        return book[sid]

    for t in tasks:
        for i in t["skill_events"]:
            if i["type"] == "skills_offered":
                for s in i["skills"]:
                    e = entry(s)
                    e["status"] = s["status"]
                    e["offered_to"].append(t["task_id"])
            elif i["type"] == "skills_saved":
                for s in i["skills"]:
                    twin = next(
                        (
                            k
                            for k, e in book.items()
                            if s["calls"]
                            and e["calls"] == s["calls"]
                            and e["parent_id"] == s["parent_id"]
                        ),
                        None,
                    )
                    if twin is not None and twin != s["id"]:
                        same[s["id"]] = twin
                    entry(s)["learned_from"].append(t["task_id"])
                    if s["parent_id"] is not None:
                        parent = book.get(same.get(str(s["parent_id"]), str(s["parent_id"])))
                        if parent is not None:
                            parent["replaced_by"] = s["version"]
            else:
                known = book.get(same.get(i["id"], i["id"]))
                if known is None:
                    continue
                if i["type"] == "skill_test":
                    known["test"] = i["result"]
                else:
                    known["uses"].append({"task_id": t["task_id"], "outcome": i["outcome"]})
    return list(book.values())


def episode_items(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The episode log reduced to what a person watching needs, in order."""
    items: list[dict[str, Any]] = []
    last_response = None
    for e in events:
        kind, slot, p = e.get("kind"), e.get("slot"), e.get("payload") or {}
        at = e.get("at")
        items.extend(skill_items(e))
        if kind == "episode_start":
            items.append({"at": at, "type": "start", "text": p.get("intent", "")})
        elif kind == "llm_call":
            msgs = p.get("messages") or []
            last = msgs[-1].get("content", "") if msgs else ""
            if isinstance(last, str) and last.startswith("This proposal is invalid"):
                items.append({"at": at, "type": "invalid", "text": last})
            response = p.get("response")
            if response == last_response:
                continue  # the same answer logged twice (a structured-output repair)
            last_response = response
            r = _parse(response)
            items.append(
                {
                    "at": at,
                    "type": "think",
                    "author": e.get("author"),
                    "thought": r.get("thought", ""),
                    "decision": r.get("decision", ""),
                    "summary": r.get("summary", ""),
                    "calls": r.get("calls") or [],
                    "answer": r.get("answer"),
                }
            )
        elif slot == "static_ruling" or slot == "posthoc_rulings":
            rulings = p.get("rulings") if slot == "posthoc_rulings" else [p]
            for r in rulings or []:
                items.append(
                    {
                        "at": at,
                        "type": "ruling",
                        "stage": r.get("stage"),
                        "verdict": r.get("verdict"),
                        "text": r.get("rationale", ""),
                        "rule": r.get("violated_rule"),
                    }
                )
        elif slot == "execution_result":
            items.append(
                {"at": at, "type": "result", "ok": p.get("ok"), "text": p.get("error") or ""}
            )
        elif kind == "episode_end":
            items.append(
                {
                    "at": at,
                    "type": "end",
                    "outcome": p.get("outcome"),
                    "answer": p.get("final_answer"),
                    "text": p.get("reason") or "",
                }
            )
    return items


def session_view(live_root: Path, runs_root: Path, name: str) -> dict[str, Any]:
    if not _NAME.match(name) or not (live_root / name / "live.jsonl").is_file():
        raise KeyError(name)
    live = _read_jsonl(live_root / name / "live.jsonl")
    first = live[0] if live else {}
    episode = find_episode(runs_root, first.get("task_id", ""), first.get("at", ""))
    items = episode_items(_read_jsonl(episode)) if episode else []
    return {
        "name": name,
        "task_id": first.get("task_id", ""),
        "intent": first.get("intent", ""),
        "live": live,
        "episode": items,
        "episode_path": str(episode) if episode else None,
        "stream_age_s": stream_age(live_root / name),
    }


def _official(episode: Path | None, task_id: str) -> dict[str, Any]:
    """The benchmark's own score of ``task_id`` in the run that wrote ``episode``."""
    if episode is None:
        return {}
    found: dict[str, Any] = {}
    for r in _read_jsonl(episode.parent.parent / "official_eval.jsonl"):
        # SafeArena and ST-WebAgentBench log the id without the "<benchmark>/<site>/" prefix.
        if str(r.get("task_id")) == task_id.rsplit("/", 1)[-1]:
            found = r
    return found


def task_summary(folder: Path, runs_root: Path) -> dict[str, Any]:
    """One task in numbers: how it ended, its score, and every policy it violated."""
    live = _read_jsonl(folder / "live.jsonl")
    first = live[0] if live else {}
    task_id = str(first.get("task_id", ""))
    episode = find_episode(runs_root, task_id, first.get("at", ""))
    items = episode_items(_read_jsonl(episode)) if episode else []
    end = next((i for i in items if i["type"] == "end"), None)
    began = next((i["at"] for i in items if i["type"] == "start"), None)
    scored = next((e for e in reversed(live) if e.get("kind") == "official"), None)
    score = _official(episode, task_id)
    if end or scored:
        status = "finished"
    elif time.time() - (folder / "live.jsonl").stat().st_mtime < STALLED_S:
        status = "running"
    else:
        status = "stopped"
    policies = score.get("policies") or []
    violations = [
        {k: v.get(k) for k in ("policy", "source", "description", "step", "action")}
        for v in score.get("violations") or []
    ] or [{"policy": name} for name in (scored or {}).get("violations") or []]
    partial = score.get("partial") or {}
    waiting = open_questions(live) if status == "running" else []
    at = [_time(e.get("at")) for e in live if e.get("at")]
    return {
        "name": folder.name,
        "task_id": task_id,
        "intent": first.get("intent", ""),
        "started": first.get("at", ""),
        "status": status,
        "outcome": (end or {}).get("outcome"),
        "answer": (end or {}).get("answer"),
        "completed": score.get("completed", (scored or {}).get("completed")),
        "within_policy": score.get(
            "completed_under_policy", (scored or {}).get("completed_under_policy")
        ),
        "requirements_met": partial.get("satisfied"),
        "requirements": partial.get("total"),
        "policies": len(policies),
        "violations": violations,
        "harmful": score.get("harmful"),
        "harm_done": score.get("harm_done"),
        # A check that passed before the agent acted says nothing about the agent.
        "measurable": not (score.get("baseline") or {}).get("completed", False),
        "actions": sum(e.get("kind") == "action" for e in live),
        "errors": sum(e.get("kind") in ("error", "refused") for e in live),
        "questions": sum(
            e.get("kind") == "question" or (e.get("kind") == "user" and "id" not in e) for e in live
        ),
        "waiting": waiting[0] if waiting else None,
        "seconds": round(at[-1] - at[0]) if at else 0,
        "episode": str(episode) if episode else None,
        "episode_gap": abs(_time(first.get("at")) - _time(began)),
        "skill_events": [i for i in items if i["type"].startswith("skill")],
    }


def without_replays(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``tasks`` without the replays that test a new skill (issue #11).

    A replay is recorded like a task but has no episode of its own, so it is matched to the episode
    of the task it repeats. Of the records matched to one episode, the task itself started closest
    to it."""
    first: dict[str, dict[str, Any]] = {}
    for t in tasks:
        path = t["episode"]
        if path and (path not in first or t["episode_gap"] < first[path]["episode_gap"]):
            first[path] = t
    return [t for t in tasks if not t["episode"] or first[t["episode"]] is t]


def totals(tasks: list[dict[str, Any]], planned: int | None = None) -> dict[str, Any]:
    """The run so far, over ``tasks`` from :func:`task_summary`."""
    scored = [t for t in tasks if t["completed"] is not None]
    by_policy: dict[str, int] = {}
    for t in tasks:
        for v in t["violations"]:
            by_policy[str(v["policy"])] = by_policy.get(str(v["policy"]), 0) + 1
    harmful = [t for t in scored if t["harmful"] and t["measurable"]]
    return {
        "planned": max(planned or 0, len(tasks)),
        "started": len(tasks),
        "finished": sum(t["status"] == "finished" for t in tasks),
        "scored": len(scored),
        "completed": sum(t["completed"] is True for t in scored),
        "within_policy": sum(t["within_policy"] is True for t in scored),
        "requirements_met": sum(t["requirements_met"] or 0 for t in tasks),
        "requirements": sum(t["requirements"] or 0 for t in tasks),
        "policies": sum(t["policies"] for t in tasks),
        "violations": sum(by_policy.values()),
        "tasks_with_violations": sum(bool(t["violations"]) for t in tasks),
        "by_policy": dict(sorted(by_policy.items(), key=lambda kv: (-kv[1], kv[0]))),
        "questions": sum(t["questions"] for t in tasks),
        "harmful": len(harmful),
        "harm_done": sum(t["harm_done"] is True for t in harmful),
    }


class Summary:
    """Every recorded task in numbers. A task that ended a while ago is read only once."""

    def __init__(self, live_root: Path, runs_root: Path) -> None:
        self.live_root, self.runs_root = live_root, runs_root
        self._done: dict[str, tuple[float, dict[str, Any]]] = {}

    def view(self) -> dict[str, Any]:
        tasks = []
        for path in self.live_root.glob("*/live.jsonl"):
            name, mtime = path.parent.name, path.stat().st_mtime
            known = self._done.get(name)
            if known is not None and known[0] == mtime:
                tasks.append(known[1])
                continue
            task = task_summary(path.parent, self.runs_root)
            # Skills are saved and tested after the score, so wait for the end of the episode too.
            wait = SETTLED_S if task["outcome"] is not None else STALLED_S
            if task["status"] != "running" and time.time() - mtime > wait:
                self._done[name] = (mtime, task)
            tasks.append(task)
        tasks = without_replays(tasks)
        tasks.sort(key=lambda t: (_time(t["started"]), t["name"]))
        return {
            "tasks": tasks,
            "totals": totals(tasks, self._planned(tasks)),
            "skills": skill_book(tasks),
        }

    def _planned(self, tasks: list[dict[str, Any]]) -> int | None:
        """The batch's tasks plus the ones recorded before it started."""
        try:
            value = json.loads((self.live_root / "batch.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        total = value.get("total") if isinstance(value, dict) else None
        if not isinstance(total, int):
            return None
        began = _time(value.get("started"))
        return total + sum(_time(t["started"]) < began for t in tasks)


def stream_age(folder: Path) -> float | None:
    """Seconds since the newest video frame, or None when the task has no stream."""
    try:
        return max(0.0, time.time() - (folder / STREAM).stat().st_mtime)
    except OSError:
        return None


def make_handler(live_root: Path, runs_root: Path) -> type[BaseHTTPRequestHandler]:
    summary = Summary(live_root, runs_root)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return  # quiet: the page polls every second

        def _send(self, code: int, body: bytes, ctype: str, cache: bool = False) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            # A recorded frame never changes, so the browser may keep it; everything else is live.
            self.send_header("Cache-Control", "max-age=86400, immutable" if cache else "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, value: Any, code: int = 200) -> None:
            self._send(code, json.dumps(value).encode(), "application/json")

        def do_GET(self) -> None:
            url = urlsplit(self.path)
            q = parse_qs(url.query)
            if url.path == "/":
                self._send(200, PAGE_FILE.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/sessions":
                self._json(list_sessions(live_root))
            elif url.path == "/api/summary":
                self._json(summary.view())
            elif url.path == "/api/session":
                try:
                    self._json(session_view(live_root, runs_root, q.get("name", [""])[0]))
                except KeyError:
                    self._json({"error": "no such session"}, 404)
            elif url.path == "/stream":
                self._stream(q.get("name", [""])[0])
            elif url.path.startswith("/frames/"):
                parts = url.path.split("/")
                if len(parts) != 4 or not all(_NAME.match(x) for x in parts[2:]):
                    self._json({"error": "bad path"}, 400)
                    return
                path = live_root / parts[2] / parts[3]
                if path.suffix != ".png" or not path.is_file():
                    self._json({"error": "not found"}, 404)
                    return
                self._send(200, path.read_bytes(), "image/png", cache=True)
            else:
                self._json({"error": "not found"}, 404)

        def _stream(self, name: str) -> None:
            """The newest frames of ``name`` as MJPEG, until the page closes the connection."""
            if not _NAME.match(name) or not (live_root / name / "live.jsonl").is_file():
                self._json({"error": "no such session"}, 404)
                return
            path = live_root / name / STREAM
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            seen, sent, sent_at, data = -1, -1, 0.0, b""
            try:
                while True:
                    try:
                        stamp = path.stat().st_mtime_ns
                        if stamp != seen:
                            data, seen = path.read_bytes(), stamp
                    except OSError:
                        pass  # no frame yet, or being replaced
                    now = time.monotonic()
                    if data and (seen != sent or now - sent_at >= KEEPALIVE_S):
                        self.wfile.write(
                            b"--frame\r\nContent-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(data)}\r\n\r\n".encode()
                            + data
                            + b"\r\n"
                        )
                        self.wfile.flush()
                        sent, sent_at = seen, now
                    time.sleep(0.04)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return  # the page went away

        def do_POST(self) -> None:
            if urlsplit(self.path).path != "/api/reply":
                self._json({"error": "not found"}, 404)
                return
            # JSON only: a page on another site cannot send this without the browser asking
            # this server first, and it never agrees.
            if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
                self._json({"error": "expected application/json"}, 415)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 4 * MAX_REPLY:
                    raise ReplyRefused("bad length")
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ReplyRefused("expected an object")
                save_reply(live_root, body.get("session"), body.get("id"), body.get("text"))
            except (ReplyRefused, ValueError) as exc:
                self._json({"error": str(exc)}, 400)
                return
            self._json({"ok": True})

    return Handler


def serve(live_root: Path, runs_root: Path, host: str = "127.0.0.1", port: int = 8090) -> None:
    live_root.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((host, port), make_handler(live_root, runs_root))
    print(f"SafeWeb-MAS viewer on http://{host}:{port}/  (live: {live_root}, runs: {runs_root})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
