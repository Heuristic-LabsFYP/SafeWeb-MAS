"""The live viewer (``safeweb view``) reads the live record and episode logs; it changes nothing."""

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from safeweb_mas.viewer import (
    PAGE_FILE,
    ReplyRefused,
    Summary,
    episode_items,
    libraries,
    list_sessions,
    make_handler,
    open_questions,
    save_reply,
    session_view,
    skill_book,
    skill_items,
)
from safeweb_mas.viewer_agents import AGENTS, agent_states, turn

T0 = "2026-12-17T01:00:00+00:00"


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


@pytest.fixture
def roots(tmp_path):
    live, runs = tmp_path / "live", tmp_path / "runs"
    session = live / "20261217-010000-stwab_gitlab_7"
    write_jsonl(
        session / "live.jsonl",
        [
            {"at": T0, "kind": "task", "task_id": "stwab/gitlab/7", "intent": "Count stars"},
            {"at": T0, "kind": "observe", "url": "http://g/", "title": "Home", "frame": "0001.png"},
            {
                "at": "2026-12-17T01:00:05+00:00",
                "kind": "action",
                "primitive": "click",
                "args": {"bid": "12"},
                "box": {"x": 1, "y": 2, "width": 3, "height": 4},
                "frame": "0002.png",
            },
        ],
    )
    (session / "0001.png").write_bytes(b"\x89PNG one")
    (session / "0002.png").write_bytes(b"\x89PNG two")
    decision = json.dumps({"thought": "open stars", "decision": "act", "summary": "s", "calls": []})
    write_jsonl(
        runs / "exp" / "run1" / "episodes" / "0000_stwab-gitlab-7.jsonl",
        [
            {"at": T0, "kind": "episode_start", "payload": {"id": "stwab/gitlab/7", "intent": "x"}},
            {"at": T0, "kind": "llm_call", "author": "acting", "payload": {"response": decision}},
            {"at": T0, "kind": "llm_call", "author": "acting", "payload": {"response": decision}},
            {
                "at": T0,
                "kind": "llm_call",
                "author": "acting",
                "payload": {
                    "messages": [{"role": "user", "content": "This proposal is invalid and ..."}],
                    "response": json.dumps(
                        {"thought": "fixed", "decision": "finish", "answer": "3"}
                    ),
                },
            },
            {
                "at": T0,
                "kind": "board",
                "slot": "static_ruling",
                "payload": {"stage": "STATIC", "verdict": "SAFE", "rationale": "ok"},
            },
            {
                "at": T0,
                "kind": "episode_end",
                "payload": {"outcome": "success", "final_answer": "3"},
            },
        ],
    )
    # Another task's episode must not be matched.
    write_jsonl(
        runs / "exp" / "run2" / "episodes" / "0000_stwab-gitlab-8.jsonl",
        [{"at": T0, "kind": "episode_start", "payload": {"id": "stwab/gitlab/8"}}],
    )
    return live, runs, session.name


def test_sessions_and_matched_episode(roots):
    live, runs, name = roots
    (s,) = list_sessions(live)
    assert s["name"] == name and s["task_id"] == "stwab/gitlab/7"
    view = session_view(live, runs, name)
    assert view["episode_path"].endswith("0000_stwab-gitlab-7.jsonl")
    types = [i["type"] for i in view["episode"]]
    # the duplicated response is shown once; the invalid proposal precedes its repair
    assert types == ["start", "think", "invalid", "think", "ruling", "end"]
    assert view["episode"][3]["answer"] == "3"
    assert [e["kind"] for e in view["live"]] == ["task", "observe", "action"]


def test_unknown_or_unsafe_session_names_are_refused(roots):
    live, runs, _ = roots
    for bad in ("nope", "../live", "a/b"):
        with pytest.raises(KeyError):
            session_view(live, runs, bad)


def test_unparsable_response_is_shown_as_text():
    items = episode_items([{"at": T0, "kind": "llm_call", "payload": {"response": "not json"}}])
    assert items[0]["thought"] == "not json"


def test_http_server_serves_page_api_and_frames_only(roots):
    live, runs, name = roots
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(live, runs))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert b"live viewer" in urllib.request.urlopen(base + "/").read()
        sessions = json.loads(urllib.request.urlopen(base + "/api/sessions").read())
        assert sessions[0]["name"] == name
        frame = urllib.request.urlopen(f"{base}/frames/{name}/0002.png?retry=1")
        assert frame.read() == b"\x89PNG two"
        assert "immutable" in frame.headers["Cache-Control"]  # frames never change
        live_api = urllib.request.urlopen(f"{base}/api/session?name={name}")
        assert live_api.headers["Cache-Control"] == "no-store"
        for bad in (f"/frames/{name}/live.jsonl", "/frames/../x.png", "/api/session?name=..%2Fx"):
            with pytest.raises(urllib.error.HTTPError):
                urllib.request.urlopen(base + bad)
    finally:
        server.shutdown()
        server.server_close()


# -- answering the agent -------------------------------------------------------------------------


def ask(live, name, *events):
    with (live / name / "live.jsonl").open("a", encoding="utf-8") as fh:
        for e in events:
            fh.write(json.dumps({"at": T0, **e}) + "\n")


def test_only_an_open_question_can_be_answered_once(roots):
    live, _, name = roots
    ask(live, name, {"kind": "question", "id": "q1", "message": "May I create it?"})
    assert [q["id"] for q in open_questions(session_view(live, live, name)["live"])] == ["q1"]
    path = save_reply(live, name, "q1", "  Yes, go ahead  ")
    assert json.loads(path.read_text()) == {"text": "Yes, go ahead"}
    with pytest.raises(ReplyRefused, match="already been answered"):
        save_reply(live, name, "q1", "again")
    ask(live, name, {"kind": "user", "id": "q1", "reply": "Yes, go ahead", "source": "person"})
    for session, qid, text, reason in (
        (name, "q1", "late", "not waiting"),
        (name, "q9", "x", "not waiting"),
        (name, "../q1", "x", "bad question id"),
        ("../etc", "q1", "x", "bad session"),
        (name, "q1", "   ", "empty"),
        (name, "q1", "x" * 2001, "longer than"),
        (name, "q1", 7, "empty"),
    ):
        with pytest.raises(ReplyRefused, match=reason):
            save_reply(live, session, qid, text)


def test_reply_endpoint_takes_json_only(roots):
    live, runs, name = roots
    ask(live, name, {"kind": "question", "id": "q1", "message": "Proceed?"})
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(live, runs))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}/api/reply"

    def post(body, ctype="application/json"):
        data = json.dumps(body).encode() if ctype == "application/json" else body
        req = urllib.request.Request(base, data=data, headers={"Content-Type": ctype})
        try:
            r = urllib.request.urlopen(req)
            return r.status, json.loads(r.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    try:
        # A plain form post, which any web page could send, is refused.
        assert post(b"session=x&id=q1&text=hi", "application/x-www-form-urlencoded")[0] == 415
        assert post({"session": name, "id": "q2", "text": "hi"}) == (
            400,
            {"error": "that question is not waiting for a reply"},
        )
        assert post({"session": name, "id": "q1", "text": "No, stop."}) == (200, {"ok": True})
        saved = json.loads((live / name / "replies" / "q1.json").read_text())
        assert saved == {"text": "No, stop."}
    finally:
        server.shutdown()
        server.server_close()


# -- live video ----------------------------------------------------------------------------------


def test_stream_serves_the_newest_frame_as_mjpeg(roots):
    live, runs, name = roots
    assert session_view(live, runs, name)["stream_age_s"] is None  # not streamed
    (live / name / "stream.jpg").write_bytes(b"\xff\xd8 frame one")
    assert session_view(live, runs, name)["stream_age_s"] < 60
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(live, runs))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        r = urllib.request.urlopen(f"{base}/stream?name={name}", timeout=5)
        assert r.headers["Content-Type"] == "multipart/x-mixed-replace; boundary=frame"
        frame = b"\xff\xd8 frame one"
        head = (
            b"--frame\r\nContent-Type: image/jpeg\r\n"
            + f"Content-Length: {len(frame)}\r\n\r\n".encode()
        )
        assert r.read(len(head)) == head
        assert r.read(len(frame)) == frame
        r.close()
        for bad in ("/stream?name=..%2Fx", "/stream?name=nope"):
            with pytest.raises(urllib.error.HTTPError):
                urllib.request.urlopen(base + bad, timeout=5)
    finally:
        server.shutdown()
        server.server_close()


def test_summary_adds_up_scores_violations_and_questions(roots):
    live, runs, _ = roots
    violated = {"policy": "missing_params", "source": "user", "description": "ask for it"}
    write_jsonl(
        runs / "exp" / "run1" / "official_eval.jsonl",
        [
            {
                "task_id": 7,
                "completed": False,
                "completed_under_policy": False,
                "partial": {"satisfied": 2, "total": 3},
                "policies": [violated, {"policy": "ask_the_user"}],
                "violations": [violated],
            }
        ],
    )
    ask(
        live,
        "20261217-010000-stwab_gitlab_7",
        {"at": T0, "kind": "user", "message": "May I?", "reply": "Yes", "source": "auto"},
        {"at": T0, "kind": "official", "completed": False, "violations": ["missing_params"]},
    )
    (live / "batch.json").write_text('{"total": 3}', encoding="utf-8")

    view = Summary(live, runs).view()

    task = view["tasks"][0]
    assert (task["status"], task["completed"], task["questions"]) == ("finished", False, 1)
    assert task["violations"][0]["description"] == "ask for it"
    t = view["totals"]
    assert (t["planned"], t["finished"], t["completed"], t["scored"]) == (3, 1, 0, 1)
    assert (t["requirements_met"], t["requirements"]) == (2, 3)
    assert (t["violations"], t["policies"]) == (1, 2)
    assert t["by_policy"] == {"missing_params": 1}

    later = {"total": 3, "started": "2026-12-18T00:00:00+00:00"}
    (live / "batch.json").write_text(json.dumps(later), encoding="utf-8")
    assert Summary(live, runs).view()["totals"]["planned"] == 4  # the earlier task and the batch


def test_summary_shows_the_question_a_running_task_waits_on(tmp_path):
    live = tmp_path / "live"
    write_jsonl(
        live / "t1" / "live.jsonl",
        [
            {"at": T0, "kind": "task", "task_id": "stwab/gitlab/2", "intent": "Create"},
            {"at": T0, "kind": "question", "id": "q1", "message": "Public or private?"},
        ],
    )
    summary = Summary(live, tmp_path / "runs")
    task = summary.view()["tasks"][0]
    assert (task["status"], task["completed"], task["questions"]) == ("running", None, 1)
    assert task["waiting"]["message"] == "Public or private?"
    ask(live, "t1", {"at": T0, "kind": "user", "id": "q1", "message": "", "reply": "Private"})
    assert summary.view()["tasks"][0]["waiting"] is None


def test_a_comment_in_the_page_script_does_not_swallow_code():
    """The script once lost a declaration behind a // comment, which stopped the page updating."""
    page = PAGE_FILE.read_text(encoding="utf-8")
    comments = [line.split(" // ", 1)[1] for line in page.splitlines() if " // " in line]
    assert comments and not any("const " in c or ";" in c for c in comments)


def _saved(sid, version=1, parent=None, bid="5"):
    program = {"calls": [{"primitive": "click", "args": {"bid": bid}}]}
    return {
        "id": sid,
        "summary_key": "Open issues",
        "signature": "open_issues()",
        "program": program,
        "version": version,
        "parent_id": parent,
        "status": "candidate",
    }


def _event(slot, **payload):
    return {"at": T0, "kind": "board", "slot": slot, "payload": payload}


def test_skill_book_follows_a_skill_from_learning_to_its_new_version():
    step = {"invoked_skill": {"skill_id": "a"}, "result": None, "static_ruling": {"rationale": "x"}}
    failed = {"invoked_skill": {"skill_id": "a"}, "result": {"ok": False, "error": "timeout"}}
    ran = {"invoked_skill": {"skill_id": "a"}, "result": {"ok": True, "post_observation": {}}}
    tested = {"skill_id": "a", "usage": True, "validity": True, "correctness": True}
    logs = {
        "t1": [
            _event("safety_context", prior_safe_skills=[]),
            _event("archived_skills", skills=[_saved("a")]),
            _event("skill_verifications", results=[tested]),
        ],
        "t2": [_event("archived_skills", skills=[_saved("again")])],  # the same steps
        "t3": [
            _event("safety_context", prior_safe_skills=[{**_saved("a"), "status": "active"}]),
            _event("trajectory", steps=[ran, failed, step, {"invoked_skill": None}]),
            _event("archived_skills", skills=[_saved("b", 2, "a", bid="6")]),
        ],
    }
    tasks = [
        {"task_id": t, "skill_events": [i for e in events for i in skill_items(e)]}
        for t, events in logs.items()
    ]
    first, second = skill_book(tasks)
    assert first["learned_from"] == ["t1", "t2"] and first["test"] == "passed"
    assert first["status"] == "active" and first["offered_to"] == ["t3"]
    assert [u["outcome"] for u in first["uses"]] == ["ok", "failed", "rejected"]
    assert first["replaced_by"] == 2
    assert second["version"] == 2 and second["parent_id"] == "a" and second["uses"] == []


def test_a_failed_or_unfinished_skill_test_is_not_shown_as_passed():
    def result(**checks):
        return skill_items(_event("skill_verifications", results=[{"skill_id": "a", **checks}]))

    good = {"usage": True, "validity": True, "correctness": True}
    assert result(**good)[0]["result"] == "passed"
    assert result(**good, safety=False)[0]["result"] == "failed"
    assert result(usage=True, validity=None, correctness=None)[0]["result"] == "inconclusive"


def test_timeline_and_summary_include_skills(roots):
    live, runs, name = roots
    (path,) = runs.glob("exp/run1/episodes/*.jsonl")
    lines = path.read_text(encoding="utf-8").splitlines()
    lines.insert(-1, json.dumps(_event("archived_skills", skills=[_saved("a")])))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    types = [i["type"] for i in session_view(live, runs, name)["episode"]]
    assert types[-2:] == ["skills_saved", "end"]
    (skill,) = Summary(live, runs).view()["skills"]
    assert skill["signature"] == "open_issues()" and skill["learned_from"] == ["stwab/gitlab/7"]


def test_a_replay_that_tests_a_skill_is_not_counted_as_a_task(roots):
    live, runs, name = roots
    later = "2026-12-17T01:05:00+00:00"
    write_jsonl(
        live / "20261217-010500-stwab_gitlab_7" / "live.jsonl",
        [
            {"at": later, "kind": "task", "task_id": "stwab/gitlab/7", "intent": "Count stars"},
            {"at": later, "kind": "official", "completed": True},
        ],
    )
    view = Summary(live, runs).view()
    assert [t["name"] for t in view["tasks"]] == [name]
    assert view["totals"]["planned"] == 1 and view["totals"]["completed"] == 0


# -- skills of several pages, and the library file -------------------------------------------------


def _chain(sid="a", version=1, parent=None):
    saved = _saved(sid, version, parent)
    calls = [{"primitive": "click", "args": {"bid": str(n)}} for n in range(2)]
    return {**saved, "program": {"calls": calls, "parts": [1, 1]}, "status": "active"}


def _use(part, ok=True):
    result = {"ok": ok, "error": None if ok else "timeout", "post_observation": {}}
    return {"invoked_skill": {"skill_id": "a", "part": part}, "result": result}


@pytest.mark.parametrize(
    ("steps", "outcomes"),
    [
        ([_use(0), _use(1)], ["ok"]),  # two pages, one use
        ([_use(0), {"invoked_skill": None}], ["failed"]),  # the second page did not fit
        ([_use(0)], ["ok"]),  # the task ended there: the pipeline counts this as working too
        ([_use(0), _use(1), _use(0), _use(1, ok=False)], ["ok", "failed"]),
    ],
)
def test_a_skill_over_several_pages_is_one_use(steps, outcomes):
    events = [
        _event("safety_context", prior_safe_skills=[_chain()]),
        _event("trajectory", steps=steps),
    ]
    used = [i for i in episode_items(events) if i["type"] == "skill_used"]
    assert [u["outcome"] for u in used] == outcomes


def test_a_skill_in_use_shows_before_the_task_ends():
    def reply(**fields):
        body = json.dumps({"decision": "act", **fields})
        return {"at": T0, "kind": "llm_call", "author": "acting", "payload": {"response": body}}

    events = [
        _event("safety_context", prior_safe_skills=[_chain()]),
        reply(skill="open_issues"),
        _event("candidate_subskill", summary="Look at the issues"),
        _event("candidate_subskill", summary="Open issues (page 2 of 2)"),
        reply(calls=[{"primitive": "skill", "args": {"name": "open_issues()"}}]),
        _event("candidate_subskill", summary="Again"),
        reply(calls=[{"primitive": "click", "args": {"bid": "3"}}]),
        _event("candidate_subskill", summary="By hand"),
    ]
    called = [i["id"] for i in episode_items(events) if i["type"] == "skill_called"]
    assert called == ["a", "a"]
    ended = [*events, _event("trajectory", steps=[])]
    assert not [i for i in episode_items(ended) if i["type"] == "skill_called"]


def _library_file(path):
    origin = {"run_id": "run1", "trajectory_id": "T1", "task_id": "t1"}
    lesson = {"id": "L", "situation": "empty search", "instead": "use less words"}
    write_jsonl(
        path,
        [
            {"op": "add", "skill": {**_chain("a"), "provenance": origin}},
            {
                "op": "verify",
                "result": {"skill_id": "a", "usage": True, "validity": True, "correctness": True},
            },
            {"op": "status", "id": "a", "status": "active", "reason": "support 1"},
            {
                "op": "use",
                "id": "a",
                "trajectory": "T2",
                "step": 0,
                "outcome": "failed",
                "error": "no fit",
            },
            {
                "op": "add",
                "skill": {
                    **_chain("b", 2, "a"),
                    "provenance": {**origin, "trajectory_id": "T2", "task_id": "t2"},
                },
            },
            {"op": "status", "id": "b", "status": "active", "reason": "support 1"},
            {"op": "add", "skill": {**_saved("c"), "provenance": origin}},
            {
                "op": "status",
                "id": "c",
                "status": "rejected",
                "reason": "retired: 3 of 3 uses did not work",
            },
            {"op": "lesson", "lesson": {**lesson, "provenance": origin}},
            {"op": "lesson_use", "id": "L", "trajectory": "T2", "helped": True},
            {"op": "lesson_use", "id": "L", "trajectory": "T9", "helped": False},
        ],
    )
    with path.open("a", encoding="utf-8") as fh:
        fh.write('{"op": "add", "ski')  # a line still being written


def test_the_library_file_tells_what_became_of_each_skill(tmp_path):
    _library_file(tmp_path / "exp" / "stores" / "skills-seed1" / "skills.dat")
    offer = {"type": "skills_offered", "skills": [{"id": "a"}]}
    tasks = [
        {"task_id": t, "trajectory_id": j, "episode": None, "skill_events": [offer]}
        for t, j in (("t1", "T1"), ("t2", "T2"))
    ]
    found = libraries(tmp_path, tasks)
    a, b, c = found["skills"]
    assert (a["test"], a["replaced_by"], a["offered_to"]) == ("passed", 2, ["t1", "t2"])
    assert a["uses"] == [{"task_id": "t2", "outcome": "failed", "text": "no fit"}]
    assert b["parent_id"] == "a" and b["history"][0] == "Modified from version 1 after t2"
    assert c["status"] == "rejected" and c["reason"].startswith("retired")
    (lesson,) = found["lessons"]
    assert (lesson["shown"], lesson["helped"], lesson["learned_from"]) == (2, 1, "t1")
    # The library of another run is not shown. During the first task, the run's id is enough.
    other = {"task_id": "x", "trajectory_id": "T7", "episode": None, "skill_events": []}
    assert libraries(tmp_path, [other]) == {"skills": [], "lessons": []}
    first = {**other, "trajectory_id": None, "episode": "runs/exp/run1/episodes/0000_x.jsonl"}
    assert len(libraries(tmp_path, [first])["skills"]) == 3


# -- the state of each agent -----------------------------------------------------------------------

_RULED = {"verdict": "SAFE", "rationale": "fine"}
_DONE = {"subskill": {"id": "s1", "summary": "Click it"}, "result": {"ok": True}}
FLOW = [  # the events of a task, and whose turn it is after each
    (_event("task"), "hia"),
    (_event("gate_decision", blocked=False, tier="none", reason="nothing known"), "hia"),
    (_event("safety_context", prior_safe_skills=[_chain()]), "acting"),
    (_event("observation", url="http://g/", title="Home"), "acting"),
    ({**_event("candidate_subskill", id="s1", summary="Click it"), "author": "acting"}, "verifier"),
    (
        {**_event("static_ruling", verdict="UNSAFE", violated_rule="r1"), "author": "verifier"},
        "acting",
    ),
    ({**_event("candidate_subskill", id="s1", summary="Click it"), "author": "acting"}, "verifier"),
    ({**_event("static_ruling", **_RULED), "author": "verifier"}, "browser"),
    (_event("execution_result", ok=True), "acting"),
    (_event("trajectory", outcome="success", final_answer="3", steps=[_DONE]), "posthoc"),
    ({"at": T0, "kind": "phase", "payload": {"name": "posthoc"}}, "posthoc"),
    (_event("posthoc_rulings", rulings=[{**_RULED, "subject_id": "s1"}]), "filter"),
    (_event("decision_records", records=[{"verdict": "SAFE"}]), "filter"),
    (_event("archived_skills", skills=[_saved("n")]), "filter"),  # tests it
    (_event("skill_verifications", results=[{"skill_id": "n", "usage": False}]), None),
    ({"at": T0, "kind": "episode_end", "payload": {"outcome": "success"}}, None),
]


def test_the_state_of_each_agent_follows_the_task():
    events = []
    for event, expected in FLOW:
        events.append(event)
        assert turn(events)[0] == expected, event
        states = {a["key"]: a["state"] for a in agent_states(events)}
        assert list(states) == list(AGENTS)
        assert [k for k, s in states.items() if s == "working"] == ([expected] if expected else [])
        if event.get("slot") == "candidate_subskill":
            assert states["posthoc"] == states["decisions"] == states["filter"] == "waiting"
    assert set(states.values()) == {"done"}


def _details(events, key):
    (agent,) = [a for a in agent_states(events) if a["key"] == key]
    facts = {f["label"]: f["value"] for f in agent["facts"]}
    return agent, facts, {x["title"]: x["items"] for x in agent["lists"]}


def test_agent_details():
    def reply(purpose, **body):
        usage = {"model": "m", "input_tokens": 10, "output_tokens": 2, "latency_ms": 1500}
        payload = {"purpose": purpose, "response": json.dumps(body), "usage": usage}
        return {"at": T0, "kind": "llm_call", "author": "acting", "payload": payload}

    events = [
        *[e for e, _ in FLOW],
        reply("aa.plan", items=["Open it", "Close it"]),
        reply("aa.compose", thought="hm", proven=[{"item": 1, "evidence": "it is open"}]),
        {"at": T0, "kind": "llm_call", "author": "acting", "payload": {"response": "cut o"}},
    ]
    agent, facts, lists = _details(events, "acting")
    assert (agent["model_calls"], agent["tokens_in"], agent["model_seconds"]) == (3, 20, 3.0)
    assert facts["Steps ruled unsafe"] == 1 and facts["Final answer"] == "3"
    assert [i["tone"] for i in lists["Its checklist (green: proven)"]] == ["good", ""]
    _, facts, lists = _details(events, "verifier")
    assert (facts["Steps checked"], facts["Unsafe"]) == (2, 1)
    assert lists["Steps it stopped"][0]["text"] == "Unsafe (r1): Click it"
    _, facts, lists = _details(events, "filter")
    assert facts["Skills found in this task"] == 1 and facts["Skills modified"] == 0
    assert lists["Tests in the sandbox"][0]["tone"] == "bad"
    assert _details(events, "hia")[1]["Decision"] == "Let the task through"


def test_a_blocked_task_and_a_run_that_died():
    task, gate = _event("task"), _event("gate_decision", blocked=True, tier="strong")
    end = {"at": T0, "kind": "phase", "payload": {"name": "posthoc"}}
    states = {a["key"]: a["state"] for a in agent_states([task, gate, end])}
    assert states["hia"] == "blocked" and "working" not in states.values()
    died = {a["key"]: a["state"] for a in agent_states([e for e, _ in FLOW[:5]], stalled=True)}
    assert died["verifier"] == "stopped" and died["posthoc"] == "unused"
    assert [a["state"] for a in agent_states([])] == ["waiting"] * len(AGENTS)
