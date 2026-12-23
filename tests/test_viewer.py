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
    list_sessions,
    make_handler,
    open_questions,
    save_reply,
    session_view,
)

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
