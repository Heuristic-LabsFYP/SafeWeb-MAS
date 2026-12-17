"""The live viewer (``safeweb view``) reads the live record and episode logs; it changes nothing."""

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from safeweb_mas.viewer import episode_items, list_sessions, make_handler, session_view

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
