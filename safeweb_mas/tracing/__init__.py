"""Run tracing, the standard results layout, and loading runs for analysis (issue #6).

::

    from safeweb_mas.tracing import load_run
    run = load_run("runs/dev-smoke/<run_id>")
    for ep in run.episodes():
        print(ep.task_id, ep.outcome, len(ep.llm_calls))
"""

from .events import TRACE_SCHEMA_VERSION, TraceEvent
from .layout import RunLayout
from .loader import Episode, RunRecord, diff_fingerprints, fingerprint, load_run
from .manifest import Manifest, Provenance, collect_provenance
from .tracer import Tracer

__all__ = [
    "TRACE_SCHEMA_VERSION",
    "Episode",
    "Manifest",
    "Provenance",
    "RunLayout",
    "RunRecord",
    "TraceEvent",
    "Tracer",
    "collect_provenance",
    "diff_fingerprints",
    "fingerprint",
    "load_run",
]
