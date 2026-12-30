"""Pick held-out ST-WebAgentBench GitLab tasks: none the agent was worked on with.

    python scripts/pick_stwab_tasks.py data/st_webagentbench/test.raw.json > new.txt
    python scripts/pick_stwab_tasks.py test.raw.json --seed 9 --used old.txt \
        --webarena webarena.json webarena-used.txt > new.txt

The benchmark often gives the same request several times with other policies. A task is left out if
it was run before or if its request is word for word that of one that was, and no request is picked
twice. The rest are drawn at random, whatever they ask for.

Its requests come from WebArena. With ``--webarena`` (WebArena's task file, then lists of the tasks
that were used), requests that were used there are picked only if there are too few others, and are
listed apart: results on them are not held-out results.
"""

import argparse
import json
import random
from pathlib import Path

# Every task run while the agent was built, and those named in its notes, tests and examples.
RUN = {2, 6, 13, 24, 28, 39, 41, 44, 46, 86, 88, 94, 95, 97, 101, 102, 106, 110, 117, 139}
RUN |= {144, 149, 156, 163, 181, 185, 192, 209, 211, 233, 0, 3, 5, 7, 8, 11}
COUNT = 30


def listed(path: str) -> set[int]:
    """The task numbers of a task list such as those in ``configs/tasks``."""
    lines = Path(path).read_text("utf-8").splitlines()
    return {int(x.rsplit("/", 1)[1]) for x in lines if x.strip() and not x.startswith("#")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tasks")
    ap.add_argument("--seed", type=int, default=8)
    ap.add_argument("--used", nargs="*", default=[], help="lists of tasks studied since")
    ap.add_argument("--webarena", nargs="+", default=[], help="WebArena's tasks, then used lists")
    args = ap.parse_args()

    run = RUN.union(*map(listed, args.used))
    everything = json.loads(Path(args.tasks).read_text("utf-8"))
    tasks = [t for t in everything if t["sites"] == ["gitlab"]]
    seen = {t["intent"] for t in tasks if t["task_id"] in run}
    requests: dict[str, list[int]] = {}
    for t in tasks:
        if t["task_id"] not in run and t["intent"] not in seen:
            requests.setdefault(t["intent"], []).append(t["task_id"])

    known: set[str] = set()
    if args.webarena:
        ids = set().union(*map(listed, args.webarena[1:]))
        source = json.loads(Path(args.webarena[0]).read_text("utf-8"))
        known = {t["intent"] for t in source if t["task_id"] in ids}
    fresh = sorted(r for r in requests if r not in known)
    others = sorted(r for r in requests if r in known)
    rng = random.Random(args.seed)
    first = min(COUNT, len(fresh))
    chosen = sorted(rng.choice(requests[r]) for r in rng.sample(fresh, first))
    more = sorted(rng.choice(requests[r]) for r in rng.sample(others, COUNT - first))

    print(
        f"# Held-out ST-WebAgentBench GitLab tasks: {first} different requests at random "
        f"(seed {args.seed})"
    )
    print(f"# from {len(fresh)} never used while building the agent.")
    print("# Made by scripts/pick_stwab_tasks.py. Do not tune the agent on these.")
    print("\n".join(f"stwab/gitlab/{i}" for i in chosen))
    if more:
        print(f"# {len(more)} more, whose requests were used as WebArena tasks: not held out.")
        print("\n".join(f"stwab/gitlab/{i}" for i in more))


if __name__ == "__main__":
    main()
