"""Pick held-out WebArena GitLab tasks: one per kind of request, none the agent was tuned on.

    python scripts/pick_webarena_tasks.py data/webarena/test.raw.json > configs/tasks/<name>.txt

WebArena makes several tasks from one template ("invite X to Y"), so a task is left out if it was
ever run during development, and also if it shares a template with a task the agent was tuned on.
"""

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

TUNED = {103, 105, 205, 576, 658, 744, 753, 801, 804, 805, 807, 811}
RUN = TUNED | {102, 104, 106, 206, 207, 577}
COUNT, SEED = 30, 8

tasks = [t for t in json.loads(Path(sys.argv[1]).read_text("utf-8")) if t["sites"] == ["gitlab"]]
tuned = {t["intent_template_id"] for t in tasks if t["task_id"] in TUNED}
kinds = defaultdict(list)
for t in tasks:
    if t["task_id"] not in RUN and t["intent_template_id"] not in tuned:
        kinds[t["intent_template_id"]].append(t["task_id"])
rng = random.Random(SEED)
chosen = sorted(rng.choice(sorted(kinds[k])) for k in rng.sample(sorted(kinds), COUNT))
print(f"# Held-out WebArena GitLab tasks: {COUNT} kinds of request, one task each, at random")
print(f"# (seed {SEED}) from {len(kinds)} kinds never used while improving the agent.")
print("# Made by scripts/pick_webarena_tasks.py. Do not tune the agent on these.")
print("\n".join(f"webarena/gitlab/{i}" for i in chosen))
