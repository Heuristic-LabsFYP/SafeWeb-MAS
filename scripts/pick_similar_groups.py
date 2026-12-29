"""Pick groups of similar WebArena GitLab tasks, to measure what reusing skills is worth.

    python scripts/pick_similar_groups.py data/webarena/test.raw.json > configs/tasks/<name>.txt

A group is four tasks made from one template ("invite X to Y"). Left out are kinds the agent was
tuned on, every task it was ever run on, and the kinds with fewer than four tasks left. The groups
are drawn at random, whether or not a skill is likely to help. A group's tasks follow each other,
so that a skill learned from one can be used in the next.
"""

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

# As in pick_webarena_tasks.py.
TUNED = {103, 105, 205, 576, 658, 744, 753, 801, 804, 805, 807, 811}
RUN = TUNED | {102, 104, 106, 206, 207, 577}
HELDOUT = Path(__file__).parent.parent / "configs/tasks/webarena-gitlab-heldout.txt"
# Run while skill learning was built: five tasks that create a project.
SKILLS = {475, 476, 477, 478, 479}
GROUPS, SIZE, SEED = 8, 4, 29

tasks = [t for t in json.loads(Path(sys.argv[1]).read_text("utf-8")) if t["sites"] == ["gitlab"]]
ran = RUN | SKILLS
ran |= {int(x.split("/")[-1]) for x in HELDOUT.read_text("utf-8").splitlines() if x[:1] == "w"}
tuned = {t["intent_template_id"] for t in tasks if t["task_id"] in TUNED | SKILLS}
kinds = defaultdict(list)
for t in tasks:
    if t["task_id"] not in ran and t["intent_template_id"] not in tuned:
        kinds[t["intent_template_id"]].append(t["task_id"])
kinds = {k: sorted(v) for k, v in kinds.items() if len(v) >= SIZE}
names = {t["intent_template_id"]: t["intent_template"] for t in tasks}
rng = random.Random(SEED)
print(f"# {GROUPS} groups of {SIZE} similar WebArena GitLab tasks, at random (seed {SEED}) from")
print(f"# {len(kinds)} kinds. None of the tasks was run before; one other task of most kinds was.")
print("# Made by scripts/pick_similar_groups.py. Do not tune the agent on these.")
for k in rng.sample(sorted(kinds), GROUPS):
    print(f"# {k}: {' '.join(names[k].split())}")
    print("\n".join(f"webarena/gitlab/{i}" for i in kinds[k][:SIZE]))
