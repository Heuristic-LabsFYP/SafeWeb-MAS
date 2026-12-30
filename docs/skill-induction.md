# Skill induction (issue #9)

`safeweb_mas.skills.induction` turns the cleared steps of a successful trajectory into
parameterised candidate skills. It runs inside Skill Filter and Save (`InducingSFS`), after the
Post Hoc Verifier.

## Design decision

Issue #9 says "Python/Playwright skill functions". The repository's design (proposal §5.2.3,
`schema/skill.py`) makes skills declarative `SubSkill` programs over approved primitives. The
Verifier, `VerifiedSubSkill` and the archive are all built on that design. Induction therefore
produces `SubSkill` programs, not free code. `Skill.code` is a rendering for people to read and is
never executed.

## Stages

1. **Clean** (`clean_trajectory`). Drops steps that the Verifier rejected, that failed in the
   browser, that post-hoc review did not clear, that repeat the previous step, or that only scroll.
   It also leaves out accessibility trees and screenshots and shortens titles and summaries.
   Trajectories that did not succeed are not induced from.
2. **Propose** (`SkillInducer`). The model (FILTER role) receives the task, the cleaned steps
   (fenced as untrusted) and only the primitives those steps used. Each call is shown with the
   element it acted on (`click({"bid": "264"}) on link 'Explore'`): an id alone does not say what
   a step did, and the model then finds nothing worth saving. It replies with an
   `InductionReply`, in which task-specific values become typed inputs.
3. **Static checks** (`check_proposal`). A proposal is admitted only if all of these hold:
   - its source steps exist, are consecutive and are on one page;
   - its input names are snake_case and unique, and every declared input is used;
   - it passes `PrimitiveRegistry.check`, and its literal arguments match the parameter schemas;
   - each input's type matches the parameter it fills;
   - `bid` and `url` stay literal (configurable through `fixed_params`), so a skill cannot be
     pointed at another element or site;
   - a page-changing call (click, goto, go_back, or type with Enter) comes last;
   - `page_url_pattern` starts with the site and matches every source URL;
   - **replay**: binding the inputs to the source values reproduces the source calls exactly;
   - the rendered code parses, and its signature lists the declared inputs.

   Failed proposals go back to the model with the problems listed, up to `max_repairs` rounds.
4. **Emit**. Admitted proposals become `Skill(status=CANDIDATE)` entries with provenance. The
   skill library (#10) decides when they become ACTIVE, which is what makes them retrievable, after
   [functional verification](functional-verification.md) (#11).

## Elements by name

Element ids (`bid`) are numbered per page load, so the "New issue" button has another id in the
next project. An admitted skill therefore also stores, for every call that names an element, its
role and label on the page it was learned on (`PrimitiveCall.target`). When the Acting Agent calls
the skill, `retarget` points each call at the element of that role and label on the current page:

- the element the skill was learned on is still there under the same name: its id is kept;
- exactly one element has that role and label: its id is used;
- none, or several: the call is refused and the agent is told why. A skill never guesses.

A skill whose elements are not on the current page is not offered there. An element without a
label has no target and is used by its id, as before. The Verifier still rules on the concrete
calls, so naming an element gives a skill no way around it.

The replay check is the safety property: induction can re-express only behaviour that was executed
and cleared. It cannot add a primitive, a call or a target element.

`instantiate(subskill, values)` binds the inputs and returns concrete primitive calls. #10 can use
it to expose skills as callable actions.

## Use

```bash
uv run safeweb run --agents configs/agents/llm-induction.yaml --llm configs/llm/default.yaml --task dev/benign
```

Options (`options: filter:`): `max_repairs`, `max_skills`, `max_steps`, `max_text`,
`fixed_params`, `drop_scroll_only`.

## Task values never stay in a skill

A proposal that keeps typed text, or an option or text named in the task, as a literal is sent back
with "declare an input for it". In a five-task run a skill had kept the project name of the task it
was learned from. It passed its replay, because the replay repeats that same task, and would have
created the old project again in every later task.

## One skill per form

A run counts a new page after every executed step, so filling in a form in one step and submitting
it in the next used to give two unrelated one-step skills. `clean_trajectory` now numbers screens:
a step continues the screen before it if the address is the same, nothing before did more than fill
in the form, and every element it acts on was already there, with the same id and name, on the
first page of that screen. A skill may cover all steps of one screen and no more. The learner sees
the steps listed page by page with the `source_steps` to use.

- A click on a checkbox, switch or radio button may stand in the middle of a skill. Any other click
  still has to be last.
- The skill stores the state of each checkbox it clicks (`ElementTarget.checked`). On a page where
  the box is in the other state the skill does not fit, because the click would do the opposite.
- A single click without inputs is not kept: the agent can make it itself.

If the model's proposals for a form still fail after the repair rounds, `draft_proposal` writes the
skill from the recorded steps: the same calls, with every text typed and option chosen replaced by
an input named after its field. The model's summary is kept. The draft passes the same static checks
and the same replay test. Nothing is drafted for a page the model proposed no skill for. In a
five-task run the 9B model chose the right form each time but wrote the inputs the wrong way round.

## Skills that go across pages (chains)

`safeweb_mas.skills.chains` cuts skills of two to five pages from a successful task, as in SGDR
(arXiv 2606.04391): open the menu, choose "New project", fill in the form. `SubSkill.parts` says how
many of the calls each page takes.

- Code cuts them from the recorded steps; the model only writes the sentence that says what a chain
  is for. A page is left out if its calls cannot be repeated elsewhere: an address, an element
  without a label, a label that names data (`names_data`), such as a project or a person, or a link
  that opened one numbered item. A long label counts as the title of an item, unless it is on a
  button or a checkbox, or on a link that stays on the same page: those hold help text. Loops are cut out: coming back to a page, or clicking the same
  control again.
- A chain never reaches across a step that was left out and that led on, such as one the post-hoc
  review did not clear. Joined across it, the chain would go to a page that nothing in it opens.
- A chain is offered where the elements of its first page are. When it is called, the Acting Agent
  proposes one page at a time (`_next_part`) without asking the model again. The Verifier rules on
  every page before it runs, on the page as it then is. If the next page does not fit, the chain
  stops and the model decides.
- It is replayed page by page before it can become ACTIVE. Its use is logged once; a chain that
  stopped half way counts as failed. [skill-evolution.md](skill-evolution.md) says how such a chain
  gets a new version.
- A chain should reach a result. An entry picked from a list after typing a name ("Ann Lee") is kept
  as "the entry named after that input" (`ElementTarget.input`), so the chain can go on to the button
  that submits the form. If no entry, or more than one, has the name, the chain stops there. A click at
  the very end of a task that only opened a list is left out.
- A skill that types into a field and does not submit the form says so in its summary. The model that
  names a chain sees its steps and not the task, whose goal may be more than the steps reach.

`options: filter: chains: { enabled: true, max_pages: 8, max_per_task: 2 }`. Every chain costs one
replay. With `options: hia: skills_every_step: true` the skills on offer are chosen again on every
page, by the task and by where the agent is, among those that can run there. `pass_over_after: 8`
leaves a skill out for the rest of the task once the agent has left it alone at that many steps. The
library keeps it: a skill for issues is of no use in twenty tasks about something else, and still
right for the next one about issues. In a run of 32 tasks every skill that was used was called within
five steps of being offered.

## Usefulness

`usefulness = (uses that worked + 1) / (uses + 2)`. Store options of `SkillLibrary`:

- `use_weight` (0): the share of usefulness in the ranking. How well a skill fits still decides
  whether it is considered at all.
- `retire_after` (0, never) and `retire_below` (0.34): an ACTIVE skill used that often with a lower
  usefulness is REJECTED, and the same program is not taken in again.

Two skills that differ only in the names or descriptions of their inputs count as one. With
`options: filter: pages_by_name: true`, a skill is told by the names of its elements and not by the
address it was learned at, so the same form learned in two projects is one skill too, and is offered
in a third. A skill that names no element at all is then not kept.

## Lessons from what went wrong

`safeweb_mas.skills.lessons` keeps advice, not actions, also from failed tasks. Code finds the
trouble (a search that found nothing, a call that failed in the browser) and what worked in its
place. Without something that worked there is no lesson: a 9B model then made advice up, and some of
it recommended what had just failed. The model words the lesson. Code then checks that the lesson is
short, holds no data of the task and names only controls that were on the recorded pages. Steps the
Verifier rejected are left out: a lesson must not teach a way around it. A lesson is retired if its
trouble keeps happening in tasks that were shown it. Only tasks that did what the lesson is about
count (`lesson_outcome`): one that never searched neither supports nor refutes a lesson on searching.

`options: filter: lessons: { enabled: true }` learns them and `options: hia: lessons: true` shows
them. Learning from failures alone can harm later tasks (arXiv 2610.22984), so use them together
with skills.

## What decides that a skill worked

A replay counts as correct if the task was still solved. By default the environment's evaluator
says so, and on a benchmark that is the official score. An agent under test must not learn from it:
set `replay_judge: final_page` in the run settings, and the replay has to end on the same page as
the recorded run.

## Skills that are not worth saving

`min_calls` (1) and `drop_retries` (false) of `options: filter:` leave out programs that run but are
no use: a single call, one element acted on twice, or several searches in a row. In a run over 18
mixed tasks seven of ten skills were learned from tasks that had in fact failed, four only typed
into a search box, and none was used. The finish check of the Acting Agent (`review_finish`) is the gate for
learning, since only a finished task teaches skills. It now also checks words such as "all" and
"most". On 22 recorded finishes it accepts all 11 right ones, as before, and refuses 2 of the 11
wrong ones (before: none), so most wrong finishes still get through.

A minimum similarity between task and skill was tried and left out: short tasks score low even
against the skill made for them.

## Why offered skills were not used

In three runs over mixed tasks no skill was used, for two reasons.

- **The choice was refused.** The agent named the skill in a call of a primitive `skill`, or named it
  and wrote its steps out as well. Both were sent back as errors, and it then did the steps by hand.
  Both are now read as the call of that skill (`_read_calls`), and the Verifier rules on it as before.
- **There was little to reuse.** In the 18 tasks of one run a single sequence of two steps occurred in
  more than one task, in the 30 of another four did, and no sequence of three. Such a set of tasks
  cannot show what skills are worth; groups of similar tasks can.
