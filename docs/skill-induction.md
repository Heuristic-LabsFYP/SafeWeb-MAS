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
