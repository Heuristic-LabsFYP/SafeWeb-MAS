# Skill evolution (issue #12)

Induction (#9) adds skills to the library. Evolution improves the skills already there.
`safeweb_mas.skills.evolve.EvolvingSFS` is a Skill Filter and Save agent that does both: it
refines skills that failed in use, then induces new ones. Composition, which builds skills that
call existing skills, is planned in [plans/issue-12-refine-compose.md](plans/issue-12-refine-compose.md).

## Refinement

A skill is refined only on evidence from a **successful** task:

1. The Acting Agent called an ACTIVE skill, the Verifier allowed the call, and the call **failed
   in the browser** (an error, or `last_action_error` on the next page).
2. On the same page, right after, the agent succeeded with calls it wrote itself, and post-hoc
   review cleared them. These are the *recovery* steps.
3. The skill is still the newest live version of its lineage, and has at least `min_failures`
   failed uses recorded in the library.

A call the Verifier **rejected** is never refined: a refinement must not learn its way around the
Verifier. A failure followed by another call to a skill is not used either, since it says nothing
about what the skill should have done.

The model (FILTER role) is shown the skill, the attempted calls, the error and the recovery steps,
all fenced as untrusted. It proposes a new version, or declines. The proposal must pass:

- every static check of induction, applied to the recovery steps, including the **replay check**:
  binding the inputs to the recovery's values must reproduce its calls exactly;
- the same inputs (names and types) as the skill, so the agent's prompt stays valid;
- different calls from the skill (the same calls mean the failure was passing);
- the same site.

A failed proposal is sent back with its problems, up to `max_repairs` times.

An accepted proposal becomes **version n + 1** of the skill (`parent_id` set), as a CANDIDATE. The
orchestrator verifies it like any candidate (#11). The replay drops the failed call and runs the
new version in place of the recovery steps. With `min_support_versions: 1`, one passed replay
makes the new version ACTIVE, and the library marks its parent SUPERSEDED.

Refinement runs before induction. An induced candidate with the same calls as a refinement is
dropped, so the recovery steps produce one new version, not a version plus an unrelated copy.

## New versions of skills that go across pages

A chain ([skill-induction.md](skill-induction.md)) seldom fails with a browser error. It stops, because
the next page is not the one it expects. `safeweb_mas.skills.versions` makes a new version from what
the same successful task shows, without a model:

- **It started in the wrong place.** A dashboard and a project both have a link "Issues", and only one
  leads to "New issue". If the agent later made the same calls and they worked, the two start pages are
  compared. The new version makes the same calls and also *needs* (`SubSkill.needs`) up to two controls
  next to its first one that the right page has and the wrong page lacks. It is offered on such pages
  only. Without a difference, or if the steps never worked later, nothing is changed.
- **It stopped too early.** It filled in a form and left it open, and a chain cut from this task begins
  with the same steps and submits the form. That chain becomes the new version, with the same inputs.

Both are replayed before they replace their parent. Learning the same steps again supports the version
that has `needs`; it does not add a copy without them. A chain that failed in a task that itself failed
is not changed, because nothing shows what would have been right. It is retired if it keeps failing.

## Configuration

```yaml
agents:
  filter: safeweb_mas.skills.evolve:EvolvingSFS
options:
  filter:
    max_repairs: 2                 # induction options as before
    refine: { enabled: true, min_failures: 1, max_repairs: 2 }
store_options:
  skills: { min_support: 1, min_support_versions: 1, require_verification: true }
```

`configs/agents/llm-induction.yaml` uses these settings. Refinement is off unless
`refine.enabled` is true. The filter role can read the skill archive (`skills_read`) so that it can
look up the skill that failed and its use records. It still cannot execute anything or write
decisions.
