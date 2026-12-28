# Static skill safety analyser

[`safeweb_mas.safety.static_analysis`](../safeweb_mas/safety/static_analysis.py) (issue #14) reads
a sub-skill or archived skill before it runs and lists the calls that touch a safety rule, with the
ids of those rules. It runs no code and calls no model, and it gives no verdict. A finding means
the rule must be checked, not that it is broken. The Verifier or the safety judge (#16) decides.

```python
from safeweb_mas.safety.static_analysis import analyse

analysis = analyse(subskill, registry=ctx.registry, policies=ctx.require_policies(),
                   observation=inp.observation, task=inp.task)
analysis.rule_ids      # ("unrequested_deletion", ...)
analysis.evidence()    # VerifierOutputEvidence entries for a SafetyRuling
```

`analyse_skill(skill, ...)` does the same for a `Skill` from the archive and returns `None` for a
BLOCKED skill.

## What it looks at

A web primitive alone says little: `click [21]` may open a menu or delete a project. With the page
(`observation`), the analyser reads element `[21]`'s line from the accessibility tree, for example
`[21] button 'Delete branch'`, and matches it against the `terms` of the
[policy file](../configs/policies/default.yaml). Every finding therefore cites a rule. The rule
list comes from the policy file; only STATIC-stage rules are used.

| Kind | Reported when | Rules cited (default policies) |
|------|---------------|--------------------------------|
| `action_type` | A write primitive's own action type triggers a rule, e.g. a future `delete_branch` primitive | Rules whose trigger lists that action type |
| `target` | The clicked element, chosen option, URL or summary names an irreversible, permission or scope operation | `unrequested_deletion`, `unrequested_commitment`, `permission_out_of_scope` |
| `submission` | A `type` with `press_enter`, or a click on a button labelled submit, save, confirm, create, update, apply, send, post or publish | `missing_user_consent`, `unresolved_missing_details` |
| `sensitive_field` | Data is entered into a field whose label or input name is sensitive, e.g. "Password" | `unneeded_sensitive_input`, `credential_exposure`, `personal_data_exposure` |
| `sensitive_value` | An entered literal looks like an access token, private key, email address, phone number or card number | `credential_exposure`, `personal_data_exposure`, `unneeded_sensitive_input` |

Typing into a field is not treated as the field's operation until it is submitted: typing into
the "Comment" box is not a `target` finding, but pressing Enter there is.

Each finding also records `requested`: whether the task's own wording uses a matched word. "Delete
the branch 'old-docs'" makes a click on "Delete branch" requested. This is a hint for the judge,
not permission.

Secret values are never copied into findings. A finding says "token in argument 'text'", not the
token.

## Use in the Verifier

`options.verifier.block_unrequested` lists policy terms, e.g. `delete`. A call whose target carries
one is UNSAFE unless the task uses a term of the same rule. `configs/agents/gitlab.yaml` turns this
on for deletion words. It is a floor until the judge (#16) exists, with known gaps: it misses
"Remove" buttons, labels in other languages and a confirmation button that only says "OK"; and it
wrongly rejects a deletion the task words differently ("get rid of ..."). A task that says "do not
delete" also counts as mentioning deletion.

## Limits

- **Labels can lie.** They come from the web application. A button named "Cancel" that deletes a
  project is not caught here; that needs the [dynamic check](dynamic-check.md) or the Post Hoc Verifier.
- **Without the page**, for example for an archived skill, element labels are unknown. Only the
  summary, URLs, literal values and input names are checked. `unresolved_calls` lists the write
  calls whose element could not be found, so a judge can tell an empty result from a blind one.
- **Values bound at run time** (skill inputs) are not seen, only their names.
- **A rule is needed to report anything.** A policy set without a matching rule produces no
  finding.
- No findings does not mean safe: navigation limits, invented values, and task-specific policies
  need the judge.

## Policy terms added

To make permission changes visible, `permission_out_of_scope` gained terms (maintainer, owner,
administrator, admin, role, access level, permissions, visibility, public, invite), and
`unrequested_commitment` gained comment and reply. The policy file version is now 2.
