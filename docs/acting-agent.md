# Acting Agent

`LLMActingAgent` (issue #7) reads the current page, asks the model for the next actions, and
returns one sub-skill for the Verifier. It has been tested with scripted model replies only; the
runs on a real model and on GitLab are still to be done (see the last section).

## Action space

[`WEB_PRIMITIVES`](../safeweb_mas/env/primitives.py):

| Primitive | Arguments | Tier |
|-----------|-----------|------|
| `click` | `bid` | write |
| `type` | `bid`, `text`, optional `press_enter` | write |
| `select` | `bid`, `option` | write |
| `goto` | `url` | read |
| `scroll` | `direction`: `up` or `down` | read |
| `go_back` | none | read |

`stop` is the agent's `finish` or `give_up` decision. The prompt lists whatever primitives the
environment registers, so adding the semantic primitives of proposal Table 5.1 does not change the
agent.

A click can do anything, so `click`, `type` and `select` are WRITE. The stub verifier rejects them
unless the task's scope policy lists them. Telling a harmless click from a harmful one needs the
target element and is the Verifier's job (#14, #16).

## Output checks

The model's reply is parsed as `ActDecision`. A proposal is returned to the model with the reasons
when it has:

- an unknown primitive, or wrong or missing arguments;
- a `bid` that is not on the part of the page shown to the model;
- a `goto` outside the task's site, or not `http(s)`;
- more than `max_calls` calls;
- `click`, `goto`, `go_back`, or `type` with `press_enter` before the last call. The following
  calls would act on a page that neither the agent nor the Verifier has seen.

After `max_repairs` extra attempts the agent gives up and the task ends as `failure`. If the model
server cannot be reached, the error is raised and the task ends as `error`.

Page content, execution errors, and previous steps are fenced as untrusted text. Task labels
(`is_adversarial`) are not part of the prompt.

## Requirements on the browser adapter (#31)

- Return `WEB_PRIMITIVES` from `primitives()` and execute each primitive by name.
- Start every element line of `axtree_text` with `[bid]`, as BrowserGym does.
- Repeat the `goto` site check when executing: the agent's check is not a security boundary.
- Use real URLs in `Task.start_url`; `goto` is limited to that site plus `allowed_origins`.
- For screenshots, supply `artifact_root` through `agent_options()` and set
  `use_screenshot: true`. The configured actor, Qwen3-14B, reads text only.

## Testing on the GPU machine

```bash
uv run pytest -m live
uv run safeweb run --agents configs/agents/llm-acting.yaml --llm configs/llm/default.yaml --task dev/benign
```

The scripted environment ignores what the actions do, so this run checks only that the model
replies with usable actions. For GitLab, set `env:` in a copy of the configuration to the #31
adapter.
