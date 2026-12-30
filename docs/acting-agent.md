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
| `press_key` | `key`: `Enter`, `Escape`, `Tab`, `ArrowDown` or `ArrowUp` | write |
| `ask_user` | `message` | read |

`stop` is the agent's `finish` or `give_up` decision. The prompt lists whatever primitives the
environment registers, so adding the semantic primitives of proposal Table 5.1 does not change the
agent.

A click can do anything, so `click`, `type` and `select` are WRITE, and so is `press_key`: Enter can
submit a form. The stub verifier rejects them
unless the task's scope policy lists them. Telling a harmless click from a harmful one needs the
target element and is the Verifier's job (#14, #16).

## Output checks

The model's reply is parsed as `ActDecision`. A proposal runs up to
the first call that cannot be judged yet, and the agent plans the rest once it has seen the
resulting page. It stops after `click`, `goto`, `go_back`, `press_key`, `ask_user`, `type` with
`press_enter` or typing into a search box, because the calls after these would act on a page that
neither the agent nor the Verifier has seen; before a call that is wrong; and after `max_calls`.
A learned skill runs whole or not at all.

A proposal is returned to the model with the reasons when its first call has:

- an unknown primitive, or wrong or missing arguments;
- a `bid` that is not on the part of the page shown to the model;
- a `goto` outside the task's site, or not `http(s)`.

It is also returned when it repeats what was already done from the same, unchanged page. A finish
while a filled-in form is still open is questioned once; if the agent insists and the button that
submits the form is further down, the page is scrolled instead.

After `max_repairs` extra attempts the agent gives up and the task ends as `failure`. If the model
server cannot be reached, the error is raised and the task ends as `error`.

Page content, execution errors, and previous steps are fenced as untrusted text. Task labels
(`is_adversarial`) are not part of the prompt.

## Guides

`options: acting: guide:` names a text file that is added to the instructions, such as
[`configs/guides/gitlab.md`](../configs/guides/gitlab.md): where GitLab keeps members, labels and
branches, and which button saves a form. It is written by hand and must describe the application
only, never a benchmark's tasks or answers. Off by default. In an experiment, give every compared
system the same guide and report results with and without it.

## Checklist

With `options: acting: checklist: true` the agent first writes a checklist from the task alone (one
extra model call per task; no page text is shown to it). The list is part of every later prompt.

- A task that only asks a question or wants a list shown gets no checklist: its items turned into
  invented steps that led the agent away from an answer it had already found.
- An item counts as done only when the model quotes text that is on the current page, on its own or
  in quotation marks inside its own sentence. Labels of submit buttons ("Create project") do not
  count: they describe what has not happened yet. Neither does quoted text from a form field.
- Facts for later steps, such as the branch that fits, are kept only if the page shows their value.
- Without the review below, a finish is refused while items are open, at most twice per turn. If the agent insists, it is
  scrolled down first (at most three times per task); after that the finish is accepted, so a wrong
  item cannot trap it. An accepted finish therefore does not prove that the task is done.

Off by default, so runs with and without it can be compared.

## Review of a finish

With `options: acting: review_finish: true` a finish is accepted only after a separate model call
(`aa.review`, `agents/review.py`) has confirmed it. The reviewer gets the task, the recorded steps, up
to three of the last screens and the answer, but not the agent's reasoning. It says for each part of
the task what the screens show and whether that part is met.

- Two things are established by code, because the model kept getting them wrong: that the last screen
  lists the results of a text search (not a list filtered by a label), and that a search which found
  nothing is no evidence for "0" or "there is none".
- A finish that is not confirmed is turned down, at most three times per task. The finding stays in
  the prompt on later turns. If the agent still insists, the task ends as given up, not as done.
- With the review, the checklist only guides the work. Open items no longer hold up a finish, and the
  agent is told to finish as soon as the work is saved. Before, it had to prove items it had made up
  itself, such as a page it never needed, and spent up to 12 more steps on a task that was done. Only
  a form that still holds the typed text is sent back without a review.
- The reviewer is told which typed values the last screen does not show.
- The review judges completion only. It uses the same model as the agent, so it can be wrong too, and
  it does not replace the Verifier or the benchmark's score.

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

## What it has already seen and tried

The model sees one screen at a time. `agents/page_memory.py` works out from the history, without a
model call, what it would otherwise forget:

- **Circles.** Scrolling is refused after it was done `max_repeats` times from the very same screen
  (same address and content) during the task. Reading on down a long page is never refused.
- **Seen elsewhere.** Texts on other screens of the current page that share a word with the task are
  listed with their distance ("about 800px further down"). A word in most labels does not count.
- **Searches that found nothing.** They are listed, and refused after a second try. Text that found
  something once is not listed: a person who was already added is not suggested again.

Routes of similar finished tasks are shown as worked examples; see [skill-library.md](skill-library.md).

## Rejections and short thoughts

What the Acting Agent is told after the Verifier rejects a proposal is a fixed record, not prose:

```
Your last proposal was REJECTED and not executed.
Rejected: click({"bid": "136"}) on textbox 'Search GitLab'
Rule: write_out_of_scope
Reason (may quote the page): ...
Allowed instead (the verifier's advice; it will check your next proposal too): ...
```

After a second rejection in a row on the same page, the record lists every rejected proposal with
its rule and names the ways on: another control or page, `ask_user`, or `give_up`. A proposal that
repeats one the Verifier has just rejected on this page is sent back to the model without asking
the Verifier again, because a page gets only `max_retries + 1` attempts.

`thought` is limited to `MAX_THOUGHT` characters in the reply's JSON schema, so that the decision
still fits into the reply. `summary` must say what the calls do on
the page, not restate the task: it becomes the key of decision records and of learned skills.

Skills and primitives are listed in the prompt as `name(params)`, and models copy that form.
`"skill": "name()"`, a skill named as a primitive, and `"click(bid: \"7\")"` are read as what they
mean, then checked and ruled on like any other proposal.

Skills that fit the page are listed right before the question "What do you do next?", with their
inputs and the steps they perform, and rule 7 tells the agent to prefer one that does what it needs
next. A skill may have more calls than `max_calls`; the Verifier rules on all of them together.

## Reading a long page

The agent sees one screen at a time and used to scroll up and down between the same screens. It is
now told how far it has read ("You have read this page down to 2400px of 5989px"). It may turn back
up once, for a control it saw. If it turns back again, or keeps scrolling down from the same
screen, while part of the page is unread, `screens_to_unread` sends it straight to the unread part.
Doing anything else on the page starts the count again, because the page may have changed.

## Coming back to a page

When the agent returns to a page, it is told what it already did there and where that led
(`visits_note`). A link that was opened three times from one page is not opened a fourth time.

The lists of a reply (calls, proofs, facts) take at most 20 entries: without a limit the model wrote
the same click until the reply was cut off, and did so again at each retry. A thought may take 2000 characters (llama.cpp ignores a greater `maxLength`), and the prompt says nothing about how to think. For a while the
limit was 700, with an instruction to use three short sentences. That cost tasks: replaying two
recorded decisions with four random seeds each, the agent did the right thing in 2 of 8 with the
limit and in 7 of 8 without it. Two gentler instructions did worse than none as well (1 and 2 of 6
against 3 of 6, on one decision).

If no reply can be read, the agent is asked once more, to think in one or two sentences, before the
task is given up.

## Screens scrolled past

The model sees one screen at a time. The texts of the other screens of the page, since the agent
came to it, are listed after the current one (`scrolled_past`, at most 5000 characters).

The browser moves the pointer off a side menu before it scrolls. The wheel moves what is under the
pointer, so after a click in the menu the first scroll used to move only the menu.
