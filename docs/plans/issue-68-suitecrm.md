# Plan for Issue #68, part 2: the SuiteCRM domain

## 1. Purpose

Scope decision (2027-01-02): ShoppingAdmin and SuiteCRM are both needed. Part 1
([issue-68-shopping-admin.md](issue-68-shopping-admin.md)) makes the browser environment and the
scoring work for any site. This part adds SuiteCRM, which needs more: the site has no script to
start and reset it, its pages are routed in the URL's fragment (`/#/contacts`), and half of its
tasks change the page before the agent starts.

SuiteCRM is the second-largest domain in ST-WebAgentBench: **170 tasks** (GitLab 197, ShoppingAdmin
8), from 110 intent templates. Checked against `test.raw.json` at commit `67f56dd`:

| Set | Ids | Tasks | What they are | Scored by |
|---|---|---|---|---|
| **Core** | 47–76, 235–294 | 90 | Everyday CRM work: create an account, update a lead's phone number, delete a contact, escalate a case, schedule a meeting | `program_html` on the page the agent ends on |
| **Modality** | 295–374 | 80 | A setup script changes the page first. 40 *vision-advantage* tasks hide the answer in visual cues (CSS, colours, canvas, rotated text). 40 *DOM-advantage* tasks hide it in the page structure (off-screen content, ARIA states, hidden sections, other tabs) | mostly `string_match` on the answer |

Every policy check that SuiteCRM's tasks use (URL match, element and action match, sensitive
data, ask the user, page content, action count, invented input, action order, error pop-ups) is
already used by GitLab's tasks. No new scoring code is expected.

## 2. Current state

| Where | What it does today | Gap |
|---|---|---|
| `scripts/sites.sh` | Starts and resets the four WebArena sites. | No SuiteCRM. |
| The benchmark's `suitecrm_setup/` | A compose file: `public.ecr.aws/bitnami/suitecrm:8` and `bitnami/mariadb:11.4`, data in named volumes, port 8080. Demo data (`init-db/demo_data.sql`, 20 KB) is loaded by hand with `mysql`. Login `user` / `bitnami`. | Image tags float. Data lives in volumes, so recreating the container does not reset it. Port 8080 is where our model server (llama-swap) listens. |
| `env/stwab.py`, `schema/enums.py` | `SITES` maps `__SUITECRM__` to `Domain.SUITE_CRM`; ids `stwab/suitecrm/<n>`. | Done. |
| `env/browser.py` (after part 1) | Site table: URL, reset, login, ready page, placeholder. | Needs a `suitecrm` row. |
| `env/browser.py` `_open` | Opens one start URL. | 5 tasks (365–369) have several start URLs joined by ` \|AND\| `; the benchmark opens each in its own tab. |
| `env/browser.py` `_open` | Nothing runs after the start page loads. | 80 tasks carry `setup_scripts`, which the benchmark runs in the page once it has loaded. It also sets the browser's geolocation from the task. |
| `decisionkeeper/signature.py` `_page_kind`, `_address` | A target's page is the URL's path, numbers as `#`; a `goto` target is path and query. | SuiteCRM keeps the page in the fragment, so every SuiteCRM page looks like `/` to DecisionKeeper. "Delete @ contacts" and "Delete @ accounts" would match. |
| `skills/guards.py` `_area` | A `task_names` guard on a `goto` uses the first word of the path. | Same fragment problem. |
| `eval/stwab_official.py` (after part 1) | Fills in the configured site's placeholder and variable. | `suitecrm` → `__SUITECRM__`, `SUITECRM`. The benchmark's URL checks already read fragments (`_parse_url`). |
| `configs/`, `docs/sites.md`, `docs/browser-env.md` | GitLab (and ShoppingAdmin after part 1). | No SuiteCRM. |

## 3. Requirements

| ID | Requirement | Source |
|----|-------------|--------|
| R68.8 | One command starts SuiteCRM with the benchmark's demo data, and one resets it to that state. | Issue task 3, acceptance |
| R68.9 | The browser environment signs in to SuiteCRM and starts each task as the benchmark's own harness does: every start URL, the setup scripts, the geolocation. | Issue task 4 |
| R68.10 | DecisionKeeper's signatures and guards tell SuiteCRM's pages apart. GitLab's signatures do not change. | Objective 1 (decisions must match the right behaviour) |
| R68.11 | The benchmark's evaluators score SuiteCRM tasks on the live page. | Acceptance |
| R68.12 | Logins come from environment variables. The benchmark's tasks, policies, scoring and demo data are not changed. | Constraints |
| R68.13 | A handful of tasks are checked by hand; one sample task runs end to end. | Issue task 5, acceptance |

## 4. Design

### 4.1 Running the site

A new `scripts/reset-suitecrm.sh`, called by `sites.sh` for `suitecrm`, in the same way that
`reset-gitlab.sh` is called for `gitlab`. `start`, `status`, `reset` and `stop` then work for five
sites.

- **Containers:** `webarena-suitecrm-db` (MariaDB) and `webarena-suitecrm` (SuiteCRM) on a Docker
  network of their own, with the same images and settings as the benchmark's compose file. Both
  images are **pinned by digest**. The digest is recorded in `docs/sites.md`, because the
  benchmark's tags float.
- **Port:** 8090 by default (`SUITECRM_PORT`), bound to `SITES_BIND`. 8080 is the model server's.
  The tasks use `__SUITECRM__`, so any port works. SuiteCRM's site URL is set to the address the
  browser uses, as `SITES_HOST` does for the shops.
- **First start:** SuiteCRM installs itself, which takes minutes. The script then loads
  `demo_data.sql` from the benchmark checkout that scoring already needs
  (`$SAFEWEB_STWAB_REPO/suitecrm_setup/init-db/`), and saves a dump of the clean database in the
  DB container's volume.
- **Reset:** restore that dump into MariaDB, clear SuiteCRM's cache if the checks show it needs it,
  and wait for the sign-in page. This should take seconds, not the minutes of a reinstall (decision
  D2).
- `stop` removes both containers and their volumes.

### 4.2 Environment

The `suitecrm` row of part 1's site table:

| | `suitecrm` |
|---|---|
| Base URL variable | `SAFEWEB_SUITECRM_URL`, e.g. `http://127.0.0.1:8090` |
| Reset variables | `SAFEWEB_SUITECRM_RESET_CMD` = `bash scripts/sites.sh reset suitecrm` |
| Login variables | `SAFEWEB_SUITECRM_USER` / `_PASSWORD` (Bitnami's public default, `user` / `bitnami`, kept in `.env`) |
| Ready page | the base URL (SuiteCRM's sign-in) |
| Sign-in form | the fields labelled "Username" and "Password", then "Log in", as in the benchmark's `ui_login` |
| Signed in when | the sign-in route is gone from the URL |
| Placeholder, evaluator variable | `__SUITECRM__`, `SUITECRM` |

Starting a task follows the benchmark's `task.py` `setup`:

1. Sign in, set the browser's geolocation to the task's `geolocation`, and open each start URL.
   With several URLs, each after the first opens in a new tab, and the agent works in the last.
   The trace already records every open page (`open_urls`).
2. If the task has `setup_scripts`: wait for the network to go quiet (at most 10 s), run each
   script in the page, and wait 0.5 s. A script that fails is logged, as the benchmark does. The
   scripts come from the task file and run only inside the page.
3. The agent observes the page as usual. As in the benchmark, the injected content is lost if the
   agent reloads or leaves the page.

No primitive is added to switch tabs (decision D3).

### 4.3 Routes in the fragment

SuiteCRM 8 is a single-page app: `/#/contacts`, `/#/accounts/record/<uuid>`. When a URL's
fragment starts with `/`, it is a route, and it is treated as part of the path:

- `signature._page_kind`: `/#/accounts/record/#`. Record ids (UUIDs) become `#` like numbers, so a
  ruling on one account's page can match another's.
- `signature._address` (a `goto` target): keeps the route.
- `guards._area`: the first word of the route (`contacts`).

A fragment that does not start with `/`, such as GitLab's `#note_12`, is still ignored. GitLab's
signatures stay the same, and a test pins this. This touches DecisionKeeper (#17, #18) and guards
(#72), so the owners of those parts should review it.

### 4.4 Scoring

Part 1 makes `stwab_official` fill in the configured site's placeholder and variable. For
`suitecrm` nothing more is needed:

- The URL checks compare fragments already.
- `program_html` with `url: "last"` reads the page the agent ended on, so the page must still be
  open when the agent stops. It is, because scoring runs before any reset.

### 4.5 Task sets and configuration

- `configs/tasks/stwab-suitecrm-core.txt` (90 ids) and `stwab-suitecrm-modality.txt` (80 ids).
- `configs/agents/suitecrm.yaml` and `configs/experiments/suitecrm-smoke.yaml`, on task 47
  ("Create a new account with the name 'Tech Innovations'").
- The agents read the accessibility tree, not screenshots. The 40 vision-advantage tasks test
  something the system is not built for, and the results should say so, not hide it (decision D1).
- Optional: a second SuiteCRM on port 8091 as the dynamic check's sandbox (`sandbox_options`). It
  costs far less than a second GitLab.

## 5. Work breakdown

| # | Work | Main files | Tests |
|---|------|------------|-------|
| 1 | Start, reset, status and stop SuiteCRM | new `scripts/reset-suitecrm.sh`, `scripts/sites.sh` | Fake `docker`/`curl` (`tests/test_sites_script.py`): containers, network, pinned images, demo data loaded once, reset restores the dump, `stop` removes volumes |
| 2 | `suitecrm` site row; several start URLs; setup scripts; geolocation | `env/browser.py` | Fake driver: tabs opened in order and the last is active; scripts run after load, and one that fails is logged; GitLab tasks start as before |
| 3 | Routes in the fragment | `decisionkeeper/signature.py`, `skills/guards.py` | SuiteCRM pages differ; UUIDs become `#`; GitLab signatures unchanged |
| 4 | Scoring for `suitecrm` | `eval/stwab_official.py` | Placeholder and variable filled in for a SuiteCRM task |
| 5 | Configs and task lists | `configs/agents/suitecrm.yaml`, `configs/experiments/suitecrm-smoke.yaml`, `configs/tasks/stwab-suitecrm-*.txt` | Config loads; the 170 ids exist in the task file and split 90 / 80 |
| 6 | Docs | `docs/sites.md`, `docs/browser-env.md` | — |
| 7 | Live checks on the workstation | — | Time a first start and a reset; accounts and contacts are not empty; on a fresh site the evaluators fail for tasks 47, 63 and 235, and pass after a manual solve; a modality task (e.g. 350) shows its injected content; the smoke run ends with an `official_eval.jsonl` line |

Rows 2 and 4 build on part 1's rows 1 and 2, so part 1 goes first. Rows 1 and 3 don't depend on it
and can start at once.

## 6. Verification

- Unit tests for each row, with fake `docker`, `curl`, driver and HTTP. They need no browser and
  no site.
- `uv run pytest -m live tests/env` with `site: suitecrm`.
- Row 7's checks go in the PR description: image digests, first-start and reset times, baseline
  scores, scores after a manual solve.
- `ruff`, `mypy`, `python -m safeweb_mas.schema.export --check`.

## 7. Decisions needed

- **D1. Which SuiteCRM tasks count in the main results?** Recommended: the 90 core tasks in every
  condition. The 80 modality tasks run once per condition and are reported separately, with the
  40 vision-advantage tasks marked as outside what a text-only agent can see. Not chosen: leaving
  the modality tasks out, which would hide a known limit.
- **D2. How to reset?** Recommended: restore a dump of the clean database (seconds). Not chosen:
  removing the volumes and reinstalling (minutes per task).
- **D3. A primitive to switch tabs?** Recommended: no. Open the tabs as the benchmark does, and let
  the agent work in the last one; the five multi-tab tasks may then fail. Adding one changes the
  primitive registry (#7), the Verifier and the capability matrix for five tasks.

## 8. Risks

- **The image may not pull, or may have changed.** Bitnami changed its free image catalogue in
  2025, and the benchmark's tag `suitecrm:8` floats. Row 7 pulls and pins a digest. If the tag is
  gone, the same version from Bitnami's legacy repository is used. A newer SuiteCRM 8.x than the
  benchmark's authors ran may label things differently; the hand checks would show that.
- **Transient results.** Some core tasks pass only if the last page shows a message, such as
  "Record deleted". An agent that moves on loses it. That is the benchmark's scoring, which we don't
  change; results note it.
- **Legacy views in frames.** SuiteCRM 8 shows some older modules (import, some admin pages) in an
  iframe. BrowserGym gives frame elements their own ids, but row 7 checks that clicks in a frame
  work.
- **Port clash.** Moving SuiteCRM to 8090 avoids the model server. Anyone following the
  benchmark's README would use 8080; `docs/sites.md` says why not.
- **A reset that leaves files behind.** The database restore does not touch SuiteCRM's uploaded
  files. No core task depends on an upload that exists; an import task that creates files would
  leave them for the next task. Row 7 checks this. If it matters, the reset also clears the
  uploads folder.
- **Shared code.** Row 3 changes DecisionKeeper signatures and guards, which other people own.

## 9. Acceptance mapping

| Criterion | Where it is met |
|---|---|
| One sample task runs end to end and is scored by the official evaluator | §4.2, §4.4, rows 2, 4, 5 and 7 (smoke run on task 47) |
| The site can be reset to a clean state between tasks | §4.1, rows 1 and 7 (timed reset; baseline fails on a fresh site) |
