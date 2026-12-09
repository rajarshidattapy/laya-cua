# Computer-Use RL Gym: Build Plan

HackerRank RL Gym Hackathon, Dec 5–18 (remote). Payout is per valid gym, so the plan is: build one reusable desktop base, then stamp out many hard tasks on top of it.

> **Assumption to confirm with your mentor (assigned Dec 3):** the hackathon page does not publish a submission spec. It links Harbor + RewardKit in its resources, so this plan packages tasks in Harbor's format. If the organisers hand you a different template, only section 4 changes.

## 1. What you are building

A gym = **environment** (a Linux desktop the agent can see and control) + **task** (instruction + seeded starting state) + **verifier** (code that inspects the final state and returns a reward). The agent only gets screenshots in and mouse/keyboard out.

```
agent ──action──▶ action server ──xdotool──▶ desktop (Xvfb) ──▶ apps
  ▲                                              │
  └────────────── screenshot ◀───────────────────┘
                                   end of episode ──▶ verifier ──▶ reward.json

```

## 2. Tools the agent gets (define these once, in `base/action_[server.py](http://server.py)`)


| Tool / action                               | Args                      | Backed by                                 |
| ------------------------------------------- | ------------------------- | ----------------------------------------- |
| `screenshot`                                | none                      | `scrot` or `mss`, returns PNG             |
| `left_click`, `right_click`, `double_click` | `x, y`                    | `xdotool mousemove … click`               |
| `drag`                                      | `from_xy, to_xy`          | `xdotool mousedown / mousemove / mouseup` |
| `type`                                      | `text`                    | `xdotool type --delay`                    |
| `key`                                       | `combo` (e.g. `ctrl+s`)   | `xdotool key`                             |
| `scroll`                                    | `x, y, direction, amount` | `xdotool click 4/5`                       |
| `wait`                                      | `seconds`                 | `sleep`                                   |
| `done`                                      | optional `answer`         | ends the episode, triggers the verifier   |


Keep this set identical across every task. It maps one-to-one onto the vendor computer-use tools, so any model can be plugged in without changing the env. Fix the resolution (e.g. 1280×800) and never give the agent a shell unless the task is meant to allow it.

## 3. Build tools and where each one is used


| Tool                                             | Where it is used                                                                 | Why                                                                           |
| ------------------------------------------------ | -------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| Docker                                           | `base/Dockerfile`, each task's `environment/`                                    | Reproducible, resettable sandbox                                              |
| Xvfb + openbox (or XFCE)                         | `base/[entrypoint.sh](http://entrypoint.sh)`                                     | Virtual display and window manager                                            |
| xdotool, scrot                                   | `base/action_[server.py](http://server.py)`                                      | Execute actions, capture observations                                         |
| x11vnc + noVNC                                   | Dev only                                                                         | Watch the agent live while debugging                                          |
| Chromium, LibreOffice, a file manager            | Installed in base image                                                          | The apps tasks run against                                                    |
| Small self-hosted web apps (Flask/Next + SQLite) | `base/apps/`                                                                     | Deterministic targets; no live internet                                       |
| Gymnasium                                        | [`env.py`](http://env.py) wrapper                                                | `reset()` / `step()` API if a classic RL interface is wanted                  |
| Harbor                                           | Task packaging and running                                                       | [`instruction.md`](http://instruction.md), `task.toml`, oracle and agent runs |
| RewardKit (`harbor-rewardkit`)                   | `tests/` in each task                                                            | Verifier: built-in checks + custom criteria + partial credit                  |
| Playwright (CDP)                                 | `solution/[solve.sh](http://solve.sh)` and `tests/[checks.py](http://checks.py)` | Script the oracle; read real DOM / browser state                              |
| sqlite3, openpyxl, python-docx                   | `tests/[checks.py](http://checks.py)`                                            | Read app DBs and saved files to check outcome                                 |
| Model APIs (computer-use capable)                | `agent/[loop.py](http://loop.py)`, [`calibrate.py`](http://calibrate.py)         | Measure how hard each task really is                                          |


## 4. Repo layout

```
cu-gym/
├── base/
│   ├── Dockerfile          # ubuntu + Xvfb + WM + apps + xdotool
│   ├── entrypoint.sh       # start display, apps, action server
│   ├── action_server.py    # the tools from section 2, over HTTP
│   └── apps/               # self-hosted mock apps
├── env.py                  # Gymnasium wrapper around the action server
├── agent/loop.py           # screenshot → model → action loop
├── calibrate.py            # N runs per model → pass-rate table
└── tasks/<task-name>/
    ├── instruction.md      # what to do; never how it is checked
    ├── task.toml           # metadata, timeouts, resources, keywords
    ├── environment/Dockerfile   # FROM base + seed data for this task
    ├── solution/solve.sh   # oracle: must score 1.0
    └── tests/
        ├── test.sh         # uvx --from 'harbor-rewardkit==0.2.*' rewardkit /tests
        └── checks.py       # state-based criteria

```

## 5. Verifier rules (this is what gets a gym accepted)

- Check **final state, not pixels**: DB rows, saved file contents, DOM values, config files.
- Three sanity runs per task: oracle = 1.0, do-nothing agent = 0.0, a plausible wrong solution = 0.0.
- Accept every correct end state (formatting, ordering, whitespace), reject near misses.
- Nothing about the answer or the checks lives inside the agent's container.
- LLM judge only where code cannot decide, and never as the sole signal.
- Deterministic seed, fixed clock, no network. Same task, same start, every reset.

## 6. Making tasks that frontier models fail

- **Long horizon across apps**: read a spreadsheet, reconcile against a web dashboard, file the result in a third app.
- **GUI-only affordances**: drag-and-drop, canvas editors, sliders, date pickers, nested menus, hover-only controls.
- **State that must be discovered**: info below the fold, in a collapsed panel, or in a second tab.
- **Interruptions**: modal dialogs, session timeouts, a save-conflict prompt mid-task.
- **Traps for one-shot solving**: seeded data with an inconsistency the instruction implies you must notice.

Hard must mean genuinely hard, not vague. The instruction stays precise; the difficulty comes from the environment.

## 7. Schedule


| Days         | Output                                                                                             |
| ------------ | -------------------------------------------------------------------------------------------------- |
| Before Dec 5 | Base image boots, action server works, you can drive it by hand over noVNC                         |
| Dec 5–6      | One task end to end: oracle passes, no-op fails, verifier in RewardKit                             |
| Dec 7–8      | `agent/[loop.py](http://loop.py)` + [`calibrate.py`](http://calibrate.py); first pass-rate numbers |
| Dec 9–14     | Task factory: 1–2 new tasks a day on the same base, each calibrated                                |
| Dec 15–16    | Harden verifiers, cut tasks models pass too easily (aim for under \~20–30% pass)                   |
| Dec 17–18    | README per task (what it tests, pass rates, known solution path), submit                           |


## 8. Definition of done, per gym

1. Builds from clean with one command.
2. Oracle 1.0, no-op 0.0, across 3 resets.
3. Pass-rate table for at least two frontier models, 5+ runs each.
4. Verifier has no false positives on the failed trajectories you reviewed by hand.

