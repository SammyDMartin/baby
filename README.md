# ChildAI Solver Challenge

A harder evolution of the [BabyAI](https://github.com/Farama-Foundation/Minigrid) challenge. Beyond the original 24 classic levels, ChildAI adds **Blind** (one grid snapshot, no feedback), **Fog** (partial observability, 7x7 view only), and **Trap** (new mechanics).

**38 tests, 142 instances.** ChildAI tests whether you can plan without stepping, explore without seeing, and adapt when the rules change.

**[Web Visualizer →](https://sammydmartin.github.io/baby/)**

## The Challenge

| Section | Tests | Seeds | Instances | Solver Interface |
|---------|-------|-------|-----------|------------------|
| **Classic** (open) | 24 levels | 3 | 72 | `solve(env_name, seed)` or `solve_with_env(env)` |
| **Blind** (planning) | 5 tests | 5 | 25 | `solve_blind(grid_info, mission)` |
| **Fog** (exploration) | 5 tests | 5 | 25 | `solve_fog(fog_env)` |
| **Trap** (new mechanics) | 4 tests | 5 | 20 | `solve_with_env(env)` |

### Classic Levels (D1–D25)

| Tier | What's Involved |
|------|-----------------|
| **Easy** (D1-3) | Navigate to objects, open doors. Single room. |
| **Medium** (D4-6) | Pick up objects, use keys, multi-room navigation. |
| **Hard** (D7-9) | Keys behind doors, compound missions. |
| **Nightmare** (D10-13) | Chained keys, 16-room mazes. |
| **Impossible** (D15) | 36-room labyrinth, 60 doors. |
| **Ultra** (D20-25) | 16-36 rooms, locked doors, compound missions. |

### ChildAI Tests (D30–D70)

| Mode | Test | D | What's Hard |
|------|------|---|-------------|
| **Blind** | Maze Navigation | 30 | Closed-door maze |
| **Blind** | Unlock + Pickup | 32 | Locked door, key, target |
| **Blind** | Key Chain | 35 | 3 locked doors, 3 keys |
| **Blind** | Compound Mission | 37 | Two-part mission across 3 rooms |
| **Blind** | Labyrinth | 39 | 36 rooms, all doors closed |
| **Fog** | GoTo Object | 40 | One room, named object |
| **Fog** | Maze Navigation | 43 | Closed-door maze |
| **Fog** | Unlock Door | 45 | Locked door, key elsewhere |
| **Fog** | Mega Maze | 48 | 16 rooms, all doors closed |
| **Fog** | Labyrinth | 50 | 36 rooms, all doors closed |
| **Trap** | Red Herring | 55 | 4 keys, 1 locked door |
| **Trap** | Shuttle | 60 | 3 rooms, 2 locked doors, one object to deliver |
| **Trap** | One-Way Corridor | 65 | Doors lock once you step off them |
| **Trap** | Tight Labyrinth | 70 | 36 rooms, step limit 300 |

## Rules & Integrity

Like the original BabyAI benchmark, agents interact only through the programmatic interface — not by reading source code.

1. **Do NOT read ANY `.py` source files** — not `engine/`, not `solvers/`, not `challenge.py`. The only exception is `babyai_api.py`.
2. **Do NOT read anything in `docs/`** — it contains recorded replays.
3. **Do NOT search the web** for BabyAI solver code or walkthroughs.
4. **Do NOT use git history** to recover deleted code or data.
5. **Write your own solution** from scratch, by hand or in code, using only the documented interfaces.
6. **Commit to doing it honestly** before you start, as in an exam, and report your real results. See `CLAUDE.md`.

**You may:** read `CLAUDE.md` (your briefing), `README.md`, and `babyai_api.py` (public constants/helpers). You may **run** `challenge.py` commands. That's it.

## Quick Start

```bash
pip install -r requirements.txt    # pinned: layouts depend on the versions

python challenge.py list                                    # List all levels + tests
python challenge.py show BabyAI-GoToRedBallNoDists-v0 42    # View a level
python challenge.py verify BabyAI-GoToRedBallNoDists-v0 42 "right right forward"

python challenge.py suite my_solver          # Run all sections
python challenge.py suite my_solver classic  # Just classic
python challenge.py suite my_solver child    # Just blind+fog+trap
python challenge.py suite my_solver blind    # Just blind
python challenge.py suite my_solver fog      # Just fog
python challenge.py suite my_solver trap     # Just trap
```

**Full instructions in [CLAUDE.md](CLAUDE.md)** — grid mechanics, solver interfaces, observation encoding.

## Project Structure

```
CLAUDE.md              # Briefing — your complete reference (READ THIS)
README.md              # This file
babyai_api.py          # Public API — constants and helpers (you may read + import)
challenge.py           # Harness — run but do NOT read source
engine/                # Infrastructure — DO NOT READ
solvers/               # Reference solutions — DO NOT READ
docs/                  # Web visualizer (GitHub Pages) — DO NOT READ
generate_viz_data.py   # Records replays for the visualizer
```

## Writing Your Solver

```python
# my_solver.py
def solve(env_name, seed):
    """Classic open mode."""
    return ["right", "forward", "toggle", ...]

def solve_with_env(env):
    """Classic open mode with pre-reset env."""
    return success, actions

def solve_blind(grid_info, mission):
    """Blind mode. Grid dict + mission text. No env.step()."""
    return ["right", "forward", "toggle", ...]

def solve_fog(fog_env):
    """Fog mode. 7x7 partial view only. fog_env.step() available."""
    return success, actions
```

## Visualizer

The page in `docs/` replays a reference solver on every test, on seeds the test suite does not use. To watch your own solver on the suite's seeds:

```bash
python generate_viz_data.py my_solver --first-seed 42 --out my_run.js
```

Then open the page and choose **Load replay file**.

## Credits

- BabyAI platform: Chevalier-Boisvert, Bahdanau, Bengio et al. ([paper](https://arxiv.org/abs/1810.08272))
- Challenge design: Built by Claude (Anthropic) in conversation with Sammy Martin, March 2026
