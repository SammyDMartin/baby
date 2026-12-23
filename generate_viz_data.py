#!/usr/bin/env python3
"""Generate replay data for the web visualizer (docs/).

Runs a solver through every test in the challenge (classic, blind, fog, trap)
and writes the replays to docs/data.js. The page loads that file directly, so
it works on GitHub Pages and when opened from disk.

Usage:
    python generate_viz_data.py <solver_module> [--first-seed N] [--runs N] [--out FILE]

The default seeds (110-112) are not used by the test suite, so publishing the
page does not publish answers. To review your own suite run, use
--first-seed 42 with an --out path outside docs/ and load it with the page's
"Load replay file" button.
"""
import argparse
import importlib
import json

from challenge import MODE_RUNNERS
from engine.child import BLIND_TESTS, FOG_TESTS, TRAP_TESTS
from engine.grid import ACTION_MAP, grid_to_dict
from engine.levels import ALL_LEVELS
from engine.wrappers import make_env

SECTIONS = [
    ('classic', [dict(lvl, mode='open') for lvl in ALL_LEVELS]),
    ('blind', BLIND_TESTS),
    ('fog', FOG_TESTS),
    ('trap', TRAP_TESTS),
]
LETTERS = {'left': 'L', 'right': 'R', 'forward': 'F',
           'pickup': 'P', 'drop': 'D', 'toggle': 'T', 'done': 'N'}
INT_TO_NAME = {v: k for k, v in ACTION_MAP.items()}


def pack_grid(info):
    """Compact form of grid_to_dict(): rows of '#'/'.', plus a list of things."""
    rows = [['.'] * info['width'] for _ in range(info['height'])]
    things = []
    for c in info['cells']:
        if c['type'] == 'wall':
            rows[c['y']][c['x']] = '#'
        elif c['type'] != 'empty':
            state = 'open' if c['is_open'] else 'locked' if c['is_locked'] else 'closed'
            things.append([c['x'], c['y'], c['type'], c['color']] +
                          ([state] if c['type'] == 'door' else []))
    a = info['agent']
    return {'rows': [''.join(r) for r in rows], 'things': things,
            'agent': [a['x'], a['y'], a['dir']]}


def record(solver, test, seed):
    """Run the solver once, then replay its actions to get the true outcome."""
    wrapper = test.get('wrapper')
    try:
        actions = MODE_RUNNERS[test['mode']](solver, test['id'], seed, wrapper)
    except Exception as e:
        print(f"    ERROR {test['name']} seed={seed}: {type(e).__name__}: {e}")
        actions = []
    if actions is None:
        return None

    env = make_env(test['id'], wrapper)
    obs, _ = env.reset(seed=seed)
    run = {'seed': seed, 'mission': obs['mission'], 'grid': pack_grid(grid_to_dict(env)),
           'limit': int(env.unwrapped.max_steps), 'success': False}
    taken = ''
    for a in actions:
        a = a if isinstance(a, str) else INT_TO_NAME[int(a)]
        _, reward, done, truncated, _ = env.step(ACTION_MAP[a])
        taken += LETTERS[a]
        if done or truncated:
            run['success'] = bool(done and reward > 0)
            break
    env.close()
    run['actions'] = taken
    return run


def generate(solver_name, seeds):
    solver = importlib.import_module(solver_name)
    tests = []
    for section, defs in SECTIONS:
        for test in defs:
            runs = [r for r in (record(solver, test, s) for s in seeds) if r]
            wins = sum(r['success'] for r in runs)
            print(f"  {test['name']:35s} {f'{wins}/{len(runs)}' if runs else 'SKIP'}")
            tests.append({'section': section, 'id': test['id'], 'name': test['name'],
                          'difficulty': test['difficulty'], 'desc': test['desc'],
                          'oneway': test.get('wrapper') == 'oneway', 'runs': runs})
    return {'solver': solver_name, 'tests': tests}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('solver')
    ap.add_argument('--first-seed', type=int, default=110)
    ap.add_argument('--runs', type=int, default=3)
    ap.add_argument('--out', default='docs/data.js')
    args = ap.parse_args()

    data = generate(args.solver, range(args.first_seed, args.first_seed + args.runs))
    with open(args.out, 'w') as f:
        f.write('window.REPLAY_DATA = ' + json.dumps(data, separators=(',', ':')) + ';\n')
    runs = [r for t in data['tests'] for r in t['runs']]
    print(f"\n{sum(r['success'] for r in runs)}/{len(runs)} replays succeeded -> {args.out}")


if __name__ == '__main__':
    main()
