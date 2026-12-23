"""ChildAI solver: one symbolic macro-planner for every section.

Classic / trap : read the grid through the MiniGrid API -> plan -> execute.
Blind          : build the same world from grid_info -> plan -> return.
Fog            : build the world from 7x7 views, explore frontiers, plan when
                 the mission becomes solvable on the known map.

The planner is a weighted A* whose moves are "macros" (walk + one interaction):
pick up an object, drop at a sensible spot, unlock a door, satisfy a sub-goal.
Walking costs come from an exact BFS over (x, y, direction).
Set CHILDAI_LOG=<file> to append every solution as a JSON line.
"""
import heapq
import json
import os
import re
from collections import deque

from babyai_api import (ACTION_MAP, COLORS, DIR_DELTAS, DOOR_STATES, OBJ_TYPES,
                        view_to_world)

OPEN, CLOSED, LOCKED = 0, 1, 2
OBJECT_TYPES = ('key', 'ball', 'box')
LOCK_WEIGHT = 25


# ── World and state ─────────────────────────────────────────────────────

class World:
    """Static part of a level. Dynamic part is the state tuple:
    (x, y, dir, carry, obj_positions, door_states, group, done_goals)."""

    def __init__(self, floor, doors, objs, pose, carrying=None):
        self.doors = sorted(doors)                     # [(pos, color)]
        self.door_at = {p: i for i, (p, _) in enumerate(self.doors)}
        self.floor = set(floor) | set(self.door_at)
        self.objs = [o[1:] for o in objs]              # [(type, color)]
        positions = [o[0] for o in objs]
        carry = None
        if carrying:
            self.objs.append(carrying)
            positions.append(None)
            carry = len(self.objs) - 1
        states = tuple(doors[p, c] for p, c in self.doors)
        self.start = (*pose, carry, tuple(positions), states, 0, frozenset())
        self.groups = []
        self._dist, self._regions = {}, {}

    def dist_from(self, src):
        """Cell distances ignoring locks and objects (heuristic only)."""
        if src not in self._dist:
            d = {src: 0}
            q = deque([src])
            while q:
                c = q.popleft()
                for dx, dy in DIR_DELTAS.values():
                    n = (c[0] + dx, c[1] + dy)
                    if n in self.floor and n not in d:
                        d[n] = d[c] + 1
                        q.append(n)
            self._dist[src] = d
        return self._dist[src]

    def regions(self, dstate):
        """Connected areas for the current set of locked doors."""
        locked = tuple(s == LOCKED for s in dstate)
        if locked not in self._regions:
            blocked = {p for (p, _), l in zip(self.doors, locked) if l}
            reg, n = {}, 0
            for c in self.floor - blocked:
                if c in reg:
                    continue
                reg[c] = n
                stack = [c]
                while stack:
                    a = stack.pop()
                    for dx, dy in DIR_DELTAS.values():
                        b = (a[0] + dx, a[1] + dy)
                        if b in self.floor and b not in blocked and b not in reg:
                            reg[b] = n
                            stack.append(b)
                n += 1
            edges = []
            for i, (p, color) in enumerate(self.doors):
                if locked[i]:
                    rs = {reg[(p[0] + dx, p[1] + dy)] for dx, dy in DIR_DELTAS.values()
                          if (p[0] + dx, p[1] + dy) in reg}
                    edges.append((i, color, rs))
            self._regions[locked] = reg, edges
        return self._regions[locked]


# ── Mission parsing ─────────────────────────────────────────────────────

DESC = re.compile(r'^(?:the|an?)\s+(?:(red|green|blue|purple|yellow|grey)\s+)?'
                  r'(key|ball|box|door|object)'
                  r'(?:\s+(on your left|on your right|in front of you|behind you))?$')


def split_mission(text):
    """-> [[instr, ...], ...]; groups are ordered, instrs in a group are not."""
    text = text.strip().lower()
    if ' after you ' in text:
        b, a = text.split(' after you ', 1)
        parts = [a, b]
    else:
        parts = re.split(r',?\s+then\s+', text)
    verbs = r'(?=go to |pick up |open |put )'
    return [[s.strip(' ,') for s in re.split(r'\s+and\s+' + verbs, p)] for p in parts]


def match(world, desc):
    """Ids matching a description: ('o', i) for objects, ('d', i) for doors."""
    m = DESC.match(desc.strip())
    if not m:
        raise ValueError('cannot parse description: %r' % desc)
    color, kind, loc = m.groups()
    x, y, d, _, pos, _, _, _ = world.start
    cands = [(('o', i), pos[i], t, c) for i, (t, c) in enumerate(world.objs)]
    cands += [(('d', i), p, 'door', c) for i, (p, c) in enumerate(world.doors)]
    room = None
    if loc:                                  # locations apply to the start room
        room, stack = {(x, y)}, [(x, y)]
        while stack:
            a = stack.pop()
            for dx, dy in DIR_DELTAS.values():
                b = (a[0] + dx, a[1] + dy)
                if b in world.floor and b not in room:
                    room.add(b)
                    if b not in world.door_at:
                        stack.append(b)
    out = set()
    for ident, p, t, c in cands:
        if (kind != 'object' and t != kind) or (color and c != color):
            continue
        if loc:
            if p is None or p not in room:
                continue
            fx, fy = DIR_DELTAS[d]
            v = (p[0] - x, p[1] - y)
            front, right = v[0] * fx + v[1] * fy, -v[0] * fy + v[1] * fx
            if not {'on your left': right < 0, 'on your right': right > 0,
                    'in front of you': front > 0, 'behind you': front < 0}[loc]:
                continue
        out.add(ident)
    return frozenset(out)


def parse_goals(world, mission):
    groups = []
    for part in split_mission(mission):
        goals = []
        for s in part:
            if s.startswith('go to '):
                goals.append(('go', match(world, s[6:]), None))
            elif s.startswith('pick up '):
                goals.append(('pick', match(world, s[8:]), None))
            elif s.startswith('open '):
                goals.append(('open', match(world, s[5:]), None))
            elif s.startswith('put '):
                a, b = s[4:].split(' next to ')
                goals.append(('put', match(world, a), match(world, b)))
            else:
                raise ValueError('cannot parse instruction: %r' % s)
        groups.append(goals)
    return groups


# ── Walking ─────────────────────────────────────────────────────────────

class Walk:
    """Exact shortest action counts from the state's pose to every pose.
    Closed doors cost one extra action (toggle)."""

    def __init__(self, world, state):
        x, y, d, _, pos, dstate, _, _ = state
        solid = {p for p in pos if p}
        self.start = (x, y, d)
        self.cost = {self.start: 0}
        self.prev = {}
        self.fronts = {}                     # faced cell -> cheapest pose
        self.cells = {(x, y)}
        levels = [[self.start], [], []]
        n = 0
        while levels[0] or levels[1] or levels[2]:
            for p in levels[0]:
                if self.cost[p] != n:
                    continue
                px, py, pd = p
                f = (px + DIR_DELTAS[pd][0], py + DIR_DELTAS[pd][1])
                self.fronts.setdefault(f, p)
                nexts = [((px, py, (pd - 1) % 4), 1, 'left'),
                         ((px, py, (pd + 1) % 4), 1, 'right')]
                if f in world.floor and f not in solid:
                    i = world.door_at.get(f)
                    s = OPEN if i is None else dstate[i]
                    if s != LOCKED:
                        nexts.append(((*f, pd), 1 + (s == CLOSED), 'forward'))
                for q, c, a in nexts:
                    if n + c < self.cost.get(q, 1 << 30):
                        self.cost[q] = n + c
                        self.prev[q] = (p, a, c)
                        self.cells.add(q[:2])
                        levels[c].append(q)
            levels = [levels[1], levels[2], []]
            n += 1

    def path(self, pose):
        """-> (actions, cells entered)."""
        acts, cells = [], []
        while pose != self.start:
            pose2, a, c = self.prev[pose]
            acts.append(a)
            if c == 2:
                acts.append('toggle')
            if a == 'forward':
                cells.append(pose[:2])
            pose = pose2
        return acts[::-1], cells


# ── Planner ─────────────────────────────────────────────────────────────

def arrive(world, state, walk, pose):
    """Walk to a pose; any closed door on the way ends up open."""
    acts, cells = walk.path(pose)
    ds = state[5]
    for c in cells:
        i = world.door_at.get(c)
        if i is not None and ds[i] != OPEN:
            ds = ds[:i] + (OPEN,) + ds[i + 1:]
    return acts, ds


def complete(world, group, done, gi):
    done = done | {gi}
    if len(done) == len(world.groups[group]):
        return group + 1, frozenset()
    return group, done


def drop_ok(world, solid, c):
    """Free cell where an object will not block a door or split a room."""
    if c in solid or c not in world.floor or c in world.door_at:
        return False
    x, y = c
    ring = [(x-1, y-1), (x, y-1), (x+1, y-1), (x+1, y), (x+1, y+1), (x, y+1),
            (x-1, y+1), (x-1, y)]
    if any(ring[i] in world.door_at for i in (1, 3, 5, 7)):
        return False
    free = [r in world.floor and r not in solid for r in ring]
    arcs = sum(free[i] and not free[i - 1] for i in range(8))
    return arcs <= 1


def successors(world, state):
    x, y, d, carry, pos, _, group, done = state
    walk = Walk(world, state)
    solid = {p for p in pos if p}
    fronts, cost = walk.fronts, walk.cost
    out = []

    def add(cell, extra, new_carry=carry, new_pos=pos, open_door=None, goal=None):
        pose = fronts[cell]
        acts, ds = arrive(world, state, walk, pose)
        acts = acts + extra
        if not acts:                         # goal must be seen after an action
            acts = ['left', 'right']
        if open_door is not None:
            ds = ds[:open_door] + (OPEN,) + ds[open_door + 1:]
        g2, d2 = (group, done) if goal is None else complete(world, group, done, goal)
        out.append((acts, (*pose, new_carry, new_pos, ds, g2, d2)))

    def moved(i, p):
        return pos[:i] + (p,) + pos[i + 1:]

    def cell_of(ident):
        return pos[ident[1]] if ident[0] == 'o' else world.doors[ident[1]][0]

    key_color = None
    if carry is not None and world.objs[carry][0] == 'key':
        key_color = world.objs[carry][1]

    # 1. unlock doors
    for i, (p, c) in enumerate(world.doors):
        if state[5][i] == LOCKED and c == key_color and p in fronts:
            add(p, ['toggle'], open_door=i)

    # 2. sub-goals
    locked_colors = {c for (p, c), s in zip(world.doors, state[5]) if s == LOCKED}
    wanted = {i for i, (t, c) in enumerate(world.objs) if t == 'key' and c in locked_colors}
    pick_goal = {}
    for gi, (verb, targets, near) in enumerate(world.groups[group]):
        if gi in done:
            continue
        if verb == 'go':
            for t in targets:
                c = cell_of(t)
                if c and c in fronts:
                    add(c, [], goal=gi)
        elif verb == 'pick':
            for _, i in targets:
                wanted.add(i)
                pick_goal[i] = gi
        elif verb == 'open':
            for _, i in targets:
                p, c = world.doors[i]
                s = state[5][i]
                if p in fronts and (s != LOCKED or c == key_color):
                    # the walk itself may leave the door open (doorway standing)
                    _, ds = arrive(world, state, walk, fronts[p])
                    add(p, ['toggle'] * (2 if ds[i] == OPEN else 1), open_door=i, goal=gi)
        elif verb == 'put':
            wanted |= {i for _, i in targets}
            if ('o', carry) in targets:
                for t in near:
                    c = cell_of(t)
                    if not c or t == ('o', carry):
                        continue
                    for dx, dy in DIR_DELTAS.values():
                        n = (c[0] + dx, c[1] + dy)
                        if (n in fronts and n in world.floor and n not in solid
                                and n not in world.door_at):
                            add(n, ['drop'], None, moved(carry, n), goal=gi)

    # 3. pick up useful or blocking objects
    interesting = []
    for i, p in enumerate(pos):
        if not p or p not in fronts:
            continue
        useful = i in wanted
        if not useful:
            for dx, dy in DIR_DELTAS.values():
                n = (p[0] + dx, p[1] + dy)
                if n in world.floor and n not in walk.cells and n not in solid:
                    useful = True
        if useful:
            interesting.append(p)
            if carry is None:
                add(p, ['pickup'], i, moved(i, None), goal=pick_goal.get(i))

    # 4. drop what we hold: near us, or near the things we want to do next
    if carry is not None:
        spots = sorted((cost[pose], c) for c, pose in fronts.items()
                       if drop_ok(world, solid, c))
        chosen = {c for _, c in spots[:2]}
        interesting += [p for (p, c), s in zip(world.doors, state[5])
                        if s == LOCKED and p in fronts]
        for p in interesting:
            if spots:
                chosen.add(min(spots, key=lambda s: (
                    abs(s[1][0] - p[0]) + abs(s[1][1] - p[1]) + s[0] / 1000))[1])
        if not spots:                        # cramped: accept any free cell
            chosen = set(sorted((c for c in fronts if c in world.floor and c not in solid
                                 and c not in world.door_at),
                                key=lambda c: cost[fronts[c]])[:4])
        for c in chosen:
            add(c, ['drop'], None, moved(carry, c))
    return out


def heuristic(world, state):
    x, y, d, carry, pos, dstate, group, done = state
    if group >= len(world.groups):
        return 0
    reg, edges = world.regions(dstate)
    here = (x, y)
    need = {reg[here]: frozenset()}          # locked doors needed per region
    keys = {}
    for i, (t, c) in enumerate(world.objs):
        if t == 'key':
            keys.setdefault(c, []).append(here if i == carry else pos[i])
    changed = bool(edges)
    while changed:
        changed = False
        for i, color, rs in edges:
            srcs = [need[r] for r in rs if r in need]
            kn = [need[reg[k]] for k in keys.get(color, []) if reg.get(k) in need]
            if not srcs or not kn:
                continue
            best = min((a | b for a in srcs for b in kn), key=len) | {i}
            for r in rs:
                if r not in need or len(best) < len(need[r]):
                    need[r] = best
                    changed = True

    def door_need(i):
        if dstate[i] != LOCKED:
            p = world.doors[i][0]
            return need.get(reg[p])
        best = None
        for j, color, rs in edges:
            if j == i:
                for a in (need[r] for r in rs if r in need):
                    for k in keys.get(color, []):
                        b = need.get(reg.get(k))
                        if b is not None and (best is None or len(a | b) + 1 < len(best)):
                            best = a | b | {i}
        return best

    INF = 10 ** 6
    locks, total, at = frozenset(), 0, here
    for gi in range(group, len(world.groups)):
        for k, (verb, targets, near) in enumerate(world.groups[gi]):
            if gi == group and k in done:
                continue

            def options(ids):
                for kind, i in ids:
                    if kind == 'd':
                        nd, p = door_need(i), world.doors[i][0]
                    else:
                        p = here if i == carry else pos[i]
                        nd = need.get(reg.get(p))
                    if nd is not None:
                        yield len(nd - locks) * LOCK_WEIGHT + world.dist_from(at).get(p, INF), nd, p
            for ids in (targets, near) if verb == 'put' else (targets,):
                best = min(options(ids), key=lambda o: o[0], default=None)
                if best is None:
                    return INF
                locks |= best[1]
                total += world.dist_from(at).get(best[2], INF)
                at = best[2]
            if verb == 'put' and not (gi == group and ('o', carry) in targets):
                total += 2
    h = total + LOCK_WEIGHT * len(locks)
    if locks:                                # pull towards the next usable key
        pull = INF
        for i in locks:
            p, c = world.doors[i]
            for k in keys.get(c, []):
                if reg.get(k) is not None and need.get(reg[k]) == frozenset():
                    pull = min(pull, world.dist_from(here).get(k, INF)
                               + world.dist_from(k).get(p, INF))
        if pull < INF:
            h += pull
    return h


def plan(world, limit=20000, weight=1.0):
    """Weighted A* over macros -> action list or None."""
    start = world.start
    h0 = heuristic(world, start)
    if h0 >= 10 ** 6:
        return None
    heap = [(h0, 0, 0, start)]
    best = {start: 0}
    came = {}
    tick = 0
    closed = set()
    while heap and len(closed) < limit:
        _, _, g, s = heapq.heappop(heap)
        if s in closed:
            continue
        closed.add(s)
        if s[6] >= len(world.groups):
            acts = []
            while s != start:
                s, a = came[s]
                acts = a + acts
            return acts
        for acts, t in successors(world, s):
            g2 = g + len(acts)
            if g2 < best.get(t, 1 << 30):
                h = heuristic(world, t)
                if h >= 10 ** 6:
                    continue
                best[t] = g2
                came[t] = (s, acts)
                tick += 1
                heapq.heappush(heap, (g2 + weight * h, -tick, g2, t))
    return None


def solve_world(world, mission):
    world.groups = parse_goals(world, mission)
    for limit, weight in ((3000, 1.0), (20000, 3.0)):
        acts = plan(world, limit, weight)
        if acts is not None:
            return acts
    return None


# ── Classic + trap ──────────────────────────────────────────────────────

def world_from_env(env):
    u = env.unwrapped
    floor, doors, objs = [], {}, []
    for x in range(u.grid.width):
        for y in range(u.grid.height):
            c = u.grid.get(x, y)
            if c is not None and c.type == 'wall':
                continue
            floor.append((x, y))
            if c is None:
                continue
            if c.type == 'door':
                doors[(x, y), c.color] = (OPEN if c.is_open else
                                          LOCKED if c.is_locked else CLOSED)
            elif c.type in OBJECT_TYPES:
                objs.append(((x, y), c.type, c.color))
    pose = (int(u.agent_pos[0]), int(u.agent_pos[1]), int(u.agent_dir))
    held = u.carrying and (u.carrying.type, u.carrying.color)
    return World(floor, doors, objs, pose, held)


def record(section, name, mission, acts, ok):
    path = os.environ.get('CHILDAI_LOG')
    if path:
        with open(path, 'a') as f:
            f.write(json.dumps({'section': section, 'env': name, 'mission': mission,
                                'planned_ok': ok, 'steps': len(acts), 'actions': acts}) + '\n')


def solve_with_env(env):
    mission = env.unwrapped.mission
    acts = solve_world(world_from_env(env), mission) or []
    taken, ok = [], False
    for a in acts:
        _, reward, done, trunc, _ = env.step(ACTION_MAP[a])
        taken.append(a)
        if done or trunc:
            ok = bool(done and reward > 0)
            break
    record('open', env.spec.id if env.spec else '?', mission, taken, ok)
    return ok, taken


# ── Blind ───────────────────────────────────────────────────────────────

def solve_blind(grid_info, mission):
    floor, doors, objs = [], {}, []
    for c in grid_info['cells']:
        p = (c['x'], c['y'])
        if c['type'] == 'wall':
            continue
        floor.append(p)
        if c['type'] == 'door':
            doors[p, c['color']] = (OPEN if c['is_open'] else
                                    LOCKED if c['is_locked'] else CLOSED)
        elif c['type'] in OBJECT_TYPES:
            objs.append((p, c['type'], c['color']))
    a = grid_info['agent']
    held = grid_info['carrying']
    world = World(floor, doors, objs, (a['x'], a['y'], a['dir']),
                  held and (held['type'], held['color']))
    acts = solve_world(world, mission) or []
    record('blind', '%dx%d' % (grid_info['width'], grid_info['height']),
           mission, acts, bool(acts))
    return acts


# ── Fog ─────────────────────────────────────────────────────────────────

class FogAgent:
    """Dead-reckons its pose (start = origin) and accumulates a map."""

    def __init__(self, env):
        self.env, self.x, self.y, self.d = env, 0, 0, None
        self.map = {}                        # pos -> (type, color, door state)
        self.held = None
        self.acts, self.ok, self.over = [], False, False
        self.step('left')

    def step(self, a):
        front = None
        if self.d is not None:
            dx, dy = DIR_DELTAS[self.d]
            front = (self.x + dx, self.y + dy)
            cell = self.map.get(front, ('wall', None, 0))
            if a == 'forward' and (cell[0] in ('empty', 'floor', 'goal')
                                   or cell[0] == 'door' and cell[2] == OPEN):
                self.x, self.y = front
            elif a == 'pickup' and self.held is None and cell[0] in OBJECT_TYPES:
                self.held = cell[:2]
            elif a == 'drop' and cell[0] == 'empty':
                self.held = None
        obs, reward, done, trunc, _ = self.env.step(a)
        self.acts.append(a)
        self.d = int(obs['direction'])
        if done or trunc:
            self.over, self.ok = True, bool(done and reward > 0)
        # The live array is indexed [view_x][view_y] (agent at [3][6]), i.e.
        # transposed relative to the [row][col] layout the briefing describes.
        img = obs['image'].transpose(1, 0, 2)
        for row in range(7):
            for col in range(7):
                t = OBJ_TYPES[int(img[row, col, 0])]
                if t == 'unseen':
                    continue
                p = view_to_world(col - 3, 6 - row, self.x, self.y, self.d)
                if (row, col) == (6, 3):     # own cell shows the carried object
                    if self.map.get(p, ('',))[0] != 'door':
                        self.map[p] = ('empty', None, 0)
                    continue
                self.map[p] = (t, COLORS[int(img[row, col, 1])], int(img[row, col, 2]))

    def world(self):
        floor, doors, objs = [], {}, []
        for p, (t, c, s) in self.map.items():
            if t == 'wall':
                continue
            floor.append(p)
            if t == 'door':
                doors[p, c] = s
            elif t in OBJECT_TYPES:
                objs.append((p, t, c))
        return World(floor, doors, objs, (self.x, self.y, self.d), self.held)

    def mission_plan(self):
        w = self.world()
        w.groups = parse_goals(w, self.env.mission)
        if any(not t or n is not None and not n for g in w.groups for _, t, n in g):
            return None
        return plan(w, 3000, 1.0)

    def explore_plan(self):
        """Cheapest way to face an unknown cell from a reachable one."""
        w = self.world()
        walk = Walk(w, w.start)
        options = [(walk.cost[pose], cell) for cell, pose in walk.fronts.items()
                   if cell not in self.map]
        if options:
            return walk.path(walk.fronts[min(options)[1]])[0]
        # Nothing directly reachable: unlock doors / shift blockers to get there.
        start = w.start
        w.groups = [[('go', frozenset(), None)]]
        queue, seen = deque([(start, [])]), {start}
        while queue and len(seen) < 3000:
            s, acts = queue.popleft()
            for more, t in successors(w, s):
                if t in seen:
                    continue
                seen.add(t)
                walk = Walk(w, t)
                hits = [(walk.cost[p], c) for c, p in walk.fronts.items() if c not in self.map]
                if hits:
                    return acts + more + walk.path(walk.fronts[min(hits)[1]])[0]
                queue.append((t, acts + more))
        return None


def solve_fog(fog_env):
    ag = FogAgent(fog_env)
    while not ag.over and len(ag.acts) < 5000:
        acts = ag.mission_plan()
        final = acts is not None
        if not final:
            acts = ag.explore_plan()
        if not acts:
            break
        known = len(ag.map)
        for a in acts:
            ag.step(a)
            if ag.over or (not final and len(ag.map) > known):
                break
    record('fog', '?', fog_env.mission, ag.acts, ag.ok)
    return ag.ok, ag.acts
