"""Reference solver for every ChildAI mode: open, blind and fog.

One planner works on a small world model. The modes differ only in how the
model is filled and what happens when an action is taken:
  blind  model comes from the snapshot; actions only change the model
  open   actions also step the env, and the model is re-read from it
  fog    actions also step the env, and the 7x7 view is merged into the model
"""
import heapq
import itertools

from babyai_api import ACTION_MAP, DIR_DELTAS, OBJ_TYPES, COLORS, view_to_world

MOVABLE = ('key', 'ball', 'box')
LOC_PHRASES = {'in front of you': 'front', 'behind you': 'behind',
               'on your left': 'left', 'on your right': 'right'}
MAX_ACTIONS = 3000


class NoPlan(Exception):
    """The goal cannot be reached with what is known."""


class Finished(Exception):
    """The environment reported the end of the episode."""


class World:
    def __init__(self):
        self.cells = {}      # (x, y) -> dict(type, color, open, locked)
        self.pos, self.dir = (0, 0), 0
        self.carrying = None  # (type, color)
        self.actions = []
        self.banned = []     # locked doors a sub-plan must not rely on

    # ── model ──
    def load(self, info):
        self.cells = {(c['x'], c['y']): dict(type=c['type'], color=c.get('color'),
                                             open=c.get('is_open', False),
                                             locked=c.get('is_locked', False))
                      for c in info['cells']}
        a = info['agent']
        self.pos, self.dir = (a['x'], a['y']), a['dir']
        c = info['carrying']
        self.carrying = (c['type'], c['color']) if c else None

    def type_at(self, p):
        return self.cells[p]['type'] if p in self.cells else None

    def ahead(self, p=None, d=None):
        p, d = p or self.pos, self.dir if d is None else d
        return p[0] + DIR_DELTAS[d][0], p[1] + DIR_DELTAS[d][1]

    def do(self, action):
        if len(self.actions) >= MAX_ACTIONS:
            raise NoPlan('action budget')
        self.actions.append(action)
        f = self.ahead()
        cell = self.cells.get(f)
        if action == 'left':
            self.dir = (self.dir - 1) % 4
        elif action == 'right':
            self.dir = (self.dir + 1) % 4
        elif action == 'forward':
            if cell and (cell['type'] == 'empty' or cell['type'] == 'door' and cell['open']):
                self.pos = f
        elif action == 'pickup':
            if cell and cell['type'] in MOVABLE and not self.carrying:
                self.carrying = (cell['type'], cell['color'])
                self.cells[f] = dict(type='empty', color=None, open=False, locked=False)
        elif action == 'drop':
            if cell and cell['type'] == 'empty' and self.carrying:
                self.cells[f] = dict(type=self.carrying[0], color=self.carrying[1],
                                     open=False, locked=False)
                self.carrying = None
        elif action == 'toggle' and cell and cell['type'] == 'door':
            if not cell['locked']:
                cell['open'] = not cell['open']
            elif self.carrying == ('key', cell['color']):
                cell['open'], cell['locked'] = True, False
        self.after(action)

    def after(self, action):
        """Hook for modes that act on a real environment."""

    # ── paths ──
    def route(self, goal, start=None, force=False):
        """Cheapest list of poses to one where goal(pos, dir) holds.

        Closed doors cost one extra action. With force, locked doors and
        movable objects may be crossed at a high cost; see obstacle()."""
        starts = [start] if start else [(self.pos, self.dir)]
        dist, prev = {s: 0 for s in starts}, {}
        tie = itertools.count()
        heap = [(0, next(tie), s) for s in starts]
        while heap:
            cost, _, node = heapq.heappop(heap)
            if cost > dist[node]:
                continue
            p, d = node
            if goal(p, d):
                path = [node]
                while node in prev:
                    node = prev[node]
                    path.append(node)
                return path[::-1]
            steps = [((p, (d - 1) % 4), 1), ((p, (d + 1) % 4), 1)]
            f = self.ahead(p, d)
            cell = self.cells.get(f)
            if cell and f not in self.banned:
                extra = None
                if cell['type'] == 'empty':
                    extra = 1
                elif cell['type'] == 'door' and not cell['locked']:
                    extra = 1 if cell['open'] else 2
                elif force and cell['type'] == 'door':
                    extra = 100
                elif force and cell['type'] in MOVABLE:
                    extra = 30
                if extra:
                    steps.append(((f, d), extra))
            for nxt, c in steps:
                if cost + c < dist.get(nxt, 1e9):
                    dist[nxt] = cost + c
                    prev[nxt] = node
                    heapq.heappush(heap, (cost + c, next(tie), nxt))
        return None

    def obstacle(self, path):
        for p, _ in path[1:]:
            c = self.cells[p]
            if c['type'] in MOVABLE or c['type'] == 'door' and c['locked']:
                return p
        return None

    def follow(self, path):
        for (p, d), (q, e) in zip(path, path[1:]):
            if p == q:
                self.do('right' if (d + 1) % 4 == e else 'left')
                continue
            c = self.cells[q]
            if c['type'] == 'door' and not c['open']:
                self.do('toggle')
            self.do('forward')
            if self.pos != q:
                raise NoPlan('blocked')

    def facing(self, target):
        return lambda p, d: self.ahead(p, d) == target

    # ── sub-goals ──
    def remove(self, spot):
        if self.type_at(spot) == 'door':
            self.unlock(spot)
        else:
            self.pickup(spot)
            self.stash()

    def reach(self, goal):
        for _ in range(60):
            path = self.route(goal)
            if path:
                return self.follow(path)
            path = self.route(goal, force=True)
            if not path:
                raise NoPlan('unreachable')
            self.remove(self.obstacle(path))
        raise NoPlan('reach')

    def pickup(self, spot):
        if self.carrying:
            self.stash()
        self.reach(self.facing(spot))
        if self.carrying:
            self.stash()
            self.reach(self.facing(spot))
        self.do('pickup')

    def reachable(self):
        seen, todo = {self.pos}, [self.pos]
        while todo:
            p = todo.pop()
            for d in range(4):
                q = self.ahead(p, d)
                c = self.cells.get(q)
                if q not in seen and c and (c['type'] == 'empty' or
                                            c['type'] == 'door' and not c['locked']):
                    seen.add(q)
                    todo.append(q)
        return seen

    def stash(self):
        """Put the carried object down where it cuts nothing off."""
        if not self.carrying:
            return
        before = self.reachable()
        checked = {}

        def harmless(p, d):
            f = self.ahead(p, d)
            if self.type_at(f) != 'empty':
                return False
            if any(self.type_at(self.ahead(f, e)) == 'door' for e in range(4)):
                return False
            if (p, f) not in checked:
                saved, self.cells[f] = self.cells[f], dict(type='wall')
                keep, self.pos = self.pos, p
                checked[p, f] = self.reachable() == before - {f}
                self.cells[f], self.pos = saved, keep
            return checked[p, f]

        path = self.route(harmless) or self.route(lambda p, d: self.type_at(self.ahead(p, d)) == 'empty')
        if not path:
            raise NoPlan('nowhere to drop')
        self.follow(path)
        self.do('drop')

    def unlock(self, door):
        color = self.cells[door]['color']
        for _ in range(40):
            if not self.cells[door]['locked']:
                return
            if self.carrying == ('key', color):
                path = self.route(self.facing(door))
                if path:
                    self.follow(path)
                    self.do('toggle')
                    continue
                path = self.route(self.facing(door), force=True)
                if not path:
                    raise NoPlan('door unreachable')
                self.remove(self.obstacle(path))
                continue
            self.banned.append(door)
            try:
                self.pickup(self.nearest(lambda c: (c['type'], c['color']) == ('key', color)))
            finally:
                self.banned.remove(door)
        raise NoPlan('unlock')

    def nearest(self, match):
        spots = {p for p, c in self.cells.items() if match(c)}
        path = self.route(lambda p, d: self.ahead(p, d) in spots, force=True) if spots else None
        if not path:
            raise NoPlan('no such object')
        return self.ahead(*path[-1])

    # ── missions ──
    def room(self):
        """Cells of the starting room: everything reachable without a door."""
        seen, todo = {self.pos}, [self.pos]
        while todo:
            p = todo.pop()
            for d in range(4):
                q = self.ahead(p, d)
                if q not in seen and self.type_at(q) not in (None, 'wall'):
                    seen.add(q)
                    if self.type_at(q) != 'door':
                        todo.append(q)
        return seen

    def matcher(self, text):
        """Turn 'the red ball on your left' into a set of start positions or a test."""
        loc = next((v for k, v in LOC_PHRASES.items() if k in text), None)
        for k in LOC_PHRASES:
            text = text.replace(k, '')
        words = text.split()
        color = next((w for w in words if w in COLORS.values()), None)
        kind = next((w for w in words if w in MOVABLE + ('door',)), None)

        def match(c):
            return (c['type'] == kind if kind else c['type'] in MOVABLE) and \
                   (color is None or c['color'] == color)
        if not loc:
            return match
        d = {'front': self.dir, 'right': self.dir + 1,
             'behind': self.dir + 2, 'left': self.dir + 3}[loc] % 4
        dx, dy = DIR_DELTAS[d]
        room = self.room()
        chosen = [c for p, c in self.cells.items() if p in room and match(c)
                  and (p[0] - self.pos[0]) * dx + (p[1] - self.pos[1]) * dy > 0]
        return lambda c: any(c is k for k in chosen)

    def parse(self, text):
        """Mission text -> ordered list of (verb, matcher, ...)."""
        text = text.replace(',', '')
        if ' after you ' in text:
            a, b = text.split(' after you ', 1)
            return self.parse(b) + self.parse(a)
        for sep in (' then ', ' and '):
            if sep in text:
                a, b = text.split(sep, 1)
                return self.parse(a) + self.parse(b)
        text = text.strip()
        if text.startswith('put '):
            a, b = text[4:].split(' next to ')
            return [('put', self.matcher(a), self.matcher(b))]
        for verb in ('go to', 'pick up', 'open'):
            if text.startswith(verb):
                return [(verb, self.matcher(text[len(verb):]))]
        raise NoPlan(f'mission: {text}')

    def achieve(self, verb, match, dest=None):
        if verb == 'go to':
            self.reach(self.facing(self.nearest(match)))
        elif verb == 'pick up':
            if self.carrying:
                self.stash()
            self.pickup(self.nearest(match))
        elif verb == 'open':
            door = self.nearest(match)
            if self.cells[door]['locked']:
                return self.unlock(door)
            self.reach(self.facing(door))
            if self.cells[door]['open']:
                self.do('toggle')
            self.do('toggle')
        elif verb == 'put':
            self.put(match, dest)

    def put(self, match, dest):
        if self.carrying:
            self.stash()
        spots = [p for p, c in self.cells.items() if dest(c)]

        def beside(p, d):
            f = self.ahead(p, d)
            return self.type_at(f) == 'empty' and any(
                abs(f[0] - s[0]) + abs(f[1] - s[1]) == 1 for s in spots)

        for _ in range(60):
            # A key left over from unlocking a door is not the cargo
            if not (self.carrying and match(dict(type=self.carrying[0], color=self.carrying[1]))):
                self.stash()
                item = self.nearest(match)
                self.reach(self.facing(item))
                # Open the whole way first, so the object is carried only once
                path = self.route(beside, force=True)
                if not path:
                    raise NoPlan('no drop cell')
                block = self.obstacle(path)
                if block:
                    self.remove(block)
                    continue
                self.pickup(item)
            path = self.route(beside)
            if path:
                self.follow(path)
                return self.do('drop')
            path = self.route(beside, force=True)
            if not path:
                raise NoPlan('no drop cell')
            self.remove(self.obstacle(path))
        raise NoPlan('put')

    def run(self, mission):
        for goal in self.parse(mission):
            self.achieve(*goal)


# ── Modes ───────────────────────────────────────────────────────────────

def solve_blind(grid_info, mission):
    world = World()
    world.load(grid_info)
    world.run(mission)
    return world.actions


class OpenWorld(World):
    def __init__(self, env):
        super().__init__()
        self.env = env
        self.success = False
        self.sync()

    def sync(self):
        """Re-read the env, keeping cell dicts that did not change."""
        from engine.grid import grid_to_dict
        old = self.cells
        self.load(grid_to_dict(self.env))
        for p, c in self.cells.items():
            if old.get(p) == c:
                self.cells[p] = old[p]

    def after(self, action):
        _, reward, done, truncated, _ = self.env.step(ACTION_MAP[action])
        self.sync()
        if done or truncated:
            self.success = done and reward > 0
            raise Finished


def solve_with_env(env):
    world = OpenWorld(env)
    try:
        world.run(env.unwrapped.mission)
    except (Finished, NoPlan):
        pass
    return world.success, world.actions


class FogWorld(World):
    def __init__(self, fog):
        super().__init__()
        self.fog = fog
        self.success = False
        self.dir = fog.obs['direction']
        self.cells[self.pos] = dict(type='empty', color=None, open=False, locked=False)
        self.look(fog.obs)

    def look(self, obs):
        for vx in range(7):
            for vy in range(7):
                kind, color, state = (int(v) for v in obs['image'][vx, vy])
                if kind == 0 or (vx, vy) == (3, 6):
                    continue
                p = view_to_world(vx - 3, 6 - vy, *self.pos, self.dir)
                door = OBJ_TYPES[kind] == 'door'
                self.cells[p] = dict(type=OBJ_TYPES[kind],
                                     color=None if kind == 1 else COLORS[color],
                                     open=door and state == 0, locked=door and state == 2)

    def after(self, action):
        obs, reward, done, truncated, _ = self.fog.step(action)
        self.look(obs)
        if done or truncated:
            self.success = done and reward > 0
            raise Finished

    def explore(self):
        def frontier(p, d):
            return self.type_at(p) in ('empty', 'door') and self.ahead(p, d) not in self.cells
        path = self.route(frontier)
        if path:
            goal = self.ahead(*path[-1])
            for a, b in zip(path, path[1:]):
                self.follow([a, b])
                if goal in self.cells:
                    return
        else:
            self.reach(frontier)


def solve_fog(fog_env):
    world = FogWorld(fog_env)
    try:
        while True:
            try:
                world.run(fog_env.mission)
                break
            except NoPlan:
                world.explore()
    except (Finished, NoPlan):
        pass
    return world.success, world.actions
