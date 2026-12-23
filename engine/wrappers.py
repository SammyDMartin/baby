"""Environment wrappers for ChildAI challenge modes.

FogEnv: Enforces partial observability (7x7 agent-relative view).
OneWayDoorWrapper: Doors close and lock behind the agent.
"""
import gymnasium as gym
import numpy as np
from babyai_api import decode_obs, view_to_world  # noqa: F401  (re-exported)
from engine.grid import ACTION_MAP

INT_TO_ACTION = {v: k for k, v in ACTION_MAP.items()}


# ── FogEnv ──────────────────────────────────────────────────────────────

class FogEnv:
    """Restricted environment enforcing partial observability.

    The solver gets:
      - step(action) -> obs, reward, done, truncated, info
      - obs:              the latest observation (starting view before any step)
      - obs['image']:     7x7x3 partial view (agent-relative)
      - obs['direction']: agent's absolute direction (0=right,1=down,2=left,3=up)
      - obs['mission']:   mission text

    The solver does NOT get:
      - Full grid (env.unwrapped.grid)
      - Agent world position (env.unwrapped.agent_pos)
      - Carrying state (env.unwrapped.carrying)

    The view is agent-relative: agent is always at
    view_x=3, view_y=6 facing toward view_y=0. Index as image[view_x, view_y].

    Each cell in obs['image'] is (object_type_idx, color_idx, state).
    Use decode_obs() to get a readable list of visible objects.
    """

    def __init__(self, env):
        self._env = env
        self._mission = None
        self._obs = None
        self._actions = []  # record for verification
        self._done = False

    def step(self, action):
        """Take an action. Accepts int or action name string."""
        if self._done:
            raise RuntimeError("Episode is done. Cannot step further.")
        if isinstance(action, str):
            action_int = ACTION_MAP[action]
            action_name = action
        else:
            action_int = int(action)
            action_name = INT_TO_ACTION.get(action_int, str(action_int))

        self._actions.append(action_name)
        obs, reward, done, truncated, info = self._env.step(action_int)
        self._done = done or truncated
        self._obs = self._filter(obs)
        return self._obs, reward, done, truncated, {}

    def reset(self, **kwargs):
        """Reset the environment. Returns (obs, info)."""
        self._actions = []
        self._done = False
        obs, info = self._env.reset(**kwargs)
        self._mission = obs.get('mission', '')
        self._obs = self._filter(obs)
        return self._obs, {}

    def _filter(self, obs):
        return {
            'image': np.array(obs['image']),
            'direction': int(obs.get('direction', self._env.unwrapped.agent_dir)),
            'mission': self._mission or obs.get('mission', ''),
        }

    @property
    def obs(self):
        """Latest observation. Before the first step, the starting view."""
        return self._obs

    @property
    def mission(self):
        return self._mission

    @property
    def actions_taken(self):
        """Actions taken so far (string names), for verification."""
        return list(self._actions)

    def close(self):
        self._env.close()

    def __getattr__(self, name):
        blocked = {
            'unwrapped', 'grid', 'agent_pos', 'agent_dir', 'carrying',
            'gen_obs', 'step_count',
        }
        if name in blocked:
            raise AttributeError(
                f"FogEnv: access to '{name}' is blocked. "
                f"Use step()/reset() and obs['image']/obs['direction']/obs['mission'] only."
            )
        raise AttributeError(f"'{type(self).__name__}' has no attribute '{name}'")


# ── OneWayDoorWrapper ───────────────────────────────────────────────────

class OneWayDoorWrapper(gym.Wrapper):
    """Doors close and lock behind the agent after passing through.

    When the agent moves off a door cell, that door closes and locks.
    The agent cannot return the way it came. Forces forward-only planning.

    In MiniGrid, open doors are passable (agent stands on the door cell).
    This wrapper detects when the agent leaves a door cell and locks it.
    """

    def __init__(self, env):
        super().__init__(env)
        self._on_door = False
        self._door_pos = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        pos = tuple(self.unwrapped.agent_pos)
        cell = self.unwrapped.grid.get(*pos)
        self._on_door = bool(cell and cell.type == 'door' and cell.is_open)
        self._door_pos = pos if self._on_door else None
        return obs, info

    def step(self, action):
        old_pos = tuple(self.unwrapped.agent_pos)
        was_on_door = self._on_door
        door_pos = self._door_pos

        obs, reward, done, truncated, info = self.env.step(action)

        new_pos = tuple(self.unwrapped.agent_pos)

        # If agent was on an open door and moved off, lock it behind them
        if was_on_door and door_pos and old_pos != new_pos:
            grid = self.unwrapped.grid
            door_cell = grid.get(*door_pos)
            if door_cell and door_cell.type == 'door' and door_cell.is_open:
                door_cell.is_open = False
                door_cell.is_locked = True

        # Track if agent is now on a door cell
        cell = self.unwrapped.grid.get(*new_pos)
        if cell and cell.type == 'door' and cell.is_open:
            self._on_door = True
            self._door_pos = new_pos
        else:
            self._on_door = False
            self._door_pos = None

        return obs, reward, done, truncated, info


WRAPPERS = {'oneway': OneWayDoorWrapper}


def make_env(env_id, wrapper=None):
    """gym.make plus the named challenge wrapper, if any."""
    env = gym.make(env_id)
    return WRAPPERS[wrapper](env) if wrapper else env
