"""
ECE 276B – Project 1: Dynamic Programming for the Door & Key Problem

Part A: Optimal policy per known environment  (7 maps)
Part B: Single universal policy for all 36 random 10×10 environments

State encodings
    Part A : (col, row, dir, has_key, door_open)
    Part B : (col, row, dir, has_key, doorA_open, doorB_open, key_idx, goal_idx)

MiniGrid direction indices: 0=right  1=down  2=left  3=up
"""

import os
import pickle
import numpy as np
from utils import step_cost, load_env, load_random_env, draw_gif_from_seq
from gymnasium.envs.registration import register
from minigrid.envs.doorkey import DoorKeyEnv
from minigrid.core.world_object import Key, Door, Goal

MF = 0  # Move Forward
TL = 1  # Turn Left
TR = 2  # Turn Right
PK = 3  # Pick Up Key
UD = 4  # Unlock Door
ACTIONS = [MF, TL, TR, PK, UD]

# (Δcol, Δrow) for each MiniGrid direction index
DIR_DELTA = {0: (1, 0), 1: (0, 1), 2: (-1, 0), 3: (0, -1)}

# Map a MiniGrid dir_vec tuple → direction index
VEC_TO_DIR = {(1, 0): 0, (0, 1): 1, (-1, 0): 2, (0, -1): 3}

INF = float('inf')


class DoorKey10x10Env(DoorKeyEnv):
    def __init__(self, **kwargs):
        super().__init__(size=10, **kwargs)


register(
    id='MiniGrid-DoorKey-10x10-v0',
    entry_point='__main__:DoorKey10x10Env',
)


# ---------------------------------------------------------------------------
#  PART A – KNOWN MAPS
# ---------------------------------------------------------------------------

def parse_known_env(env, info):
    """Return a plain-Python map descriptor from a loaded known environment."""
    H, W = info['height'], info['width']
    grid = env.unwrapped.grid

    walls = frozenset(
        (c, r)
        for r in range(H)
        for c in range(W)
        if grid.get(c, r) is not None and grid.get(c, r).type == 'wall'
    )

    key_pos  = tuple(map(int, info['key_pos']))  if 'key_pos'  in info else None
    door_pos = tuple(map(int, info['door_pos'])) if 'door_pos' in info else None
    goal_pos = tuple(map(int, info['goal_pos']))

    door_init_open = False
    if door_pos is not None:
        cell = grid.get(door_pos[0], door_pos[1])
        door_init_open = bool(getattr(cell, 'is_open', False))

    return dict(H=H, W=W, walls=walls, key_pos=key_pos,
                door_pos=door_pos, door_init_open=door_init_open, goal_pos=goal_pos)


def enumerate_states_known(mi):
    """
    Build the full state space  (col, row, dir, has_key, door_open).

    has_key   – both values only when a key exists; otherwise fixed False.
    door_open – both values only when the door starts locked; fixed True when
                there is no door OR the door already starts open.  This means
                the init state must also use True in those cases (see doorkey_problem).
    """
    key_vals  = (False, True) if mi['key_pos'] is not None else (False,)
    door_vals = (True,) if (mi['door_pos'] is None or mi['door_init_open']) else (False, True)

    return [
        (c, r, d, hk, do)
        for r  in range(mi['H'])
        for c  in range(mi['W'])
        if (c, r) not in mi['walls']
        for d  in range(4)
        for hk in key_vals
        for do in door_vals
    ]


def transition_known(s, a, mi):
    """
    Deterministic transition f(s, a) for a known map.

    Invalid actions (move into wall, PK with no key present, etc.) are no-ops –
    state is unchanged but stage cost is still incurred. DP avoids them naturally.
    """
    c, r, d, hk, do = s
    walls, H, W = mi['walls'], mi['H'], mi['W']
    key_pos, door_pos = mi['key_pos'], mi['door_pos']

    if a == TL:
        return (c, r, (d - 1) % 4, hk, do)

    if a == TR:
        return (c, r, (d + 1) % 4, hk, do)

    if a == MF:
        dc, dr = DIR_DELTA[d]
        nc, nr = c + dc, r + dr
        if not (0 <= nc < W and 0 <= nr < H):
            return s
        if (nc, nr) in walls:
            return s
        if door_pos is not None and (nc, nr) == door_pos and not do:
            return s
        # Key is a solid object (can_overlap=False); blocks movement until picked up
        if key_pos is not None and not hk and (nc, nr) == key_pos:
            return s
        return (nc, nr, d, hk, do)

    if a == PK:
        # MiniGrid pickup acts on the cell the agent is FACING, not standing on.
        # The agent must be adjacent to and facing the key – identical semantics to UD.
        if key_pos is not None and not hk:
            dc, dr = DIR_DELTA[d]
            if (c + dc, r + dr) == key_pos:
                return (c, r, d, True, do)
        return s

    if a == UD:
        if door_pos is not None and hk and not do:
            dc, dr = DIR_DELTA[d]
            if (c + dc, r + dr) == door_pos:
                return (c, r, d, hk, True)
        return s

    return s


def dp_known(mi):
    """
    Synchronous value iteration for one known map.

    Bellman update:  V(s) = min_u [ l(u) + V(f(s, u)) ]   with gamma = 1
    Runs until convergence (no V value changes).
    """
    goal   = mi['goal_pos']
    states = enumerate_states_known(mi)

    V      = {s: (0 if (s[0], s[1]) == goal else INF) for s in states}
    policy = {s: None for s in states}

    for iteration in range(10_000):
        V_new, converged = {}, True

        for s in states:
            if (s[0], s[1]) == goal:
                V_new[s] = 0
                continue

            best_val, best_act = INF, None
            for a in ACTIONS:
                ns = transition_known(s, a, mi)
                vn = V[ns]
                if vn < INF:
                    q = step_cost(a) + vn
                    if q < best_val:
                        best_val, best_act = q, a

            V_new[s]  = best_val
            policy[s] = best_act
            if V_new[s] != V[s]:
                converged = False

        V = V_new
        if converged:
            print(f"    [VI] Converged in {iteration + 1} iteration(s) | {len(states)} states.")
            break

    return policy, V


def rollout(policy, init_state, is_goal_fn, trans_fn, max_steps=500):
    """Execute the greedy policy and return the action sequence."""
    state, seq = init_state, []
    for step_idx in range(max_steps):
        if is_goal_fn(state):
            break
        a = policy.get(state)
        if a is None:
            print(f"    [Warning] No action for state {state} at step {step_idx}.")
            break
        seq.append(a)
        state = trans_fn(state, a)
    return seq


def doorkey_problem(env, info):
    """Solve one known-map environment and return the optimal action sequence."""
    mi = parse_known_env(env, info)

    ic = int(info['init_agent_pos'][0])
    ir = int(info['init_agent_pos'][1])
    d0 = VEC_TO_DIR[tuple(map(int, info['init_agent_dir']))]
    # door_open must be True when no door exists: enumerate_states_known fixes
    # door_vals to (True,) in that case, so using False would place init outside
    # the state space and policy.get() would silently return None every step.
    do_init = (mi['door_pos'] is None) or mi['door_init_open']
    init = (ic, ir, d0, False, do_init)

    print(f"    Grid {mi['W']}x{mi['H']} | key={mi['key_pos']} | "
          f"door={mi['door_pos']} | goal={mi['goal_pos']}")

    policy, V = dp_known(mi)

    print(f"    Optimal cost: {V.get(init, INF)}")
    seq = rollout(policy, init,
                  is_goal_fn=lambda s: (s[0], s[1]) == mi['goal_pos'],
                  trans_fn=lambda s, a: transition_known(s, a, mi))
    print(f"    Sequence ({len(seq)} steps): {seq}")
    return seq


# ---------------------------------------------------------------------------
#  PART B – RANDOM 10×10 MAPS
# ---------------------------------------------------------------------------

_RH, _RW = 10, 10

KEY_LOCS  = [(2, 2), (2, 3), (1, 6)]   # three possible key positions
GOAL_LOCS = [(6, 1), (7, 3), (6, 6)]   # three possible goal positions
DOOR_A    = (5, 3)                      # door index 0
DOOR_B    = (5, 7)                      # door index 1


def _build_random_walls():
    """Perimeter walls + interior vertical wall at col=5, excluding door cells."""
    w = set()
    for c in range(_RW):
        w.add((c, 0)); w.add((c, _RH - 1))
    for r in range(1, _RH - 1):
        w.add((0, r)); w.add((_RW - 1, r))
    for r in range(1, _RH - 1):
        if (5, r) not in (DOOR_A, DOOR_B):
            w.add((5, r))
    return frozenset(w)


R_WALLS    = _build_random_walls()
R_INIT_POS = (4, 8)
R_INIT_DIR = 3  # up


def enumerate_states_random():
    """
    Full state space for all 36 random environments combined.

    State = (col, row, dir, has_key, dA_open, dB_open, key_idx, goal_idx)
    Encoding key_idx and goal_idx into the state lets one value function
    cover every environment simultaneously (~16 700 total states).
    """
    return [
        (c, r, d, hk, dA, dB, ki, gi)
        for r  in range(_RH)
        for c  in range(_RW)
        if (c, r) not in R_WALLS
        for d  in range(4)
        for hk in (False, True)
        for dA in (False, True)
        for dB in (False, True)
        for ki in range(3)
        for gi in range(3)
    ]


def transition_random(s, a):
    """Deterministic transition for the random 10x10 layout."""
    c, r, d, hk, dA, dB, ki, gi = s
    key_pos = KEY_LOCS[ki]

    if a == TL:
        return (c, r, (d - 1) % 4, hk, dA, dB, ki, gi)

    if a == TR:
        return (c, r, (d + 1) % 4, hk, dA, dB, ki, gi)

    if a == MF:
        dc, dr = DIR_DELTA[d]
        nc, nr = c + dc, r + dr
        if (nc, nr) in R_WALLS:
            return s
        if (nc, nr) == DOOR_A and not dA:
            return s
        if (nc, nr) == DOOR_B and not dB:
            return s
        # Key blocks movement until picked up
        if not hk and (nc, nr) == key_pos:
            return s
        return (nc, nr, d, hk, dA, dB, ki, gi)

    if a == PK:
        # MiniGrid pickup acts on the cell the agent is FACING, not standing on.
        if not hk:
            dc, dr = DIR_DELTA[d]
            if (c + dc, r + dr) == key_pos:
                return (c, r, d, True, dA, dB, ki, gi)
        return s

    if a == UD:
        dc, dr = DIR_DELTA[d]
        fc, fr = c + dc, r + dr
        if hk:
            if not dA and (fc, fr) == DOOR_A:
                return (c, r, d, hk, True, dB, ki, gi)
            if not dB and (fc, fr) == DOOR_B:
                return (c, r, d, hk, dA, True, ki, gi)
        return s

    return s


def dp_random():
    """
    Value iteration over the augmented state space.

    One pass produces a policy valid for all 36 random environments.
    The goal condition checks GOAL_LOCS[goal_idx] so each variant
    converges to its own goal within the shared value function.
    """
    print("  Building random-map state space ...")
    states = enumerate_states_random()
    print(f"  Total states: {len(states):,}")

    is_goal = lambda s: (s[0], s[1]) == GOAL_LOCS[s[7]]

    V      = {s: (0 if is_goal(s) else INF) for s in states}
    policy = {s: None for s in states}

    for iteration in range(10_000):
        V_new, converged = {}, True

        for s in states:
            if is_goal(s):
                V_new[s] = 0
                continue

            best_val, best_act = INF, None
            for a in ACTIONS:
                ns = transition_random(s, a)
                vn = V[ns]
                if vn < INF:
                    q = step_cost(a) + vn
                    if q < best_val:
                        best_val, best_act = q, a

            V_new[s]  = best_val
            policy[s] = best_act
            if V_new[s] != V[s]:
                converged = False

        V = V_new
        if converged:
            print(f"  [VI] Converged in {iteration + 1} iteration(s).")
            break

    return policy, V


def build_random_init_state(info):
    """Map a loaded random-env info dict to the corresponding initial DP state."""
    kp = tuple(map(int, info['key_pos']))
    gp = tuple(map(int, info['goal_pos']))

    if kp not in KEY_LOCS:
        raise ValueError(f"Key position {kp} not in KEY_LOCS {KEY_LOCS}")
    if gp not in GOAL_LOCS:
        raise ValueError(f"Goal position {gp} not in GOAL_LOCS {GOAL_LOCS}")

    ki, gi = KEY_LOCS.index(kp), GOAL_LOCS.index(gp)

    dA_open = dB_open = False
    for dp, is_open in zip(info['door_pos'], info['door_open']):
        t = tuple(map(int, dp))
        if   t == DOOR_A: dA_open = bool(is_open)
        elif t == DOOR_B: dB_open = bool(is_open)

    return (*R_INIT_POS, R_INIT_DIR, False, dA_open, dB_open, ki, gi)


# ---------------------------------------------------------------------------
#  RUNNER FUNCTIONS
# ---------------------------------------------------------------------------

KNOWN_ENV_PATHS = [
    "./envs/known_envs/doorkey-5x5-normal.env",
    "./envs/known_envs/doorkey-6x6-normal.env",
    "./envs/known_envs/doorkey-8x8-normal.env",
    "./envs/known_envs/doorkey-6x6-direct.env",
    "./envs/known_envs/doorkey-8x8-direct.env",
    "./envs/known_envs/doorkey-6x6-shortcut.env",
    "./envs/known_envs/doorkey-8x8-shortcut.env",
]


def partA():
    """Solve all 7 known-map environments and save a GIF for each."""
    os.makedirs("./gif", exist_ok=True)

    for path in KNOWN_ENV_PATHS:
        if not os.path.exists(path):
            print(f"[Skip] {path} - file not found.")
            continue

        name = os.path.splitext(os.path.basename(path))[0]
        print(f"\n> {name}")

        env, info = load_env(path)
        seq       = doorkey_problem(env, info)

        gif_path = f"./gif/{name}.gif"
        draw_gif_from_seq(seq, load_env(path)[0], path=gif_path)
        print(f"  GIF saved -> {gif_path}")


def partB():
    """Compute the universal policy, run it on a random env, then validate all 36."""
    os.makedirs("./gif", exist_ok=True)
    env_folder = "./envs/random_envs"

    print("\n> Part B - computing universal policy ...")
    policy, V = dp_random()

    env, info, env_path = load_random_env(env_folder)
    name = os.path.splitext(os.path.basename(env_path))[0]
    print(f"\n  Selected environment: {name}")

    init = build_random_init_state(info)
    print(f"  Initial state : {init}")
    print(f"  Optimal cost  : {V.get(init, INF)}")

    seq = rollout(policy, init,
                  is_goal_fn=lambda s: (s[0], s[1]) == GOAL_LOCS[s[7]],
                  trans_fn=transition_random)
    print(f"  Sequence ({len(seq)} steps): {seq}")

    gif_path = f"./gif/random_{name}.gif"
    draw_gif_from_seq(seq, env, path=gif_path)
    print(f"  GIF saved -> {gif_path}")

    # Validate the single policy across every environment in the folder
    print("\n  Validating universal policy on all random envs ...")
    env_files = sorted(f for f in os.listdir(env_folder) if f.endswith(".env"))
    successes = 0

    for env_file in env_files:
        with open(os.path.join(env_folder, env_file), "rb") as f:
            env_i = pickle.load(f)

        info_i = {
            "height": env_i.unwrapped.height,
            "width":  env_i.unwrapped.width,
            "init_agent_pos": env_i.unwrapped.agent_pos,
            "init_agent_dir": env_i.unwrapped.dir_vec,
            "door_pos": [], "door_open": [],
        }
        for row in range(info_i['height']):
            for col in range(info_i['width']):
                cell = env_i.unwrapped.grid.get(col, row)
                if isinstance(cell, Key):
                    info_i['key_pos']  = np.array([col, row])
                elif isinstance(cell, Door):
                    info_i['door_pos'].append(np.array([col, row]))
                    info_i['door_open'].append(cell.is_open)
                elif isinstance(cell, Goal):
                    info_i['goal_pos'] = np.array([col, row])

        try:
            init_i = build_random_init_state(info_i)
            cost_i = V.get(init_i, INF)
            ok     = cost_i < INF
        except ValueError:
            ok, cost_i = False, INF

        print(f"    {'OK' if ok else 'FAIL'} {env_file:40s}  cost={cost_i}")
        if ok:
            successes += 1

    print(f"\n  Solved {successes}/{len(env_files)} environments with the universal policy.")


if __name__ == "__main__":
    partA()
    partB()