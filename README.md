# Autonomous Grid-World Navigation with Dynamic Programming

**Computing the lowest-cost sequence of actions for an agent that must find a key, unlock a door, and reach a goal, guaranteed optimal and solved for every map variation at once.**

An agent in a maze can move forward, turn left or right, pick up a key, or unlock a door, and each action uses a different amount of energy. This project formulates the task as a deterministic optimal control problem and solves it with dynamic programming (value iteration). The result is a policy that is provably optimal for each known map. For the randomized maps, a single policy covers all 36 layouts without re-planning.

<p align="center">
  <img src="gif/doorkey-8x8-normal.gif" width="300" alt="Agent picks up the key, unlocks the door, and reaches the goal">
  &nbsp;&nbsp;
  <img src="gif/random_DoorKey-10x10-19.gif" width="300" alt="Universal policy solving a random 10x10 map">
  <br><em>Left: optimal plan on a known 8×8 map. Right: the universal policy on one of the random 10×10 maps.</em>
</p>

## Highlights

- **Optimal plans for 7 known maps** (5×5 to 8×8), each solved by value iteration over its full state space of 112–480 states, converging in 12–25 iterations.
- **One universal policy for 36 random 10×10 maps.** Key position, goal position, and both door states are encoded into the state, giving a single 16,704-state problem. It converges in 25 iterations and solves **36/36 environments** with no re-computation, at optimal costs from 14 to 53.
- **Energy-aware costs:** turning costs 1, picking up the key 2, moving forward 3, and unlocking a door 5. The policy finds the cheapest plan, which is not always the shortest path; it skips the key entirely when a door is already open.
- **Exact deterministic transition model** that matches MiniGrid semantics, including keys that block movement and interactions with the cell the agent faces.

## How it works

The problem is a deterministic shortest-path problem. Each state is `(x, y, direction, has_key, door_open)`; the random-map variant adds `key_index` and `goal_index`. Starting from `V(goal) = 0`, synchronous value iteration applies the Bellman update

```
V(s) = min_u [ cost(u) + V(f(s, u)) ]
```

until no value changes. The optimal policy picks the minimizing action in each state, and the action sequence for a map is read off by rolling that policy forward from the start state.

## Repository structure

```
doorkey.py      # state space, transition model, value iteration, Part A and Part B drivers
utils.py        # environment loading, stage costs, stepping, and GIF rendering
create_env.py   # environment generation (provided)
example.py      # MiniGrid usage example (provided)
envs/           # 7 known maps and 36 random 10x10 maps
gif/            # rendered optimal trajectories
report/         # project report (PDF)
```

## Getting started

```bash
pip install -r requirements.txt
python doorkey.py
```

By default, `doorkey.py` runs **Part A**: it solves the 7 known maps and writes a GIF for each to `gif/`. To run **Part B** (the universal policy for the random maps, validated on all 36), call `partB()` in the `if __name__ == "__main__":` block.

## Report

The full formulation, algorithm, and results are in [`report/Gridworld_Dynamic_Programming_Report.pdf`](report/Gridworld_Dynamic_Programming_Report.pdf).

## Tech stack

Python · NumPy · Gymnasium / MiniGrid · imageio

---

<sub>Developed as a course project for ECE 276B: Planning & Learning in Robotics at UC San Diego (Spring 2026). The environments and the MiniGrid utilities (`utils.py`, `create_env.py`, `example.py`) were provided by the course.</sub>
