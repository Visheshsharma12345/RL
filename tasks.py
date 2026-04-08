"""
Task registry with procedural generation and difficulty scaling.
"""

import random
from typing import Optional

ACTIONS = {0: "up", 1: "down", 2: "left", 3: "right"}

DIFFICULTY = {
    "easy":   {"grid_size": 5, "max_steps_multiplier": 3.0, "obstacle_density": 0.05},
    "medium": {"grid_size": 7, "max_steps_multiplier": 2.0, "obstacle_density": 0.12},
    "hard":   {"grid_size": 9, "max_steps_multiplier": 1.5, "obstacle_density": 0.20},
}

STATIC_TASKS = {
    "navigate_to_goal": {
        "description": "Navigate from start to goal on a grid.",
        "type": "navigation",
        "grid_size": 5,
        "start": (0, 0),
        "goal": (4, 4),
        "obstacles": [],
        "items": [],
        "max_steps": 20,
        "success_criterion": "agent_at_goal",
        "difficulty": "easy",
        "multi_agent": False,
    },
    "collect_items": {
        "description": "Collect all items before running out of steps.",
        "type": "collection",
        "grid_size": 5,
        "start": (0, 0),
        "goal": None,
        "obstacles": [],
        "items": [(1, 2), (3, 1), (4, 4)],
        "max_steps": 30,
        "success_criterion": "all_items_collected",
        "difficulty": "easy",
        "multi_agent": False,
    },
    "avoid_obstacles": {
        "description": "Reach the goal while avoiding obstacles.",
        "type": "navigation",
        "grid_size": 5,
        "start": (0, 0),
        "goal": (4, 4),
        "obstacles": [(1, 1), (2, 2), (3, 3)],
        "items": [],
        "max_steps": 25,
        "success_criterion": "agent_at_goal_no_collision",
        "difficulty": "medium",
        "multi_agent": False,
    },
    "multi_agent_race": {
        "description": "Two agents race to reach the goal first.",
        "type": "navigation",
        "grid_size": 7,
        "start": (0, 0),
        "start_agent2": (6, 6),
        "goal": (3, 3),
        "obstacles": [(1, 2), (2, 4), (4, 1), (5, 3)],
        "items": [],
        "max_steps": 30,
        "success_criterion": "first_to_goal",
        "difficulty": "medium",
        "multi_agent": True,
    },
    "cooperative_collect": {
        "description": "Two agents cooperate to collect all items faster.",
        "type": "collection",
        "grid_size": 7,
        "start": (0, 0),
        "start_agent2": (6, 0),
        "goal": None,
        "obstacles": [(2, 2), (4, 4)],
        "items": [(0, 6), (3, 3), (6, 6), (1, 5), (5, 1)],
        "max_steps": 40,
        "success_criterion": "all_items_collected",
        "difficulty": "hard",
        "multi_agent": True,
    },
}

TASKS = dict(STATIC_TASKS)


def generate_task(
    task_type: str = "navigation",
    difficulty: str = "medium",
    seed: Optional[int] = None,
    multi_agent: bool = False,
) -> dict:
    rng = random.Random(seed)
    cfg = DIFFICULTY[difficulty]
    g = cfg["grid_size"]
    n_obstacles = int(g * g * cfg["obstacle_density"])
    max_steps = int(g * g * cfg["max_steps_multiplier"] / 3)

    all_cells = [(r, c) for r in range(g) for c in range(g)]
    start, goal = (0, 0), (g - 1, g - 1)
    forbidden = {start, goal, (0, 1), (1, 0), (g-1, g-2), (g-2, g-1)}
    candidates = [cell for cell in all_cells if cell not in forbidden]
    rng.shuffle(candidates)

    obstacles = candidates[:n_obstacles]
    remaining = candidates[n_obstacles:]

    if task_type == "collection":
        n_items = max(2, g // 2)
        items = remaining[:n_items]
        task_goal, criterion = None, "all_items_collected"
        desc = f"Collect {n_items} items on a {g}x{g} grid."
    else:
        items, task_goal = [], goal
        criterion = "agent_at_goal_no_collision" if obstacles else "agent_at_goal"
        desc = f"Navigate to goal on a {g}x{g} grid with {len(obstacles)} obstacles."

    task = {
        "description": desc, "type": task_type, "grid_size": g,
        "start": start, "goal": task_goal, "obstacles": obstacles,
        "items": items, "max_steps": max(int(g * 1.5), max_steps),
        "success_criterion": criterion, "difficulty": difficulty,
        "multi_agent": multi_agent, "seed": seed,
    }
    if multi_agent:
        task["start_agent2"] = (g - 1, 0)
    return task


def register_task(name: str, task: dict):
    TASKS[name] = task
