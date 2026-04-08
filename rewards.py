"""
Reward shaping with potential-based dense rewards (Ng et al., 1999).
Supports navigation, collection, and multi-agent scenarios.
"""

import math


def _manhattan(a, b) -> float:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _potential(pos, goal, grid_size: int) -> float:
    if goal is None:
        return 0.0
    return -_manhattan(pos, goal) / ((grid_size - 1) * 2)


def compute_reward(
    task_name: str,
    state: dict,
    action: int,
    next_state: dict,
    task_cfg: dict,
    agent_id: int = 0,
) -> float:
    """
    Reward function with two modes:
    - Sparse: clean signal for Q-learning (step penalty + terminal rewards)
    - Shaped: potential-based dense rewards for analysis/display
    Uses sparse by default for correct Q-learning convergence.
    """
    task_type = task_cfg.get("type", "navigation")
    grid_size = task_cfg.get("grid_size", 5)
    goal = task_cfg.get("goal")
    criterion = task_cfg.get("success_criterion", "")

    prev_pos = tuple(state.get("position", [0, 0]))
    curr_pos = tuple(next_state.get("position", [0, 0]))

    reward = -0.1  # step penalty

    # Terminal rewards
    if next_state.get("at_goal"):
        reward += 10.0
    if next_state.get("item_collected"):
        reward += 2.0
    if next_state.get("all_collected"):
        reward += 5.0

    # Collision penalties
    if next_state.get("hit_wall"):
        reward -= 1.0
    if next_state.get("hit_obstacle"):
        reward -= 2.0

    # Mild distance shaping (small coefficient to not dominate Q-values)
    if goal and task_type == "navigation":
        prev_dist = _manhattan(prev_pos, goal)
        curr_dist = _manhattan(curr_pos, goal)
        reward += 0.1 * (prev_dist - curr_dist)  # +0.1 for getting closer

    if task_type == "collection":
        items_prev = state.get("items_remaining", [])
        items_curr = next_state.get("items_remaining", [])
        if items_prev:
            nearest_prev = min(_manhattan(prev_pos, tuple(i)) for i in items_prev)
            nearest_curr = min(_manhattan(curr_pos, tuple(i)) for i in items_curr) if items_curr else 0
            reward += 0.1 * (nearest_prev - nearest_curr)

    # Multi-agent modifiers
    if task_cfg.get("multi_agent"):
        other_pos = next_state.get("other_agent_pos")
        if criterion == "first_to_goal" and goal and other_pos:
            my_dist = _manhattan(curr_pos, goal)
            their_dist = _manhattan(tuple(other_pos), goal)
            if their_dist < my_dist:
                reward -= 0.1
        elif criterion == "all_items_collected":
            items = next_state.get("items_remaining", [])
            if items:
                nearest = min(_manhattan(curr_pos, tuple(i)) for i in items)
                reward += 0.05 * (1.0 / (nearest + 1))

    return round(reward, 4)
