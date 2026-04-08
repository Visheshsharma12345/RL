"""
Core Mini-RL Environment — Gym-compatible interface.
Supports single-agent and multi-agent tasks with full trajectory logging.
"""

from mini_rl.tasks import TASKS, ACTIONS
from mini_rl.rewards import compute_reward


class MiniRLEnv:
    """
    A lightweight grid-world RL environment.

    Observation space: dict with position, items_remaining, at_goal, step
    Action space: Discrete(4) — 0=up, 1=down, 2=left, 3=right
    """

    metadata = {"render_modes": ["ansi"]}

    def __init__(self, task_name: str = "navigate_to_goal"):
        assert task_name in TASKS, f"Unknown task '{task_name}'. Available: {list(TASKS.keys())}"
        self.task_name = task_name
        self.task = TASKS[task_name]
        self.state = {}
        self.step_count = 0
        self.done = False
        self.trajectory = []   # full episode history for analysis
        self.reset()

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def reset(self) -> dict:
        self.step_count = 0
        self.done = False
        self.trajectory = []
        self.state = {
            "position": list(self.task["start"]),
            "at_goal": False,
            "hit_wall": False,
            "hit_obstacle": False,
            "item_collected": False,
            "all_collected": False,
            "items_remaining": [tuple(i) for i in self.task.get("items", [])],
            "collisions": 0,
            "total_reward": 0.0,
        }
        if self.task.get("multi_agent"):
            self.state["position_agent2"] = list(self.task.get("start_agent2", [0, 0]))
        return self._obs()

    def step(self, action: int, action_agent2: int = None) -> tuple:
        assert not self.done, "Episode finished. Call reset()."
        assert action in ACTIONS, f"Invalid action {action}. Valid: {list(ACTIONS.keys())}"

        prev_state = {k: (list(v) if isinstance(v, list) else v) for k, v in self.state.items()}
        self._apply_action(action, agent_id=0)

        if self.task.get("multi_agent") and action_agent2 is not None:
            self._apply_action(action_agent2, agent_id=1)

        self.step_count += 1

        reward = compute_reward(
            self.task_name, prev_state, action, self.state,
            task_cfg=self.task, agent_id=0
        )
        self.state["total_reward"] += reward
        self.done = self._check_done()

        info = {
            "step": self.step_count,
            "action": ACTIONS[action],
            "reward": reward,
            "collisions": self.state["collisions"],
        }

        obs = self._obs()
        self.trajectory.append({
            "step": self.step_count,
            "action": ACTIONS[action],
            "position": obs["position"],
            "reward": reward,
            "done": self.done,
        })

        return obs, reward, self.done, info

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _apply_action(self, action: int, agent_id: int = 0):
        grid = self.task["grid_size"]
        pos_key = "position" if agent_id == 0 else "position_agent2"
        pos = self.state[pos_key][:]
        deltas = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}
        dr, dc = deltas[action]
        new_r, new_c = pos[0] + dr, pos[1] + dc

        if agent_id == 0:
            self.state["hit_wall"] = False
            self.state["hit_obstacle"] = False
            self.state["item_collected"] = False

        # Wall check
        if not (0 <= new_r < grid and 0 <= new_c < grid):
            if agent_id == 0:
                self.state["hit_wall"] = True
                self.state["collisions"] += 1
            return

        # Obstacle check
        obstacles = [tuple(o) for o in self.task.get("obstacles", [])]
        if (new_r, new_c) in obstacles:
            if agent_id == 0:
                self.state["hit_obstacle"] = True
                self.state["collisions"] += 1
            return

        self.state[pos_key] = [new_r, new_c]

        if agent_id == 0:
            # Item collection
            items = self.state["items_remaining"]
            if (new_r, new_c) in items:
                items.remove((new_r, new_c))
                self.state["item_collected"] = True
            self.state["all_collected"] = len(items) == 0 and len(self.task.get("items", [])) > 0

            # Goal check
            goal = self.task.get("goal")
            self.state["at_goal"] = goal is not None and self.state["position"] == list(goal)

    def _check_done(self) -> bool:
        if self.step_count >= self.task["max_steps"]:
            return True
        c = self.task["success_criterion"]
        if c in ("agent_at_goal", "agent_at_goal_no_collision") and self.state["at_goal"]:
            return True
        if c == "all_items_collected" and self.state["all_collected"]:
            return True
        if c == "first_to_goal":
            goal = self.task.get("goal")
            if goal:
                p1 = self.state["position"] == list(goal)
                p2 = self.state.get("position_agent2") == list(goal)
                if p1 or p2:
                    return True
        return False

    def _obs(self) -> dict:
        obs = {
            "position": tuple(self.state["position"]),
            "items_remaining": list(self.state["items_remaining"]),
            "at_goal": self.state["at_goal"],
            "step": self.step_count,
        }
        if self.task.get("multi_agent"):
            obs["position_agent2"] = tuple(self.state.get("position_agent2", [0, 0]))
        return obs

    def success(self) -> bool:
        c = self.task["success_criterion"]
        if c in ("agent_at_goal", "agent_at_goal_no_collision", "first_to_goal"):
            return self.state["at_goal"]
        return self.state["all_collected"]

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def render(self, mode: str = "ansi"):
        grid = self.task["grid_size"]
        pos = self.state["position"]
        pos2 = self.state.get("position_agent2")
        goal = self.task.get("goal")
        obstacles = [tuple(o) for o in self.task.get("obstacles", [])]
        items = self.state["items_remaining"]

        COLORS = {
            "agent":    "\033[92m",   # green
            "agent2":   "\033[94m",   # blue
            "goal":     "\033[93m",   # yellow
            "obstacle": "\033[91m",   # red
            "item":     "\033[95m",   # magenta
            "reset":    "\033[0m",
        }

        print(f"\n  Task: {self.task_name}  |  Step: {self.step_count}/{self.task['max_steps']}  |  Reward: {self.state['total_reward']:+.2f}")
        border = "  +" + "---+" * grid
        print(border)
        for r in range(grid):
            row = "  |"
            for c in range(grid):
                cell = " . "
                color = ""
                if [r, c] == pos:
                    cell, color = " A ", COLORS["agent"]
                elif pos2 and [r, c] == list(pos2):
                    cell, color = " B ", COLORS["agent2"]
                elif goal and (r, c) == tuple(goal):
                    cell, color = " G ", COLORS["goal"]
                elif (r, c) in obstacles:
                    cell, color = " X ", COLORS["obstacle"]
                elif (r, c) in items:
                    cell, color = " * ", COLORS["item"]
                row += f"{color}{cell}{COLORS['reset']}|"
            print(row)
        print(border)
        if items:
            print(f"  Items left: {len(items)}")
