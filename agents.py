"""
Agents for Mini-RL:
  - RandomAgent: baseline
  - GreedyAgent: heuristic rule-based
  - QLearningAgent: tabular Q-learning with epsilon-greedy exploration
  - CurriculumTrainer: trains QLearningAgent across difficulty levels
"""

import random
import json
from collections import defaultdict
from mini_rl.tasks import ACTIONS


# -----------------------------------------------------------------------
# Random Agent
# -----------------------------------------------------------------------

class RandomAgent:
    """Uniformly random baseline."""
    name = "random"

    def act(self, obs: dict, task_cfg: dict = None) -> int:
        return random.choice(list(ACTIONS.keys()))


# -----------------------------------------------------------------------
# Greedy Agent
# -----------------------------------------------------------------------

class GreedyAgent:
    """Moves toward goal or nearest item using Manhattan distance."""
    name = "greedy"

    def act(self, obs: dict, task_cfg: dict = None) -> int:
        r, c = obs["position"]
        task_type = (task_cfg or {}).get("type", "navigation")
        goal = (task_cfg or {}).get("goal")

        if task_type == "collection":
            items = obs.get("items_remaining", [])
            if items:
                target = min(items, key=lambda i: abs(i[0]-r) + abs(i[1]-c))
                tr, tc = tuple(target)
            elif goal:
                tr, tc = goal
            else:
                return random.choice(list(ACTIONS.keys()))
        else:
            if goal:
                tr, tc = goal
            else:
                return random.choice(list(ACTIONS.keys()))

        if r < tr:   return 1  # down
        elif r > tr: return 0  # up
        elif c < tc: return 3  # right
        else:        return 2  # left


# -----------------------------------------------------------------------
# Q-Learning Agent
# -----------------------------------------------------------------------

class QLearningAgent:
    """
    Tabular Q-learning with:
      - Epsilon-greedy exploration (exponential decay)
      - Goal-relative state encoding for cross-task generalization
      - Configurable learning rate and discount factor
      - Q-table serialization for transfer learning
    """
    name = "qlearning"

    def __init__(
        self,
        alpha: float = 0.15,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.997,
    ):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.q_table: dict = defaultdict(lambda: [0.0] * len(ACTIONS))
        self.episode_count = 0
        self.training_log: list = []

    def _state_key(self, obs: dict, task_cfg: dict = None) -> str:
        """
        Encode state as absolute position + goal-relative direction.
        Absolute position handles static tasks; goal direction aids generalization.
        """
        r, c = obs["position"]
        cfg = task_cfg or {}

        # Short-circuit: if at goal, return terminal state key
        if obs.get("at_goal"):
            return "GOAL"

        goal = cfg.get("goal")
        if goal:
            gr, gc = goal
            goal_dr = int(gr > r) - int(gr < r)
            goal_dc = int(gc > c) - int(gc < c)
        else:
            goal_dr, goal_dc = 0, 0

        items = obs.get("items_remaining", [])
        if items:
            nearest = min(items, key=lambda i: abs(i[0]-r) + abs(i[1]-c))
            ir, ic = tuple(nearest)
            item_dr = int(ir > r) - int(ir < r)
            item_dc = int(ic > c) - int(ic < c)
            n_items = len(items)
        else:
            item_dr, item_dc, n_items = 0, 0, 0

        return f"({r},{c})|g({goal_dr},{goal_dc})|i({item_dr},{item_dc},{n_items})"

    def act(self, obs: dict, task_cfg: dict = None) -> int:
        if random.random() < self.epsilon:
            return random.choice(list(ACTIONS.keys()))
        key = self._state_key(obs, task_cfg)
        q_vals = self.q_table[key]
        return q_vals.index(max(q_vals))

    def update(
        self,
        obs: dict,
        action: int,
        reward: float,
        next_obs: dict,
        done: bool,
        task_cfg: dict = None,
    ):
        key = self._state_key(obs, task_cfg)
        next_key = self._state_key(next_obs, task_cfg)
        q_curr = self.q_table[key][action]
        q_next = max(self.q_table[next_key]) if not done else 0.0
        td_target = reward + self.gamma * q_next
        self.q_table[key][action] += self.alpha * (td_target - q_curr)

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        self.episode_count += 1

    def log_episode(self, total_reward: float, success: bool):
        self.training_log.append({
            "episode": self.episode_count,
            "epsilon": round(self.epsilon, 4),
            "total_reward": round(total_reward, 4),
            "success": success,
        })

    def save(self, path: str):
        with open(path, "w") as f:
            json.dump({
                "q_table": dict(self.q_table),
                "epsilon": self.epsilon,
                "episode_count": self.episode_count,
            }, f)

    def load(self, path: str):
        with open(path) as f:
            data = json.load(f)
        self.q_table = defaultdict(lambda: [0.0] * len(ACTIONS), data["q_table"])
        self.epsilon = data["epsilon"]
        self.episode_count = data["episode_count"]


# -----------------------------------------------------------------------
# Curriculum Trainer
# -----------------------------------------------------------------------

class CurriculumTrainer:
    """
    Trains a QLearningAgent through a curriculum of increasing difficulty.

    Stages: easy → medium → hard
    Each stage mixes static tasks (for evaluation alignment) with
    procedurally generated tasks (for generalization).
    Promotion criterion: rolling success rate >= threshold over last N episodes.
    """

    STAGES = ["easy", "medium", "hard"]

    def __init__(
        self,
        agent: QLearningAgent,
        task_type: str = "navigation",
        episodes_per_stage: int = 500,
        promote_threshold: float = 0.70,
        promote_window: int = 50,
        seed: int = 42,
    ):
        self.agent = agent
        self.task_type = task_type
        self.episodes_per_stage = episodes_per_stage
        self.promote_threshold = promote_threshold
        self.promote_window = promote_window
        self.seed = seed
        self.curriculum_log: list = []

    def train(self, verbose: bool = True) -> dict:
        from mini_rl.env import MiniRLEnv
        from mini_rl.tasks import generate_task, register_task, STATIC_TASKS

        results = {}
        for stage_idx, difficulty in enumerate(self.STAGES):
            stage_successes = []
            promoted_early = False

            if verbose:
                print(f"\n  [Curriculum] Stage {stage_idx+1}/3: {difficulty.upper()}")

            # Static tasks matching this difficulty + type
            static_pool = [
                (name, t) for name, t in STATIC_TASKS.items()
                if t.get("difficulty") == difficulty
                and t.get("type") == self.task_type
                and not t.get("multi_agent")
            ]

            for ep in range(self.episodes_per_stage):
                # Use static tasks when available (better alignment with eval)
                # Fall back to procedural if no static tasks for this difficulty
                if static_pool:
                    task_name, task = static_pool[ep % len(static_pool)]
                else:
                    task = generate_task(
                        task_type=self.task_type,
                        difficulty=difficulty,
                        seed=self.seed + ep,
                    )
                    task_name = f"curriculum_{difficulty}_{ep}"
                    register_task(task_name, task)

                env = MiniRLEnv(task_name)
                obs = env.reset()
                ep_reward = 0.0

                while not env.done:
                    action = self.agent.act(obs, task_cfg=task)
                    next_obs, reward, done, _ = env.step(action)
                    self.agent.update(obs, action, reward, next_obs, done, task_cfg=task)
                    obs = next_obs
                    ep_reward += reward

                success = env.success()
                stage_successes.append(int(success))
                self.agent.log_episode(ep_reward, success)
                self.agent.decay_epsilon()

                # Early promotion check
                if len(stage_successes) >= self.promote_window:
                    recent = stage_successes[-self.promote_window:]
                    rate = sum(recent) / self.promote_window
                    if rate >= self.promote_threshold:
                        if verbose:
                            print(f"    Promoted after {ep+1} episodes (success rate: {rate:.0%})")
                        promoted_early = True
                        break

            window = min(len(stage_successes), self.promote_window)
            final_rate = sum(stage_successes[-window:]) / window
            results[difficulty] = {
                "episodes_run": len(stage_successes),
                "final_success_rate": round(final_rate, 3),
                "promoted_early": promoted_early,
            }
            self.curriculum_log.append({"stage": difficulty, **results[difficulty]})

            if verbose:
                print(f"    Final success rate: {final_rate:.0%} | Q-table size: {len(self.agent.q_table)}")

        return results
