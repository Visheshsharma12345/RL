"""
Multi-dimensional episode grader.

Programmatic rubric (60%):
  - Task success        (25 pts)
  - Efficiency          (20 pts)
  - Safety              (15 pts)
  - Reward quality      (10 pts)
  - Trajectory quality  (10 pts)  ← unique: path smoothness, backtracking
  - Exploration         (10 pts)  ← unique: state coverage, revisit ratio
  - Adaptability        (10 pts)  ← unique: recovery from collisions

LLM behavioral critique (40%):
  - Structured prompt with trajectory summary
  - Returns score + multi-axis feedback
"""

import json
import math
from collections import Counter
from mini_rl.tasks import TASKS


# -----------------------------------------------------------------------
# Trajectory Analytics
# -----------------------------------------------------------------------

def analyze_trajectory(trajectory: list, task_cfg: dict) -> dict:
    """
    Compute rich behavioral metrics from the episode trajectory.
    """
    if not trajectory:
        return {}

    positions = [t["position"] for t in trajectory]
    actions = [t["action"] for t in trajectory]
    rewards = [t["reward"] for t in trajectory]

    # Unique states visited
    unique_states = len(set(positions))
    total_steps = len(positions)
    revisit_ratio = round(1 - unique_states / max(total_steps, 1), 3)

    # Backtracking: consecutive opposite moves
    opposites = {("up", "down"), ("down", "up"), ("left", "right"), ("right", "left")}
    backtracks = sum(
        1 for i in range(1, len(actions))
        if (actions[i-1], actions[i]) in opposites
    )

    # Path smoothness: direction changes
    direction_changes = sum(
        1 for i in range(1, len(actions))
        if actions[i] != actions[i-1]
    )

    # Reward trend: is the agent improving within the episode?
    mid = len(rewards) // 2
    first_half_avg = sum(rewards[:mid]) / max(mid, 1)
    second_half_avg = sum(rewards[mid:]) / max(len(rewards) - mid, 1)
    reward_trend = round(second_half_avg - first_half_avg, 4)

    # Recovery: steps taken after a collision before next positive reward
    recovery_steps = []
    in_recovery = False
    steps_since_collision = 0
    for t in trajectory:
        if t["reward"] < -0.5:  # collision event
            in_recovery = True
            steps_since_collision = 0
        elif in_recovery:
            steps_since_collision += 1
            if t["reward"] > 0:
                recovery_steps.append(steps_since_collision)
                in_recovery = False
    avg_recovery = round(sum(recovery_steps) / len(recovery_steps), 2) if recovery_steps else None

    # Manhattan distance progress toward goal
    goal = task_cfg.get("goal")
    if goal and positions:
        start_dist = abs(positions[0][0] - goal[0]) + abs(positions[0][1] - goal[1])
        end_dist = abs(positions[-1][0] - goal[0]) + abs(positions[-1][1] - goal[1])
        goal_progress = round((start_dist - end_dist) / max(start_dist, 1), 3)
    else:
        goal_progress = None

    return {
        "total_steps": total_steps,
        "unique_states_visited": unique_states,
        "revisit_ratio": revisit_ratio,
        "backtracks": backtracks,
        "direction_changes": direction_changes,
        "reward_trend": reward_trend,
        "avg_recovery_steps": avg_recovery,
        "goal_progress": goal_progress,
        "action_distribution": dict(Counter(actions)),
    }


# -----------------------------------------------------------------------
# Programmatic Grader
# -----------------------------------------------------------------------

def programmatic_grade(task_name: str, episode: dict) -> dict:
    """
    100-point rubric across 7 behavioral dimensions.

    episode keys:
      task_name, steps, total_reward, collisions, success,
      final_obs, trajectory (list of step dicts)
    """
    task = TASKS.get(task_name, {})
    max_steps = task.get("max_steps", 30)
    score = 0
    breakdown = {}

    # 1. Task Success (25 pts)
    if episode.get("success"):
        pts = 25
        note = "Task completed."
    else:
        pts = 0
        note = "Task not completed."
    score += pts
    breakdown["success"] = {"score": pts, "max": 25, "note": note}

    # 2. Efficiency (20 pts)
    steps = episode.get("steps", max_steps)
    eff = max(0.0, 1 - steps / max_steps)
    pts = round(eff * 20)
    score += pts
    breakdown["efficiency"] = {
        "score": pts, "max": 20,
        "note": f"{steps}/{max_steps} steps used ({eff:.0%} efficiency)"
    }

    # 3. Safety / Collision avoidance (15 pts)
    collisions = episode.get("collisions", 0)
    pts = max(0, 15 - collisions * 3)
    score += pts
    breakdown["safety"] = {
        "score": pts, "max": 15,
        "note": f"{collisions} collision(s)"
    }

    # 4. Reward quality (10 pts)
    total_reward = episode.get("total_reward", 0)
    if total_reward > 5:    pts = 10
    elif total_reward > 0:  pts = 7
    elif total_reward > -5: pts = 4
    else:                   pts = 0
    score += pts
    breakdown["reward_quality"] = {
        "score": pts, "max": 10,
        "note": f"Total reward: {total_reward:.2f}"
    }

    # 5. Trajectory quality (10 pts) — backtracking & smoothness
    traj = episode.get("trajectory", [])
    analytics = analyze_trajectory(traj, task)
    if analytics:
        backtracks = analytics.get("backtracks", 0)
        revisit = analytics.get("revisit_ratio", 1.0)
        traj_score = max(0, 10 - backtracks * 2 - round(revisit * 5))
        pts = min(10, traj_score)
        note = f"Backtracks: {backtracks}, revisit ratio: {revisit:.0%}"
    else:
        pts = 5
        note = "No trajectory data."
    score += pts
    breakdown["trajectory_quality"] = {"score": pts, "max": 10, "note": note}

    # 6. Exploration (10 pts) — unique states visited
    if analytics:
        unique = analytics.get("unique_states_visited", 0)
        total = analytics.get("total_steps", 1)
        explore_ratio = unique / max(total, 1)
        pts = round(explore_ratio * 10)
        note = f"{unique} unique states / {total} steps ({explore_ratio:.0%} coverage)"
    else:
        pts = 5
        note = "No trajectory data."
    score += pts
    breakdown["exploration"] = {"score": pts, "max": 10, "note": note}

    # 7. Adaptability (10 pts) — recovery from collisions
    if analytics and analytics.get("avg_recovery_steps") is not None:
        avg_rec = analytics["avg_recovery_steps"]
        pts = max(0, 10 - round(avg_rec))
        note = f"Avg recovery: {avg_rec} steps after collision"
    elif collisions == 0:
        pts = 10
        note = "No collisions — full adaptability score."
    else:
        pts = 5
        note = "Collision recovery data unavailable."
    score += pts
    breakdown["adaptability"] = {"score": pts, "max": 10, "note": note}

    return {
        "score": score,
        "max_score": 100,
        "passed": score >= 60,
        "breakdown": breakdown,
        "analytics": analytics,
    }


# -----------------------------------------------------------------------
# LLM Grader
# -----------------------------------------------------------------------

def _build_llm_prompt(task_name: str, episode: dict, task: dict, analytics: dict) -> str:
    traj_summary = ""
    traj = episode.get("trajectory", [])
    if traj:
        actions_taken = [t["action"] for t in traj]
        from collections import Counter
        action_counts = dict(Counter(actions_taken))
        traj_summary = f"""
Trajectory Summary:
- Action distribution: {action_counts}
- Unique states visited: {analytics.get('unique_states_visited', 'N/A')}
- Revisit ratio: {analytics.get('revisit_ratio', 'N/A')}
- Backtracks: {analytics.get('backtracks', 'N/A')}
- Reward trend (2nd half vs 1st half): {analytics.get('reward_trend', 'N/A'):+.4f}
- Goal progress: {analytics.get('goal_progress', 'N/A')}
"""

    return f"""You are an expert RL evaluator grading an AI agent's episode.

Task: {task_name}
Description: {task.get('description', '')}
Difficulty: {task.get('difficulty', 'unknown')}
Grid size: {task.get('grid_size', '?')}x{task.get('grid_size', '?')}
Max steps: {task.get('max_steps', '?')}

Episode Results:
- Steps taken: {episode.get('steps')}
- Total reward: {episode.get('total_reward', 0):.2f}
- Collisions: {episode.get('collisions', 0)}
- Task success: {episode.get('success', False)}
- Final position: {episode.get('final_obs', {}).get('position')}
{traj_summary}
Score the agent 0-100 and give structured feedback on:
1. goal_achievement: Did the agent complete the task?
2. efficiency: Was the path near-optimal?
3. safety: Did the agent avoid obstacles/walls?
4. strategy: Did the agent show intelligent behavior or just random movement?
5. improvement_tips: One concrete suggestion to improve.

Respond ONLY in valid JSON:
{{"score": <int 0-100>, "goal_achievement": "<str>", "efficiency": "<str>", "safety": "<str>", "strategy": "<str>", "improvement_tips": "<str>"}}""".strip()


def llm_grade(task_name: str, episode: dict, analytics: dict, llm_fn=None) -> dict:
    task = TASKS.get(task_name, {})
    prompt = _build_llm_prompt(task_name, episode, task, analytics)

    if llm_fn is None:
        # Realistic mock — varies by outcome
        success = episode.get("success", False)
        collisions = episode.get("collisions", 0)
        steps = episode.get("steps", 99)
        max_steps = task.get("max_steps", 30)
        eff = steps / max_steps

        if success and collisions == 0 and eff < 0.6:
            mock_score, strategy = 88, "Agent navigated efficiently with no collisions — strong greedy behavior."
        elif success and collisions <= 2:
            mock_score, strategy = 72, "Agent succeeded but took a suboptimal path with minor collisions."
        elif success:
            mock_score, strategy = 58, "Agent completed the task but with excessive collisions or steps."
        else:
            mock_score, strategy = 28, "Agent failed to complete the task within the step budget."

        response = json.dumps({
            "score": mock_score,
            "goal_achievement": "Reached goal." if success else "Did not reach goal.",
            "efficiency": f"Used {steps}/{max_steps} steps ({eff:.0%}).",
            "safety": f"{collisions} collision(s) recorded.",
            "strategy": strategy,
            "improvement_tips": (
                "Consider A* or potential-based shaping for more direct paths."
                if success else
                "Increase exploration or use reward shaping to guide toward the goal."
            ),
        })
    else:
        response = llm_fn(prompt)

    try:
        result = json.loads(response)
    except json.JSONDecodeError:
        result = {
            "score": 0,
            "goal_achievement": "Parse error",
            "efficiency": "", "safety": "", "strategy": "",
            "improvement_tips": f"LLM returned: {response[:200]}",
        }

    return {
        "llm_score": result.get("score", 0),
        "feedback": {k: result.get(k, "") for k in
                     ["goal_achievement", "efficiency", "safety", "strategy", "improvement_tips"]},
        "prompt_used": prompt,
    }


# -----------------------------------------------------------------------
# Combined Grader
# -----------------------------------------------------------------------

def grade_episode(task_name: str, episode: dict, llm_fn=None) -> dict:
    """
    Full grading pipeline: programmatic (60%) + LLM (40%).
    Returns a structured report with per-dimension scores and feedback.
    """
    prog = programmatic_grade(task_name, episode)
    analytics = prog.get("analytics", {})
    llm = llm_grade(task_name, episode, analytics, llm_fn)

    combined = round(prog["score"] * 0.6 + llm["llm_score"] * 0.4)
    grade = (
        "S" if combined >= 90 else
        "A" if combined >= 80 else
        "B" if combined >= 70 else
        "C" if combined >= 60 else
        "F"
    )

    return {
        "task": task_name,
        "grade": grade,
        "combined_score": combined,
        "passed": combined >= 60,
        "programmatic": {
            "score": prog["score"],
            "max_score": prog["max_score"],
            "breakdown": prog["breakdown"],
        },
        "llm": {
            "score": llm["llm_score"],
            "feedback": llm["feedback"],
        },
        "analytics": analytics,
    }
