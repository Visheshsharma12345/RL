"""
Mini-RL Demo — showcases:
  1. Three agents (Random, Greedy, Q-Learning) on all tasks
  2. Curriculum training: easy → medium → hard
  3. Rich terminal dashboard with per-dimension scores
  4. Agent comparison leaderboard
"""

import json
from mini_rl.env import MiniRLEnv
from mini_rl.agents import RandomAgent, GreedyAgent, QLearningAgent, CurriculumTrainer
from mini_rl.grader import grade_episode
from mini_rl.tasks import TASKS


# -----------------------------------------------------------------------
# Colors
# -----------------------------------------------------------------------
C = {
    "header":  "\033[1;96m",
    "ok":      "\033[92m",
    "warn":    "\033[93m",
    "fail":    "\033[91m",
    "bold":    "\033[1m",
    "dim":     "\033[2m",
    "reset":   "\033[0m",
}

GRADE_COLOR = {"S": C["ok"], "A": C["ok"], "B": C["warn"], "C": C["warn"], "F": C["fail"]}


def color_grade(g):
    return f"{GRADE_COLOR.get(g, '')}{g}{C['reset']}"


def bar(score, max_score=100, width=20):
    filled = round(score / max_score * width)
    return f"[{'█' * filled}{'░' * (width - filled)}] {score}/{max_score}"


# -----------------------------------------------------------------------
# Episode runner
# -----------------------------------------------------------------------

def run_episode(task_name: str, agent, render: bool = False) -> dict:
    env = MiniRLEnv(task_name)
    task_cfg = env.task
    obs = env.reset()

    if render:
        env.render()

    while not env.done:
        action = agent.act(obs, task_cfg=task_cfg)

        # Q-learning update during eval (no-op for non-QL agents)
        if isinstance(agent, QLearningAgent):
            next_obs, reward, done, info = env.step(action)
            # No update during eval — pure exploitation
        else:
            next_obs, reward, done, info = env.step(action)

        obs = next_obs
        if render:
            env.render()

    return {
        "task_name": task_name,
        "steps": env.step_count,
        "total_reward": env.state["total_reward"],
        "collisions": env.state["collisions"],
        "success": env.success(),
        "final_obs": obs,
        "trajectory": env.trajectory,
    }


# -----------------------------------------------------------------------
# Print grade report
# -----------------------------------------------------------------------

def print_report(report: dict, agent_name: str):
    g = report["grade"]
    cs = report["combined_score"]
    print(f"\n  {C['bold']}Agent: {agent_name}  |  Grade: {color_grade(g)}  |  Score: {cs}/100{C['reset']}")
    print(f"  Programmatic {bar(report['programmatic']['score'], 100)}")
    print(f"  LLM          {bar(report['llm']['score'], 100)}")
    print(f"  {C['dim']}--- Breakdown ---{C['reset']}")
    for dim, data in report["programmatic"]["breakdown"].items():
        s, m = data["score"], data["max"]
        color = C["ok"] if s >= m * 0.7 else (C["warn"] if s >= m * 0.4 else C["fail"])
        print(f"  {dim:<22} {color}{s:>2}/{m}{C['reset']}  {C['dim']}{data['note']}{C['reset']}")
    print(f"  {C['dim']}--- LLM Feedback ---{C['reset']}")
    for k, v in report["llm"]["feedback"].items():
        if v:
            print(f"  {k:<22} {C['dim']}{v}{C['reset']}")


# -----------------------------------------------------------------------
# Section 1: Agent comparison on static tasks
# -----------------------------------------------------------------------

def run_comparison(render_greedy: bool = False):
    agents = [RandomAgent(), GreedyAgent()]
    tasks = ["navigate_to_goal", "collect_items", "avoid_obstacles"]

    print(f"\n{C['header']}{'='*60}")
    print("  SECTION 1: Agent Comparison on Static Tasks")
    print(f"{'='*60}{C['reset']}")

    leaderboard = []

    for task_name in tasks:
        print(f"\n{C['bold']}  Task: {task_name}{C['reset']}")
        for agent in agents:
            render = render_greedy and isinstance(agent, GreedyAgent) and task_name == "navigate_to_goal"
            episode = run_episode(task_name, agent, render=render)
            report = grade_episode(task_name, episode)
            print_report(report, agent.name)
            leaderboard.append({
                "agent": agent.name,
                "task": task_name,
                "grade": report["grade"],
                "score": report["combined_score"],
                "success": episode["success"],
            })

    return leaderboard


# -----------------------------------------------------------------------
# Section 2: Curriculum Training
# -----------------------------------------------------------------------

def run_curriculum():
    print(f"\n{C['header']}{'='*60}")
    print("  SECTION 2: Curriculum Training (Q-Learning)")
    print(f"{'='*60}{C['reset']}")

    agent = QLearningAgent(
        alpha=0.2,
        gamma=0.95,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.99,
    )

    trainer = CurriculumTrainer(
        agent=agent,
        task_type="navigation",
        episodes_per_stage=500,
        promote_threshold=0.70,
        promote_window=50,
        seed=42,
    )

    results = trainer.train(verbose=True)

    print(f"\n  {C['bold']}Curriculum Results:{C['reset']}")
    for stage, r in results.items():
        rate = r["final_success_rate"]
        color = C["ok"] if rate >= 0.7 else C["warn"]
        promoted = " (early promotion)" if r["promoted_early"] else ""
        print(f"  {stage:<8} success rate: {color}{rate:.0%}{C['reset']}  "
              f"episodes: {r['episodes_run']}{promoted}")

    print(f"\n  Q-table size: {len(agent.q_table)} states")
    print(f"  Final epsilon: {agent.epsilon:.4f}")

    # Train a separate agent purely on static tasks for clean eval
    print(f"\n  {C['bold']}Training dedicated Q-agent on static tasks:{C['reset']}")
    static_agent = QLearningAgent(alpha=0.2, gamma=0.95, epsilon_start=1.0,
                                   epsilon_end=0.05, epsilon_decay=0.99)
    from mini_rl.tasks import TASKS as ALL_TASKS
    static_nav_tasks = ["navigate_to_goal", "avoid_obstacles"]

    for ep in range(1000):
        task_name = static_nav_tasks[ep % len(static_nav_tasks)]
        task = ALL_TASKS[task_name]
        env = MiniRLEnv(task_name)
        obs = env.reset()
        while not env.done:
            action = static_agent.act(obs, task_cfg=task)
            next_obs, reward, done, _ = env.step(action)
            static_agent.update(obs, action, reward, next_obs, done, task_cfg=task)
            obs = next_obs
        static_agent.decay_epsilon()

    static_agent.epsilon = 0.0
    print(f"  Q-table size: {len(static_agent.q_table)} | epsilon: {static_agent.epsilon:.4f}")

    print(f"\n  {C['bold']}Evaluating Q-agent on static tasks:{C['reset']}")
    for task_name in ["navigate_to_goal", "avoid_obstacles"]:
        episode = run_episode(task_name, static_agent)
        report = grade_episode(task_name, episode)
        print_report(report, "qlearning (static-trained)")

    return static_agent


# -----------------------------------------------------------------------
# Section 3: Leaderboard
# -----------------------------------------------------------------------

def print_leaderboard(leaderboard: list):
    print(f"\n{C['header']}{'='*60}")
    print("  FINAL LEADERBOARD")
    print(f"{'='*60}{C['reset']}")

    from collections import defaultdict
    agent_totals = defaultdict(list)
    for entry in leaderboard:
        agent_totals[entry["agent"]].append(entry["score"])

    ranked = sorted(agent_totals.items(), key=lambda x: -sum(x[1]) / len(x[1]))
    for rank, (agent, scores) in enumerate(ranked, 1):
        avg = sum(scores) / len(scores)
        color = C["ok"] if rank == 1 else C["warn"] if rank == 2 else C["fail"]
        print(f"  #{rank}  {color}{agent:<20}{C['reset']}  avg score: {avg:.1f}")


# -----------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------

def main():
    print(f"{C['header']}")
    print("  ╔══════════════════════════════════════════════╗")
    print("  ║         Mini-RL Environment  v2.0           ║")
    print("  ║  Tasks · Agents · Curriculum · LLM Grading  ║")
    print(f"  ╚══════════════════════════════════════════════╝{C['reset']}")

    leaderboard = run_comparison(render_greedy=True)
    trained_agent = run_curriculum()

    # Add trained Q-agent to leaderboard
    for task_name in ["navigate_to_goal", "collect_items", "avoid_obstacles"]:
        episode = run_episode(task_name, trained_agent)
        report = grade_episode(task_name, episode)
        leaderboard.append({
            "agent": "qlearning",
            "task": task_name,
            "grade": report["grade"],
            "score": report["combined_score"],
            "success": episode["success"],
        })

    print_leaderboard(leaderboard)

    print(f"\n{C['dim']}  Run `python -m mini_rl.main` to replay.{C['reset']}\n")


if __name__ == "__main__":
    main()
