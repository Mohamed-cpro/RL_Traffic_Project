
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


# Make imports work whether this script is launched from Source_Code
# or by using its absolute path.
SOURCE_DIR = Path(__file__).resolve().parent
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

from agents.ppo_agent import PPOAgent
from env.traffic_env import TrafficEnvironment


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate trained multi-agent PPO traffic controllers."
    )
    parser.add_argument(
        "--scenario",
        choices=["low", "medium", "high", "unbalanced"],
        default="medium",
    )
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for the evaluation environment.")
    parser.add_argument("--model-seed", type=int, default=42,
                        help="Seed used in the trained model directory name.")
    parser.add_argument(
        "--mode",
        choices=["cooperative", "independent"],
        default="cooperative",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Optional explicit directory containing ppo_agent_0.pth ... ppo_agent_3.pth",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory for evaluation CSV files.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.steps <= 0:
        raise ValueError("--steps must be greater than zero.")

    cooperative = args.mode == "cooperative"

    model_dir = args.model_dir
    if model_dir is None:
        model_dir = (
            SOURCE_DIR
            / "models"
            / f"ppo_{args.scenario}_{args.mode}_seed{args.model_seed}"
        )
    else:
        model_dir = model_dir if model_dir.is_absolute() else SOURCE_DIR / model_dir

    model_dir = model_dir.resolve()

    output_dir = args.output_dir
    if output_dir is None:
        output_dir = (
            SOURCE_DIR
            / "results"
            / "ppo_evaluation"
            / f"{args.scenario}_{args.mode}_seed{args.seed}"
        )
    else:
        output_dir = (
            output_dir if output_dir.is_absolute() else SOURCE_DIR / output_dir
        )
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("PPO MULTI-AGENT EVALUATION")
    print("=" * 60)
    print(f"Agents:       4")
    print(f"Scenario:     {args.scenario}")
    print(f"Mode:         {args.mode}")
    print(f"Steps:        {args.steps}")
    print(f"Eval seed:    {args.seed}")
    print(f"Model folder: {model_dir}")
    print("=" * 60)

    if not model_dir.is_dir():
        raise FileNotFoundError(
            f"Model directory does not exist: {model_dir}\n"
            "Check --model-dir, --scenario, --mode and --model-seed."
        )

    env = TrafficEnvironment(
        scenario=args.scenario,
        cooperative=cooperative,
        max_steps=args.steps,
        seed=args.seed,
    )

    agents = []
    for agent_id in range(env.num_agents):
        checkpoint = model_dir / f"ppo_agent_{agent_id}.pth"
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"Missing PPO checkpoint: {checkpoint}\n"
                "The model folder should contain ppo_agent_0.pth through "
                "ppo_agent_3.pth."
            )

        agent = PPOAgent(
            state_size=env.state_size,
            action_size=env.action_size,
        )
        agent.load(str(checkpoint))
        agents.append(agent)

    states = env.reset()

    queue_history = []
    step_history = []
    total_reward = 0.0
    action_counts = np.zeros(env.action_size, dtype=np.int64)
    final_info = None

    start_time = time.perf_counter()

    for step in range(args.steps):
        # act(..., training=False) uses the most likely action.
        # No memory collection and no agent.update() occur during evaluation.
        actions = [
            agent.act(states[i], training=False)
            for i, agent in enumerate(agents)
        ]

        next_states, rewards, done, info = env.step(actions)

        rewards = np.asarray(rewards, dtype=np.float32)
        total_reward += float(rewards.sum())
        queue_history.append(int(info["queue_length"]))

        for action in actions:
            action_counts[int(action)] += 1

        row = {
            "step": step + 1,
            "queue_length": int(info["queue_length"]),
            "total_waiting": int(info["total_waiting"]),
            "throughput": int(info["throughput"]),
            "team_reward": float(rewards.sum()),
        }
        for agent_id, action in enumerate(actions):
            row[f"agent_{agent_id}_action"] = int(action)
        step_history.append(row)

        states = next_states
        final_info = info

        if done:
            break

    execution_time = time.perf_counter() - start_time

    total_actions = int(action_counts.sum())
    action_0_pct = (
        100.0 * action_counts[0] / total_actions if total_actions else 0.0
    )
    action_1_pct = (
        100.0 * action_counts[1] / total_actions if total_actions else 0.0
    )

    results = {
        "controller": "PPO",
        "average_queue": float(np.mean(queue_history)),
        "total_waiting": int(final_info["total_waiting"]),
        "throughput": int(final_info["throughput"]),
        "cumulative_reward": float(total_reward),
        "execution_time_seconds": float(execution_time),
        "action_0_count": int(action_counts[0]),
        "action_1_count": int(action_counts[1]),
        "action_0_percentage": float(action_0_pct),
        "action_1_percentage": float(action_1_pct),
        "scenario": args.scenario,
        "mode": args.mode,
        "seed": args.seed,
        "model_seed": args.model_seed,
        "steps_completed": len(queue_history),
    }

    pd.DataFrame([results]).to_csv(
        output_dir / "ppo_evaluation.csv", index=False
    )
    pd.DataFrame(step_history).to_csv(
        output_dir / "ppo_step_history.csv", index=False
    )

    print("\nFINAL PPO EVALUATION RESULTS")
    print("-" * 60)
    for key, value in results.items():
        if isinstance(value, float):
            print(f"{key:28s}: {value:.3f}")
        else:
            print(f"{key:28s}: {value}")

    print("\nPPO evaluation completed successfully.")
    print(f"Results saved in: {output_dir}")
    print("No PPO training or policy updates were performed.")


if __name__ == "__main__":
    main()
