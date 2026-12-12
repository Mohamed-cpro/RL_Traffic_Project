import argparse
import sys
import time

from pathlib import Path

import numpy as np
import pandas as pd
import torch

BASE_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(BASE_DIR))

from env.traffic_env import TrafficEnvironment
from agents.dqn_agent import DQNAgent
from evaluation.metrics import Metrics


def main():

    parser = argparse.ArgumentParser(
        description="Evaluate trained multi-agent DQN."
    )

    parser.add_argument(
        "--scenario",
        default="medium",
        choices=["low", "medium", "high", "unbalanced"]
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=200
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=789
    )

    parser.add_argument(
        "--mode",
        choices=["cooperative", "independent"],
        default="cooperative"
    )

    parser.add_argument(
        "--model-dir",
        default="models"
    )

    args = parser.parse_args()

    torch.set_num_threads(1)

    cooperative = args.mode == "cooperative"

    model_dir = Path(args.model_dir)

    if not model_dir.is_absolute():
        model_dir = BASE_DIR / model_dir

    print("=" * 60)
    print("DQN MULTI-AGENT EVALUATION")
    print("=" * 60)

    print("Agents:", 4)
    print("Scenario:", args.scenario)
    print("Mode:", args.mode)
    print("Steps:", args.steps)
    print("Seed:", args.seed)

    print("Model directory:", model_dir)

    print("=" * 60)

    # Create environment

    env = TrafficEnvironment(
        scenario=args.scenario,
        cooperative=cooperative,
        max_steps=args.steps,
        seed=args.seed
    )

    # Load four trained agents

    agents = []

    for i in range(env.num_agents):

        agent = DQNAgent(
            state_size=env.state_size,
            action_size=env.action_size
        )

        checkpoint = model_dir / f"dqn_agent_{i}.pth"

        if not checkpoint.exists():
            raise FileNotFoundError(
                f"Missing model: {checkpoint}"
            )

        agent.load(str(checkpoint))

        agent.model.eval()

        agents.append(agent)

        print(f"Agent {i}: Model loaded successfully")

    # Reset environment

    states = env.reset()

    metrics = Metrics()

    action_counts = np.zeros(
        env.action_size,
        dtype=int
    )

    start_time = time.perf_counter()

    done = False

    info = None

    with torch.no_grad():

        while not done:

            actions = [

                agents[i].act(
                    states[i],
                    training=False
                )

                for i in range(env.num_agents)

            ]

            for action in actions:
                action_counts[action] += 1

            states, rewards, done, info = env.step(
                actions
            )

            metrics.update(
                rewards,
                info
            )

    execution_time = (
        time.perf_counter() - start_time
    )

    results = metrics.calculate(info)

    results.update({

        "controller": "DQN",

        "execution_time_seconds": execution_time,

        "action_0_count": int(action_counts[0]),

        "action_1_count": int(action_counts[1]),

        "action_0_percentage": (
            action_counts[0] / action_counts.sum() * 100
        ),

        "action_1_percentage": (
            action_counts[1] / action_counts.sum() * 100
        ),

        "scenario": args.scenario,

        "mode": args.mode,

        "seed": args.seed,

        "steps": args.steps

    })

    # Save results

    output_dir = (
        BASE_DIR
        / "results"
        / "dqn_evaluation"
        / f"{args.scenario}_{args.mode}_seed{args.seed}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        output_dir / "dqn_evaluation.csv"
    )

    pd.DataFrame([results]).to_csv(
        output_file,
        index=False
    )

    # Display results

    print("\n" + "=" * 60)
    print("FINAL DQN EVALUATION RESULTS")
    print("=" * 60)

    for key, value in results.items():

        if isinstance(value, float):
            print(f"{key:30}: {value:.3f}")

        else:
            print(f"{key:30}: {value}")

    print("\nDQN EVALUATION COMPLETED")

    print("Results saved:", output_file)


if __name__ == "__main__":
    main()