import sys
from pathlib import Path

# ==========================
# Project paths
# ==========================

BASE_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(BASE_DIR))

MODELS_DIR = BASE_DIR / "models"

RESULTS_DIR = BASE_DIR / "results" / "experiments"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ==========================
# Imports
# ==========================

import time
import torch
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from env.traffic_env import TrafficEnvironment
from agents.dqn_agent import DQNAgent
from evaluation.metrics import Metrics


# ==========================
# Experiment configuration
# ==========================

SCENARIOS = [
    "low",
    "medium",
    "high",
    "unbalanced"
]

SEEDS = [456, 789, 123, 321, 654]

STEPS = 200

MODES = {
    "cooperative": {
        "cooperative": True,
        "model_dir": MODELS_DIR
    },

    "independent": {
        "cooperative": False,
        "model_dir": (
            MODELS_DIR / "medium_independent_seed42"
        )
    }
}

METRIC_NAMES = {
    "average_queue": "Average Queue Length",
    "total_waiting": "Total Waiting (Vehicle-Steps)",
    "throughput": "Throughput (Vehicles)",
    "cumulative_reward": "Cumulative Reward"
}


# ==========================
# Load trained agents
# ==========================

def load_agents(model_dir, env):

    agents = []

    for i in range(env.num_agents):

        agent = DQNAgent(
            state_size=env.state_size,
            action_size=env.action_size
        )

        model_path = model_dir / f"dqn_agent_{i}.pth"

        if not model_path.exists():

            raise FileNotFoundError(
                f"Missing trained model: {model_path}"
            )

        agent.load(model_path)
        agent.model.eval()

        agents.append(agent)

    return agents


# ==========================
# Evaluate one experiment
# ==========================

def evaluate(scenario, mode, seed):

    config = MODES[mode]

    env = TrafficEnvironment(
        scenario=scenario,
        cooperative=config["cooperative"],
        max_steps=STEPS,
        seed=seed
    )

    agents = load_agents(
        config["model_dir"],
        env
    )

    states = env.reset()

    metrics = Metrics()

    done = False

    start_time = time.perf_counter()

    with torch.no_grad():

        while not done:

            actions = [
                agents[i].act(
                    states[i],
                    training=False
                )
                for i in range(env.num_agents)
            ]

            states, rewards, done, info = env.step(
                actions
            )

            metrics.update(rewards, info)

    elapsed_time = time.perf_counter() - start_time

    result = metrics.calculate(info)

    result["scenario"] = scenario
    result["mode"] = mode
    result["seed"] = seed
    result["steps"] = STEPS
    result["execution_time_seconds"] = elapsed_time

    return result


# ==========================
# Generate comparison graphs
# ==========================

def generate_graphs(df):

    x = np.arange(len(SCENARIOS))

    width = 0.35

    for metric, label in METRIC_NAMES.items():

        cooperative = (
            df[df["mode"] == "cooperative"]
            .groupby("scenario")[metric]
        )

        independent = (
            df[df["mode"] == "independent"]
            .groupby("scenario")[metric]
        )

        cooperative_mean = (
            cooperative.mean().reindex(SCENARIOS)
        )

        independent_mean = (
            independent.mean().reindex(SCENARIOS)
        )

        cooperative_std = (
            cooperative.std()
            .reindex(SCENARIOS)
            .fillna(0)
        )

        independent_std = (
            independent.std()
            .reindex(SCENARIOS)
            .fillna(0)
        )

        fig, ax = plt.subplots(
            figsize=(11, 6)
        )

        ax.bar(
            x - width / 2,
            cooperative_mean,
            width,
            yerr=cooperative_std,
            capsize=5,
            label="Cooperative DQN",
            color="steelblue"
        )

        ax.bar(
            x + width / 2,
            independent_mean,
            width,
            yerr=independent_std,
            capsize=5,
            label="Independent DQN",
            color="darkorange"
        )

        ax.set_xticks(x)

        ax.set_xticklabels([
            scenario.capitalize()
            for scenario in SCENARIOS
        ])

        ax.set_xlabel("Traffic Scenario")
        ax.set_ylabel(label)

        ax.set_title(
            f"Cooperative vs Independent DQN\n{label}"
        )

        ax.legend()

        ax.grid(
            axis="y",
            alpha=0.3
        )

        fig.tight_layout()

        fig.savefig(
            RESULTS_DIR / f"{metric}_comparison.png",
            dpi=200
        )

        plt.close(fig)


# ==========================
# Percentage comparisons
# ==========================

def generate_comparison_table(df):

    rows = []

    for scenario in SCENARIOS:

        scenario_df = df[
            df["scenario"] == scenario
        ]

        cooperative = scenario_df[
            scenario_df["mode"] == "cooperative"
        ]

        independent = scenario_df[
            scenario_df["mode"] == "independent"
        ]

        for metric in METRIC_NAMES:

            coop_mean = cooperative[metric].mean()

            ind_mean = independent[metric].mean()

            lower_is_better = metric in [
                "average_queue",
                "total_waiting"
            ]

            if np.isclose(coop_mean, ind_mean):

                winner = "Tie"

            elif lower_is_better:

                winner = (
                    "Cooperative"
                    if coop_mean < ind_mean
                    else "Independent"
                )

            else:

                winner = (
                    "Cooperative"
                    if coop_mean > ind_mean
                    else "Independent"
                )

            if abs(coop_mean) > 0:

                if lower_is_better:

                    improvement = (
                        (coop_mean - ind_mean)
                        / abs(coop_mean)
                    ) * 100

                else:

                    improvement = (
                        (ind_mean - coop_mean)
                        / abs(coop_mean)
                    ) * 100

            else:

                improvement = np.nan

            rows.append({
                "scenario": scenario,
                "metric": metric,
                "cooperative_mean": coop_mean,
                "independent_mean": ind_mean,
                "independent_improvement_percent": improvement,
                "winner": winner
            })

    comparison_df = pd.DataFrame(rows)

    comparison_df.to_csv(
        RESULTS_DIR / "cooperation_comparison.csv",
        index=False
    )

    return comparison_df


# ==========================
# Main experiment loop
# ==========================

def main():

    torch.set_num_threads(1)

    results = []

    total_experiments = (
        len(SCENARIOS)
        * len(MODES)
        * len(SEEDS)
    )

    experiment_number = 0

    print("=" * 75)
    print("MULTI-AGENT DQN EXPERIMENTAL EVALUATION")
    print("=" * 75)

    print(f"Scenarios: {SCENARIOS}")
    print(f"Seeds: {SEEDS}")
    print(f"Steps per experiment: {STEPS}")
    print(f"Total experiments: {total_experiments}")

    print("=" * 75)

    for scenario in SCENARIOS:

        for seed in SEEDS:

            for mode in MODES:

                experiment_number += 1

                result = evaluate(
                    scenario,
                    mode,
                    seed
                )

                results.append(result)

                print(
                    f"[{experiment_number}/{total_experiments}] "
                    f"Scenario: {scenario:<10} | "
                    f"Mode: {mode:<12} | "
                    f"Seed: {seed} | "
                    f"Queue: {result['average_queue']:.2f} | "
                    f"Waiting: {result['total_waiting']:.0f} | "
                    f"Throughput: {result['throughput']:.0f} | "
                    f"Reward: {result['cumulative_reward']:.2f}"
                )

    # ==========================
    # Save raw results
    # ==========================

    df = pd.DataFrame(results)

    df.to_csv(
        RESULTS_DIR / "evaluation_results.csv",
        index=False
    )

    # ==========================
    # Calculate statistical summary
    # ==========================

    metrics = list(METRIC_NAMES.keys())

    metrics.append("execution_time_seconds")

    summary = (
        df.groupby(["scenario", "mode"])[metrics]
        .agg(["mean", "std"])
    )

    summary.columns = [
        f"{metric}_{stat}"
        for metric, stat in summary.columns
    ]

    summary = summary.reset_index()

    summary.to_csv(
        RESULTS_DIR / "scenario_comparison.csv",
        index=False
    )

    # ==========================
    # Generate comparison table
    # ==========================

    comparison_df = generate_comparison_table(df)

    # ==========================
    # Generate graphs
    # ==========================

    generate_graphs(df)

    # ==========================
    # Print final results
    # ==========================

    print("\n" + "=" * 75)
    print("FINAL SCENARIO COMPARISON")
    print("=" * 75)

    print(
        comparison_df.round(2).to_string(
            index=False
        )
    )

    print("\n" + "=" * 75)
    print("NUMBER OF METRIC COMPARISONS WON")
    print("=" * 75)

    print(
        comparison_df["winner"].value_counts()
    )

    print("\n" + "=" * 75)
    print("ALL EXPERIMENTS COMPLETED SUCCESSFULLY")
    print("=" * 75)

    print(f"Results saved in:\n{RESULTS_DIR}")


if __name__ == "__main__":
    main()