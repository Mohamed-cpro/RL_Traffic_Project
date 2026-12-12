"""
PPO Explainable AI: Decision Tree Surrogate

Uses the project's custom multi-agent PPO implementation.

The decision tree approximates the trained PPO policies.
It does not expose their exact internal reasoning.
"""

import sys
import argparse

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.tree import (
    DecisionTreeClassifier,
    plot_tree,
    export_text
)

from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(BASE_DIR))

from env.traffic_env import TrafficEnvironment
from agents.ppo_agent import PPOAgent


MODEL_FEATURES = [
    "Lane 0 Queue (NS)",
    "Lane 1 Queue (EW)",
    "Lane 2 Queue (NS)",
    "Lane 3 Queue (EW)",
    "Current Phase",
    "Green Elapsed",
    "Neighbor 1 Queue",
    "Neighbor 2 Queue",
    "Agent ID"
]


STATE_FEATURES = MODEL_FEATURES[:-1]


def load_agents(model_dir, env):

    agents = []

    for i in range(env.num_agents):

        checkpoint = (
            model_dir / f"ppo_agent_{i}.pth"
        )

        if not checkpoint.exists():

            raise FileNotFoundError(
                f"Missing checkpoint: {checkpoint}"
            )

        agent = PPOAgent(
            state_size=env.state_size,
            action_size=env.action_size
        )

        agent.load(str(checkpoint))

        agents.append(agent)

        print(f"Agent {i}: Model loaded successfully")

    return agents


def collect_ppo_decisions(
    model_dir,
    output_csv,
    scenarios,
    episodes,
    steps,
    seed
):

    records = []

    for scenario in scenarios:

        print(f"\nCollecting scenario: {scenario}")

        env = TrafficEnvironment(
            scenario=scenario,
            cooperative=True,
            max_steps=steps,
            seed=seed
        )

        agents = load_agents(model_dir, env)

        for episode in range(episodes):

            states = env.reset(
                seed=seed + episode
            )

            done = False

            while not done:

                actions = [

                    agent.act(
                        states[i],
                        training=False
                    )

                    for i, agent in enumerate(agents)

                ]

                # Save each agent's actual state and decision.

                for i in range(env.num_agents):

                    record = {

                        feature: float(states[i][j])

                        for j, feature in enumerate(
                            STATE_FEATURES
                        )

                    }

                    record["Agent ID"] = i

                    record["ppo_action"] = int(
                        actions[i]
                    )

                    record["scenario"] = scenario

                    record["episode"] = episode + 1

                    record["step"] = env.current_step + 1

                    records.append(record)

                next_states, rewards, done, info = (
                    env.step(actions)
                )

                states = next_states

        print(
            f"Episode collection completed: {episodes}"
        )

    df = pd.DataFrame(records)

    output_csv.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        output_csv,
        index=False
    )

    print("\nPPO DECISION DATASET")

    print("Dataset shape:", df.shape)

    print("\nAction distribution:")

    print(
        df["ppo_action"].value_counts()
    )

    print("\nAction percentages:")

    print(
        df["ppo_action"].value_counts(
            normalize=True
        ) * 100
    )

    return df


def train_and_export_tree(data_csv, output_dir):

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    df = pd.read_csv(data_csv)

    X = df[MODEL_FEATURES]

    y = df["ppo_action"]

    if y.nunique() < 2:

        raise ValueError(
            "Only one PPO action was collected. "
            "A meaningful classification tree cannot "
            "be extracted from this dataset."
        )

    X_train, X_test, y_train, y_test = train_test_split(

        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y

    )

    tree = DecisionTreeClassifier(

        max_depth=5,

        min_samples_leaf=20,

        random_state=42

    )

    tree.fit(
        X_train,
        y_train
    )

    # Export readable rules.

    rules = export_text(

        tree,

        feature_names=MODEL_FEATURES

    )

    rules_path = (
        output_dir / "decision_tree_rules.txt"
    )

    rules_path.write_text(
        rules,
        encoding="utf-8"
    )

    # Calculate surrogate fidelity on unseen samples.

    train_fidelity = tree.score(
        X_train,
        y_train
    )

    test_fidelity = tree.score(
        X_test,
        y_test
    )

    # Plot decision tree.

    class_names = [

        "NS (0)" if c == 0 else "EW (1)"

        for c in tree.classes_

    ]

    plt.figure(figsize=(24, 12))

    plot_tree(

        tree,

        feature_names=MODEL_FEATURES,

        class_names=class_names,

        filled=True,

        rounded=True,

        fontsize=8

    )

    plt.tight_layout()

    plt.savefig(

        output_dir / "decision_tree.png",

        dpi=200,

        bbox_inches="tight"

    )

    plt.close()

    # Feature importance.

    importance = pd.DataFrame({

        "Feature": MODEL_FEATURES,

        "Importance": tree.feature_importances_

    }).sort_values(

        "Importance",

        ascending=False

    )

    importance.to_csv(

        output_dir / "tree_feature_importance.csv",

        index=False

    )

    # Save evaluation information.

    report = (

        f"Training samples: {len(X_train)}\n"

        f"Testing samples: {len(X_test)}\n"

        f"Training fidelity: {train_fidelity:.4f}\n"

        f"Testing fidelity: {test_fidelity:.4f}\n\n"

        "Fidelity measures how accurately the decision tree "

        "imitates the PPO actions.\n"

        "It does not measure traffic-control performance."

    )

    (
        output_dir / "tree_fidelity.txt"
    ).write_text(

        report,

        encoding="utf-8"

    )

    print("\nDECISION TREE RESULTS")

    print("------------------------------")

    print(f"Training fidelity: {train_fidelity:.4f}")

    print(f"Testing fidelity: {test_fidelity:.4f}")

    print("\nFEATURE IMPORTANCE")

    print(importance.to_string(index=False))

    print("\nDecision tree saved successfully.")

    return tree, test_fidelity


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--model-dir",

        default="models/ppo_medium_cooperative_seed123_normalized_v1"

    )

    parser.add_argument(

        "--episodes",

        type=int,

        default=3

    )

    parser.add_argument(

        "--steps",

        type=int,

        default=200

    )

    parser.add_argument(

        "--seed",

        type=int,

        default=500

    )

    args = parser.parse_args()

    if args.episodes < 1 or args.steps < 1:

        parser.error(
            "Episodes and steps must be positive."
        )

    model_dir = (
        BASE_DIR / args.model_dir
    ).resolve()

    output_dir = (
        BASE_DIR / "results" / "xai" / "decision_tree"
    )

    data_csv = (
        output_dir / "ppo_policy_samples.csv"
    )

    print("=" * 60)

    print("PPO DECISION TREE EXPLAINABILITY")

    print("=" * 60)

    print("Model:", model_dir)

    print("Episodes:", args.episodes)

    print("Steps:", args.steps)

    print("=" * 60)

    collect_ppo_decisions(

        model_dir=model_dir,

        output_csv=data_csv,

        scenarios=[
            "low",
            "medium",
            "high",
            "unbalanced"
        ],

        episodes=args.episodes,

        steps=args.steps,

        seed=args.seed

    )

    _, fidelity = train_and_export_tree(

        data_csv,

        output_dir

    )

    print("\n" + "=" * 60)

    print("PPO EXPLAINABILITY COMPLETED")

    print("=" * 60)

    print("Testing fidelity:", fidelity)

    print("Results:", output_dir)


if __name__ == "__main__":

    main()