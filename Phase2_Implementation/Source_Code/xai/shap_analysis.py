import sys
from pathlib import Path

# ==========================
# Project paths
# ==========================

BASE_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(BASE_DIR))

MODELS_DIR = BASE_DIR / "models" / "medium_cooperative_seed123"
XAI_DIR = BASE_DIR / "results" / "xai"

XAI_DIR.mkdir(parents=True, exist_ok=True)

# ==========================
# Imports
# ==========================

import shap
import torch
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from env.traffic_env import TrafficEnvironment
from agents.dqn_agent import DQNAgent


def main():

    torch.set_num_threads(1)

    print("=" * 60)
    print("SHAP EXPLAINABLE AI ANALYSIS")
    print("=" * 60)

    # ==========================
    # Create environment
    # ==========================

    env = TrafficEnvironment(
        scenario="medium",
        cooperative=True,
        max_steps=200,
        seed=123
    )

    agents = [DQNAgent() for _ in range(4)]

    # ==========================
    # Load trained models
    # ==========================

    for i, agent in enumerate(agents):

        model_path = MODELS_DIR / f"dqn_agent_{i}.pth"

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}\n"
                "Move your trained models into Source_Code/models "
                "or run train_dqn.py first."
            )

        agent.load(model_path)
        agent.model.eval()

        print(f"Agent {i} model loaded successfully.")

    # ==========================
    # Collect real agent states
    # ==========================

    states = env.reset()

    samples = []
    decision_records = []

    done = False

    while not done:

        current_state = states[0].copy()

        actions = [
            agents[i].act(states[i], training=False)
            for i in range(4)
        ]

        samples.append(current_state)

        states, rewards, done, info = env.step(actions)

        decision_records.append({
            "step": env.current_step,
            "requested_action": actions[0],
            "applied_phase": int(env.phases[0])
        })

    samples = np.array(samples, dtype=np.float32)

    print(f"\nCollected {len(samples)} real traffic states.")

    # ==========================
    # Feature names
    # ==========================

    feature_names = [
        "North Queue",
        "East Queue",
        "South Queue",
        "West Queue",
        "Current Phase",
        "Time in Phase",
        "Neighbor 1 Queue",
        "Neighbor 2 Queue"
    ]

    # ==========================
    # DQN prediction function
    # ==========================

    def predict_action_preference(x):

        x = torch.tensor(
            x,
            dtype=torch.float32
        )

        with torch.no_grad():

            q_values = agents[0].model(x).cpu().numpy()

        # Positive: East-West preferred
        # Negative: North-South preferred

        return q_values[:, 1] - q_values[:, 0]

    # ==========================
    # Prepare SHAP data
    # ==========================

    background = shap.sample(
        samples[:100],
        30,
        random_state=42
    )

    test_samples = samples[100:150]

    print("\nCalculating SHAP values...")
    print("Please wait...\n")

    explainer = shap.KernelExplainer(
        predict_action_preference,
        background
    )

    shap_values = explainer.shap_values(
        test_samples,
        nsamples=100
    )

    shap_values = np.asarray(shap_values)

    # ==========================
    # SHAP summary plot
    # ==========================

    shap.summary_plot(
        shap_values,
        test_samples,
        feature_names=feature_names,
        show=False
    )

    plt.tight_layout()

    plt.savefig(
        XAI_DIR / "shap_summary.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close("all")

    # ==========================
    # Feature importance
    # ==========================

    importance = np.abs(shap_values).mean(axis=0)

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    importance_df.to_csv(
        XAI_DIR / "shap_importance.csv",
        index=False
    )

    print("\nSHAP FEATURE IMPORTANCE")
    print("-" * 60)

    for _, row in importance_df.iterrows():

        print(
            f"{row['Feature']:<25}"
            f"{row['Importance']:.4f}"
        )

    # ==========================
    # Feature importance bar chart
    # ==========================

    plot_df = importance_df.sort_values(
        by="Importance",
        ascending=True
    )

    plt.figure(figsize=(10, 6))

    plt.barh(
        plot_df["Feature"],
        plot_df["Importance"],
        color="steelblue"
    )

    plt.xlabel("Mean Absolute SHAP Value")
    plt.ylabel("State Feature")
    plt.title("DQN Agent 0 - SHAP Feature Importance")
    plt.tight_layout()

    plt.savefig(
        XAI_DIR / "shap_importance.png",
        dpi=200
    )

    plt.close()

    # ==========================
    # Explain one real decision
    # ==========================

    index = 0

    explanation = shap.Explanation(
        values=shap_values[index],
        base_values=float(
            np.asarray(explainer.expected_value).item()
        ),
        data=test_samples[index],
        feature_names=feature_names
    )

    shap.plots.waterfall(
        explanation,
        show=False
    )

    plt.savefig(
        XAI_DIR / "shap_decision.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close("all")

    # ==========================
    # Display explained decision
    # ==========================

    explained_state = test_samples[index]

    with torch.no_grad():

        q_values = agents[0].model(
            torch.tensor(
                explained_state,
                dtype=torch.float32
            ).unsqueeze(0)
        ).cpu().numpy()[0]

    action = int(np.argmax(q_values))

    action_name = (
        "North-South Green"
        if action == 0
        else "East-West Green"
    )

    record = decision_records[100 + index]

    applied_phase = (
        "North-South Green"
        if record["applied_phase"] == 0
        else "East-West Green"
    )

    print("\nINDIVIDUAL AGENT DECISION")
    print("-" * 60)

    for name, value in zip(
        feature_names,
        explained_state
    ):
        print(f"{name:<25}: {value:.2f}")

    print(f"\nQ-value Action 0: {q_values[0]:.4f}")
    print(f"Q-value Action 1: {q_values[1]:.4f}")

    print(f"Selected Action: {action}")
    print(f"Requested Signal: {action_name}")
    print(f"Applied Signal: {applied_phase}")

    if action != record["applied_phase"]:

        print(
            "The requested phase change was delayed "
            "by the minimum green time constraint."
        )

    # Save actual agent decisions

    pd.DataFrame(decision_records).to_csv(
        XAI_DIR / "agent_decisions.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("SHAP ANALYSIS COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print(f"Results saved in:\n{XAI_DIR}")


if __name__ == "__main__":
    main()