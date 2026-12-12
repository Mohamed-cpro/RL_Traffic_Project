import numpy as np
import pandas as pd

from pathlib import Path

from env.traffic_env import TrafficEnvironment
from agents.ppo_agent import PPOAgent


BASE = Path(__file__).resolve().parent

MODEL_DIR = (
    BASE
    / "models"
    / "ppo_medium_cooperative_seed123"
)

OUTPUT_DIR = (
    BASE
    / "results"
    / "ppo_diagnostics"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def main():

    print("=" * 60)
    print("PPO POLICY DIAGNOSTICS")
    print("=" * 60)

    env = TrafficEnvironment(
        scenario="medium",
        cooperative=True,
        max_steps=200,
        seed=789
    )

    agents = []

    for i in range(env.num_agents):

        agent = PPOAgent(
            state_size=8,
            action_size=2
        )

        checkpoint = (
            MODEL_DIR / f"ppo_agent_{i}.pth"
        )

        agent.load(str(checkpoint))

        agents.append(agent)

        print(f"Agent {i}: Model loaded")

    states = env.reset()

    records = []

    for step in range(200):

        actions = []

        for i, agent in enumerate(agents):

            state = states[i]

            probabilities = (
                agent.action_probabilities(state)
            )

            action = int(
                np.argmax(probabilities)
            )

            row = {
                "step": step + 1,
                "agent": i,

                "action": action,

                "prob_action_0": probabilities[0],

                "prob_action_1": probabilities[1],

                "phase": env.phases[i],

                "phase_time": env.phase_times[i]
            }

            for j in range(8):

                row[f"state_{j}"] = state[j]

            records.append(row)

            actions.append(action)

        states, rewards, done, info = (
            env.step(actions)
        )

        if done:
            break

    df = pd.DataFrame(records)

    output_file = (
        OUTPUT_DIR
        / "ppo_policy_diagnostics.csv"
    )

    df.to_csv(
        output_file,
        index=False
    )

    print("\nACTION DISTRIBUTION")

    for i in range(4):

        agent_data = df[
            df["agent"] == i
        ]

        print(f"\nAgent {i}")

        print(
            agent_data["action"]
            .value_counts(normalize=True)
            .mul(100)
        )

    print("\nAVERAGE ACTION PROBABILITIES")

    print(
        df.groupby("agent")[
            [
                "prob_action_0",
                "prob_action_1"
            ]
        ].mean()
    )

    print("\nPROBABILITY VARIATION")

    print(
        df.groupby("agent")[
            [
                "prob_action_0",
                "prob_action_1"
            ]
        ].std()
    )

    print("\nSTATE RANGES")

    state_columns = [
        f"state_{i}"
        for i in range(8)
    ]

    print(
        df[state_columns].describe().round(2)
    )

    print("\nDIAGNOSTICS COMPLETED")

    print("Saved:", output_file)


if __name__ == "__main__":

    main()