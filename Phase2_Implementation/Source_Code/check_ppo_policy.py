import numpy as np
import pandas as pd
import torch

from pathlib import Path
from agents.ppo_agent import PPOAgent


# Load collected observations
data = pd.read_csv(
    "results/xai/decision_tree/ppo_policy_samples.csv"
)

# Extract states
X = data.drop(
    columns=["ppo_action"]
).values

state_size = X.shape[1]

# Load PPO agent
agent = PPOAgent(
    state_size=state_size,
    action_size=2
)

agent.load(
    "models/ppo_medium_cooperative_seed42/ppo_agent_0.pth"
)

agent.actor.eval()

probabilities = []

with torch.no_grad():

    for state in X:

        state = torch.tensor(
            state,
            dtype=torch.float32,
            device=agent.device
        ).reshape(1, -1)

        logits = agent.actor(state)

        probs = torch.softmax(
            logits,
            dim=-1
        )

        probabilities.append(
            probs.cpu().numpy()[0]
        )

probabilities = np.array(probabilities)

print("\nPPO ACTION PROBABILITIES")

print("Average probability Action 0:",
      probabilities[:, 0].mean())

print("Average probability Action 1:",
      probabilities[:, 1].mean())

print("\nPredicted action distribution:")

predictions = np.argmax(
    probabilities,
    axis=1
)

print(
    pd.Series(predictions).value_counts()
)

print("\nAverage action probabilities:")

print(
    pd.DataFrame(
        probabilities,
        columns=["Action 0", "Action 1"]
    ).describe()
)