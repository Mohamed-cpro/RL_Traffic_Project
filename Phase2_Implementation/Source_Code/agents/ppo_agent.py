import numpy as np
import torch
import torch.nn as nn

from torch.distributions import Categorical


# ==========================================
# OBSERVATION NORMALIZATION
# ==========================================

DEFAULT_STATE_SCALE = np.array(
    [
        100.0,  # Lane 0 queue
        100.0,  # Lane 1 queue
        100.0,  # Lane 2 queue
        100.0,  # Lane 3 queue
        1.0,    # Current phase
        200.0,  # Phase duration
        150.0,  # Neighbor 1 queue
        150.0   # Neighbor 2 queue
    ],
    dtype=np.float32
)


# ==========================================
# NEURAL NETWORK
# ==========================================

def net(inp, out):

    return nn.Sequential(

        nn.Linear(inp, 64),
        nn.Tanh(),

        nn.Linear(64, 64),
        nn.Tanh(),

        nn.Linear(64, out)

    )


# ==========================================
# PPO AGENT
# ==========================================

class PPOAgent:

    def __init__(
        self,
        state_size=8,
        action_size=2,
        lr=1e-4,
        gamma=0.99,
        clip=0.2,
        epochs=5,
        batch_size=64,
        gae_lambda=0.95,
        entropy_coef=0.03,
        reward_scale=0.01,
        state_scale=None
    ):

        self.state_size = state_size
        self.action_size = action_size

        self.gamma = gamma
        self.clip = clip
        self.epochs = epochs
        self.batch_size = batch_size
        self.gae_lambda = gae_lambda

        self.entropy_coef = entropy_coef
        self.reward_scale = reward_scale

        self.device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )

        # ==================================
        # STATE NORMALIZATION
        # ==================================

        if state_scale is None:

            state_scale = DEFAULT_STATE_SCALE

        self.state_scale = np.asarray(
            state_scale,
            dtype=np.float32
        )

        if self.state_scale.shape != (state_size,):
            raise ValueError(
                "Invalid state normalization dimensions."
            )

        if np.any(self.state_scale <= 0):
            raise ValueError(
                "State scales must be positive."
            )

        # ==================================
        # ACTOR NETWORK
        # ==================================

        self.actor = net(
            state_size,
            action_size
        ).to(self.device)

        # ==================================
        # CRITIC NETWORK
        # ==================================

        self.critic = net(
            state_size,
            1
        ).to(self.device)

        # ==================================
        # OPTIMIZER
        # ==================================

        self.opt = torch.optim.Adam(

            list(self.actor.parameters()) +
            list(self.critic.parameters()),

            lr=lr

        )

        # ==================================
        # EXPERIENCE MEMORY
        # ==================================

        self.memory = []

    # ======================================
    # STATE PREPROCESSING
    # ======================================

    def preprocess_state(self, state):

        state = np.asarray(
            state,
            dtype=np.float32
        ).reshape(-1)

        if len(state) != self.state_size:

            raise ValueError(
                f"Expected {self.state_size} features, "
                f"received {len(state)}."
            )

        return state / self.state_scale

    # ======================================
    # SELECT ACTION
    # ======================================

    def select_action(
        self,
        state,
        deterministic=False
    ):

        state = self.preprocess_state(state)

        s = torch.as_tensor(
            state,
            dtype=torch.float32,
            device=self.device
        ).reshape(1, -1)

        with torch.no_grad():

            dist = Categorical(
                logits=self.actor(s)
            )

            if deterministic:

                action = torch.argmax(
                    dist.probs,
                    dim=-1
                )

            else:

                action = dist.sample()

            log_prob = dist.log_prob(action)

            value = self.critic(s)

        return (
            int(action.item()),
            float(log_prob.item()),
            float(value.item())
        )

    # ======================================
    # ACTION PROBABILITIES
    # ======================================

    def action_probabilities(self, state):

        state = self.preprocess_state(state)

        s = torch.as_tensor(
            state,
            dtype=torch.float32,
            device=self.device
        ).reshape(1, -1)

        with torch.no_grad():

            probabilities = torch.softmax(
                self.actor(s),
                dim=-1
            )

        return probabilities.cpu().numpy().flatten()

    # ======================================
    # SIMPLE ACTION INTERFACE
    # ======================================

    def act(self, state, training=False):

        return self.select_action(
            state,
            deterministic=not training
        )[0]

    # ======================================
    # STORE EXPERIENCE
    # ======================================

    def remember(
        self,
        state,
        action,
        logp,
        reward,
        done,
        value
    ):

        self.memory.append({

            "state": np.asarray(
                state,
                dtype=np.float32
            ),

            "action": int(action),

            "logp": float(logp),

            "reward": float(reward),

            "done": bool(done),

            "value": float(value)

        })

    # ======================================
    # PPO UPDATE
    # ======================================

    def update(self):

        if not self.memory:
            return {}

        states = np.asarray(
            [
                self.preprocess_state(x["state"])
                for x in self.memory
            ],
            dtype=np.float32
        )

        actions = np.asarray(
            [x["action"] for x in self.memory],
            dtype=np.int64
        )

        old_log_probs = np.asarray(
            [x["logp"] for x in self.memory],
            dtype=np.float32
        )

        rewards = np.asarray(
            [
                x["reward"] * self.reward_scale
                for x in self.memory
            ],
            dtype=np.float32
        )

        dones = np.asarray(
            [x["done"] for x in self.memory],
            dtype=np.float32
        )

        values = np.asarray(
            [x["value"] for x in self.memory],
            dtype=np.float32
        )

        # ==================================
        # TENSORS
        # ==================================

        states = torch.as_tensor(
            states,
            dtype=torch.float32,
            device=self.device
        )

        actions = torch.as_tensor(
            actions,
            dtype=torch.long,
            device=self.device
        )

        old_log_probs = torch.as_tensor(
            old_log_probs,
            dtype=torch.float32,
            device=self.device
        )

        # ==================================
        # GENERALIZED ADVANTAGE ESTIMATION
        # ==================================

        advantages = np.zeros_like(rewards)

        gae = 0.0
        next_value = 0.0

        for t in reversed(range(len(rewards))):

            mask = 1.0 - dones[t]

            delta = (
                rewards[t]
                + self.gamma * next_value * mask
                - values[t]
            )

            gae = (
                delta
                + self.gamma
                * self.gae_lambda
                * mask
                * gae
            )

            advantages[t] = gae

            next_value = values[t]

        returns = advantages + values

        advantages = torch.as_tensor(
            advantages,
            dtype=torch.float32,
            device=self.device
        )

        returns = torch.as_tensor(
            returns,
            dtype=torch.float32,
            device=self.device
        )

        # Normalize advantages

        if len(advantages) > 1:

            advantages = (
                advantages - advantages.mean()
            ) / (
                advantages.std(unbiased=False) + 1e-8
            )

        # ==================================
        # PPO OPTIMIZATION
        # ==================================

        policy_losses = []
        value_losses = []
        entropy_values = []

        for _ in range(self.epochs):

            indices = np.random.permutation(
                len(rewards)
            )

            for start in range(
                0,
                len(rewards),
                self.batch_size
            ):

                batch_indices = indices[
                    start:start + self.batch_size
                ]

                idx = torch.as_tensor(
                    batch_indices,
                    dtype=torch.long,
                    device=self.device
                )

                dist = Categorical(
                    logits=self.actor(states[idx])
                )

                new_log_probs = dist.log_prob(
                    actions[idx]
                )

                ratio = torch.exp(
                    new_log_probs - old_log_probs[idx]
                )

                surr1 = (
                    ratio * advantages[idx]
                )

                surr2 = (
                    torch.clamp(
                        ratio,
                        1.0 - self.clip,
                        1.0 + self.clip
                    ) * advantages[idx]
                )

                policy_loss = -torch.min(
                    surr1,
                    surr2
                ).mean()

                predicted_values = self.critic(
                    states[idx]
                ).squeeze(-1)

                value_loss = (
                    predicted_values - returns[idx]
                ).pow(2).mean()

                entropy = dist.entropy().mean()

                loss = (
                    policy_loss
                    + 0.5 * value_loss
                    - self.entropy_coef * entropy
                )

                self.opt.zero_grad()

                loss.backward()

                nn.utils.clip_grad_norm_(
                    list(self.actor.parameters()) +
                    list(self.critic.parameters()),
                    0.5
                )

                self.opt.step()

                policy_losses.append(
                    policy_loss.item()
                )

                value_losses.append(
                    value_loss.item()
                )

                entropy_values.append(
                    entropy.item()
                )

        self.memory.clear()

        return {

            "policy_loss": float(
                np.mean(policy_losses)
            ),

            "value_loss": float(
                np.mean(value_losses)
            ),

            "entropy": float(
                np.mean(entropy_values)
            )

        }

    # ======================================
    # SAVE MODEL
    # ======================================

    def save(self, path):

        checkpoint = {

            "state_size": self.state_size,

            "action_size": self.action_size,

            "actor": self.actor.state_dict(),

            "critic": self.critic.state_dict(),

            "optimizer": self.opt.state_dict(),

            "state_scale": torch.as_tensor(
                self.state_scale
            ),

            "entropy_coef": self.entropy_coef,

            "reward_scale": self.reward_scale

        }

        torch.save(
            checkpoint,
            str(path)
        )

    # ======================================
    # LOAD MODEL
    # ======================================

    def load(self, path):

        # Only load checkpoints from trusted sources.

        checkpoint = torch.load(
            path,
            map_location=self.device,
            weights_only=False
        )

        if checkpoint.get(
            "state_size",
            self.state_size
        ) != self.state_size:

            raise ValueError(
                "Checkpoint state size mismatch."
            )

        if checkpoint.get(
            "action_size",
            self.action_size
        ) != self.action_size:

            raise ValueError(
                "Checkpoint action size mismatch."
            )

        self.actor.load_state_dict(
            checkpoint["actor"]
        )

        self.critic.load_state_dict(
            checkpoint["critic"]
        )

        if "state_scale" in checkpoint:

            self.state_scale = np.asarray(
                checkpoint["state_scale"],
                dtype=np.float32
            ).reshape(-1)

        if "entropy_coef" in checkpoint:

            self.entropy_coef = float(
                checkpoint["entropy_coef"]
            )

        if "reward_scale" in checkpoint:

            self.reward_scale = float(
                checkpoint["reward_scale"]
            )

        if "optimizer" in checkpoint:

            self.opt.load_state_dict(
                checkpoint["optimizer"]
            )

        self.actor.eval()
        self.critic.eval()