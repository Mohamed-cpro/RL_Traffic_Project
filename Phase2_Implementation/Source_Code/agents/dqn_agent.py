import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class DQN(nn.Module):

    def __init__(self, state_size, action_size):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(state_size, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_size)
        )

    def forward(self, x):
        return self.network(x)


class DQNAgent:

    def __init__(self, state_size=8, action_size=2):

        self.action_size = action_size

        self.gamma = 0.99
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.98

        self.batch_size = 64
        self.memory = deque(maxlen=20000)

        self.model = DQN(state_size, action_size)
        self.target_model = DQN(state_size, action_size)

        self.update_target()

        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=0.001
        )

        self.loss_function = nn.SmoothL1Loss()

    def act(self, state, training=True):

        if training and random.random() < self.epsilon:
            return random.randrange(self.action_size)

        state = torch.tensor(
            state,
            dtype=torch.float32
        ).unsqueeze(0)

        with torch.no_grad():
            q_values = self.model(state)

        return q_values.argmax(dim=1).item()

    def remember(self, state, action, reward, next_state, done):

        self.memory.append(
            (state, action, reward, next_state, done)
        )

    def train(self):

        if len(self.memory) < self.batch_size:
            return

        batch = random.sample(
            self.memory,
            self.batch_size
        )

        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.tensor(
            np.array(states), dtype=torch.float32
        )

        next_states = torch.tensor(
            np.array(next_states), dtype=torch.float32
        )

        actions = torch.tensor(
            actions, dtype=torch.long
        ).unsqueeze(1)

        rewards = torch.tensor(
            rewards, dtype=torch.float32
        )

        dones = torch.tensor(
            dones, dtype=torch.float32
        )

        current_q = self.model(states).gather(
            1, actions
        ).squeeze(1)

        with torch.no_grad():

            next_q = self.target_model(
                next_states
            ).max(dim=1).values

            target_q = rewards + (
                self.gamma * next_q * (1 - dones)
            )

        loss = self.loss_function(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), 10
        )

        self.optimizer.step()

    def update_target(self):

        self.target_model.load_state_dict(
            self.model.state_dict()
        )

    def decay_epsilon(self):

        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay
        )

    def save(self, path):

        torch.save(self.model.state_dict(), path)

    def load(self, path):

        self.model.load_state_dict(
            torch.load(
                path,
                map_location="cpu",
                weights_only=True
            )
        )

        self.update_target()
        self.epsilon = 0