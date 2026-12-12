import numpy as np


class Metrics:

    def __init__(self):

        self.queues = []
        self.rewards = []

    def update(self, rewards, info):

        self.queues.append(
            info["queue_length"]
        )

        self.rewards.append(
            float(np.sum(rewards))
        )

    def calculate(self, info):

        if not self.queues:

            raise ValueError(
                "No simulation data available."
            )

        return {

            "average_queue": float(
                np.mean(self.queues)
            ),

            "total_waiting": int(
                info["total_waiting"]
            ),

            "throughput": int(
                info["throughput"]
            ),

            "cumulative_reward": float(
                np.sum(self.rewards)
            )

        }