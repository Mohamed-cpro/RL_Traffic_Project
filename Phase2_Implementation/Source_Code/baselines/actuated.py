"""
Simple actuated traffic signal controller.

Selects the phase with the larger total queue.

Action 0: North-South (lanes 0 and 2)
Action 1: East-West (lanes 1 and 3)
"""

import numpy as np


class ActuatedController:

    def __init__(
        self,
        num_intersections=4,
        min_green_steps=5
    ):

        self.num_intersections = num_intersections

        self.min_green_steps = min_green_steps

        self.current_actions = np.zeros(
            num_intersections,
            dtype=np.int64
        )

        self.elapsed = np.zeros(
            num_intersections,
            dtype=np.int64
        )

    def reset(self):

        self.current_actions[:] = 0

        self.elapsed[:] = 0

    def get_action(self, observation):

        obs = np.asarray(
            observation,
            dtype=np.float32
        ).reshape(self.num_intersections, 8)

        actions = self.current_actions.copy()

        for i in range(self.num_intersections):

            # Total North-South queue
            ns_queue = obs[i, 0] + obs[i, 2]

            # Total East-West queue
            ew_queue = obs[i, 1] + obs[i, 3]

            preferred = (
                0 if ns_queue >= ew_queue else 1
            )

            if preferred == self.current_actions[i]:

                self.elapsed[i] += 1

            elif self.elapsed[i] >= self.min_green_steps:

                actions[i] = preferred

                self.current_actions[i] = preferred

                self.elapsed[i] = 0

            else:

                self.elapsed[i] += 1

        return actions