"""Fixed-time controller: alternate NS and EW on a fixed schedule."""

import numpy as np


class FixedTimeController:
    def __init__(self, num_intersections=4, green_steps=6):
        self.num_intersections = num_intersections
        self.green_steps = green_steps

    def reset(self):
        pass

    def get_action(self, observation=None, step=0):
        phase = (step // self.green_steps) % 2
        return np.full(self.num_intersections, phase, dtype=np.int64)