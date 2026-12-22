from collections import deque
from dataclasses import dataclass
import random

@dataclass
class Transition:
    observation: object
    action: object
    reward: float
    next_observation: object
    done: bool

class ReplayBuffer:
    def __init__(self, capacity=20000):
        self.data = deque(maxlen=capacity)

    def add(self, transition):
        self.data.append(transition)

    def sample(self, batch_size):
        return random.sample(self.data, min(batch_size, len(self.data)))

    def __len__(self):
        return len(self.data)
