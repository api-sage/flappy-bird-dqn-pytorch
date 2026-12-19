import random
from collections import deque

class ReplayMemory:
    def __init__(self, maxlen, seed=None):
        self.memory = deque([], maxlen=maxlen)
        # Optional seed for reproducibility
        if seed is not None:
            random.seed(seed)

    # Append expereince to the memory
    def append(self, transition):
        self.memory.append(transition)

    # Randomly sample a batch of experiences from the momory
    def sample(self, sample_size):
        return random.sample(self.memory, sample_size)

    # Returns the length of the memory
    def __len__(self):
        return len(self.memory)