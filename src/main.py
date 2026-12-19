from dqn import DQN
import torch
if __name__ == '__main__':
    state_dim = 12
    action_dim = 2
    network = DQN(state_dim, action_dim)
    state = torch.randn(1, state_dim) # Test input state
    output = network(state)
    print(output)