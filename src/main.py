import torch
from dqn import DQN
from agent import Agent

if __name__ == '__main__':
    agent = Agent(True)
    agent.run(False)
    state_dim = 12
    action_dim = 2
    network = DQN(state_dim, action_dim)
    state = torch.randn(1, state_dim) # Test input state
    output = network(state)
    print(output)
