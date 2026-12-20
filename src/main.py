import torch
from dqn import DQN
from agent import Agent

if __name__ == '__main__':
    agent = Agent("cartpole1", True)
    agent.run(True)
