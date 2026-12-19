import torch
from torch import nn
import torch.nn.functional as F

#Standard way to create a neural network in PyTorch is to create a class that inherits from nn.Module.
#This class will define the architecture of the neural network and how it processes input data to produce output.
class DQN(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super(DQN, self).__init__()
        # Define the layers of the neural network
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, action_dim)

    def forward(self, x):
        # Define the forward pass of the neural network
        x = F.relu(self.fc1(x))
        return self.fc2(x)
