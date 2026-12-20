import torch
import yaml
import random
import itertools
import gymnasium
from dqn import DQN
from pathlib import Path
import flappy_bird_gymnasium
from experience_replay import ReplayMemory

device = "cuda" if torch.cuda.is_available() else "cpu"

class Agent:
    def __init__(self, hyperparameter_set, render=False):
        #This initializes the environment
        self.env = gymnasium.make("FlappyBird-v0", render_mode="human", use_lidar=render)

        config_path = Path(__file__).resolve().parent / "hyperparameters.yml"
        # Loads hyperparameters from the YAML file based on the provided hyperparameter set name.
        with open(config_path, 'r') as file:
            all_hyperparameter_sets = yaml.safe_load(file)
            hyperparameters = all_hyperparameter_sets[hyperparameter_set]

        self.replay_memory_size = hyperparameters['replay_memory_size']
        self.mini_batch_size = hyperparameters['mini_batch_size']
        self.epsilon_init = hyperparameters['epsilon_init']
        self.epsilon_decay = hyperparameters['epsilon_decay']
        self.epsilon_min = hyperparameters['epsilon_min']

    def run(self, is_training=True):
        num_of_states = self.env.observation_space.shape[0]
        print(self.env.observation_space)
        num_of_actions = self.env.action_space.n
        policy_dqn = DQN(num_of_states, num_of_actions).to(device)
        rewards_per_episode = []
        epsilon_history = [self.epsilon_init]

        # This creates a replay memory to store experiences 
        # for training the agent.
        if is_training:
            replay_memory = ReplayMemory(self.replay_memory_size)

            # Implementaton of epsilon-greedy exploration strategy
            epsilon = self.epsilon_init

        for episode in itertools.count():
            #This resets the environment for a fresh start
            state, _ = self.env.reset()
            terminated = False
            episode_reward = 0.0

            # Convert the state to a PyTorch tensor and move it to the appropriate device (CPU or GPU).
            state = torch.tensor(state, dtype=torch.float, device=device)

            #This initializes an infinite loop
            while not terminated:
                if is_training and random.random() < epsilon:
                    # If a random number is less than epsilon, select a random action (exploration).
                    action = self.env.action_space.sample()
                    action = torch.tensor(action, dtype=torch.int64, device=device)
                else:
                    with torch.no_grad():
                        # Otherwise, select the action with the highest Q-value (exploitation).
                        action = policy_dqn(state.unsqueeze(dim=0)).squeeze(dim=0).argmax().item()

                # Processing:
                new_state, reward, terminated, _, info = self.env.step(action)

                # Accumulate the reward for this episode
                episode_reward += reward

                # Convert the new state and reward to a PyTorch tensor and move it to the appropriate device (CPU or GPU).
                new_state = torch.tensor(new_state, dtype=torch.float, device=device)
                reward = torch.tensor(reward, dtype=torch.float, device=device)

                if is_training:
                    # Store the experience in replay memory
                    replay_memory.append((state, action, new_state, reward, terminated))

                # Update the current state to the new state for the next iteration
                state = new_state

            # Store the total reward for this episode
            rewards_per_episode.append(episode_reward)

            # Slowly decay epsilon after each episode to reduce exploration over time
            epsilon = max(epsilon * self.epsilon_decay, self.epsilon_min)
            epsilon_history.append(epsilon)


        # Since the agent trains indefinitely, there is really no need to close the environment.
        # self.env.close()