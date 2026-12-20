import yaml
import torch
import random
import itertools
import gymnasium
from dqn import DQN
import torch.nn as nn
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
        self.learning_rate = hyperparameters['learning_rate']
        self.discount_factor = hyperparameters['discount_factor']

        self.loss_fn = nn.MSELoss()
        self.optimizer = None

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

            target_dqn = DQN(num_of_states, num_of_actions).to(device)
            target_dqn.load_state_dict(policy_dqn.state_dict())

            # Count the number of steps taken in the environment
            step_count=0

            self.optimizer = torch.optim.Adam(policy_dqn.parameters(), lr=self.learning_rate)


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

                    # Increment the step count
                    step_count += 1

                # Update the current state to the new state for the next iteration
                state = new_state

            # Store the total reward for this episode
            rewards_per_episode.append(episode_reward)

            # Slowly decay epsilon after each episode to reduce exploration over time
            epsilon = max(epsilon * self.epsilon_decay, self.epsilon_min)
            epsilon_history.append(epsilon)

            # If enough experiences have been collected, start training the policy DQN
            if len(replay_memory) >= self.mini_batch_size:
                # Sample from memory and train the policy DQN
                mini_batch = replay_memory.sample(self.mini_batch_size)

                self.optimize(mini_batch, policy_dqn, target_dqn)

                # Copy policy DQN weights to target DQN after a defined number of steps
                if step_count > self.network_sync_rate:
                    target_dqn.load_state_dict(policy_dqn.state_dict())
                    step_count = 0


        # Since the agent trains indefinitely, there is really no need to close the environment.
        # self.env.close()

    def optimize(self, mini_batch, policy_dqn, target_dqn):
        # Transpose the list of experiences and seperate each element
        states, actions, new_states, rewards, terminations = zip(*mini_batch)

        # Stack tensors to create batch tensors
        # tensor([1, 2, 3]) -> tensor([[1], [2], [3]])
        states = torch.stack(states)
        actions = torch.tensor(actions)
        new_states = torch.stack(new_states)
        rewards = torch.stack(rewards)
        terminations = torch.tensor(terminations).float().to(device)

        with torch.no_grad():
            # Compute the target Q-values (expected returns) using the target DQN
            target_q = rewards + (1-terminations) * self.discount_factor * target_dqn(new_states).max(dim=1)[0]

        # Calculate the current Q-values using the policy DQN
        current_q = policy_dqn(states).gather(dim=1, index=actions.unsqueeze(dim=1)).squeeze()

        # Compute the loss for the whole mini-batch
        loss = self.loss_fn(current_q, target_q)

        # Optimize the policy DQN using backpropagation
        self.optimizer.zero_grad() # Resets gradients to zero before backpropagation to prevent accumulation from previous iterations.
        loss.backward() # Computes gradients (backpropagation)
        self.optimizer.step() # Update the nn parameters i.e. weights and biases

        '''
        # THIS IS AN ALTERNATIVE UNOPTIMIZED VERSION OF THE OPTIMIZE FUNCTION
        for state, action, new_state, reward, terminated in mini_batch:
            if terminated:
                target = reward
            else:
                with torch.no_grad():
                    target_q = reward + self.discount_factor * target_dqn(new_state).max()

            current_q = policy_dqn(state)

            # Compute the loss for the whole mini-batch
            loss = self.loss_fn(current_q, target_q)

            # Optimize the policy DQN using backpropagation
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
        '''

                