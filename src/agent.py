import torch
import itertools
import gymnasium
from dqn import DQN
import flappy_bird_gymnasium
from experience_replay import Replaymemory

device = "cuda" if torch.cuda.is_available() else "cpu"
class Agent:
    def __init__(self, render=False):
        #This initializes the environment
        self.env = gymnasium.make("FlappyBird-v0", render_mode="human", use_lidar=render)

    def run(self, is_training=True):
        num_of_states = self.env.observation_space.shape[0]
        num_of_actions = self.env.action_space.n
        policy_dqn = DQN(num_of_states, num_of_actions).to_device(device)
        rewards_per_episode = []

        # This creates a replay memory to store experiences 
        # for training the agent.
        if is_training:
            replay_memory = Replaymemory(10000)

        for episode in itertools.count():
            #This resets the environment for a fresh start
            state, _ = self.env.reset()
            terminated = False
            episode_reward = 0.0

            #This initializes an infinite loop
            while not terminated:
                # Next action:
                # (feed the observation to your agent here)
                action = self.env.action_space.sample()

                # Processing:
                new_state, reward, terminated, _, info = self.env.step(action)

                # Accumulate the reward for this episode
                episode_reward += reward
                
                if is_training:
                    # Store the experience in replay memory
                    replay_memory.append((state, action, new_state, reward, terminated))

                # Update the current state to the new state for the next iteration
                state = new_state

            # Store the total reward for this episode
            rewards_per_episode.append(episode_reward)

        # Since the agent trains indefinitely, there is really no need to close the environment.
        # self.env.close()