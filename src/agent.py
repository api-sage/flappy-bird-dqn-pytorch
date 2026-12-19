import flappy_bird_gymnasium
import gymnasium

class Agent:
    def __init__(self):
        #This initializes the environment
        self.env = gymnasium.make("FlappyBird-v0", render_mode="human", use_lidar=False)

    def run(self, is_training=True, render=False):
        if render:
            self.env.use_lidar = True
        
        #This resets the environment for a fresh start
        obs, _ = self.env.reset()

        #This initializes an infinite loop
        while True:
            # Next action:
            # (feed the observation to your agent here)
            action = self.env.action_space.sample()

            # Processing:
            obs, reward, terminated, _, info = self.env.step(action)
            
            # Checking if the player is still alive
            if terminated:
                break

        self.env.close()