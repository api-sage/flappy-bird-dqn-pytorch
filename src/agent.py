import flappy_bird_gymnasium
import gymnasium

#This initializes the environment
env = gymnasium.make("FlappyBird-v0", render_mode="human", use_lidar=True)

#This resets the environment for a fresh start
obs, _ = env.reset()

#This initializes an infinite loop
while True:
    # Next action:
    # (feed the observation to your agent here)
    action = env.action_space.sample()

    # Processing:
    obs, reward, terminated, _, info = env.step(action)
    
    # Checking if the player is still alive
    if terminated:
        break

env.close()