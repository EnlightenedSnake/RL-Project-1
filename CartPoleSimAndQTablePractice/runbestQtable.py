import gymnasium as gym
import numpy as np

# Recreate model with saved q table
env = gym.make("CartPole-v1", render_mode="human")
BUCKETS = (3, 3, 6, 12)
STATE_BOUNDS = list(zip(env.observation_space.low, env.observation_space.high))
STATE_BOUNDS[1] = [-0.5,0.5]
STATE_BOUNDS[3] = [-np.radians(50), np.radians(50)]

best_q_table = np.load("cartpole_bestbrain.npy")

def discretize_state(obs):
    ratios = [(obs[i]+abs(STATE_BOUNDS[i][0])) / (STATE_BOUNDS[i][1] - STATE_BOUNDS[i][0]) for i in range(len(obs))]
    new_obs = [int(round((BUCKETS[i] - 1) * ratios[i])) for i in range(len(obs))]
    new_obs = [min(BUCKETS[i] - 1, max(0, new_obs[i])) for i in range(len(obs))]
    return tuple(new_obs)


# Visualizing trained model
obs, _ = env.reset()
done = False
steps = 0

while not done:
    state = discretize_state(obs)
    action = np.argmax(best_q_table[state])
    obs, _, term, trun, _ = env.step(action)
    if term:
        print(f"Failed from termination at step {steps} or {steps*0.02} seconds")
        done = True
    elif steps == 1000:
        print("Reached max steps")
        done = True
        
    steps += 1


env.close()