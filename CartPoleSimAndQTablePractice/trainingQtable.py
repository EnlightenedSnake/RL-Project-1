import gymnasium as gym
import numpy as np

# Create model

# Create reward function class wrapper
class CenteredPoleRewardWrapper(gym.RewardWrapper):
    def __init__(self, env, pos_weight=0.5,angle_weight=2.0):
        super().__init__(env)
        self.pos_weight = pos_weight
        self.angle_weight = angle_weight
        self.last_obs = None
    
    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self.last_obs = obs
        return obs, info

    def step(self, action):
        obs,reward, terminated, truncated, info = super().step(action)
        self.last_obs = obs
        return obs, self.reward(reward), terminated, truncated, info
    
    # the actual part we are changing
    def reward(self, reward):
        cart_pos = abs(self.last_obs[0])
        pole_angle = abs(self.last_obs[2])

        pos_penality = (cart_pos / 2.4) * self.pos_weight
        angle_penality = (pole_angle /0.2095) * self.angle_weight

        shaped_reward = reward - pos_penality - angle_penality
        return shaped_reward


base_env = gym.make("CartPole-v1")
env = CenteredPoleRewardWrapper(base_env, pos_weight=0.5, angle_weight=2.0) # Change pos_weight(default = 0.5) and angle_weight(default = 2.0) to change reward function
BUCKETS = (7, 5, 6, 12)
STATE_BOUNDS = list(zip(env.observation_space.low, env.observation_space.high))
STATE_BOUNDS[1] = [-0.5,0.5]
STATE_BOUNDS[3] = [-np.radians(50), np.radians(50)]

q_table = np.zeros(BUCKETS + (env.action_space.n,))
best_q_table = np.copy(q_table)
recent_scores = []
best_avg_score = 0

# Training model

LEARNING_RATE = 0.1
DISCOUNT = 0.99
EPSILON = 1.0
EPSILON_DECAY = 0.999
MIN_EPSILON = 0.01

def discretize_state(obs):
    ratios = [(obs[i]+abs(STATE_BOUNDS[i][0])) / (STATE_BOUNDS[i][1] - STATE_BOUNDS[i][0]) for i in range(len(obs))]
    new_obs = [int(round((BUCKETS[i] - 1) * ratios[i])) for i in range(len(obs))]
    new_obs = [min(BUCKETS[i] - 1, max(0, new_obs[i])) for i in range(len(obs))]
    return tuple(new_obs)

#Training loop

for episode in range(5000):
    obs, _ = env.reset()
    state = discretize_state(obs)
    done = False
    total_reward = 0

    while not done:
        if np.random.random() < EPSILON:
            action = env.action_space.sample()
        else:
            action = np.argmax(q_table[state])

        next_obs, reward, terminated, truncated, _ = env.step(action)
        next_state = discretize_state(next_obs)
        done = terminated or truncated
        total_reward += reward

        best_next_q = np.max(q_table[next_state])
        current_q = q_table[state + (action,)]
        q_table[state + (action,)] = current_q + LEARNING_RATE * (reward + DISCOUNT * best_next_q - current_q)

        # save best Q-table
        recent_scores.append(total_reward)
        if len(recent_scores) > 100:
            recent_scores.pop(0) # to have a seperator every 100 episodes
        
        avg_score = np.mean(recent_scores)
        if avg_score > best_avg_score and len(recent_scores) == 100:
            best_avg_score = avg_score
            best_q_table = np.copy(q_table) # Save copy of current q table

        state = next_state

    EPSILON = max(MIN_EPSILON, EPSILON * EPSILON_DECAY)
    if (episode + 1) % 1000 == 0:
        print(f"Episode {episode + 1} | Avg Score: {avg_score:.1f} | Best Avg Score: {best_avg_score:.1f} | Eploration Rate: {EPSILON:.2f}")

env.close()

# Visualizing trained model
print("\nTraining complete!")
env = gym.make("CartPole-v1", render_mode="human")
repeat = True

while repeat:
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

    if(input("Repeat simulation?(yes/no)") == "no"):
        repeat = False

env.close()

if(input("Override best q table?(yes/no)") == "yes"):
    np.save("cartpole_bestbrain.npy", best_q_table)
    print("Saved!")