'''
Random-policy baseline for Acrobot-v1.
Plays episodes with uniformly random actions and logs them in the same CSV
format as train.py, giving a "no learning" reference for the DQN results.
'''
import csv
import os
import numpy as np
from config import C
from env_utils import set_global_seed, make_env
from train import LOG_COLUMNS                       # same columns as the training log

def run_random_baseline(seed=C.SEED, n_episodes=100, verbose=True):
    '''
    Run n_episodes of random actions and return the path to the CSV log.
    '''
    set_global_seed(seed)
    env = make_env(seed)
    os.makedirs(C.LOGS_DIR, exist_ok=True)
    csv_path = os.path.join(C.LOGS_DIR, f"random_baseline_seed{seed}.csv")

    returns = []
    total_steps = 0
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(LOG_COLUMNS)

        state, _ = env.reset(seed=seed)
        for episode in range(n_episodes):
            ep_return, ep_length, done = 0, 0, False
            while not done:
                action = env.action_space.sample()  # take random action
                state, reward, terminated, truncated, _ = env.step(action)
                ep_return += reward
                ep_length += 1
                done = terminated or truncated
            total_steps += ep_length

            writer.writerow([episode, total_steps, ep_return, ep_length, 1.0,
                             "", "", int(terminated), seed, "random"])
            returns.append(ep_return)
            state, _ = env.reset()
    env.close()
    if verbose:
        print(f"Random policy over {n_episodes} episodes: "
              f"{np.mean(returns):.1f} ± {np.std(returns):.1f}  "
              f"(reached goal in {sum(r > -500 for r in returns)} episodes)")
    return csv_path

if __name__ == "__main__":
    path = run_random_baseline()
    print("Saved log to", path)
