'''
Training loop for DQN agent on Acrobot-v1.
Uses epsilon-greedy exploration, a replay buffer, and a target network.
Stores training logs in CSV format for later analysis.
'''
import csv
import os
import numpy as np
import torch
from config import C
from agent import DQNAgent
from replay import ReplayBuffer
from env_utils import set_global_seed, make_env, make_video_env

LOG_COLUMNS = ["episode", "steps", "return", "length", "epsilon", "mean_loss", "mean_q", "reached_goal", "seed", "double"] # cols written into the log file

def epsilon_at(step):
    '''
    Exploration rate for a given step
    Decays linearly from EPS_START to EPS_END over EPS_DECAY_STEPS, then stays at EPS_END.
    '''
    fraction = min(step / C.EPS_DECAY_STEPS, 1.0)
    return C.EPS_START + fraction * (C.EPS_END - C.EPS_START)

def run_training(seed=C.SEED, double=C.DOUBLE, total_steps=C.TOTAL_STEPS, verbose=True):
    '''
    Train a DQN agent and return the path to the CSV log file. Prints every 10 episodes if verbose=True.
    '''
    # Seed everything for reproducibility
    set_global_seed(seed)
    env = make_env(seed)
    obs_dim = env.observation_space.shape[0]                #6 ovservations for Acrobot
    n_actions = env.action_space.n                          #3 actions for Acrobot-v1: -1, 0, +1 torque
    agent = DQNAgent(obs_dim, n_actions, double=double)
    buffer = ReplayBuffer(C.BUFFER_SIZE, obs_dim)

    os.makedirs(C.MODELS_DIR, exist_ok=True)
    model_path = os.path.join(C.MODELS_DIR, f"dqn_seed{seed}_double{double}.pth")
    os.makedirs(C.LOGS_DIR, exist_ok=True)
    csv_path = os.path.join(C.LOGS_DIR, f"training_seed{seed}_double{double}.csv")

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(LOG_COLUMNS)                # write header

        state, _ = env.reset(seed=seed)
        episode = 0
        ep_return, ep_length = 0, 0                 # running totals for the current episode
        ep_losses, ep_qs = [], []                   # learn() outputs during this episode

        for step in range(total_steps):
            eps = epsilon_at(step)
            if step < C.WARMUP_STEPS:
                action = env.action_space.sample()  # take random actions during warmup
            else:
                action = agent.act(state, eps)      # otherwise use the agent's policy

            next_state, reward, terminated, truncated, _ = env.step(action)         # Step environment
            buffer.push(state, action, reward, next_state, terminated, truncated)   # Store the transition 

            if step >= C.WARMUP_STEPS and step % C.TRAIN_FREQ == 0:
                results = agent.learn(buffer.sample(C.BATCH_SIZE))  # Sample a batch and learn
                ep_losses.append(results["loss"])
                ep_qs.append(results["mean_q"])

            ep_return += reward
            ep_length += 1
            state = next_state

            if terminated or truncated:  # Episode finished
                writer.writerow([
                    episode,
                    step + 1,                                          # total env steps so far
                    ep_return,                                         # -500 = never reached goal
                    ep_length,
                    round(eps, 4),
                    np.mean(ep_losses) if ep_losses else "",          # blank during warm-up
                    np.mean(ep_qs) if ep_qs else "",
                    int(terminated),                                   # 1 = reached the goal, 0 = timed out
                    seed,
                    double,
                ])
                f.flush()                                              # write to disk

                if verbose and episode % 10 == 0:
                    print(f"ep {episode:4d} | step {step + 1:6d} | return {ep_return:6.0f} "
                          f"| len {ep_length:3d} | eps {eps:.2f}")
                episode += 1
                state,_ = env.reset()
                ep_return, ep_length = 0, 0
                ep_losses, ep_qs = [], []
    env.close()                                                # close the environment after training

    # Save the trained model (adapted from Udacity DRLND)
    torch.save(agent.qnetwork_local.state_dict(), model_path)

    # Record 3 greedy episodes of the trained agent
    video_env = make_video_env(seed, name_prefix=f"trained-seed{seed}-double{double}")
    for ep in range(3):
        state, _ = video_env.reset(seed=seed + 1000 + ep)                       # start positions not used in training
        done = False
        while not done:
            action = agent.act(state, eps=0.0)                                  # no exploration during evaluation
            state, reward, terminated, truncated, _ = video_env.step(action)
            done = terminated or truncated
    video_env.close()                                                           # video is written on close

    return csv_path                                                             # path to the log file for later analysis


if __name__ == "__main__":
    # Usage:  python train.py          -> full run (TOTAL_STEPS from config)
    #         python train.py 5000     -> quick test run of 5000 steps
    import sys
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else C.TOTAL_STEPS
    path = run_training(total_steps=steps)
    print("Saved log to", path)