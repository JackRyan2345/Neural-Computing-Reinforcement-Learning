import random
import numpy as np
import torch
import gymnasium as gym
from gymnasium.wrappers import RecordVideo
from config import C

def set_global_seed(seed):

    '''
    Seed everything to make results reproducible.
    Must be called before DQNAgent is created, otherwise the networks will be initialized unseeded.
    '''

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def make_env(seed, env_id = C.ENV_ID, render_mode = None):
    env = gym.make(env_id, render_mode=render_mode)  # Create environment
    env.action_space.seed(seed)                      # seed action space
    return env

def make_video_env(seed, video_dir = C.VIDEOS_DIR, name_prefix="acrobot", record_every=1):
    env = make_env(seed, render_mode="rgb_array")           # Create environment with video recording
    env = RecordVideo(
        env,
        video_folder=video_dir,                             # Where to save the videos
        name_prefix=name_prefix,
        episode_trigger=lambda x: x % record_every == 0     # record every nth episode
    )
    return env

if __name__ == "__main__":
    venv = make_video_env(0, name_prefix="test")
    s, _ = venv.reset(seed=0)
    done, steps = False, 0
    while not done:
        s, r, terminated, truncated, _ = venv.step(venv.action_space.sample())
        done = terminated or truncated
        steps += 1
    venv.close()                                                # video is written on close
    print(f"Video episode finished after {steps} steps")        # expect 500 (random agent)
    print("Check the videos/ folder for test-episode-0.mp4")