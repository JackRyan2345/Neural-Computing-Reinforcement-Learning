from types import SimpleNamespace

C = SimpleNamespace(
    ENV_ID = "Acrobot-v1",

    #Jack
    HIDDEN = 128,
    GAMMA = 0.99,
    TAU = 0.005,
    GRAD_CLIP = 10.0,
    DOUBLE = False,

    #oran
    # Based on the RL Baselines3 Zoo tuned DQN config for Acrobot-v1
    SEED = 0,                   # Base random seed
    BATCH_SIZE = 128,           # Number of experiences to sample from the replay buffer for each training step
    BUFFER_SIZE = 50000,        # Maximum number of experiences to store in the replay buffer
    TOTAL_STEPS = 100000,       # Total number of steps to run the training loop
    WARMUP_STEPS = 1000,        # Number of steps to take random actions before training starts
    LOGS_DIR = "logs",          # Where to save training logs
    VIDEOS_DIR = "videos",      # Where to save training videos
    LR = 1e-3,                  # Learning rate
    TRAIN_FREQ = 1,             # 1 learn() call per env step
    EPS_START = 1.0,            # Initial value of epsilon for the epsilon-greedy policy, fully random at start
    EPS_END = 0.1,              # Final value of epsilon for the epsilon-greedy policy, 10% random at end
    EPS_DECAY_STEPS = 12000,    # Number of steps over which to linearly decay epsilon from EPS_START to EPS_END
    MODELS_DIR = "models",      # Where to save trained models

    #Oisin
)