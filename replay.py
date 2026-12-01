import torch
import numpy as np


class ReplayBuffer:
    '''Fixed size buffer storing (s, a, r, s', terminated, truncated).'''
    def __init__(self, capacity, obs_dim):
        self.capacity = capacity
        self.states = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_states = np.zeros((capacity, obs_dim), dtype=np.float32)

        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.float32)
        self.truncated = np.zeros(capacity, dtype=np.float32)
        self.idx = 0
        self.size = 0


    def push(self, state, action, reward, next_state, terminated, truncated):
        '''Store 1 transition, overwriting the oldest if full.'''
        self.states[self.idx] = state
        self.actions[self.idx] = action
        self.rewards[self.idx] = reward
        self.next_states[self.idx] = next_state
        self.terminated[self.idx] = terminated
        self.truncated[self.idx] = truncated

        self.idx = (self.idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        '''Return a random batch of transitions as tensors.'''
        batch_idx = np.random.randint(0, self.size, size=batch_size)

        states = torch.as_tensor(self.states[batch_idx])
        actions = torch.as_tensor(self.actions[batch_idx])
        rewards = torch.as_tensor(self.rewards[batch_idx])
        next_states = torch.as_tensor(self.next_states[batch_idx])
        terminated = torch.as_tensor(self.terminated[batch_idx])

        return states, actions, rewards, next_states, terminated

    def __len__(self): # No. of transitions currently stored
        return self.size

if __name__ == "__main__":
    # Test: fill the buffer with random transitions and check it feeds DQNAgent.learn(). AI GENERATED TESTING CODE, NOT PART OF THE REPLAY BUFFER IMPLEMENTATION.
    from agent import DQNAgent
    from env_utils import make_env, set_global_seed

    set_global_seed(0)
    env = make_env(0)
    buf = ReplayBuffer(capacity=1000, obs_dim=6)

    s, _ = env.reset(seed=0)
    for _ in range(300):
        a = env.action_space.sample()
        s2, r, term, trunc, _ = env.step(a)
        buf.push(s, a, r, s2, term, trunc)
        s = s2 if not (term or trunc) else env.reset()[0]

    print("Stored:", len(buf))                    # expect 300
    batch = buf.sample(64)
    print([tuple(t.shape) for t in batch])        # expect (64,6), (64,), (64,), (64,6), (64,)

    agent = DQNAgent(6, 3)
    print(agent.learn(batch))                     # expect {'loss': ..., 'mean_q': ...}
