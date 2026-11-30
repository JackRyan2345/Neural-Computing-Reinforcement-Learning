import copy
import random

import torch
import torch.nn as nn

from config import C
from model import QNetwork

class DQNAgent:
    # input_dim is observation size, cos & sin + angular velocity
    # output_dim are the actions: left, nothing, right
    # Double is whether a double DQN is used or not
    def __init__(self, input_dim, output_dim, double = C.DOUBLE):
        self.n_actions = output_dim # needed for random actions
        self.gamma = C.GAMMA # discount factor: how much future reward counts
        self.tau = C.TAU # how fast the target network follows the online network
        self.double = double
        self.grad_clip = C.GRAD_CLIP # limit of gradient step, stops huge updates

        #Two Networks
        self.qnetwork_local = QNetwork(input_dim, output_dim) # online network: Gets trained
        self.qnetwork_target = copy.deepcopy(self.qnetwork_local) # target network: a copy only to compute training targets
        self.qnetwork_target.eval()
        for p in self.qnetwork_target.parameters():
            p.requires_grad_(False)

        self.optimizer = torch.optim.Adam(self.qnetwork_local.parameters(), lr=C.LR) # updates the online networks weights
        self.loss_fn = nn.SmoothL1Loss() # Huber loss, squared error for small, linear for large

    def act(self, state, eps = 0.0):
        # exploration, random action
        if random.random() < eps:
            return random.randrange(self.n_actions)
        # exploitation, pick action with highest estimated Q-Value
        state = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            action_values = self.qnetwork_local(state)
        return int(action_values.argmax(dim=1).item())
    
    def learn(self, experiences):
        states, actions, rewards, next_states, terminated = experiences

        q_expected = self.qnetwork_local(states).gather(1, actions.long().unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            if self.double:
                next_actions = self.qnetwork_local(next_states).argmax(dim=1, keepdim=True)
                next_q = self.qnetwork_target(next_states).gather(1, next_actions).squeeze(1)
            else:
                next_q = self.qnetwork_target(next_states).max(dim=1).values
            q_targets = rewards + self.gamma * (1.0 - terminated) * next_q

        loss = self.loss_fn(q_expected, q_targets)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.qnetwork_local.parameters(), self.grad_clip)
        self.optimizer.step()

        self.soft_update(self.qnetwork_local, self.qnetwork_target, self.tau)

        return {"loss": loss.item(), "mean_q": q_expected.mean().item()}

    def soft_update(self, local_model, target_model, tau):
        with torch.no_grad():
            for target_param, local_param in zip(target_model.parameters(), local_model.parameters()):
                target_param.mul_(1.0 - tau).add_(tau * local_param)

if __name__ == "__main__":
    agent = DQNAgent(6, 3)
    print(agent.qnetwork_local)                                   # should list fc1, fc2, fc3
    print(next(agent.qnetwork_target.parameters()).requires_grad)  # should print False
