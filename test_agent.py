"""Unit tests for QNetwork and DQNAgent.

Run with:  python -m unittest test_agent -v
"""
import unittest

import torch

from agent import DQNAgent
from model import QNetwork

OBS_DIM = 6    # Acrobot: cos/sin of both joint angles + 2 angular velocities
N_ACTIONS = 3  # torque -1, 0, +1


def set_q_values(net, q):
    """Make the network output the same Q-values `q` for every input.

    All weights and biases are zeroed except fc3.bias, so hidden activations
    are 0 and the output is exactly fc3.bias.
    """
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
        net.fc3.bias.copy_(torch.tensor(q, dtype=torch.float32))


class TestQNetwork(unittest.TestCase):
    def test_output_shape(self):
        net = QNetwork(OBS_DIM, N_ACTIONS)
        out = net(torch.randn(32, OBS_DIM))
        self.assertEqual(out.shape, (32, N_ACTIONS))

    def test_gradients_flow(self):
        net = QNetwork(OBS_DIM, N_ACTIONS)
        net(torch.randn(4, OBS_DIM)).sum().backward()
        for name, p in net.named_parameters():
            self.assertIsNotNone(p.grad, f"no gradient for {name}")


class TestAgentSetup(unittest.TestCase):
    def setUp(self):
        self.agent = DQNAgent(OBS_DIM, N_ACTIONS)

    def test_target_starts_as_copy_of_local(self):
        for p_local, p_target in zip(self.agent.qnetwork_local.parameters(),
                                     self.agent.qnetwork_target.parameters()):
            self.assertTrue(torch.equal(p_local, p_target))

    def test_target_is_separate_object(self):
        # Changing the online net must not change the target net
        with torch.no_grad():
            self.agent.qnetwork_local.fc1.weight.add_(1.0)
        self.assertFalse(torch.equal(self.agent.qnetwork_local.fc1.weight,
                                     self.agent.qnetwork_target.fc1.weight))

    def test_target_is_frozen(self):
        for p in self.agent.qnetwork_target.parameters():
            self.assertFalse(p.requires_grad)

    def test_optimizer_only_updates_local(self):
        opt_params = {id(p) for g in self.agent.optimizer.param_groups for p in g["params"]}
        local_params = {id(p) for p in self.agent.qnetwork_local.parameters()}
        self.assertEqual(opt_params, local_params)


class TestAct(unittest.TestCase):
    def setUp(self):
        self.agent = DQNAgent(OBS_DIM, N_ACTIONS)
        self.state = [0.1] * OBS_DIM  # plain list, like a gym observation

    def test_greedy_picks_argmax(self):
        set_q_values(self.agent.qnetwork_local, [0.0, 0.0, 7.0])
        for _ in range(20):
            self.assertEqual(self.agent.act(self.state, eps=0.0), 2)

    def test_returns_python_int(self):
        self.assertIsInstance(self.agent.act(self.state, eps=0.0), int)

    def test_full_exploration_covers_all_actions(self):
        set_q_values(self.agent.qnetwork_local, [0.0, 0.0, 7.0])
        actions = {self.agent.act(self.state, eps=1.0) for _ in range(300)}
        self.assertEqual(actions, set(range(N_ACTIONS)))


@unittest.skipUnless(hasattr(DQNAgent, "compute_targets"),
                     "DQNAgent.compute_targets not implemented yet")
class TestBellmanTargets(unittest.TestCase):
    """Expected signature: compute_targets(rewards, next_states, dones) -> tensor (batch,)"""

    rewards = torch.tensor([-1.0, -1.0])
    dones = torch.tensor([0.0, 1.0])           # second transition is terminal
    next_states = torch.randn(2, OBS_DIM)      # irrelevant: outputs are constant

    def make_agent(self, double):
        agent = DQNAgent(OBS_DIM, N_ACTIONS, double=double)
        agent.gamma = 0.99
        # The two nets deliberately disagree on the best action
        set_q_values(agent.qnetwork_target, [1.0, 5.0, 2.0])  # target prefers action 1
        set_q_values(agent.qnetwork_local, [9.0, 0.0, 0.0])   # online prefers action 0
        return agent

    def test_dqn_target(self):
        t = self.make_agent(double=False).compute_targets(
            self.rewards, self.next_states, self.dones)
        # -1 + 0.99 * max(1, 5, 2) = 3.95 ; terminal -> just r = -1
        torch.testing.assert_close(t, torch.tensor([3.95, -1.0]))

    def test_double_dqn_target(self):
        t = self.make_agent(double=True).compute_targets(
            self.rewards, self.next_states, self.dones)
        # online picks action 0, target scores it 1.0 -> -1 + 0.99 * 1 = -0.01
        torch.testing.assert_close(t, torch.tensor([-0.01, -1.0]))

    def test_targets_have_no_grad(self):
        t = self.make_agent(double=False).compute_targets(
            self.rewards, self.next_states, self.dones)
        self.assertFalse(t.requires_grad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
