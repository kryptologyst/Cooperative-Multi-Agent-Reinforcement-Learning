"""Tests for cooperative multi-agent reinforcement learning package."""

import pytest
import numpy as np
import torch
from unittest.mock import Mock, patch

from src.cooperative_marl.environments import CooperativeGridWorld, make_cooperative_gridworld
from src.cooperative_marl.algorithms import DQNAgent, PPOPolicy, QMIXAgent
from src.cooperative_marl.models import DQN, Actor, Critic, QMixer
from src.cooperative_marl.utils import set_seed, get_device, soft_update, hard_update


class TestEnvironment:
    """Test environment functionality."""
    
    def test_environment_creation(self):
        """Test environment creation."""
        env = CooperativeGridWorld(grid_size=5, num_agents=2)
        
        assert env.grid_size == 5
        assert env.num_agents == 2
        assert len(env.possible_agents) == 2
        assert "agent_0" in env.possible_agents
        assert "agent_1" in env.possible_agents
    
    def test_environment_reset(self):
        """Test environment reset."""
        env = CooperativeGridWorld(grid_size=5, num_agents=2)
        observations, infos = env.reset(seed=42)
        
        assert len(observations) == 2
        assert len(infos) == 2
        
        for agent_id in env.possible_agents:
            assert agent_id in observations
            assert agent_id in infos
            assert isinstance(observations[agent_id], np.ndarray)
            assert observations[agent_id].shape[0] > 0
    
    def test_environment_step(self):
        """Test environment step."""
        env = CooperativeGridWorld(grid_size=5, num_agents=2)
        observations, _ = env.reset(seed=42)
        
        actions = {agent_id: 0 for agent_id in env.possible_agents}
        next_observations, rewards, terminations, truncations, infos = env.step(actions)
        
        assert len(next_observations) == 2
        assert len(rewards) == 2
        assert len(terminations) == 2
        assert len(truncations) == 2
        assert len(infos) == 2
        
        for agent_id in env.possible_agents:
            assert agent_id in next_observations
            assert agent_id in rewards
            assert agent_id in terminations
            assert agent_id in truncations
            assert agent_id in infos
    
    def test_environment_factory(self):
        """Test environment factory function."""
        env = make_cooperative_gridworld(grid_size=6, num_agents=3)
        
        assert env.grid_size == 6
        assert env.num_agents == 3
        assert len(env.possible_agents) == 3


class TestModels:
    """Test neural network models."""
    
    def test_dqn_model(self):
        """Test DQN model."""
        model = DQN(input_size=10, output_size=5)
        
        # Test forward pass
        x = torch.randn(32, 10)
        output = model(x)
        
        assert output.shape == (32, 5)
        assert isinstance(output, torch.Tensor)
    
    def test_actor_model(self):
        """Test Actor model."""
        model = Actor(state_dim=10, action_dim=5)
        
        # Test forward pass
        state = torch.randn(32, 10)
        output = model(state)
        
        assert output.shape == (32, 5)
        assert isinstance(output, torch.Tensor)
        
        # Test action selection
        action, log_prob = model.get_action(state)
        
        assert action.shape == (32,)
        assert log_prob.shape == (32,)
        assert isinstance(action, torch.Tensor)
        assert isinstance(log_prob, torch.Tensor)
    
    def test_critic_model(self):
        """Test Critic model."""
        model = Critic(state_dim=10)
        
        # Test forward pass
        state = torch.randn(32, 10)
        output = model(state)
        
        assert output.shape == (32, 1)
        assert isinstance(output, torch.Tensor)
    
    def test_qmix_model(self):
        """Test QMixer model."""
        model = QMixer(state_dim=20, num_agents=2, hidden_dim=32)
        
        # Test forward pass
        q_values = torch.randn(32, 2)
        states = torch.randn(32, 20)
        output = model(q_values, states)
        
        assert output.shape == (32,)
        assert isinstance(output, torch.Tensor)


class TestAlgorithms:
    """Test MARL algorithms."""
    
    def test_dqn_agent(self):
        """Test DQN agent."""
        agent = DQNAgent(
            agent_id="test_agent",
            state_dim=10,
            action_dim=5,
            device=torch.device("cpu"),
        )
        
        assert agent.agent_id == "test_agent"
        assert agent.state_dim == 10
        assert agent.action_dim == 5
        
        # Test action selection
        state = np.random.randn(10)
        action = agent.select_action(state)
        
        assert isinstance(action, int)
        assert 0 <= action < 5
        
        # Test transition storage
        agent.store_transition(state, action, 1.0, state, False)
        assert len(agent.replay_buffer) == 1
        
        # Test update (with insufficient data)
        metrics = agent.update()
        assert isinstance(metrics, dict)
        assert "loss" in metrics
        assert "epsilon" in metrics
    
    def test_ppo_policy(self):
        """Test PPO policy."""
        policy = PPOPolicy(
            state_dim=10,
            action_dim=5,
            device=torch.device("cpu"),
        )
        
        # Test action selection
        state = np.random.randn(10)
        action, log_prob, value = policy.get_action(state)
        
        assert isinstance(action, int)
        assert isinstance(log_prob, float)
        assert isinstance(value, float)
        assert 0 <= action < 5
    
    def test_qmix_agent(self):
        """Test QMIX agent."""
        agent = QMIXAgent(
            agent_id="test_agent",
            state_dim=10,
            action_dim=5,
            global_state_dim=20,
            device=torch.device("cpu"),
        )
        
        assert agent.agent_id == "test_agent"
        assert agent.state_dim == 10
        assert agent.action_dim == 5
        assert agent.global_state_dim == 20
        
        # Test action selection
        state = np.random.randn(10)
        action = agent.select_action(state)
        
        assert isinstance(action, int)
        assert 0 <= action < 5


class TestUtils:
    """Test utility functions."""
    
    def test_set_seed(self):
        """Test seed setting."""
        set_seed(42)
        
        # Test that seeds are set
        assert np.random.get_state()[1][0] == 42
        assert torch.initial_seed() == 42
    
    def test_get_device(self):
        """Test device detection."""
        device = get_device()
        
        assert isinstance(device, torch.device)
        assert device.type in ["cpu", "cuda", "mps"]
    
    def test_soft_update(self):
        """Test soft update."""
        target = torch.nn.Linear(10, 5)
        source = torch.nn.Linear(10, 5)
        
        # Set different parameters
        with torch.no_grad():
            target.weight.fill_(0.0)
            source.weight.fill_(1.0)
        
        soft_update(target, source, tau=0.5)
        
        # Check that parameters are updated
        assert torch.allclose(target.weight, torch.full_like(target.weight, 0.5))
    
    def test_hard_update(self):
        """Test hard update."""
        target = torch.nn.Linear(10, 5)
        source = torch.nn.Linear(10, 5)
        
        # Set different parameters
        with torch.no_grad():
            target.weight.fill_(0.0)
            source.weight.fill_(1.0)
        
        hard_update(target, source)
        
        # Check that parameters are copied
        assert torch.allclose(target.weight, source.weight)


class TestIntegration:
    """Test integration between components."""
    
    def test_environment_agent_integration(self):
        """Test environment and agent integration."""
        env = CooperativeGridWorld(grid_size=5, num_agents=2)
        agents = [
            DQNAgent("agent_0", state_dim=env.observation_spaces["agent_0"].shape[0], 
                    action_dim=env.action_spaces["agent_0"].n, device=torch.device("cpu")),
            DQNAgent("agent_1", state_dim=env.observation_spaces["agent_1"].shape[0], 
                    action_dim=env.action_spaces["agent_1"].n, device=torch.device("cpu")),
        ]
        
        # Run one episode
        observations, _ = env.reset(seed=42)
        done = False
        step_count = 0
        
        while not done and step_count < 10:
            actions = {}
            for agent in agents:
                if agent.agent_id in observations:
                    action = agent.select_action(observations[agent.agent_id])
                    actions[agent.agent_id] = action
            
            next_observations, rewards, terminations, truncations, _ = env.step(actions)
            
            # Store transitions
            for agent in agents:
                if agent.agent_id in observations:
                    agent.store_transition(
                        observations[agent.agent_id],
                        actions[agent.agent_id],
                        rewards[agent.agent_id],
                        next_observations[agent.agent_id],
                        terminations[agent.agent_id] or truncations[agent.agent_id],
                    )
            
            observations = next_observations
            done = any(terminations.values()) or any(truncations.values())
            step_count += 1
        
        # Check that transitions were stored
        for agent in agents:
            assert len(agent.replay_buffer) > 0


if __name__ == "__main__":
    pytest.main([__file__])
