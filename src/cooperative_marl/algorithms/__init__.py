"""Cooperative multi-agent reinforcement learning algorithms."""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random

from ..models import DQN, Actor, Critic, QMixer
from ..utils import soft_update, hard_update, get_device


class BaseAgent(ABC):
    """Base class for all agents."""
    
    def __init__(self, agent_id: str, device: torch.device):
        """Initialize base agent.
        
        Args:
            agent_id: Unique identifier for the agent.
            device: PyTorch device.
        """
        self.agent_id = agent_id
        self.device = device
    
    @abstractmethod
    def select_action(self, state: np.ndarray) -> int:
        """Select action given state.
        
        Args:
            state: Current state.
            
        Returns:
            Selected action.
        """
        pass
    
    @abstractmethod
    def update(self, batch: Dict[str, Any]) -> Dict[str, float]:
        """Update agent parameters.
        
        Args:
            batch: Training batch.
            
        Returns:
            Dictionary of training metrics.
        """
        pass


class DQNAgent(BaseAgent):
    """Deep Q-Network agent for cooperative MARL."""
    
    def __init__(
        self,
        agent_id: str,
        state_dim: int,
        action_dim: int,
        learning_rate: float = 1e-3,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_decay: float = 0.995,
        epsilon_min: float = 0.01,
        target_update_freq: int = 100,
        device: Optional[torch.device] = None,
    ):
        """Initialize DQN agent.
        
        Args:
            agent_id: Unique identifier for the agent.
            state_dim: Dimension of state space.
            action_dim: Dimension of action space.
            learning_rate: Learning rate.
            gamma: Discount factor.
            epsilon: Initial exploration rate.
            epsilon_decay: Epsilon decay rate.
            epsilon_min: Minimum epsilon value.
            target_update_freq: Target network update frequency.
            device: PyTorch device.
        """
        super().__init__(agent_id, device or get_device())
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.target_update_freq = target_update_freq
        
        # Networks
        self.q_network = DQN(state_dim, action_dim).to(self.device)
        self.target_network = DQN(state_dim, action_dim).to(self.device)
        hard_update(self.target_network, self.q_network)
        
        # Optimizer
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
        
        # Replay buffer
        self.replay_buffer = deque(maxlen=10000)
        
        # Training step counter
        self.step_count = 0
    
    def select_action(self, state: np.ndarray) -> int:
        """Select action using epsilon-greedy policy.
        
        Args:
            state: Current state.
            
        Returns:
            Selected action.
        """
        if random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.q_network(state_tensor)
            return q_values.argmax().item()
    
    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Store transition in replay buffer.
        
        Args:
            state: Current state.
            action: Action taken.
            reward: Reward received.
            next_state: Next state.
            done: Whether episode is done.
        """
        self.replay_buffer.append((state, action, reward, next_state, done))
    
    def update(self, batch_size: int = 32) -> Dict[str, float]:
        """Update agent parameters.
        
        Args:
            batch_size: Batch size for training.
            
        Returns:
            Dictionary of training metrics.
        """
        if len(self.replay_buffer) < batch_size:
            return {"loss": 0.0, "epsilon": self.epsilon}
        
        # Sample batch
        batch = random.sample(self.replay_buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        # Convert to tensors
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.BoolTensor(dones).to(self.device)
        
        # Compute Q-values
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        
        # Compute target Q-values
        with torch.no_grad():
            next_q_values = self.target_network(next_states).max(1)[0]
            target_q_values = rewards + (self.gamma * next_q_values * ~dones)
        
        # Compute loss
        loss = nn.MSELoss()(current_q_values.squeeze(), target_q_values)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Update target network
        self.step_count += 1
        if self.step_count % self.target_update_freq == 0:
            hard_update(self.target_network, self.q_network)
        
        # Decay epsilon
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        
        return {"loss": loss.item(), "epsilon": self.epsilon}


class PPOPolicy:
    """Proximal Policy Optimization policy for cooperative MARL."""
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_ratio: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        max_grad_norm: float = 0.5,
        device: Optional[torch.device] = None,
    ):
        """Initialize PPO policy.
        
        Args:
            state_dim: Dimension of state space.
            action_dim: Dimension of action space.
            learning_rate: Learning rate.
            gamma: Discount factor.
            gae_lambda: GAE lambda parameter.
            clip_ratio: PPO clip ratio.
            value_coef: Value function coefficient.
            entropy_coef: Entropy coefficient.
            max_grad_norm: Maximum gradient norm.
            device: PyTorch device.
        """
        self.device = device or get_device()
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_ratio = clip_ratio
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        
        # Networks
        self.actor = Actor(state_dim, action_dim).to(self.device)
        self.critic = Critic(state_dim).to(self.device)
        
        # Optimizer
        self.optimizer = optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()),
            lr=learning_rate,
        )
    
    def get_action(self, state: np.ndarray) -> Tuple[int, float, float]:
        """Get action, log probability, and value.
        
        Args:
            state: Current state.
            
        Returns:
            Tuple of (action, log_prob, value).
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            action, log_prob = self.actor.get_action(state_tensor)
            value = self.critic(state_tensor)
        
        return action.item(), log_prob.item(), value.item()
    
    def evaluate(self, states: torch.Tensor, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate states and actions.
        
        Args:
            states: Batch of states.
            actions: Batch of actions.
            
        Returns:
            Tuple of (log_probs, values, entropy).
        """
        states = states.to(self.device)
        actions = actions.to(self.device)
        
        # Get action probabilities
        logits = self.actor(states)
        probs = torch.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        values = self.critic(states).squeeze()
        
        return log_probs, values, entropy
    
    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Update policy parameters.
        
        Args:
            batch: Training batch.
            
        Returns:
            Dictionary of training metrics.
        """
        states = batch["states"].to(self.device)
        actions = batch["actions"].to(self.device)
        old_log_probs = batch["old_log_probs"].to(self.device)
        advantages = batch["advantages"].to(self.device)
        returns = batch["returns"].to(self.device)
        
        # Evaluate current policy
        log_probs, values, entropy = self.evaluate(states, actions)
        
        # Compute ratios
        ratios = torch.exp(log_probs - old_log_probs)
        
        # Compute clipped surrogate loss
        surr1 = ratios * advantages
        surr2 = torch.clamp(ratios, 1 - self.clip_ratio, 1 + self.clip_ratio) * advantages
        actor_loss = -torch.min(surr1, surr2).mean()
        
        # Compute value loss
        value_loss = nn.MSELoss()(values, returns)
        
        # Compute entropy loss
        entropy_loss = -entropy.mean()
        
        # Total loss
        total_loss = actor_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss
        
        # Optimize
        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.actor.parameters()) + list(self.critic.parameters()),
            self.max_grad_norm,
        )
        self.optimizer.step()
        
        return {
            "actor_loss": actor_loss.item(),
            "value_loss": value_loss.item(),
            "entropy_loss": entropy_loss.item(),
            "total_loss": total_loss.item(),
        }


class QMIXAgent(BaseAgent):
    """QMIX agent for cooperative MARL."""
    
    def __init__(
        self,
        agent_id: str,
        state_dim: int,
        action_dim: int,
        global_state_dim: int,
        learning_rate: float = 1e-3,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_decay: float = 0.995,
        epsilon_min: float = 0.01,
        target_update_freq: int = 100,
        device: Optional[torch.device] = None,
    ):
        """Initialize QMIX agent.
        
        Args:
            agent_id: Unique identifier for the agent.
            state_dim: Dimension of local state space.
            action_dim: Dimension of action space.
            global_state_dim: Dimension of global state space.
            learning_rate: Learning rate.
            gamma: Discount factor.
            epsilon: Initial exploration rate.
            epsilon_decay: Epsilon decay rate.
            epsilon_min: Minimum epsilon value.
            target_update_freq: Target network update frequency.
            device: PyTorch device.
        """
        super().__init__(agent_id, device or get_device())
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.global_state_dim = global_state_dim
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.target_update_freq = target_update_freq
        
        # Networks
        self.q_network = DQN(state_dim, action_dim).to(self.device)
        self.target_q_network = DQN(state_dim, action_dim).to(self.device)
        hard_update(self.target_q_network, self.q_network)
        
        # Optimizer
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
        
        # Replay buffer
        self.replay_buffer = deque(maxlen=10000)
        
        # Training step counter
        self.step_count = 0
    
    def select_action(self, state: np.ndarray) -> int:
        """Select action using epsilon-greedy policy.
        
        Args:
            state: Current state.
            
        Returns:
            Selected action.
        """
        if random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.q_network(state_tensor)
            return q_values.argmax().item()
    
    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Store transition in replay buffer.
        
        Args:
            state: Current state.
            action: Action taken.
            reward: Reward received.
            next_state: Next state.
            done: Whether episode is done.
        """
        self.replay_buffer.append((state, action, reward, next_state, done))
    
    def update(self, batch_size: int = 32) -> Dict[str, float]:
        """Update agent parameters.
        
        Args:
            batch_size: Batch size for training.
            
        Returns:
            Dictionary of training metrics.
        """
        if len(self.replay_buffer) < batch_size:
            return {"loss": 0.0, "epsilon": self.epsilon}
        
        # Sample batch
        batch = random.sample(self.replay_buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        # Convert to tensors
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.BoolTensor(dones).to(self.device)
        
        # Compute Q-values
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        
        # Compute target Q-values
        with torch.no_grad():
            next_q_values = self.target_q_network(next_states).max(1)[0]
            target_q_values = rewards + (self.gamma * next_q_values * ~dones)
        
        # Compute loss
        loss = nn.MSELoss()(current_q_values.squeeze(), target_q_values)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Update target network
        self.step_count += 1
        if self.step_count % self.target_update_freq == 0:
            hard_update(self.target_q_network, self.q_network)
        
        # Decay epsilon
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        
        return {"loss": loss.item(), "epsilon": self.epsilon}
