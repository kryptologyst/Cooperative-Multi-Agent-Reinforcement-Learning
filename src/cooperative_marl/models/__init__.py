"""Neural network models for cooperative multi-agent reinforcement learning."""

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DQN(nn.Module):
    """Deep Q-Network for single-agent DQN.
    
    Args:
        input_size: Size of input state.
        output_size: Size of action space.
        hidden_sizes: List of hidden layer sizes.
    """
    
    def __init__(
        self,
        input_size: int,
        output_size: int,
        hidden_sizes: List[int] = [64, 64],
    ) -> None:
        super().__init__()
        
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.ReLU(),
            ])
            prev_size = hidden_size
        
        layers.append(nn.Linear(prev_size, output_size))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network.
        
        Args:
            x: Input state tensor.
            
        Returns:
            Q-values for each action.
        """
        return self.network(x)


class Actor(nn.Module):
    """Actor network for policy gradient methods.
    
    Args:
        state_dim: Dimension of state space.
        action_dim: Dimension of action space.
        hidden_sizes: List of hidden layer sizes.
        activation: Activation function.
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_sizes: List[int] = [64, 64],
        activation: str = "relu",
    ) -> None:
        super().__init__()
        
        self.action_dim = action_dim
        
        layers = []
        prev_size = state_dim
        
        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                self._get_activation(activation),
            ])
            prev_size = hidden_size
        
        layers.append(nn.Linear(prev_size, action_dim))
        
        self.network = nn.Sequential(*layers)
    
    def _get_activation(self, activation: str) -> nn.Module:
        """Get activation function.
        
        Args:
            activation: Name of activation function.
            
        Returns:
            Activation module.
        """
        activations = {
            "relu": nn.ReLU(),
            "tanh": nn.Tanh(),
            "sigmoid": nn.Sigmoid(),
        }
        return activations.get(activation, nn.ReLU())
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network.
        
        Args:
            state: Input state tensor.
            
        Returns:
            Action logits.
        """
        return self.network(state)
    
    def get_action(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get action and log probability.
        
        Args:
            state: Input state tensor.
            
        Returns:
            Tuple of (action, log_prob).
        """
        logits = self.forward(state)
        probs = F.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob


class Critic(nn.Module):
    """Critic network for value estimation.
    
    Args:
        state_dim: Dimension of state space.
        hidden_sizes: List of hidden layer sizes.
        activation: Activation function.
    """
    
    def __init__(
        self,
        state_dim: int,
        hidden_sizes: List[int] = [64, 64],
        activation: str = "relu",
    ) -> None:
        super().__init__()
        
        layers = []
        prev_size = state_dim
        
        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                self._get_activation(activation),
            ])
            prev_size = hidden_size
        
        layers.append(nn.Linear(prev_size, 1))
        
        self.network = nn.Sequential(*layers)
    
    def _get_activation(self, activation: str) -> nn.Module:
        """Get activation function.
        
        Args:
            activation: Name of activation function.
            
        Returns:
            Activation module.
        """
        activations = {
            "relu": nn.ReLU(),
            "tanh": nn.Tanh(),
            "sigmoid": nn.Sigmoid(),
        }
        return activations.get(activation, nn.ReLU())
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network.
        
        Args:
            state: Input state tensor.
            
        Returns:
            State value.
        """
        return self.network(state)


class QMixer(nn.Module):
    """QMix mixing network for value decomposition.
    
    Args:
        state_dim: Dimension of global state.
        num_agents: Number of agents.
        hidden_dim: Hidden dimension size.
    """
    
    def __init__(
        self,
        state_dim: int,
        num_agents: int,
        hidden_dim: int = 32,
    ) -> None:
        super().__init__()
        
        self.num_agents = num_agents
        self.hidden_dim = hidden_dim
        
        # Hypernetworks for generating mixing weights
        self.hyper_w1 = nn.Linear(state_dim, num_agents * hidden_dim)
        self.hyper_w2 = nn.Linear(state_dim, hidden_dim)
        
        # Bias networks
        self.hyper_b1 = nn.Linear(state_dim, hidden_dim)
        self.hyper_b2 = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
    
    def forward(
        self,
        q_values: torch.Tensor,
        states: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass through the mixing network.
        
        Args:
            q_values: Individual Q-values from agents.
            states: Global states.
            
        Returns:
            Mixed Q-values.
        """
        batch_size = q_values.size(0)
        
        # Generate weights and biases
        w1 = torch.abs(self.hyper_w1(states))
        w1 = w1.view(batch_size, self.num_agents, self.hidden_dim)
        
        w2 = torch.abs(self.hyper_w2(states))
        w2 = w2.view(batch_size, self.hidden_dim, 1)
        
        b1 = self.hyper_b1(states)
        b1 = b1.view(batch_size, 1, self.hidden_dim)
        
        b2 = self.hyper_b2(states)
        b2 = b2.view(batch_size, 1, 1)
        
        # First layer
        hidden = F.elu(torch.bmm(q_values.unsqueeze(1), w1) + b1)
        
        # Second layer
        q_total = torch.bmm(hidden, w2) + b2
        
        return q_total.squeeze()


class AttentionLayer(nn.Module):
    """Multi-head attention layer for agent communication.
    
    Args:
        input_dim: Input dimension.
        num_heads: Number of attention heads.
        hidden_dim: Hidden dimension.
    """
    
    def __init__(
        self,
        input_dim: int,
        num_heads: int = 4,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        
        self.num_heads = num_heads
        self.hidden_dim = hidden_dim
        self.head_dim = hidden_dim // num_heads
        
        self.query = nn.Linear(input_dim, hidden_dim)
        self.key = nn.Linear(input_dim, hidden_dim)
        self.value = nn.Linear(input_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, input_dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through attention layer.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_dim).
            
        Returns:
            Output tensor of shape (batch_size, seq_len, input_dim).
        """
        batch_size, seq_len, input_dim = x.size()
        
        # Linear projections
        Q = self.query(x).view(batch_size, seq_len, self.num_heads, self.head_dim)
        K = self.key(x).view(batch_size, seq_len, self.num_heads, self.head_dim)
        V = self.value(x).view(batch_size, seq_len, self.num_heads, self.head_dim)
        
        # Transpose for attention computation
        Q = Q.transpose(1, 2)  # (batch_size, num_heads, seq_len, head_dim)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attention_weights = F.softmax(scores, dim=-1)
        
        # Apply attention to values
        attended = torch.matmul(attention_weights, V)
        
        # Concatenate heads
        attended = attended.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.hidden_dim
        )
        
        # Output projection
        output = self.out(attended)
        
        return output
