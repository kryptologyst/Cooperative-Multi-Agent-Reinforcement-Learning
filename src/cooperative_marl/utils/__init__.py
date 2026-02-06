"""Utility functions for cooperative multi-agent reinforcement learning."""

import random
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from omegaconf import DictConfig


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Get the best available device (CUDA, MPS, or CPU).
    
    Returns:
        PyTorch device.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


def soft_update(target: torch.nn.Module, source: torch.nn.Module, tau: float) -> None:
    """Soft update of target network parameters.
    
    Args:
        target: Target network.
        source: Source network.
        tau: Soft update coefficient.
    """
    for target_param, source_param in zip(target.parameters(), source.parameters()):
        target_param.data.copy_(
            tau * source_param.data + (1.0 - tau) * target_param.data
        )


def hard_update(target: torch.nn.Module, source: torch.nn.Module) -> None:
    """Hard update of target network parameters.
    
    Args:
        target: Target network.
        source: Source network.
    """
    target.load_state_dict(source.state_dict())


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    next_values: np.ndarray,
    dones: np.ndarray,
    gamma: float,
    lam: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Generalized Advantage Estimation (GAE).
    
    Args:
        rewards: Array of rewards.
        values: Array of value estimates.
        next_values: Array of next state value estimates.
        dones: Array of done flags.
        gamma: Discount factor.
        lam: GAE lambda parameter.
        
    Returns:
        Tuple of (advantages, returns).
    """
    advantages = np.zeros_like(rewards)
    last_advantage = 0
    
    for t in reversed(range(len(rewards))):
        if t == len(rewards) - 1:
            next_value = next_values[t] if not dones[t] else 0
        else:
            next_value = values[t + 1]
        
        delta = rewards[t] + gamma * next_value * (1 - dones[t]) - values[t]
        advantages[t] = last_advantage = delta + gamma * lam * (1 - dones[t]) * last_advantage
    
    returns = advantages + values
    return advantages, returns


def normalize_advantages(advantages: np.ndarray, epsilon: float = 1e-8) -> np.ndarray:
    """Normalize advantages to have zero mean and unit variance.
    
    Args:
        advantages: Array of advantages.
        epsilon: Small constant for numerical stability.
        
    Returns:
        Normalized advantages.
    """
    return (advantages - advantages.mean()) / (advantages.std() + epsilon)


def create_agent_config(
    algorithm: str,
    env_name: str,
    num_agents: int,
    **kwargs: Any,
) -> DictConfig:
    """Create a configuration dictionary for training.
    
    Args:
        algorithm: Name of the algorithm to use.
        env_name: Name of the environment.
        num_agents: Number of agents.
        **kwargs: Additional configuration parameters.
        
    Returns:
        Configuration dictionary.
    """
    config = {
        "algorithm": algorithm,
        "env_name": env_name,
        "num_agents": num_agents,
        "seed": 42,
        "device": "auto",
        "total_timesteps": 1000000,
        "eval_freq": 10000,
        "eval_episodes": 10,
        "save_freq": 50000,
        "log_freq": 1000,
        "wandb_project": "cooperative-marl",
        "wandb_entity": None,
        "tensorboard_log": "./logs",
        "checkpoint_dir": "./checkpoints",
        **kwargs,
    }
    
    return DictConfig(config)


def calculate_nash_conv(
    payoffs: np.ndarray,
    policy: np.ndarray,
) -> float:
    """Calculate NashConv for multi-agent evaluation.
    
    Args:
        payoffs: Payoff matrix.
        policy: Policy matrix.
        
    Returns:
        NashConv value.
    """
    # Simplified NashConv calculation
    # In practice, this would involve solving for Nash equilibrium
    best_response_value = np.max(payoffs, axis=1)
    current_value = np.sum(payoffs * policy, axis=1)
    nash_conv = np.sum(best_response_value - current_value)
    return nash_conv


def calculate_social_welfare(rewards: List[float]) -> float:
    """Calculate social welfare (sum of all agent rewards).
    
    Args:
        rewards: List of rewards for each agent.
        
    Returns:
        Social welfare value.
    """
    return sum(rewards)


def calculate_inequity(rewards: List[float]) -> float:
    """Calculate inequity (standard deviation of rewards).
    
    Args:
        rewards: List of rewards for each agent.
        
    Returns:
        Inequity value.
    """
    return np.std(rewards) if len(rewards) > 1 else 0.0
