#!/usr/bin/env python3
"""Main training script for cooperative multi-agent reinforcement learning.

This script provides a command-line interface for training cooperative MARL agents
using various algorithms and environments.

WARNING: This software is for research and educational purposes only.
It is NOT intended for production control of real-world systems.
"""

import hydra
from omegaconf import DictConfig, OmegaConf
import torch
import numpy as np
from typing import List, Dict, Any

from src.cooperative_marl.environments import CooperativeGridWorld
from src.cooperative_marl.algorithms import DQNAgent, PPOPolicy, QMIXAgent
from src.cooperative_marl.training import MARLTrainer
from src.cooperative_marl.evaluation import MARLEvaluator
from src.cooperative_marl.utils import set_seed, get_device, create_agent_config


@hydra.main(version_base=None, config_path="../configs", config_name="main")
def main(cfg: DictConfig) -> None:
    """Main training function.
    
    Args:
        cfg: Hydra configuration object.
    """
    print("Cooperative Multi-Agent Reinforcement Learning")
    print("=" * 50)
    print(f"Experiment: {cfg.experiment_name}")
    print(f"Algorithm: {cfg.algorithm}")
    print(f"Environment: {cfg.environment}")
    print(f"Seed: {cfg.seed}")
    print("=" * 50)
    
    # Print safety disclaimer
    print("\n" + cfg.safety.disclaimer + "\n")
    
    # Set seed for reproducibility
    set_seed(cfg.seed)
    
    # Get device
    device = get_device()
    print(f"Using device: {device}")
    
    # Create environment
    env = hydra.utils.instantiate(cfg.environment)
    print(f"Environment created: {env.__class__.__name__}")
    print(f"Number of agents: {env.num_agents}")
    print(f"Grid size: {env.grid_size}")
    
    # Create agents
    agents = create_agents(env, cfg, device)
    print(f"Created {len(agents)} agents")
    
    # Create trainer
    trainer = MARLTrainer(
        env=env,
        agents=agents,
        config=OmegaConf.to_container(cfg, resolve=True),
        log_dir=f"./logs/{cfg.experiment_name}",
        checkpoint_dir=f"./checkpoints/{cfg.experiment_name}",
        use_wandb=cfg.wandb.project is not None,
        use_tensorboard=cfg.tensorboard.enabled,
    )
    
    # Train agents
    print("\nStarting training...")
    training_metrics = trainer.train()
    print("Training completed!")
    
    # Evaluate agents
    print("\nEvaluating trained agents...")
    evaluator = MARLEvaluator(
        env=env,
        agents=agents,
        results_dir=f"./results/{cfg.experiment_name}",
    )
    
    eval_results = evaluator.evaluate(
        num_episodes=100,
        render=False,
        save_trajectories=True,
    )
    
    # Print evaluation results
    print_evaluation_results(eval_results)
    
    # Plot results
    evaluator.plot_results(eval_results)
    
    print(f"\nResults saved to ./results/{cfg.experiment_name}")


def create_agents(
    env: CooperativeGridWorld,
    cfg: DictConfig,
    device: torch.device,
) -> List[Any]:
    """Create agents based on configuration.
    
    Args:
        env: Environment instance.
        cfg: Configuration object.
        device: PyTorch device.
        
    Returns:
        List of agents.
    """
    agents = []
    
    # Get agent configuration
    agent_cfg = cfg.algorithm
    
    # Get state and action dimensions
    obs_space = env.observation_spaces[env.possible_agents[0]]
    action_space = env.action_spaces[env.possible_agents[0]]
    
    state_dim = obs_space.shape[0]
    action_dim = action_space.n
    
    # Create agents based on algorithm
    if cfg.algorithm == "dqn":
        for i, agent_id in enumerate(env.possible_agents):
            agent = DQNAgent(
                agent_id=agent_id,
                state_dim=state_dim,
                action_dim=action_dim,
                learning_rate=agent_cfg.learning_rate,
                gamma=agent_cfg.gamma,
                epsilon=agent_cfg.epsilon,
                epsilon_decay=agent_cfg.epsilon_decay,
                epsilon_min=agent_cfg.epsilon_min,
                target_update_freq=agent_cfg.target_update_freq,
                device=device,
            )
            agents.append(agent)
    
    elif cfg.algorithm == "ppo":
        for i, agent_id in enumerate(env.possible_agents):
            agent = PPOPolicy(
                state_dim=state_dim,
                action_dim=action_dim,
                learning_rate=agent_cfg.learning_rate,
                gamma=agent_cfg.gamma,
                gae_lambda=agent_cfg.gae_lambda,
                clip_ratio=agent_cfg.clip_ratio,
                value_coef=agent_cfg.value_coef,
                entropy_coef=agent_cfg.entropy_coef,
                max_grad_norm=agent_cfg.max_grad_norm,
                device=device,
            )
            agents.append(agent)
    
    elif cfg.algorithm == "qmix":
        # For QMIX, we need global state dimension
        global_state_dim = state_dim * env.num_agents  # Simplified
        
        for i, agent_id in enumerate(env.possible_agents):
            agent = QMIXAgent(
                agent_id=agent_id,
                state_dim=state_dim,
                action_dim=action_dim,
                global_state_dim=global_state_dim,
                learning_rate=agent_cfg.learning_rate,
                gamma=agent_cfg.gamma,
                epsilon=agent_cfg.epsilon,
                epsilon_decay=agent_cfg.epsilon_decay,
                epsilon_min=agent_cfg.epsilon_min,
                target_update_freq=agent_cfg.target_update_freq,
                device=device,
            )
            agents.append(agent)
    
    else:
        raise ValueError(f"Unknown algorithm: {cfg.algorithm}")
    
    return agents


def print_evaluation_results(results: Dict[str, Any]) -> None:
    """Print evaluation results in a formatted way.
    
    Args:
        results: Evaluation results dictionary.
    """
    print("\nEvaluation Results")
    print("=" * 30)
    
    # Individual agent performance
    print("\nIndividual Agent Performance:")
    for key, value in results.items():
        if key.endswith("_mean_reward"):
            agent_id = key.replace("_mean_reward", "")
            std_key = f"{agent_id}_std_reward"
            std_value = results.get(std_key, 0.0)
            print(f"  {agent_id}: {value:.3f} ± {std_value:.3f}")
    
    # Episode statistics
    print(f"\nEpisode Statistics:")
    print(f"  Mean Length: {results['mean_episode_length']:.1f} ± {results['std_episode_length']:.1f}")
    print(f"  Success Rate: {results['success_rate']:.3f}")
    
    # Cooperation metrics
    print(f"\nCooperation Metrics:")
    print(f"  Social Welfare: {results['social_welfare_mean']:.3f} ± {results['social_welfare_std']:.3f}")
    print(f"  Inequity: {results['inequity_mean']:.3f} ± {results['inequity_std']:.3f}")
    print(f"  Efficiency: {results['efficiency']:.3f}")


if __name__ == "__main__":
    main()
