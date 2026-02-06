"""Training utilities for cooperative multi-agent reinforcement learning."""

import os
import time
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import torch
from collections import defaultdict
import wandb
from tensorboard import SummaryWriter

from ..algorithms import BaseAgent, DQNAgent, PPOPolicy, QMIXAgent
from ..environments import CooperativeGridWorld
from ..utils import set_seed, get_device, compute_gae, normalize_advantages


class MARLTrainer:
    """Trainer for cooperative multi-agent reinforcement learning."""
    
    def __init__(
        self,
        env: CooperativeGridWorld,
        agents: List[BaseAgent],
        config: Dict[str, Any],
        log_dir: str = "./logs",
        checkpoint_dir: str = "./checkpoints",
        use_wandb: bool = False,
        use_tensorboard: bool = True,
    ):
        """Initialize MARL trainer.
        
        Args:
            env: Multi-agent environment.
            agents: List of agents.
            config: Training configuration.
            log_dir: Directory for logs.
            checkpoint_dir: Directory for checkpoints.
            use_wandb: Whether to use Weights & Biases logging.
            use_tensorboard: Whether to use TensorBoard logging.
        """
        self.env = env
        self.agents = agents
        self.config = config
        self.log_dir = log_dir
        self.checkpoint_dir = checkpoint_dir
        self.use_wandb = use_wandb
        self.use_tensorboard = use_tensorboard
        
        # Create directories
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Initialize logging
        if use_wandb:
            wandb.init(
                project=config.get("wandb_project", "cooperative-marl"),
                entity=config.get("wandb_entity"),
                config=config,
                name=f"marl_{int(time.time())}",
            )
        
        if use_tensorboard:
            self.writer = SummaryWriter(log_dir)
        
        # Training metrics
        self.episode_rewards = defaultdict(list)
        self.episode_lengths = []
        self.training_metrics = defaultdict(list)
        
        # Set seed
        if "seed" in config:
            set_seed(config["seed"])
    
    def train(self) -> Dict[str, List[float]]:
        """Train the agents.
        
        Returns:
            Dictionary of training metrics.
        """
        total_timesteps = self.config.get("total_timesteps", 1000000)
        eval_freq = self.config.get("eval_freq", 10000)
        eval_episodes = self.config.get("eval_episodes", 10)
        save_freq = self.config.get("save_freq", 50000)
        log_freq = self.config.get("log_freq", 1000)
        
        timestep = 0
        episode = 0
        
        while timestep < total_timesteps:
            episode_metrics = self._train_episode()
            episode += 1
            
            # Update metrics
            for agent_id, reward in episode_metrics["rewards"].items():
                self.episode_rewards[agent_id].append(reward)
            self.episode_lengths.append(episode_metrics["length"])
            timestep += episode_metrics["length"]
            
            # Logging
            if episode % log_freq == 0:
                self._log_metrics(episode, timestep)
            
            # Evaluation
            if timestep % eval_freq == 0:
                eval_metrics = self._evaluate(eval_episodes)
                self._log_eval_metrics(eval_metrics, timestep)
            
            # Checkpointing
            if timestep % save_freq == 0:
                self._save_checkpoint(timestep)
        
        # Final evaluation
        final_eval_metrics = self._evaluate(eval_episodes)
        self._log_eval_metrics(final_eval_metrics, timestep, prefix="final")
        
        # Close logging
        if self.use_tensorboard:
            self.writer.close()
        
        return self.training_metrics
    
    def _train_episode(self) -> Dict[str, Any]:
        """Train for one episode.
        
        Returns:
            Episode metrics.
        """
        observations, _ = self.env.reset()
        done = False
        episode_length = 0
        episode_rewards = {agent.agent_id: 0.0 for agent in self.agents}
        
        while not done:
            # Select actions
            actions = {}
            for agent in self.agents:
                if agent.agent_id in observations:
                    action = agent.select_action(observations[agent.agent_id])
                    actions[agent.agent_id] = action
            
            # Step environment
            next_observations, rewards, terminations, truncations, _ = self.env.step(actions)
            
            # Store transitions and update agents
            for agent in self.agents:
                if agent.agent_id in observations:
                    if hasattr(agent, 'store_transition'):
                        agent.store_transition(
                            observations[agent.agent_id],
                            actions[agent.agent_id],
                            rewards[agent.agent_id],
                            next_observations[agent.agent_id],
                            terminations[agent.agent_id] or truncations[agent.agent_id],
                        )
                    
                    # Update agent
                    if hasattr(agent, 'update'):
                        metrics = agent.update()
                        for key, value in metrics.items():
                            self.training_metrics[f"{agent.agent_id}_{key}"].append(value)
            
            # Update episode metrics
            for agent_id, reward in rewards.items():
                episode_rewards[agent_id] += reward
            
            episode_length += 1
            observations = next_observations
            
            # Check termination
            done = any(terminations.values()) or any(truncations.values())
        
        return {
            "rewards": episode_rewards,
            "length": episode_length,
        }
    
    def _evaluate(self, num_episodes: int) -> Dict[str, float]:
        """Evaluate the agents.
        
        Args:
            num_episodes: Number of episodes to evaluate.
            
        Returns:
            Evaluation metrics.
        """
        episode_rewards = {agent.agent_id: [] for agent in self.agents}
        episode_lengths = []
        
        for _ in range(num_episodes):
            observations, _ = self.env.reset()
            done = False
            episode_length = 0
            episode_reward = {agent.agent_id: 0.0 for agent in self.agents}
            
            while not done:
                # Select actions (no exploration)
                actions = {}
                for agent in self.agents:
                    if agent.agent_id in observations:
                        # Temporarily set epsilon to 0 for evaluation
                        old_epsilon = getattr(agent, 'epsilon', 0.0)
                        agent.epsilon = 0.0
                        action = agent.select_action(observations[agent.agent_id])
                        agent.epsilon = old_epsilon
                        actions[agent.agent_id] = action
                
                # Step environment
                next_observations, rewards, terminations, truncations, _ = self.env.step(actions)
                
                # Update episode metrics
                for agent_id, reward in rewards.items():
                    episode_reward[agent_id] += reward
                
                episode_length += 1
                observations = next_observations
                
                # Check termination
                done = any(terminations.values()) or any(truncations.values())
            
            # Store episode results
            for agent_id, reward in episode_reward.items():
                episode_rewards[agent_id].append(reward)
            episode_lengths.append(episode_length)
        
        # Compute evaluation metrics
        eval_metrics = {}
        for agent_id, rewards in episode_rewards.items():
            eval_metrics[f"{agent_id}_mean_reward"] = np.mean(rewards)
            eval_metrics[f"{agent_id}_std_reward"] = np.std(rewards)
        
        eval_metrics["mean_episode_length"] = np.mean(episode_lengths)
        eval_metrics["std_episode_length"] = np.std(episode_lengths)
        
        # Social welfare metrics
        all_rewards = [sum(episode_rewards[agent.agent_id][i] for agent in self.agents) 
                      for i in range(num_episodes)]
        eval_metrics["social_welfare_mean"] = np.mean(all_rewards)
        eval_metrics["social_welfare_std"] = np.std(all_rewards)
        
        return eval_metrics
    
    def _log_metrics(self, episode: int, timestep: int) -> None:
        """Log training metrics.
        
        Args:
            episode: Current episode number.
            timestep: Current timestep.
        """
        # Episode rewards
        for agent_id, rewards in self.episode_rewards.items():
            if rewards:
                mean_reward = np.mean(rewards[-100:])  # Last 100 episodes
                
                if self.use_wandb:
                    wandb.log({f"{agent_id}_episode_reward": mean_reward}, step=timestep)
                
                if self.use_tensorboard:
                    self.writer.add_scalar(f"{agent_id}_episode_reward", mean_reward, timestep)
        
        # Episode length
        if self.episode_lengths:
            mean_length = np.mean(self.episode_lengths[-100:])
            
            if self.use_wandb:
                wandb.log({"episode_length": mean_length}, step=timestep)
            
            if self.use_tensorboard:
                self.writer.add_scalar("episode_length", mean_length, timestep)
        
        # Training metrics
        for metric_name, values in self.training_metrics.items():
            if values:
                mean_value = np.mean(values[-100:])
                
                if self.use_wandb:
                    wandb.log({metric_name: mean_value}, step=timestep)
                
                if self.use_tensorboard:
                    self.writer.add_scalar(metric_name, mean_value, timestep)
    
    def _log_eval_metrics(self, eval_metrics: Dict[str, float], timestep: int, prefix: str = "eval") -> None:
        """Log evaluation metrics.
        
        Args:
            eval_metrics: Evaluation metrics.
            timestep: Current timestep.
            prefix: Prefix for metric names.
        """
        for metric_name, value in eval_metrics.items():
            full_name = f"{prefix}_{metric_name}"
            
            if self.use_wandb:
                wandb.log({full_name: value}, step=timestep)
            
            if self.use_tensorboard:
                self.writer.add_scalar(full_name, value, timestep)
    
    def _save_checkpoint(self, timestep: int) -> None:
        """Save model checkpoints.
        
        Args:
            timestep: Current timestep.
        """
        checkpoint_path = os.path.join(self.checkpoint_dir, f"checkpoint_{timestep}.pt")
        
        checkpoint = {
            "timestep": timestep,
            "config": self.config,
            "agents": {},
        }
        
        for agent in self.agents:
            agent_checkpoint = {}
            if hasattr(agent, 'q_network'):
                agent_checkpoint["q_network"] = agent.q_network.state_dict()
            if hasattr(agent, 'target_network'):
                agent_checkpoint["target_network"] = agent.target_network.state_dict()
            if hasattr(agent, 'optimizer'):
                agent_checkpoint["optimizer"] = agent.optimizer.state_dict()
            if hasattr(agent, 'epsilon'):
                agent_checkpoint["epsilon"] = agent.epsilon
            
            checkpoint["agents"][agent.agent_id] = agent_checkpoint
        
        torch.save(checkpoint, checkpoint_path)
        print(f"Checkpoint saved at timestep {timestep}")
    
    def load_checkpoint(self, checkpoint_path: str) -> None:
        """Load model checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file.
        """
        checkpoint = torch.load(checkpoint_path, map_location=get_device())
        
        for agent in self.agents:
            if agent.agent_id in checkpoint["agents"]:
                agent_checkpoint = checkpoint["agents"][agent.agent_id]
                
                if "q_network" in agent_checkpoint and hasattr(agent, 'q_network'):
                    agent.q_network.load_state_dict(agent_checkpoint["q_network"])
                
                if "target_network" in agent_checkpoint and hasattr(agent, 'target_network'):
                    agent.target_network.load_state_dict(agent_checkpoint["target_network"])
                
                if "optimizer" in agent_checkpoint and hasattr(agent, 'optimizer'):
                    agent.optimizer.load_state_dict(agent_checkpoint["optimizer"])
                
                if "epsilon" in agent_checkpoint and hasattr(agent, 'epsilon'):
                    agent.epsilon = agent_checkpoint["epsilon"]
        
        print(f"Checkpoint loaded from {checkpoint_path}")
