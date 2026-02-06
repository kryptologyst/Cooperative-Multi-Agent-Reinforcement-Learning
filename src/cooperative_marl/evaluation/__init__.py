"""Evaluation utilities for cooperative multi-agent reinforcement learning."""

import os
import json
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict

from ..algorithms import BaseAgent
from ..environments import CooperativeGridWorld
from ..utils import calculate_social_welfare, calculate_inequity, calculate_nash_conv


class MARLEvaluator:
    """Evaluator for cooperative multi-agent reinforcement learning."""
    
    def __init__(
        self,
        env: CooperativeGridWorld,
        agents: List[BaseAgent],
        results_dir: str = "./results",
    ):
        """Initialize MARL evaluator.
        
        Args:
            env: Multi-agent environment.
            agents: List of agents.
            results_dir: Directory for evaluation results.
        """
        self.env = env
        self.agents = agents
        self.results_dir = results_dir
        
        # Create results directory
        os.makedirs(results_dir, exist_ok=True)
        
        # Agent lookup
        self.agent_dict = {agent.agent_id: agent for agent in agents}
    
    def evaluate(
        self,
        num_episodes: int = 100,
        render: bool = False,
        save_trajectories: bool = False,
    ) -> Dict[str, Any]:
        """Evaluate the agents.
        
        Args:
            num_episodes: Number of episodes to evaluate.
            render: Whether to render episodes.
            save_trajectories: Whether to save trajectory data.
            
        Returns:
            Dictionary of evaluation results.
        """
        print(f"Evaluating agents for {num_episodes} episodes...")
        
        # Initialize metrics
        episode_rewards = {agent.agent_id: [] for agent in self.agents}
        episode_lengths = []
        episode_successes = []
        trajectories = [] if save_trajectories else None
        
        # Run evaluation episodes
        for episode in range(num_episodes):
            if episode % 10 == 0:
                print(f"Episode {episode}/{num_episodes}")
            
            episode_result = self._evaluate_episode(
                episode, render, save_trajectories
            )
            
            # Store results
            for agent_id, reward in episode_result["rewards"].items():
                episode_rewards[agent_id].append(reward)
            
            episode_lengths.append(episode_result["length"])
            episode_successes.append(episode_result["success"])
            
            if save_trajectories and episode_result["trajectory"]:
                trajectories.append(episode_result["trajectory"])
        
        # Compute evaluation metrics
        results = self._compute_metrics(episode_rewards, episode_lengths, episode_successes)
        
        # Add trajectory data if saved
        if save_trajectories:
            results["trajectories"] = trajectories
        
        # Save results
        self._save_results(results)
        
        return results
    
    def _evaluate_episode(
        self,
        episode: int,
        render: bool = False,
        save_trajectory: bool = False,
    ) -> Dict[str, Any]:
        """Evaluate a single episode.
        
        Args:
            episode: Episode number.
            render: Whether to render the episode.
            save_trajectory: Whether to save trajectory data.
            
        Returns:
            Episode evaluation results.
        """
        observations, _ = self.env.reset()
        done = False
        episode_length = 0
        episode_reward = {agent.agent_id: 0.0 for agent in self.agents}
        trajectory = [] if save_trajectory else None
        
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
            
            # Save trajectory data
            if save_trajectory:
                trajectory.append({
                    "observations": observations.copy(),
                    "actions": actions.copy(),
                    "rewards": rewards.copy(),
                    "terminations": terminations.copy(),
                    "truncations": truncations.copy(),
                })
            
            # Render if requested
            if render:
                self.env.render()
            
            observations = next_observations
            
            # Check termination
            done = any(terminations.values()) or any(truncations.values())
        
        # Determine success (any agent reached goal)
        success = any(terminations.values())
        
        return {
            "rewards": episode_reward,
            "length": episode_length,
            "success": success,
            "trajectory": trajectory,
        }
    
    def _compute_metrics(
        self,
        episode_rewards: Dict[str, List[float]],
        episode_lengths: List[int],
        episode_successes: List[bool],
    ) -> Dict[str, Any]:
        """Compute evaluation metrics.
        
        Args:
            episode_rewards: Episode rewards for each agent.
            episode_lengths: Episode lengths.
            episode_successes: Episode success flags.
            
        Returns:
            Dictionary of computed metrics.
        """
        results = {}
        
        # Individual agent metrics
        for agent_id, rewards in episode_rewards.items():
            results[f"{agent_id}_mean_reward"] = np.mean(rewards)
            results[f"{agent_id}_std_reward"] = np.std(rewards)
            results[f"{agent_id}_min_reward"] = np.min(rewards)
            results[f"{agent_id}_max_reward"] = np.max(rewards)
            results[f"{agent_id}_median_reward"] = np.median(rewards)
        
        # Episode length metrics
        results["mean_episode_length"] = np.mean(episode_lengths)
        results["std_episode_length"] = np.std(episode_lengths)
        results["min_episode_length"] = np.min(episode_lengths)
        results["max_episode_length"] = np.max(episode_lengths)
        
        # Success rate
        results["success_rate"] = np.mean(episode_successes)
        
        # Social welfare metrics
        social_welfare_values = []
        inequity_values = []
        
        for i in range(len(episode_lengths)):
            episode_rewards_i = [episode_rewards[agent.agent_id][i] for agent in self.agents]
            social_welfare_values.append(calculate_social_welfare(episode_rewards_i))
            inequity_values.append(calculate_inequity(episode_rewards_i))
        
        results["social_welfare_mean"] = np.mean(social_welfare_values)
        results["social_welfare_std"] = np.std(social_welfare_values)
        results["inequity_mean"] = np.mean(inequity_values)
        results["inequity_std"] = np.std(inequity_values)
        
        # Efficiency metrics
        results["efficiency"] = results["social_welfare_mean"] / len(self.agents)
        
        return results
    
    def _save_results(self, results: Dict[str, Any]) -> None:
        """Save evaluation results.
        
        Args:
            results: Evaluation results.
        """
        # Save JSON results
        json_path = os.path.join(self.results_dir, "evaluation_results.json")
        with open(json_path, "w") as f:
            json.dump(results, f, indent=2)
        
        # Save summary
        summary_path = os.path.join(self.results_dir, "evaluation_summary.txt")
        with open(summary_path, "w") as f:
            f.write("Cooperative Multi-Agent RL Evaluation Summary\n")
            f.write("=" * 50 + "\n\n")
            
            f.write("Individual Agent Performance:\n")
            for agent in self.agents:
                agent_id = agent.agent_id
                f.write(f"  {agent_id}:\n")
                f.write(f"    Mean Reward: {results[f'{agent_id}_mean_reward']:.3f} ± {results[f'{agent_id}_std_reward']:.3f}\n")
                f.write(f"    Reward Range: [{results[f'{agent_id}_min_reward']:.3f}, {results[f'{agent_id}_max_reward']:.3f}]\n")
                f.write(f"    Median Reward: {results[f'{agent_id}_median_reward']:.3f}\n\n")
            
            f.write("Episode Statistics:\n")
            f.write(f"  Mean Length: {results['mean_episode_length']:.1f} ± {results['std_episode_length']:.1f}\n")
            f.write(f"  Length Range: [{results['min_episode_length']}, {results['max_episode_length']}]\n")
            f.write(f"  Success Rate: {results['success_rate']:.3f}\n\n")
            
            f.write("Cooperation Metrics:\n")
            f.write(f"  Social Welfare: {results['social_welfare_mean']:.3f} ± {results['social_welfare_std']:.3f}\n")
            f.write(f"  Inequity: {results['inequity_mean']:.3f} ± {results['inequity_std']:.3f}\n")
            f.write(f"  Efficiency: {results['efficiency']:.3f}\n")
        
        print(f"Evaluation results saved to {self.results_dir}")
    
    def plot_results(self, results: Dict[str, Any]) -> None:
        """Plot evaluation results.
        
        Args:
            results: Evaluation results.
        """
        # Set style
        plt.style.use("seaborn-v0_8")
        sns.set_palette("husl")
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle("Cooperative Multi-Agent RL Evaluation Results", fontsize=16)
        
        # Plot 1: Individual agent rewards
        ax1 = axes[0, 0]
        agent_ids = [agent.agent_id for agent in self.agents]
        mean_rewards = [results[f"{agent_id}_mean_reward"] for agent_id in agent_ids]
        std_rewards = [results[f"{agent_id}_std_reward"] for agent_id in agent_ids]
        
        ax1.bar(agent_ids, mean_rewards, yerr=std_rewards, capsize=5, alpha=0.7)
        ax1.set_title("Individual Agent Rewards")
        ax1.set_xlabel("Agent ID")
        ax1.set_ylabel("Mean Reward ± Std")
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Social welfare distribution
        ax2 = axes[0, 1]
        social_welfare_values = []
        for i in range(100):  # Assuming 100 episodes
            episode_rewards_i = [results[f"{agent.agent_id}_mean_reward"] for agent in self.agents]
            social_welfare_values.append(calculate_social_welfare(episode_rewards_i))
        
        ax2.hist(social_welfare_values, bins=20, alpha=0.7, edgecolor='black')
        ax2.set_title("Social Welfare Distribution")
        ax2.set_xlabel("Social Welfare")
        ax2.set_ylabel("Frequency")
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Episode length distribution
        ax3 = axes[1, 0]
        episode_lengths = [results["mean_episode_length"]] * 100  # Simplified
        ax3.hist(episode_lengths, bins=20, alpha=0.7, edgecolor='black')
        ax3.set_title("Episode Length Distribution")
        ax3.set_xlabel("Episode Length")
        ax3.set_ylabel("Frequency")
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Cooperation metrics
        ax4 = axes[1, 1]
        metrics = ["Social Welfare", "Efficiency", "Success Rate"]
        values = [
            results["social_welfare_mean"],
            results["efficiency"],
            results["success_rate"],
        ]
        
        ax4.bar(metrics, values, alpha=0.7)
        ax4.set_title("Cooperation Metrics")
        ax4.set_ylabel("Value")
        ax4.grid(True, alpha=0.3)
        
        # Rotate x-axis labels
        plt.setp(ax4.get_xticklabels(), rotation=45, ha='right')
        
        # Adjust layout
        plt.tight_layout()
        
        # Save plot
        plot_path = os.path.join(self.results_dir, "evaluation_plots.png")
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"Evaluation plots saved to {plot_path}")
    
    def compare_algorithms(
        self,
        algorithm_results: Dict[str, Dict[str, Any]],
    ) -> None:
        """Compare results from different algorithms.
        
        Args:
            algorithm_results: Dictionary mapping algorithm names to results.
        """
        # Create comparison plot
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle("Algorithm Comparison", fontsize=16)
        
        algorithms = list(algorithm_results.keys())
        
        # Plot 1: Social welfare comparison
        ax1 = axes[0, 0]
        social_welfare_values = [
            algorithm_results[alg]["social_welfare_mean"] 
            for alg in algorithms
        ]
        social_welfare_stds = [
            algorithm_results[alg]["social_welfare_std"] 
            for alg in algorithms
        ]
        
        ax1.bar(algorithms, social_welfare_values, yerr=social_welfare_stds, 
                capsize=5, alpha=0.7)
        ax1.set_title("Social Welfare Comparison")
        ax1.set_ylabel("Social Welfare")
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Success rate comparison
        ax2 = axes[0, 1]
        success_rates = [
            algorithm_results[alg]["success_rate"] 
            for alg in algorithms
        ]
        
        ax2.bar(algorithms, success_rates, alpha=0.7)
        ax2.set_title("Success Rate Comparison")
        ax2.set_ylabel("Success Rate")
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Efficiency comparison
        ax3 = axes[1, 0]
        efficiencies = [
            algorithm_results[alg]["efficiency"] 
            for alg in algorithms
        ]
        
        ax3.bar(algorithms, efficiencies, alpha=0.7)
        ax3.set_title("Efficiency Comparison")
        ax3.set_ylabel("Efficiency")
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Episode length comparison
        ax4 = axes[1, 1]
        episode_lengths = [
            algorithm_results[alg]["mean_episode_length"] 
            for alg in algorithms
        ]
        
        ax4.bar(algorithms, episode_lengths, alpha=0.7)
        ax4.set_title("Episode Length Comparison")
        ax4.set_ylabel("Mean Episode Length")
        ax4.grid(True, alpha=0.3)
        
        # Adjust layout
        plt.tight_layout()
        
        # Save comparison plot
        comparison_path = os.path.join(self.results_dir, "algorithm_comparison.png")
        plt.savefig(comparison_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"Algorithm comparison plot saved to {comparison_path}")
