#!/usr/bin/env python3
"""Simple example script for cooperative multi-agent reinforcement learning.

This script demonstrates how to use the cooperative MARL package with a minimal
example that trains two agents to cooperate in a grid world environment.

WARNING: This software is for research and educational purposes only.
It is NOT intended for production control of real-world systems.
"""

import numpy as np
import torch
from typing import List

from src.cooperative_marl.environments import CooperativeGridWorld
from src.cooperative_marl.algorithms import DQNAgent
from src.cooperative_marl.utils import set_seed, get_device


def main():
    """Main example function."""
    print("Cooperative Multi-Agent RL Example")
    print("=" * 40)
    
    # Set seed for reproducibility
    set_seed(42)
    
    # Get device
    device = get_device()
    print(f"Using device: {device}")
    
    # Create environment
    env = CooperativeGridWorld(
        grid_size=6,
        num_agents=2,
        max_steps=50,
    )
    print(f"Environment created: {env.num_agents} agents on {env.grid_size}x{env.grid_size} grid")
    
    # Create agents
    agents = []
    for i, agent_id in enumerate(env.possible_agents):
        obs_space = env.observation_spaces[agent_id]
        action_space = env.action_spaces[agent_id]
        
        agent = DQNAgent(
            agent_id=agent_id,
            state_dim=obs_space.shape[0],
            action_dim=action_space.n,
            learning_rate=0.001,
            gamma=0.99,
            epsilon=1.0,
            epsilon_decay=0.995,
            epsilon_min=0.01,
            device=device,
        )
        agents.append(agent)
    
    print(f"Created {len(agents)} DQN agents")
    
    # Training loop
    num_episodes = 1000
    print(f"\nTraining for {num_episodes} episodes...")
    
    episode_rewards = {agent.agent_id: [] for agent in agents}
    
    for episode in range(num_episodes):
        # Reset environment
        observations, _ = env.reset()
        done = False
        episode_reward = {agent.agent_id: 0.0 for agent in agents}
        step_count = 0
        
        while not done and step_count < 100:
            # Select actions
            actions = {}
            for agent in agents:
                if agent.agent_id in observations:
                    action = agent.select_action(observations[agent.agent_id])
                    actions[agent.agent_id] = action
            
            # Step environment
            next_observations, rewards, terminations, truncations, _ = env.step(actions)
            
            # Store transitions and update agents
            for agent in agents:
                if agent.agent_id in observations:
                    agent.store_transition(
                        observations[agent.agent_id],
                        actions[agent.agent_id],
                        rewards[agent.agent_id],
                        next_observations[agent.agent_id],
                        terminations[agent.agent_id] or truncations[agent.agent_id],
                    )
                    
                    # Update agent
                    agent.update()
                    
                    # Track rewards
                    episode_reward[agent.agent_id] += rewards[agent.agent_id]
            
            observations = next_observations
            done = any(terminations.values()) or any(truncations.values())
            step_count += 1
        
        # Store episode results
        for agent_id, reward in episode_reward.items():
            episode_rewards[agent_id].append(reward)
        
        # Print progress
        if episode % 100 == 0:
            avg_rewards = {agent_id: np.mean(rewards[-100:]) if len(rewards) >= 100 
                          else np.mean(rewards) for agent_id, rewards in episode_rewards.items()}
            social_welfare = sum(avg_rewards.values())
            print(f"Episode {episode}: Social Welfare = {social_welfare:.3f}, "
                  f"Agent Rewards = {avg_rewards}")
    
    # Evaluation
    print("\nEvaluating trained agents...")
    eval_episodes = 10
    eval_rewards = {agent.agent_id: [] for agent in agents}
    success_count = 0
    
    for episode in range(eval_episodes):
        observations, _ = env.reset()
        done = False
        episode_reward = {agent.agent_id: 0.0 for agent in agents}
        
        while not done:
            # Select actions (no exploration)
            actions = {}
            for agent in agents:
                if agent.agent_id in observations:
                    # Temporarily set epsilon to 0
                    old_epsilon = agent.epsilon
                    agent.epsilon = 0.0
                    action = agent.select_action(observations[agent.agent_id])
                    agent.epsilon = old_epsilon
                    actions[agent.agent_id] = action
            
            # Step environment
            next_observations, rewards, terminations, truncations, _ = env.step(actions)
            
            # Track rewards
            for agent_id, reward in rewards.items():
                episode_reward[agent_id] += reward
            
            observations = next_observations
            done = any(terminations.values()) or any(truncations.values())
            
            # Check for success
            if any(terminations.values()):
                success_count += 1
        
        # Store evaluation results
        for agent_id, reward in episode_reward.items():
            eval_rewards[agent_id].append(reward)
    
    # Print final results
    print("\nFinal Results:")
    print("=" * 20)
    
    for agent_id, rewards in eval_rewards.items():
        mean_reward = np.mean(rewards)
        std_reward = np.std(rewards)
        print(f"{agent_id}: {mean_reward:.3f} ± {std_reward:.3f}")
    
    success_rate = success_count / eval_episodes
    social_welfare = sum(np.mean(rewards) for rewards in eval_rewards.values())
    
    print(f"Success Rate: {success_rate:.3f}")
    print(f"Social Welfare: {social_welfare:.3f}")
    
    # Demonstrate cooperation
    print("\nCooperation Analysis:")
    print("=" * 20)
    
    # Calculate inequity (standard deviation of agent rewards)
    agent_means = [np.mean(rewards) for rewards in eval_rewards.values()]
    inequity = np.std(agent_means)
    
    print(f"Inequity (reward std): {inequity:.3f}")
    print(f"Efficiency (social welfare / num_agents): {social_welfare / len(agents):.3f}")
    
    if inequity < 0.1:
        print("✓ Agents show good cooperation (low inequity)")
    else:
        print("⚠ Agents show some inequity (may need more training)")
    
    print("\nExample completed successfully!")
    print("For more advanced usage, see the main training script and demo app.")


if __name__ == "__main__":
    main()
