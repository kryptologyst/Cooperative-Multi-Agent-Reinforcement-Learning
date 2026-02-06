"""Streamlit demo for cooperative multi-agent reinforcement learning.

This demo provides an interactive interface for visualizing and testing
cooperative MARL agents.

WARNING: This software is for research and educational purposes only.
It is NOT intended for production control of real-world systems.
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from typing import Dict, List, Any
import torch

from src.cooperative_marl.environments import CooperativeGridWorld
from src.cooperative_marl.algorithms import DQNAgent
from src.cooperative_marl.evaluation import MARLEvaluator
from src.cooperative_marl.utils import set_seed, get_device


def main():
    """Main Streamlit app."""
    st.set_page_config(
        page_title="Cooperative MARL Demo",
        page_icon="🤝",
        layout="wide",
    )
    
    st.title("🤝 Cooperative Multi-Agent Reinforcement Learning Demo")
    
    # Safety disclaimer
    st.warning("""
    **WARNING**: This software is for research and educational purposes only.
    It is NOT intended for production control of real-world systems.
    """)
    
    # Sidebar configuration
    st.sidebar.header("Configuration")
    
    # Environment parameters
    st.sidebar.subheader("Environment")
    grid_size = st.sidebar.slider("Grid Size", 5, 15, 8)
    num_agents = st.sidebar.slider("Number of Agents", 2, 5, 2)
    max_steps = st.sidebar.slider("Max Steps per Episode", 50, 200, 100)
    
    # Algorithm parameters
    st.sidebar.subheader("Algorithm")
    algorithm = st.sidebar.selectbox("Algorithm", ["DQN", "PPO", "QMIX"])
    learning_rate = st.sidebar.slider("Learning Rate", 0.0001, 0.01, 0.001, 0.0001)
    gamma = st.sidebar.slider("Discount Factor", 0.9, 0.99, 0.99, 0.01)
    epsilon = st.sidebar.slider("Initial Epsilon", 0.1, 1.0, 1.0, 0.1)
    
    # Training parameters
    st.sidebar.subheader("Training")
    total_timesteps = st.sidebar.slider("Total Timesteps", 10000, 1000000, 100000)
    eval_episodes = st.sidebar.slider("Evaluation Episodes", 5, 50, 10)
    
    # Main content
    tab1, tab2, tab3, tab4 = st.tabs(["Environment", "Training", "Evaluation", "Visualization"])
    
    with tab1:
        show_environment_tab(grid_size, num_agents, max_steps)
    
    with tab2:
        show_training_tab(
            grid_size, num_agents, max_steps, algorithm, 
            learning_rate, gamma, epsilon, total_timesteps
        )
    
    with tab3:
        show_evaluation_tab(eval_episodes)
    
    with tab4:
        show_visualization_tab()


def show_environment_tab(grid_size: int, num_agents: int, max_steps: int):
    """Show environment information tab."""
    st.header("Environment Information")
    
    # Create environment
    env = CooperativeGridWorld(
        grid_size=grid_size,
        num_agents=num_agents,
        max_steps=max_steps,
    )
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Environment Details")
        st.write(f"**Grid Size**: {grid_size} × {grid_size}")
        st.write(f"**Number of Agents**: {num_agents}")
        st.write(f"**Max Steps**: {max_steps}")
        st.write(f"**Action Space**: {env.action_spaces[env.possible_agents[0]].n} actions per agent")
        st.write(f"**Observation Space**: {env.observation_spaces[env.possible_agents[0]].shape[0]} dimensions per agent")
    
    with col2:
        st.subheader("Environment Visualization")
        
        # Reset environment and get initial state
        observations, _ = env.reset(seed=42)
        
        # Create visualization
        fig, ax = plt.subplots(figsize=(8, 8))
        
        # Create grid
        grid = np.zeros((grid_size, grid_size))
        
        # Plot goal (green)
        goal_pos = env.goal_position
        ax.scatter(goal_pos[0], goal_pos[1], c='green', s=200, marker='*', label='Goal')
        
        # Plot agents (red)
        for i, agent_id in enumerate(env.possible_agents):
            pos = env.agent_positions[agent_id]
            ax.scatter(pos[0], pos[1], c='red', s=150, marker='o', label=f'Agent {i+1}')
        
        ax.set_xlim(-0.5, grid_size - 0.5)
        ax.set_ylim(-0.5, grid_size - 0.5)
        ax.set_xticks(range(grid_size))
        ax.set_yticks(range(grid_size))
        ax.grid(True, alpha=0.3)
        ax.set_title("Initial Environment State")
        ax.legend()
        ax.invert_yaxis()  # Invert y-axis to match typical grid coordinates
        
        st.pyplot(fig)
    
    st.subheader("Environment Description")
    st.write("""
    The Cooperative Grid World is a multi-agent environment where agents must cooperate
    to reach a common goal. Key features:
    
    - **Cooperative Objective**: All agents share the same goal position
    - **Shared Rewards**: Agents receive rewards based on their distance to the goal
    - **Cooperation Bonus**: Agents get additional rewards for staying close to each other
    - **Success Condition**: Episode ends when any agent reaches the goal
    
    This environment tests the agents' ability to coordinate their actions and work
    together towards a common objective.
    """)


def show_training_tab(
    grid_size: int, num_agents: int, max_steps: int,
    algorithm: str, learning_rate: float, gamma: float,
    epsilon: float, total_timesteps: int
):
    """Show training tab."""
    st.header("Training")
    
    if st.button("Start Training", type="primary"):
        with st.spinner("Training in progress..."):
            # Create environment
            env = CooperativeGridWorld(
                grid_size=grid_size,
                num_agents=num_agents,
                max_steps=max_steps,
            )
            
            # Create agents
            agents = create_demo_agents(env, algorithm, learning_rate, gamma, epsilon)
            
            # Training progress bar
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # Simulate training (simplified)
            training_metrics = simulate_training(
                env, agents, total_timesteps, progress_bar, status_text
            )
            
            # Store results in session state
            st.session_state.training_metrics = training_metrics
            st.session_state.agents = agents
            st.session_state.env = env
            
            st.success("Training completed!")
            
            # Show training curves
            plot_training_curves(training_metrics)


def show_evaluation_tab(eval_episodes: int):
    """Show evaluation tab."""
    st.header("Evaluation")
    
    if "agents" not in st.session_state:
        st.warning("Please train agents first in the Training tab.")
        return
    
    if st.button("Evaluate Agents", type="primary"):
        with st.spinner("Evaluating agents..."):
            # Get trained agents and environment
            agents = st.session_state.agents
            env = st.session_state.env
            
            # Create evaluator
            evaluator = MARLEvaluator(env, agents, "./demo_results")
            
            # Run evaluation
            eval_results = evaluator.evaluate(
                num_episodes=eval_episodes,
                render=False,
                save_trajectories=False,
            )
            
            # Store results
            st.session_state.eval_results = eval_results
            
            st.success("Evaluation completed!")
            
            # Show results
            display_evaluation_results(eval_results)


def show_visualization_tab():
    """Show visualization tab."""
    st.header("Visualization")
    
    if "eval_results" not in st.session_state:
        st.warning("Please evaluate agents first in the Evaluation tab.")
        return
    
    eval_results = st.session_state.eval_results
    
    # Create visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Agent Performance")
        
        # Extract agent performance data
        agent_data = []
        for key, value in eval_results.items():
            if key.endswith("_mean_reward"):
                agent_id = key.replace("_mean_reward", "")
                std_key = f"{agent_id}_std_reward"
                std_value = eval_results.get(std_key, 0.0)
                agent_data.append({
                    "Agent": agent_id,
                    "Mean Reward": value,
                    "Std Reward": std_value,
                })
        
        if agent_data:
            df = pd.DataFrame(agent_data)
            
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.bar(df["Agent"], df["Mean Reward"], yerr=df["Std Reward"], capsize=5)
            ax.set_title("Agent Performance Comparison")
            ax.set_xlabel("Agent")
            ax.set_ylabel("Mean Reward")
            ax.grid(True, alpha=0.3)
            
            st.pyplot(fig)
    
    with col2:
        st.subheader("Cooperation Metrics")
        
        # Cooperation metrics
        metrics = {
            "Social Welfare": eval_results["social_welfare_mean"],
            "Efficiency": eval_results["efficiency"],
            "Success Rate": eval_results["success_rate"],
        }
        
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.bar(metrics.keys(), metrics.values())
        ax.set_title("Cooperation Metrics")
        ax.set_ylabel("Value")
        ax.grid(True, alpha=0.3)
        
        st.pyplot(fig)


def create_demo_agents(env, algorithm: str, learning_rate: float, gamma: float, epsilon: float):
    """Create demo agents."""
    agents = []
    device = get_device()
    
    obs_space = env.observation_spaces[env.possible_agents[0]]
    action_space = env.action_spaces[env.possible_agents[0]]
    
    state_dim = obs_space.shape[0]
    action_dim = action_space.n
    
    for agent_id in env.possible_agents:
        agent = DQNAgent(
            agent_id=agent_id,
            state_dim=state_dim,
            action_dim=action_dim,
            learning_rate=learning_rate,
            gamma=gamma,
            epsilon=epsilon,
            device=device,
        )
        agents.append(agent)
    
    return agents


def simulate_training(env, agents, total_timesteps, progress_bar, status_text):
    """Simulate training process."""
    training_metrics = {
        "episode_rewards": {agent.agent_id: [] for agent in agents},
        "episode_lengths": [],
        "losses": {agent.agent_id: [] for agent in agents},
    }
    
    timestep = 0
    episode = 0
    
    while timestep < total_timesteps:
        # Run episode
        observations, _ = env.reset()
        done = False
        episode_length = 0
        episode_reward = {agent.agent_id: 0.0 for agent in agents}
        
        while not done and timestep < total_timesteps:
            # Select actions
            actions = {}
            for agent in agents:
                if agent.agent_id in observations:
                    action = agent.select_action(observations[agent.agent_id])
                    actions[agent.agent_id] = action
            
            # Step environment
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
                    
                    # Update agent
                    metrics = agent.update()
                    training_metrics["losses"][agent.agent_id].append(metrics["loss"])
            
            # Update episode metrics
            for agent_id, reward in rewards.items():
                episode_reward[agent_id] += reward
            
            episode_length += 1
            timestep += 1
            
            # Update progress
            progress = min(timestep / total_timesteps, 1.0)
            progress_bar.progress(progress)
            status_text.text(f"Timestep: {timestep}/{total_timesteps}")
            
            observations = next_observations
            done = any(terminations.values()) or any(truncations.values())
        
        # Store episode results
        for agent_id, reward in episode_reward.items():
            training_metrics["episode_rewards"][agent_id].append(reward)
        training_metrics["episode_lengths"].append(episode_length)
        
        episode += 1
    
    return training_metrics


def plot_training_curves(training_metrics):
    """Plot training curves."""
    st.subheader("Training Curves")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Episode rewards
    ax1 = axes[0, 0]
    for agent_id, rewards in training_metrics["episode_rewards"].items():
        ax1.plot(rewards, label=agent_id, alpha=0.7)
    ax1.set_title("Episode Rewards")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Reward")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Episode lengths
    ax2 = axes[0, 1]
    ax2.plot(training_metrics["episode_lengths"], alpha=0.7)
    ax2.set_title("Episode Lengths")
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Length")
    ax2.grid(True, alpha=0.3)
    
    # Losses
    ax3 = axes[1, 0]
    for agent_id, losses in training_metrics["losses"].items():
        ax3.plot(losses, label=agent_id, alpha=0.7)
    ax3.set_title("Training Losses")
    ax3.set_xlabel("Update Step")
    ax3.set_ylabel("Loss")
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Social welfare
    ax4 = axes[1, 1]
    social_welfare = []
    for i in range(len(training_metrics["episode_lengths"])):
        episode_rewards_i = [training_metrics["episode_rewards"][agent.agent_id][i] 
                            for agent in training_metrics["episode_rewards"].keys()]
        social_welfare.append(sum(episode_rewards_i))
    
    ax4.plot(social_welfare, alpha=0.7)
    ax4.set_title("Social Welfare")
    ax4.set_xlabel("Episode")
    ax4.set_ylabel("Social Welfare")
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    st.pyplot(fig)


def display_evaluation_results(eval_results):
    """Display evaluation results."""
    st.subheader("Evaluation Results")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Individual Agent Performance:**")
        for key, value in eval_results.items():
            if key.endswith("_mean_reward"):
                agent_id = key.replace("_mean_reward", "")
                std_key = f"{agent_id}_std_reward"
                std_value = eval_results.get(std_key, 0.0)
                st.write(f"- {agent_id}: {value:.3f} ± {std_value:.3f}")
    
    with col2:
        st.write("**Episode Statistics:**")
        st.write(f"- Mean Length: {eval_results['mean_episode_length']:.1f} ± {eval_results['std_episode_length']:.1f}")
        st.write(f"- Success Rate: {eval_results['success_rate']:.3f}")
        
        st.write("**Cooperation Metrics:**")
        st.write(f"- Social Welfare: {eval_results['social_welfare_mean']:.3f} ± {eval_results['social_welfare_std']:.3f}")
        st.write(f"- Inequity: {eval_results['inequity_mean']:.3f} ± {eval_results['inequity_std']:.3f}")
        st.write(f"- Efficiency: {eval_results['efficiency']:.3f}")


if __name__ == "__main__":
    main()
