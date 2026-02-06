"""Multi-agent environments for cooperative reinforcement learning."""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import pettingzoo
from pettingzoo import ParallelEnv


class CooperativeGridWorld(ParallelEnv):
    """Cooperative Grid World environment for multi-agent RL.
    
    Multiple agents must cooperate to reach a common goal in a grid world.
    Agents share rewards and must coordinate their actions.
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "name": "cooperative_gridworld_v1"}
    
    def __init__(
        self,
        grid_size: int = 8,
        num_agents: int = 2,
        max_steps: int = 100,
        render_mode: Optional[str] = None,
    ):
        """Initialize the cooperative grid world environment.
        
        Args:
            grid_size: Size of the grid (grid_size x grid_size).
            num_agents: Number of agents in the environment.
            max_steps: Maximum number of steps per episode.
            render_mode: Rendering mode.
        """
        super().__init__()
        
        self.grid_size = grid_size
        self.num_agents = num_agents
        self.max_steps = max_steps
        self.render_mode = render_mode
        
        # Agent names
        self.possible_agents = [f"agent_{i}" for i in range(num_agents)]
        
        # Action space: 0=up, 1=down, 2=left, 3=right, 4=stay
        self.action_spaces = {
            agent: spaces.Discrete(5) for agent in self.possible_agents
        }
        
        # Observation space: (agent_x, agent_y, goal_x, goal_y, other_agents_positions)
        obs_dim = 2 + 2 + (num_agents - 1) * 2  # self_pos + goal_pos + other_agents_pos
        self.observation_spaces = {
            agent: spaces.Box(
                low=0, high=grid_size-1, shape=(obs_dim,), dtype=np.int32
            ) for agent in self.possible_agents
        }
        
        # Initialize state
        self.reset()
    
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, Any]]]:
        """Reset the environment.
        
        Args:
            seed: Random seed.
            options: Additional options.
            
        Returns:
            Tuple of (observations, infos).
        """
        if seed is not None:
            np.random.seed(seed)
        
        # Initialize agent positions randomly
        self.agent_positions = {}
        for agent in self.possible_agents:
            while True:
                pos = (np.random.randint(0, self.grid_size), 
                      np.random.randint(0, self.grid_size))
                if pos not in self.agent_positions.values():
                    self.agent_positions[agent] = pos
                    break
        
        # Initialize goal position
        while True:
            goal_pos = (np.random.randint(0, self.grid_size), 
                       np.random.randint(0, self.grid_size))
            if goal_pos not in self.agent_positions.values():
                self.goal_position = goal_pos
                break
        
        self.step_count = 0
        self.agents = self.possible_agents[:]
        
        observations = self._get_observations()
        infos = {agent: {} for agent in self.agents}
        
        return observations, infos
    
    def step(
        self, actions: Dict[str, int]
    ) -> Tuple[
        Dict[str, np.ndarray],
        Dict[str, float],
        Dict[str, bool],
        Dict[str, bool],
        Dict[str, Dict[str, Any]],
    ]:
        """Step the environment.
        
        Args:
            actions: Dictionary of actions for each agent.
            
        Returns:
            Tuple of (observations, rewards, terminations, truncations, infos).
        """
        # Move agents
        new_positions = {}
        for agent, action in actions.items():
            if agent not in self.agents:
                continue
                
            current_pos = self.agent_positions[agent]
            new_pos = self._move_agent(current_pos, action)
            
            # Check bounds
            if (0 <= new_pos[0] < self.grid_size and 
                0 <= new_pos[1] < self.grid_size):
                new_positions[agent] = new_pos
            else:
                new_positions[agent] = current_pos
        
        # Update positions
        self.agent_positions.update(new_positions)
        
        # Calculate rewards
        rewards = self._calculate_rewards()
        
        # Check termination conditions
        terminations = self._check_terminations()
        truncations = self._check_truncations()
        
        # Update step count
        self.step_count += 1
        
        # Get observations
        observations = self._get_observations()
        infos = {agent: {} for agent in self.agents}
        
        return observations, rewards, terminations, truncations, infos
    
    def _move_agent(self, position: Tuple[int, int], action: int) -> Tuple[int, int]:
        """Move agent based on action.
        
        Args:
            position: Current position.
            action: Action to take.
            
        Returns:
            New position.
        """
        x, y = position
        
        if action == 0:  # up
            return (x, y - 1)
        elif action == 1:  # down
            return (x, y + 1)
        elif action == 2:  # left
            return (x - 1, y)
        elif action == 3:  # right
            return (x + 1, y)
        else:  # stay
            return (x, y)
    
    def _calculate_rewards(self) -> Dict[str, float]:
        """Calculate rewards for all agents.
        
        Returns:
            Dictionary of rewards.
        """
        rewards = {}
        
        # Distance-based reward (closer to goal = higher reward)
        for agent in self.agents:
            agent_pos = self.agent_positions[agent]
            distance = np.sqrt(
                (agent_pos[0] - self.goal_position[0])**2 + 
                (agent_pos[1] - self.goal_position[1])**2
            )
            max_distance = np.sqrt(2 * (self.grid_size - 1)**2)
            rewards[agent] = (max_distance - distance) / max_distance
        
        # Cooperation bonus: agents get bonus for being close to each other
        cooperation_bonus = 0.0
        for i, agent1 in enumerate(self.agents):
            for agent2 in self.agents[i+1:]:
                pos1 = self.agent_positions[agent1]
                pos2 = self.agent_positions[agent2]
                distance = np.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)
                if distance <= 2:  # Within 2 cells
                    cooperation_bonus += 0.1
        
        # Add cooperation bonus to all agents
        for agent in self.agents:
            rewards[agent] += cooperation_bonus
        
        return rewards
    
    def _check_terminations(self) -> Dict[str, bool]:
        """Check termination conditions.
        
        Returns:
            Dictionary of termination flags.
        """
        terminations = {}
        
        # Check if any agent reached the goal
        goal_reached = any(
            self.agent_positions[agent] == self.goal_position 
            for agent in self.agents
        )
        
        for agent in self.agents:
            terminations[agent] = goal_reached
        
        return terminations
    
    def _check_truncations(self) -> Dict[str, bool]:
        """Check truncation conditions.
        
        Returns:
            Dictionary of truncation flags.
        """
        truncations = {}
        max_steps_reached = self.step_count >= self.max_steps
        
        for agent in self.agents:
            truncations[agent] = max_steps_reached
        
        return truncations
    
    def _get_observations(self) -> Dict[str, np.ndarray]:
        """Get observations for all agents.
        
        Returns:
            Dictionary of observations.
        """
        observations = {}
        
        for agent in self.agents:
            obs = []
            
            # Agent's own position
            agent_pos = self.agent_positions[agent]
            obs.extend(agent_pos)
            
            # Goal position
            obs.extend(self.goal_position)
            
            # Other agents' positions
            for other_agent in self.agents:
                if other_agent != agent:
                    other_pos = self.agent_positions[other_agent]
                    obs.extend(other_pos)
            
            observations[agent] = np.array(obs, dtype=np.int32)
        
        return observations
    
    def render(self) -> Optional[np.ndarray]:
        """Render the environment.
        
        Returns:
            RGB array if render_mode is 'rgb_array', None otherwise.
        """
        if self.render_mode == "rgb_array":
            return self._render_rgb_array()
        return None
    
    def _render_rgb_array(self) -> np.ndarray:
        """Render environment as RGB array.
        
        Returns:
            RGB array representation.
        """
        # Create grid
        grid = np.zeros((self.grid_size, self.grid_size, 3), dtype=np.uint8)
        
        # Draw goal (green)
        grid[self.goal_position[1], self.goal_position[0]] = [0, 255, 0]
        
        # Draw agents (red)
        for agent in self.agents:
            pos = self.agent_positions[agent]
            grid[pos[1], pos[0]] = [255, 0, 0]
        
        return grid
    
    def close(self) -> None:
        """Close the environment."""
        pass


def make_cooperative_gridworld(
    grid_size: int = 8,
    num_agents: int = 2,
    max_steps: int = 100,
    render_mode: Optional[str] = None,
) -> CooperativeGridWorld:
    """Create a cooperative grid world environment.
    
    Args:
        grid_size: Size of the grid.
        num_agents: Number of agents.
        max_steps: Maximum steps per episode.
        render_mode: Rendering mode.
        
    Returns:
        Cooperative grid world environment.
    """
    return CooperativeGridWorld(
        grid_size=grid_size,
        num_agents=num_agents,
        max_steps=max_steps,
        render_mode=render_mode,
    )
