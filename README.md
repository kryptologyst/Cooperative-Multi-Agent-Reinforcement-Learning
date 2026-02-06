# Cooperative Multi-Agent Reinforcement Learning

A research-ready implementation of cooperative multi-agent reinforcement learning algorithms and environments.

## ⚠️ Safety Disclaimer

**WARNING**: This software is for research and educational purposes only. It is NOT intended for production control of real-world systems. Use at your own risk.

## Overview

This project implements various cooperative multi-agent reinforcement learning (MARL) algorithms in a clean, reproducible, and showcase-ready format. The focus is on scenarios where multiple agents work together to achieve a common goal, sharing information and learning from each other's experiences.

### Key Features

- **Modern Stack**: Built with PyTorch 2.x, Gymnasium, and PettingZoo
- **Multiple Algorithms**: DQN, PPO, QMIX implementations
- **Cooperative Environment**: Custom grid world environment for testing cooperation
- **Comprehensive Evaluation**: MARL-specific metrics including social welfare and inequity
- **Interactive Demo**: Streamlit-based visualization and testing interface
- **Reproducible**: Deterministic seeding and proper configuration management
- **Well-Documented**: Type hints, docstrings, and comprehensive documentation

## Installation

### Prerequisites

- Python 3.10 or higher
- PyTorch 2.0 or higher
- CUDA (optional, for GPU acceleration)
- MPS support (optional, for Apple Silicon)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/kryptologyst/Cooperative-Multi-Agent-Reinforcement-Learning.git
cd Cooperative-Multi-Agent-Reinforcement-Learning
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

Or install in development mode:
```bash
pip install -e ".[dev]"
```

3. Set up pre-commit hooks (optional):
```bash
pre-commit install
```

## Quick Start

### Training

Train agents using the command-line interface:

```bash
# Train with default DQN configuration
python scripts/train.py

# Train with custom configuration
python scripts/train.py algorithm=dqn environment.grid_size=10 training.total_timesteps=500000

# Train with PPO
python scripts/train.py algorithm=ppo

# Train with QMIX
python scripts/train.py algorithm=qmix
```

### Interactive Demo

Launch the Streamlit demo for interactive exploration:

```bash
streamlit run demo/app.py
```

The demo provides:
- Environment visualization
- Interactive training with real-time progress
- Evaluation and performance metrics
- Visualization of results

### Programmatic Usage

```python
from src.cooperative_marl.environments import CooperativeGridWorld
from src.cooperative_marl.algorithms import DQNAgent
from src.cooperative_marl.training import MARLTrainer
from src.cooperative_marl.evaluation import MARLEvaluator

# Create environment
env = CooperativeGridWorld(grid_size=8, num_agents=2)

# Create agents
agents = [
    DQNAgent("agent_0", state_dim=env.observation_spaces["agent_0"].shape[0], 
             action_dim=env.action_spaces["agent_0"].n),
    DQNAgent("agent_1", state_dim=env.observation_spaces["agent_1"].shape[0], 
             action_dim=env.action_spaces["agent_1"].n),
]

# Train agents
trainer = MARLTrainer(env, agents, config={})
trainer.train()

# Evaluate agents
evaluator = MARLEvaluator(env, agents)
results = evaluator.evaluate(num_episodes=100)
```

## Project Structure

```
cooperative-marl/
├── src/cooperative_marl/          # Main package
│   ├── algorithms/                # MARL algorithms
│   ├── environments/             # Multi-agent environments
│   ├── models/                   # Neural network models
│   ├── training/                 # Training utilities
│   ├── evaluation/               # Evaluation utilities
│   └── utils/                    # Utility functions
├── configs/                      # Configuration files
│   ├── defaults/                 # Default configurations
│   └── experiments/              # Experiment configurations
├── scripts/                      # Training and evaluation scripts
├── demo/                         # Streamlit demo application
├── tests/                        # Unit tests
├── notebooks/                    # Jupyter notebooks
├── assets/                       # Generated plots and videos
└── data/                         # Data storage
```

## Algorithms

### Deep Q-Network (DQN)
- Value-based method for discrete action spaces
- Experience replay and target networks
- Epsilon-greedy exploration

### Proximal Policy Optimization (PPO)
- Policy gradient method with clipped objective
- Generalized Advantage Estimation (GAE)
- Entropy regularization

### QMIX
- Value decomposition for cooperative MARL
- Monotonic value function factorization
- Centralized training, decentralized execution

## Environment

### Cooperative Grid World
A custom multi-agent environment where agents must cooperate to reach a common goal:

- **Grid-based**: Configurable grid size (default 8×8)
- **Multiple Agents**: 2-5 agents per environment
- **Cooperative Objective**: All agents share the same goal
- **Reward Structure**: Distance-based rewards + cooperation bonus
- **Success Condition**: Episode ends when any agent reaches the goal

## Evaluation Metrics

### Individual Agent Metrics
- Mean reward ± standard deviation
- Reward range (min, max, median)
- Episode length statistics

### Cooperation Metrics
- **Social Welfare**: Sum of all agent rewards
- **Inequity**: Standard deviation of agent rewards
- **Efficiency**: Social welfare normalized by number of agents
- **Success Rate**: Percentage of episodes where goal is reached

### MARL-Specific Metrics
- NashConv (simplified implementation)
- Communication patterns (for applicable algorithms)
- Credit assignment analysis

## Configuration

The project uses Hydra for configuration management. Key configuration files:

- `configs/defaults/main.yaml`: Main configuration
- `configs/defaults/algorithm/`: Algorithm-specific settings
- `configs/defaults/environment/`: Environment settings
- `configs/defaults/training/`: Training parameters

### Example Configuration Override

```bash
python scripts/train.py \
    algorithm=dqn \
    environment.grid_size=10 \
    environment.num_agents=3 \
    training.total_timesteps=1000000 \
    training.eval_freq=5000 \
    wandb.project=my-marl-experiment
```

## Logging and Monitoring

### Weights & Biases (Optional)
```bash
python scripts/train.py wandb.project=cooperative-marl wandb.entity=your-username
```

### TensorBoard
```bash
tensorboard --logdir=./logs
```

### Structured Logging
All training metrics are logged with timestamps and structured format for easy analysis.

## Testing

Run the test suite:

```bash
pytest tests/
```

Run with coverage:

```bash
pytest --cov=src tests/
```

## Development

### Code Quality
- **Black**: Code formatting
- **Ruff**: Linting and import sorting
- **Type Hints**: Full type annotation coverage
- **Docstrings**: NumPy/Google style documentation

### Pre-commit Hooks
```bash
pre-commit install
pre-commit run --all-files
```

## Reproducibility

### Deterministic Seeding
All random number generators are seeded for reproducibility:
- Python `random`
- NumPy
- PyTorch (CPU and CUDA)
- Environment seeds

### Configuration Management
- Hydra-based configuration system
- Version control for all hyperparameters
- Experiment tracking and logging

## Performance

### Device Support
- **CUDA**: Automatic GPU detection and usage
- **MPS**: Apple Silicon GPU support
- **CPU**: Fallback for all operations

### Optimization
- Vectorized environment operations
- Efficient replay buffer implementations
- Batch processing for neural network updates

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Ensure all tests pass
6. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Citation

If you use this code in your research, please cite:

```bibtex
@software{cooperative_marl,
  title={Cooperative Multi-Agent Reinforcement Learning},
  author={Kryptologyst},
  year={2026},
  url={https://github.com/kryptologyst/Cooperative-Multi-Agent-Reinforcement-Learning}
}
```

## Acknowledgments

- Built on top of PyTorch, Gymnasium, and PettingZoo
- Inspired by recent advances in cooperative MARL
- Thanks to the open-source RL community

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**: Reduce batch size or use CPU
2. **Environment Not Found**: Ensure PettingZoo is properly installed
3. **Configuration Errors**: Check Hydra configuration syntax

### Getting Help

- Check the documentation in the `src/` directory
- Look at example configurations in `configs/`
- Run the demo app for interactive exploration
- Open an issue for bugs or feature requests

## Future Work

- [ ] Additional MARL algorithms (MADDPG, MAPPO, etc.)
- [ ] More complex environments (navigation, robotics)
- [ ] Hierarchical MARL support
- [ ] Communication mechanisms
- [ ] Multi-task learning capabilities
- [ ] Real-world domain adaptations

---

**Remember**: This software is for research and educational purposes only. It is NOT intended for production control of real-world systems.
# Cooperative-Multi-Agent-Reinforcement-Learning
