# Backbone RL Training Environment

This repository contains a reinforcement learning (RL) training environment for energy-aware network routing optimization. The system uses a backbone network simulation with PPO (Proximal Policy Optimization) to train agents that can optimize network energy consumption while maintaining throughput and delay performance.

## Overview

The training environment simulates a backbone network with 17 switches and 25 links, where an RL agent learns to activate/deactivate network links to minimize energy consumption while maintaining network performance constraints.

### Key Features

- **Energy-Aware Routing**: Agent learns to optimize energy consumption by selectively activating network links
- **Flow Persistence**: Validation episodes maintain traffic flows for accurate performance evaluation
- **Real-time Visualization**: Training curves and metrics plotting during training
- **Dual Backend Support**: Python and C++ simulation backends
- **Comprehensive Metrics**: Tracks reward, energy saving, delay, throughput, and training losses
- **Checkpointing**: Automatic model saving and evaluation during training

## Prerequisites

### Environment Setup

1. **Python Virtual Environment**:
   ```bash
   cd /home/user/ns-3-dev
   source .venv/bin/activate
   ```

2. **Required Dependencies**:
   - `stable-baselines3`: RL algorithms
   - `gymnasium`: RL environment interface
   - `torch`: Neural network backend
   - `networkx`: Graph operations
   - `matplotlib`: Plotting and visualization
   - `numpy`: Numerical operations

3. **Optional Dependencies**:
   - `pygame`: For real-time network visualization (if available)

## File Structure

```
backbone/
├── train.py                    # Main training script
├── backbone.py                 # Python network simulation backend
├── rl_env.py                  # RL environment wrapper
├── training_plotter.py        # Metrics plotting and visualization
├── README.md                  # This file
├── checkpoints_python/        # Model checkpoints (auto-created)
├── training_plots/           # Training curve plots (auto-created)
└── tensorboard_logs_python/  # TensorBoard logs (auto-created)
```

## Usage

### Basic Training

```bash
cd /home/user/ns-3-dev/scratch/backbone
python train.py --backend python --timesteps 50000
```

### Command Line Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--backend` | str | `python` | Simulation backend (`python` or `cpp`) |
| `--timesteps` | int | `50000` | Total training timesteps |
| `--checkpoint-freq` | int | `10000` | Frequency of model checkpoints (in timesteps) |
| `--eval-freq` | int | `20000` | Frequency of evaluation episodes (in timesteps) |
| `--visualize` | flag | `False` | Enable real-time network visualization |

### Example Commands

1. **Quick Training Run**:
   ```bash
   python train.py --backend python --timesteps 10000 --checkpoint-freq 2000 --eval-freq 5000
   ```

2. **Long Training with Frequent Evaluation**:
   ```bash
   python train.py --backend python --timesteps 100000 --checkpoint-freq 5000 --eval-freq 10000
   ```

3. **Training with Visualization** (if pygame available):
   ```bash
   python train.py --backend python --timesteps 50000 --visualize
   ```

## Training Process

### 1. Environment Initialization
- Creates a 17-switch, 25-link backbone network topology
- Generates traffic flows between network nodes (15-35% of total capacity)
- Initializes RL environment with energy-aware reward function

### 2. Model Architecture
- **Algorithm**: PPO (Proximal Policy Optimization)
- **Policy Network**: Custom neural network with feature extraction
- **Architecture**: 64x64 hidden layers with ReLU activation
- **Learning Rate**: 1e-4
- **Batch Size**: 64
- **Steps per Update**: 1024

### 3. Training Loop
- **Training Episodes**: Agent interacts with environment to learn optimal policies
- **Checkpointing**: Model saved every `checkpoint-freq` timesteps
- **Evaluation**: Periodic evaluation on validation episodes every `eval-freq` timesteps
- **Metrics Logging**: Real-time tracking of training and evaluation metrics

### 4. Reward Function
The agent is trained using a multi-objective reward function that balances:

- **Energy Saving Reward**: Quadratic scaling `8.0 * (energy_saving²)` with threshold bonuses
- **Throughput Reward**: Maintains network traffic flow `2.0 * throughput_normalized`
- **Delay Penalty**: Penalizes excessive network delay `- normalized_delay`
- **Delay Threshold Penalty**: Aggressive penalty for delay violations `12.0 * penalty²`
- **Energy Bonus**: Additional reward for >30% energy savings `5.0 * (energy_saving - 0.3)`

## Output and Results

### 1. Model Checkpoints
- **Location**: `./checkpoints_python/`
- **Format**: `checkpoint_{timesteps}_steps_{timestamp}.zip`
- **Content**: Complete model state for resuming training or inference

### 2. Training Plots
- **Location**: `./training_plots/{timestamp}/`
- **Files Generated**:
  - `training_curves.png`: Main metrics (reward, energy saving, delay, loss)
  - `detailed_metrics.png`: Advanced training metrics (value loss, policy loss)
  - `throughput.png`: Network throughput analysis

### 3. TensorBoard Logs
- **Location**: `./tensorboard_logs_python/`
- **Usage**: `tensorboard --logdir=./tensorboard_logs_python/`
- **Metrics**: Training and evaluation metrics for detailed analysis

### 4. Console Output
Real-time training progress with metrics:
```
Training Progress: 80%|████████████████████████████████████████████████████████              | 8000/10000 [01:05<00:15, 122.56it/s]

==================== Running evaluation at step 8000 ====================
Evaluation over 3 episodes:
  Mean reward: 377.16
  Mean energy usage: 0.32
  Mean delay: 478.27 ms
  Mean throughput: 89298.54 Mbps
============================================================
```

## Performance Metrics

### Training Metrics
- **Episode Reward Mean**: Average reward per training episode
- **Training Loss**: PPO algorithm loss components
- **Policy Gradient Loss**: Policy network optimization loss
- **Value Loss**: Value function estimation loss

### Evaluation Metrics
- **Mean Reward**: Average reward over evaluation episodes
- **Energy Saving**: Percentage of network energy saved (0-100%)
- **Network Delay**: Average packet delay in milliseconds
- **Throughput**: Network throughput in Mbps

### Success Indicators
- **Good Performance**: Energy saving >50%, positive rewards, delay <2x baseline
- **Learning Progress**: Increasing rewards, stable or decreasing losses
- **Energy Optimization**: Increasing energy savings over time

## Troubleshooting

### Common Issues

1. **Import Errors**:
   ```bash
   # Ensure virtual environment is activated
   source /home/user/ns-3-dev/.venv/bin/activate
   
   # Install missing dependencies
   pip install stable-baselines3 gymnasium torch networkx matplotlib
   ```

2. **CUDA Warnings**:
   - PPO is CPU-optimized; GPU warnings can be ignored
   - Training will proceed normally on CPU

3. **Zero Throughput in Validation**:
   - This may occur when the agent deactivates too many links
   - Indicates aggressive energy optimization (trade-off behavior)
   - Consider adjusting reward function weights if needed

4. **Memory Issues**:
   - Reduce batch size or network architecture size
   - Monitor system memory usage during training

### Performance Optimization

1. **Faster Training**:
   - Reduce `--timesteps` for quick experiments
   - Increase `--checkpoint-freq` and `--eval-freq` for less frequent evaluation
   - Use smaller network architectures

2. **Better Results**:
   - Increase `--timesteps` for longer training
   - Tune reward function parameters in `rl_env.py`
   - Experiment with different PPO hyperparameters

## Advanced Usage

### Custom Reward Function
Modify the reward function in `rl_env.py`:
```python
def calculate_reward(self, delay, energy_usage, throughput):
    # Customize reward components here
    energy_saving = 1.0 - energy_usage
    energy_reward = 8.0 * (energy_saving ** 2)  # Adjust weight
    # ... modify other components
```

### Network Topology
Modify the network topology in `backbone.py`:
```python
# Customize number of switches, links, or topology structure
NUM_CORE = 17  # Number of switches
NUM_LINKS = 25  # Number of links
```

### Training Hyperparameters
Adjust PPO parameters in `train.py`:
```python
model = PPO(
    EnhancedNetworkPolicy,
    env,
    learning_rate=1e-4,  # Adjust learning rate
    n_steps=1024,        # Adjust steps per update
    batch_size=64,       # Adjust batch size
    # ... other parameters
)
```

## Results Interpretation

### Successful Training Indicators
- **Energy Savings**: 50-70% energy reduction
- **Positive Rewards**: Rewards increasing from negative to positive values
- **Stable Delay**: Network delay remaining within acceptable bounds
- **Learning Curves**: Smooth improvement in training plots

### Example Good Results
```
Final Validation Results:
  Mean reward: 377.16
  Mean energy saving: 0.68 (68.0%)
  Mean delay: 478.27 ms
  Mean normalized delay: 0.88x baseline
  Mean throughput: 89298.54 Mbps
```

This indicates the agent successfully learned to:
- Save 68% of network energy
- Maintain delay better than baseline (0.88x)
- Achieve positive rewards (377.16)
- Maintain reasonable throughput

## Contributing

When modifying the code:
1. Test changes with short training runs first
2. Monitor training plots for unexpected behavior
3. Validate that energy savings and performance metrics remain reasonable
4. Update documentation for significant changes

## Support

For issues or questions:
1. Check console output for error messages
2. Review training plots for learning progress
3. Verify environment setup and dependencies
4. Monitor system resources during training

---

**Note**: This training environment is designed for research and experimentation in energy-aware network optimization. Results may vary based on system configuration and hyperparameter settings.


##  tensorboard 
```
tensorboard --logdir=./tensorboard_logs_python/ --host=0.0.0.0 --port=6006
```