# Action Plotting for RL Training

This document explains how to use the action plotting functionality that tracks and visualizes the RL model's action parameters during training.

## Overview

The action plotting system tracks the three threshold parameters that the RL agent learns to control:
- **bufLow**: Buffer low threshold (0.00 - 0.50)
- **utilHi**: Utilization high threshold (0.30 - 0.80)  
- **utilCap**: Utilization capacity threshold (0.60 - 1.00)

## Features

### 1. Real-time Action Tracking
- Tracks every action taken by the RL model during training
- Records both raw actions (0-1 range) and mapped threshold values
- Monitors episode boundaries for episode-wise analysis

### 2. Comprehensive Visualizations
- **Action Evolution**: How each threshold parameter changes over training steps
- **Action Distribution**: Histograms showing the distribution of action values
- **Episode Analysis**: Average action values per episode
- **Action Correlations**: How different parameters relate to each other
- **Rolling Statistics**: Smoothed trends over time

### 3. Multiple Plot Types
- **Raw Actions**: Original 0-1 range actions from the neural network
- **Mapped Actions**: Actual threshold values used by the environment
- **Scatter Plots**: Relationships between different action parameters
- **Correlation Analysis**: How actions correlate over time

## Usage

### Basic Usage

```bash
# Train with default action plotting (every 100 steps)
python train.py --backend python --episodes 10

# Train with custom action plotting frequency
python train.py --backend python --episodes 10 --action-plot-freq 50

# Train with more frequent plotting for detailed analysis
python train.py --backend python --episodes 20 --action-plot-freq 25
```

### Command Line Options

- `--action-plot-freq`: Frequency of action plotting (default: 100 steps)
  - Lower values = more frequent plots = more detailed analysis
  - Higher values = fewer plots = faster training

### Test the Functionality

Run the test script to see action plotting in action:

```bash
python test_action_plotting.py
```

This will:
1. Create a simple test environment
2. Train a PPO model for 1000 steps
3. Generate action plots every 20 steps
4. Save plots to `./test_action_plots_YYYYMMDD_HHMMSS/`

## Output Files

### During Training
- **action_evolution_step_X_YYYYMMDD_HHMMSS.png**: Periodic action evolution plots
- **action_plots_YYYYMMDD_HHMMSS/**: Directory containing all plots

### After Training
- **final_action_analysis_YYYYMMDD_HHMMSS.png**: Comprehensive final analysis
- **action_history_YYYYMMDD_HHMMSS.json**: Raw action data for further analysis

## Understanding the Plots

### 1. Action Evolution Plot
Shows how the three threshold parameters change over training steps:
- **Blue line**: bufLow (buffer low threshold)
- **Red line**: utilHi (utilization high threshold)  
- **Green line**: utilCap (utilization capacity threshold)

### 2. Action Distribution Plot
Histograms showing the frequency distribution of each action parameter:
- Helps identify if the agent is exploring or converging to specific values
- Shows whether actions are well-distributed or clustered

### 3. Episode Analysis Plot
Average action values per episode:
- Shows learning progress across episodes
- Helps identify if the agent is improving over time

### 4. Action Correlation Plot
Shows how different action parameters relate to each other:
- Positive correlation: parameters increase/decrease together
- Negative correlation: parameters move in opposite directions
- No correlation: parameters are independent

## Interpreting Results

### Good Learning Indicators
- **Convergence**: Actions stabilize around optimal values
- **Exploration**: Initial high variance followed by convergence
- **Balanced Actions**: All three parameters are used effectively
- **Episode Improvement**: Average actions improve over episodes

### Potential Issues
- **Oscillation**: Actions keep changing without convergence
- **Extreme Values**: Actions stuck at minimum/maximum values
- **No Exploration**: Actions immediately converge to suboptimal values
- **Poor Correlation**: Actions don't work together effectively

## Customization

### Modify Plotting Frequency
```python
# In train.py, change the plot_freq parameter
action_plot_callback = ActionPlottingCallback(
    plot_freq=50,  # Plot every 50 steps instead of 100
    save_dir=f"./action_plots_{timestamp}"
)
```

### Add Custom Metrics
```python
# In ActionPlottingCallback._on_step(), add custom tracking
self.action_history['custom_metric'] = []
# ... track your metric
self.action_history['custom_metric'].append(your_value)
```

### Modify Plot Styles
```python
# In _plot_actions(), customize plot appearance
axes[0, 0].set_title('Custom Title', fontsize=14)
axes[0, 0].set_ylabel('Custom Y Label')
```

## Troubleshooting

### No Plots Generated
1. Check if matplotlib is installed: `pip install matplotlib`
2. Verify the save directory exists and is writable
3. Check if training is actually running (look for callback messages)

### Plots Show No Data
1. Ensure the callback is properly added to the callback list
2. Check if actions are being generated (look for action values in logs)
3. Verify the environment is returning valid actions

### Memory Issues
1. Increase `plot_freq` to reduce plotting frequency
2. Reduce the amount of data stored in `action_history`
3. Clear old plots periodically during long training runs

## Example Output

```
Action plotting callback initialized. Will plot every 100 steps.
📈 Action plot saved: ./action_plots_20241201_143022/action_evolution_step_100_20241201_143022.png
📈 Action plot saved: ./action_plots_20241201_143022/action_evolution_step_200_20241201_143022.png
...
📊 Final action analysis saved: ./action_plots_20241201_143022/final_action_analysis_20241201_143022.png
💾 Action history data saved: ./action_plots_20241201_143022/action_history_20241201_143022.json
```

## Integration with Existing Code

The action plotting functionality is designed to work seamlessly with the existing training pipeline:

1. **Automatic Integration**: Added to the main training script
2. **Configurable**: Can be enabled/disabled via command line arguments
3. **Non-intrusive**: Doesn't affect training performance significantly
4. **Comprehensive**: Provides both real-time and final analysis

This system helps you understand how your RL agent learns to control the network thresholds and optimize energy efficiency while maintaining performance. 