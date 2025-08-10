#!/usr/bin/env python3
"""
Reinforcement-learning driver for the backbone test-bed with enhanced architecture.

This version supports both NS-3 C++ backend and Python simulation backend.
Use the --backend flag to choose between 'python' and 'cpp' backends.

Example usage:
    python train.py --backend python  # Use Python simulation
    python train.py --backend cpp     # Use NS-3 C++ bindings
"""
import argparse
from tqdm.auto import tqdm
import sys
import pathlib
import torch as th
import torch.nn as nn
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from torch.distributions import Normal
import os
from datetime import datetime
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.callbacks import CallbackList

# Import plotting module
from training_plotter import TrainingMetricsPlotter

# ────────────────────────────────────────────────────────────────
# 0. Parse command line arguments
# ────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description='Train RL agent with either Python or C++ backend')
parser.add_argument('--backend', type=str, choices=['python', 'cpp'], default='python',
                    help='Backend to use: python (simulation) or cpp (NS-3)')
parser.add_argument('--episodes', type=int, default=None,
                    help='Total episodes for training (default: 10 episodes)')
parser.add_argument('--checkpoint-freq', type=int, default=5000,
                    help='Frequency for saving checkpoints')
parser.add_argument('--eval-freq', type=int, default=1536,
                    help='Frequency for evaluation (default: every 0.5 episodes)')
parser.add_argument('--validation-episodes', type=int, default=5,
                    help='Number of episodes for validation')
parser.add_argument('--no-progress', action='store_true',
                    help='Disable progress bar')
parser.add_argument('--action-plot-freq', type=int, default=100,
                    help='Frequency for plotting action parameters (steps)')
args = parser.parse_args()

# Handle episodes vs timesteps argument logic
EPISODE_LENGTH = 3072  # Each episode has 3072 steps 

if args.episodes is not None:
    # Convert episodes to timesteps
    total_timesteps = args.episodes * EPISODE_LENGTH
    print(f"Training for {args.episodes} episodes = {total_timesteps:,} timesteps")
    print(f"Each episode has {EPISODE_LENGTH} steps (768 seconds at 0.25s per step)")
else:
    args.episodes = 10
    total_timesteps = args.episodes * EPISODE_LENGTH
    print(f"Default: Training for {args.episodes} episodes = {total_timesteps:,} timesteps")

# ────────────────────────────────────────────────────────────────
# 1. Import the appropriate backend
# ────────────────────────────────────────────────────────────────
if args.backend == 'python':
    # Use Python simulator
    try:
        from backbone import build, get_link_stats, set_links, get_global_rx, measure_delay, core
        ctrl = type('ctrl', (), {
            'build': build,
            'get_link_stats': get_link_stats,
            'set_links': set_links,
            'get_global_rx': get_global_rx,
            'measure_delay': measure_delay
        })
        print("Using Python simulator backend")
    except ImportError:
        print("Error: Python simulator (backbone.py) not found or has errors")
        sys.exit(1)
else:
    # Use NS-3 C++ bindings
    try:
        # Put the *Python* bindings directory on sys.path
        root = pathlib.Path(__file__).resolve().parents[2]          # …/ns-3-dev
        py_bind_dir = root / "build" / "bindings" / "python"
        if str(py_bind_dir) not in sys.path:
            sys.path.insert(0, str(py_bind_dir))

        lib_dir = root / "build" / "lib"
        if str(lib_dir) not in sys.path:
            sys.path.insert(0, str(lib_dir))

        from ns import ns                  
        import ns3_backbone_ctrl as ctrl       # our custom C++ extension
        print("Using NS-3 C++ backend")
    except ImportError:
        print("Error: NS-3 C++ bindings not found. Make sure you're running in NS-3 environment.")
        sys.exit(1)

# Now import the environment that will use whichever backend we loaded
from rl_env import EnergyRoutingEnv

# ────────────────────────────────────────────────────────────────
# 2. Import visualization if available
# ────────────────────────────────────────────────────────────────
try:
    from vis import TrainingVisualizer
    has_visualization = True
except ImportError:
    has_visualization = False
    print("Warning: Visualization module not found. Training will run without visualization.")

# ────────────────────────────────────────────────────────────────
# 3. Define neural network architecture and callbacks
# ────────────────────────────────────────────────────────────────
class NetworkFeatureExtractor(nn.Module):
    def __init__(self, observation_space, features_dim=256):
        super().__init__()
        # Input shape: (n_links, 7)
        n_links = observation_space.shape[0]
        feature_dim = observation_space.shape[1]
        self.features_dim = features_dim
        
        # Process each link with a small network first
        self.link_encoder = nn.Sequential(
            nn.Linear(feature_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU()
        )
        
        # Simple attention mechanism (no LSTM)
        self.attention = nn.Sequential(
            nn.Linear(32, 1),
            nn.Softmax(dim=1)
        )
        
        # Global network features
        self.global_net = nn.Sequential(
            nn.Linear(32, 128),
            nn.ReLU(),
            nn.Linear(128, features_dim)
        )
    
    def forward(self, observations):
        batch_size = observations.shape[0]
        n_links = observations.shape[1]
        
        # Reshape to process each link
        flat_obs = observations.view(-1, observations.shape[2])
        
        # Process each link
        link_features = self.link_encoder(flat_obs)
        link_features = link_features.view(batch_size, n_links, -1)
        
        # Apply attention
        attention_weights = self.attention(link_features)
        weighted_features = link_features * attention_weights
        
        # Sum across links (weighted by attention)
        global_features = weighted_features.sum(dim=1)
        
        return self.global_net(global_features)

class EnhancedNetworkPolicy(ActorCriticPolicy):
    def __init__(self, observation_space, action_space, lr_schedule, *args, **kwargs):
        super().__init__(
            observation_space,
            action_space,
            lr_schedule,
            *args,
            **kwargs,
            features_extractor_class=NetworkFeatureExtractor,
            features_extractor_kwargs=dict(features_dim=256),
        )

class ProgressBarCallback(BaseCallback):
    """
    Display training progress with a tqdm progress bar
    """
    def __init__(self, total_timesteps):
        super().__init__()
        self.pbar = None
        self.total_timesteps = total_timesteps
        
    def _init_callback(self):
        self.pbar = tqdm(total=self.total_timesteps, desc="Training Progress")

    def _on_step(self):
        self.pbar.update(1)
        return True
        
    def _on_training_end(self):
        self.pbar.close()
        self.pbar = None

class ActionPlottingCallback(BaseCallback):
    """
    Callback for tracking and plotting RL model action parameters during training
    """
    def __init__(self, plot_freq=100, save_dir='./action_plots/', verbose=1):
        super().__init__(verbose)
        self.plot_freq = plot_freq
        self.save_dir = save_dir
        self.action_history = {
            'timesteps': [],
            'bufLow_raw': [],
            'utilHi_raw': [],
            'utilCap_raw': [],
            'bufLow_mapped': [],
            'utilHi_mapped': [],
            'utilCap_mapped': [],
            'episode': []
        }
        self.current_episode = 0
        self.episode_start_step = 0
        
        # Create save directory with error handling
        try:
            os.makedirs(save_dir, exist_ok=True)
        except PermissionError:
            print(f"Warning: Permission denied for action plots directory: {save_dir}")
            print("Action plotting will be disabled.")
            self.has_matplotlib = False
        except Exception as e:
            print(f"Warning: Could not create action plots directory: {e}")
            print("Action plotting will be disabled.")
            self.has_matplotlib = False
        
        # Import matplotlib here to avoid issues if not available
        try:
            import matplotlib.pyplot as plt
            self.plt = plt
            self.has_matplotlib = True
        except ImportError:
            self.has_matplotlib = False
            print("Warning: matplotlib not available. Action plotting disabled.")
    
    def _init_callback(self):
        self.episode_start_step = self.n_calls
        if self.verbose > 0:
            print(f"Action plotting callback initialized. Will plot every {self.plot_freq} steps.")
    
    def _on_step(self):
        # Track episode changes
        if hasattr(self, 'locals') and 'dones' in self.locals:
            dones = self.locals['dones']
            if any(dones):
                self.current_episode += 1
        
        # Get the action from the current step
        if hasattr(self, 'locals') and 'actions' in self.locals:
            actions = self.locals['actions']
            if actions is not None and len(actions) > 0:
                action = actions[0]  # Take first action if vectorized
                
                # Store raw actions (0-1 range)
                self.action_history['timesteps'].append(self.n_calls)
                self.action_history['bufLow_raw'].append(float(action[0]))
                self.action_history['utilHi_raw'].append(float(action[1]))
                self.action_history['utilCap_raw'].append(float(action[2]))
                self.action_history['episode'].append(self.current_episode)
                
                # Calculate mapped actions (actual threshold values)
                bufLow_mapped = float(action[0]) * 0.50  # 0.00 - 0.50
                utilHi_mapped = 0.30 + float(action[1]) * 0.50  # 0.30 - 0.80
                utilCap_mapped = 0.60 + float(action[2]) * 0.40  # 0.60 - 1.00
                
                self.action_history['bufLow_mapped'].append(bufLow_mapped)
                self.action_history['utilHi_mapped'].append(utilHi_mapped)
                self.action_history['utilCap_mapped'].append(utilCap_mapped)
        
        # Plot actions at specified frequency
        if self.n_calls % self.plot_freq == 0 and self.has_matplotlib:
            self._plot_actions()
            
        return True
    
    def _plot_actions(self):
        """Create comprehensive action plots"""
        if len(self.action_history['timesteps']) == 0:
            return
            
        # Create figure with subplots
        fig, axes = self.plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'RL Model Action Parameters Evolution (Step {self.n_calls})', fontsize=16)
        
        timesteps = self.action_history['timesteps']
        
        # Plot 1: Raw actions (0-1 range)
        axes[0, 0].plot(timesteps, self.action_history['bufLow_raw'], 
                       label='bufLow (raw)', color='blue', alpha=0.7)
        axes[0, 0].plot(timesteps, self.action_history['utilHi_raw'], 
                       label='utilHi (raw)', color='red', alpha=0.7)
        axes[0, 0].plot(timesteps, self.action_history['utilCap_raw'], 
                       label='utilCap (raw)', color='green', alpha=0.7)
        axes[0, 0].set_title('Raw Action Values (0-1 Range)')
        axes[0, 0].set_xlabel('Training Steps')
        axes[0, 0].set_ylabel('Action Value')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].set_ylim(0, 1)
        
        # Plot 2: Mapped actions (actual threshold values)
        axes[0, 1].plot(timesteps, self.action_history['bufLow_mapped'], 
                       label='bufLow (0.00-0.50)', color='blue', linewidth=2)
        axes[0, 1].plot(timesteps, self.action_history['utilHi_mapped'], 
                       label='utilHi (0.30-0.80)', color='red', linewidth=2)
        axes[0, 1].plot(timesteps, self.action_history['utilCap_mapped'], 
                       label='utilCap (0.60-1.00)', color='green', linewidth=2)
        axes[0, 1].set_title('Mapped Threshold Values')
        axes[0, 1].set_xlabel('Training Steps')
        axes[0, 1].set_ylabel('Threshold Value')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Action distribution over episodes
        if len(set(self.action_history['episode'])) > 1:
            episode_data = {}
            for i, ep in enumerate(self.action_history['episode']):
                if ep not in episode_data:
                    episode_data[ep] = {'bufLow': [], 'utilHi': [], 'utilCap': []}
                episode_data[ep]['bufLow'].append(self.action_history['bufLow_mapped'][i])
                episode_data[ep]['utilHi'].append(self.action_history['utilHi_mapped'][i])
                episode_data[ep]['utilCap'].append(self.action_history['utilCap_mapped'][i])
            
            episodes = sorted(episode_data.keys())
            bufLow_means = [np.mean(episode_data[ep]['bufLow']) for ep in episodes]
            utilHi_means = [np.mean(episode_data[ep]['utilHi']) for ep in episodes]
            utilCap_means = [np.mean(episode_data[ep]['utilCap']) for ep in episodes]
            
            axes[1, 0].plot(episodes, bufLow_means, 'o-', label='bufLow', color='blue')
            axes[1, 0].plot(episodes, utilHi_means, 's-', label='utilHi', color='red')
            axes[1, 0].plot(episodes, utilCap_means, '^-', label='utilCap', color='green')
            axes[1, 0].set_title('Average Threshold Values per Episode')
            axes[1, 0].set_xlabel('Episode')
            axes[1, 0].set_ylabel('Average Threshold Value')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 4: Action correlation heatmap
        if len(timesteps) > 10:
            # Calculate rolling correlation between actions
            window_size = min(50, len(timesteps) // 4)
            bufLow_utilHi_corr = []
            bufLow_utilCap_corr = []
            utilHi_utilCap_corr = []
            
            for i in range(window_size, len(timesteps)):
                bufLow_window = self.action_history['bufLow_mapped'][i-window_size:i]
                utilHi_window = self.action_history['utilHi_mapped'][i-window_size:i]
                utilCap_window = self.action_history['utilCap_mapped'][i-window_size:i]
                
                bufLow_utilHi_corr.append(np.corrcoef(bufLow_window, utilHi_window)[0, 1])
                bufLow_utilCap_corr.append(np.corrcoef(bufLow_window, utilCap_window)[0, 1])
                utilHi_utilCap_corr.append(np.corrcoef(utilHi_window, utilCap_window)[0, 1])
            
            if len(bufLow_utilHi_corr) > 0:
                corr_timesteps = timesteps[window_size:]
                axes[1, 1].plot(corr_timesteps, bufLow_utilHi_corr, 
                               label='bufLow vs utilHi', alpha=0.7)
                axes[1, 1].plot(corr_timesteps, bufLow_utilCap_corr, 
                               label='bufLow vs utilCap', alpha=0.7)
                axes[1, 1].plot(corr_timesteps, utilHi_utilCap_corr, 
                               label='utilHi vs utilCap', alpha=0.7)
                axes[1, 1].set_title(f'Action Correlation (Window: {window_size} steps)')
                axes[1, 1].set_xlabel('Training Steps')
                axes[1, 1].set_ylabel('Correlation Coefficient')
                axes[1, 1].legend()
                axes[1, 1].grid(True, alpha=0.3)
                axes[1, 1].set_ylim(-1, 1)
        
        self.plt.tight_layout()
        
        # Save plot
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(self.save_dir, f"action_evolution_step_{self.n_calls}_{timestamp}.png")
        self.plt.savefig(filename, dpi=150, bbox_inches='tight')
        
        if self.verbose > 0:
            print(f"📈 Action plot saved: {filename}")
        
        self.plt.close(fig)
    
    def _on_training_end(self):
        """Create final comprehensive action analysis"""
        if self.has_matplotlib and len(self.action_history['timesteps']) > 0:
            self._plot_final_analysis()
    
    def _plot_final_analysis(self):
        """Create final comprehensive action analysis plot"""
        fig, axes = self.plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Final RL Model Action Analysis', fontsize=16)
        
        timesteps = self.action_history['timesteps']
        
        # Plot 1: Complete action evolution
        axes[0, 0].plot(timesteps, self.action_history['bufLow_mapped'], 
                       label='bufLow', color='blue', linewidth=1.5)
        axes[0, 0].plot(timesteps, self.action_history['utilHi_mapped'], 
                       label='utilHi', color='red', linewidth=1.5)
        axes[0, 0].plot(timesteps, self.action_history['utilCap_mapped'], 
                       label='utilCap', color='green', linewidth=1.5)
        axes[0, 0].set_title('Complete Action Evolution')
        axes[0, 0].set_xlabel('Training Steps')
        axes[0, 0].set_ylabel('Threshold Value')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Action histograms
        axes[0, 1].hist(self.action_history['bufLow_mapped'], bins=30, alpha=0.7, 
                       label='bufLow', color='blue', density=True)
        axes[0, 1].hist(self.action_history['utilHi_mapped'], bins=30, alpha=0.7, 
                       label='utilHi', color='red', density=True)
        axes[0, 1].hist(self.action_history['utilCap_mapped'], bins=30, alpha=0.7, 
                       label='utilCap', color='green', density=True)
        axes[0, 1].set_title('Action Value Distribution')
        axes[0, 1].set_xlabel('Threshold Value')
        axes[0, 1].set_ylabel('Density')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Action statistics over time (rolling mean)
        window_size = min(100, len(timesteps) // 10)
        if len(timesteps) > window_size:
            bufLow_rolling = [np.mean(self.action_history['bufLow_mapped'][i:i+window_size]) 
                             for i in range(len(timesteps) - window_size)]
            utilHi_rolling = [np.mean(self.action_history['utilHi_mapped'][i:i+window_size]) 
                             for i in range(len(timesteps) - window_size)]
            utilCap_rolling = [np.mean(self.action_history['utilCap_mapped'][i:i+window_size]) 
                              for i in range(len(timesteps) - window_size)]
            
            rolling_timesteps = timesteps[window_size:]
            axes[0, 2].plot(rolling_timesteps, bufLow_rolling, label='bufLow', color='blue')
            axes[0, 2].plot(rolling_timesteps, utilHi_rolling, label='utilHi', color='red')
            axes[0, 2].plot(rolling_timesteps, utilCap_rolling, label='utilCap', color='green')
            axes[0, 2].set_title(f'Rolling Mean (Window: {window_size})')
            axes[0, 2].set_xlabel('Training Steps')
            axes[0, 2].set_ylabel('Rolling Mean')
            axes[0, 2].legend()
            axes[0, 2].grid(True, alpha=0.3)
        
        # Plot 4: Action scatter plots
        axes[1, 0].scatter(self.action_history['bufLow_mapped'], self.action_history['utilHi_mapped'], 
                          alpha=0.6, s=10)
        axes[1, 0].set_xlabel('bufLow')
        axes[1, 0].set_ylabel('utilHi')
        axes[1, 0].set_title('bufLow vs utilHi')
        axes[1, 0].grid(True, alpha=0.3)
        
        axes[1, 1].scatter(self.action_history['bufLow_mapped'], self.action_history['utilCap_mapped'], 
                          alpha=0.6, s=10)
        axes[1, 1].set_xlabel('bufLow')
        axes[1, 1].set_ylabel('utilCap')
        axes[1, 1].set_title('bufLow vs utilCap')
        axes[1, 1].grid(True, alpha=0.3)
        
        axes[1, 2].scatter(self.action_history['utilHi_mapped'], self.action_history['utilCap_mapped'], 
                          alpha=0.6, s=10)
        axes[1, 2].set_xlabel('utilHi')
        axes[1, 2].set_ylabel('utilCap')
        axes[1, 2].set_title('utilHi vs utilCap')
        axes[1, 2].grid(True, alpha=0.3)
        
        self.plt.tight_layout()
        
        # Save final analysis
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(self.save_dir, f"final_action_analysis_{timestamp}.png")
        self.plt.savefig(filename, dpi=150, bbox_inches='tight')
        
        if self.verbose > 0:
            print(f"📊 Final action analysis saved: {filename}")
        
        self.plt.close(fig)
        
        # Save action history data
        import json
        data_filename = os.path.join(self.save_dir, f"action_history_{timestamp}.json")
        with open(data_filename, 'w') as f:
            json.dump(self.action_history, f, indent=2)
        
        if self.verbose > 0:
            print(f"💾 Action history data saved: {data_filename}")

class EvaluationCheckpointCallback(BaseCallback):
    """
    Callback for saving model checkpoints and running periodic evaluations
    """
    def __init__(self, checkpoint_freq=10000, save_path='./checkpoints/', 
                 eval_freq=20000, n_eval_episodes=5, deterministic=True, verbose=1, metrics_plotter=None):
        super().__init__(verbose)
        self.checkpoint_freq = checkpoint_freq
        self.save_path = save_path
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.deterministic = deterministic
        self.metrics_plotter = metrics_plotter
        
        # Create checkpoint directory if it doesn't exist
        os.makedirs(save_path, exist_ok=True)
        
    def _init_callback(self):
        # Create timestamp at the start of training
        self.start_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        
    def _on_step(self):
        # Log training metrics to plotter every 200 steps to capture learning progress
        if self.metrics_plotter and self.n_calls % 200 == 0:
            training_metrics = {}
            
            # Get metrics from the training environment's info if available
            if hasattr(self, 'training_env') and self.training_env:
                try:
                    # Try to get recent episode info from the environment
                    if hasattr(self.training_env, 'get_attr'):
                        ep_info_buffers = self.training_env.get_attr('_episode_returns')
                        if ep_info_buffers and len(ep_info_buffers) > 0:
                            recent_returns = ep_info_buffers[0][-10:] if len(ep_info_buffers[0]) > 0 else []
                            if recent_returns:
                                training_metrics['reward'] = sum(recent_returns) / len(recent_returns)
                except:
                    pass
            
            # Get loss values from the model's logger
            if hasattr(self.model, 'logger') and self.model.logger is not None:
                logger = self.model.logger
                if hasattr(logger, 'name_to_value') and logger.name_to_value:
                    for key, value in logger.name_to_value.items():
                        if 'train/loss' in key:
                            training_metrics['loss'] = value
                        elif 'train/value_loss' in key:
                            training_metrics['value_loss'] = value
                        elif 'train/policy_gradient_loss' in key:
                            training_metrics['policy_gradient_loss'] = value
                        elif 'rollout/ep_rew_mean' in key:
                            training_metrics['reward'] = value
            
            # Log metrics if we have any
            if training_metrics:
                self.metrics_plotter.log_training_metrics(self.n_calls, training_metrics)
                print(f"📊 Training metrics at step {self.n_calls}: {training_metrics}")
        
        # Save checkpoint at specified frequency
        if self.n_calls % self.checkpoint_freq == 0:
            checkpoint_path = os.path.join(
                self.save_path, 
                f"checkpoint_{self.n_calls}_steps_{self.start_time}.zip"
            )
            self.model.save(checkpoint_path)
            if self.verbose > 0:
                print(f"Saved checkpoint to {checkpoint_path}")
                
        # Run evaluation episodes at specified frequency
        if self.n_calls % self.eval_freq == 0:
            self._run_evaluation()
            
        return True
    
    def _run_evaluation(self):
        """Run evaluation episodes and log metrics"""
        print(f"\n{'='*20} Running evaluation at step {self.n_calls} {'='*20}")
        
        # Get the training environment from the model
        training_env = self.model.get_env()
        
        # Clone current environment for evaluation
        try:
            # Try to clone environment if method exists
            eval_env = training_env.env_method("clone", indices=[0])[0]
            print("Successfully created evaluation environment clone")
        except (AttributeError, NotImplementedError, IndexError) as e:
            # Fallback: Use the first environment from the vectorized env
            print(f"Warning: Environment cloning failed ({e}). Using training environment for evaluation.")
            try:
                eval_env = training_env.envs[0]
            except (AttributeError, IndexError):
                # Last resort: use the training environment directly
                eval_env = training_env
                print("Using training environment directly for evaluation")
        
        # Run evaluation episodes
        episode_rewards = []
        episode_energy = []
        episode_delay = []
        episode_throughput = []
        
        print(f"Running {self.n_eval_episodes} evaluation episodes...")
        
        for i in range(self.n_eval_episodes):
            try:
                obs, _ = eval_env.reset()
                done = False
                episode_reward = 0
                step_energy = []
                step_delay = []
                step_throughput = []
                step_count = 0
                
                while not done and step_count < 100:  # Prevent infinite loops
                    action, _ = self.model.predict(obs, deterministic=self.deterministic)
                    obs, reward, terminated, truncated, info = eval_env.step(action)
                    done = terminated or truncated
                    episode_reward += reward
                    step_count += 1
                    
                    # Store metrics
                    step_energy.append(info.get('energy', 0))
                    step_delay.append(info.get('delay', 0))
                    step_throughput.append(info.get('throughput', 0))
                
                print(f"  Episode {i+1}: {step_count} steps, reward={episode_reward:.2f}")
                
            except Exception as e:
                print(f"  Episode {i+1} failed: {e}")
                episode_reward = -1000  # Penalty for failed episodes
                step_energy = [1.0]  # High energy usage
                step_delay = [1000.0]  # High delay
                step_throughput = [0.0]  # No throughput
            
            episode_rewards.append(episode_reward)
            episode_energy.append(sum(step_energy) / len(step_energy) if step_energy else 1.0)
            episode_delay.append(sum(step_delay) / len(step_delay) if step_delay else 1000.0)
            episode_throughput.append(sum(step_throughput) / len(step_throughput) if step_throughput else 0.0)
            
        # Log evaluation metrics
        mean_reward = sum(episode_rewards) / len(episode_rewards)
        mean_energy = sum(episode_energy) / len(episode_energy)
        mean_delay = sum(episode_delay) / len(episode_delay)
        mean_throughput = sum(episode_throughput) / len(episode_throughput)
        
        print(f"Evaluation over {self.n_eval_episodes} episodes:")
        print(f"  Mean reward: {mean_reward:.2f}")
        print(f"  Mean energy usage: {mean_energy:.2f}")
        print(f"  Mean delay: {mean_delay:.2f} ms")
        print(f"  Mean throughput: {mean_throughput:.2f} Mbps")
        print(f"{'='*60}\n")
        
        # Log to tensorboard if available
        if hasattr(self.model, "logger") and self.model.logger:
            self.model.logger.record("eval/mean_reward", mean_reward)
            self.model.logger.record("eval/mean_energy", mean_energy)
            self.model.logger.record("eval/mean_delay", mean_delay)
            self.model.logger.record("eval/mean_throughput", mean_throughput)
        
        # Log evaluation metrics to plotter
        if self.metrics_plotter:
            eval_metrics = {
                'reward': mean_reward,
                'energy_saving': 1.0 - mean_energy,  # Convert energy usage to energy saving
                'delay': mean_delay,
                'throughput': mean_throughput
            }
            self.metrics_plotter.log_eval_metrics(self.n_calls, eval_metrics)
            
            # Generate and save plots
            self.metrics_plotter.plot_training_curves(show=False)

# Visualization callback (if available)
if has_visualization:
    class VisualizationCallback(BaseCallback):
        """
        Callback for visualizing training progress
        """
        def __init__(self, verbose=0):
            super().__init__(verbose)
            self.visualizer = None
            self.episode_start = 0
            self.current_step = 0
            
        def _init_callback(self):
            self.visualizer = TrainingVisualizer(log_dir="./training_visualizations")
            
        def _on_step(self):
            # Get current environment
            env = self.training_env.envs[0]
            
            # Extract info from last step
            info = env.get_last_info() if hasattr(env, 'get_last_info') else {}
            
            # If info doesn't have a get_last_info method, try to get from locals
            if not info and hasattr(self, 'locals'):
                info = self.locals.get('infos', [{}])[0]
            
            # Log step data
            self.visualizer.log_step(
                step=self.current_step - self.episode_start,
                energy_saving=info.get('energy_saving', 0),
                throughput=info.get('throughput', 0),
                delay=info.get('delay', 0),
                reward=info.get('reward', 0) if 'reward' in info else self.locals.get('rewards', [0])[0]
            )
            
            # Check if episode is done
            dones = self.locals.get('dones', [False])
            if any(dones):
                self.visualizer.end_episode()
                self.episode_start = self.current_step + 1
                
            self.current_step += 1
            return True

def validate_model(model, env, n_episodes=10):
    """
    Run validation episodes on a trained model
    
    :param model: Trained model
    :param env: Environment to validate on
    :param n_episodes: Number of validation episodes
    :return: Dict with validation metrics
    """
    print(f"\n{'='*20} Final Validation {'='*20}")
    
    # Use visualization if available
    val_visualizer = None
    if has_visualization:
        try:
            val_visualizer = TrainingVisualizer(log_dir="./validation_visualizations")
        except Exception as e:
            print(f"Warning: Could not initialize validation visualizer: {e}")
            val_visualizer = None
    
    # Statistics tracking
    episode_rewards = []
    episode_lengths = []
    episode_energy_savings = []
    episode_delays = []
    episode_norm_delays = []
    episode_throughputs = []
    
    # Run validation episodes
    for i in range(n_episodes):
        # Create a fresh environment clone for each episode (like evaluation process)
        try:
            # Clone the environment to get a fresh simulation state
            episode_env = env.clone()
            print(f"Episode {i+1}: Created fresh environment clone")
        except (AttributeError, NotImplementedError) as e:
            # Fallback: use the original environment but force new traffic schedule
            episode_env = env
            # Force generation of new traffic schedule for this episode
            if hasattr(env, 'unwrapped') and hasattr(env.unwrapped, 'is_validation'):
                env.unwrapped.is_validation = True
            print(f"Episode {i+1}: Using original environment with fresh traffic")
        
        obs, _ = episode_env.reset()
        
        # Debug: Check initial link states after reset
        initial_stats = ctrl.get_link_stats()
        initial_active = sum(1 for _, _, up in initial_stats if up)
        print(f"  Episode {i+1} initial state: {initial_active}/50 links active")
        
        done = False
        episode_reward = 0
        episode_length = 0
        episode_energy = []
        episode_delay = []
        episode_norm_delay = []
        episode_throughput = []
        
        while not done:
            # Use deterministic actions for consistent evaluation
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = episode_env.step(action)
            
            done = terminated or truncated
            episode_reward += reward
            episode_length += 1
            
            # Log step for visualization
            if val_visualizer:
                val_visualizer.log_step(
                    step=episode_length,
                    energy_saving=info.get('energy_saving', 0),
                    throughput=info.get('throughput', 0),
                    delay=info.get('delay', 0),
                    reward=reward
                )
                
            # Store per-step metrics
            episode_energy.append(info.get('energy_saving', 0))
            episode_delay.append(info.get('delay', 0))
            episode_norm_delay.append(info.get('normalized_delay', 1.0))
            episode_throughput.append(info.get('throughput', 0))
            
            # Debug: Print energy info every 50 steps
            if episode_length % 50 == 0:
                # Use the environment's energy calculation instead of calculating directly
                energy_usage = episode_env._energy()
                energy_saving = 1.0 - energy_usage
                stats = ctrl.get_link_stats()
                active_links = sum(1 for _, _, up in stats if up)
                print(f"  Step {episode_length}: energy_saving={energy_saving:.3f}, "
                      f"energy={energy_usage:.3f}, "
                      f"active_links={active_links}/50")
        
        # Record episode stats
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        episode_energy_savings.append(sum(episode_energy) / len(episode_energy))
        episode_delays.append(sum(episode_delay) / len(episode_delay))
        episode_norm_delays.append(sum(episode_norm_delay) / len(episode_norm_delay))
        episode_throughputs.append(sum(episode_throughput) / len(episode_throughput))
        
        if val_visualizer:
            try:
                val_visualizer.end_episode()
            except Exception as e:
                print(f"Warning: Could not save episode visualization: {e}")
            
        print(f"Episode {i+1}: Reward={episode_reward:.2f}, Energy Saving={episode_energy_savings[-1]:.2f}, "
              f"Norm Delay={episode_norm_delays[-1]:.2f}, Throughput={episode_throughputs[-1]:.2f} Mbps")
    
    # Compute aggregate statistics
    mean_reward = sum(episode_rewards) / len(episode_rewards)
    mean_energy_saving = sum(episode_energy_savings) / len(episode_energy_savings)
    mean_delay = sum(episode_delays) / len(episode_delays)
    mean_norm_delay = sum(episode_norm_delays) / len(episode_norm_delays)
    mean_throughput = sum(episode_throughputs) / len(episode_throughputs)
    
    print(f"\nValidation Results ({n_episodes} episodes):")
    print(f"  Mean reward: {mean_reward:.2f}")
    print(f"  Mean energy saving: {mean_energy_saving:.2f} ({mean_energy_saving*100:.1f}%)")
    print(f"  Mean delay: {mean_delay:.2f} ms")
    print(f"  Mean normalized delay: {mean_norm_delay:.2f}x baseline")
    print(f"  Mean throughput: {mean_throughput:.2f} Mbps")
    print(f"{'='*60}\n")
    
    return {
        'mean_reward': mean_reward,
        'mean_energy_saving': mean_energy_saving,
        'mean_delay': mean_delay,
        'mean_norm_delay': mean_norm_delay,
        'mean_throughput': mean_throughput
    }

# ────────────────────────────────────────────────────────────────
# 4. Main execution
# ────────────────────────────────────────────────────────────────
def main():
    # Build the backbone and get list of (u,v) link-indices
    print("Building network topology...")
    pairs = ctrl.build()
    print(f"Created network with {len(pairs)} node pairs")

    # Create the environment
    print("Initializing environment...")
    env = EnergyRoutingEnv(step_t=0.25, sim_t=768.0, pairs=pairs, history_length=5)
    print(f"Environment initialized with {env.link_count()} links")

    # Setup device
    device = "cuda" if th.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Create checkpoint directories with backend name
    checkpoint_dir = f"./checkpoints_{args.backend}/"
    try:
        os.makedirs(checkpoint_dir, exist_ok=True)
    except PermissionError:
        print("Warning: Permission denied for checkpoint directory. Using current directory.")
        checkpoint_dir = f"./checkpoints_{args.backend}_{timestamp}/"
        os.makedirs(checkpoint_dir, exist_ok=True)
    except Exception as e:
        print(f"Warning: Could not create checkpoint directory: {e}. Using current directory.")
        checkpoint_dir = f"./checkpoints_{args.backend}_{timestamp}/"
        os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Create model
    model = PPO(
        EnhancedNetworkPolicy,
        env,
        verbose=1,
        device=device,
        learning_rate=1e-4,
        tensorboard_log=f"./tensorboard_logs_{args.backend}/",
        policy_kwargs=dict(
            net_arch=[64, 64],
            activation_fn=nn.ReLU
        ),
        n_steps=1024,
        batch_size=64,
    )

    # Initialize metrics plotter
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Create directories with error handling
    try:
        os.makedirs("./training_plots", exist_ok=True)
        metrics_plotter = TrainingMetricsPlotter(save_dir=f"./training_plots/{timestamp}")
    except PermissionError:
        print("Warning: Permission denied for training_plots directory. Using current directory.")
        metrics_plotter = TrainingMetricsPlotter(save_dir=f"./training_plots_{timestamp}")
    except Exception as e:
        print(f"Warning: Could not create training plots directory: {e}. Using current directory.")
        metrics_plotter = TrainingMetricsPlotter(save_dir=f"./training_plots_{timestamp}")

    # Setup callbacks
    callbacks = []
    
    # Add checkpoint/evaluation callback
    checkpoint_callback = EvaluationCheckpointCallback(
        checkpoint_freq=args.checkpoint_freq,
        save_path=checkpoint_dir,
        eval_freq=args.eval_freq,
        n_eval_episodes=1,  # Reduced from 3 to 1 for faster training
        metrics_plotter=metrics_plotter
    )
    callbacks.append(checkpoint_callback)
    
    # Add progress bar if not disabled
    if not args.no_progress:
        progress_callback = ProgressBarCallback(total_timesteps)
        callbacks.append(progress_callback)
    
    # Add visualization if available
    if has_visualization:
        vis_callback = VisualizationCallback()
        callbacks.append(vis_callback)
    
    # Add action plotting callback
    try:
        action_plot_callback = ActionPlottingCallback(
            plot_freq=args.action_plot_freq, 
            save_dir=f"./action_plots_{timestamp}"
        )
        callbacks.append(action_plot_callback)
    except Exception as e:
        print(f"Warning: Could not initialize action plotting callback: {e}")
        print("Training will continue without action plotting.")
    
    # Combine all callbacks
    callback_list = CallbackList(callbacks)
    
    # Train the model
    print(f"Starting training for {total_timesteps:,} timesteps...")
    model.learn(total_timesteps=total_timesteps, callback=callback_list)
    
    # Save final model
    final_model_path = f"{args.backend}_model_{timestamp}"
    model.save(final_model_path)
    print(f"Final model saved as {final_model_path}")
    
    # Generate final training plots
    print("Generating final training plots...")
    metrics_plotter.plot_training_curves(show=False)
    print(f"Training plots saved to {metrics_plotter.save_dir}")
    
    # Run validation
    print("Running validation...")
    validate_model(model, env, n_episodes=args.validation_episodes)

if __name__ == "__main__":
    main()