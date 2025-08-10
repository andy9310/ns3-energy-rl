#!/usr/bin/env python3
"""
Training metrics plotter for backbone RL training.
Tracks and visualizes learning curves for loss, reward, energy saving, and delay.
"""

import matplotlib.pyplot as plt
import numpy as np
import os
from collections import defaultdict
import time

class TrainingMetricsPlotter:
    """
    Tracks and plots training metrics including loss, reward, energy saving, and delay.
    """
    def __init__(self, save_dir="./training_plots"):
        """
        Initialize metrics tracker and plotter.
        
        Args:
            save_dir: Directory to save plot images
        """
        self.save_dir = save_dir
        try:
            os.makedirs(save_dir, exist_ok=True)
        except PermissionError:
            print(f"Warning: Permission denied for training plots directory: {save_dir}")
            print("Using current directory for training plots.")
            self.save_dir = "./training_plots_current/"
            os.makedirs(self.save_dir, exist_ok=True)
        except Exception as e:
            print(f"Warning: Could not create training plots directory: {e}")
            print("Using current directory for training plots.")
            self.save_dir = "./training_plots_current/"
            os.makedirs(self.save_dir, exist_ok=True)
        
        # Initialize metrics storage
        self.metrics = defaultdict(list)
        self.timesteps = []
        self.eval_metrics = defaultdict(list)
        self.eval_timesteps = []
        
        # Style configuration
        plt.style.use('seaborn-v0_8-darkgrid')
        self.colors = {
            'reward': 'green',
            'energy_saving': 'blue',
            'delay': 'red',
            'loss': 'purple',
            'throughput': 'orange',
            'value_loss': 'brown',
            'policy_loss': 'magenta',
        }
        
        self.start_time = time.time()
        
    def log_training_metrics(self, timestep, metrics_dict):
        """
        Log training metrics at a specific timestep.
        
        Args:
            timestep: Current training timestep
            metrics_dict: Dictionary of metrics to log
        """
        self.timesteps.append(timestep)
        for key, value in metrics_dict.items():
            self.metrics[key].append(value)
    
    def log_eval_metrics(self, timestep, metrics_dict):
        """
        Log evaluation metrics at a specific timestep.
        
        Args:
            timestep: Current training timestep
            metrics_dict: Dictionary of metrics to log
        """
        self.eval_timesteps.append(timestep)
        for key, value in metrics_dict.items():
            self.eval_metrics[key].append(value)
    
    def plot_training_curves(self, show=False):
        """
        Generate and save plots for all tracked metrics.
        
        Args:
            show: Whether to display the plots interactively
        """
        if not self.timesteps:
            print("No metrics to plot yet")
            return
        
        # Create figure with multiple subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Training Metrics', fontsize=16)
        
        # Plot reward
        self._plot_metric(axes[0, 0], 'reward', 'Reward', 'Episode Reward', include_eval=True)
        
        # Plot energy saving
        self._plot_metric(axes[0, 1], 'energy_saving', 'Energy Saving', 'Energy Saving Ratio', include_eval=True)
        
        # Plot delay
        self._plot_metric(axes[1, 0], 'delay', 'Delay', 'Delay (ms)', include_eval=True)
        
        # Plot loss
        self._plot_metric(axes[1, 1], 'loss', 'Loss', 'Training Loss')
        
        # Add elapsed time to the plot
        elapsed_time = time.time() - self.start_time
        fig.text(0.5, 0.01, f'Elapsed training time: {elapsed_time:.1f} seconds', 
                 ha='center', fontsize=10)
        
        # Adjust layout and save
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        filename = os.path.join(self.save_dir, f"training_curves.png")
        plt.savefig(filename, dpi=150)
        print(f"Training curves saved to {filename}")
        
        # Show plots if requested
        if show:
            plt.show()
        else:
            plt.close(fig)
        
        # Generate additional detailed plots
        self._plot_detailed_training_metrics(show)
    
    def _plot_metric(self, ax, metric_name, title, ylabel, include_eval=False):
        """Plot a specific metric on the given axis."""
        # Plot training metric if available
        if metric_name in self.metrics and len(self.metrics[metric_name]) > 0:
            ax.plot(self.timesteps, self.metrics[metric_name], 
                    label=f'Training {title}',
                    color=self.colors.get(metric_name, 'blue'),
                    alpha=0.7)
            
        # Plot evaluation metric if available and requested
        if include_eval and metric_name in self.eval_metrics and len(self.eval_metrics[metric_name]) > 0:
            ax.scatter(self.eval_timesteps, self.eval_metrics[metric_name],
                       label=f'Evaluation {title}', 
                       color=self.colors.get(metric_name, 'blue'),
                       marker='o')
            
            # Add trendline for evaluation metrics if we have enough points
            if len(self.eval_timesteps) > 1:
                z = np.polyfit(self.eval_timesteps, self.eval_metrics[metric_name], 1)
                p = np.poly1d(z)
                ax.plot(self.eval_timesteps, p(self.eval_timesteps), 
                        linestyle='--', color=self.colors.get(metric_name, 'blue'),
                        alpha=0.5)
        
        ax.set_title(title)
        ax.set_xlabel('Timesteps')
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
    def _plot_detailed_training_metrics(self, show=False):
        """Create additional detailed plots for advanced metrics."""
        if 'value_loss' in self.metrics or 'policy_gradient_loss' in self.metrics:
            fig, axes = plt.subplots(1, 2, figsize=(15, 5))
            fig.suptitle('Detailed Training Metrics', fontsize=16)
            
            # Plot value loss if available
            if 'value_loss' in self.metrics:
                axes[0].plot(self.timesteps, self.metrics['value_loss'], 
                          color=self.colors['value_loss'])
                axes[0].set_title('Value Loss')
                axes[0].set_xlabel('Timesteps')
                axes[0].set_ylabel('Value Loss')
                axes[0].grid(True, alpha=0.3)
            
            # Plot policy gradient loss if available
            if 'policy_gradient_loss' in self.metrics:
                axes[1].plot(self.timesteps, self.metrics['policy_gradient_loss'], 
                          color=self.colors['policy_loss'])
                axes[1].set_title('Policy Gradient Loss')
                axes[1].set_xlabel('Timesteps')
                axes[1].set_ylabel('Policy Gradient Loss')
                axes[1].grid(True, alpha=0.3)
                
            plt.tight_layout(rect=[0, 0.03, 1, 0.95])
            filename = os.path.join(self.save_dir, f"detailed_metrics.png")
            plt.savefig(filename, dpi=150)
            
            if show:
                plt.show()
            else:
                plt.close(fig)
        
        # Plot throughput separately if available
        if 'throughput' in self.metrics or 'throughput' in self.eval_metrics:
            fig, ax = plt.subplots(figsize=(10, 5))
            
            if 'throughput' in self.metrics:
                ax.plot(self.timesteps, self.metrics['throughput'], 
                        label='Training Throughput',
                        color=self.colors['throughput'],
                        alpha=0.7)
                
            if 'throughput' in self.eval_metrics:
                ax.scatter(self.eval_timesteps, self.eval_metrics['throughput'],
                           label='Evaluation Throughput',
                           color=self.colors['throughput'],
                           marker='o')
                
                if len(self.eval_timesteps) > 1:
                    z = np.polyfit(self.eval_timesteps, self.eval_metrics['throughput'], 1)
                    p = np.poly1d(z)
                    ax.plot(self.eval_timesteps, p(self.eval_timesteps), 
                            linestyle='--', color=self.colors['throughput'],
                            alpha=0.5)
                    
            ax.set_title('Network Throughput')
            ax.set_xlabel('Timesteps')
            ax.set_ylabel('Throughput (Mbps)')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            filename = os.path.join(self.save_dir, f"throughput.png")
            plt.savefig(filename, dpi=150)
            
            if show:
                plt.show()
            else:
                plt.close(fig)
