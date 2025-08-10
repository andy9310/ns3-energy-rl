#!/usr/bin/env python3
"""
Energy savings visualization tool for NS-3 backbone training
"""
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd

class TrainingVisualizer:
    def __init__(self, log_dir="./training_logs"):
        self.log_dir = log_dir
        self.save_enabled = True
        try:
            os.makedirs(log_dir, exist_ok=True)
            # Test write access
            test_file = os.path.join(log_dir, "test_write.tmp")
            with open(test_file, 'w') as f:
                f.write("test")
            os.remove(test_file)
        except (PermissionError, OSError) as e:
            # Silent disable - no warning messages
            self.save_enabled = False
        
        self.episode_data = []
        self.current_episode = 0
        
    def log_step(self, step, energy_saving, throughput, delay, reward):
        """Log data from a single training step"""
        self.episode_data.append({
            'step': step,
            'energy_saving': energy_saving,
            'throughput': throughput,
            'delay': delay,
            'reward': reward
        })
    
    def end_episode(self):
        """End the current episode and generate plot"""
        if not self.episode_data:
            return
            
        # Convert to DataFrame for easy plotting
        df = pd.DataFrame(self.episode_data)
        
        # Create figure with multiple subplots
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.suptitle(f'Episode {self.current_episode} Performance Metrics')
        
        # Plot energy savings over time
        axes[0, 0].plot(df['step'], df['energy_saving'], 'g-')
        axes[0, 0].set_title('Energy Savings')
        axes[0, 0].set_ylim(0, 1)
        axes[0, 0].set_xlabel('Step')
        axes[0, 0].set_ylabel('Energy Saving Ratio')
        axes[0, 0].grid(True)
        
        # Plot throughput
        axes[0, 1].plot(df['step'], df['throughput'], 'b-')
        axes[0, 1].set_title('Network Throughput')
        axes[0, 1].set_xlabel('Step')
        axes[0, 1].set_ylabel('Throughput (Mbps)')
        axes[0, 1].grid(True)
        
        # Plot delay
        axes[1, 0].plot(df['step'], df['delay'], 'r-')
        axes[1, 0].set_title('Network Delay')
        axes[1, 0].set_xlabel('Step')
        axes[1, 0].set_ylabel('Delay (ms)')
        axes[1, 0].grid(True)
        
        # Plot reward
        axes[1, 1].plot(df['step'], df['reward'], 'k-')
        axes[1, 1].set_title('RL Reward')
        axes[1, 1].set_xlabel('Step')
        axes[1, 1].set_ylabel('Reward')
        axes[1, 1].grid(True)
        
        # Save figure with error handling
        plt.tight_layout()
        if self.save_enabled:
            try:
                plt.savefig(f"{self.log_dir}/episode_{self.current_episode}.png")
                print(f"Saved episode plot: {self.log_dir}/episode_{self.current_episode}.png")
            except (PermissionError, OSError) as e:
                print(f"Warning: Cannot save episode plot: {e}")
                self.save_enabled = False  # Disable future save attempts
        plt.close()
        
        # Prepare for next episode
        self.current_episode += 1
        self.episode_data = []