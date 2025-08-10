#!/usr/bin/env python3
"""
Google Colab setup script for Backbone RL Training
Run this in a Colab cell to set up the environment and start training.
"""

# Cell 1: Install Dependencies
print("Installing required packages...")
import subprocess
import sys

def install_package(package):
    subprocess.check_call([sys.executable, "-m", "pip", "install", package])

# Install required packages
packages = [
    "stable-baselines3[extra]",
    "gymnasium", 
    "torch",
    "networkx",
    "matplotlib",
    "numpy",
    "tqdm"
]

for package in packages:
    try:
        install_package(package)
        print(f"✓ Installed {package}")
    except Exception as e:
        print(f"❌ Failed to install {package}: {e}")

print("\n" + "="*50)
print("Dependencies installation complete!")
print("="*50)

# Cell 2: Upload Files Instructions
print("""
NEXT STEPS:
1. Upload the following files to Colab using the file browser:
   - backbone.py
   - rl_env.py  
   - training_plotter.py
   - vis.py
   - train.py

2. Then run the training with:
   !python train.py --backend python --episodes 5
""")

# Cell 3: Check GPU availability
import torch
print(f"\nPyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU device: {torch.cuda.get_device_name(0)}")
    print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
else:
    print("Running on CPU") 