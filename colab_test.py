#!/usr/bin/env python3
"""
Quick test script for Google Colab to verify everything is working
Run this before starting full training to catch any issues early.
"""

print("🧪 Testing Backbone RL Setup on Google Colab")
print("=" * 50)

# Test 1: Check dependencies
print("1. Checking dependencies...")
try:
    import torch
    import numpy as np
    import stable_baselines3
    import gymnasium as gym
    import networkx as nx
    import matplotlib.pyplot as plt
    print("   ✅ All dependencies available")
    print(f"   PyTorch: {torch.__version__}")
    print(f"   Stable-Baselines3: {stable_baselines3.__version__}")
    print(f"   CUDA: {'✅ Available' if torch.cuda.is_available() else '❌ Not available'}")
except ImportError as e:
    print(f"   ❌ Missing dependency: {e}")
    print("   Run: !pip install stable-baselines3[extra] gymnasium torch networkx matplotlib numpy tqdm")

# Test 2: Check required files
print("\n2. Checking required files...")
import os
required_files = {
    'backbone.py': 'Network simulation backend',
    'rl_env.py': 'RL environment wrapper',
    'training_plotter.py': 'Metrics plotting',
    'vis.py': 'Visualization utilities',
    'train.py': 'Main training script'
}

all_files_present = True
for filename, description in required_files.items():
    if os.path.exists(filename):
        size = os.path.getsize(filename)
        print(f"   ✅ {filename} ({size:,} bytes) - {description}")
    else:
        print(f"   ❌ {filename} - MISSING! ({description})")
        all_files_present = False

if not all_files_present:
    print("\n   📤 Please upload the missing files using the Colab file browser")

# Test 3: Try importing custom modules
print("\n3. Testing custom module imports...")
if all_files_present:
    try:
        import backbone
        print("   ✅ backbone.py imports successfully")
        
        from rl_env import EnergyRoutingEnv
        print("   ✅ rl_env.py imports successfully")
        
        from training_plotter import TrainingMetricsPlotter
        print("   ✅ training_plotter.py imports successfully")
        
        try:
            from vis import TrainingVisualizer
            print("   ✅ vis.py imports successfully")
        except ImportError:
            print("   ⚠️  vis.py import failed (optional)")
        
        print("   ✅ All imports successful!")
        
    except ImportError as e:
        print(f"   ❌ Import error: {e}")
        all_files_present = False
else:
    print("   ⏭️  Skipping imports (missing files)")

# Test 4: Quick functionality test
print("\n4. Testing basic functionality...")
if all_files_present:
    try:
        # Test backbone
        from backbone import build
        pairs = build()
        print(f"   ✅ Network topology created ({len(pairs)} pairs)")
        
        # Test environment creation
        env = EnergyRoutingEnv(step_t=0.25, sim_t=10.0, pairs=pairs, history_length=3)
        print(f"   ✅ Environment created ({env.link_count()} links)")
        
        # Test reset
        obs, _ = env.reset()
        print(f"   ✅ Environment reset (obs shape: {obs.shape})")
        
        print("   ✅ Basic functionality test passed!")
        
    except Exception as e:
        print(f"   ❌ Functionality test failed: {e}")
else:
    print("   ⏭️  Skipping functionality test (missing files)")

# Test 5: Memory and performance info
print("\n5. System information...")
if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"   🔥 GPU: {gpu_name}")
    print(f"   💾 GPU Memory: {gpu_memory:.1f} GB")
else:
    print("   🖥️  Running on CPU")

import psutil
ram_gb = psutil.virtual_memory().total / 1e9
print(f"   💾 RAM: {ram_gb:.1f} GB")

# Final recommendation
print("\n" + "=" * 50)
if all_files_present and torch.cuda.is_available():
    print("🎉 SETUP COMPLETE! Ready for training!")
    print("   Recommended command: !python train.py --backend python --episodes 5")
    print("   Expected time: ~15-20 minutes on GPU")
elif all_files_present:
    print("⚠️  SETUP MOSTLY COMPLETE - but running on CPU")
    print("   Training will be slower. Consider enabling GPU in Runtime settings.")
    print("   Recommended command: !python train.py --backend python --episodes 3")
else:
    print("❌ SETUP INCOMPLETE")
    print("   Please upload missing files and rerun this test")

print("=" * 50) 