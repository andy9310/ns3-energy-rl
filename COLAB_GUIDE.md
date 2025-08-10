# Running Backbone RL Training on Google Colab

This guide shows how to run the backbone network RL training on Google Colab without needing a virtual environment.

## Step 1: Open Google Colab

1. Go to [Google Colab](https://colab.research.google.com/)
2. Create a new notebook
3. **Important**: Enable GPU for faster training:
   - Go to `Runtime` → `Change runtime type`
   - Set `Hardware accelerator` to `GPU` (T4 or better)
   - Click `Save`

## Step 2: Install Dependencies

Run this in the first cell:

```python
# Install required packages
!pip install stable-baselines3[extra] gymnasium torch networkx matplotlib numpy tqdm

# Check GPU availability
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU device: {torch.cuda.get_device_name(0)}")
else:
    print("Running on CPU")
```

## Step 3: Upload Files

Upload these 5 files to Colab using the file browser on the left sidebar:

### Required Files:
- `backbone.py` - Network simulation backend
- `rl_env.py` - RL environment wrapper  
- `training_plotter.py` - Metrics plotting
- `vis.py` - Visualization utilities
- `train.py` - Main training script

### Optional Files:
- `requirements.txt` - For reference
- `README.md` - Documentation

**How to Upload:**
1. Click the folder icon 📁 in the left sidebar
2. Click the upload button 📤
3. Select and upload all 5 required Python files
4. Wait for upload to complete

## Step 4: Run Training

After uploading the files, run training in a new cell:

```python
# Quick training (5 episodes, ~15-20 minutes)
!python train.py --backend python --episodes 5

# Longer training (10 episodes, ~30-40 minutes)  
!python train.py --backend python --episodes 10

# Custom training with specific parameters
!python train.py --backend python --episodes 20 --checkpoint-freq 2000 --eval-freq 10
```

## Step 5: Monitor Progress

The training will show:
- **Real-time progress**: Step counts and episode progress
- **Network simulation**: Traffic generation and utilization
- **Evaluation results**: Periodic performance metrics
- **Training metrics**: Reward, energy usage, delay, throughput

Example output:
```
Training for 5 episodes = 15,360 timesteps
Building network topology...
Created network with 136 node pairs
Environment initialized with 25 links
Using device: cuda
Starting training...
```

## Step 6: Download Results

After training completes, download the results:

```python
# Zip and download all results
import zipfile
from google.colab import files
import os
from datetime import datetime

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
zip_filename = f"backbone_rl_results_{timestamp}.zip"

with zipfile.ZipFile(zip_filename, 'w') as zipf:
    # Add trained model
    for file in os.listdir('.'):
        if file.endswith('.zip') and 'python_model' in file:
            zipf.write(file)
    
    # Add training plots
    if os.path.exists('training_plots'):
        for root, dirs, files in os.walk('training_plots'):
            for file in files:
                file_path = os.path.join(root, file)
                zipf.write(file_path)
    
    # Add checkpoints
    if os.path.exists('checkpoints_python'):
        for root, dirs, files in os.walk('checkpoints_python'):
            for file in files:
                file_path = os.path.join(root, file)
                zipf.write(file_path)

print(f"Results packaged in: {zip_filename}")
files.download(zip_filename)
```

## Training Configuration Options

| Parameter | Description | Default | Recommended |
|-----------|-------------|---------|-------------|
| `--episodes` | Number of training episodes | 10 | 5-20 |
| `--checkpoint-freq` | Save checkpoint every N steps | 5000 | 2000-5000 |
| `--eval-freq` | Evaluate every N episodes | 20 | 5-20 |
| `--validation-episodes` | Episodes for validation | 5 | 3-5 |
| `--action-plot-freq` | Plot actions every N steps | 100 | 100-500 |

## Expected Training Times

| Episodes | Steps | Estimated Time | 
|----------|-------|----------------|
| 5 | 15,360 | 15-20 minutes |
| 10 | 30,720 | 30-40 minutes |
| 20 | 61,440 | 60-80 minutes |

*Times are for GPU-enabled Colab (T4). CPU training will be 3-5x slower.*

## Troubleshooting

### Common Issues:

1. **Import Error**: Make sure all 5 Python files are uploaded
2. **CUDA Out of Memory**: Reduce `--episodes` or restart runtime
3. **Slow Training**: Enable GPU in runtime settings
4. **File Not Found**: Check file names match exactly (case sensitive)

### Memory Management:
```python
# Clear memory if needed
import gc
import torch
gc.collect()
torch.cuda.empty_cache()
```

### Check File Upload:
```python
# Verify all files are uploaded
import os
required_files = ['backbone.py', 'rl_env.py', 'training_plotter.py', 'vis.py', 'train.py']
for file in required_files:
    if os.path.exists(file):
        print(f"✓ {file}")
    else:
        print(f"❌ {file} - MISSING!")
```

## Success Indicators

Training is working correctly when you see:
- ✅ "Using Python simulator backend"
- ✅ "Created network with 136 node pairs" 
- ✅ "Environment initialized with 25 links"
- ✅ "Using device: cuda" (if GPU enabled)
- ✅ Network traffic generation messages
- ✅ Progress bar showing training steps
- ✅ Periodic evaluation results

## Next Steps

After successful training:
1. **Analyze Results**: Review training curves and metrics
2. **Experiment**: Try different hyperparameters
3. **Extended Training**: Run for more episodes
4. **Compare Models**: Train multiple versions and compare

Happy training! 🚀 