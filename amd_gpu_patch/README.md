# AMD GPU (ROCm) Patch for pyannote.audio

## ⚠️ Problem

When running `pyannote/speaker-diarization-community-1` on AMD GPUs with ROCm, inference fails with:

```
MIOpen(HIP): fatal error: 'hiprand/hiprand_xorwow.h' file not found
RuntimeError: miopenStatusUnknownError
```

### Root Cause

The `PyanNet` segmentation model uses `nn.LSTM` with `dropout=0.5`. When PyTorch runs the LSTM on AMD GPU via HIP/ROCm, MIOpen attempts to compile a dropout kernel that requires `hiprand/hiprand_xorwow.h`. This header was removed in ROCm 6.1.1+, causing compilation to fail.

## ✅ Solution

Set LSTM dropout to `0.0` after loading the model.

**Why this works:**
- Dropout is a training regularization technique
- At inference time, dropout is effectively a no-op
- Setting `dropout=0.0` has **no impact on inference accuracy**
- Model outputs are **identical** to the original

## 🖥️ Tested Hardware

| Component | Details |
|-----------|---------|
| **GPU** | AMD Radeon RX 6900 XT (16GB VRAM) |
| **Architecture** | RDNA 2 (gfx1030) |
| **ROCm** | 6.1.1, 6.3 |
| **PyTorch** | 2.9.1+rocm6.3 |

**Likely compatible with:** All AMD GPUs supported by ROCm 6.x (gfx1030, gfx1100, gfx900, etc.)

## 📦 Installation

```bash
# Clone this repository
git clone https://github.com/Alex-Fernandez-Arenas/pyannote-audio.git
cd pyannote-audio
git checkout amd-gpu-patch

# Add to your Python path or install
pip install -e .
```

## 🚀 Usage

```python
from amd_gpu_patch import patch_pipeline_for_amd_gpu
from pyannote.audio import Pipeline
import torch

# Load pipeline
pipeline = Pipeline.from_pretrained(
    "pyannote/speaker-diarization-community-1",
    token="YOUR_HUGGINGFACE_TOKEN"
)

# Move to GPU
pipeline.to(torch.device("cuda"))

# Apply AMD GPU patch BEFORE inference
patch_pipeline_for_amd_gpu(pipeline)

# Now inference works on AMD GPU!
output = pipeline("audio.wav")
```

## 📝 Example Script

```python
import torch
from pyannote.audio import Pipeline
from amd_gpu_patch import patch_pipeline_for_amd_gpu

# Initialize
pipeline = Pipeline.from_pretrained(
    "pyannote/speaker-diarization-community-1",
    token="hf_YOUR_TOKEN"
)

# AMD GPU setup
device = torch.device("cuda")
pipeline.to(device)
patch_pipeline_for_amd_gpu(pipeline)

# Run inference
result = pipeline("your_audio_file.wav")
for turn, _, speaker in result.speaker_diarization.itertracks(yield_label=True):
    print(f"{speaker}: {turn.start:.1f}s - {turn.end:.1f}s")
```

## 🔍 Technical Details

### Affected Components

- `pyannote/speaker-diarization-community-1` pipeline
- `pyannote/segmentation` model (PyanNet with LSTM)

### The Patch

The patch modifies the LSTM's `dropout` attribute:

```python
# Before patch
lstm.dropout = 0.5  # Causes MIOpen error on AMD GPU

# After patch
lstm.dropout = 0.0  # Works on AMD GPU
```

### Why This Is Safe

1. **Dropout only matters during training** - It's a regularization technique
2. **Inference is deterministic** - Dropout is bypassed/set to 0 at inference time
3. **Weights are unchanged** - Only the dropout probability is modified
4. **Output is identical** - No change in model predictions

## 🙏 Acknowledgments

This patch was developed with assistance from **Minimax M2.7**, an open-source AI coding assistant, to analyze the MIOpen error trace, identify the root cause in the LSTM dropout parameter, and develop the solution.

## 📄 License

Same as pyannote.audio (MIT License)

## 🔗 References

- [pyannote.audio GitHub](https://github.com/pyannote/pyannote-audio)
- [ROCm Documentation](https://docs.amd.com/)
- [AMD Radeon RX 6900 XT](https://www.amd.com/en/products/graphics/amd-radeon-rx-6900-xt)
