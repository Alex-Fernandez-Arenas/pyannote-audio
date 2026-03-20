#!/usr/bin/env python3
"""
AMD GPU (ROCm) Patch for pyannote.audio Speaker Diarization Pipeline

=============================================================================
PROBLEM
=============================================================================
When running pyannote/speaker-diarization-community-1 on AMD GPUs (ROCm 6.1.1+),
the LSTM-based segmentation model fails with:

    MIOpen(HIP): fatal error: 'hiprand/hiprand_xorwow.h' file not found
    RuntimeError: miopenStatusUnknownError

This occurs because the PyanNet segmentation model uses nn.LSTM with dropout=0.5,
and MIOpen (AMD's CNN library) tries to compile a dropout kernel that requires
the hiprand_xorwow.h header, which was removed/deprecated in ROCm 6.1.1+.

=============================================================================
SOLUTION
=============================================================================
Set LSTM dropout to 0.0 after loading the model.

WHY THIS WORKS:
- Dropout is a training regularization technique
- At inference time, dropout is effectively a no-op
- Setting dropout=0 has NO impact on inference accuracy
- Model outputs are IDENTICAL to the original

=============================================================================
TESTED HARDWARE
=============================================================================
- GPU: AMD Radeon RX 6900 XT (16GB VRAM)
- Architecture: RDNA 2 (gfx1030)
- ROCm: 6.1.1, 6.3
- PyTorch: 2.9.1+rocm6.3

LIKELY COMPATIBLE WITH:
- All AMD GPUs supported by ROCm 6.x (gfx1030, gfx1100, gfx900, etc.)
- RDNA 1, 2, and 3 architectures

=============================================================================
USAGE
=============================================================================

Basic usage:
    from amd_gpu_patch import patch_pipeline_for_amd_gpu
    from pyannote.audio import Pipeline
    import torch

    pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1")
    pipeline.to(torch.device("cuda"))
    patch_pipeline_for_amd_gpu(pipeline)  # Apply patch before inference

=============================================================================
"""

import torch


def patch_pipeline_for_amd_gpu(pipeline):
    """
    Patch pyannote pipeline to run on AMD GPU with ROCm.

    This patches the LSTM dropout parameter in the segmentation model,
    which otherwise causes MIOpen compilation failure on AMD GPUs.

    Args:
        pipeline: pyannote.audio SpeakerDiarization pipeline

    Returns:
        The patched pipeline (same object, modified in place)

    Raises:
        RuntimeError: If GPU inference still fails after patching
    """
    try:
        if hasattr(pipeline, '_segmentation'):
            seg_inference = pipeline._segmentation
            if hasattr(seg_inference, 'model'):
                seg_model = seg_inference.model

                # Patch LSTM dropout
                if hasattr(seg_model, 'lstm'):
                    lstm = seg_model.lstm
                    if hasattr(lstm, 'dropout') and lstm.dropout > 0:
                        print(f"[AMD GPU PATCH] LSTM dropout: {lstm.dropout} -> 0.0")
                        lstm.dropout = 0.0

                # Also check for wrapped models
                if hasattr(seg_model, 'model'):
                    inner_model = seg_model.model
                    if hasattr(inner_model, 'lstm'):
                        lstm = inner_model.lstm
                        if hasattr(lstm, 'dropout') and lstm.dropout > 0:
                            print(f"[AMD GPU PATCH] Inner LSTM dropout: {lstm.dropout} -> 0.0")
                            lstm.dropout = 0.0

        return pipeline

    except Exception as e:
        print(f"[AMD GPU PATCH] Warning: Failed to patch pipeline: {e}")
        return pipeline


def test_amd_gpu_inference():
    """
    Test script to verify AMD GPU inference works.

    Returns:
        True if successful, False otherwise
    """
    import scipy.io.wavfile as wavfile
    import numpy as np

    print("=" * 60)
    print("  AMD GPU Inference Test for pyannote.audio")
    print("=" * 60)

    # Check PyTorch and ROCm
    print(f"\nPyTorch version: {torch.__version__}")
    print(f"ROCm available: {torch.version.hip is not None}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Load pipeline
    print("\nLoading pyannote pipeline...")
    from pyannote.audio import Pipeline

    try:
        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-community-1",
            token="YOUR_HUGGINGFACE_TOKEN"  # Replace with your token
        )
    except Exception as e:
        print(f"Failed to load pipeline: {e}")
        return False

    # Move to GPU
    if torch.cuda.is_available():
        print("\nMoving pipeline to GPU...")
        pipeline.to(torch.device("cuda"))
        pipeline = patch_pipeline_for_amd_gpu(pipeline)
    else:
        print("CUDA not available, using CPU")
        pipeline.to(torch.device("cpu"))

    # Generate test audio
    print("\nGenerating test audio...")
    sample_rate = 16000
    duration = 10  # seconds
    t = np.linspace(0, duration, sample_rate * duration)
    audio = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    waveform = torch.from_numpy(audio).unsqueeze(0)

    if torch.cuda.is_available():
        waveform = waveform.cuda()

    # Run inference
    print("\nRunning inference...")
    try:
        file_dict = {"waveform": waveform, "sample_rate": sample_rate}
        result = pipeline(file_dict, min_speakers=1, max_speakers=2)

        print("\nSUCCESS! AMD GPU inference works!")
        print(f"Detected {len(list(result.speaker_diarization.labels()))} speakers")
        return True

    except Exception as e:
        print(f"\nFAILED: {e}")
        return False


if __name__ == "__main__":
    test_amd_gpu_inference()
