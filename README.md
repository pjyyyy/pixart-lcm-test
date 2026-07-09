# PixArt-LCM Test

Quick inference test for [PixArt-LCM](https://huggingface.co/PixArt-alpha/PixArt-LCM-XL-2-1024-MS) — a 4-step latent consistency model for text-to-image generation.

Generate 1024×1024 images from text prompts in about 2 seconds on a 4090 GPU.

## Requirements

- Python 3.10+
- CUDA-capable GPU with 16+ GB VRAM
- [PyTorch](https://pytorch.org/) 2.x

## Setup

```bash
# Create conda environment
conda create -n pixart python=3.10 -y
conda activate pixart

# Install PyTorch (CUDA 12.1)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install dependencies
pip install -r requirements.txt
```

If you're in China and HuggingFace is slow, set a mirror:

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

## Usage

### Run inference

```bash
python test_pixart.py
```

This will:
1. Load the PixArt-LCM model (~30s on 4090)
2. Generate an image from the prompt: *"A small cactus with a happy face in the Sahara desert."*
3. Save the result to `output/test_results/test_result.png`

### Check environment

```bash
python check_env.py
```

Lists installed packages (torch, diffusers, gradio, etc.) and CUDA info.

## Model Details

| Property | Value |
|----------|-------|
| Model | `PixArt-alpha/PixArt-LCM-XL-2-1024-MS` |
| Resolution | 1024×1024 |
| Inference Steps | 4 (LCM distilled) |
| Guidance Scale | 0.0 (classifier-free guidance not needed for LCM) |
| Dtype | float16 |
| Memory | ~10 GB VRAM |

## License

MIT
