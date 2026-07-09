#!/usr/bin/env python3
"""Quick test for PixArt-LCM inference"""
import os
import time
import torch
from diffusers import PixArtAlphaPipeline

def main():
    print("=== PixArt-LCM Test ===")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"Device: {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory // 1024**2} MiB")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print("\n1. Loading PixArt-LCM model from HuggingFace...")
    start = time.time()
    pipe = PixArtAlphaPipeline.from_pretrained(
        "PixArt-alpha/PixArt-LCM-XL-2-1024-MS",
        torch_dtype=torch.float16,
        use_safetensors=True,
    )
    pipe.to(device)
    print(f"   Model loaded in {time.time() - start:.1f}s")

    print("\n2. Running inference...")
    prompt = "A small cactus with a happy face in the Sahara desert."
    start = time.time()
    images = pipe(
        prompt=prompt,
        guidance_scale=0.0,
        num_inference_steps=4,
        generator=torch.Generator().manual_seed(42),
    ).images
    elapsed = time.time() - start
    print(f"   Generated in {elapsed:.2f}s ({elapsed/4:.2f}s per step)")

    # Save result
    output_dir = "/home/byh/PixArt-LCM-Test/output/test_results"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "test_result.png")
    images[0].save(output_path)
    print(f"\n3. Image saved to: {output_path}")
    print(f"   Image size: {images[0].size}")
    print("\n=== TEST PASSED ===")

if __name__ == "__main__":
    main()
