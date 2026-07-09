#!/usr/bin/env python3
import importlib
import sys

print('Python ' + sys.version.replace('\n', ' '))

for p in ['torch', 'diffusers', 'gradio', 'peft', 'transformers',
          'xformers', 'mmcv', 'timm', 'einops', 'accelerate',
          'sentencepiece', 'PIL']:
    try:
        m = importlib.import_module(p)
        ver = getattr(m, '__version__', 'ok')
        print(p + ' ' + str(ver))
    except Exception as e:
        print(p + ' MISSING: ' + str(e)[:60])

try:
    import torch
    print('CUDA available: ' + str(torch.cuda.is_available()))
    if torch.cuda.is_available():
        print('Device: ' + torch.cuda.get_device_name(0))
        print('Memory: ' + str(torch.cuda.get_device_properties(0).total_memory // 1024**2) + ' MiB')
except Exception as e:
    print('Torch error: ' + str(e))
