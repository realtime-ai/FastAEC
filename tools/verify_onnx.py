"""Check that the exported ONNX model matches the PyTorch definition.

    pip install torch onnxruntime numpy
    python tools/verify_onnx.py
"""
import os
import sys

import numpy as np
import torch

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, '..'))
import fastaec  # noqa: E402
from fastaec_torch import INPUT_NAMES, OUTPUT_NAMES, FastAECStep, Host, load_assets  # noqa: E402


def torch_step_fn(model):
    def fn(feeds):
        with torch.no_grad():
            outs = model(*[torch.from_numpy(np.asarray(feeds[k])) for k in INPUT_NAMES])
        return {k: v.numpy() for k, v in zip(OUTPUT_NAMES, outs)}
    return fn


def snr(a, b):
    a = a.astype(np.float64)
    d = a - b
    return 10 * np.log10(np.sum(a ** 2) / max(np.sum(d ** 2), 1e-9)), int(np.abs(d).max())


mic = fastaec.read_wav(os.path.join(here, '../examples/nearend_mic.wav'))
ref = fastaec.read_wav(os.path.join(here, '../examples/farend_speech.wav'))
model = FastAECStep(*load_assets()).eval()
for post in ['off', 'medium']:
    y_t, _ = Host(torch_step_fn(model), post=post).process(mic, ref)
    y_o = fastaec.cancel_echo(mic, ref, post=post)
    s, m = snr(y_t, y_o)
    print(f'post={post:6s} ONNX vs PyTorch: SNR {s:.1f} dB, max diff {m} LSB')
