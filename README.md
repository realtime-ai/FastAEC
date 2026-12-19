# FastAEC

FastAEC is a lightweight, real-time **16 kHz acoustic echo cancellation (AEC)**
model for voice calls, conferencing and voice assistants, shipped as a
standard **ONNX** model. It combines a neural time-delay estimator (TDE) with a
neural-controlled adaptive linear filter (LP), plus an optional residual echo
suppressor.

- Single portable ONNX file (2.3 MB, opset 18, basic ops only: MatMul / Conv /
  Sigmoid / Tanh / Where …) — runs on ONNX Runtime (CPU / Web / Mobile),
  TensorRT, OpenVINO, etc.
- 10 ms frame (160 samples) streaming, all state as explicit tensors
- Fixed algorithmic delay of 352 samples (22 ms)
- Automatic echo delay estimation up to 990 ms
- ~1 ms per frame on one CPU core (RTF ≈ 0.1 with ONNX Runtime, Python host)

## Installation

```bash
git clone https://github.com/realtime-ai/FastAEC.git
cd FastAEC
pip install .
```

Dependencies: `numpy`, `onnxruntime`.

## Quick start

### Command line

```bash
fastaec examples/nearend_mic.wav examples/farend_speech.wav output.wav
fastaec mic.wav ref.wav out.wav --post medium   # + residual echo suppression
```

### Python — offline

```python
import fastaec

fastaec.process_file("nearend_mic.wav", "farend_speech.wav", "output.wav")

# in-memory int16 numpy arrays (or raw PCM16 bytes)
out = fastaec.cancel_echo(mic, ref, post="off")
out, delays = fastaec.cancel_echo(mic, ref, return_delays=True)
```

### Python — streaming

```python
import fastaec

aec = fastaec.EchoCanceller(post="light")
for mic_frame, ref_frame in audio_source():       # int16, 160 samples each
    clean = aec.process(mic_frame, ref_frame)     # int16, 160 samples
    send(clean)
    # aec.delay_frames -> current echo delay estimate (x 10 ms)
```

`process()` accepts any block length that is a multiple of 160 samples.
`reset()` starts a new session.

### Post-processing presets

| Preset | Description |
| --- | --- |
| `off` (default) | TDE + linear filter only |
| `light` | + 16-tap tail canceller, mild residual echo suppression |
| `medium` | stronger suppression |
| `strong` | most aggressive suppression (may affect double-talk) |

## Models

| File | Description | Size |
| --- | --- | --- |
| `fastaec/models/fastaec_16k.onnx` | **Full frontend**, one 10 ms frame per call: STFT → TDE features + network → delay alignment → LP network + filter update → (optional) post-processing → iSTFT/OLA | 2.3 MB |
| `fastaec/models/tde_net.onnx` | TDE network only: features [16,100] + levels [2] + GRU state [16] + previous output [100] → delay probabilities [100] | 34 KB |
| `fastaec/models/lp_net.onnx` | LP step-size network only: features [6,257] + GRU state [64,32] → per-bin μ, λ [257] | 84 KB |

### `fastaec_16k.onnx` interface

Inputs:

| Name | Type | Description |
| --- | --- | --- |
| `mic`, `ref` | float32[160] | microphone / far-end reference, `int16 / 32768` |
| `far_active` | int32 | host-maintained: 1 if the reference frame is non-zero, released after 300 all-zero frames |
| `tde_on` | int32 | 1 = estimate delay, 0 = assume aligned input |
| `post` | float32[10] | post-processing parameters (`tail_mu, res_on, kappa, floor, decay, dt_pow, coh_th, leak_smooth, leak0, release`), presets in [`fastaec/core.py`](fastaec/core.py) |
| `io, ola, flags, tde_stats, tde_maps, tde_vec, hist, lp_xw, lp_h, post_xd, post_t, post_s` | | recurrent state |

Outputs: `out` float32[160] (host: ×32768, round, clip to int16),
`probs` [100] (delay probabilities over the past 100 frames, index 99 = now),
`delay_frames` int32 (estimated delay, −1 when inactive), and `<state>_out`
for each state tensor.

Initial state is all zeros except `flags[4] = -1` and `post_s[8] = 1`. Feed
every `*_out` back as the next frame's input. See
[`fastaec/core.py`](fastaec/core.py) for a ~30-line reference host loop that
is easy to port to C++, JavaScript, Swift, Kotlin, etc.

## Input requirements

- `mic`: near-end microphone signal, 16 kHz mono PCM16
- `ref`: far-end reference (the signal played by the loudspeaker), same format
- Output is aligned to the microphone with a fixed 352-sample delay.

## Re-exporting / fine-tuning

`tools/fastaec_torch.py` is the PyTorch definition of the model (`FastAECStep`,
`TDENet`, `LPNet`) and can serve as a starting point for fine-tuning.

```bash
pip install torch onnx onnxscript onnxruntime
python tools/export_onnx.py     # regenerate fastaec/models/*.onnx
python tools/verify_onnx.py     # ONNX vs PyTorch
```

## Development

```bash
pip install -e ".[test]"
pytest
```

## Limitations

- 16 kHz mono only.
- The base model is a linear AEC frontend; strong nonlinear echo is handled
  only by the optional post-processing stage.

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
