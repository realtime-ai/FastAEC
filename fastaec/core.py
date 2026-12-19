"""High-level FastAEC API (ONNX Runtime backend)."""

from __future__ import annotations

import math
import os
import wave
from pathlib import Path
from typing import Sequence, Tuple, Union

import numpy as np
import onnxruntime as ort

SAMPLE_RATE = 16000
FRAME_SIZE = 160          # 10 ms at 16 kHz
ALGORITHMIC_DELAY = 352   # samples (22 ms)
NUM_DELAYS = 100          # delay search range of the TDE, in frames (0..990 ms)

MODEL_DIR = Path(__file__).resolve().parent / "models"
DEFAULT_MODEL = MODEL_DIR / "fastaec_16k.onnx"

# Far-end hang-over: keep adapting for this many silent reference frames.
_FAR_HANGOVER = 300

_STATE = {  # name: (shape, dtype)
    "io": ((2, 512), np.float32), "ola": ((512,), np.float32), "flags": ((5,), np.int32),
    "tde_stats": ((4, 16), np.float32), "tde_maps": ((3, 16, NUM_DELAYS), np.float32),
    "tde_vec": ((117,), np.float32), "hist": ((NUM_DELAYS, 514), np.float32),
    "lp_xw": ((2, 4, 514), np.float32), "lp_h": ((64, 32), np.float32),
    "post_xd": ((20, 514), np.float32), "post_t": ((16, 514), np.float32),
    "post_s": ((9, 257), np.float32),
}

# tail_mu, res_on, kappa, floor, decay, dt_pow, coh_th, leak_smooth, leak0, release
POST_PRESETS = {
    "off":    [0.0, 0.0, 2.0, 10 ** (-18 / 20), math.exp(-0.01 / 0.16), 2.0, 0.7, 0.98, 0.1, 0.4],
    "light":  [0.5, 1.0, 2.0, 10 ** (-18 / 20), math.exp(-0.01 / 0.16), 2.0, 0.7, 0.98, 0.1, 0.4],
    "medium": [0.5, 1.0, 4.0, 10 ** (-24 / 20), math.exp(-0.01 / 0.16), 4.0, 0.7, 0.98, 0.1, 0.4],
    "strong": [0.5, 1.0, 8.0, 10 ** (-30 / 20), math.exp(-0.01 / 0.16), 4.0, 0.7, 0.98, 0.1, 0.4],
}

PostSpec = Union[str, Sequence[float]]


def _as_int16(x) -> np.ndarray:
    if isinstance(x, (bytes, bytearray, memoryview)):
        return np.frombuffer(bytes(x), dtype="<i2").astype(np.int16)
    a = np.asarray(x)
    if a.ndim != 1:
        raise ValueError("audio must be one-dimensional (mono)")
    if a.dtype != np.int16:
        raise TypeError("audio must be int16 PCM (or raw PCM16 bytes)")
    return a


class EchoCanceller:
    """Streaming 16 kHz acoustic echo canceller.

    Args:
        post: residual echo suppression preset ('off', 'light', 'medium',
            'strong') or a list of 10 raw parameters.
        tde: enable neural time-delay estimation (disable only when mic and
            reference are already time-aligned).
        model: path to a custom ONNX model.
        threads: ONNX Runtime intra-op threads.
        providers: ONNX Runtime execution providers.
    """

    def __init__(self, post: PostSpec = "off", tde: bool = True,
                 model: str | os.PathLike | None = None, threads: int = 1,
                 providers: Sequence[str] = ("CPUExecutionProvider",)):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(os.fspath(model or DEFAULT_MODEL), so, providers=list(providers))
        self._out_names = [o.name for o in self._sess.get_outputs()]
        if isinstance(post, str):
            if post not in POST_PRESETS:
                raise ValueError(f"unknown post preset {post!r}; choose from {list(POST_PRESETS)}")
            post = POST_PRESETS[post]
        if len(post) != 10:
            raise ValueError("post must have 10 parameters")
        self._post = np.asarray(post, np.float32)
        self._tde = np.array(int(bool(tde)), np.int32)
        self.delay_frames = -1
        self.reset()

    def reset(self) -> None:
        """Start a new session (clears all adaptive state)."""
        self._state = {k: np.zeros(s, d) for k, (s, d) in _STATE.items()}
        self._state["flags"][4] = -1
        self._state["post_s"][8] = 1.0
        self._far_active, self._silent = 0, 0
        self.delay_frames = -1

    def _frame(self, mic: np.ndarray, ref: np.ndarray) -> np.ndarray:
        if np.any(ref):
            self._far_active, self._silent = 1, 0
        elif self._far_active:
            if self._silent < _FAR_HANGOVER:
                self._silent += 1
            else:
                self._far_active = 0
        feeds = dict(mic=mic.astype(np.float32) / 32768, ref=ref.astype(np.float32) / 32768,
                     far_active=np.array(self._far_active, np.int32), tde_on=self._tde,
                     post=self._post, **self._state)
        res = dict(zip(self._out_names, self._sess.run(None, feeds)))
        for k in _STATE:
            self._state[k] = res[k + "_out"]
        self.delay_frames = int(res["delay_frames"][0])
        y = np.nan_to_num(res["out"] * np.float32(32768))
        return np.clip(np.rint(y), -32768, 32767).astype(np.int16)

    def process(self, mic, ref) -> np.ndarray:
        """Process a block whose length is a multiple of 160 samples.

        ``mic`` / ``ref``: int16 numpy arrays or raw PCM16 bytes of equal length.
        Returns an int16 array of the same length. After the call,
        ``delay_frames`` holds the latest estimated echo delay (frames of 10 ms,
        -1 while the far end is inactive).
        """
        m, r = _as_int16(mic), _as_int16(ref)
        if len(m) != len(r):
            raise ValueError(f"mic and ref length differ: {len(m)} vs {len(r)}")
        if len(m) % FRAME_SIZE:
            raise ValueError(f"block length must be a multiple of {FRAME_SIZE}")
        out = np.empty(len(m), np.int16)
        for o in range(0, len(m), FRAME_SIZE):
            out[o:o + FRAME_SIZE] = self._frame(m[o:o + FRAME_SIZE], r[o:o + FRAME_SIZE])
        return out


def cancel_echo(mic, ref, return_delays: bool = False, **kwargs
                ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Offline processing of whole equal-length signals of any length.

    The final incomplete frame is zero-padded; output is trimmed to the input
    length. With ``return_delays=True`` also returns the per-frame delay
    estimate (in 10 ms frames, -1 when inactive).
    """
    m, r = _as_int16(mic), _as_int16(ref)
    if len(m) != len(r):
        raise ValueError(f"mic and ref length differ: {len(m)} vs {len(r)}")
    n = len(m)
    pad = (-n) % FRAME_SIZE
    m, r = np.pad(m, (0, pad)), np.pad(r, (0, pad))
    aec = EchoCanceller(**kwargs)
    out = np.empty(len(m), np.int16)
    delays = np.empty(len(m) // FRAME_SIZE, np.int32)
    for i, o in enumerate(range(0, len(m), FRAME_SIZE)):
        out[o:o + FRAME_SIZE] = aec._frame(m[o:o + FRAME_SIZE], r[o:o + FRAME_SIZE])
        delays[i] = aec.delay_frames
    return (out[:n], delays) if return_delays else out[:n]


def read_wav(path: str | os.PathLike) -> np.ndarray:
    """Read a 16 kHz mono PCM16 WAV file into an int16 array."""
    with wave.open(os.fspath(path), "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (SAMPLE_RATE, 1, 2):
            raise ValueError(f"{path}: expected 16 kHz mono PCM16 WAV")
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.int16)


def write_wav(path: str | os.PathLike, pcm: np.ndarray) -> None:
    with wave.open(os.fspath(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(np.asarray(pcm, dtype="<i2").tobytes())


def process_file(mic_wav, ref_wav, out_wav, **kwargs) -> np.ndarray:
    out = cancel_echo(read_wav(mic_wav), read_wav(ref_wav), **kwargs)
    write_wav(out_wav, out)
    return out
