"""Streaming example: feed 10 ms frames as they arrive (e.g. from an audio callback)."""

from pathlib import Path

import numpy as np

import fastaec

here = Path(__file__).resolve().parent
mic = fastaec.read_wav(here / "nearend_mic.wav")
ref = fastaec.read_wav(here / "farend_speech.wav")

aec = fastaec.EchoCanceller(post="medium")
frames = []
for i in range(0, len(mic) - fastaec.FRAME_SIZE + 1, fastaec.FRAME_SIZE):
    frames.append(aec.process(mic[i:i + fastaec.FRAME_SIZE], ref[i:i + fastaec.FRAME_SIZE]))
    if i % 16000 == 0 and aec.delay_frames >= 0:
        print(f"t={i / 16000:4.1f}s  estimated echo delay {aec.delay_frames * 10} ms")

fastaec.write_wav(here / "output.wav", np.concatenate(frames))
print(f"saved {here / 'output.wav'}")
