"""Command line: fastaec MIC.wav REF.wav OUT.wav [--post medium]"""

import argparse
import time

import numpy as np

from .core import POST_PRESETS, SAMPLE_RATE, cancel_echo, read_wav, write_wav


def main(argv=None):
    p = argparse.ArgumentParser(prog="fastaec", description="FastAEC acoustic echo cancellation")
    p.add_argument("mic", help="near-end microphone WAV (16 kHz mono PCM16)")
    p.add_argument("ref", help="far-end reference WAV (16 kHz mono PCM16)")
    p.add_argument("out", help="output WAV path")
    p.add_argument("--post", default="off", choices=list(POST_PRESETS),
                   help="residual echo suppression strength (default: off)")
    p.add_argument("--no-tde", action="store_true", help="disable delay estimation (inputs already aligned)")
    p.add_argument("--model", default=None, help="custom ONNX model path")
    args = p.parse_args(argv)

    mic, ref = read_wav(args.mic), read_wav(args.ref)
    if len(mic) != len(ref):
        p.error(f"mic and ref length differ: {len(mic)} vs {len(ref)}")
    t0 = time.perf_counter()
    out, delays = cancel_echo(mic, ref, return_delays=True, post=args.post,
                              tde=not args.no_tde, model=args.model)
    dt = time.perf_counter() - t0
    write_wav(args.out, out)
    dur = len(out) / SAMPLE_RATE
    msg = f"wrote {args.out}: {dur:.2f}s audio in {dt:.2f}s (RTF {dt / max(dur, 1e-9):.3f})"
    act = delays[delays >= 0]
    if len(act):
        msg += f", median echo delay {np.median(act) * 10:.0f} ms"
    print(msg)


if __name__ == "__main__":
    main()
