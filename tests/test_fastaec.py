from pathlib import Path

import numpy as np
import pytest

import fastaec

ROOT = Path(__file__).resolve().parents[1]
MIC = ROOT / "examples" / "nearend_mic.wav"
REF = ROOT / "examples" / "farend_speech.wav"
REFERENCE = Path(__file__).with_name("reference_output.wav")


def snr_db(ref, test):
    ref = ref.astype(np.float64)
    err = ref - test.astype(np.float64)
    return 10 * np.log10(np.sum(ref ** 2) / max(np.sum(err ** 2), 1e-9))


@pytest.fixture(scope="module")
def audio():
    return fastaec.read_wav(MIC), fastaec.read_wav(REF)


@pytest.fixture(scope="module")
def offline(audio):
    return fastaec.cancel_echo(*audio, return_delays=True)


def test_matches_reference(offline):
    out, _ = offline
    gold = fastaec.read_wav(REFERENCE)
    assert len(out) == len(gold)
    assert snr_db(gold, out) > 70
    assert np.abs(out.astype(int) - gold).max() <= 16


def test_reduces_echo(audio, offline):
    mic, _ = audio
    out, _ = offline
    reduction_db = 10 * np.log10(np.sum(mic.astype(float) ** 2) / np.sum(out.astype(float) ** 2))
    assert reduction_db > 3


def test_streaming_equals_offline(audio, offline):
    mic, ref = audio
    n = 32000
    aec = fastaec.EchoCanceller()
    streamed = np.concatenate([aec.process(mic[i:i + 160], ref[i:i + 160]) for i in range(0, n, 160)])
    assert np.array_equal(streamed, offline[0][:n])


def test_reset(audio):
    mic, ref = audio
    n = 8000
    aec = fastaec.EchoCanceller()
    a = aec.process(mic[:n], ref[:n])
    aec.reset()
    b = aec.process(mic[:n], ref[:n])
    assert np.array_equal(a, b)


def test_bytes_input_and_odd_length(audio):
    mic, ref = audio
    out = fastaec.cancel_echo(mic[:1234].tobytes(), ref[:1234].tobytes())
    assert out.dtype == np.int16 and len(out) == 1234


@pytest.mark.parametrize("post", ["light", "medium", "strong"])
def test_post_presets_suppress_more(audio, offline, post):
    mic, ref = audio
    n = 48000
    base = fastaec.cancel_echo(mic[:n], ref[:n])
    out = fastaec.cancel_echo(mic[:n], ref[:n], post=post)
    assert np.sum(out.astype(float) ** 2) <= np.sum(base.astype(float) ** 2)


def test_rejects_bad_input():
    aec = fastaec.EchoCanceller()
    z = np.zeros(100, np.int16)
    with pytest.raises(ValueError):
        aec.process(z, z)
    with pytest.raises(ValueError):
        aec.process(np.zeros(160, np.int16), np.zeros(320, np.int16))
    with pytest.raises(TypeError):
        aec.process(np.zeros(160, np.float32), np.zeros(160, np.float32))
    with pytest.raises(ValueError):
        fastaec.EchoCanceller(post="nope")
