"""FastAEC: lightweight real-time 16 kHz acoustic echo cancellation (ONNX)."""

from .core import (
    ALGORITHMIC_DELAY,
    DEFAULT_MODEL,
    FRAME_SIZE,
    POST_PRESETS,
    SAMPLE_RATE,
    EchoCanceller,
    cancel_echo,
    process_file,
    read_wav,
    write_wav,
)

__version__ = "0.1.0"

__all__ = [
    "ALGORITHMIC_DELAY",
    "DEFAULT_MODEL",
    "FRAME_SIZE",
    "POST_PRESETS",
    "SAMPLE_RATE",
    "EchoCanceller",
    "cancel_echo",
    "process_file",
    "read_wav",
    "write_wav",
    "__version__",
]
