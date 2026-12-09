"""Frozen Whisper-base CPU encoder; pool only frames from the unpadded input."""
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path("inputs/speechocean762/WAVE")
weights = Path("inputs/encoder.onnx")
filters = np.load("inputs/mel_filters.npz")["mel_80"]
window = np.hanning(401)[:-1].astype("float32")
opts = ort.SessionOptions()
opts.intra_op_num_threads = 4
opts.inter_op_num_threads = 1
session = ort.InferenceSession(str(weights), opts, providers=["CPUExecutionProvider"])


def encode(samples):
    signal = np.zeros(480000, dtype=np.float32)
    signal[: len(samples)] = samples
    centered = np.pad(signal, (200, 200), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(centered, 400)[::160][:-1]
    spec = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2
    mel = filters @ spec.T.astype(np.float32)
    logmel = np.log10(np.maximum(mel, 1e-10))
    features = (np.maximum(logmel, logmel.max() - 8) + 4) / 4
    hidden = session.run(["last_hidden_state"], {"input_features": features[None]})[0][
        0
    ]
    valid = (len(samples) + 319) // 320
    assert hidden.shape == (1500, 512)
    return hidden[:valid].mean(axis=0), valid, hidden
