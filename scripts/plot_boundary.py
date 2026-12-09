"""Plot the first second of the audited training utterance with measured boundaries."""
import csv
import wave
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
UID = "005600298"


def main():
    with (ROOT / "results/mfa/measurements.csv").open() as f:
        row = next(r for r in csv.DictReader(f) if r["key"] == UID)
    first_word = float(row["first"])
    wav = ROOT / "inputs/speechocean762/WAVE/SPEAKER0560" / f"{UID}.WAV"
    with wave.open(str(wav)) as f:
        assert f.getnchannels() == 1 and f.getsampwidth() == 2
        rate = f.getframerate()
        signal = np.frombuffer(f.readframes(rate), dtype="<i2") / 32768
    time = np.arange(len(signal)) / rate
    fig, ax = plt.subplots(figsize=(8.4, 2.4), layout="constrained")
    ax.axvspan(.10, .60, color="#f6dfb9", label="VAD internal pause (0.10–0.60 s)")
    ax.plot(time, signal, color="#304763", linewidth=.65)
    ax.axvline(first_word, color="#007a72", linewidth=2, label=f"MFA first word ({first_word:.2f} s)")
    ax.set(xlim=(0, 1), xlabel="Time from recording onset (s)", ylabel="Amplitude")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False)
    fig.savefig(ROOT / "docs/figures/onset.png", dpi=180)


if __name__ == "__main__":
    main()
