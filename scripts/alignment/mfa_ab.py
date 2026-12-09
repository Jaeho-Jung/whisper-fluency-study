"""Local CPU experiment. Keep the pilot and the original VAD outputs separate."""
import csv
import fcntl
import json
import os
import subprocess
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/mfa_ab"
FULL = ROOT / "results/full"
PILOT = ROOT / "results/mfa/corpus"
RUNTIME = ROOT / "inputs/mfa_runtime"


def read_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write_text(path, text):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text)
    temp.replace(path)


def prepare(rows, folder):
    from faster_whisper import WhisperModel

    model = None
    for index, r in enumerate(rows, 1):
        if index % 50 == 0:
            print(f"전사 확인 {index}/{len(rows)}", flush=True)
        uid, speaker = r["id"], r["speaker"]
        dest = folder / speaker
        dest.mkdir(parents=True, exist_ok=True)
        wav = dest / (uid + ".wav")
        if not wav.exists():
            os.link(
                ROOT
                / "inputs/speechocean762/WAVE"
                / ("SPEAKER" + speaker)
                / (uid + ".WAV"),
                wav,
            )
        lab = wav.with_suffix(".lab")
        if lab.exists():
            continue
        cached = PILOT / speaker / lab.name
        if cached.exists():
            text = cached.read_text()
        else:
            if model is None:
                cache = (
                    Path.home()
                    / ".cache/huggingface/hub/models--Systran--faster-whisper-base.en/snapshots"
                )
                model = WhisperModel(
                    str(next(cache.glob("*/model.bin")).parent),
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=4,
                )
            segments, _ = model.transcribe(
                str(wav),
                language="en",
                beam_size=5,
                vad_filter=False,
                condition_on_previous_text=False,
            )
            text = " ".join(s.text.strip() for s in segments).strip()
        write_text(lab, text)


def align(folder, aligned):
    cmd = [
        RUNTIME / "bin/micromamba",
        "run",
        "-p",
        RUNTIME / "env",
        "mfa",
        "align",
        folder,
        RUNTIME / "models/english.dict",
        RUNTIME / "models/acoustic.zip",
        aligned,
        "--output_format",
        "json",
        "--clean",
        "--overwrite",
        "--num_jobs",
        "3",
        "--temporary_directory",
        RUNTIME / "ab_tmp",
    ]
    subprocess.run(cmd, check=True)
    if not any(aligned.rglob("*.json")):
        raise RuntimeError(f"No JSON alignments: {aligned}")


def encode_rows(rows, folder, aligned, dest):
    import numpy as np
    from scripts.encoder import encode
    from scripts.alignment.mfa_measure import measure

    found = {p.stem: p for p in aligned.rglob("*.json")}
    for index, r in enumerate(rows, 1):
        if index % 50 == 0:
            print(f"벡터 확인 {index}/{len(rows)}", flush=True)
        uid = r["id"]
        wav = folder / r["speaker"] / (uid + ".wav")
        feature = dest / (uid + ".npz")
        if feature.exists():
            continue
        m = measure(uid, found.get(uid, aligned / "missing"))
        m["ASR"] = wav.with_suffix(".lab").read_text()
        vector = np.empty(0, dtype=np.float32)
        if m["status"] == "ok":
            with wave.open(str(wav)) as f:
                assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (
                    16000,
                    1,
                    2,
                )
                start, end = round(m["first"] * 16000), round(m["last"] * 16000)
                if 0 <= start < end <= f.getnframes() and end - start <= 480000:
                    f.setpos(start)
                    samples = (
                        np.frombuffer(f.readframes(end - start), dtype="<i2").astype(
                            np.float32
                        )
                        / 32768
                    )
                    vector, frames, _ = encode(samples)
                    assert vector.shape == (512,) and np.isfinite(vector).all()
                    m.update(start_sample=start, end_sample=end, valid_frames=frames)
                else:
                    m["status"] = "invalid_crop"
        tmp = feature.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(f, record=json.dumps(m), B=vector)
        tmp.replace(feature)


def main():
    os.chdir(ROOT)
    OUT.mkdir(exist_ok=True)
    lock = (OUT / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    rows = read_rows(FULL / "features.csv")
    assert len({r["id"] for r in rows}) == len(rows) == 5000
    dest = OUT / "features"
    dest.mkdir(exist_ok=True)
    for split in ("train", "test"):
        group = [r for r in rows if r["split"] == split]
        speakers = sorted({r["speaker"] for r in group})
        for offset in range(0, len(speakers), 25):
            selected = set(speakers[offset : offset + 25])
            batch = [r for r in group if r["speaker"] in selected]
            folder = OUT / "batches" / f"{split}_{offset:03d}"
            corpus, aligned = folder / "corpus", folder / "aligned"
            print(split, offset // 25 + 1, "/", (len(speakers) + 24) // 25, flush=True)
            prepare(batch, corpus)
            marker = folder / "alignment.done"
            if not marker.exists():
                align(corpus, aligned)
                write_text(marker, "ok")
            encode_rows(batch, corpus, aligned, dest)
    subprocess.run(
        ["/opt/anaconda3/bin/python", "-m", "scripts.alignment.mfa_ab_scores"],
        check=True,
    )


if __name__ == "__main__":
    main()
