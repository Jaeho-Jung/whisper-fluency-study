"""Cache valid-frame population standard deviations on the original MFA crops."""
import argparse
import csv
import fcntl
import json
import wave
from pathlib import Path

import numpy as np
from scripts.encoder import ROOT as WAV_ROOT, encode

SOURCE = Path("results/mfa_ab")
CACHE = SOURCE / "pooling" / "std"


def extract(row):
    uid = row["id"]
    with np.load(SOURCE / "features" / f"{uid}.npz") as archive:
        record = json.loads(archive["record"].item())
        reference = archive["B"]
    start, end = record["start_sample"], record["end_sample"]
    assert record["key"] == uid and record["status"] == "ok"
    assert (start, end) == tuple(
        int(float(row[k])) for k in ("start_sample", "end_sample")
    )
    wav = WAV_ROOT / ("SPEAKER" + row["speaker"]) / f"{uid}.WAV"
    with wave.open(str(wav)) as audio:
        assert (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) == (
            16000,
            1,
            2,
        )
        assert 0 <= start < end <= audio.getnframes()
        audio.setpos(start)
        samples = (
            np.frombuffer(audio.readframes(end - start), dtype="<i2").astype(np.float32)
            / 32768
        )
    mean, valid, hidden = encode(samples)
    assert valid == record["valid_frames"]
    np.testing.assert_allclose(mean, reference, atol=1e-5, rtol=1e-5, err_msg=uid)
    std = hidden[:valid].std(axis=0, ddof=0)
    assert std.shape == (512,) and np.isfinite(std).all()
    return std


def main(smoke):
    with (SOURCE / "measurements.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "ok"]
    if smoke:
        extract(rows[0])
        print("단일 발화 평균 벡터 재현 및 표준편차 검증 완료", rows[0]["id"])
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE.parent / "extract.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for i, row in enumerate(rows, 1):
            dest = CACHE / (row["id"] + ".npy")
            if not dest.exists():
                std = extract(row)
                tmp = dest.with_suffix(".tmp")
                with tmp.open("wb") as handle:
                    np.save(handle, std)
                tmp.replace(dest)
            if i % 50 == 0 or i == len(rows):
                print(f"표준편차 확인 {i}/{len(rows)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    main(parser.parse_args().smoke)
