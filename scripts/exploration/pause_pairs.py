"""Matched silence edits. Run from project root with the extraction environment."""
import argparse
import csv
import itertools
import wave
from pathlib import Path

from scripts.baseline.extract_all import extract
import numpy as np
import webrtcvad
from scripts.encoder import ROOT

parser = argparse.ArgumentParser()
parser.add_argument("--wide", action="store_true", help="Exploratory wider-margin edit")
wide = parser.parse_args().wide
OUT = Path("results/pause_pairs_wide" if wide else "results/pause_pairs")
OUT.mkdir(exist_ok=True)
rows = list(csv.DictReader(open("results/full/features.csv")))
eligible = [r for r in rows if r["split"] == "test" and int(r["C"]) == 0 and int(r["words"]) >= 4]
np.random.default_rng(42).shuffle(eligible)
used = set()
records, vectors = [], []
for row in eligible:
    speaker, uid = row["speaker"], row["id"]
    if speaker in used:
        continue
    with wave.open(str(ROOT / f"SPEAKER{speaker}" / f"{uid}.WAV")) as f:
        raw = f.readframes(f.getnframes())
    vad = webrtcvad.Vad(2)
    flags = [vad.is_speech(raw[i:i+640],16000) for i in range(0,len(raw)-639,640)]
    gaps = []
    pos = 0
    for speech, run in itertools.groupby(flags):
        length = sum(1 for _ in run)
        end = pos + length
        if (not speech and 3 <= length <= 12 and pos >= 15 and end+15 <= len(flags)
                and all(flags[pos-8:pos]) and all(flags[end:end+8])):
            gaps.append((pos*320,end*320))
        pos = end
    if len(gaps) < 3:
        continue
    chosen = gaps[:3]
    used.add(speaker)
    rotation = (len(used)-1)%3
    patterns = [("one",[1.2,.2,.2]),("two",[.75,.75,.1])] if wide else [("one",[.8,.2,.2]),("two",[.55,.55,.1])]
    for label, lengths in patterns:
        lengths = lengths[rotation:] + lengths[:rotation]
        pieces, last = [], 0
        for (a,b), seconds in zip(chosen,lengths):
            pieces.extend([raw[last:a*2], bytes(round(seconds*16000)*2)])
            last = b*2
        edited = b"".join(pieces+[raw[last:]])
        path = OUT / f"{uid}_{label}.wav"
        with wave.open(str(path),"wb") as f:
            f.setparams((1,2,16000,0,"NONE","not compressed"))
            f.writeframes(edited)
        record, vector = extract(path,row["prompt"])
        assert record["status"]=="ok"
        records.append(dict(id=uid,speaker=speaker,edit=label,samples=len(edited)//2,
                            cuts=str(chosen),inserted=str(lengths),**record))
        vectors.append(np.frombuffer(vector,dtype="<f4"))
    assert records[-1]["samples"]==records[-2]["samples"]
    if len(used)==12:
        break
assert used
with (OUT/"edits.csv").open("w") as f:
    writer=csv.DictWriter(f,fieldnames=records[0]);writer.writeheader();writer.writerows(records)
np.save(OUT/"vectors.npy",np.stack(vectors))
print("pairs",len(used))
