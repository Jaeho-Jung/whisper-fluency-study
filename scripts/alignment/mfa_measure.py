"""Measure internal word gaps in MFA JSON output; retain VAD values alongside."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/mfa"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def measure(key, path):
    result = dict(key=key, status="missing_alignment")
    if not path.is_file():
        return result
    obj = json.loads(path.read_text())
    tiers = [
        t
        for name, t in obj["tiers"].items()
        if name.lower().split(" - ")[-1] == "words"
    ]
    if len(tiers) != 1:
        raise ValueError(f'{key}: unexpected tiers {list(obj["tiers"])}')
    words = [
        (a, b, w)
        for a, b, w in tiers[0]["entries"]
        if w.strip() and w.lower() not in ("sil", "sp", "<eps>")
    ]
    if not words:
        return dict(key=key, status="empty_alignment")
    duration = words[-1][1] - words[0][0]
    gaps = [
        (prev[1], nxt[0])
        for prev, nxt in zip(words, words[1:])
        if round(nxt[0] - prev[1], 5) >= 0.5
    ]
    return dict(
        key=key,
        status="ok",
        first=words[0][0],
        last=words[-1][1],
        word_count=len(words),
        unknown=sum(w.lower() in ("<unk>", "spn") for _, _, w in words),
        rate=len(words) / duration,
        C=len(gaps),
        M=sum(b - a for a, b in gaps) / len(gaps) if gaps else 0,
        gaps=json.dumps(gaps),
        aligned_words=" ".join(w for _, _, w in words),
    )


def main():
    refs = {r["id"]: r for r in read(ROOT / "results/full/features.csv")}
    refs["human_014040052"] = refs["014040052"]
    for subset in ("pause_pairs", "pause_pairs_wide"):
        for r in read(ROOT / "results" / subset / "edits.csv"):
            refs[f"{subset}_{r['id']}_{r['edit']}"] = r
    aligned = {p.stem: p for p in (OUT / "aligned").rglob("*.json")}
    measured = []
    for lab in sorted((OUT / "corpus").glob("*/*.lab")):
        key = lab.stem
        r = measure(key, aligned.get(key, OUT / "missing"))
        prior = refs[key]
        measured.append(
            dict(
                **r,
                ASR=lab.read_text(),
                vad_C=prior["C"],
                vad_M=prior["M"],
                vad_rate=prior["rate"],
                vad_first=prior["start"],
                vad_last=prior["end"],
            )
        )
    fields = list(dict.fromkeys(k for r in measured for k in r))
    with (OUT / "measurements.csv").open("w") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(measured)
    print("Aligned", sum(r["status"] == "ok" for r in measured), "/", len(measured))


if __name__ == "__main__":
    main()
