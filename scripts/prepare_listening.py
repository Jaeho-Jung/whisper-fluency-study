"""Prepare the training-only VAD audit before fitting score predictors."""
import csv
import html
import json
import random
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parents[1]
out = root / "results/full"
with (out / "features.csv").open() as f:
    rows = sorted((r for r in csv.DictReader(f) if r["split"] == "train"),
                  key=lambda r: r["id"])
random_rows = random.Random(42).sample(rows, 12)
seen = {r["id"] for r in random_rows}
many = sorted((r for r in rows if r["id"] not in seen),
              key=lambda r: (-int(r["C"]), r["id"]))[:8]
cards = []
for i, r in enumerate(random_rows + many, 1):
    audio = f'../../inputs/speechocean762/WAVE/SPEAKER{r["speaker"]}/{r["id"]}.WAV'
    assert (out / audio).is_file()
    ranges = " · ".join(f"{a:.2f}–{b:.2f}초" for a, b in json.loads(r["pauses"])) or "없음"
    cards.append(f'<section><h3>{i}. {r["id"]} · {"무작위" if i <= 12 else "긴 쉼 다수"}</h3>'
                 f'<p>{html.escape(r["prompt"])}</p><audio controls preload="none" src="{audio}"></audio>'
                 f'<p>첫 발화 {float(r["start"]):.2f}초 / 마지막 발화 끝 {float(r["end"]):.2f}초<br>'
                 f'긴 내부 쉼 {r["C"]}회 · {ranges}</p></section>')
(out / "train_listening.html").write_text('<!doctype html><meta charset="utf-8"><title>훈련 발화 청취</title>'
    '<style>body{max-width:48em;margin:3em auto;font:17px/1.6 system-ui}section{border-top:1px solid #ccc}audio{width:100%}</style>'
    '<h1>훈련 발화 20건 청취 점검</h1><p>먼저 듣고 긴 쉼이 들린 시각을 적은 뒤 검출 구간과 대조하세요. '
    '작은 목소리가 쉼으로 잡히거나 첫소리·끝소리가 잘렸다면 발화 ID와 시각을 기록하세요.</p>' + ''.join(cards))
print(Counter(r["C"] for r in many))
