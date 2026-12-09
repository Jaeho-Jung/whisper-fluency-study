"""Summarize alignments over known edit intervals and previously listened cases."""
import ast
import csv
import json
import re
from collections import Counter
from pathlib import Path
root=Path(__file__).resolve().parents[1]/'results'
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
measure={r['key']:r for r in read(root/'mfa/measurements.csv')}
def matches(intervals,targets):
    # Match each known insertion to one measured gap with IoU >= 0.5.
    return sum(any(max(0,min(b,d)-max(a,c)) >= .5*(max(b,d)-min(a,c)) for a,b in intervals) for c,d in targets)
for subset in ('pause_pairs','pause_pairs_wide'):
    checks={'one':Counter(),'two':Counter()}
    for r in read(root/subset/'edits.csv'):
        key=f"{subset}_{r['id']}_{r['edit']}"
        stats=checks[r['edit']]
        targets=[]
        shift=0
        for (a,b),seconds in zip(ast.literal_eval(r['cuts']),ast.literal_eval(r['inserted'])):
            start=a/16000+shift
            if seconds>=.5: targets.append((start,start+seconds))
            shift+=seconds-(b-a)/16000
        stats['expected']+=len(targets)
        stats['vad_hits']+=matches(ast.literal_eval(r['pauses']),targets)
        m=measure[key]
        if m['status']=='ok':
            gaps=json.loads(m['gaps'])
            stats['aligned']+=1
            stats['mfa_hits']+=matches(gaps,targets)
            stats['mfa_count_ok']+=len(gaps)==len(targets)
        stats['vad_count_ok']+=int(r['C'])==len(targets)
    print(subset,checks)
ids=re.findall(r'<h3>\d+\. (\d+)',(root/'full/train_listening.html').read_text())
for n in (9,14,15,16,17,19,20):
    r=measure[ids[n-1]]
    print(n,ids[n-1],r['status'],r['vad_first'],r.get('first'),r['vad_C'],r.get('C'),r.get('gaps'))
for uid in ('014040052','human_014040052'):
    print(uid,measure[uid])
