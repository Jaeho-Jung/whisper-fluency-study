"""Verify the persisted arrays against the manifests and the earlier CPU pilot."""
import csv
import json
from collections import Counter
from pathlib import Path
import numpy as np

def read_rows(path, encoding='utf-8'):
    with path.open(encoding=encoding,newline='') as f:
        return list(csv.DictReader(f))

def verify():
    root=Path('results')
    full=root/'full'
    rows=read_rows(full/'features.csv')
    by_id={r['id']:r for r in rows}
    manifest={}
    for split in ('train','test'):
        pairs=(Path('inputs/meta')/split/'utt2spk').read_text().splitlines()
        for pair in pairs:
            uid,spk=pair.split()
            assert uid not in manifest
            manifest[uid]=(spk,split)
    assert len(rows)==len(by_id)==5000 and {uid:(r['speaker'],r['split']) for uid,r in by_id.items()}==manifest
    valid=[r for r in rows if r['status']=='ok']
    with np.load(full/'vectors.npz') as data:
        ids=data['ids'].tolist()
        B=data['B']
    assert ids==[r['id'] for r in valid] and B.shape==(len(ids),512) and np.isfinite(B).all()
    for r in valid:
        assert round((float(r['end'])-float(r['start']))*50)==int(r['valid_frames'])
    positions={uid:i for i,uid in enumerate(ids)}
    with np.load(root/'vectors.npz') as pilot:
        difference=float(np.abs(B[[positions[i] for i in pilot['ids']]]-pilot['B']).max())
    assert difference<1e-4
    pilot_rows=read_rows(root/'step2_measurements.csv','utf-8-sig')
    for p in pilot_rows:
        for field in ['D','rate','C','M','start','end']:
            assert abs(float(by_id[p['id']][field])-float(p[field]))<0.000051
    counts={}
    for split in ('train','test'):
        part=[r for r in rows if r['split']==split]
        good=[r for r in part if r['status']=='ok']
        counts[split]=dict(total=len(part),status=dict(Counter(r['status'] for r in part)),valid_speakers=len({r['speaker'] for r in good}),no_long_pause=sum(int(r['C'])==0 for r in good))
    train_prompts={r['prompt'].lower().strip() for r in rows if r['split']=='train'}
    test_rows=[r for r in rows if r['split']=='test']
    shared=sum(r['prompt'].lower().strip() in train_prompts for r in test_rows)
    summary=dict(test_utterances_with_prompt_seen_in_train=shared,splits=counts,paired=len(valid),B_shape=B.shape,cpu_pilot_max_difference=difference,pilot_A_matched=len(pilot_rows),score_labels_used=False)
    (full/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
if __name__=='__main__':
    verify()
