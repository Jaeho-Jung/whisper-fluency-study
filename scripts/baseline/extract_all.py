"""Extract paired A and B on the official splits. Commit each utterance for restart."""
import csv
import itertools
import json
import re
import sqlite3
import argparse
import time
import wave
from pathlib import Path

import numpy as np
import webrtcvad
from scripts.encoder import ROOT, encode

OUT = Path('results/full')
OUT.mkdir(exist_ok=True)
META = Path('inputs/meta')
def read_pairs(path):
    return dict(line.split(maxsplit=1) for line in path.read_text().splitlines())

def extract(path, prompt):
    with wave.open(str(path)) as audio:
        assert (audio.getframerate(),audio.getnchannels(),audio.getsampwidth()) == (16000,1,2)
        n = audio.getnframes()
        raw = audio.readframes(n)
    assert len(raw) == n*2
    if n > 480000:
        return {'status':'over_30s'}, None
    vad = webrtcvad.Vad(2)
    flags = [vad.is_speech(raw[i:i+640],16000) for i in range(0,len(raw)-639,640)]
    if not any(flags):
        return {'status':'no_speech'}, None
    first = flags.index(True)
    end = len(flags) - flags[::-1].index(True)
    pauses = []
    for speech, group in itertools.groupby(enumerate(flags[first:end],first), key=lambda pair: pair[1]):
        indices = [i for i,_ in group]
        if not speech and len(indices)>=25:
            pauses.append((indices[0],indices[-1]+1))
    words = len(re.sub(r"[^a-z0-9'\s]",'',prompt.lower()).split())
    duration = (end-first)/50
    samples = np.frombuffer(raw[first*640:end*640],dtype='<i2').astype(np.float32)/32768
    vector, valid, _ = encode(samples)
    assert valid == end-first and vector.shape == (512,) and np.isfinite(vector).all()
    row = dict(status='ok',words=words,start=first/50,end=end/50,D=duration,rate=words/duration,
               C=len(pauses),M=sum(b-a for a,b in pauses)/50/len(pauses) if pauses else 0,
               pauses=[(a/50,b/50) for a,b in pauses],valid_frames=valid,tail_samples=n%320)
    return row, vector.astype('<f4').tobytes()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--streaming',action='store_true',help='Wait up to five minutes without new input during corpus download')
    streaming=parser.parse_args().streaming
    db=sqlite3.connect(OUT/'checkpoint.sqlite')
    db.execute('create table if not exists features (id text primary key, record text, vector blob)')
    done={r[0] for r in db.execute('select id from features')}
    speakers={s:read_pairs(META/s/'utt2spk') for s in ['train','test']}
    assert not set(speakers['train'].values()) & set(speakers['test'].values())
    pending=[]
    for split,mapping in speakers.items():
        prompts=read_pairs(META/split/'text')
        assert len(mapping)==2500 and mapping.keys()==prompts.keys()
        pending.extend((uid,spk,split,prompts[uid]) for uid,spk in mapping.items() if uid not in done)
    last_progress=time.monotonic()
    while pending:
        remaining=[]
        for uid,spk,split,prompt in sorted(pending):
            path=ROOT/f'SPEAKER{spk}'/f'{uid}.WAV'
            if streaming and (not path.exists() or time.time()-path.stat().st_ctime<2):
                remaining.append((uid,spk,split,prompt))
                continue
            record,vector=extract(path,prompt)
            record.update(id=uid,speaker=spk,split=split,prompt=prompt)
            with db:
                db.execute('insert into features values(?,?,?)',(uid,json.dumps(record),vector))
            done.add(uid)
            last_progress=time.monotonic()
            if len(done)%250==0:
                print(len(done),flush=True)
        pending=remaining
        if pending:
            if time.monotonic()-last_progress>300:
                raise FileNotFoundError(f'{len(pending)} pending files')
            time.sleep(2)
    assert len(done)==5000
    ids=[]; vectors=[]; rows=[]
    for uid,record,blob in db.execute('select id,record,vector from features order by id'):
        rows.append(json.loads(record))
        if blob is not None:
            ids.append(uid)
            vectors.append(np.frombuffer(blob,dtype='<f4'))
    fields=['id','speaker','split','status','prompt','words','start','end','D','rate','C','M','pauses','valid_frames','tail_samples']
    with (OUT/'features.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    np.savez_compressed(OUT/'vectors.npz',ids=ids,B=np.stack(vectors))
    db.close()

if __name__=='__main__':
    main()
