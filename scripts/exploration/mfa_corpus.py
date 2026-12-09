"""Prepare blind English ASR transcripts and MFA inputs. No reference prompts."""
import argparse
import csv
import os
import re
from pathlib import Path

from faster_whisper import WhisperModel

root=Path(__file__).resolve().parents[2]
full=root/'results/full'
out=root/'results/mfa'
out.mkdir(exist_ok=True)
parser=argparse.ArgumentParser()
parser.add_argument('--full',action='store_true')
args=parser.parse_args()
rows={r['id']:r for r in csv.DictReader((full/'features.csv').open())}
def original(uid):
    return root/'inputs/speechocean762/WAVE'/('SPEAKER'+rows[uid]['speaker'])/(uid+'.WAV')
ids=re.findall(r'<h3>\d+\. (\d+)',(full/'train_listening.html').read_text())
samples={uid:(uid,original(uid)) for uid in ([*rows] if args.full else ids+['014040052'])}
for condition in ['pause_pairs','pause_pairs_wide']:
    for path in sorted((root/'results'/condition).glob('*.wav')):
        uid=path.stem.split('_')[0]
        samples[condition+'_'+path.stem]=(uid,path)
        samples[uid]=(uid,original(uid))
cache=Path.home()/'.cache/huggingface/hub/models--Systran--faster-whisper-base.en/snapshots'
model=WhisperModel(str(next(cache.glob('*/model.bin')).parent),device='cpu',compute_type='int8',cpu_threads=4)
for name,(uid,path) in samples.items():
    folder=out/'corpus'/rows[uid]['speaker']
    folder.mkdir(exist_ok=True,parents=True)
    wav=folder/(name+'.wav')
    if not wav.exists():os.link(path,wav)
    lab=wav.with_suffix('.lab')
    if not lab.exists():
        segments,_=model.transcribe(str(path),language='en',beam_size=5,vad_filter=False,condition_on_previous_text=False)
        text=' '.join(s.text.strip() for s in segments).strip()
        temp=lab.with_suffix('.tmp')
        temp.write_text(text);temp.replace(lab)
control=out/'corpus'/rows['014040052']['speaker']/'human_014040052.wav'
if not control.exists():os.link(original('014040052'),control)
control.with_suffix('.lab').write_text('one two three')
print('Prepared',len(samples),'utterances',flush=True)
