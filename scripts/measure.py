import csv, random, wave, re, itertools, base64, html
from pathlib import Path
import webrtcvad

def load(path):
    return dict(line.strip().split(maxsplit=1) for line in Path(path).read_text().splitlines())

train=load('inputs/meta/train/utt2spk')
test=load('inputs/meta/test/utt2spk')
prompts=load('inputs/meta/train/text')
assert not (set(train.values()) & set(test.values()))
print('split',len(train),len(test),len(set(train.values())),len(set(test.values())))
ids=random.Random(42).sample(sorted(train),10)
def measure(uid):
    p=Path('inputs/speechocean762/WAVE','SPEAKER'+train[uid],uid+'.WAV')
    with wave.open(str(p)) as f:
        assert (f.getframerate(),f.getnchannels(),f.getsampwidth())==(16000,1,2)
        n=f.getnframes()
        assert n<=30*16000
        raw=f.readframes(n)
    vad=webrtcvad.Vad(2)
    flags=[vad.is_speech(raw[i:i+640],16000) for i in range(0,len(raw)-639,640)]
    first=flags.index(True)
    end=len(flags)-flags[::-1].index(True)
    pauses=[]
    for speech, indices in itertools.groupby(range(first,end),key=flags.__getitem__):
        seq=list(indices)
        if not speech and len(seq)>=25: pauses.append((seq[0],seq[-1]+1))
    d=(end-first)/50
    words=len(re.sub(r"[^a-z0-9'\s]",'',prompts[uid].lower()).split())
    mean=sum(b-a for a,b in pauses)/50/len(pauses) if pauses else 0
    return dict(id=uid,speaker=train[uid],prompt=prompts[uid],words=words,start=first/50,end=end/50,D=d,rate=round(words/d,4),C=len(pauses),M=round(mean,4),pauses=' / '.join(f'{a/50:.2f}–{b/50:.2f}' for a,b in pauses),tail_samples=n%320),p

records=[measure(i) for i in ids]
out=Path('results')
out.mkdir(exist_ok=True,parents=True)
with (out/'step2_measurements.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(records[0][0]))
    w.writeheader()
    w.writerows(r for r,p in records)
blocks=[]
for r,p in records:
    print(r)
    uri=base64.b64encode(p.read_bytes()).decode()
    blocks.append(f"""<section><h2>{r['id']} · 화자 {r['speaker']}</h2><p>{html.escape(r['prompt'])}</p><audio controls preload="none" src="data:audio/wav;base64,{uri}"></audio><details><summary>측정값과 검출 구간 보기</summary><p>발화 시작 {r['start']:.2f}초 · 끝 {r['end']:.2f}초 · 내부 긴 쉼 {r['pauses'] or '없음'}</p><p>단어 {r['words']}개 · D {r['D']:.2f}초 · 속도 {r['rate']:.3f}단어/초 · 긴 쉼 {r['C']}회 · 평균 {r['M']:.3f}초</p></details></section>""")
(out/'step2_listen.html').write_text("""<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>학습 발화 10개 청취</title><style>body{max-width:46em;margin:2em auto;padding:0 1em;font:17px/1.6 system-ui;color:#14283b}section{padding:1em 0;border-top:1px solid #ccc}h2{font-size:1.1em}audio{width:min(100%,32em)}summary{cursor:pointer}</style><h1>학습 발화 10개 청취</h1><p>먼저 원음을 듣고 0.5초 이상으로 들린 내부 쉼을 적은 뒤 측정값을 펼치세요. 시각은 원본 시작 기준입니다. 긴 쉼이 0회이면 평균 길이의 입력값은 0입니다.</p>"""+''.join(blocks)+"""<footer><a href="https://www.openslr.org/101/">SpeechOcean762 · 원음 및 라이선스</a></footer></html>""")
