"""Compare duration and frozen-B probes on matched natural utterances."""
from pathlib import Path

import numpy as np
import pandas as pd
from scripts.regression import fit_predict, compare

root=Path(__file__).resolve().parents[2]/'results'
full=root/'full'
out=root/'mfa'
features=pd.read_csv(full/'features.csv',dtype={'id':str,'speaker':str})
mfa=pd.read_csv(out/'measurements.csv',dtype={'key':str}).set_index('key')
if not set(features.id)<=set(mfa.index):
    raise ValueError('Full natural corpus measurements required')
with np.load(full/'vectors.npz') as z:
    assert np.array_equal(z['ids'],features.id)
    B=z['B'].astype(float)
aligned=mfa.reindex(features.id)
speakers=features.speaker.to_numpy()
split=features.split.to_numpy()
results=[]
for target in ('rate','C','M'):
    available=aligned.status.eq('ok').to_numpy()
    if target=='M':
        available &= (features.C.to_numpy()>0)&(aligned.C.to_numpy()>0)
    train=np.flatnonzero(available&(split=='train'))
    test=np.flatnonzero(available&(split=='test'))
    for method,labels in [('VAD',features),('MFA',aligned)]:
        y=labels[target].to_numpy(dtype=float)
        durations=features[['D']].to_numpy()
        frame=pd.DataFrame({'id':features.id.iloc[test].to_numpy(),'speaker':speakers[test],'target':y[test]})
        frame['median']=np.median(y[train])
        alphas={}
        for model,X in [('D',durations),('B',B),('D+B',np.column_stack([durations,B]))]:
            frame[model],alphas[model]=fit_predict(X,y,train,test,speakers,False)
        delta=compare(frame,'D','D+B')
        for model in ('median','D','B','D+B'):
            results.append(dict(method=method,target=target,model=model,train=len(train),test=len(test),
                                alpha=alphas.get(model),mae=(frame[model]-frame.target).abs().mean(),
                                added_B_delta=delta['delta'],low=delta['low'],high=delta['high']))
        frame.to_csv(out/f'probe_{method}_{target}.csv',index=False)
pd.DataFrame(results).to_csv(out/'probes.csv',index=False)
