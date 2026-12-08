"""Predict feedback responses from episode-cross-fitted population evidence scores."""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from ..common import DEFAULT_OUT,SEEDS,GROUPS,CONDITIONS,sha256,write_json
from .population_evidence import OUT


def cell(seed,group):
    dest=OUT/f'seed_{seed}'/group
    complete=json.loads((dest/'complete.json').read_text(encoding='utf-8'))
    for name,digest in complete['output_hashes'].items():assert sha256(dest/name)==digest
    source=Path(complete['source']);assert sha256(source)==complete['source_sha256']
    with np.load(source) as f:
        h=f['hidden'][:,:119].astype(float);L=f['logits'][:,:119].astype(float)
        cf=f['cf_logits'].astype(float);inp=f['inputs'][:,:119].astype(float)
        a=f['actions'][:,:119];O=f['recent_outcomes'][:,:119];V=f['recent_valid'][:,:119];outcomes=f['outcomes'].astype(float)
    p=expit(L);pc=expit(cf);dw=cf[:,:,0]-L;dl=cf[:,:,1]-L
    aw=(pc[:,:,0]-p)/(1-p);al=(p-pc[:,:,1])/p
    D=al-aw if CONDITIONS[group][0]<.5 else aw-al
    valid=(p>=.01)&(p<=.99)&np.isfinite(D)
    assert np.isfinite(dw).all() and np.isfinite(dl).all()
    cue=CONDITIONS[group][0];increments=outcomes*np.log(.5/cue)+(1-outcomes)*np.log(.5/(1-cue))
    E=np.c_[np.zeros(200),np.cumsum(increments,1)[:,:-1]][:,:119]
    time=np.broadcast_to(np.arange(119)[None,:]/119,L.shape)
    base=np.concatenate([np.stack([L,p,a,inp[:,:,3],time,inp[:,:,2]],-1),O,V],-1)
    rows=[];bins=[];predictions={};models={}
    with np.load(dest/'evidence_directions.npz') as decoder:
        for stop,ds in [(30,30),(119,120)]:
            score=np.concatenate([decoder[f'{ds}_B3_null_oof'][:,:stop],decoder[f'{ds}_B3_null_evaluation'][:,:stop]])
            assert score.shape==(200,stop)
            # Check all training-score folds are true episode holdouts.
            held=[]
            for j in range(5):
                tr=decoder[f'{ds}_B3_null_fold{j}_train_episodes'];va=decoder[f'{ds}_B3_null_fold{j}_valid_episodes']
                assert not set(tr)&set(va);held.extend(va.tolist())
            assert sorted(held)==list(range(140))
            xs={'base':base[:,:stop],'external_evidence':np.concatenate([base[:,:stop],E[:,:stop,None]],-1),
                'internal_score':np.concatenate([base[:,:stop],score[:,:,None]],-1),
                'full_hidden':np.concatenate([base[:,:stop],h[:,:stop]],-1)}
            for target,truth,mask in [('D',D[:,:stop],valid[:,:stop]),('delta_win',dw[:,:stop],np.ones((200,stop),bool)),('delta_loss',dl[:,:stop],np.ones((200,stop),bool))]:
                yt=truth[:140].ravel();ye=truth[140:].ravel();tr=mask[:140].ravel();ev=mask[140:].ravel()
                predictions[f'{stop}_{target}_truth']=truth[140:];predictions[f'{stop}_{target}_valid']=mask[140:]
                for name,x in xs.items():
                    train=x[:140].reshape(-1,x.shape[-1]);test=x[140:].reshape(-1,x.shape[-1])
                    model=HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=15,l2_regularization=1,
                        early_stopping=False,random_state=20261128).fit(train[tr],yt[tr])
                    pred=model.predict(test);err=np.mean((ye[ev]-pred[ev])**2);var=np.var(ye[ev])
                    rows.append(dict(seed=seed,group=group,stop=stop,target=target,model=name,
                        r2=1-err/var,mse=err,rmse=np.sqrt(err),n=int(ev.sum()),valid_fraction=float(ev.mean())))
                    key=f'{stop}_{target}_{name}';predictions[key]=pred.reshape(60,stop);models[key]=model
            predictions[f'{stop}_internal_score']=score[140:]
            # Training-defined quintiles of logit and tertiles of OOF score.
            le=np.unique(np.quantile(L[:140,:stop],np.linspace(0,1,6)))
            se=np.unique(np.quantile(score[:140],np.linspace(0,1,4)))
            if len(le)>1 and len(se)>1:
                li=np.searchsorted(le[1:-1],L[140:,:stop],side='right')
                si=np.searchsorted(se[1:-1],score[140:],side='right')
                for j in range(len(le)-1):
                    for k in range(len(se)-1):
                        # Do not extrapolate beyond training support.
                        keep=(li==j)&(si==k)&valid[140:,:stop]&(L[140:,:stop]>=le[0])&(L[140:,:stop]<=le[-1])&(score[140:]>=se[0])&(score[140:]<=se[-1])
                        ne=int(np.any(keep,axis=1).sum());n=int(keep.sum())
                        row=dict(seed=seed,group=group,stop=stop,logit_bin=j,score_bin=k,n=n,episodes=ne,display=ne>=10,
                            logit_left=le[j],logit_right=le[j+1],score_left=se[k],score_right=se[k+1])
                        for name,arr in [('score',score[140:]),('L',L[140:,:stop]),('D',D[140:,:stop]),('delta_win',dw[140:,:stop]),('delta_loss',dl[140:,:stop])]:
                            row['mean_'+name]=float(arr[keep].mean()) if n else np.nan
                        bins.append(row)
    pd.DataFrame(rows).to_csv(dest/'response_metrics.csv',index=False)
    pd.DataFrame(bins).to_csv(dest/'conditional_bins.csv',index=False)
    np.savez_compressed(dest/'response_predictions.npz',**predictions)
    joblib.dump(models,dest/'response_models.joblib',compress=3)
    write_json(dest/'response_complete.json',dict(seed=seed,group=group,passed=True,crossfit_verified=True,source_sha256=sha256(source),
        outputs={name:sha256(dest/name) for name in ['response_metrics.csv','conditional_bins.csv','response_predictions.npz','response_models.joblib']}))
    print('RESPONSE COMPLETE',seed,group,flush=True)


def worker(seed):
    with threadpool_limits(1):
        for group in GROUPS:cell(seed,group)


def main():
    assert (OUT/'decoding_gate.json').exists()
    gate=json.loads((OUT/'decoding_gate.json').read_text(encoding='utf-8'));assert gate['passed'] and gate['cells']==120
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(3) as pool:
        for _ in pool.map(worker,SEEDS):pass


if __name__=='__main__':main()
