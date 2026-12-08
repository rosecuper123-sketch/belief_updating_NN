"""Prespecified large-dose one-state interventions; no state clipping or policy changes."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from .followup import OUT as PRIOR,OLD,load,SEEDS,GROUPS
from .followup_causal import response
from .natural_D_scale import cross
from ..common import checkpoint_path,sha256,write_json,null_basis,CONDITIONS
from formal_run_001.formal_osla.test_runner import load_checkpoint

OUT=PRIOR.parent/'large_dose_20261204'
DOSES=(-16.,-8.,-4.,-2.,-1.5,-1.,1.,1.5,2.,4.,8.,16.)

def assess_support(h,low,high,center,precision,radius,baseline_empirical):
    distance=np.einsum('ni,ij,nj->n',h-center,precision,h-center)
    bounded=np.max(np.abs(h),axis=1)<=1
    empirical=bounded&np.all((h>=low)&(h<=high),axis=1)&(distance<=radius)&baseline_empirical
    return bounded,empirical,np.sqrt(np.maximum(distance,0)/radius)

def cell(seed,g,model):
    a,_,source=load(seed,g);old=PRIOR/f'seed_{seed}'/g;dest=OUT/f'seed_{seed}'/g;dest.mkdir(parents=True,exist_ok=True)
    dp=OLD/f'seed_{seed}'/g/'evidence_directions.npz';cp=checkpoint_path(seed)
    dependencies={str(p):sha256(p) for p in (source,dp,cp,old/'causal_states.npz',Path(__file__),Path(__file__).with_name('followup_causal.py'))}
    gate=dest/'complete.json'
    if gate.exists():
        j=json.loads(gate.read_text(encoding='utf-8'));assert j['dependencies']==dependencies
        for n,v in j['outputs'].items():assert sha256(dest/n)==v
        return
    oldgate=json.loads((old/'causal_complete.json').read_text(encoding='utf-8'))
    assert dependencies[str(old/'causal_states.npz')]==oldgate['outputs']['causal_states.npz']
    with np.load(dp) as f:w=f['120_B3_null_weight'];mu,sd=f['120_B3_null_mean_std']
    with np.load(old/'causal_states.npz') as f:
        center=f['center'];precision=f['precision'];radius=float(f['mahalanobis_threshold']);low=f['training_min'];high=f['training_max']
        old_responses=f['responses'].astype(float);base=f['baseline_response'];valid=f['valid'];oldvectors=f['perturbation_vectors']
    oldarms=pd.read_csv(old/'causal_arms.csv')
    h=a['hidden'][140:,:119].astype(float).reshape(-1,16);x=torch.tensor(a['cf_inputs'][140:].reshape(-1,2,7),dtype=torch.float64)
    q=null_basis(a['actor_weight'].ravel());w=q@(q.T@w);norm=np.linalg.norm(w);u=w/norm
    train=a['hidden'][:140].astype(float);natural_h_step=np.linalg.norm(np.diff(train,axis=1),axis=-1).mean()
    unit_sd=np.maximum(train[:,:119].std((0,1)),1e-12)
    distance=np.einsum('ni,ij,nj->n',h-center,precision,h-center)
    baseline_empirical=np.all((h>=low)&(h<=high),axis=1)&(distance<=radius)
    sign=1 if CONDITIONS[g][0]>.5 else -1
    with torch.no_grad():
        raw,L,_=response(model,torch.tensor(h),x,sign);raw=raw.numpy().reshape(60,119,3);L=L.numpy()
    np.testing.assert_allclose(raw,base,atol=1e-11,rtol=1e-10)
    natural=np.diff(base[:,:,0],axis=1);pairvalid=valid[:,:-1]&valid[:,1:]
    LT=a['logits'][:140,:119].astype(float);cf=a['cf_logits'][:140].astype(float);dw=cf[:,:,0]-LT;dl=cf[:,:,1]-LT
    DT=sign*(expit(LT+dw)*(-np.expm1(-dw))-expit(-LT-dl)*(-np.expm1(dl)))
    trainvalid=(expit(LT)>=.01)&(expit(LT)<=.99);crossing=cross(np.nanmean(np.where(trainvalid,DT,np.nan),axis=0))
    time=np.arange(1,120);windows={'full119':np.ones(119,bool),'early30':time<=30}
    if crossing is not None:windows['reversal_neighborhood']=(time>=max(1,crossing-5))&(time<=min(119,crossing+4))
    rng=np.random.default_rng(seed+GROUPS.index(g));directions=[('candidate',0,u)]
    for repeat in range(20):
        v=q@rng.normal(size=15);v/=np.linalg.norm(v);directions.append(('random_null',repeat,v))
        v=v-u*(v@u);v/=np.linalg.norm(v);directions.append(('orthogonal_null',repeat,v))
    armrows=[];metrics=[];curves=[];allD=[];allbounded=[];allemp=[];vectors=[];candidate_response=[];candidate_indices=[]
    reference_error=0.;max_logit_error=0.
    with torch.no_grad():
        for role,repeat,v in directions:
            for dose in DOSES:
                delta=dose*sd/norm*v;hp=h+delta
                rr,ll,_=response(model,torch.tensor(hp),x,sign);rr=rr.numpy().reshape(60,119,3)
                assert np.isfinite(rr).all()
                logit_error=float(np.max(np.abs(ll.numpy()-L)));assert logit_error<1e-10
                max_logit_error=max(max_logit_error,logit_error)
                score_change=float(delta@w/sd)
                if role=='candidate':assert abs(score_change-dose)<1e-9
                if role=='orthogonal_null':assert abs(score_change)<1e-9
                if abs(dose)==1:
                    idx=oldarms.index[(oldarms.role==role)&(oldarms['repeat']==repeat)&(oldarms.dose==dose)][0]
                    np.testing.assert_allclose(delta,oldvectors[idx],atol=1e-12,rtol=1e-12)
                    err=float(np.max(np.abs(rr-old_responses[idx])));reference_error=max(reference_error,err)
                    assert err<1e-6
                bounded,empirical,dist_ratio=assess_support(hp,low,high,center,precision,radius,baseline_empirical)
                bounded=bounded.reshape(60,119);empirical=empirical.reshape(60,119)
                arm=len(armrows);vectors.append(delta);allD.append(rr[:,:,0].astype(np.float32));allbounded.append(bounded);allemp.append(empirical)
                displacement=float(np.linalg.norm(delta))
                armrows.append(dict(arm=arm,role=role,repeat=repeat,dose=dose,score_change_sd=score_change,hidden_l2=displacement,
                    natural_hidden_step=float(natural_h_step),hidden_step_ratio=displacement/natural_h_step,
                    rms_unit_sd=float(np.sqrt(np.mean((delta/unit_sd)**2))),max_unit_displacement=float(np.max(np.abs(delta))),
                    max_hidden_absolute=float(np.max(np.abs(hp))),mean_distance_ratio=float(dist_ratio.mean()),logit_error=logit_error))
                if role!='candidate':continue
                candidate_indices.append(arm);candidate_response.append(rr)
                for scope,sm in [('all',np.ones_like(valid)),('bounded',bounded),('empirical',empirical)]:
                    for window,tm in windows.items():
                        keep=valid&sm&tm[None,:];ne=int(np.any(keep,axis=1).sum());n=int(keep.sum());diff=rr[:,:,0]-base[:,:,0]
                        adjacent=keep[:,:118]&pairvalid
                        # Both endpoints stay inside early/window limits for natural scale.
                        adjacent &= tm[None,1:]
                        natural_abs=float(np.abs(natural[adjacent]).mean()) if adjacent.any() else np.nan
                        pert_abs=float(np.abs(diff[:,:118][adjacent]).mean()) if adjacent.any() else np.nan
                        metrics.append(dict(seed=seed,group=g,dose=dose,scope=scope,window=window,n=n,episodes=ne,qualified=ne>=10,
                            coverage=n/max(1,int((valid&tm[None,:]).sum())),mean_delta=float(diff[keep].mean()) if n else np.nan,
                            mean_abs_delta=float(np.abs(diff[keep]).mean()) if n else np.nan,natural_abs=natural_abs,
                            natural_ratio=pert_abs/natural_abs if natural_abs>1e-12 else np.nan,
                            sign_flip_fraction=float(np.mean(base[:,:,0][keep]*rr[:,:,0][keep]<0)) if n else np.nan,
                            hidden_l2=displacement,hidden_step_ratio=displacement/natural_h_step,
                            rms_unit_sd=armrows[-1]['rms_unit_sd'],mean_distance_ratio=armrows[-1]['mean_distance_ratio']))
                    for t in range(119):
                        keep=valid[:,t]&sm[:,t];n=int(keep.sum())
                        curves.append(dict(seed=seed,group=g,dose=dose,scope=scope,trial=t+1,n=n,
                            D_base=float(base[:,t,0][keep].mean()) if n>=10 else np.nan,
                            D_intervened=float(rr[:,t,0][keep].mean()) if n>=10 else np.nan))
    allD=np.array(allD);allbounded=np.array(allbounded);allemp=np.array(allemp);arms=pd.DataFrame(armrows)
    comparisons=[];dosecomparisons=[]
    for dose in DOSES:
        ci=int(arms.index[(arms.role=='candidate')&(arms.dose==dose)][0]);ri=int(arms.index[(arms.role=='candidate')&(arms.dose==np.sign(dose))][0])
        for scope,support in [('all',None),('bounded',allbounded),('empirical',allemp)]:
            for window,tm in windows.items():
                m=valid&tm[None,:]
                if support is not None:m=m&support[ci]&support[ri]
                ne=int(np.any(m,axis=1).sum())
                dosecomparisons.append(dict(seed=seed,group=g,dose=dose,scope=scope,window=window,n=int(m.sum()),episodes=ne,
                    mean_delta=float((allD[ci]-base[:,:,0])[m].mean()) if ne>=10 else np.nan,
                    reference_delta=float((allD[ri]-base[:,:,0])[m].mean()) if ne>=10 else np.nan))
            for idx,row in arms[(arms.role!='candidate')&(arms.dose==dose)].iterrows():
                for window,tm in windows.items():
                    m=valid&tm[None,:]
                    if support is not None:m=m&support[ci]&support[idx]
                    ne=int(np.any(m,axis=1).sum())
                    comparisons.append(dict(seed=seed,group=g,dose=dose,scope=scope,window=window,control=row.role,repeat=int(row['repeat']),n=int(m.sum()),episodes=ne,
                        paired_delta=float((allD[ci]-allD[idx])[m].mean()) if ne>=10 else np.nan))
    pd.DataFrame(metrics).to_csv(dest/'metrics.csv',index=False);pd.DataFrame(curves).to_csv(dest/'curves.csv',index=False)
    arms.to_csv(dest/'arms.csv',index=False);pd.DataFrame(comparisons).to_csv(dest/'paired_controls.csv',index=False)
    pd.DataFrame(dosecomparisons).to_csv(dest/'matched_reference.csv',index=False)
    np.savez_compressed(dest/'states.npz',base_hidden=h.reshape(60,119,16),perturbation_vectors=np.array(vectors),D=allD,
        bounded=allbounded,empirical=allemp,base_response=base,valid=valid,candidate_indices=np.array(candidate_indices),candidate_response=np.array(candidate_response))
    files=['metrics.csv','curves.csv','arms.csv','paired_controls.csv','matched_reference.csv','states.npz']
    write_json(gate,dict(passed=True,dependencies=dependencies,outputs={n:sha256(dest/n) for n in files},doses=list(DOSES),
        reference_max_error=reference_error,max_logit_error=max_logit_error,training_crossing=crossing,
        interpretation='single-step, natural action fixed; all includes out-of-range stress states; bounded is not empirical manifold or reachability proof',
        reconstruction='base_hidden + perturbation_vectors[arm]; no clipping; sham is base_response'))
    print('LARGE DOSE',seed,g,flush=True)

def worker(seed):
    torch.set_num_threads(1)
    model,_,_=load_checkpoint(checkpoint_path(seed),device=torch.device('cpu'));model=model.double().eval()
    for p in model.parameters():p.requires_grad_(False)
    for g in GROUPS:cell(seed,g,model)

def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int);p.add_argument('--workers',type=int,default=3);args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.seed:worker(args.seed);return
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(args.workers) as pool:
        for _ in pool.map(worker,SEEDS):pass
if __name__=='__main__':main()
