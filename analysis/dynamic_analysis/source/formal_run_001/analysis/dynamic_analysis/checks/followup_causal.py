"""Single-state null-space interventions and autograd/finite-difference checks."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.covariance import LedoitWolf
from .followup import load,destination,TRAIN,EVAL,OLD,SEEDS,GROUPS
from ..common import checkpoint_path,sha256,write_json,CONDITIONS,null_basis
from formal_run_001.formal_osla.test_runner import load_checkpoint

def response(model,h,x,sign):
    L=model.actor(h).squeeze(-1)
    c=torch.stack([model.actor(model.core(x[:,j],h)).squeeze(-1) for j in (0,1)],-1)
    dw=c[:,0]-L;dl=c[:,1]-L
    # Exact probability-normalized response, stable in saturated sigmoid tails.
    aw=torch.sigmoid(L+dw)*(-torch.expm1(-dw))
    al=torch.sigmoid(-L-dl)*(-torch.expm1(dl))
    return torch.stack([sign*(aw-al),dw,dl],-1),L,c

def cell(seed,g,model):
    a,y,source=load(seed,g);d=destination(seed,g);cp=checkpoint_path(seed)
    direction=OLD/f'seed_{seed}'/g/'evidence_directions.npz'
    deps={str(p):sha256(p) for p in (source,cp,direction,Path(__file__))}
    gate=d/'causal_complete.json'
    if gate.exists():
        j=json.loads(gate.read_text(encoding='utf-8'));assert j['dependencies']==deps
        for name,digest in j['outputs'].items():assert sha256(d/name)==digest
        return
    with np.load(direction) as f:w=f['120_B3_null_weight'];mu,sd=f['120_B3_null_mean_std']
    actor=a['actor_weight'].ravel().astype(float);q=null_basis(actor)
    w=q@(q.T@w);norm=np.linalg.norm(w)
    assert norm>1e-10 and sd>1e-10
    u=w/norm;sign=1 if CONDITIONS[g][0]>.5 else -1
    hh=a['hidden'][EVAL,:119].astype(float);x=torch.tensor(a['cf_inputs'][EVAL].reshape(-1,2,7),dtype=torch.float64)
    h=torch.tensor(hh.reshape(-1,16),dtype=torch.float64,requires_grad=True)
    original=h.detach().clone();r,L,c=response(model,h,x,sign)
    np.testing.assert_allclose(c.detach().numpy(),a['cf_logits'][EVAL].reshape(-1,2),atol=1e-5,rtol=1e-5)
    grads=[]
    for j in range(3):grads.append(torch.autograd.grad(r[:,j].sum(),h,retain_graph=True)[0].detach().numpy())
    grad=np.stack(grads,1);gp=grad@q@q.T;dd=grad@u
    checks=[]
    with torch.no_grad():
        for step in (1e-3,1e-4,1e-5):
            rp=response(model,h+torch.tensor(step*u),x,sign)[0];rm=response(model,h-torch.tensor(step*u),x,sign)[0]
            fd=((rp-rm)/(2*step)).numpy();err=np.max(np.abs(fd-dd),axis=0)
            checks.append(dict(step=step,max_error=err.tolist()))
        assert max(checks[-1]['max_error'])<1e-6
    cos=(gp@u)/np.maximum(np.linalg.norm(gp,axis=-1),1e-12)
    train=a['hidden'][TRAIN,:119].reshape(-1,16).astype(float)
    cov=LedoitWolf().fit(train);radius=np.quantile(cov.mahalanobis(train),.99)
    low,high=train.min(0),train.max(0)
    rng=np.random.default_rng(seed+GROUPS.index(g));directions=[('candidate',0,u)]
    for j in range(20):
        v=q@rng.normal(size=15);v/=np.linalg.norm(v);directions.append(('random_null',j,v))
        v=v-u*(v@u);v/=np.linalg.norm(v);directions.append(('orthogonal_null',j,v))
    raw=r.detach().numpy();baseL=L.detach().numpy();valid=(1/(1+np.exp(-baseL))>=.01)&(1/(1+np.exp(-baseL))<=.99)
    rows=[];curves=[];vectors=[];responses=[];support=[];candidate_states=[];labels=[]
    h0=hh.reshape(-1,16)
    baseline_support=(cov.mahalanobis(h0)<=radius)&np.all((h0>=low)&(h0<=high),axis=1)
    with torch.no_grad():
        for role,repeat,v in directions:
            for dose in (-1.,-.5,.5,1.):
                delta=dose*sd/norm*v;hp=h0+delta
                rr,ll,cc=response(model,torch.tensor(hp),x,sign);rr=rr.numpy()
                jump=np.max(np.abs(ll.numpy()-baseL));assert jump<1e-10
                change=delta@w/sd
                if role=='candidate':assert abs(change-dose)<1e-10;candidate_states.append(hp.reshape(60,119,16).astype(np.float32))
                if role=='orthogonal_null':assert abs(change)<1e-10
                inside=(np.max(np.abs(hp),axis=1)<=1)&np.all((hp>=low)&(hp<=high),axis=1)&(cov.mahalanobis(hp)<=radius)&baseline_support
                diff=rr-raw
                labels.append(dict(role=role,repeat=repeat,dose=dose,score_change_sd=change))
                vectors.append(delta);responses.append(rr.reshape(60,119,3).astype(np.float32));support.append(inside.reshape(60,119))
                for target,j in [('D',0),('delta_win',1),('delta_loss',2)]:
                    for scope,mask in [('all',valid if j==0 else np.ones(len(hp),bool)),('natural_support',inside&(valid if j==0 else True))]:
                        for stop in (30,119):
                            keep=mask.reshape(60,119)[:,:stop];vals=diff[:,j].reshape(60,119)[:,:stop]
                            rows.append(dict(seed=seed,group=g,role=role,repeat=repeat,dose=dose,target=target,scope=scope,stop=stop,
                                n=int(keep.sum()),support_fraction=float(keep.mean()),mean_delta=float(vals[keep].mean()) if keep.any() else np.nan,
                                mean_abs_delta=float(np.abs(vals[keep]).mean()) if keep.any() else np.nan,logit_error=jump,score_change_sd=change))
                    if role=='candidate':
                        for t in range(119):
                            keep=inside.reshape(60,119)[:,t]&(valid.reshape(60,119)[:,t] if j==0 else True)
                            vals=diff[:,j].reshape(60,119)[:,t]
                            curves.append(dict(seed=seed,group=g,dose=dose,target=target,trial=t+1,n=int(keep.sum()),
                                mean_delta=float(vals[keep].mean()) if keep.any() else np.nan))
    assert torch.equal(h.detach(),original)
    pd.DataFrame(rows).to_csv(d/'causal_metrics.csv',index=False);pd.DataFrame(curves).to_csv(d/'causal_trial_curves.csv',index=False)
    pd.DataFrame(labels).to_csv(d/'causal_arms.csv',index=False)
    np.savez_compressed(d/'causal_states.npz',base_hidden=hh.astype(np.float32),perturbation_vectors=np.array(vectors),
        candidate_hidden=np.array(candidate_states),responses=np.array(responses),natural_support=np.array(support),baseline_response=raw.reshape(60,119,3),
        gradient=grad.reshape(60,119,3,16),null_cosine=cos.reshape(60,119,3),directional_derivative=dd.reshape(60,119,3),
        evidence_direction=u,score_sd=sd,valid=valid.reshape(60,119),mahalanobis_threshold=radius,
        precision=cov.precision_,center=cov.location_,training_min=low,training_max=high)
    names=['causal_metrics.csv','causal_trial_curves.csv','causal_arms.csv','causal_states.npz']
    write_json(gate,dict(passed=True,dependencies=deps,outputs={n:sha256(d/n) for n in names},finite_difference=checks,
        intervention='one_step_archived_natural_action_fixed',reconstruction='all hidden states = base_hidden + perturbation_vectors[arm]',
        support='paired natural training minmax, absolute <=1 and training LedoitWolf Mahalanobis <=99th percentile'))
    print('CAUSAL',seed,g,flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int);args=p.parse_args();torch.set_num_threads(1)
    for seed in (args.seed,) if args.seed else SEEDS:
        model,_,_=load_checkpoint(checkpoint_path(seed),device=torch.device('cpu'));model=model.double().eval()
        for p in model.parameters():p.requires_grad_(False)
        for g in GROUPS:cell(seed,g,model)
if __name__=='__main__':main()
