"""Compare archived one-step interventions with matched natural adjacent D changes."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import expit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .followup import OUT as SOURCE,load,SEEDS,GROUPS
from ..common import CONDITIONS,write_json,sha256
OUT=SOURCE.parent/'natural_D_scale_20261204'

def cross(v):
    for t in range(1,len(v)-4):
        if np.any(v[:t]>0) and np.all(v[t:t+5]<0):return t+1
    return None

def main():
    OUT.mkdir(parents=True,exist_ok=True);rows=[];controls=[];crossings=[];sources=[]
    for seed in SEEDS:
        for g in GROUPS:
            a,_,source=load(seed,g);d=SOURCE/f'seed_{seed}'/g
            gate=json.loads((d/'causal_complete.json').read_text(encoding='utf-8'))
            assert sha256(d/'causal_states.npz')==gate['outputs']['causal_states.npz']
            arms=pd.read_csv(d/'causal_arms.csv');L=a['logits'][:,:119].astype(float);cf=a['cf_logits'].astype(float)
            dw=cf[:,:,0]-L;dl=cf[:,:,1]-L
            D=(expit(L+dw)*(-np.expm1(-dw))-expit(-L-dl)*(-np.expm1(dl)))*(1 if CONDITIONS[g][0]>.5 else -1)
            valid=(expit(L)>=.01)&(expit(L)<=.99)
            curve=np.nanmean(np.where(valid[:140],D[:140],np.nan),axis=0);center=cross(curve)
            crossings.append(dict(seed=seed,group=g,training_crossing=center,early_crossing=center is not None and center<=30))
            with np.load(d/'causal_states.npz') as f:
                base=f['baseline_response'][:,:,0];response=f['responses'][:,:,:,0].astype(float);support=f['natural_support'];vv=f['valid']
            np.testing.assert_allclose(base,D[140:],atol=2e-6,rtol=1e-5)
            natural=np.diff(base,axis=1);both=vv[:,:-1]&vv[:,1:];same_action=a['actions'][140:,:118]==a['actions'][140:,1:119]
            candidate=arms.index[arms.role=='candidate'].to_numpy();common=np.all(support[candidate,:,:118],axis=0)
            times=np.arange(1,119);windows={'full119':np.ones(118,bool),'early30':times<=29}
            if center is not None:windows['reversal_neighborhood']=(times>=max(1,center-5))&(times<=min(118,center+4))
            for i in candidate:
                dose=float(arms.loc[i,'dose']);change=response[i,:,:118]-base[:,:118]
                for scope,sm in [('all',np.ones_like(both)),('dose_support',support[i,:,:118]),('common_dose_support',common)]:
                    for action,am in [('all_actions',np.ones_like(both)),('same_action',same_action)]:
                        for window,tm in windows.items():
                            m=both&sm&am&tm[None,:];ne=np.any(m,axis=1).sum()
                            if ne<10:continue
                            n=natural[m];c=change[m];den=np.mean(np.abs(n));magnitude=np.mean(np.abs(c))
                            rows.append(dict(seed=seed,group=g,dose=dose,scope=scope,action=action,window=window,n=int(m.sum()),episodes=int(ne),
                                coverage=float(m.sum()/max(1,(both&am&tm[None,:]).sum())),natural_signed=n.mean(),natural_abs=np.abs(n).mean(),
                                natural_median_abs=np.median(np.abs(n)),perturbed_signed=c.mean(),perturbed_abs=magnitude,
                                magnitude_ratio=magnitude/den if den>1e-12 else np.nan,
                                systematic_ratio=abs(c.mean())/den if den>1e-12 else np.nan,
                                greater_fraction=float(np.mean(np.abs(c)>np.abs(n)))))
                for j,r in arms[(arms.role!='candidate')&(arms.dose==dose)].iterrows():
                    diff=change-(response[j,:,:118]-base[:,:118])
                    for window,tm in windows.items():
                        m=both&common&support[j,:,:118]&tm[None,:];ne=np.any(m,axis=1).sum()
                        if ne<10:continue
                        den=np.abs(natural[m]).mean()
                        controls.append(dict(seed=seed,group=g,dose=dose,control=r.role,repeat=int(r['repeat']),window=window,
                            n=int(m.sum()),episodes=int(ne),natural_abs=den,specific_signed=diff[m].mean(),specific_abs=np.abs(diff[m]).mean(),
                            specific_systematic_ratio=abs(diff[m].mean())/den if den>1e-12 else np.nan))
            sources.append(dict(seed=seed,group=g,source=str(source),source_sha256=sha256(source),causal_sha256=gate['outputs']['causal_states.npz']))
        print('NATURAL SCALE',seed,flush=True)
    r=pd.DataFrame(rows);r.to_csv(OUT/'network_metrics.csv',index=False);c=pd.DataFrame(controls);c.to_csv(OUT/'paired_controls.csv',index=False)
    pd.DataFrame(crossings).to_csv(OUT/'training_crossings.csv',index=False)
    ranking=pd.read_csv(SOURCE.parent.parent/'ranking/network_ranking_20261203.csv');r=r.merge(ranking[['seed','ranking_code']],on='seed',validate='many_to_one');r.to_csv(OUT/'network_metrics.csv',index=False)
    rng=np.random.default_rng(20261204);summaries=[]
    keys=['group','dose','scope','action','window']
    for key,frame in r.groupby(keys):
        result=dict(zip(keys,key));result['networks']=len(frame)
        for field in ('natural_signed','natural_abs','natural_median_abs','perturbed_signed','perturbed_abs','magnitude_ratio','systematic_ratio','greater_fraction','coverage'):
            v=frame[field].dropna().to_numpy();bs=v[rng.integers(0,len(v),(10000,len(v)))].mean(1)
            result.update({field:float(v.mean()),field+'_median':float(np.median(v)),field+'_lo':float(np.quantile(bs,.025)),field+'_hi':float(np.quantile(bs,.975))})
        summaries.append(result)
    summary=pd.DataFrame(summaries);summary.to_csv(OUT/'summary.csv',index=False)
    # Controls are averaged within each network before summarizing; random directions are not independent subjects.
    nc=c.groupby(['seed','group','dose','control','window']).mean(numeric_only=True).reset_index();nc.to_csv(OUT/'network_control_metrics.csv',index=False)
    cc=nc.groupby(['group','dose','control','window'])[['specific_signed','specific_abs','specific_systematic_ratio']].mean().reset_index();cc.to_csv(OUT/'control_summary.csv',index=False)
    fig,axes=plt.subplots(2,4,figsize=(16,7))
    for row,window in enumerate(('early30','full119')):
        for ax,g in zip(axes[row],GROUPS):
            z=summary[(summary.group==g)&(summary.scope=='common_dose_support')&(summary.action=='all_actions')&(summary.window==window)].sort_values('dose')
            ax.errorbar(z.dose,100*z.magnitude_ratio,yerr=[100*(z.magnitude_ratio-z.magnitude_ratio_lo),100*(z.magnitude_ratio_hi-z.magnitude_ratio)],marker='o',label='Mean absolute intervention')
            ax.plot(z.dose,100*z.systematic_ratio,'s--',label='Absolute mean intervention')
            ax.set_title(g+' '+window);ax.set_xlabel('Evidence dose (training SD)');ax.set_ylabel('% of mean absolute natural step')
            ax.axhline(100,color='gray',ls=':')
    axes[0,0].legend(fontsize=7);fig.tight_layout();fig.savefig(OUT/'natural_scale.png',dpi=150);plt.close(fig)
    write_json(OUT/'audit.json',dict(passed=True,networks=30,cells=120,sources=sources,script_sha256=sha256(Path(__file__)),
        natural='D(t+1)-D(t); endpoints both valid; 118 adjacent differences from119 states',
        intervention='D(h_t+delta)-D(h_t), archived single-step fixed natural action',
        primary='common support across all four candidate doses; ratio of within-network mean absolute quantities, not trialwise ratios',
        reversal_window='training-only first sustained five-negative crossing with prior positive; pair origins crossing-5 through crossing+4',
        limitations='natural differences include actual feedback, action changes, time and token changes; same-action sensitivity saved; no new larger doses run'))

if __name__=='__main__':main()
