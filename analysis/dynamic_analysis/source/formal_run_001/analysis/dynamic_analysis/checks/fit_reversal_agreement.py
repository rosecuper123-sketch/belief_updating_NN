"""Compare existing M3 posteriors with same-episode RNN counterfactual reversals."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from ..common import DEFAULT_OUT,FORMAL_ROOT,GROUPS,CONDITIONS,sha256,write_json

OUT=DEFAULT_OUT.parent/'fit_reversal_agreement_20261130'
FIT=FORMAL_ROOT/'analysis/fitting_NN'

def crossings(x,run=5):
    x=np.atleast_2d(x)
    positive=np.cumsum(x>0,axis=1)>0
    windows=np.lib.stride_tricks.sliding_window_view(x,run,axis=1)
    valid=np.all(windows<0,axis=-1)
    prior=np.column_stack([np.zeros(len(x),bool),positive[:,:-1]])[:,:valid.shape[1]]
    valid &= prior
    return np.where(valid.any(1),valid.argmax(1)+1,np.nan)

def policy_alphas(L,cf):
    p=expit(L);pc=expit(cf)
    aw=np.divide(pc[...,0]-p,1-p,out=np.full_like(p,np.nan),where=1-p>0)
    al=np.divide(p-pc[...,1],p,out=np.full_like(p,np.nan),where=p>0)
    good=(p>=.01)&(p<=.99)
    return np.where(good,aw,np.nan),np.where(good,al,np.nan)

def main():
    manifest= pd.read_csv(FIT/'metrics/m3_sampling_manifest.csv')
    prov=pd.read_csv(FIT/'metrics/fit_provenance.csv').query("model=='M3'").set_index('group')
    assert len(manifest)==120 and not manifest.duplicated(['group','network_seed']).any()
    records=[];curves=[];sources=[];postrows=[];checks=[]
    for group in GROUPS:
        print('Comparing',group,flush=True)
        fitpath=FIT/f'fits/M3_condA_{group}_final/fit.rds'
        assert sha256(fitpath)==prov.loc[group,'fit_rds_sha256']
        longpath=FIT/f'metrics/formal_osla__h16_b200__{group}_m3_subjects.csv'
        assert sha256(longpath)==prov.loc[group,'trials_csv_sha256']
        assert sha256(FIT/f'data/formal_osla__h16_b200__{group}.rds')==prov.loc[group,'data_rds_sha256']
        long=pd.read_csv(longpath);inp=pd.read_csv(OUT/f'fitted_inputs_{group}.csv')
        draws=pd.read_csv(OUT/f'parameter_draws_{group}.csv.gz')
        gqcheck=pd.read_csv(OUT/f'generated_check_{group}.csv')
        summary=pd.read_csv(FIT/f'fits/M3_condA_{group}_final/parameter_summary.csv').set_index('variable')
        n=len(draws);sign=-1 if CONDITIONS[group][0]<.5 else 1
        for row in manifest[manifest.group==group].itertuples():
            seed=int(row.network_seed);ep=int(row.episode_id);sub=int(row.subject_index)+1
            path=DEFAULT_OUT/'extracted'/f'seed_{seed}'/f'{group}.npz'
            digest=sha256(path);assert digest==json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))['output_sha256']
            with np.load(path) as f:
                outcomes=f['outcomes'][ep].copy();actions=f['actions'][ep].copy()
                aw,al=policy_alphas(f['logits'][ep,:119].astype(float),f['cf_logits'][ep].astype(float))
                cfD=sign*(aw-al)
                wa,la=policy_alphas(f['logits'][140:,:119].astype(float),f['cf_logits'][140:].astype(float))
                avgD=np.nanmean(sign*(wa-la),axis=0)
            q=long[long.subject_index==sub-1].sort_values('trial_in_block')
            ri=inp[inp.subject==sub].sort_values('trial')
            assert len(q)==len(ri)==120
            np.testing.assert_array_equal(q.reward,outcomes);np.testing.assert_array_equal(q.choice,actions)
            np.testing.assert_array_equal(ri.outcome,outcomes);np.testing.assert_array_equal(ri.choice,actions)
            assert np.allclose(q.p0,CONDITIONS[group][0]) and np.allclose(ri.p0,q.p0)
            k=float(ri.k.iloc[0]);assert ri.k.nunique()==1
            p0=CONDITIONS[group][0]
            params={v:draws[f'{v}[{sub}]'].to_numpy() for v in ('lr_pos1','lr_pos2','lr_neg1','lr_neg2','theta','tau')}
            E=np.r_[0,np.cumsum(outcomes[:-1]*np.log(.5/p0)+(1-outcomes[:-1])*np.log(.5/(1-p0)))]
            w=expit(k*(E[None,:]-params['theta'][:,None]))
            ap=(1-w)*params['lr_pos1'][:,None]+w*params['lr_pos2'][:,None]
            an=(1-w)*params['lr_neg1'][:,None]+w*params['lr_neg2'][:,None]
            z=np.full(n,logit(p0));belief=np.empty((n,120));policyD=np.empty((n,119));policy_full=np.empty((n,119));model_valid=np.empty((n,119),bool)
            for t in range(120):
                b=expit(z);belief[:,t]=b
                if t<119:
                    L=params['tau']*z
                    cL=np.stack([params['tau']*(z+ap[:,t]*(1-b)),params['tau']*(z-an[:,t]*b)],axis=-1)
                    pa,na=policy_alphas(L,cL);policyD[:,t]=sign*(pa-na);model_valid[:,t]=np.isfinite(pa)&np.isfinite(na)
                    # Algebraically identical, stable even near probability saturation.
                    dw=params['tau']*ap[:,t]*(1-b);dl=-params['tau']*an[:,t]*b
                    fullaw=expit(L+dw)*(-np.expm1(-dw));fullal=expit(-L-dl)*(-np.expm1(dl))
                    policy_full[:,t]=sign*(fullaw-fullal)
                    np.testing.assert_allclose(policy_full[model_valid[:,t],t],policyD[model_valid[:,t],t],atol=1e-10,rtol=1e-7)
                z+=np.where(outcomes[t]==1,ap[:,t],an[:,t])*(outcomes[t]-b)
            native=sign*(ap[:,:119]-an[:,:119])
            # Validate reconstruction against generated quantities and archived posterior means.
            maxerr=0.
            for name,arr in [('lr_pos_time',ap),('lr_neg_time',an),('p_time',belief),('w_time',w)]:
                expected=np.array([summary.loc[f'{name}[{t},{sub}]','mean'] for t in range(1,121)])
                err=float(np.max(np.abs(arr.mean(0)-expected)));maxerr=max(maxerr,err)
                assert err<1e-4,(group,sub,name,err)
                if sub==1:
                    for check in gqcheck.to_dict('records'):
                        for t in (1,2,30,119,120):
                            assert abs(arr[int(check['draw'])-1,t-1]-check[f'{name}[{t},1]'])<1e-4
            checks.append(dict(seed=seed,group=group,max_generated_mean_error=maxerr,draws=n,model_valid_fraction=model_valid.mean()))
            native_mean=native.mean(0);policy_mean=np.nanmean(policyD,axis=0)
            np.savez_compressed(OUT/f'crossing_draws_{seed}_{group}.npz',
                **{f'{name}_{run}':crossings(a,run) for name,a in [('native',native),('policy',policyD),('policy_unmasked',policy_full)] for run in (1,3,5)})
            for run in (1,3,5):
                times={name:float(crossings(a,run)[0]) for name,a in [('cf_same',cfD),('cf_mean60',avgD),('m3_native',native_mean),('m3_policy',policy_mean),('m3_policy_unmasked',policy_full.mean(0))]}
                records.append(dict(seed=seed,group=group,episode=ep,subject=sub,run=run,**times,
                    cf_valid_fraction=np.isfinite(cfD).mean(),m3_policy_valid_fraction=model_valid.mean()))
                for name,a in [('native',native),('policy',policyD),('policy_unmasked',policy_full)]:
                    t=crossings(a,run);ok=np.isfinite(t);ref=times['cf_same']
                    postrows.append(dict(seed=seed,group=group,run=run,metric=name,prob_cross=ok.mean(),
                        t_q025=np.nanquantile(t,.025) if ok.any() else np.nan,t_median=np.nanmedian(t) if ok.any() else np.nan,
                        t_q975=np.nanquantile(t,.975) if ok.any() else np.nan,
                        prob_within5_all_draws=np.mean(np.abs(t-ref)<=5) if np.isfinite(ref) else np.nan,
                        prob_within10_all_draws=np.mean(np.abs(t-ref)<=10) if np.isfinite(ref) else np.nan,
                        prob_same_cross_status=ok.mean() if np.isfinite(ref) else 1-ok.mean()))
            for t in range(119):
                curves.append(dict(seed=seed,group=group,episode=ep,trial=t+1,cf_same=cfD[t],cf_mean60=avgD[t],
                    m3_native=native_mean[t],m3_policy=policy_mean[t],m3_policy_unmasked=policy_full[:,t].mean(),m3_native_prob_negative=np.mean(native[:,t]<0),
                    m3_policy_prob_negative=np.mean(policyD[:,t]<0),m3_policy_valid_fraction=model_valid[:,t].mean()))
            sources.append(dict(seed=seed,group=group,episode=ep,archive_sha256=digest,fit_sha256=prov.loc[group,'fit_rds_sha256']))
        print(group,'all30 matched and posterior reconstruction passed',flush=True)
    r=pd.DataFrame(records);c=pd.DataFrame(curves);post=pd.DataFrame(postrows)
    r.to_csv(OUT/'paired_crossings.csv',index=False);c.to_csv(OUT/'paired_curves.csv',index=False);post.to_csv(OUT/'posterior_crossings.csv',index=False)
    results=[];rng=np.random.default_rng(20261130)
    for (g,run),q in r.groupby(['group','run']):
        for ref,mod in [('cf_same','m3_native'),('cf_same','m3_policy'),('cf_same','m3_policy_unmasked'),('cf_mean60','m3_native'),('cf_mean60','m3_policy')]:
            x=q[ref].to_numpy();y=q[mod].to_numpy();bx=np.isfinite(x);by=np.isfinite(y);both=bx&by
            diff=y[both]-x[both];n=len(diff);agree=np.mean(bx==by);chance=bx.mean()*by.mean()+(1-bx.mean())*(1-by.mean())
            rr=dict(group=g,run=run,reference=ref,model=mod,n=30,cf_cross=int(bx.sum()),model_cross=int(by.sum()),
                both=int(both.sum()),neither=int((~bx&~by).sum()),cf_only=int((bx&~by).sum()),model_only=int((~bx&by).sum()),
                status_agreement=agree,kappa=(agree-chance)/(1-chance) if chance<1 else np.nan)
            if n:
                boot=diff[rng.integers(0,n,(10000,n))].mean(1)
                rr.update(mean_delay=diff.mean(),median_delay=np.median(diff),mae=np.abs(diff).mean(),
                    median_absolute_error=np.median(np.abs(diff)),rmse=np.sqrt(np.mean(diff**2)),within5=np.mean(np.abs(diff)<=5),
                    within10=np.mean(np.abs(diff)<=10),delay_ci_lo=np.quantile(boot,.025),delay_ci_hi=np.quantile(boot,.975))
                xx=x[both];yy=y[both]
                rr['spearman']=float(spearmanr(xx,yy).statistic) if n>=3 and np.std(xx)>0 and np.std(yy)>0 else np.nan
                denom=xx.var()+yy.var()+(xx.mean()-yy.mean())**2
                rr['concordance']=2*np.mean((xx-xx.mean())*(yy-yy.mean()))/denom if denom>0 else np.nan
            results.append(rr)
    res=pd.DataFrame(results);res.to_csv(OUT/'agreement_summary.csv',index=False)
    for model in ('m3_native','m3_policy'):
        fig,axes=plt.subplots(2,4,figsize=(17,8))
        for j,g in enumerate(GROUPS):
            q=r[(r.group==g)&(r.run==5)];both=q.cf_same.notna()&q[model].notna()
            axes[0,j].scatter(q.loc[both,'cf_same'],q.loc[both,model],s=22)
            axes[0,j].plot([1,119],[1,119],'k--',lw=1)
            axes[0,j].set(xlim=(0,120),ylim=(0,120),title=f'{g}; both cross {both.sum()}/30',xlabel='RNN same-episode crossing',ylabel='M3 crossing')
            m=c[c.group==g].groupby('trial').mean(numeric_only=True)
            for key,color in [('cf_same','black'),(model,'tab:blue')]:axes[1,j].plot(m.index,m[key],color=color,label=key)
            axes[1,j].axhline(0,color='gray',lw=.8);axes[1,j].set(xlabel='Feedback trial',ylabel='Mean consistent - inconsistent');axes[1,j].legend(fontsize=8)
        fig.tight_layout();fig.savefig(OUT/f'agreement_{model}.png',dpi=150);plt.close(fig)
    write_json(OUT/'audit.json',dict(passed=True,sources=sources,reconstruction=checks,script_sha256=sha256(Path(__file__)),
        manifest_sha256=sha256(FIT/'metrics/m3_sampling_manifest.csv'),main_run=5,trials=[1,119],posterior_interval='conditional on crossing',
        parameterization='native M3 logit-belief update vs RNN probability normalized; policy variant maps both to same statistic',
        sample_status='existing single-episode behavioral fits; exploratory; no new fit'))
    print(res.query("run==5 and reference=='cf_same'").to_string(index=False),flush=True)

if __name__=='__main__':main()
