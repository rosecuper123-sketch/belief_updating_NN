"""All-network summaries; do not create a standalone scientific report."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import json,argparse
import numpy as np
import pandas as pd
from scipy.stats import binomtest,false_discovery_control
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .followup import OUT,OLD,SEEDS,GROUPS,load
from ..common import sha256,write_json,CONDITIONS

def read(p):return pd.read_csv(p,keep_default_na=False,na_values=[''])

def collect(name):
    files=list(OUT.glob(f'seed_*/*/{name}.csv'));assert len(files)==120,(name,len(files))
    d=pd.concat([read(p) for p in files],ignore_index=True)
    ranking=read(OLD.parent.parent/'ranking/network_ranking_20261203.csv')
    extra=[c for c in ('seed','network_code','ranking_code','rank_code') if c in ranking]
    if len(extra)>1:d=d.merge(ranking[extra],on='seed',validate='many_to_one')
    d.to_csv(OUT/f'{name}.csv',index=False);return d

def summary(df,keys,value,path):
    rng=np.random.default_rng(20261204);rows=[]
    for key,z in df.groupby(keys,dropna=False):
        if not isinstance(key,tuple):key=(key,)
        # All repeats within a network are averaged before network-level uncertainty.
        a=z.groupby('seed')[value].mean().dropna().to_numpy();n=len(a)
        if not n:continue
        means=a[rng.integers(0,n,(10000,n))].mean(1);nonzero=a[a!=0]
        p=binomtest(int((nonzero>0).sum()),len(nonzero),.5).pvalue if len(nonzero) else 1.
        rows.append(dict(zip(keys,key),n_networks=n,mean=a.mean(),median=np.median(a),lo=np.quantile(means,.025),hi=np.quantile(means,.975),positive=int((a>0).sum()),p=p))
    r=pd.DataFrame(rows)
    if len(r):r['q']=false_discovery_control(r.p.to_numpy(),method='bh')
    r.to_csv(OUT/path,index=False);return r

def phaseplots():
    rows=[]
    for seed in SEEDS:
        for g in GROUPS:
            a,E,_=load(seed,g);L=a['logits'][:,:119];c=a['cf_logits'];delta=c-L[...,None]
            with np.load(OLD/f'seed_{seed}'/g/'evidence_directions.npz') as f:
                w=f['120_B3_null_weight'];mu,sd=f['120_B3_null_mean_std']
            score=(a['hidden'][:,:119]@w-mu)/sd
            time=np.broadcast_to(np.arange(119)[None,:],L.shape)
            edges=np.unique(np.quantile(L[:140],np.linspace(0,1,11)))
            for variable,z in [('E',E[:,:119]),('s',score),('trial',time)]:
                cut=np.quantile(z[:140],[1/3,2/3]);levels=np.searchsorted(cut,z,side='right')
                bins=np.searchsorted(edges[1:-1],L,side='right')
                for b in range(len(edges)-1):
                    train_ok=[]
                    for lev in range(3):
                        m=(bins[:140]==b)&(levels[:140]==lev)
                        train_ok.append(m.sum()>=20 and np.any(m,axis=1).sum()>=5)
                    if not all(train_ok):continue
                    for lev in range(3):
                        m=(bins[140:]==b)&(levels[140:]==lev)&(L[140:]>=edges[0])&(L[140:]<=edges[-1])
                        if np.any(m,axis=1).sum()<10:continue
                        for j in (0,1):
                            consistent=(j==0)==(CONDITIONS[g][0]>.5)
                            rows.append(dict(seed=seed,group=g,variable=variable,level=lev,bin=b,n=int(m.sum()),
                                L=float(L[140:][m].mean()),delta=float(delta[140:,:,j][m].mean()),feedback='consistent' if consistent else 'inconsistent'))
    f=pd.DataFrame(rows);f.to_csv(OUT/'phase_common_support.csv',index=False)
    # Network-specific bins are displayed as bin-index averages; raw points retain exact L.
    for variable in ('E','s','trial'):
        fig,axes=plt.subplots(1,4,figsize=(17,4))
        for ax,g in zip(axes,GROUPS):
            z=f[(f.group==g)&(f.variable==variable)]
            for lev,style in [(0,':'),(1,'--'),(2,'-')]:
                for feedback,color in [('consistent','tab:blue'),('inconsistent','tab:orange')]:
                    q=z[(z.level==lev)&(z.feedback==feedback)].groupby('bin')[['L','delta']].mean().sort_values('L')
                    ax.plot(q.L,q.delta,style,color=color,label=f'{feedback} level{lev+1}')
            ax.axhline(0,color='gray',lw=.5);ax.set_title(g);ax.set_xlabel('Current logit');ax.set_ylabel('Signed delta logit')
        axes[0].legend(fontsize=6);fig.suptitle(f'Both feedback branches; common training support; stratified by {variable}')
        fig.tight_layout();fig.savefig(OUT/f'phase_{variable}.png',dpi=140);plt.close(fig)

def causal_pairs():
    rows=[];gradrows=[]
    for seed in SEEDS:
        for g in GROUPS:
            d=OUT/f'seed_{seed}'/g;arms=read(d/'causal_arms.csv')
            with np.load(d/'causal_states.npz') as f:
                rr=f['responses'].astype(float);base=f['baseline_response'];valid=f['valid'];support=f['natural_support'];grad=f['directional_derivative'];cos=f['null_cosine']
                for j,target in enumerate(('D','delta_win','delta_loss')):
                    for stop in (30,119):
                        mask=valid[:,:stop] if j==0 else np.ones((60,stop),bool)
                        gradrows.append(dict(seed=seed,group=g,target=target,stop=stop,derivative=grad[:,:stop,j][mask].mean(),cosine=cos[:,:stop,j][mask].mean()))
                for dose in (-1.,-.5,.5,1.):
                    candidate=arms.index[(arms.role=='candidate')&(arms.dose==dose)][0]
                    for i,a in arms[(arms.role!='candidate')&(arms.dose==dose)].iterrows():
                        for scope in ('all','paired_support'):
                            for stop in (30,119):
                                for j,target in enumerate(('D','delta_win','delta_loss')):
                                    mask=(valid[:,:stop] if j==0 else np.ones((60,stop),bool)).copy()
                                    if scope=='paired_support':mask &= support[candidate,:,:stop]&support[i,:,:stop]
                                    ne=int(np.any(mask,axis=1).sum())
                                    if ne<10:continue
                                    cdelta=(rr[candidate,:,:stop,j]-base[:,:stop,j])[mask]
                                    odelta=(rr[i,:,:stop,j]-base[:,:stop,j])[mask]
                                    rows.append(dict(seed=seed,group=g,dose=dose,control=a.role,repeat=a.repeat,scope=scope,stop=stop,target=target,
                                        n=int(mask.sum()),episodes=ne,candidate=cdelta.mean(),control_effect=odelta.mean(),difference=(cdelta-odelta).mean()))
    r=pd.DataFrame(rows);r.to_csv(OUT/'causal_paired_effects.csv',index=False)
    summary(r,['group','dose','control','scope','stop','target'],'difference','causal_paired_summary.csv')
    gr=pd.DataFrame(gradrows);gr.to_csv(OUT/'gradient_metrics.csv',index=False)
    summary(gr,['group','stop','target'],'derivative','gradient_summary.csv')

def main():
    p=argparse.ArgumentParser();p.add_argument('--phase-only',action='store_true');args=p.parse_args()
    if args.phase_only:phaseplots();return
    structure=collect('structure_metrics');transfer=collect('transfer_metrics');history=collect('history_metrics')
    refined=read(OUT/'structure_refined_metrics.csv');keys=['seed','group','stop','kind','model']
    structure=pd.concat([structure.set_index(keys).drop(refined.set_index(keys).index).reset_index(),refined],ignore_index=True)
    ranking=read(OLD.parent.parent/'ranking/network_ranking_20261203.csv').set_index('seed')
    structure['ranking_code']=structure.seed.map(ranking.ranking_code)
    structure.to_csv(OUT/'structure_metrics_current.csv',index=False)
    competition=collect('competition_metrics');threshold=collect('threshold_parameters');controlled=collect('controlled_metrics');causal=collect('causal_metrics')
    for table,keys,family in [(structure,['seed','group','stop','kind'],'structure'),(history,['seed','group','window','k','target'],'history')]:
        base=table[table.model==('ridge' if family=='structure' else 'base')][keys+['mse']].rename(columns={'mse':'base_mse'})
        z=table.merge(base,on=keys);z['partial_r2']=1-z.mse/z.base_mse
        z.to_csv(OUT/f'{family}_effects.csv',index=False)
        summary(z,keys[1:]+['model'],'partial_r2',f'{family}_effect_summary.csv')
    summary(transfer,['source_group','target_group','source_window','target_window','kind','scope'],'r2','transfer_summary.csv')
    base=competition[competition.model=='M2'][['seed','group','stop','target','family','mse']].rename(columns={'mse':'base_mse'})
    z=competition.merge(base,on=['seed','group','stop','target','family']);z['partial_r2']=1-z.mse/z.base_mse
    z.to_csv(OUT/'competition_effects.csv',index=False)
    summary(z,['group','stop','target','family','model'],'partial_r2','competition_summary.csv')
    # Threshold shape contrasts use same nuisance set; separate family for multiplicity.
    sh=competition[competition.family=='threshold'].copy();sh['variable']=sh.model.str.split('_').str[0]
    lin=sh[sh.model.str.endswith('_linear')][['seed','group','stop','target','variable','mse']].rename(columns={'mse':'linear_mse'})
    sh=sh.merge(lin,on=['seed','group','stop','target','variable']);sh['partial_r2']=1-sh.mse/sh.linear_mse
    sh.to_csv(OUT/'threshold_effects.csv',index=False);summary(sh,['group','stop','variable','model'],'partial_r2','threshold_summary.csv')
    comparisons=[]
    for enhanced,reference in [('E_sigmoid','time_sigmoid'),('s_sigmoid','time_sigmoid'),('s_sigmoid','E_sigmoid'),('E_smooth','time_smooth'),('E_sigmoid','E_smooth'),('s_sigmoid','s_smooth')]:
        keys=['seed','group','stop','target']
        aa=sh[sh.model==enhanced][keys+['mse']];bb=sh[sh.model==reference][keys+['mse']]
        zz=aa.merge(bb,on=keys,suffixes=('_enhanced','_reference'));zz['comparison']=enhanced+'_vs_'+reference
        zz['partial_r2']=1-zz.mse_enhanced/zz.mse_reference;comparisons.append(zz)
    cc=pd.concat(comparisons,ignore_index=True);cc.to_csv(OUT/'threshold_competitive_effects.csv',index=False)
    summary(cc,['group','stop','comparison'],'partial_r2','threshold_competitive_summary.csv')
    candidates=history[history.target.str.startswith(('leaky_','proportion_','belief_'))].copy()
    candidates['history_family']=candidates.target.str.split('_').str[0]
    selected=candidates.loc[candidates.groupby(['seed','group','model','history_family']).cv_normalized_mse.idxmin()]
    selected.to_csv(OUT/'history_training_selected_targets.csv',index=False)
    summary(controlled,['group','trial','k','experiment'],'score_delta','controlled_summary.csv')
    causal_pairs();phaseplots()
    # Compact visualizations, preserving all networks as thin lines.
    for kind in ('full','null'):
        fig,axes=plt.subplots(1,4,figsize=(16,4))
        z=structure[(structure.kind==kind)&(structure.stop==120)]
        for ax,g in zip(axes,GROUPS):
            for _,s in z[z.group==g].groupby('seed'):
                ax.plot([0,1],[s[s.model=='ridge'].participation.iloc[0],s[s.model=='elastic_net'].participation.iloc[0]],alpha=.25,color='gray')
            ax.set_xticks([0,1],['Ridge','ElasticNet']);ax.set_title(g);ax.set_ylim(0,16)
        axes[0].set_ylabel('Weight participation');fig.tight_layout();fig.savefig(OUT/f'sparsity_{kind}.png',dpi=140);plt.close(fig)
    ts=read(OUT/'transfer_summary.csv');fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,kind in zip(axes,('full','null')):
        z=ts[(ts.kind==kind)&(ts.scope=='all')&(ts.source_window=='all')&(ts.target_window=='all')]
        m=z.pivot(index='source_group',columns='target_group',values='mean').reindex(index=GROUPS,columns=GROUPS)
        im=ax.imshow(m,vmin=-1,vmax=1,cmap='coolwarm');ax.set_xticks(range(4),GROUPS);ax.set_yticks(range(4),GROUPS);ax.set_title(kind)
        for i in range(4):
            for j in range(4):ax.text(j,i,f'{m.iloc[i,j]:.2f}',ha='center')
    fig.colorbar(im,ax=axes,label='Evaluation R2 (color clipped at -1)');fig.savefig(OUT/'transfer_matrix.png',dpi=140);plt.close(fig)
    cs=read(OUT/'causal_paired_summary.csv');fig,axes=plt.subplots(1,4,figsize=(16,4))
    for ax,g in zip(axes,GROUPS):
        z=cs[(cs.group==g)&(cs.target=='D')&(cs.stop==119)&(cs.scope=='paired_support')]
        for control in ('random_null','orthogonal_null'):
            q=z[z.control==control].sort_values('dose');ax.errorbar(q.dose,q['mean'],yerr=[q['mean']-q.lo,q.hi-q['mean']],label=control,marker='o')
        ax.axhline(0,color='gray');ax.set_title(g);ax.set_xlabel('Decoded evidence dose (SD)')
    axes[0].set_ylabel('Candidate minus paired control delta D');axes[0].legend(fontsize=7);fig.tight_layout();fig.savefig(OUT/'causal_dose.png',dpi=140);plt.close(fig)
    write_json(OUT/'summary_complete.json',dict(passed=True,networks=30,cells=120,bootstrap=10000,
        statistics='network unit; within-network control repeats averaged first; BH within each named summary family; exploratory reused episodes',
        script_sha256=sha256(Path(__file__))))

if __name__=='__main__':main()
