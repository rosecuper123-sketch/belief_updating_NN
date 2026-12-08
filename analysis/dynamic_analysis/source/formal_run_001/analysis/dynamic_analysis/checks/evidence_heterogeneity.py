"""Audit network heterogeneity without selecting new evaluation-set winners."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from ..common import DEFAULT_OUT, GROUPS, SEEDS, sha256,write_json

def main():
    parent=DEFAULT_OUT.parent;old=parent/'evidence_correlations_20261127';out=parent/'evidence_heterogeneity_20261130';out.mkdir(exist_ok=True)
    sel=pd.read_csv(old/'selected_unit_validation.csv');allunits=pd.read_csv(old/'all_unit_correlations.csv')
    log=pd.read_csv(parent/'m31_evidence_20261128/candidate_comparison.csv')
    assert len(sel)==240 and not sel.duplicated(['seed','group','window']).any()
    held=allunits.query("split=='evaluation' and target=='count'")
    matched=sel.merge(held,on=['seed','group','window','unit'],validate='one_to_one')
    np.testing.assert_allclose(matched.evaluation_r,matched.r_detrended,atol=1e-12)
    matched=matched.merge(log[['seed','group','window','unit','r_log_raw','r_log_detrended']],on=['seed','group','window','unit'],validate='one_to_one')
    np.testing.assert_allclose(matched.evaluation_r,matched.r_log_detrended,atol=1e-10)
    rows=[]
    for (g,w),q in matched.groupby(['group','window']):
        v=q.evaluation_r.abs().to_numpy();train=q.train_r.abs().to_numpy();order=np.argsort(v)
        loo=(v.sum()-v)/29
        d=dict(group=g,window=w,n=30,mean=v.mean(),median=np.median(v),minimum=v.min(),maximum=v.max(),
            q10=np.quantile(v,.1),q25=np.quantile(v,.25),q75=np.quantile(v,.75),q90=np.quantile(v,.9),
            count_ge03=int((v>=.3).sum()),count_ge05=int((v>=.5).sum()),count_ge07=int((v>=.7).sum()),
            mean_without_top6_eval=v[order[:24]].mean(),mean_without_top6_train=v[np.argsort(train)[:24]].mean(),
            loo_min=loo.min(),loo_max=loo.max(),mean_train=train.mean(),mean_eval_minus_train=(v-train).mean(),
            median_raw_count=q.r_raw.abs().median(),median_raw_log=q.r_log_raw.abs().median(),replicated=int(q.replicated.sum()))
        rows.append(d)
    s=pd.DataFrame(rows);s.to_csv(out/'distribution_summary.csv',index=False)
    matched.to_csv(out/'selected_network_details.csv',index=False)
    # Freeze the candidate selected in the first 60 trials when checking the full window.
    fixed=sel.query("window=='1_60'")[['seed','group','unit','evaluation_r']].rename(columns={'evaluation_r':'early_evaluation_r'})
    fixed=fixed.merge(held.query("window=='1_120'")[['seed','group','unit','r_detrended']],on=['seed','group','unit'],validate='one_to_one')
    fixed.to_csv(out/'fixed_early_candidate_full_window.csv',index=False)
    # Other theoretically related variables evaluated on the same selected coordinate.
    recent=allunits.query("split=='evaluation' and target=='recent5'")[['seed','group','window','unit','r_detrended']].rename(columns={'r_detrended':'recent5_r'})
    matched.merge(recent,on=['seed','group','window','unit'],validate='one_to_one').to_csv(out/'candidate_recent5_comparison.csv',index=False)
    fig,axes=plt.subplots(2,4,figsize=(16,8),sharey=True)
    for j,g in enumerate(GROUPS):
        for i,w in enumerate(('1_60','1_120')):
            q=matched[(matched.group==g)&(matched.window==w)].sort_values('seed')
            v=q.evaluation_r.abs().to_numpy();ax=axes[i,j]
            ax.scatter(range(30),v,c=np.where(v>=.5,'tab:blue','tab:orange'),s=23)
            ax.plot(range(30),q.train_r.abs(),color='gray',alpha=.45,lw=.7,label='Training selection r')
            ax.axhline(.5,color='gray',ls='--',label='Descriptive |r|=.5');ax.axhline(.7,color='gray',ls=':',label='Descriptive |r|=.7')
            ax.set(title=f'{g}, {w}',ylim=(0,1),xlabel='Network (fixed seed order)',ylabel='Selected unit held-out |r|')
    axes[0,0].legend(fontsize=7);fig.tight_layout();fig.savefig(out/'per_network_selected_correlations.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,10),sharey=True)
    for j,w in enumerate(('1_60','1_120')):
        mat=matched[matched.window==w].pivot(index='seed',columns='group',values='evaluation_r').reindex(index=SEEDS,columns=GROUPS).abs()
        im=axes[j].imshow(mat,aspect='auto',vmin=0,vmax=1,cmap='viridis')
        axes[j].set(title=f'Train-selected candidate |r|: {w}',xticks=range(4),xticklabels=GROUPS,yticks=range(30),yticklabels=[str(x) for x in SEEDS])
        for i in range(30):
            for col in range(4):axes[j].text(col,i,f'{mat.iloc[i,col]:.2f}',ha='center',va='center',fontsize=7,color='white' if mat.iloc[i,col]<.55 else 'black')
        fig.colorbar(im,ax=axes[j],fraction=.04)
    fig.tight_layout();fig.savefig(out/'candidate_strength_heatmap.png',dpi=160);plt.close(fig)
    write_json(out/'audit.json',dict(passed=True,candidates=240,selection='original training-only selection; no new unit selection',
        thresholds='0.3/0.5/0.7 descriptive, not inferential',top_drop='remove highest6 evaluated magnitudes as diagnostic stress test, not primary estimate',
        sources={str(p.relative_to(parent)):sha256(p) for p in [old/'selected_unit_validation.csv',old/'all_unit_correlations.csv',parent/'m31_evidence_20261128/candidate_comparison.csv']},
        script_sha256=sha256(Path(__file__))))
    print(s.to_string(index=False))
    print('Fixed early candidate full-window medians:',fixed.groupby('group').r_detrended.apply(lambda x:x.abs().median()).to_dict())

if __name__=='__main__':main()
