"""Within-network separation of the training-selected candidate from other units."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from ..common import DEFAULT_OUT,GROUPS,SEEDS,sha256,write_json

def main():
    old=DEFAULT_OUT.parent/'evidence_correlations_20261127'
    out=DEFAULT_OUT.parent/'evidence_unit_gap_20261130';out.mkdir(exist_ok=True)
    source=old/'all_unit_correlations.csv';d=pd.read_csv(source).query("target=='count'")
    sel=pd.read_csv(old/'selected_unit_validation.csv');rows=[];profiles=[]
    for (seed,g,w),q in d.groupby(['seed','group','window']):
        a=q.pivot(index='unit',columns='split',values='r_detrended').sort_index()
        assert len(a)==16 and a.notna().all().all()
        order=np.argsort(-a.train.abs().to_numpy(),kind='stable')
        units=a.index.to_numpy()[order];tr=a.train.abs().to_numpy()[order];ev=a.evaluation.abs().to_numpy()[order]
        s=sel[(sel.seed==seed)&(sel.group==g)&(sel.window==w)].iloc[0]
        assert units[0]==s.unit;np.testing.assert_allclose(ev[0],abs(s.evaluation_r))
        best=ev.max();top=np.sort(ev)[::-1]
        rows.append(dict(seed=seed,group=g,window=w,candidate=int(units[0]),train_runner=int(units[1]),
            train_gap12=tr[0]-tr[1],candidate_eval=ev[0],runner_eval=ev[1],eval_gap_fixed12=ev[0]-ev[1],
            eval_gap_best_other=ev[0]-ev[1:].max(),eval_gap_median_other=ev[0]-np.median(ev[1:]),
            candidate_eval_rank=1+int((ev[1:]>ev[0]).sum()),eval_top_gap12=top[0]-top[1],
            units_within05_best=int((ev>=best-.05).sum()),units_within10_best=int((ev>=best-.10).sum()),
            other_units_ge_candidate_minus05=int((ev[1:]>=ev[0]-.05).sum())))
        for k in range(16):profiles.append(dict(seed=seed,group=g,window=w,train_rank=k+1,unit=int(units[k]),train_abs_r=tr[k],eval_abs_r=ev[k]))
    r=pd.DataFrame(rows);p=pd.DataFrame(profiles)
    r.to_csv(out/'network_gaps.csv',index=False);p.to_csv(out/'ranked_unit_profiles.csv',index=False)
    summaries=[]
    for (g,w),q in r.groupby(['group','window']):
        summaries.append(dict(group=g,window=w,n=len(q),median_train_gap12=q.train_gap12.median(),
            median_eval_fixed12=q.eval_gap_fixed12.median(),median_eval_best_other=q.eval_gap_best_other.median(),
            median_eval_top_gap12=q.eval_top_gap12.median(),median_gap_median_other=q.eval_gap_median_other.median(),
            candidate_still_first=int((q.candidate_eval_rank==1).sum()),candidate_first_or_second=int((q.candidate_eval_rank<=2).sum()),
            fixed12_gap_gt05=int((q.eval_gap_fixed12>.05).sum()),fixed12_gap_gt10=int((q.eval_gap_fixed12>.1).sum()),
            all_other_gap_gt05=int((q.eval_gap_best_other>.05).sum()),all_other_gap_gt10=int((q.eval_gap_best_other>.1).sum()),
            median_units_within05=q.units_within05_best.median(),median_units_within10=q.units_within10_best.median(),
            networks_at_least3_within05=int((q.units_within05_best>=3).sum())))
    summary=pd.DataFrame(summaries);summary.to_csv(out/'summary.csv',index=False)
    for w in ('1_60','1_120'):
        fig,axes=plt.subplots(2,2,figsize=(14,13))
        for ax,g in zip(axes.ravel(),GROUPS):
            mat=p[(p.group==g)&(p.window==w)].pivot(index='seed',columns='train_rank',values='eval_abs_r').reindex(SEEDS)
            im=ax.imshow(mat,aspect='auto',vmin=0,vmax=1,cmap='viridis')
            ax.set(title=f'{g}: held-out |r|; trials {w}',xlabel='Unit rank in training data (1 = selected)',ylabel='Network seed',
                xticks=range(16),xticklabels=range(1,17),yticks=range(30),yticklabels=[str(s)[-3:] for s in SEEDS])
            fig.colorbar(im,ax=ax,label='Held-out |r|')
        fig.tight_layout();fig.savefig(out/f'ranked_heatmap_{w}.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,4,figsize=(16,4),sharey=True)
    for ax,g in zip(axes,GROUPS):
        q=r[(r.group==g)&(r.window=='1_60')].sort_values('seed')
        ax.scatter(range(30),q.eval_gap_fixed12,label='Candidate - training runner-up',s=18)
        ax.scatter(range(30),q.eval_gap_best_other,label='Candidate - best other at evaluation',s=18,marker='x')
        ax.axhline(0,color='black',lw=.8);ax.axhline(.05,color='gray',ls='--');ax.axhline(.1,color='gray',ls=':')
        ax.set(title=g,xlabel='Network (fixed seed order)')
    axes[0].set_ylabel('Difference in held-out |r|');axes[0].legend(fontsize=7)
    fig.tight_layout();fig.savefig(out/'early_unit_gaps.png',dpi=160);plt.close(fig)
    write_json(out/'audit.json',dict(passed=True,networks_conditions_windows=len(r),unit_rows=len(p),source_sha256=sha256(source),
        selection_sha256=sha256(old/'selected_unit_validation.csv'),script_sha256=sha256(Path(__file__)),
        note='Descriptive gap audit; fixed training ranking; no significance or equivalence test; thresholds not selection rules'))
    print(summary.to_string(index=False))

if __name__=='__main__':main()
