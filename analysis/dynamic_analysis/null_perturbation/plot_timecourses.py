"""Display existing per-network candidate delta-D curves; no new interventions."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    root=Path(__file__).resolve().parents[1]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=root/'source/formal_run_001/analysis/dynamic_analysis/outputs/population_followup_20261203')
    args=p.parse_args();frames=[];sources=[]
    for seed in range(20260804,20260834):
        for group in ('mac1A','mac1B','mac2A','mac2B'):
            path=args.input/f'seed_{seed}'/group/'causal_trial_curves.csv'
            f=pd.read_csv(path);f=f[f.target=='D'].copy()
            assert len(f)==4*119 and not f.duplicated(['dose','trial']).any()
            assert (f.seed==seed).all() and (f.group==group).all()
            f.loc[f.n<10,'mean_delta']=np.nan;frames.append(f)
            sources.append({'path':path.relative_to(args.input).as_posix(),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    allrows=pd.concat(frames)
    summary=allrows.groupby(['group','dose','trial']).mean_delta.agg(mean='mean',networks='count').reset_index()
    dest=root/'null_perturbation/results/timecourses';dest.mkdir(parents=True,exist_ok=True)
    summary.to_csv(dest/'summary.csv',index=False)
    fig,axes=plt.subplots(2,4,figsize=(15,6),sharex=True)
    for j,group in enumerate(('mac1A','mac1B','mac2A','mac2B')):
        for dose in (-1.,-.5,.5,1.):
            f=summary[(summary.group==group)&(summary.dose==dose)]
            axes[0,j].plot(f.trial,f['mean'],label=str(dose)+' SD')
            axes[1,j].plot(f.trial,f.networks)
        axes[0,j].axhline(0,color='black',lw=.6);axes[0,j].set_title(group);axes[0,j].legend(fontsize=8)
        axes[1,j].set_xlabel('Feedback trial');axes[1,j].set_ylim(0,31)
    axes[0,0].set_ylabel('Mean perturbation effect on D')
    axes[1,0].set_ylabel('Available networks')
    fig.suptitle('Original B3_null candidate; existing supported states; descriptive network means')
    fig.tight_layout();fig.savefig(dest/'delta_D_timecourses.png',dpi=150);plt.close(fig)
    (dest/'provenance.json').write_text(json.dumps({'sources':sources,'minimum_episodes_per_network_trial':10,'aggregation':'equal network means of saved delta D; no smoothing or imputation; no significance inference','script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2),encoding='utf8')

if __name__=='__main__':main()
