"""Dose effects and support loss summarized over networks, never over pseudo-subjects."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import json
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import binomtest,false_discovery_control
from .large_dose import OUT,DOSES
from .followup import SEEDS,GROUPS,OLD
from ..common import write_json,sha256

def read(p):return pd.read_csv(p,keep_default_na=False,na_values=[''])

def aggregate(name):
    rows=[]
    for seed in SEEDS:
        for g in GROUPS:
            p=OUT/f'seed_{seed}'/g/f'{name}.csv';assert p.exists(),p
            f=read(p)
            if 'seed' not in f:f['seed']=seed;f['group']=g
            rows.append(f)
    frame=pd.concat(rows,ignore_index=True)
    rank=read(OLD.parent.parent/'ranking/network_ranking_20261203.csv')
    frame=frame.merge(rank[['seed','ranking_code']],on='seed',validate='many_to_one')
    frame.to_csv(OUT/f'{name}.csv',index=False);return frame

def interval(x,rng):
    v=np.asarray(x);v=v[np.isfinite(v)]
    if not len(v):return dict(mean=np.nan,lo=np.nan,hi=np.nan,median=np.nan,n=0)
    bs=v[rng.integers(0,len(v),(10000,len(v)))].mean(1)
    return dict(mean=float(v.mean()),lo=float(np.quantile(bs,.025)),hi=float(np.quantile(bs,.975)),median=float(np.median(v)),n=len(v))

def main():
    metrics=aggregate('metrics');controls=aggregate('paired_controls');arms=aggregate('arms');matched=aggregate('matched_reference');aggregate('curves')
    rng=np.random.default_rng(20261204);rows=[]
    for key,f in metrics.groupby(['group','dose','scope','window']):
        r=dict(zip(['group','dose','scope','window'],key));r['networks']=len(f);r['qualified_networks']=int(f.qualified.sum())
        for field in ['mean_delta','mean_abs_delta','natural_ratio','sign_flip_fraction','coverage','hidden_l2','hidden_step_ratio','rms_unit_sd','mean_distance_ratio']:
            values=f[field].where(f.qualified) if field in ('mean_delta','mean_abs_delta','natural_ratio','sign_flip_fraction') else f[field]
            r.update({field+'_'+k:v for k,v in interval(values.to_numpy(),rng).items()})
        rows.append(r)
    summary=pd.DataFrame(rows);summary.to_csv(OUT/'summary.csv',index=False)
    # Random/orthogonal repeats average within seed before bootstrap or sign tests.
    network=controls.groupby(['seed','group','dose','scope','window','control']).agg(paired_delta=('paired_delta','mean'),valid_controls=('paired_delta','count')).reset_index()
    network.to_csv(OUT/'network_paired_controls.csv',index=False);rows=[]
    for key,f in network.groupby(['group','dose','scope','window','control']):
        r=dict(zip(['group','dose','scope','window','control'],key));r.update(interval(f.paired_delta,rng));v=f.paired_delta.dropna().to_numpy();nz=v[v!=0]
        r['positive']=int((v>0).sum());r['p']=binomtest(int((nz>0).sum()),len(nz),.5).pvalue if len(nz) else 1.;rows.append(r)
    comparison=pd.DataFrame(rows);comparison['q']=false_discovery_control(comparison.p.to_numpy());comparison.to_csv(OUT/'paired_summary.csv',index=False)
    rows=[]
    for key,f in matched.groupby(['group','dose','scope','window']):
        r=dict(zip(['group','dose','scope','window'],key))
        for field in ('mean_delta','reference_delta'):
            r.update({field+'_'+k:v for k,v in interval(f[field].to_numpy(),rng).items()})
        rows.append(r)
    pd.DataFrame(rows).to_csv(OUT/'matched_reference_summary.csv',index=False)
    conversion=arms[arms.role=='candidate'].groupby(['group','dose'])[['hidden_l2','hidden_step_ratio','rms_unit_sd','max_unit_displacement','mean_distance_ratio']].agg(['mean','median','min','max'])
    conversion.columns=['_'.join(c) for c in conversion.columns];conversion.reset_index().to_csv(OUT/'dose_physical_units.csv',index=False)
    for window in ('full119','early30'):
        fig,axes=plt.subplots(3,4,figsize=(18,11))
        for c,g in enumerate(GROUPS):
            for scope,color,style in [('all','gray','--'),('bounded','tab:blue','-'),('empirical','tab:green','-')]:
                z=summary[(summary.group==g)&(summary.window==window)&(summary.scope==scope)].sort_values('dose')
                axes[0,c].plot(z.dose,z.mean_delta_mean,style,color=color,marker='.',label=scope)
                axes[1,c].plot(z.dose,100*z.natural_ratio_mean,style,color=color,marker='.')
                axes[2,c].plot(z.dose,100*z.coverage_mean,style,color=color,marker='.')
            axes[0,c].set_title(g);axes[0,c].axhline(0,color='black',lw=.5);axes[1,c].axhline(100,color='black',ls=':',lw=.7)
            for row in range(3):axes[row,c].set_xscale('symlog',linthresh=1,base=2);axes[row,c].set_xticks([-16,-8,-4,-2,-1,1,2,4,8,16],[-16,-8,-4,-2,-1,1,2,4,8,16]);axes[row,c].tick_params(axis='x',labelsize=8)
            axes[2,c].set_ylim(0,102);axes[2,c].set_xlabel('Decoded score dose (training SD)')
        axes[0,0].set_ylabel('Mean intervention delta D');axes[1,0].set_ylabel('% of natural adjacent absolute D change');axes[2,0].set_ylabel('Valid-state retention (%)')
        axes[0,0].legend();fig.suptitle(f'{window}: all includes stress states; bounded does not imply natural reachability; cohorts vary by dose')
        fig.tight_layout();fig.savefig(OUT/f'dose_effects_{window}.png',dpi=140);plt.close(fig)
    fig,axes=plt.subplots(1,4,figsize=(17,4))
    for ax,g in zip(axes,GROUPS):
        z=summary[(summary.group==g)&(summary.window=='full119')&(summary.scope=='all')&(summary.dose>0)].sort_values('dose')
        ax.plot(z.hidden_step_ratio_mean,100*z.natural_ratio_mean,'o-')
        for _,r in z.iterrows():ax.annotate(f'{r.dose:g} SD',(r.hidden_step_ratio_mean,100*r.natural_ratio_mean),fontsize=7)
        ax.set_title(g);ax.set_xlabel('Perturbation L2 / natural training step L2');ax.set_ylabel('% of natural D step (all states)');ax.axhline(100,color='gray',ls=':')
    fig.tight_layout();fig.savefig(OUT/'physical_scale.png',dpi=140);plt.close(fig)
    # Validate every file and dependency after summaries, with content-hash caching.
    cache={};maxerr=0.;maxlogit=0.
    for seed in SEEDS:
        for g in GROUPS:
            d=OUT/f'seed_{seed}'/g;j=json.loads((d/'complete.json').read_text(encoding='utf-8'));assert j['passed'] and j['doses']==list(DOSES)
            for path,digest in j['dependencies'].items():
                if path not in cache:cache[path]=sha256(Path(path))
                assert cache[path]==digest
            for name,digest in j['outputs'].items():assert sha256(d/name)==digest
            maxerr=max(maxerr,j['reference_max_error']);maxlogit=max(maxlogit,j['max_logit_error'])
    assert maxerr<1e-6 and maxlogit<1e-10
    tests=ET.parse(OUT/'implementation_tests.xml').getroot()
    assert all(int(s.get('failures','0'))==0 and int(s.get('errors','0'))==0 for s in tests.iter('testsuite'))
    write_json(OUT/'final_gate.json',dict(passed=True,cells=120,networks=30,doses=list(DOSES),random_controls=20,orthogonal_controls=20,
        reference_max_error=maxerr,max_logit_error=maxlogit,bootstrap=10000,implementation_tests=2,
        multiplicity='BH across paired_summary family; missing-support cells retained, finite networks reported',
        warning='all-state curves include states outside GRU natural bounds; empirical masks are conservative diagnostics, not proof of reachability',
        scripts={n:sha256(Path(__file__).with_name(n)) for n in ('large_dose.py','summarize_large_dose.py')},
        outputs={p.name:sha256(p) for p in OUT.iterdir() if p.suffix in ('.csv','.png')}))

if __name__=='__main__':main()
