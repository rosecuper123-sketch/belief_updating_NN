"""Exact M3.1 pre-feedback log-likelihood evidence; compare count correlations."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import json
import numpy as np
import pandas as pd
from ..common import DEFAULT_OUT,FORMAL_ROOT,SEEDS,GROUPS,CONDITIONS,sha256,write_json
from .evidence_correlations import corr,centered


def evidence(y,p):
    increments=y*np.log(.5/p)+(1-y)*np.log(.5/(1-p))
    return np.column_stack([np.zeros(len(y)),np.cumsum(increments[:,:-1],axis=1)])


def main():
    out=DEFAULT_OUT.parent/'m31_evidence_20261128';out.mkdir(exist_ok=True)
    prior=DEFAULT_OUT.parent/'evidence_correlations_20261127'
    old=pd.read_csv(prior/'all_unit_correlations.csv');old=old[old.target=='count']
    candidates=pd.read_csv(prior/'selected_unit_validation.csv')
    rows=[];errors=[];sources=[]
    for seed in SEEDS:
        for group in GROUPS:
            path=DEFAULT_OUT/'extracted'/f'seed_{seed}'/f'{group}.npz'
            digest=sha256(path);assert digest==json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))['output_sha256']
            sources.append(dict(seed=seed,group=group,hash=digest))
            with np.load(path) as f:
                y=f['outcomes'].astype(float);h=f['hidden'].astype(float);C=f['opposite_count_pre'].astype(float)
            E=evidence(y,CONDITIONS[group][0]);n=np.arange(120)[None,:]
            analytic=C*np.log(.7/.3)+n*np.log(.5/.7)
            err=float(np.max(np.abs(E-analytic)));errors.append(err);assert err<1e-10
            # Future/current outcomes cannot change the corresponding pre-feedback evidence.
            changed=y.copy();changed[:,59:]=1-changed[:,59:]
            np.testing.assert_array_equal(evidence(changed,CONDITIONS[group][0])[:,:60],E[:,:60])
            np.savez_compressed(out/f'evidence_{seed}_{group}.npz',log_evidence_pre=E)
            for stop in (120,60):
                for split,sl in [('train',slice(0,140)),('evaluation',slice(140,200))]:
                    a=h[sl,:stop];b=E[sl,:stop];ac,bc,mask=centered(a,b)
                    raw=corr(a,b);res=corr(ac,bc)
                    # Same positive affine scaling at each fixed trial.
                    cc,ct,cm=centered(a,C[sl,:stop]);assert np.array_equal(mask,cm)
                    np.testing.assert_allclose(res,corr(cc,ct),atol=1e-10,rtol=0)
                    for u in range(16):rows.append(dict(seed=seed,group=group,window=f'1_{stop}',split=split,
                        unit=u+1,r_log_raw=raw[u],r_log_detrended=res[u]))
        print(f'M3.1 evidence {seed}: identities passed',flush=True)
    d=pd.DataFrame(rows).merge(old[['seed','group','window','split','unit','r_raw','r_detrended']],
        on=['seed','group','window','split','unit'],validate='one_to_one')
    assert len(d)==7680
    np.testing.assert_allclose(d.r_log_detrended,d.r_detrended,atol=1e-10,rtol=0)
    d.to_csv(out/'all_unit_comparison.csv',index=False)
    held=d[d.split=='evaluation']
    selected=candidates.merge(held,on=['seed','group','window','unit'],validate='one_to_one')
    selected.to_csv(out/'candidate_comparison.csv',index=False)
    summary=selected.groupby(['group','window']).agg(median_abs_log_r=('r_log_detrended',lambda x:x.abs().median()),
        median_abs_log_raw=('r_log_raw',lambda x:x.abs().median()),
        median_abs_count_raw=('r_raw',lambda x:x.abs().median()),replicated=('replicated','sum'))
    summary.to_csv(out/'summary.csv');print(summary.to_string())
    write_json(out/'audit.json',dict(passed=True,code_hash=sha256(Path(__file__)),
        stan_hash=sha256(FORMAL_ROOT/'analysis/fitting_NN/stan/M3.1.stan'),sources=sources,
        analytic_max_error=max(errors),correlation_max_difference=float(abs(d.r_log_detrended-d.r_detrended).max()),
        statistical_note='Permutation results inherited by exact positive scaling, not an independent new significance test.',
        candidates_source_hash=sha256(prior/'selected_unit_validation.csv')))


if __name__=='__main__':main()
