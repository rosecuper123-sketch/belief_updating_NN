"""Single-unit evidence correlations, fixed full/early windows and held-out confirmation."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from ..common import DEFAULT_OUT,SEEDS,GROUPS,CONDITIONS,sha256,write_json


def corr(h,x):
    a=h.reshape(-1,h.shape[-1]).astype(float);b=x.reshape(-1).astype(float)
    a=a-a.mean(0);b=b-b.mean()
    den=np.sqrt((a*a).sum(0)*(b*b).sum())
    return np.divide(b@a,den,out=np.full(h.shape[-1],np.nan),where=den>1e-12)


def centered(h,x):
    valid=x.var(0)>1e-12
    a=h[:,valid].astype(float);b=x[:,valid].astype(float)
    return a-a.mean(0),b-b.mean(0),valid


def main():
    out=DEFAULT_OUT.parent/'evidence_correlations_20261127';out.mkdir(exist_ok=True)
    rng=np.random.default_rng(20261127);rows=[];candidates=[];hashes=[]
    with threadpool_limits(1):
        for seed in SEEDS:
            for group in GROUPS:
                path=DEFAULT_OUT/'extracted'/f'seed_{seed}'/f'{group}.npz'
                audit=json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
                digest=sha256(path);assert digest==audit['output_sha256']
                hashes.append(dict(seed=seed,group=group,sha256=digest))
                with np.load(path) as f:
                    h=f['hidden'].astype(float);count=f['opposite_count_pre'].astype(float)
                    recent=f['recent_outcomes'];valid=f['recent_valid']
                    opposite=recent if CONDITIONS[group][0]<.5 else valid-recent
                    rate=np.divide(opposite.sum(-1),valid.sum(-1),out=np.zeros(count.shape),where=valid.sum(-1)>0)
                    targets={'count':count,'net':2*count-np.arange(120)[None,:],'recent5':rate}
                for stop in (120,60):
                    window=f'1_{stop}'
                    for target,x in targets.items():
                        for split,sl in [('train',slice(0,140)),('evaluation',slice(140,200))]:
                            a=h[sl,:stop];b=x[sl,:stop]
                            if target=='recent5':a=a[:,1:];b=b[:,1:]
                            ac,bc,mask=centered(a,b)
                            raw=corr(a,b);res=corr(ac,bc)
                            for unit in range(16):
                                rows.append(dict(seed=seed,group=group,window=window,target=target,split=split,
                                    unit=unit+1,r_raw=raw[unit],r_detrended=res[unit],valid_times=int(mask.sum())))
                    at,bt,_=centered(h[:140,:stop],count[:140,:stop]);trainr=corr(at,bt)
                    unit=int(np.nanargmax(np.abs(trainr)))
                    ae,be,mask=centered(h[140:,:stop],count[140:,:stop]);test_r=corr(ae,be)[unit]
                    # Same time positions remain paired; only whole-episode identity is permuted.
                    cross=ae[:,:,unit]@be.T
                    observed=np.trace(cross);n=len(be)
                    perms=np.argsort(rng.random((1999,n)),axis=1)
                    null=cross[np.arange(n)[None,:],perms].sum(1)
                    p=(1+np.sum(np.abs(null)>=abs(observed)))/2000
                    candidates.append(dict(seed=seed,group=group,window=window,unit=unit+1,
                        train_r=trainr[unit],evaluation_r=test_r,p_permutation=p,
                        same_sign=bool(trainr[unit]*test_r>0),valid_times=int(mask.sum())))
            print(f'correlations {seed}: complete',flush=True)
    allrows=pd.DataFrame(rows);c=pd.DataFrame(candidates)
    c['q_bh']=false_discovery_control(c.p_permutation.to_numpy(),method='bh')
    c['replicated']=(c.q_bh<.05)&c.same_sign
    allrows.to_csv(out/'all_unit_correlations.csv',index=False);c.to_csv(out/'selected_unit_validation.csv',index=False)
    summary=c.groupby(['group','window']).agg(networks=('seed','size'),replicated=('replicated','sum'),
        median_abs_train_r=('train_r',lambda x:x.abs().median()),median_abs_evaluation_r=('evaluation_r',lambda x:x.abs().median()))
    summary.to_csv(out/'summary.csv');print(summary.to_string())
    for group in GROUPS:
        fig,axes=plt.subplots(2,2,figsize=(12,12))
        for row,window in enumerate(('1_120','1_60')):
            f=allrows[(allrows.group==group)&(allrows.window==window)&(allrows.target=='count')&(allrows.split=='evaluation')]
            for col,metric in enumerate(('r_raw','r_detrended')):
                matrix=f.pivot(index='seed',columns='unit',values=metric)
                ax=axes[row,col];im=ax.imshow(matrix,vmin=-1,vmax=1,cmap='RdBu_r',aspect='auto')
                ax.set(title=f'{group} trials {window}: {metric}',xlabel='Hidden unit (within each network)',ylabel='Network seed',
                    xticks=range(16),xticklabels=range(1,17),yticks=range(30),yticklabels=[str(s)[-3:] for s in SEEDS])
                fig.colorbar(im,ax=ax,label='Held-out Pearson r')
        fig.tight_layout();fig.savefig(out/f'heatmap_{group}.png',dpi=160);plt.close(fig)
    text='# Analysis 2：单元与证据相关初筛\n\n仅分析冻结自主GRU；单元编号只在各网络内部有意义。主变量为反馈前累计反先验次数。所有单元结果含原始Pearson相关及条件内逐trial去均值相关，分别在训练和评估episode内去均值。后者为同时点跨episode的描述性关系，不是对评估集训练解码器。窗口固定1–120和1–60。\n\n'
    text+='候选在训练episode 0–139按累计计数去时间趋势相关绝对值选择，每网络/条件/窗口一个，评估episode 140–199。1999次整episode置换，240个候选双侧检验统一BH-FDR；复现要求q<.05且方向一致。其余单元不附加未经校正显著性声明。\n\n'
    text+='|条件|窗口|复现网络数|候选评估绝对r中位数|\n|---|---|---:|---:|\n'
    for (g,w),r in summary.iterrows():text+=f'|{g}|{w}|{int(r.replicated)}/30|{r.median_abs_evaluation_r:.3f}|\n'
    text+='\n净证据在固定trial下是累计反先验次数的线性变换，不构成独立机制证据。最近5次比例为辅助描述，未控制它来排除短期反馈解释。20-trial固定配额使累计计数在t=1,21,41,61,81,101无跨episode变异，已排除去时间趋势相关。原始相关可能主要来自时间趋势。复现结果表示证据相关候选单元，不能证明长期积分或因果监控。没有搜索额外窗口或按结果筛选网络。\n'
    (out/'REPORT.md').write_text(text,encoding='utf-8')
    write_json(out/'audit.json',dict(passed=True,networks=30,cells=120,units=16,windows=[[1,120],[1,60]],
        candidates=len(c),permutations=1999,fdr_family=240,code_hash=sha256(Path(__file__)),sources=hashes))


if __name__=='__main__':main()
