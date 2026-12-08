"""Cohort aggregation; network-level inference and explicit stage gates."""
import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest,false_discovery_control
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from ..common import SEEDS,GROUPS,DEFAULT_OUT,sha256,write_json
from .population_evidence import OUT,BASELINES


def boot(v,rng):
    v=np.asarray(v,float);assert np.isfinite(v).all() and len(v)==30
    b=v[rng.integers(0,30,(10000,30))].mean(1)
    return dict(mean=float(v.mean()),median=float(np.median(v)),lo=float(np.quantile(b,.025)),hi=float(np.quantile(b,.975)),positive=int((v>0).sum()))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--response',action='store_true');args=ap.parse_args()
    rng=np.random.default_rng(20261203)
    synth=json.loads((OUT/'synthetic_checks.json').read_text(encoding='utf-8'));assert all(x['passed'] for x in synth)
    frames={k:[] for k in ['decoding_metrics','direction_weights','direction_stability','unit_count_metrics','tuning']}
    response=[];binrows=[];recomputed=[]
    for seed in SEEDS:
        for group in GROUPS:
            dest=OUT/f'seed_{seed}'/group;a=json.loads((dest/'complete.json').read_text(encoding='utf-8'))
            assert sha256(Path(a['source']))==a['source_sha256']
            for name,digest in a['output_hashes'].items():assert sha256(dest/name)==digest
            for name in frames:frames[name].append(pd.read_csv(dest/(name+'.csv'),keep_default_na=False,na_values=['']))
            with np.load(dest/'evaluation_predictions.npz') as p:
                mm=frames['decoding_metrics'][-1]
                for r in mm.itertuples():
                    y=p[f'{r.stop}_truth'];pred=p[f'{r.stop}_{r.baseline}_{r.model}']
                    mask=np.ones(r.stop,bool) if r.scope=='all' else np.arange(r.stop)%20!=0
                    error=float(np.mean((y[:,mask]-pred[:,mask])**2));assert abs(error-r.mse)<1e-10
                assert all(np.isfinite(p[k]).all() for k in p.files)
            if args.response:
                a=json.loads((dest/'response_complete.json').read_text(encoding='utf-8'));assert a['crossfit_verified']
                for name,digest in a['outputs'].items():assert sha256(dest/name)==digest
                rm=pd.read_csv(dest/'response_metrics.csv');response.append(rm)
                binrows.append(pd.read_csv(dest/'conditional_bins.csv'))
                with np.load(dest/'response_predictions.npz') as p:
                    for r in rm.itertuples():
                        y=p[f'{r.stop}_{r.target}_truth'];pred=p[f'{r.stop}_{r.target}_{r.model}'];mask=p[f'{r.stop}_{r.target}_valid']
                        mse=float(np.mean((y[mask]-pred[mask])**2));assert abs(mse-r.mse)<1e-10
    rank=pd.read_csv(DEFAULT_OUT.parent.parent/'ranking/network_ranking_20261203.csv')[['seed','ranking_code']]
    data={k:pd.concat(v,ignore_index=True).merge(rank,on='seed',validate='many_to_one') for k,v in frames.items()}
    for k,v in data.items():v.to_csv(OUT/(k+'.csv'),index=False)
    d=data['decoding_metrics'];assert len(d)==120*2*7*4*2
    assert not d.duplicated(['seed','group','stop','baseline','model','scope']).any()
    assert np.isfinite(d[['r2','mse']]).all().all()
    effects=[]
    for keys,f in d.groupby(['seed','group','stop','baseline','scope']):
        m=f.set_index('model')
        for label,left,right in [('single_vs_base','base','single'),('full_vs_base','base','full'),('null_vs_base','base','null'),('full_vs_single','single','full')]:
            a=m.loc[left];b=m.loc[right]
            effects.append(dict(zip(['seed','group','stop','baseline','scope'],keys),contrast=label,
                base_r2=a.r2,full_r2=b.r2,delta_r2=b.r2-a.r2,base_mse=a.mse,full_mse=b.mse,
                partial_r2=(a.mse-b.mse)/a.mse if a.mse>1e-12 else np.nan,unstable=a.mse<1e-12 or a.r2>1-1e-6))
    ef=pd.DataFrame(effects).merge(rank,on='seed',validate='many_to_one');ef.to_csv(OUT/'decoding_effects.csv',index=False)
    summ=[]
    for keys,f in ef.groupby(['group','stop','baseline','scope','contrast']):
        row=dict(zip(['group','stop','baseline','scope','contrast'],keys))
        for metric in ['base_r2','full_r2','delta_r2','partial_r2']:
            vals=f[metric].to_numpy()
            if np.isfinite(vals).all():row.update({metric+'_'+k:v for k,v in boot(vals,rng).items()})
        summ.append(row)
    summary=pd.DataFrame(summ);summary.to_csv(OUT/'decoding_summary.csv',index=False)
    abs_summary=d.groupby(['group','stop','baseline','model','scope'])[['r2','mse','rmse']].mean().reset_index()
    abs_summary.to_csv(OUT/'absolute_decoding_summary.csv',index=False)
    stab=data['direction_stability'];assert np.isfinite(stab[['score_std','norm','median_fold_cosine']]).all().all()
    assert (stab.score_std>1e-12).all()
    ns=stab[stab.direction=='B3_null'];assert (ns.actor_dot.abs()/ns.norm.clip(lower=1)).max()<1e-8
    stab.groupby(['group','stop','direction'])[['effective_units_raw','effective_units_standardized','median_fold_cosine','min_fold_cosine']].median().to_csv(OUT/'direction_summary.csv')
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':10})
    for stop in (120,30):
        fig,axes=plt.subplots(2,2,figsize=(13,9))
        for ax,g in zip(axes.flat,GROUPS):
            for model,col in [('base','gray'),('single','#d95f02'),('full','#1b9e77'),('null','#7570b3')]:
                f=abs_summary[(abs_summary.group==g)&(abs_summary.stop==stop)&(abs_summary.model==model)&(abs_summary.scope=='variable')].set_index('baseline').loc[list(BASELINES)]
                ax.plot(range(7),f.r2,'o-',color=col,label=model)
            ax.set_xticks(range(7),list(BASELINES),rotation=30);ax.set_title(g);ax.set_ylabel('评估R²：排除证据零方差位置');ax.legend()
        fig.suptitle(f'群体证据解码：前{stop}次；时间增长可使基线R²很高');fig.tight_layout();fig.savefig(OUT/f'decoding_r2_{stop}.png',dpi=150);plt.close(fig)
        fig,axes=plt.subplots(2,2,figsize=(13,9))
        for ax,g in zip(axes.flat,GROUPS):
            for contrast,col in [('single_vs_base','#d95f02'),('full_vs_base','#1b9e77'),('null_vs_base','#7570b3')]:
                f=summary[(summary.group==g)&(summary.stop==stop)&(summary.contrast==contrast)&(summary.scope=='variable')].set_index('baseline').loc[list(BASELINES)]
                ax.errorbar(range(7),f.partial_r2_mean,yerr=[f.partial_r2_mean-f.partial_r2_lo,f.partial_r2_hi-f.partial_r2_mean],fmt='o-',color=col,label=contrast,capsize=2)
            ax.axhline(0,color='gray',lw=.8);ax.set_xticks(range(7),list(BASELINES),rotation=30);ax.set_title(g);ax.set_ylabel('相对基线剩余误差减少比例');ax.legend(fontsize=8)
        fig.suptitle(f'增量解码：前{stop}次；网络bootstrap95%区间');fig.tight_layout();fig.savefig(OUT/f'decoding_partial_{stop}.png',dpi=150);plt.close(fig)
    # Random subsets are averaged WITHIN network, never treated as independent networks.
    u=data['unit_count_metrics'];um=u.groupby(['seed','group','stop','method','n_units','scope'])[['r2','mse']].mean().reset_index()
    end=u[u.n_units==16].merge(d[(d.baseline=='B3')&(d.model=='full')][['seed','group','stop','scope','mse']],
        on=['seed','group','stop','scope'],suffixes=('_subset','_full'),validate='many_to_one')
    assert (end.mse_subset-end.mse_full).abs().max()<1e-9
    um.to_csv(OUT/'unit_count_network_means.csv',index=False)
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for ax,g in zip(axes.flat,GROUPS):
        for method in ['random','correlation','weights']:
            f=um[(um.group==g)&(um.stop==120)&(um.scope=='variable')&(um.method==method)].groupby('n_units').mse.mean()
            ax.plot(f.index,f,'o-',label=method)
        ax.set_title(g);ax.set_xlabel('隐藏单元数量');ax.set_ylabel('B3下评估MSE');ax.legend()
    fig.tight_layout();fig.savefig(OUT/'unit_count.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,4,figsize=(17,10),sharey=True)
    order=rank.sort_values('ranking_code').seed.tolist()
    for ax,g in zip(axes,GROUPS):
        w=data['direction_weights'];w=w[(w.group==g)&(w.stop==120)&(w.direction=='B3_null')]
        a=w.pivot(index='seed',columns='unit',values='raw_weight').loc[order].to_numpy()
        a=a/np.linalg.norm(a,axis=1,keepdims=True)
        im=ax.imshow(a,aspect='auto',cmap='RdBu_r',vmin=-1,vmax=1)
        ax.set_xticks(range(16),range(1,17));ax.set_title(g);ax.set_xlabel('网络内部单元编号')
        ax.set_yticks(range(30),rank.sort_values('ranking_code').ranking_code.tolist())
        fig.colorbar(im,ax=ax,label='原始坐标权重 / 方向范数')
    fig.suptitle('候选证据方向：每行一个网络；不同网络的同编号单元未对齐')
    fig.tight_layout();fig.savefig(OUT/'direction_weights.png',dpi=150);plt.close(fig)
    # Every network retains its identity: full cohort review PDF in ranking order.
    with PdfPages(OUT/'all_network_decoding.pdf') as pdf:
        for r in rank.sort_values('ranking_code').itertuples():
            fig,axes=plt.subplots(1,4,figsize=(16,4))
            for ax,g in zip(axes,GROUPS):
                for model in ['base','single','full','null']:
                    f=d[(d.seed==r.seed)&(d.group==g)&(d.stop==120)&(d.scope=='variable')&(d.model==model)].set_index('baseline').loc[list(BASELINES)]
                    ax.plot(range(7),f.mse,'o-',label=model)
                ax.set_xticks(range(7),list(BASELINES),rotation=60);ax.set_title(g);ax.set_ylabel('评估MSE');ax.legend(fontsize=7)
            fig.suptitle(f'{r.ranking_code} / {r.seed}：全部保留，不按得分分组');fig.tight_layout();pdf.savefig(fig);plt.close(fig)
    write_json(OUT/'decoding_gate.json',dict(passed=True,cells=120,synthetic_passed=True,metrics_recomputed=True,
        actor_null_checked=True,source_hashes_checked=True,scope='prediction only; no intervention',
        primary_decoding_window=120,primary_scope='variable',primary_response_window=119))
    if not args.response:
        print(summary[(summary.baseline=='B3')&(summary.stop==120)&(summary.scope=='variable')][['group','contrast','base_r2_mean','full_r2_mean','partial_r2_mean','delta_r2_positive']].to_string(index=False));return
    rd=pd.concat(response).merge(rank,on='seed',validate='many_to_one');rd.to_csv(OUT/'response_metrics.csv',index=False)
    rb=pd.concat(binrows).merge(rank,on='seed',validate='many_to_one');rb.to_csv(OUT/'conditional_bins.csv',index=False)
    reps=[]
    for keys,f in rd.groupby(['seed','group','stop','target']):
        m=f.set_index('model');a=m.loc['base']
        for name in ['external_evidence','internal_score','full_hidden']:
            b=m.loc[name];reps.append(dict(zip(['seed','group','stop','target'],keys),model=name,base_r2=a.r2,full_r2=b.r2,
                 delta_r2=b.r2-a.r2,partial_r2=(a.mse-b.mse)/a.mse,base_mse=a.mse,full_mse=b.mse))
    re=pd.DataFrame(reps).merge(rank,on='seed',validate='many_to_one');re.to_csv(OUT/'response_effects.csv',index=False)
    rs=[]
    for keys,f in re.groupby(['group','stop','target','model']):
        row=dict(zip(['group','stop','target','model'],keys))
        for metric in ['base_r2','full_r2','delta_r2','partial_r2']:row.update({metric+'_'+k:v for k,v in boot(f[metric],rng).items()})
        rs.append(row)
    rs=pd.DataFrame(rs);rs.to_csv(OUT/'response_summary.csv',index=False)
    primary=[]
    for g in GROUPS:
        for label in ['full_vs_single','null_vs_base']:
            v=ef[(ef.group==g)&(ef.stop==120)&(ef.baseline=='B3')&(ef.scope=='variable')&(ef.contrast==label)].delta_r2.to_numpy()
            nonzero=v[np.abs(v)>1e-12];p=binomtest(int((nonzero>0).sum()),len(nonzero),.5).pvalue if len(nonzero) else 1.
            primary.append(dict(group=g,comparison=label,n=len(v),positive=int((v>0).sum()),mean_delta_r2=v.mean(),p=p))
        v=re[(re.group==g)&(re.stop==119)&(re.target=='D')&(re.model=='internal_score')].delta_r2.to_numpy()
        nonzero=v[np.abs(v)>1e-12];p=binomtest(int((nonzero>0).sum()),len(nonzero),.5).pvalue if len(nonzero) else 1.
        primary.append(dict(group=g,comparison='D_internal_score_vs_base',n=len(v),positive=int((v>0).sum()),mean_delta_r2=v.mean(),p=p))
    tests=pd.DataFrame(primary);assert len(tests)==12;tests['q_bh']=false_discovery_control(tests.p,method='bh');tests.to_csv(OUT/'primary_tests.csv',index=False)
    fig,axes=plt.subplots(2,3,figsize=(15,8))
    for col,target in enumerate(['D','delta_win','delta_loss']):
        for row,stop in enumerate([30,119]):
            ax=axes[row,col]
            for j,name in enumerate(['external_evidence','internal_score','full_hidden']):
                f=rs[(rs.target==target)&(rs.stop==stop)&(rs.model==name)].set_index('group').loc[list(GROUPS)]
                xx=np.arange(4)+(j-1)*.18
                ax.errorbar(xx,f.partial_r2_mean,yerr=[f.partial_r2_mean-f.partial_r2_lo,f.partial_r2_hi-f.partial_r2_mean],fmt='o',capsize=3,label=name)
            ax.axhline(0,color='gray',lw=.8);ax.set_xticks(range(4),GROUPS);ax.set_title(f'{target}：前{stop}次');ax.set_ylabel('基线剩余误差减少比例');ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(OUT/'response_increment.png',dpi=150);plt.close(fig)
    # Descriptive only; broad logit bins do not constitute full confound control.
    fig,axes=plt.subplots(1,4,figsize=(16,4))
    for ax,g in zip(axes,GROUPS):
        for lb in range(5):
            f=rb[(rb.group==g)&(rb.stop==119)&(rb.logit_bin==lb)&rb.display]
            if f.empty:continue
            m=f.groupby('score_bin')[['mean_score','mean_D']].mean()
            ax.plot(m.mean_score,m.mean_D,'o-',label=f'L分位组{lb+1}')
        ax.axhline(0,color='gray',lw=.7);ax.set_title(g);ax.set_xlabel('内部证据分数（训练标准差单位）');ax.set_ylabel('平均D');ax.legend(fontsize=7)
    fig.suptitle('描述性分箱：仅展示≥10条episode的网络内格子；非因果调整');fig.tight_layout();fig.savefig(OUT/'conditional_response.png',dpi=150);plt.close(fig)
    test=ET.parse(OUT/'implementation_tests.xml').getroot().find('testsuite')
    assert int(test.attrib['tests'])==5 and int(test.attrib['failures'])==int(test.attrib['errors'])==0
    write_json(OUT/'method_definitions.json',dict(
        baseline_features={'B0':'intercept','B1':'unpenalized trial fixed effects',
        'B2':'B1 + previous outcome/action/validity','B3':'B1 + outcome/action/validity lags1-5',
        'B4':'B3 + current bet logit','B5':'B4 + current normalized tokens + reward lags1-5',
        'B3_tokens':'B3 + current normalized tokens'},
        evidence='pre-feedback log likelihood ratio .5 vs prior; no current outcome',
        preprocessing='within-training trial centering for B1-B5; global centering for B0; scales fit on centered training features',
        candidate='B3+actor-null coefficient, converted to original hidden coordinates; score is hidden-only linear component, not baseline prediction',
        response_score='5 outer grouped training folds; each with 5 inner folds selecting alpha. Standardize each held-out score with that outer training fit mean/std. Evaluation uses full-training fit.',
        main_decoding='120 trials, primary evaluation excludes t=1,21,41,61,81,101; all positions also saved',
        main_response='119 transitions; D masks current p outside [.01,.99]; delta logits use all rows',
        response_baseline='current L, sigmoid(L), action, normalized tokens, (t-1)/119, previous reward, outcome lags1-5 and validity',
        interpretation='linear candidate direction; no proof of independent belief, long memory, nonlinear nuisance exclusion, or causality',
        statistics='network bootstrap10000; 12 two-sided sign tests with BH; supplementary windows descriptive'))
    write_json(OUT/'final_gate.json',dict(passed=True,cells=120,network_count=30,primary_tests=12,implementation_tests=5,
        single_to_full_endpoint_verified=True,
        new_test_data=False,new_intervention=False,manual_status='awaiting_prediction_review',
        scripts={p.name:sha256(p) for p in Path(__file__).parent.glob('*population*.py')}))
    print(tests.to_string(index=False));print(rs[(rs.target=='D')&(rs.model=='internal_score')][['group','stop','delta_r2_mean','partial_r2_mean','delta_r2_positive']].to_string(index=False))


if __name__=='__main__':main()
