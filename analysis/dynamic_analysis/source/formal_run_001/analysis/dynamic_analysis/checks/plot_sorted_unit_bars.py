"""Display every held-out unit correlation, sorted by magnitude for inspection only."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch
from matplotlib import font_manager
from ..common import DEFAULT_OUT,GROUPS,SEEDS,sha256,write_json

def main():
    font=Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams['axes.unicode_minus']=False
    old=DEFAULT_OUT.parent/'evidence_correlations_20261127'
    out=DEFAULT_OUT.parent/'sorted_unit_bars_20261130';out.mkdir(exist_ok=True)
    src=old/'all_unit_correlations.csv';selection=old/'selected_unit_validation.csv'
    d=pd.read_csv(src).query("target=='count' and split=='evaluation'")
    s=pd.read_csv(selection).set_index(['seed','group','window'])
    assert len(d)==3840
    tables=[];panels={}
    for key,q in d.groupby(['seed','group','window']):
        q=q.copy();q['abs_r']=q.r_detrended.abs()
        q=q.sort_values(['abs_r','unit'],ascending=[False,True]);q['display_rank']=np.arange(1,17)
        q['original_candidate']=q.unit.eq(int(s.loc[key,'unit']))
        assert len(q)==16 and q.original_candidate.sum()==1 and q.abs_r.is_monotonic_decreasing
        panels[key]=q;tables.append(q)
    pd.concat(tables).to_csv(out/'sorted_unit_values.csv',index=False)
    legend=[Patch(facecolor='#2878B5',label='正相关'),Patch(facecolor='#E68733',label='负相关'),
            Patch(facecolor='white',edgecolor='#C62828',linewidth=2,label='红框：原训练集选出的候选')]
    def draw(ax,seed,g,w,detail=False):
        q=panels[(seed,g,w)];x=np.arange(16)
        ax.bar(x,q.abs_r,color=np.where(q.r_detrended>=0,'#2878B5','#E68733'),
            edgecolor=np.where(q.original_candidate,'#C62828','white'),linewidth=np.where(q.original_candidate,2.2,.3))
        ax.set(ylim=(0,1),xticks=x,xticklabels=q.unit.astype(str),title=f'网络 {seed}',ylabel='相关绝对值 |r|')
        ax.tick_params(labelsize=7 if detail else 6);ax.title.set_fontsize(10 if detail else 9)
        ax.axhline(.5,color='gray',ls=':',lw=.7);ax.set_axisbelow(True);ax.grid(axis='y',alpha=.15)
        if detail:
            ax.set_xlabel('单元编号（按评估集 |r| 降序排列）')
            for k,v in enumerate(q.abs_r):ax.text(k,v+.014,f'{v:.2f}',ha='center',fontsize=6)
        ax.spines[['top','right']].set_visible(False)
    with PdfPages(out/'all_networks_sorted_units.pdf') as pdf:
        for w in ('1_60','1_120'):
            for g in GROUPS:
                fig,axes=plt.subplots(10,3,figsize=(18,27))
                for ax,seed in zip(axes.ravel(),SEEDS):draw(ax,seed,g,w)
                fig.suptitle(f'{g}｜前{w.split("_")[1]}试次｜30个网络 × 全部16个单元\n评估集：激活与累计反先验证据的去同trial均值相关；柱高为绝对值',fontsize=16,y=.995)
                fig.legend(handles=legend,loc='upper center',bbox_to_anchor=(.5,.971),ncol=3,fontsize=11)
                fig.tight_layout(rect=(0,.01,1,.958),h_pad=1.5)
                fig.savefig(out/f'{g}_{w}_overview.png',dpi=160);plt.close(fig)
                for start in range(0,30,6):
                    fig,axes=plt.subplots(3,2,figsize=(14,10))
                    for ax,seed in zip(axes.ravel(),SEEDS[start:start+6]):draw(ax,seed,g,w,True)
                    fig.suptitle(f'{g}｜前{w.split("_")[1]}试次｜网络 {start+1}–{start+6}/30\n评估集去同trial均值相关；排序仅供展示，不重选候选',fontsize=13)
                    fig.legend(handles=legend,loc='upper center',bbox_to_anchor=(.5,.923),ncol=3,fontsize=9)
                    fig.tight_layout(rect=(0,0,1,.895));pdf.savefig(fig);plt.close(fig)
                print(g,w,'complete',flush=True)
    write_json(out/'audit.json',dict(passed=True,panels=len(panels),bars=len(d),pdf_pages=40,
        source_sha256=sha256(src),selection_sha256=sha256(selection),script_sha256=sha256(Path(__file__)),
        metric='held-out same-trial demeaned Pearson; bar height abs(r), color sign; sorted by held-out abs(r) for display only'))

if __name__=='__main__':main()
