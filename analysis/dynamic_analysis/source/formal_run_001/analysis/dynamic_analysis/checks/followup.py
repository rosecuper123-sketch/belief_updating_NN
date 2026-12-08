"""Resumable, frozen-policy follow-up. Each module has its own provenance gate."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import json,argparse,warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import enet_path
from ..common import DEFAULT_OUT,SEEDS,GROUPS,CONDITIONS,sha256,write_json,null_basis
from .population_evidence import Context,select_model,predict,folds,make_features,OUT as OLD
OUT=OLD.parent/'population_followup_20261203'
TRAIN=np.arange(140);EVAL=np.arange(140,200)

def load(seed,g):
    p=DEFAULT_OUT/'extracted'/f'seed_{seed}'/f'{g}.npz'
    assert sha256(p)==json.loads(p.with_suffix('.json').read_text(encoding='utf-8'))['output_sha256']
    with np.load(p) as f:a={k:f[k] for k in f.files}
    cue=CONDITIONS[g][0];o=a['outcomes'].astype(float)
    e=o*np.log(.5/cue)+(1-o)*np.log(.5/(1-cue))
    y=np.c_[np.zeros(len(o)),np.cumsum(e,1)[:,:-1]]
    return a,y,p

def measure(y,p):
    y=np.asarray(y).ravel();p=np.asarray(p).ravel();m=float(np.mean((y-p)**2));v=float(y.var())
    return dict(mse=m,r2=1-m/v if v>1e-12 else np.nan,bias=float(np.mean(p-y)),
                corr=float(np.corrcoef(y,p)[0,1]) if min(y.std(),p.std())>1e-12 else np.nan,n=len(y))

def destination(seed,g):
    d=OUT/f'seed_{seed}'/g;d.mkdir(parents=True,exist_ok=True);return d

def done(d,module,source):
    p=d/f'{module}_complete.json'
    if not p.exists():return False
    j=json.loads(p.read_text(encoding='utf-8'))
    assert j['source_sha256']==sha256(source),'source changed'
    assert j['script_sha256']==sha256(Path(__file__)),'script changed: explicitly invalidate module before recompute'
    for n,h in j['outputs'].items():assert sha256(d/n)==h
    return True

def finish(d,module,source,files,**extra):
    write_json(d/f'{module}_complete.json',dict(passed=True,source=str(source),source_sha256=sha256(source),
        script_sha256=sha256(Path(__file__)),outputs={n:sha256(d/n) for n in files},**extra))

def inventory():
    rows=[]
    for p in sorted(OLD.rglob('*')):
        if not p.is_file() or p.name in ('file_inventory.csv','README.md'):continue
        schema=''
        if p.suffix=='.csv':schema=json.dumps(pd.read_csv(p,nrows=0).columns.tolist())
        if p.suffix=='.npz':
            with np.load(p) as f:schema=json.dumps({k:list(f[k].shape) for k in f.files})
        role='per_network' if p.parent!=OLD else ('figure' if p.suffix in ('.png','.pdf') else 'summary_or_audit')
        rows.append(dict(path=p.relative_to(OLD).as_posix(),category=role,bytes=p.stat().st_size,sha256=sha256(p),schema=schema))
    pd.DataFrame(rows).to_csv(OLD/'file_inventory.csv',index=False,encoding='utf-8-sig')

def structure(seed,g):
    a,y,source=load(seed,g);d=destination(seed,g)
    if done(d,'structure',source):return
    x,base,hc,nc,q=make_features(a);rows=[];wr=[];save={}
    strengths=np.logspace(1,-5,15);ratios=(.1,.5,.9,1.)
    for stop in (120,30):
        xx=x[:,:stop];yy=y[:,:stop];mask=np.arange(stop)%20!=0
        for kind,features in [('full',hc),('null',nc)]:
            cols=np.r_[base['B3'],features].astype(int);z=xx[:,:,cols]
            contexts=[Context(z,yy,tr,va) for tr,va in folds(TRAIN)]
            final=Context(z,yy,TRAIN,TRAIN)
            losses=np.zeros((4,15));cv_converged=True
            for (tr,va),c in zip(folds(TRAIN),contexts):
                xt=((z[tr]-c.xmean)/c.scale).reshape(-1,len(cols));yt=(yy[tr]-c.ymean).ravel()
                for ri,ratio in enumerate(ratios):
                    _,b,gaps=enet_path(xt,yt,l1_ratio=ratio,alphas=strengths,precompute=xt.T@xt,max_iter=50000,tol=1e-7)
                    cv_converged &= bool(np.max(gaps)<1e-5*max(1.,float(yt@yt/len(yt))))
                    losses[ri]+=(c.vyy-2*np.sum(b*c.vxy[:,None],0)+np.sum(b*(c.vgram@b),0))/c.n
            ri,ai=np.unravel_index(np.argmin(losses),losses.shape)
            xt=((z[TRAIN]-final.xmean)/final.scale).reshape(-1,len(cols));yt=(yy[TRAIN]-final.ymean).ravel()
            _,b,gaps=enet_path(xt,yt,l1_ratio=ratios[ri],alphas=[strengths[ai]],max_iter=100000,tol=1e-8)
            coef=b[:,0];raw=coef/final.scale
            pred=final.ymean+((z[EVAL]-final.xmean)/final.scale)@coef
            w=raw[-len(features):];w=q@w if kind=='null' else w
            wstd=w*a['hidden'][:140,:stop].std((0,1));energy=np.sort(w*w)[::-1];s=float(energy.sum())
            rows.append(dict(seed=seed,group=g,stop=stop,model='elastic_net',kind=kind,alpha=strengths[ai],l1_ratio=ratios[ri],
                cv_mse=losses[ri,ai]/5,converged=cv_converged and gaps[0]<1e-5*max(1.,yt.var()),
                nonzero_coordinates=int(np.count_nonzero(coef[-len(features):])),top1=energy[0]/s if s else np.nan,
                top2=energy[:2].sum()/s if s else np.nan,participation=s*s/np.sum(w**4) if s else np.nan,
                **measure(yy[EVAL][:,mask],pred[:,mask])))
            rm=select_model(z,yy,TRAIN,np.arange(len(cols)))
            rp=predict(rm,z[EVAL]);rw=rm['raw_coef'][-len(features):];rw=q@rw if kind=='null' else rw
            re=np.sort(rw*rw)[::-1];rs=re.sum()
            rows.append(dict(seed=seed,group=g,stop=stop,model='ridge',kind=kind,alpha=rm['alpha'],l1_ratio=0,
                cv_mse=rm['cv_mse'],converged=True,nonzero_coordinates=len(features),top1=re[0]/rs,top2=re[:2].sum()/rs,
                participation=rs*rs/np.sum(rw**4),**measure(yy[EVAL][:,mask],rp[:,mask])))
            for model,ww in [('elastic_net',w),('ridge',rw)]:
                for j,v in enumerate(ww):wr.append(dict(seed=seed,group=g,stop=stop,kind=kind,model=model,unit=j+1,weight=v,standardized_weight=v*a['hidden'][:140,:stop,j].std()))
            name=f'{stop}_{kind}';save[name+'_prediction']=pred;save[name+'_coef']=coef;save[name+'_xmean']=final.xmean;save[name+'_scale']=final.scale;save[name+'_ymean']=final.ymean
    pd.DataFrame(rows).to_csv(d/'structure_metrics.csv',index=False);pd.DataFrame(wr).to_csv(d/'structure_weights.csv',index=False)
    np.savez_compressed(d/'structure_models.npz',**save)
    finish(d,'structure',source,['structure_metrics.csv','structure_weights.csv','structure_models.npz'])
    print('STRUCTURE',seed,g,flush=True)

def transfer(seed,g):
    a,y,source=load(seed,g);d=destination(seed,g)
    if done(d,'transfer',source):return
    q=null_basis(a['actor_weight'].ravel());rows=[];arrays={}
    for window,sl in [('early',slice(0,60)),('late',slice(60,120)),('all',slice(0,120))]:
        for kind in ('full','null','time'):
            def feature(b):
                if kind=='time':
                    t=np.broadcast_to(np.arange(120)[None,:,None]/119,(200,120,1));return np.concatenate([t,t*t],-1)
                h=b['hidden'].astype(float);return h if kind=='full' else h@q
            x=feature(a);m=select_model(x[:,sl],y[:,sl],TRAIN,np.arange(x.shape[-1]),False)
            lo,hi=y[TRAIN,sl].min(),y[TRAIN,sl].max()
            for target in GROUPS if window=='all' else (g,):
                b,yt,_=load(seed,target);pr=predict(m,feature(b)[EVAL])
                for dest,ts in [('early',slice(0,60)),('late',slice(60,120)),('all',slice(0,120))]:
                    yy=yt[EVAL,ts];pp=pr[:,ts];inrange=(yy>=lo)&(yy<=hi)
                    for scope,mask in [('all',np.ones_like(yy,bool)),('source_target_range',inrange)]:
                        if not mask.any():continue
                        rows.append(dict(seed=seed,source_group=g,target_group=target,source_window=window,target_window=dest,kind=kind,scope=scope,
                            support_fraction=inrange.mean(),alpha=m['alpha'],**measure(yy[mask],pp[mask])))
                arrays[f'{window}_{kind}_{target}']=pr
            for key in ('coef','xmean','scale','ymean'):arrays[f'{window}_{kind}_{key}']=m[key]
    pd.DataFrame(rows).to_csv(d/'transfer_metrics.csv',index=False);np.savez_compressed(d/'transfer_models.npz',**arrays)
    finish(d,'transfer',source,['transfer_metrics.csv','transfer_models.npz'])
    print('TRANSFER',seed,g,flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('module',choices=['inventory','structure','transfer']);p.add_argument('--seed',type=int);args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.module=='inventory':inventory();return
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        for seed in (args.seed,) if args.seed else SEEDS:
            for g in GROUPS:globals()[args.module](seed,g)
if __name__=='__main__':main()
