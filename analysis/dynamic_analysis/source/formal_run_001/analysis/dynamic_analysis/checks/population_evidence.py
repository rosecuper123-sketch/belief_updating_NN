"""Episode-held-out population evidence decoding. No policy training or intervention."""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from ..common import DEFAULT_OUT,SEEDS,GROUPS,CONDITIONS,null_basis,sha256,write_json

OUT=DEFAULT_OUT.parent/'population_evidence_20261203'
ALPHAS=np.array([.01,.1,1.,10.,100.])
BASELINES=('B0','B1','B2','B3','B4','B5','B3_tokens')


def folds(ids):
    ids=np.asarray(ids)
    return [(ids[a],ids[b]) for a,b in GroupKFold(5).split(ids,groups=ids)]


class Context:
    """Unpenalized trial effects; independent feature scales fit on training episodes.

    Validation sufficient statistics avoid repeated matrix products across nested models.
    """
    def __init__(self,x,y,tr,va,fe=True):
        self.xmean=x[tr].mean(0) if fe else x[tr].mean((0,1))[None,:]
        self.ymean=y[tr].mean(0) if fe else np.array([y[tr].mean()])
        a=(x[tr]-self.xmean).reshape(-1,x.shape[-1])
        self.scale=a.std(0);self.scale[self.scale<1e-12]=1.
        a=a/self.scale;b=(y[tr]-self.ymean).ravel()
        v=((x[va]-self.xmean)/self.scale).reshape(-1,x.shape[-1]);u=(y[va]-self.ymean).ravel()
        self.gram=a.T@a;self.xy=a.T@b
        self.vgram=v.T@v;self.vxy=v.T@u;self.vyy=u@u;self.n=len(u)

    def coefficients(self,cols):
        cols=np.asarray(cols,dtype=int)
        if not len(cols):return np.empty((0,len(ALPHAS)))
        val,vec=np.linalg.eigh(self.gram[np.ix_(cols,cols)])
        assert val.min()>-1e-6
        return vec@((vec.T@self.xy[cols])[:,None]/(np.maximum(val,0)[:,None]+ALPHAS))

    def losses(self,cols):
        cols=np.asarray(cols,dtype=int);b=self.coefficients(cols)
        sse=self.vyy-2*np.sum(b*self.vxy[cols,None],axis=0)+np.sum(b*(self.vgram[np.ix_(cols,cols)]@b),axis=0)
        assert sse.min()>-1e-6*max(1.,self.vyy)
        return np.maximum(sse,0)/self.n


def select_model(x,y,ids,cols,fe=True,contexts=None,final=None):
    if contexts is None:contexts=[Context(x,y,tr,va,fe) for tr,va in folds(ids)]
    losses=np.stack([c.losses(cols) for c in contexts])
    ai=int(np.argmin(losses.mean(0)))
    if final is None:final=Context(x,y,ids,ids,fe)
    coef=np.zeros(x.shape[-1]);coef[np.asarray(cols,int)]=final.coefficients(cols)[:,ai]
    return dict(coef=coef,raw_coef=coef/final.scale,xmean=final.xmean,ymean=final.ymean,scale=final.scale,
                alpha=float(ALPHAS[ai]),cv_mse=float(losses.mean(0)[ai]),cols=np.asarray(cols,int))


def predict(m,x):
    return m['ymean']+((x-m['xmean'])/m['scale'])@m['coef']


def lag_array(a,k=5):
    v=np.zeros((*a.shape,k));valid=np.zeros_like(v)
    for j in range(1,k+1):v[:,j:,j-1]=a[:,:-j];valid[:,j:,j-1]=1
    return v,valid


def make_features(f):
    h=f['hidden'].astype(float);y=f['outcomes'].astype(float);a=f['actions'].astype(float)
    O,V=lag_array(y);A,_=lag_array(a);R=A*(2*O-1)
    L=f['logits'].astype(float);K=f['inputs'][:,:,3].astype(float)
    q=null_basis(f['actor_weight'].ravel())
    # Maximal layout: outcome5, action5, validity5, L, K, reward5, h16, null15.
    x=np.concatenate([O,A,V,L[:,:,None],K[:,:,None],R,h,h@q],axis=-1)
    assert x.shape[-1]==53
    b3=list(range(15))
    base={'B0':[],'B1':[],'B2':[0,5,10],'B3':b3,'B4':b3+[15],
          'B5':b3+[15,16]+list(range(17,22)),'B3_tokens':b3+[16]}
    return x,base,np.arange(22,38),np.arange(38,53),q


def metrics(y,p,mask):
    yy=y[:,mask].ravel();pp=p[:,mask].ravel();mse=float(np.mean((yy-pp)**2));var=float(yy.var())
    return dict(r2=1-mse/var if var>1e-12 else np.nan,mse=mse,rmse=float(np.sqrt(mse)),n=len(yy))


def direction(m,features,q,kind,h):
    raw=m['raw_coef'][features]
    w=q@raw if kind=='null' else raw
    norm=float(np.linalg.norm(w));s=h@w
    mu=float(s[:140].mean());sd=float(s[:140].std())
    z=(s-mu)/sd if sd>1e-12 else np.zeros_like(s)
    return w,z,mu,sd,norm


def counts_analysis(x,y,ids,stop,basecols,hcols,contexts,final,seed,group):
    """No subset is selected on evaluation; random subsets are all retained."""
    rng=np.random.default_rng(seed+GROUPS.index(group)*1000+stop)
    choices=[]
    for n in (1,2,4,8,12,16):
        choices.extend([(n,'random',j,np.sort(rng.choice(16,n,replace=False))) for j in range(20)])
        choices.extend([(n,'correlation',0,None),(n,'weights',0,None)])
    def rank(c,method):
        if method=='correlation':
            score=np.abs(c.xy[hcols])/np.sqrt(np.maximum(np.diag(c.gram)[hcols],1e-12))
        else:
            cols=np.r_[basecols,hcols];b=c.coefficients(cols)[:,3] # prespecified alpha=10 ranking model
            score=np.abs(b[-16:])
        return np.argsort(-score,kind='stable')
    ranks={(id(c),method):rank(c,method) for c in contexts+[final] for method in ('correlation','weights')}
    rows=[]
    for n,method,j,subset in choices:
        losses=[]
        for c in contexts:
            chosen=subset if subset is not None else ranks[id(c),method][:n]
            losses.append(c.losses(np.r_[basecols,hcols[chosen]]))
        ai=int(np.argmin(np.mean(losses,axis=0)))
        chosen=subset if subset is not None else ranks[id(final),method][:n]
        cols=np.r_[basecols,hcols[chosen]].astype(int)
        b=np.zeros(x.shape[-1]);b[cols]=final.coefficients(cols)[:,ai]
        pred=final.ymean+((x[140:]-final.xmean)/final.scale)@b
        for label,mask in [('all',np.ones(stop,bool)),('variable',(np.arange(stop)%20)!=0)]:
            rows.append(dict(seed=seed,group=group,stop=stop,method=method,repeat=j,n_units=n,
                units=','.join(str(i+1) for i in chosen),alpha=ALPHAS[ai],scope=label,**metrics(y[140:],pred,mask)))
    return rows


def cell(seed,group):
    source=DEFAULT_OUT/'extracted'/f'seed_{seed}'/f'{group}.npz'
    digest=sha256(source);assert digest==json.loads(source.with_suffix('.json').read_text(encoding='utf-8'))['output_sha256']
    with np.load(source) as f:archive={k:f[k] for k in f.files}
    x,base,hcols,ncols,q=make_features(archive)
    cue=CONDITIONS[group][0];o=archive['outcomes'].astype(float)
    inc=o*np.log(.5/cue)+(1-o)*np.log(.5/(1-cue))
    y=np.c_[np.zeros(200),np.cumsum(inc,1)[:,:-1]]
    assert np.max(np.abs(y-(archive['opposite_count_pre']*np.log(.7/.3)+np.arange(120)[None,:]*np.log(.5/.7))))<1e-5
    assert np.max(np.abs(q.T@archive['actor_weight'].ravel()))<1e-10
    dest=OUT/f'seed_{seed}'/group;dest.mkdir(parents=True,exist_ok=True)
    rows=[];weights=[];tuning=[];stability=[];unitrows=[];predictions={};scores={}
    ids=np.arange(140)
    for stop in (120,30):
        xx=x[:,:stop];yy=y[:,:stop];hh=archive['hidden'][:,:stop].astype(float)
        cs=[Context(xx,yy,tr,va,True) for tr,va in folds(ids)];fc=Context(xx,yy,ids,ids,True)
        cs0=[Context(xx,yy,tr,va,False) for tr,va in folds(ids)];fc0=Context(xx,yy,ids,ids,False)
        models={}
        for bn in BASELINES:
            contexts,final=(cs0,fc0) if bn=='B0' else (cs,fc)
            for kind,additional in [('base',[]),('single',None),('full',hcols),('null',ncols)]:
                if kind=='single':
                    # Jointly select the single unit and alpha only with grouped training CV.
                    losses=np.array([np.mean([c.losses(base[bn]+[int(j)]) for c in contexts],axis=0) for j in hcols])
                    unit,ai=np.unravel_index(np.argmin(losses),losses.shape)
                    cols=np.r_[base[bn],hcols[unit]].astype(int)
                    coef=np.zeros(xx.shape[-1]);coef[cols]=final.coefficients(cols)[:,ai]
                    m=dict(coef=coef,raw_coef=coef/final.scale,xmean=final.xmean,ymean=final.ymean,scale=final.scale,
                           alpha=float(ALPHAS[ai]),cv_mse=float(losses[unit,ai]),cols=cols,unit=int(unit+1))
                else:
                    m=select_model(xx,yy,ids,np.r_[base[bn],additional].astype(int),bn!='B0',contexts,final)
                models[bn,kind]=m;pred=predict(m,xx[140:])
                predictions[f'{stop}_{bn}_{kind}']=pred
                tuning.append(dict(seed=seed,group=group,stop=stop,baseline=bn,model=kind,
                    alpha=m['alpha'],cv_mse=m['cv_mse'],unit=m.get('unit',0)))
                for label,mask in [('all',np.ones(stop,bool)),('variable',(np.arange(stop)%20)!=0)]:
                    rows.append(dict(seed=seed,group=group,stop=stop,baseline=bn,model=kind,scope=label,**metrics(yy[140:],pred,mask)))
        predictions[f'{stop}_truth']=yy[140:]
        # Full 16D coordinate weights and episode-out-of-fold scores for the response stage.
        for bn,kind,features in [('B3','null',ncols),('B1','full',hcols)]:
            name=f'{stop}_{bn}_{kind}';m=models[bn,kind]
            w,z,mu,sd,norm=direction(m,features,q,kind,hh)
            if kind=='null':assert abs(w@archive['actor_weight'].ravel())<1e-8*max(1.,norm)
            oof=np.zeros((140,stop));foldweights=[]
            for fi,(tr,va) in enumerate(folds(ids)):
                inner=select_model(xx,yy,tr,np.r_[base[bn],features].astype(int),True)
                wr=inner['raw_coef'][features];wf=q@wr if kind=='null' else wr
                vals=hh@wf;fm=vals[tr].mean();fs=vals[tr].std()
                oof[va]=(vals[va]-fm)/fs if fs>1e-12 else 0.
                foldweights.append(wf)
                scores[f'{name}_fold{fi}_train_episodes']=tr;scores[f'{name}_fold{fi}_valid_episodes']=va
                assert not set(tr)&set(va)
            cos=[]
            for a in range(5):
                for b in range(a):
                    den=np.linalg.norm(foldweights[a])*np.linalg.norm(foldweights[b])
                    cos.append(float(np.dot(foldweights[a],foldweights[b])/den) if den>1e-12 else np.nan)
            stdh=hh[:140].std((0,1));ws=w*stdh
            def pr(v):
                return float(np.sum(v*v)**2/np.sum(v**4)) if np.sum(v**4)>1e-20 else np.nan
            stability.append(dict(seed=seed,group=group,stop=stop,direction=f'{bn}_{kind}',norm=norm,
                score_std=sd,effective_units_raw=pr(w),effective_units_standardized=pr(ws),
                median_fold_cosine=float(np.nanmedian(cos)),min_fold_cosine=float(np.nanmin(cos)),
                actor_dot=float(w@archive['actor_weight'].ravel())))
            for j in range(16):weights.append(dict(seed=seed,group=group,stop=stop,direction=f'{bn}_{kind}',unit=j+1,
                raw_weight=w[j],standardized_hidden_weight=ws[j]))
            scores[name+'_oof']=oof;scores[name+'_evaluation']=z[140:]
            scores[name+'_weight']=w;scores[name+'_fold_weights']=np.array(foldweights)
            scores[name+'_mean_std']=np.array([mu,sd])
            # Preserve complete decoder, including unpenalized time intercepts.
            for key in ['coef','raw_coef','xmean','ymean','scale','cols']:scores[name+'_'+key]=m[key]
        unitrows.extend(counts_analysis(xx,yy,ids,stop,np.array(base['B3']),hcols,cs,fc,seed,group))
    pd.DataFrame(rows).to_csv(dest/'decoding_metrics.csv',index=False)
    pd.DataFrame(tuning).to_csv(dest/'tuning.csv',index=False)
    pd.DataFrame(weights).to_csv(dest/'direction_weights.csv',index=False)
    pd.DataFrame(stability).to_csv(dest/'direction_stability.csv',index=False)
    pd.DataFrame(unitrows).to_csv(dest/'unit_count_metrics.csv',index=False)
    np.savez_compressed(dest/'evaluation_predictions.npz',**predictions)
    np.savez_compressed(dest/'evidence_directions.npz',**scores)
    assert sha256(source)==digest
    write_json(dest/'complete.json',dict(seed=seed,group=group,source=str(source.resolve()),source_sha256=digest,
        passed=True,training_episodes=[0,139],evaluation_episodes=[140,199],trials=[120,30],
        output_hashes={p.name:sha256(p) for p in dest.iterdir() if p.name!='complete.json'}))
    print('POPULATION COMPLETE',seed,group,flush=True)


def worker(seed):
    with threadpool_limits(1):
        for group in GROUPS:cell(seed,group)


def synthetic():
    from sklearn.linear_model import Ridge
    rng=np.random.default_rng(20261203);n=200;t=60
    o=rng.binomial(1,.5,(n,t)).astype(float);y=np.c_[np.zeros(n),np.cumsum(o-.5,1)[:,:-1]]
    recent,_=lag_array(o);ids=np.arange(140);test=np.arange(140,200)
    checks=[]
    def score(x,cols):
        m=select_model(x,y,ids,cols,True);p=predict(m,x[test]);return np.mean((y[test]-p)**2),m
    time=np.broadcast_to(np.arange(t)[None,:,None],(n,t,16)).astype(float)
    x=np.concatenate([recent,time],-1);base,b=score(x,np.arange(5));full,f=score(x,np.arange(21))
    assert abs(full-base)<1e-10;checks.append(dict(test='pure_time',base_mse=base,full_mse=full,passed=True))
    short=recent@rng.normal(size=(5,16));x=np.concatenate([recent,short],-1)
    base,_=score(x,np.arange(5));full,_=score(x,np.arange(21))
    assert abs((base-full)/base)<.03;checks.append(dict(test='short_memory',base_mse=base,full_mse=full,passed=True))
    noise=rng.normal(0,8,(n,t,16));noise-=noise.mean(-1,keepdims=True)
    h=y[:,:,None]+noise;full,m=score(h,np.arange(16));single=min(score(h,[j])[0] for j in range(16))
    assert full<single*.1;checks.append(dict(test='distributed_signal',base_mse=single,full_mse=full,passed=True))
    # Exact agreement with an explicit Ridge on within-trial centered training data.
    c=Context(h,y,ids,ids,True);cols=np.arange(16);ai=2
    sk=Ridge(alpha=ALPHAS[ai],fit_intercept=False).fit(((h[ids]-c.xmean)/c.scale).reshape(-1,16),(y[ids]-c.ymean).ravel())
    np.testing.assert_allclose(c.coefficients(cols)[:,ai],sk.coef_,atol=1e-9,rtol=1e-9)
    pred=predict(m,h[test]);changed=y.copy();changed[test]=rng.normal(size=changed[test].shape)*100
    other=select_model(h,changed,ids,cols,True)
    np.testing.assert_array_equal(m['coef'],other['coef']);np.testing.assert_array_equal(pred,predict(other,h[test]))
    checks.append(dict(test='ridge_equivalence_and_no_eval_target_leakage',passed=True))
    OUT.mkdir(exist_ok=True);write_json(OUT/'synthetic_checks.json',checks)
    print(checks,flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--synthetic-only',action='store_true');ap.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS))
    args=ap.parse_args()
    with threadpool_limits(1):synthetic()
    if args.synthetic_only:return
    assert set(args.seeds)<=set(SEEDS)
    write_json(OUT/'config.json',dict(seeds=list(SEEDS),groups=list(GROUPS),alphas=ALPHAS.tolist(),
        windows=[120,30],baselines=list(BASELINES),folds=5,outer_crossfit_folds=5,random_subsets=20,
        subset_sizes=[1,2,4,8,12,16],subset_ranking_ridge_alpha=10.,workers=3,scope='exploratory_existing_episodes',
        script_sha256=sha256(Path(__file__)),train=[0,139],evaluation=[140,199],new_intervention=False))
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(3) as pool:
        for _ in pool.map(worker,args.seeds):pass


if __name__=='__main__':main()
