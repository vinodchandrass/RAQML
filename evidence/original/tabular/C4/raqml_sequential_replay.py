"""RAQML noisy inference: empirical robust sequential replay, not a formal risk certificate.
Run: python raqml_sequential_replay.py --noisy predictions.csv --noise-metrics metrics.csv
     --calibration calibration_predictions.csv --test test_predictions.csv --out replay_results
Dependencies: numpy, pandas. Existing quantum predictions are reused; no simulation.
"""
import argparse, hashlib, itertools, json, time
from pathlib import Path
import numpy as np
import pandas as pd

NOISE = ('ideal','depolarizing','amplitude','phase')
SHOTS = (32,128,512)
ALPHA = .35
PRICES = (.002,.02,.1)  # cost per 512 TOTAL quantum shots
THRESH = (.5,.6,.7,.8,.9)
GATES = (.6,.7,.8,.9,1.000001)
EARLY = (.7,.8,.9,.95)
MARGINS = (0.,.10)
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def classify(p):
    return (p>=.5).astype(np.int8)
def confidence(p):
    return np.maximum(p,1-p)
def split(ids,y,seed):
    rng=np.random.default_rng(seed)
    select=np.zeros(len(ids),dtype=bool)
    for label in np.unique(y):
        ix=np.flatnonzero(y==label)
        select[rng.permutation(ix)[:len(ix)//2]]=True
    return select,~select
def verify(q,c,t,m):
    assert len(q)==202860 and q.run_id.nunique()==70
    assert not q.duplicated(['run_id','partition','sample_id','noise','shots_per_circuit']).any()
    assert set(q.noise)==set(NOISE) and set(q.shots_per_circuit)==set(SHOTS)
    assert set(q.partition)=={'calibration','test'}
    assert (q.total_shots==q.circuits*q.shots_per_circuit).all()
    assert (q.groupby('run_id').circuits.nunique()==1).all()
    assert (q.groupby(['run_id','partition','sample_id']).size()==12).all()
    assert (q.groupby(['dataset','seed','partition','sample_id']).y_true.nunique()==1).all()
    for x in (q,c,t):
        assert x.probability.between(0,1).all()
        assert set(x.y_true)=={0,1}
    t=t.copy(); t['partition']='test'
    ct=pd.concat([c,t],ignore_index=True)
    assert not ct.duplicated(['run_id','partition','sample_id']).any()
    assert (ct.groupby(['dataset','seed','partition','sample_id']).y_true.nunique()==1).all()
    qkey=q[['dataset','seed','partition','sample_id','y_true']].drop_duplicates()
    ckey=ct[['dataset','seed','partition','sample_id','y_true']].drop_duplicates()
    assert len(qkey.merge(ckey,how='outer',indicator=True).query("_merge!='both'"))==0
    assert len(ckey[['dataset','seed','sample_id']].drop_duplicates())==len(ckey)
    z=q[q.partition=='test'].assign(accuracy=lambda x:classify(x.probability)==x.y_true,brier=lambda x:(x.probability-x.y_true)**2)
    m2=z.groupby(['run_id','noise','shots_per_circuit']).agg(accuracy=('accuracy','mean'),brier=('brier','mean'),mean_shots=('total_shots','mean')).reset_index()
    keys=['run_id','noise','shots_per_circuit']
    chk=m.merge(m2,on=keys,suffixes=('_original','_recomputed'),validate='one_to_one')
    assert len(chk)==len(m)==len(m2)==840
    for k in ('accuracy','brier','mean_shots'):
        assert np.allclose(chk[k+'_original'],chk[k+'_recomputed'],atol=1e-10,rtol=0)
    return ct,dict(rows=len(q),models=q.run_id.nunique(),metric_rows=len(chk),noise_checkpoint_pairs=q[['run_id','noise']].drop_duplicates().shape[0],unique_calibration_cases=int((ckey.partition=='calibration').sum()),unique_test_cases=int((ckey.partition=='test').sum()),status='PASS')

def matrices(g,qg,partition):
    c=g[g.partition==partition]
    p=c.pivot(index='sample_id',columns='run_id',values='probability')
    assert not p.isna().any().any()
    y=c.groupby('sample_id').y_true.first().reindex(p.index).to_numpy()
    x=qg[qg.partition==partition]
    qq={}
    for rid,h in x.groupby('run_id'):
        a=h.pivot(index='sample_id',columns=['noise','shots_per_circuit'],values='probability').reindex(p.index)
        a=a.reindex(columns=pd.MultiIndex.from_product([NOISE,SHOTS]))
        assert not a.isna().any().any()
        qq[rid]=a.to_numpy().reshape(len(p),4,3).transpose(1,0,2)
    return p,qq,y

def policy(pc,qs,circuits,spec):
    # Results indexed by hidden noise scenario and sample; policy never sees scenario identity.
    kind,rid,gate,abst,margin,early,cap=spec
    cprob=np.broadcast_to(pc,(4,len(pc)))
    cc=confidence(cprob); pred=classify(cprob).copy()
    covered=cc>=abst
    used=np.zeros(pred.shape,dtype=int)
    source=np.where(covered,'C','A')
    if kind=='C':
        return pred,covered,used,source
    q=qs[rid]; acquire=cc<gate
    pending=acquire.copy()
    qc=confidence(q)
    for k in range(cap+1):
        chosen=qc[:,:,k]>=cc+margin
        cp=np.where(chosen,q[:,:,k],cprob)
        # Prior stages cannot access later observations. At 128 shots, require
        # agreement with the earlier quantum decision before early stopping.
        stable=np.ones_like(pending) if k==0 else (classify(q[:,:,k])==classify(q[:,:,k-1]))
        if kind=='SEQ' and k<cap:
            finish=pending & chosen & stable & (qc[:,:,k]>=max(early,abst))
        elif k==cap:
            finish=pending
        else:
            continue
        pred[finish]=classify(cp)[finish]
        covered[finish]=(confidence(cp)>=abst)[finish]
        used[finish]=circuits[rid]*SHOTS[k]
        source[finish]=np.where(covered[finish],np.where(chosen[finish],'Q','C'),'A')
        pending &= ~finish
    assert not pending.any()
    assert (used[~acquire]==0).all()
    return pred,covered,used,source

def stats(result,y,price):
    p,c,s,source=result
    loss=np.where(c,p!=y[None,:],ALPHA)
    risk=loss.mean(axis=1)
    cost=price*s.mean(axis=1)/512
    return risk+cost,risk,c.mean(axis=1),s.mean(axis=1),((s>0).mean(axis=1)),(source=='Q').mean(axis=1)

def candidates(rids):
    classical=[('C','',.5,a,0,0,0) for a in THRESH]
    fixed=[('FIX',r,g,a,m,0,k) for r,g,a,m,k in itertools.product(rids,GATES,THRESH,MARGINS,range(3))]
    seq=[('SEQ',r,g,a,m,e,k) for r,g,a,m,e,k in itertools.product(rids,GATES,THRESH,MARGINS,EARLY,(1,2))]
    return classical,fixed,seq

def pick(scored,price,mode):
    # Tie break by mean objective, mean shots, then deterministic policy representation.
    def score(x):
        spec,risk,shots=x
        obj=risk+price*shots/512
        return (float(obj.max() if mode=='worst' else obj.mean()),float(obj.mean()),float(shots.mean()),spec)
    return min(scored,key=score)[0]

def main():
    ap=argparse.ArgumentParser()
    for k in ('noisy','noise-metrics','calibration','test','out'): ap.add_argument('--'+k,required=True)
    a=ap.parse_args(); start=time.perf_counter()
    q,c,t,m=map(pd.read_csv,(a.noisy,a.calibration,a.test,a.noise_metrics))
    ct,audit=verify(q,c,t,m)
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    (out/'audit.json').write_text(json.dumps(audit,indent=2))
    rows=[]; decisions=[]; selections=[]; partitions=[]
    for (ds,seed),g in ct.groupby(['dataset','seed']):
        h=q[(q.dataset==ds)&(q.seed==seed)]
        A,Q,y=matrices(g,h,'calibration'); B,T,z=matrices(g,h,'test')
        assert set(A.columns)==set(B.columns)
        sel,fit=split(A.index,y,int(seed))
        for id_,lab,is_sel in zip(A.index,y,sel):
            partitions.append((ds,seed,id_,int(lab),'model_selection' if is_sel else 'policy_fit'))
        ck=min(A.columns,key=lambda r:(np.mean((A[r].to_numpy()[sel]-y[sel])**2),r))
        rids=[]
        for family in ('VQC','QK_SVM'):
            options=sorted(h.loc[h.model==family,'run_id'].unique())
            # Worst-noise Brier at 128 cumulative shots, selection half only.
            rids.append(min(options,key=lambda r:(np.mean((Q[r][:,sel,1]-y[sel])**2,axis=1).max(),r)))
        circ=h.groupby('run_id').circuits.first().to_dict()
        calpc=A[ck].to_numpy()[fit]; calq={r:Q[r][:,fit,:] for r in rids}
        pc=B[ck].to_numpy()
        C,F,S=candidates(rids)
        def score_all(specs):
            ans=[]
            for s in specs:
                v=stats(policy(calpc,calq,circ,s),y[fit],0.)
                ans.append((s,v[1],v[3]))
            return ans
        sc,sf,ss=[score_all(x) for x in (C,F,S)]
        for price in PRICES:
            chosen={
                'classical_full':C[0],
                'classical_selective':pick(sc,price,'worst'),
                'fixed_hybrid':pick(sc+sf,price,'worst'),
                'adaptive_robust':pick(sc+sf+ss,price,'worst'),
                'adaptive_mean':pick(sc+sf+ss,price,'mean'),
                'adaptive_cost_blind':pick(sc+sf+ss,0.,'worst'),
            }
            # Pure quantum fixed shot baselines, VQC and kernel separate.
            for r in rids:
                family=h.loc[h.run_id==r,'model'].iloc[0]
                for k in range(3): chosen[f'{family}_{SHOTS[k]}']=('QONLY',r,1.000001,.5,0.,0,k)
            for name,spec in chosen.items():
                if spec[0]=='QONLY':
                    _,rid,_,_,_,_,k=spec
                    p=classify(T[rid][:,:,k]); cov=np.ones_like(p,bool); used=np.full(p.shape,circ[rid]*SHOTS[k]); src=np.full(p.shape,'Q')
                    result=(p,cov,used,src)
                else: result=policy(pc,T,circ,spec)
                selections.append(dict(dataset=ds,seed=int(seed),price=price,method=name, classical=ck,vqc=rids[0],kernel=rids[1],policy_kind=spec[0],quantum=spec[1],gate=spec[2],abstain_threshold=spec[3],margin=spec[4],early=spec[5],cap=SHOTS[spec[6]],n_selection=int(sel.sum()),n_policy=int(fit.sum())))
                obj,risk,cov,shots,rate,qrate=stats(result,z,price)
                p,covered,used,src=result
                for j,noise in enumerate(NOISE):
                    err=((p[j]!=z)&covered[j]).sum()
                    rows.append(dict(dataset=ds,seed=int(seed),price=price,method=name,noise=noise,n=len(z),objective=obj[j],risk=risk[j],coverage=cov[j],selective_error=err/max(1,covered[j].sum()) if covered[j].any() else np.nan,mean_shots=shots[j],acquired_rate=rate[j],quantum_prediction_rate=qrate[j]))
                    if name in ('classical_selective','fixed_hybrid','adaptive_robust','adaptive_mean','adaptive_cost_blind'):
                        for sid,truth,pr,co,sh,source in zip(B.index,z,p[j],covered[j],used[j],src[j]):
                            decisions.append((ds,seed,price,name,noise,sid,int(truth),int(pr),bool(co),int(sh),source))
        print(ds,seed,'completed',flush=True)
    r=pd.DataFrame(rows); r.to_csv(out/'metrics.csv',index=False)
    pd.DataFrame(selections).to_csv(out/'selected_policies.csv',index=False)
    pd.DataFrame(partitions,columns=['dataset','seed','sample_id','y_true','role']).to_csv(out/'calibration_split.csv',index=False)
    pd.DataFrame(decisions,columns=['dataset','seed','price','method','noise','sample_id','y_true','prediction','covered','total_shots','source']).to_csv(out/'decisions.csv.gz',index=False,compression='gzip')
    # Average over the 25 dataset/seed groups, not treating predictions as independent.
    # Max taken per group across four scenarios (a group-wise stress statistic).
    cols=['objective','risk','coverage','mean_shots','acquired_rate','quantum_prediction_rate']
    avg=r.groupby(['price','method','dataset','seed'])[cols].mean()
    worst=r.groupby(['price','method','dataset','seed']).objective.max().rename('worst_objective')
    ag=avg.join(worst).groupby(['price','method']).mean().reset_index()
    ag.to_csv(out/'aggregate.csv',index=False)
    byds=avg.join(worst).groupby(['price','method','dataset']).mean().reset_index(); byds.to_csv(out/'by_dataset.csv',index=False)
    # paired test differences, descriptive only; repeated splits overlap.
    tab=worst.unstack('method')
    comp=[]
    for price in PRICES:
        v=tab.loc[price]
        for method in ('classical_selective','fixed_hybrid','adaptive_mean','adaptive_cost_blind'):
            d=v.adaptive_robust-v[method]
            comp.append(dict(price=price,comparator=method,mean_difference=float(d.mean()),wins=int((d<-1e-10).sum()),ties=int((abs(d)<=1e-10).sum()),losses=int((d>1e-10).sum())))
    pd.DataFrame(comp).to_csv(out/'paired_worst.csv',index=False)
    summary=dict(audit=audit,alpha=ALPHA,prices=PRICES,groups=int(r[['dataset','seed']].drop_duplicates().shape[0]),evaluations=len(r),decision_rows=len(decisions),input_sha256={k:sha(getattr(a,k)) for k in ('noisy','noise_metrics','calibration','test')},numpy=np.__version__,pandas=pd.__version__,seconds=time.perf_counter()-start)
    assert summary['groups']==25 and len(r)==25*3*12*4
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(ag[ag.price==.02].to_string(index=False)); print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
