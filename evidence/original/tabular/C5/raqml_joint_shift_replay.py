"""RAQML RQ04-C5: frozen-policy covariate reweighting x hardware-noise stress.
Requires companion raqml_sequential_replay.py; no quantum circuit execution.
See README for input files and limitations.
"""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from raqml_sequential_replay import NOISE, SHOTS, ALPHA, verify, matrices, policy, classify

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def rank_in_reference(reference, values):
    """Mid empirical CDF with reference fixed from model-selection calibration IDs."""
    ref=np.sort(np.asarray(reference))
    assert len(ref)>0
    return (np.searchsorted(ref,values,'left')+np.searchsorted(ref,values,'right'))/(2*len(ref))

def weights(pcal,ptest):
    """Bounded density-ratio stress; no test labels or quantum outcomes used."""
    unc=lambda p:1-2*np.abs(p-.5)
    u=rank_in_reference(unc(pcal),unc(ptest))
    v=rank_in_reference(pcal,ptest)
    yield 'nominal',1,np.ones(len(ptest))
    for k in (2,5):
        for name,g in [('uncertainty_up',u),('certainty_up',1-u),('positive_score_up',v),('negative_score_up',1-v)]:
            raw=1+(k-1)*g
            w=raw/raw.mean()
            assert np.all(w>=1/k-1e-12) and np.all(w<=k+1e-12)
            assert np.isclose(w.mean(),1)
            yield f'{name}_K{k}',k,w

def score(result,labels,price,w):
    pred,cover,shots,source=result
    loss=np.where(cover,pred!=labels[None,:],ALPHA)
    error=((pred!=labels[None,:])&cover)
    ww=w/w.sum()
    calc=lambda a:np.sum(a*ww[None,:],axis=1)
    cov=calc(cover); risk=calc(loss); cost=price*calc(shots)/512
    se=np.divide(calc(error),cov,out=np.full_like(cov,np.nan),where=cov>0)
    return dict(objective=risk+cost,risk=risk,coverage=cov,selective_error=se,
                mean_shots=calc(shots),acquired_rate=calc(shots>0),quantum_prediction_rate=calc(source=='Q'))

def main():
    p=argparse.ArgumentParser()
    for k in ('noisy','noise-metrics','calibration','test','replay','out'):
        p.add_argument('--'+k,required=True)
    a=p.parse_args(); start=time.perf_counter()
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    root=Path(a.replay)
    q,c,t,m=map(pd.read_csv,(a.noisy,a.calibration,a.test,a.noise_metrics))
    ct,audit=verify(q,c,t,m)
    prior=json.loads((root/'summary.json').read_text())
    for k in ('noisy','noise_metrics','calibration','test'):
        assert sha(getattr(a,k))==prior['input_sha256'][k], f'Input hash mismatch: {k}'
    selected=pd.read_csv(root/'selected_policies.csv',keep_default_na=False)
    cal_split=pd.read_csv(root/'calibration_split.csv')
    old_metrics=pd.read_csv(root/'metrics.csv')
    old_decisions=pd.read_csv(root/'decisions.csv.gz')
    output=[]; weightrows=[]; checked=0
    for (ds,seed),g in ct.groupby(['dataset','seed']):
        h=q[(q.dataset==ds)&(q.seed==seed)]
        A,Q,y=matrices(g,h,'calibration'); B,T,z=matrices(g,h,'test')
        specs=selected[(selected.dataset==ds)&(selected.seed==seed)]
        assert len(specs)==36 and specs.classical.nunique()==1
        ck=specs.classical.iloc[0]; pc=B[ck].to_numpy()
        selectids=cal_split[(cal_split.dataset==ds)&(cal_split.seed==seed)&(cal_split.role=='model_selection')].sample_id
        assert set(selectids).issubset(A.index) and set(selectids).isdisjoint(B.index)
        pcal=A.loc[selectids,ck].to_numpy()
        ww=list(weights(pcal,pc))
        circ=h.groupby('run_id').circuits.first().to_dict()
        for shift,k,w in ww:
            for sid,prob,wt in zip(B.index,pc,w):
                weightrows.append((ds,seed,sid,prob,shift,k,wt))
        old=old_decisions[(old_decisions.dataset==ds)&(old_decisions.seed==seed)]
        for arow in specs.itertuples(index=False):
            spec=(arow.policy_kind,arow.quantum,arow.gate,arow.abstain_threshold,arow.margin,arow.early,SHOTS.index(arow.cap))
            if spec[0]=='QONLY':
                rid=spec[1]; k=spec[6]; pred=classify(T[rid][:,:,k])
                result=(pred,np.ones_like(pred,bool),np.full(pred.shape,circ[rid]*SHOTS[k]),np.full(pred.shape,'Q'))
            else:
                result=policy(pc,T,circ,spec)
            # Cross-check every available stored decision rather than trusting reconstruction.
            check=old[(old.price==arow.price)&(old.method==arow.method)]
            if len(check):
                for j,noise in enumerate(NOISE):
                    cc=check[check.noise==noise].set_index('sample_id').reindex(B.index)
                    assert not cc.isna().any().any()
                    for idx,key in enumerate(('prediction','covered','total_shots','source')):
                        assert np.array_equal(result[idx][j],cc[key].to_numpy()),(ds,seed,arow.method,noise,key)
                    assert np.array_equal(z,cc.y_true.to_numpy())
                    checked+=len(cc)
            for shift,k,w in ww:
                stats=score(result,z,arow.price,w)
                ess=float(w.sum()**2/np.square(w).sum())
                tv=float(np.abs(w-1).mean()/2)
                for j,noise in enumerate(NOISE):
                    output.append(dict(dataset=ds,seed=int(seed),price=arow.price,method=arow.method,noise=noise,shift=shift,K=k,n=len(z),ess=ess,tv=tv,ratio_min=float(w.min()),ratio_max=float(w.max()),**{key:val[j] for key,val in stats.items()}))
    r=pd.DataFrame(output)
    keys=['dataset','seed','price','method','noise']; cols=['objective','risk','coverage','selective_error','mean_shots','acquired_rate','quantum_prediction_rate']
    nom=r[r['shift']=='nominal'].merge(old_metrics,on=keys,suffixes=('_new','_old'),validate='one_to_one')
    assert len(nom)==len(old_metrics)==3600 and checked==196800
    for x in cols:
        assert np.allclose(nom[x+'_new'],nom[x+'_old'],atol=1e-10,rtol=0,equal_nan=True),x
    assert len(r)==32400 and not r.duplicated(keys+['shift']).any()
    # Paired shifts and noise scenarios; all results reuse the same examples.
    keys0=['dataset','seed','price','method']
    base=r[r['shift']=='nominal'][keys+['objective']].rename(columns={'objective':'obj_no_shift'})
    ideal=r[r.noise=='ideal'][keys0+['shift','objective']].rename(columns={'objective':'obj_ideal'})
    orig=r[(r.noise=='ideal')&(r['shift']=='nominal')][keys0+['objective']].rename(columns={'objective':'obj_origin'})
    inter=r.merge(base,on=keys,validate='many_to_one').merge(ideal,on=keys0+['shift'],validate='many_to_one').merge(orig,on=keys0,validate='many_to_one')
    inter['interaction']=inter.objective-inter.obj_no_shift-inter.obj_ideal+inter.obj_origin
    assert np.allclose(inter.loc[(inter['shift']=='nominal')|(inter.noise=='ideal'),'interaction'],0)
    assert np.allclose(inter.loc[inter.method.str.startswith('classical'),'interaction'],0)
    # Algebraic consistency checks under bounded covariate reweighting; not a new theorem.
    assert (inter.objective<=inter.K*inter.obj_no_shift+1e-9).all()
    assert (inter.objective>=inter.obj_no_shift/inter.K-1e-9).all()
    r.to_csv(out/'shift_metrics.csv.gz',index=False,compression='gzip')
    pd.DataFrame(weightrows,columns=['dataset','seed','sample_id','classical_probability','shift','K','density_ratio']).to_csv(out/'shift_weights.csv.gz',index=False,compression='gzip')
    group=r.groupby(keys0+['shift']).agg(**{key:(key,'mean') for key in cols},worst_noise_objective=('objective','max'),ess=('ess','first'),tv=('tv','first')).reset_index()
    group.to_csv(out/'group_shift_metrics.csv',index=False)
    ag=group.groupby(['price','method','shift'])[[*cols,'worst_noise_objective','ess','tv']].mean().reset_index()
    ag.to_csv(out/'aggregate_by_shift.csv',index=False)
    # Average of group-specific worst case among all four noise and nine shifts.
    worst=r.groupby(keys0).objective.max().rename('worst_joint_objective')
    worstK5=r[r.K==5].groupby(keys0).objective.max().rename('worst_K5_objective')
    worstNom=r[r.K==1].groupby(keys0).objective.max().rename('worst_nominal_objective')
    worst=worst.to_frame().join(worstK5).join(worstNom)
    worst['joint_degradation']=worst.worst_joint_objective-worst.worst_nominal_objective
    worst.reset_index().to_csv(out/'group_joint_worst.csv',index=False)
    wa=worst.groupby(['price','method']).mean().reset_index()
    wa.to_csv(out/'aggregate_joint_worst.csv',index=False)
    paired=[]
    z=worst.worst_joint_objective.unstack('method')
    for price in sorted(r.price.unique()):
        z1=z.xs(price,level='price')
        for comparator in ['classical_full','classical_selective','fixed_hybrid','adaptive_mean','adaptive_cost_blind']:
            d=z1.adaptive_robust-z1[comparator]
            paired.append(dict(price=price,comparator=comparator,mean_difference=d.mean(),wins=(d<-1e-10).sum(),ties=(np.abs(d)<=1e-10).sum(),losses=(d>1e-10).sum()))
    pd.DataFrame(paired).to_csv(out/'paired_joint_worst.csv',index=False)
    z=inter[(inter['shift']!='nominal')&(inter.noise!='ideal')].copy()
    z['abs_interaction']=z.interaction.abs()
    z.groupby(['price','method']).agg(mean_signed=('interaction','mean'),mean_absolute=('abs_interaction','mean'),max_absolute=('abs_interaction','max'),nonzero=('abs_interaction',lambda x:(x>1e-10).sum()),count=('interaction','size')).reset_index().to_csv(out/'noise_shift_interactions.csv',index=False)
    z[keys+['shift','interaction','abs_interaction']].to_csv(out/'interaction_details.csv.gz',index=False,compression='gzip')
    s=dict(status='PASS',groups=25,shift_scenarios=9,noise_scenarios=4,prices=3,methods=12,evaluations=len(r),nominal_metrics_reconciled=len(nom),prior_decisions_reconciled=checked,distinct_group_test_cases=3280,weight_rows=len(weightrows),min_effective_sample_fraction=float((r.ess/r.n).min()),max_empirical_tv=float(r.tv.max()),source_hashes={**prior['input_sha256'],**{k:sha(root/k) for k in ('summary.json','selected_policies.csv','calibration_split.csv','metrics.csv','decisions.csv.gz')}},seconds=time.perf_counter()-start,numpy=np.__version__,pandas=pd.__version__)
    (out/'summary.json').write_text(json.dumps(s,indent=2))
    print(wa[wa.price==.02].to_string(index=False))
    print(json.dumps(s,indent=2))
if __name__=='__main__':main()
