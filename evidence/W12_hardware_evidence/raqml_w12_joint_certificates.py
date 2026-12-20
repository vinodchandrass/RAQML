"""Secondary analysis of archived H2 counts and frozen tree mixtures; no QPU calls."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import beta

HASH = {
    'counts.json': '6624c89a5a10330f469df59c82f0aa2ce75f7880defe93a0646bc2d62efc7476',
    'counts(1).json': 'ab24bfb99a49ca961a017f49e936de8db8ca357026941cb76b5e9881b17b6bd3',
    'policies.json': 'c8771b27831b1fe6b6278c61f52a5678e3f8e532a0ffd8749e41c711cce3a842',
    'manifest(1).json': '855ce390b90de70cf590cd476d02ae9b53ad196354a50525f2e2946132ae9cba',
    'raqml_finite_shot.csv': '0b6227e1dcc3c1ca31be6dfea3fa5b64ea201c7f19d5399397cf79cbc98c6d06',
    'raqml_hardware_replay.csv': 'b4f293479b7e10529fb13e12d927e2c2fa487a30ef1ebb3b3a7d5c311b53637b',
}
ALPHA, DELTA = .35, .05
RISK_TARGET = .5  # risk of the already frozen randomised stopping baseline
TOL = 1e-9  # numerical comparison only; strict improvements require separation
METRICS = ('coverage', 'accepted_error', 'cost', 'terminal_loss', 'objective', 'signed_error_half')
KEY = ['instance','regime','target','policy','scenario','prior']
SCENARIOS = ['reference','held_dep','held_amp','held_phase']

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def load(root, name):
    path = root/name
    assert sha(path) == HASH[name], f'hash mismatch: {name}'
    return json.loads(path.read_bytes()) if name.endswith('.json') else pd.read_csv(path)

def tree(t, y, cost, q):
    """Endpoint recursion, including signed terminal functional.
    q[j,y,:] = (point, lower, upper).  Output row order: point, lower, upper.
    Independent endpoint choices at repeated nodes relax shared parameters.
    """
    if isinstance(t, int):
        assert t in (0,1,2)
        g = float(t != 2)
        error = float(t != 2 and t != y)
        loss = error + ALPHA*(1-g)
        v = np.array([g,error,0.,loss,loss,error-RISK_TARGET*g])
        return np.tile(v,(3,1))
    j, a, b = t
    assert j in (0,1,2)
    z, l, u = q[j,y]
    A, B = tree(a,y,cost,q), tree(b,y,cost,q)
    out = np.stack((z*A[0]+(1-z)*B[0],
                    np.minimum(l*A[1]+(1-l)*B[1],u*A[1]+(1-u)*B[1]),
                    np.maximum(l*A[2]+(1-l)*B[2],u*A[2]+(1-u)*B[2])))
    out[:,[2,4]] += cost[j]
    return out

def evaluate(policy, prior, q):
    cost = np.array([[.01,.01,.01],[.01,.025,.05],[.05,.025,.01]][policy['regime']],float)
    weights = np.array([w for _,w in policy['trees']],float)
    assert np.all(weights >= 0) and abs(weights.sum()-1) < 1e-12
    weights /= weights.sum()
    return sum(w*((1-prior)*tree(t,0,cost,q)+prior*tree(t,1,cost,q))
               for (t,_),w in zip(policy['trees'],weights))

def self_tests():
    q=np.zeros((3,2,3));q[:]=(.5,.25,.75)
    c=np.array([.02,.03,.04])
    a=tree(2,0,c,q)
    assert np.allclose(a[:,4],ALPHA) and np.all(a[:,0]==0)
    a=tree([0,0,2],1,c,q)
    assert np.allclose(a[:,0],[.5,.25,.75])
    assert np.allclose(a[:,4],.02+ALPHA+(1-ALPHA)*np.array([.5,.25,.75]))
    assert np.allclose(a[:,5],[.25,.125,.375])
    # Repeated same setting: exact probability uses q twice; rectangle must contain it.
    t=[0,[0,0,1],2]
    b=tree(t,0,c,q)
    for z in np.linspace(.25,.75,101):
        qq=q.copy(); qq[:]=z
        v=tree(t,0,c,qq)[0]
        assert np.all(v>=b[1]-TOL) and np.all(v<=b[2]+TOL)
    return 3

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--sources',type=Path,required=True)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    arg=p.parse_args(); arg.out.mkdir(parents=True,exist_ok=True)
    h2=load(arg.archive,'counts.json');h1=load(arg.archive,'counts(1).json')
    policies=load(arg.sources,'policies.json');manifest=load(arg.sources,'manifest(1).json')
    oldcov=load(arg.archive,'raqml_finite_shot.csv')
    oldpoint=load(arg.archive,'raqml_hardware_replay.csv')
    assert len(h1)==len(h2)==len(manifest)==96 and len(policies)==180
    clean=lambda r:{k:v for k,v in r.items() if k not in ('counts','p0')}
    assert [clean(r) for r in h1]==[clean(r) for r in h2]==manifest
    D={}
    interval_rows=[]
    qtail=DELTA/(2*len(h2))
    for r in h2:
        k=r['counts'].get('0',0); n=sum(r['counts'].values())
        assert n==1024 and r['p0']==k/n
        key=(r['instance'],r['scenario'],r['basis'],r['label'])
        assert key not in D
        D[key]=(k/n,0. if k==0 else beta.ppf(qtail,k,n-k+1),
                     1. if k==n else beta.ppf(1-qtail,k+1,n-k))
        interval_rows.append(dict(name=r['name'],zero_counts=k,shots=n,point=D[key][0],lower=D[key][1],upper=D[key][2]))
    pd.DataFrame(interval_rows).to_csv(arg.out/'W12_H2_intervals.csv',index=False)
    rows=[]; tests=self_tests()
    for pol in policies:
        i,reg,target,name=(pol[k] for k in ('instance','regime','target','policy'))
        if 'cost' in pol: assert np.allclose(pol['cost'], [[.01,.01,.01],[.01,.025,.05],[.05,.025,.01]][reg])
        for s in SCENARIOS:
            q=np.array([[D[i,s,j,y] for y in (0,1)] for j in range(3)])
            for prior in (.2,.4,.6,.8):
                val=evaluate(pol,prior,q)
                assert np.all(val[0]>=val[1]-TOL) and np.all(val[0]<=val[2]+TOL)
                r=dict(instance=i,regime=reg,target=target,policy=name,scenario=s,prior=prior)
                for j,metric in enumerate(METRICS):
                    for k,suffix in enumerate(('', '_lower','_upper')):
                        r[metric+suffix]=float(val[k,j])
                G,E=r['coverage'],r['accepted_error']
                assert G>0 and abs(E-r['objective']+r['cost']+ALPHA*(1-G))<TOL
                r['selective_error']=E/G
                r['selective_error_lower']=max(0,r['accepted_error_lower']/r['coverage_upper']) if r['coverage_upper']>0 else np.nan
                r['selective_error_upper']=min(1,r['accepted_error_upper']/r['coverage_lower']) if r['coverage_lower']>0 else np.nan
                r['coverage_certified']=r['coverage_lower']>=target-TOL
                r['coverage_violated']=r['coverage_upper']<target-TOL
                r['risk_half_certified']=r['coverage_lower']>TOL and r['signed_error_half_upper']<=TOL
                r['risk_strictly_below_half']=r['coverage_lower']>TOL and r['signed_error_half_upper']<-TOL
                r['joint_risk_coverage']=r['coverage_certified'] and r['risk_half_certified']
                r['joint_strict_risk_coverage']=r['coverage_certified'] and r['risk_strictly_below_half']
                # Exact objective of same-coverage randomised stopping comparator.
                b=ALPHA*(1-target)+.5*target
                r['stop_objective']=b
                r['objective_improved']=r['objective_upper']<b-TOL
                r['objective_worse']=r['objective_lower']>b+TOL
                r['joint_coverage_utility']=r['coverage_certified'] and r['objective_improved']
                r['joint_all_strict']=r['joint_strict_risk_coverage'] and r['objective_improved']
                if name=='robust_stop':
                    assert np.allclose(val[:,4],b) and np.allclose(val[:,0],target)
                    assert np.allclose(val[:,5],0)
                rows.append(r)
    df=pd.DataFrame(rows)
    assert len(df)==2880 and not df.duplicated(KEY).any()
    assert not oldcov.duplicated(KEY).any() and not oldpoint.duplicated(KEY).any()
    assert len(oldcov)==len(oldpoint)==2880
    a=df.merge(oldcov,on=KEY,suffixes=('','_old'),validate='one_to_one')
    b=df.merge(oldpoint,on=KEY,suffixes=('','_old'),validate='one_to_one')
    assert len(a)==len(b)==2880
    diffs={x:float(np.max(abs(a[x]-a[y]))) for x,y in [('coverage','coverage_old'),('coverage_lower','lower'),('coverage_upper','upper')]}
    diffs.update({x:float(np.max(abs(b[x]-b[x+'_old']))) for x in ('objective','cost')})
    assert max(diffs.values())<1e-10
    assert (a.coverage_certified==a.certified).all()
    assert ((a.coverage>=a.target-TOL)==a.observed).all()
    assert (df.coverage_certified.sum()==2026)
    cols=['coverage_certified','coverage_violated','risk_half_certified','risk_strictly_below_half','joint_risk_coverage','joint_strict_risk_coverage','objective_improved','objective_worse','joint_coverage_utility','joint_all_strict']
    means=['selective_error','selective_error_upper','coverage','objective','cost']
    summary=df.groupby(['policy','target']).agg(**{'n':('policy','size')},**{c:(c,'sum') for c in cols},**{f'mean_{c}':(c,'mean') for c in means}).reset_index()
    per_instance=df.groupby(['instance','policy','target']).agg(**{'n':('policy','size')},**{c:(c,'sum') for c in cols}).reset_index()
    df.to_csv(arg.out/'W12_H2_joint_certificates.csv',index=False)
    summary.to_csv(arg.out/'W12_H2_summary.csv',index=False)
    per_instance.to_csv(arg.out/'W12_H2_by_instance.csv',index=False)
    status={'status':'PASS','settings':96,'shots_H2':98304,'frozen_mixtures':180,'rows':len(df),'self_tests':tests,'max_reconciliation_differences':diffs,'coverage_status_agreement':True,'alpha':ALPHA,'family_error':DELTA,'risk_threshold':RISK_TARGET,'numerical_tolerance':TOL,'hashes':HASH,'counts':{c:int(df[c].sum()) for c in cols},'coverage_inconclusive':int((~df.coverage_certified & ~df.coverage_violated).sum()),'coverage_point_shortfall':int((df.coverage<df.target-TOL).sum()),'ratio_upper_undefined_when_coverage_lower_zero':int(df.selective_error_upper.isna().sum()),'no_new_hardware_or_model_fitting':True}
    (arg.out/'W12_H2_validation.json').write_text(json.dumps(status,indent=2)+'\n')
    print(summary[['policy','target','n','coverage_certified','joint_strict_risk_coverage','objective_improved','joint_coverage_utility','joint_all_strict','objective_worse']].to_string(index=False))
    print(json.dumps(status,indent=2))

if __name__=='__main__': main()
