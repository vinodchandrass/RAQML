"""C8: certified coverage over predeclared Bloch/prior neighborhoods.
Uses C7 module unchanged. No test data used for optimization.
"""
import argparse,csv,json,itertools,hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
import raqml_c7 as c7

# Neighborhood: class prior displacement <= .10, each class Bloch
# trace distance <= .15. Fixed design choice, not fitted to test data.
DP=.10; DS=.15

def coverage_depth(t):
    if isinstance(t,int): return (t!=2,0)
    a,d=coverage_depth(t[1]); b,e=coverage_depth(t[2])
    if a is not None and a==b: return a,0
    return None,1+max(d,e)

def solve(J,C,g):
    k,n=J.shape
    z=linprog(np.r_[np.zeros(n),1.],A_ub=np.vstack([np.c_[J,-np.ones(k)],np.c_[-C,np.zeros(k)]]),b_ub=np.r_[np.zeros(k),np.full(k,-g)],A_eq=np.r_[np.ones(n),0.][None,:],b_eq=[1.],bounds=[(0,None)]*(n+1),method='highs')
    if not z.success: raise RuntimeError(z.message)
    w=np.maximum(z.x[:-1],0); w/=w.sum(); assert min(C@w)>=g-1e-7
    return w

def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',required=True); p.add_argument('--instances',type=int,default=12); a=p.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=False)
    ts=c7.trees(2); dep=np.array([coverage_depth(t)[1] for t in ts]); const=dep==0
    # Coverage is an indicator. Coupling bounds for at most d informative
    # measurements: TV <= dp + d*ds, capped at one. Constant coverage exact.
    global_margin=np.full(len(ts),min(1,DP+2*DS)); global_margin[const]=0
    specific_margin=np.where(const,0,np.minimum(1,DP+dep*DS))
    rng=np.random.default_rng(20261220); rows=[]; frozen=[]; checks=violations=0
    for i in range(a.instances):
        r=rng.normal(size=(2,3)); r/=np.linalg.norm(r,axis=1)[:,None]
        train=[c7.environment(r,c,q,p) for c,q,p in itertools.product(c7.CHANNELS,[.05,.25,.45],[.35,.5,.65])]
        test=[(c,q,p,m,c7.environment(r,c,q,p,m)) for c,q,p,m in itertools.product(c7.CHANNELS,[.15,.35,.55],[.2,.4,.6,.8],[False,True])]
        for regime,cost in enumerate(map(np.array,[[.01,.01,.01],[.01,.025,.05],[.05,.025,.01]])):
            J,C=c7.matrices(ts,train,cost); JT,CT=c7.matrices(ts,[x[-1] for x in test],cost)
            for g in [.5,.7,.9]:
                for name,margin in [('baseline',np.zeros(len(ts))),('global',global_margin),('policy_specific',specific_margin)]:
                    w=solve(J,np.maximum(0,C-margin),g); tr=C@w; lower=np.maximum(0,C-margin)@w
                    frozen.append(dict(instance=i,regime=regime,target=g,policy=name,training_objective=float(max(J@w)),training_coverage=float(min(tr)),neighborhood_lower=float(min(lower)),trees=[(ts[j],float(w[j])) for j in np.flatnonzero(w)]))
                    for j,(c,q,p,m,e) in enumerate(test):
                        delta=np.array([np.linalg.norm(e[0]-t[0],axis=1)/2 for t in train]); dp=np.array([abs(e[2][1]-t[2][1]) for t in train]); inside=(dp<=DP+1e-12)&(delta.max(axis=1)<=DS+1e-12)
                        # Post-hoc evaluation certificate using known simulator parameters,
                        # not an operational estimate. Valid for every frozen mixture.
                        b=np.minimum(1,dp[:,None]+delta.max(axis=1)[:,None]*dep[None,:]); b[:,const]=0
                        cov=float(CT[j]@w); cert=float(np.max(np.maximum(0,C-b)@w)); glob=np.minimum(1,dp+2*delta.max(axis=1)); bg=np.broadcast_to(glob[:,None],C.shape).copy(); bg[:,const]=0; cg=float(np.max(np.maximum(0,C-bg)@w))
                        checks+=3; violations+=int(cert>cov+1e-8)+int(cg>cert+1e-8)+int(name!='baseline' and inside.any() and cov<g-1e-8)
                        expense=sum(w[k]*c7.evaluate(ts[k],e,cost)[2] for k in np.flatnonzero(w))
                        rows.append(dict(instance=i,regime=regime,target=g,policy=name,channel=c,strength=q,prior=p,composition=m,objective=float(JT[j]@w),coverage=cov,cost=float(expense),inside=bool(inside.any()),global_lower=cg,policy_lower=cert,certified=cert>=g-1e-8,shortfall=max(0,g-cov)))
        print('Completed instance',i+1,flush=True)
    with (out/'evaluations.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    (out/'frozen_policies.json').write_text(json.dumps(frozen,indent=2))
    agg={}
    for g in [.5,.7,.9]:
        agg[str(g)]={}
        for name in ['baseline','global','policy_specific']:
            z=[x for x in rows if x['target']==g and x['policy']==name]; ins=[x for x in z if x['inside']]; groups=[[x for x in z if x['instance']==i and x['regime']==j] for i in range(a.instances) for j in range(3)]
            agg[str(g)][name]=dict(mean_objective=float(np.mean([x['objective'] for x in z])),mean_worst_objective=float(np.mean([max(x['objective'] for x in v) for v in groups])),mean_coverage=float(np.mean([x['coverage'] for x in z])),coverage_violation_rate=float(np.mean([x['shortfall']>1e-8 for x in z])),mean_cost=float(np.mean([x['cost'] for x in z])),inside_fraction=len(ins)/len(z),inside_violation_rate=float(np.mean([x['shortfall']>1e-8 for x in ins])) if ins else None,certified_fraction=float(np.mean([x['certified'] for x in z])),mean_global_lower=float(np.mean([x['global_lower'] for x in z])),mean_policy_lower=float(np.mean([x['policy_lower'] for x in z])))
    s=dict(status='PASS' if not violations else 'FAIL',instances=a.instances,evaluations=len(rows),checks=checks,violations=violations,prior_radius=DP,trace_radius=DS,aggregate=agg,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),c7_sha256=hashlib.sha256(Path(c7.__file__).read_bytes()).hexdigest()); (out/'summary.json').write_text(json.dumps(s,indent=2)); print(json.dumps(s,indent=2)); assert not violations
if __name__=='__main__': main()
