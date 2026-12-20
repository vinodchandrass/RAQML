"""Exact deterministic minimax benchmark, finite fixed-model uncertainty, horizon <=2."""
import numpy as np
import csv,json,time
from pathlib import Path
from raq_e01 import noise, axes, I

def trees(n, fixed=False):
    if n==0:return [0,1,2]
    sub=trees(n-1,fixed)
    return ([] if fixed else [0,1,2])+[(a,l,r) for a in range(3) for l in sub for r in sub]

def evaluate(tree, P, prior, alpha, costs):
    # Return model-wise expected loss and cost conditional on class.
    def rec(t):
        if isinstance(t,int):
            loss=np.broadcast_to([0,1] if t==0 else [1,0] if t==1 else [alpha,alpha],(len(prior),2)).copy()
            return loss,np.zeros_like(loss)
        a,l,r=t; u=P[:,a,:]; ll,lc=rec(l); rl,rc=rec(r)
        return u*ll+(1-u)*rl, costs[a]+u*lc+(1-u)*rc
    l,c=rec(tree); w=np.stack([1-prior,prior],axis=1)
    return (l*w).sum(1),(c*w).sum(1)

def solve(P,p,alpha,costs,m):
    ts=trees(m); vals=[evaluate(t,P,p,alpha,costs) for t in ts]
    L=np.array([v[0] for v in vals]); C=np.array([v[1] for v in vals]); J=L+C
    worst=J.max(1); idx=int(worst.argmin()); stop=float(worst[:3].min()); nominal=int(J[:,len(p)//2].argmin())
    myopic=float(worst[:len(trees(1))].min()) if m==1 else min(max(sum(evaluate(t,P,p,alpha,costs))) for t in trees(1))
    fixed=min(float(max(sum(evaluate(t,P,p,alpha,costs)))) for t in trees(m,True))
    r=np.minimum(np.minimum(p,1-p),alpha); d=np.max(abs(P[:,:,0]-P[:,:,1]),axis=1)
    U=r*(1-(1-d)**m); k=np.min([.5,alpha])*np.max(abs(P[:,:,0]-P[:,:,1])/costs,axis=1)
    # Every continuation costs at least min(costs); model-wise lower bound.
    lb=np.maximum(r-U+min(costs),r+np.minimum(0,1-k)*m*max(costs))
    # second bound uses C <= m*max(costs) when coefficient negative.
    cert=bool(max(lb)>=stop-1e-12)
    benefit=r[None,:]-L
    valid=bool(np.all(benefit<=U+1e-10) and np.all(benefit<=k*C+1e-10) and (not cert or abs(worst[idx]-stop)<1e-10))
    return dict(optimal=float(worst[idx]),stop=stop,nominal=float(worst[nominal]),one_step=myopic,fixed=fixed,certified=cert,valid=valid,trees=len(ts),robust_stop_gap=float(stop-max(r)),max_bound_slack=float(np.max(U-(r-L.min(0)))))

def main():
    rng=np.random.default_rng(20261217); rows=[]; start=time.perf_counter()
    def state():
        v=rng.normal(size=3);v=v/np.linalg.norm(v)*rng.uniform(0,1)
        return (I+sum(x*a for x,a in zip(v,axes)))/2
    for kind in ['depolarizing','amplitude','phase_flip']:
        for i in range(20):
            s=[state(),state()]; q=np.sort(rng.uniform(0,.9,3)); p=np.clip(rng.uniform(.15,.85)+rng.uniform(-.2,.2,3),.01,.99)
            P=np.array([[[np.clip(np.trace((I+a)@noise(r,z,kind)/2).real,0,1) for r in s] for a in axes] for z in q]); costs=rng.uniform(.01,.15,3); alpha=float(rng.uniform(.15,.8)); m=2
            row=solve(P,p,alpha,costs,m);row.update(channel=kind,case=i,priors=json.dumps(p.tolist()),noise=json.dumps(q.tolist()),costs=json.dumps(costs.tolist()),alpha=alpha);rows.append(row)
    # No information, conflicting priors: oracle stopping gap is positive.
    ex=solve(np.full((3,3,2),.5),np.array([.1,.5,.9]),.8,np.array([.02,.03,.04]),2)
    # deterministic continuation can randomize terminal action through uninformative outcomes.
    assert ex['robust_stop_gap']>0 and ex['optimal']<ex['stop'] and ex['valid']
    out=Path(__file__).resolve().parent/'rq_e01_robust_results';out.mkdir(exist_ok=True)
    with (out/'cases.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=dict(cases=len(rows),violations=sum(not r['valid'] for r in rows),certified_stops=sum(r['certified'] for r in rows),robust_better_than_nominal=sum(r['optimal']<r['nominal']-1e-10 for r in rows),robust_better_than_one_step=sum(r['optimal']<r['one_step']-1e-10 for r in rows),robust_better_than_fixed=sum(r['optimal']<r['fixed']-1e-10 for r in rows),counterexample=ex,elapsed_seconds=time.perf_counter()-start)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,default=lambda x:x.item()));print(json.dumps(summary,indent=2,default=lambda x:x.item()));assert summary['violations']==0
if __name__=='__main__':main()
