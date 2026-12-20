"""Matched randomized minimax benchmark. Requires numpy and scipy."""
import csv,json,time
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from raq_e01 import noise,axes,I
from raq_e01_robust import trees,evaluate

def lp(L,C,eps):
    n,k=L.shape; J=L+C
    A=np.vstack([np.column_stack([J.T,-np.ones(k)]),np.column_stack([L.T,np.zeros(k)])])
    res=linprog(np.r_[np.zeros(n),1.],A_ub=A,b_ub=np.r_[np.zeros(k),np.full(k,eps)],A_eq=np.r_[np.ones(n),0.][None,:],b_eq=[1],bounds=[(0,None)]*(n+1),method='highs')
    if res.status==2:return None
    if not res.success:raise RuntimeError(res.message)
    w=res.x[:-1]; assert abs(w.sum()-1)<1e-7 and np.max(w@L)<=eps+1e-7 and np.max(w@J)<=res.fun+1e-7
    return float(res.fun)

def solve(P,p,alpha,costs,eps):
    ts=trees(2); vals=[evaluate(t,P,p,alpha,costs) for t in ts]; L=np.array([v[0] for v in vals]); C=np.array([v[1] for v in vals]); J=L+C
    t=time.perf_counter(); full=lp(L,C,eps); full_time=time.perf_counter()-t
    stop=lp(L[:3],C[:3],eps)
    # A tree dominated in both model-wise risk and objective by a stopping action can be replaced in any mixture.
    t=time.perf_counter(); keep=np.ones(len(ts),bool)
    for j in range(3):keep[3:] &= ~((L[3:]>=L[j]).all(1)&(J[3:]>=J[j]).all(1))
    reduced=lp(L[keep],C[keep],eps); reduced_time=time.perf_counter()-t
    valid=(full is None and reduced is None) or (full is not None and reduced is not None and abs(full-reduced)<1e-7)
    assert valid
    feasible=(L<=eps+1e-10).all(1); det=float(J[feasible].max(1).min()) if feasible.any() else None
    assert full is None or det is None or full<=det+1e-7
    return dict(epsilon=eps,randomized=full,randomized_stop=stop,deterministic=det,pruned=int((~keep).sum()),trees=len(ts),valid=valid,full_seconds=full_time,reduced_seconds=reduced_time)

def main():
    rng=np.random.default_rng(20261217); rows=[]; start=time.perf_counter()
    def state():
        v=rng.normal(size=3);v=v/np.linalg.norm(v)*rng.uniform(0,1);return (I+sum(x*a for x,a in zip(v,axes)))/2
    for kind in ['depolarizing','amplitude','phase_flip']:
        for i in range(20):
            s=[state(),state()];q=np.sort(rng.uniform(0,.9,3));p=np.clip(rng.uniform(.15,.85)+rng.uniform(-.2,.2,3),.01,.99)
            P=np.array([[[np.clip(np.trace((I+a)@noise(r,z,kind)/2).real,0,1) for r in s] for a in axes] for z in q]);costs=rng.uniform(.01,.15,3);alpha=float(rng.uniform(.15,.8))
            for eps in [1.,.3,.1]:
                row=solve(P,p,alpha,costs,eps);row.update(channel=kind,case=i);rows.append(row)
    ex=solve(np.full((3,3,2),.5),np.array([.1,.5,.9]),.8,np.array([.02,.03,.04]),1.)
    assert abs(ex['randomized']-.5)<1e-8 and abs(ex['randomized_stop']-.5)<1e-8
    out=Path(__file__).resolve().parent/'rq_e01_randomized_results';out.mkdir(exist_ok=True)
    with (out/'cases.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary={'scenarios':60,'evaluations':len(rows),'violations':sum(not r['valid'] for r in rows),'by_epsilon':{str(e):{'feasible':sum(r['randomized'] is not None for r in rows if r['epsilon']==e),'infeasible':sum(r['randomized'] is None for r in rows if r['epsilon']==e),'better_than_deterministic':sum(r['randomized'] is not None and r['deterministic'] is not None and r['randomized']<r['deterministic']-1e-8 for r in rows if r['epsilon']==e),'pruned':sum(r['pruned'] for r in rows if r['epsilon']==e)} for e in [1.,.3,.1]},'counterexample':ex,'elapsed_seconds':time.perf_counter()-start}
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
