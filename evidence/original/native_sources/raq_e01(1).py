import numpy as np
from functools import lru_cache
import csv, json, time
from pathlib import Path
rng=np.random.default_rng(20261216)
I=np.eye(2); X=np.array([[0,1],[1,0]]); Y=np.array([[0,-1j],[1j,0]]); Z=np.diag([1,-1]); axes=[X,Y,Z]
def state():
    v=rng.normal(size=3); v=v/np.linalg.norm(v)*rng.uniform(0,1)
    return (I+sum(x*a for x,a in zip(v,axes)))/2

def noise(r,q,kind):
    if kind=='depolarizing': return (1-q)*r+q*I/2
    if kind=='amplitude':
        k=np.diag([1,np.sqrt(1-q)]); j=np.array([[0,np.sqrt(q)],[0,0]])
        return k@r@k.conj().T+j@r@j.conj().T
    return (1-q)*r+q*Z@r@Z

def solve(p,alpha,probs,c,m):
    def risk(p): return min(p,1-p,alpha)
    def branches(p,a):
        u,v=probs[a]
        for x,y in [(u,v),(1-u,1-v)]:
            w=(1-p)*x+p*y
            if w>1e-15: yield w,p*y/w
    @lru_cache(None)
    def dp(p,n,mode):
        r=risk(p)
        if n==0:return r
        vals=[c+sum(w*dp(b,n-1,mode) for w,b in branches(p,a)) for a in range(3)] if mode!='myopic' else []
        if mode=='fixed':return min(vals)
        if mode=='optimal':return min(r,*vals)
        scores=[c+sum(w*risk(b) for w,b in branches(p,a)) for a in range(3)]
        a=int(np.argmin(scores))
        return r if scores[a]>=r else c+sum(w*dp(b,n-1,mode) for w,b in branches(p,a))
    d=max(abs(u-v) for u,v in probs); k=min(.5,alpha)*d/c
    upper=risk(p)*(1-(1-d)**m)
    opt=dp(p,m,'optimal'); free=solve_free(p,alpha,probs,m)
    certified=upper<=c+1e-12 or k<=1+1e-12
    return dict(optimal=opt,myopic=dp(p,m,'myopic'),fixed=dp(p,m,'fixed'),stop=risk(p),benefit=risk(p)-free,upper=upper,kappa=k,certified=certified,valid=bool(risk(p)-free<=upper+1e-10 and (not certified or abs(opt-risk(p))<1e-10)))
def solve_free(p,alpha,probs,m):
    @lru_cache(None)
    def f(p,n):
        r=min(p,1-p,alpha)
        if not n:return r
        vals=[]
        for u,v in probs:
            val=0
            for x,y in [(u,v),(1-u,1-v)]:
                w=(1-p)*x+p*y
                if w>1e-15:val+=w*f(p*y/w,n-1)
            vals.append(val)
        return min(r,*vals)
    return f(p,m)
def main():
    out=Path(__file__).resolve().parent/'rq_e01_results';out.mkdir(exist_ok=True)
    rows=[]; start=time.perf_counter()
    for kind in ['depolarizing','amplitude','phase_flip']:
        for i in range(60):
            q=float(rng.uniform()); r0=noise(state(),q,kind);r1=noise(state(),q,kind)
            probs=[tuple(float(np.clip(np.trace((I+a)@r/2).real,0,1)) for r in (r0,r1)) for a in axes]
            p=float(rng.uniform(.05,.95));alpha=float(rng.uniform(.1,.8));c=float(rng.uniform(.005,.15));m=int(rng.integers(1,5))
            row=solve(p,alpha,probs,c,m);row.update(channel=kind,noise=q,prior=p,alpha=alpha,cost=c,horizon=m,trace_distance=float(np.sum(np.abs(np.linalg.eigvalsh(r0-r1)))/2));rows.append(row)
    example=solve(.8,1,[(.3,.7)]*3,.005,2)
    assert example['optimal']<example['myopic']-1e-8
    with (out/'cases.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=dict(cases=len(rows),violations=sum(not r['valid'] for r in rows),certified_stops=sum(r['certified'] for r in rows),optimal_better_than_myopic=sum(r['optimal']<r['myopic']-1e-10 for r in rows),complementarity=example,elapsed_seconds=time.perf_counter()-start)
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2));assert summary['violations']==0
if __name__=='__main__':main()
