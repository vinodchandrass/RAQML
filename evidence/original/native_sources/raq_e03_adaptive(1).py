"""RQ03.4: certificate-first column generation; matched finite-horizon audit."""
import csv,json,time
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from raq_e01 import noise,axes,I
from raq_e01_robust import evaluate
from raq_e03_certificate import certificate
ROOT=Path(__file__).resolve().parent
TOL=1e-8

def pricing(P,p,alpha,costs,w,mu,h):
    prior=np.stack([1-p,p],axis=1)
    losses=np.array([[0,1],[1,0],[alpha,alpha]])
    nodes=0
    def rec(b,n):
        nonlocal nodes
        nodes+=1
        vals=losses@((w+mu)[:,None]*b).sum(0)
        a=int(vals.argmin()); best=float(vals[a]); tree=a
        if n:
            for j,c in enumerate(costs):
                u=P[:,j,:]; l,lt=rec(b*u,n-1); r,rt=rec(b*(1-u),n-1)
                val=l+r+c*np.sum(w[:,None]*b)
                if val<best-1e-12:best=val;tree=(j,lt,rt)
        return best,tree
    val,tree=rec(prior,h)
    return val,tree,nodes

def solve(P,p,alpha,costs,eps,h=2):
    K=len(p); ts=[0,1,2]; vals=[evaluate(t,P,p,alpha,costs) for t in ts]; calls=nodes=0
    for phase in [1,2]:
        for iteration in range(1000):
            L=np.array([v[0] for v in vals]); C=np.array([v[1] for v in vals]); J=L+C;n=len(ts)
            if phase==1:
                A=np.column_stack([L.T,-np.ones(K)]); b=np.full(K,eps)
            else:
                A=np.vstack([np.column_stack([J.T,-np.ones(K)]),np.column_stack([L.T,np.zeros(K)])]);b=np.r_[np.zeros(K),np.full(K,eps)]
            res=linprog(np.r_[np.zeros(n),1.],A_ub=A,b_ub=b,A_eq=np.r_[np.ones(n),0.][None,:],b_eq=[1],bounds=[(0,None)]*(n+1),method='highs')
            if not res.success:raise RuntimeError(res.message)
            dual=-res.ineqlin.marginals; w=np.zeros(K) if phase==1 else dual[:K];mu=dual if phase==1 else dual[K:]
            v,t,nn=pricing(P,p,alpha,costs,w,mu,h);calls+=1;nodes+=nn
            eta=float(res.eqlin.marginals[0]);rc=v-eta
            if rc>=-TOL:
                if phase==1:
                    if res.fun>TOL:return None,len(ts),calls,nodes
                    break
                x=res.x[:-1];assert np.max(x@L)<=eps+1e-7 and abs(x.sum()-1)<1e-7
                return float(np.max(x@J)),len(ts),calls,nodes
            if t in ts:raise RuntimeError('duplicate improving column')
            ts.append(t);vals.append(evaluate(t,P,p,alpha,costs))
        else:raise RuntimeError('iteration limit')
    raise RuntimeError('unexpected termination')

def main():
    refs={(r['channel'],int(r['case']),float(r['epsilon'])):r for r in csv.DictReader((ROOT/'rq_e01_randomized_results/cases.csv').open())}
    rng=np.random.default_rng(20261217);rows=[]
    def state():
        v=rng.normal(size=3);v=v/np.linalg.norm(v)*rng.uniform(0,1);return (I+sum(x*a for x,a in zip(v,axes)))/2
    for kind in ['depolarizing','amplitude','phase_flip']:
        for i in range(20):
            s=[state(),state()];q=np.sort(rng.uniform(0,.9,3));p=np.clip(rng.uniform(.15,.85)+rng.uniform(-.2,.2,3),.01,.99);costs=rng.uniform(.01,.15,3);alpha=float(rng.uniform(.15,.8));S=np.array([[noise(r,z,kind) for r in s] for z in q]);P=np.array([[[np.clip(np.trace((I+a)@r/2).real,0,1) for r in states] for a in axes] for states in S])
            for eps in [1.,.3,.1]:
                t=time.perf_counter();model,ot,stop=certificate(S,p,alpha,costs,eps);lb=max(0,model,ot);cert=stop is not None and -1e-7<=stop-lb<=.01
                if cert:obj=stop;cols=3;calls=nodes=0
                else:obj,cols,calls,nodes=solve(P,p,alpha,costs,eps)
                elapsed=time.perf_counter()-t;ref=refs[kind,i,eps];exact=float(ref['randomized']) if ref['randomized'] else None
                valid=(obj is None and exact is None) or (obj is not None and exact is not None and -1e-7<=obj-exact<=(.0100001 if cert else 1e-7))
                rows.append(dict(channel=kind,case=i,epsilon=eps,objective=obj,exact=exact,certified=cert,columns=cols,pricing_calls=calls,pricing_nodes=nodes,seconds=elapsed,valid=valid))
    out=ROOT/'rq_e03_adaptive_results';out.mkdir(exist_ok=True)
    with (out/'cases.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    feasible=[r for r in rows if r['objective'] is not None];fallback=[r for r in rows if not r['certified']]
    summary=dict(evaluations=len(rows),feasible=len(feasible),infeasible=len(rows)-len(feasible),violations=sum(not r['valid'] for r in rows),certified=sum(r['certified'] for r in rows),fallback=len(fallback),mean_columns_fallback=float(np.mean([r['columns'] for r in fallback])),max_columns=max(r['columns'] for r in rows),max_objective_gap=max(r['objective']-r['exact'] for r in feasible),seconds=sum(r['seconds'] for r in rows),pricing_nodes=sum(r['pricing_nodes'] for r in rows))
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2));assert summary['violations']==0
if __name__=='__main__':main()
