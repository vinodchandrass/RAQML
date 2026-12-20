"""RQ03.3 matched certificate audit; no policy-tree generation."""
import csv,json,time
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from raq_e01 import noise,axes,I
from raq_e01_randomized import lp
ROOT=Path(__file__).resolve().parent

def certificate(S,p,alpha,costs,eps):
    K=len(p); m=2; beta=min(1,2*alpha)
    # Squared Uhlmann fidelity, exact qubit formula.
    F=np.array([[np.trace(a@b).real+2*np.sqrt(max(0,np.linalg.det(a).real)*max(0,np.linalg.det(b).real)) for b in S[:,1]] for a in S[:,0]])
    g=beta*(1-np.sqrt(np.maximum(0,1-np.clip(F,0,1)**m)))
    # Joint LP over transport T, w, mu. Cap multipliers for numerical stability;
    # any feasible dual weights give a lower bound, even with this cap.
    N=K*K+2*K; A=np.zeros((2*K,N))
    for k in range(K):
        A[k,k*K:(k+1)*K]=1; A[k,K*K+k]=A[k,K*K+K+k]=-(1-p[k])
        A[K+k,k:K*K:K]=1; A[K+k,K*K+k]=A[K+k,K*K+K+k]=-p[k]
    eq=np.zeros(N);eq[K*K:K*K+K]=1
    res=linprog(np.r_[-g.ravel(),np.zeros(K),np.full(K,eps)],A_ub=A,b_ub=np.zeros(2*K),A_eq=eq[None,:],b_eq=[1],bounds=[(0,None)]*(K*K+K)+[(0,100)]*K,method='highs')
    if not res.success:raise RuntimeError(res.message)
    # Repair tiny feasibility errors by rescaling transport rows/columns.
    w=np.maximum(res.x[K*K:K*K+K],0);w/=w.sum();mu=np.maximum(res.x[-K:],0);v=w+mu;T=np.maximum(res.x[:K*K].reshape(K,K),0)
    for k in range(K):
        if T[k].sum()>v[k]*(1-p[k]):T[k]*=v[k]*(1-p[k])/T[k].sum()
    for k in range(K):
        if T[:,k].sum()>v[k]*p[k]:T[:,k]*=v[k]*p[k]/T[:,k].sum()
    ot=float((T*g).sum()-eps*mu.sum())
    r=np.minimum(np.minimum(p,1-p),alpha);d=np.array([np.linalg.norm(a-b,ord='nuc')/2 for a,b in S]);d=np.clip(d,0,1)
    gamma=1-(1-d)**m;kappa=min(.5,alpha)*d/min(costs);B=m*max(costs)
    c=np.array([0 if k<=1 else min(B,rr*gg/k) for k,rr,gg in zip(kappa,r,gamma)])
    model=float(np.max(np.maximum(r*(1-gamma),r-kappa*c)+c))
    L=np.stack([p,1-p,np.full(K,alpha)]);stop=lp(L,np.zeros_like(L),eps)
    return model,ot,stop

def main():
    refs={(r['channel'],int(r['case']),float(r['epsilon'])):r for r in csv.DictReader((ROOT/'rq_e01_randomized_results/cases.csv').open())}
    rng=np.random.default_rng(20261217);rows=[]
    def state():
        v=rng.normal(size=3);v=v/np.linalg.norm(v)*rng.uniform(0,1);return (I+sum(x*a for x,a in zip(v,axes)))/2
    for kind in ['depolarizing','amplitude','phase_flip']:
        for i in range(20):
            s=[state(),state()];q=np.sort(rng.uniform(0,.9,3));p=np.clip(rng.uniform(.15,.85)+rng.uniform(-.2,.2,3),.01,.99);costs=rng.uniform(.01,.15,3);alpha=float(rng.uniform(.15,.8));S=np.array([[noise(r,z,kind) for r in s] for z in q])
            for eps in [1.,.3,.1]:
                t=time.perf_counter();model,ot,stop=certificate(S,p,alpha,costs,eps);elapsed=time.perf_counter()-t;ref=refs[kind,i,eps];exact=float(ref['randomized']) if ref['randomized'] else None;lb=max(0,model,ot);gap=None if stop is None else stop-lb;cert=gap is not None and gap<=.01 and lb<=stop+1e-7
                valid=(exact is None or lb<=exact+1e-7) and (not cert or (exact is not None and stop-exact<=.0100001))
                rows.append(dict(channel=kind,case=i,epsilon=eps,exact=exact,model_bound=model,transport_bound=ot,combined_bound=lb,stop=stop,certified=cert,valid=valid,seconds=elapsed,reference_lp_seconds=float(ref['full_seconds'])))
    # Model revelation: within-model class states identical, across models orthogonal.
    S=np.array([[np.diag([1.,0.])]*2,[np.diag([0.,1.])]*2]);a=certificate(S,np.array([.1,.9]),.8,np.array([.02,.03,.04]),1.)
    # No information: identical states across all models.
    b=certificate(np.tile(I/2,(3,2,1,1)),np.array([.1,.5,.9]),.8,np.array([.02,.03,.04]),1.)
    assert max(a[:2])<=.12+1e-7 and abs(b[1]-.5)<1e-7
    out=ROOT/'rq_e03_certificate_results';out.mkdir(exist_ok=True)
    with (out/'cases.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    feasible=[r for r in rows if r['exact'] is not None]
    summary=dict(evaluations=len(rows),feasible=len(feasible),violations=sum(not r['valid'] for r in rows),certified=sum(r['certified'] for r in rows),transport_stronger=sum(r['transport_bound']>r['model_bound']+1e-8 for r in feasible),mean_gap_model=float(np.mean([r['exact']-r['model_bound'] for r in feasible])),mean_gap_combined=float(np.mean([r['exact']-r['combined_bound'] for r in feasible])),certificate_seconds=sum(r['seconds'] for r in rows),reference_lp_seconds=sum(r['reference_lp_seconds'] for r in rows),model_revelation=dict(model=a[0],transport=a[1],stop=a[2]),no_information=dict(model=b[0],transport=b[1],stop=b[2]))
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2));assert summary['violations']==0
if __name__=='__main__':main()
