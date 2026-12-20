import argparse,csv,json,itertools,hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
ALPHA=.35

H=2
CHANNELS=('depolarizing','amplitude','phase_flip')

def channel(r,c,q):
    r=r.copy()
    if c=='depolarizing': r*=1-q
    elif c=='amplitude': r[:,:2]*=np.sqrt(1-q); r[:,2]=(1-q)*r[:,2]+q
    elif c=='phase_flip': r[:,:2]*=1-2*q
    else: raise ValueError(c)
    return r

def environment(r,c,q,p,composition=False):
    s=channel(r,c,q)
    if composition: s=channel(s,'amplitude' if c!='amplitude' else 'depolarizing',.17)
    assert np.max(np.linalg.norm(s,axis=1))<=1+1e-10
    return s,(1+s.T)/2,np.array([1-p,p])

def trees(h,schedule=None):
    result=[0,1,2]
    if h:
        sub=trees(h-1,None if schedule is None else schedule[1:])
        for j in range(3) if schedule is None else [schedule[0]]:
            result.extend((j,l,r) for l in sub for r in sub)
    return result

def evaluate(t,e,cost):
    _,P,prior=e
    def rec(t,b,c):
        if isinstance(t,int):
            loss=np.array([0.,1.]) if t==0 else np.array([1.,0.]) if t==1 else np.full(2,ALPHA)
            return [(b,loss+c,c,t)]
        j,l,r=t
        return rec(l,b*P[j],c+cost[j])+rec(r,b*(1-P[j]),c+cost[j])
    rows=rec(t,prior,0.)
    m=np.concatenate([x[0] for x in rows]); l=np.concatenate([x[1] for x in rows])
    assert abs(m.sum()-1)<1e-10
    return float(m@l),sum(x[0].sum() for x in rows if x[3]!=2),sum(x[0].sum()*x[2] for x in rows),m,l

def matrices(ts,es,cost):
    # Vectorized exact recursion over environments, using conditional class mass.
    P=np.array([e[1] for e in es]); prior=np.array([e[2] for e in es]);
    def rec(t,b):
        if isinstance(t,int):
            return (b[:,1] if t==0 else b[:,0] if t==1 else ALPHA*b.sum(1)), (b.sum(1) if t!=2 else np.zeros(len(es)))
        j,l,r=t; a,u=rec(l,b*P[:,j,:]); z,v=rec(r,b*(1-P[:,j,:])); return a+z+cost[j]*b.sum(1),u+v
    vals=[rec(t,prior) for t in ts]
    return np.array([v[0] for v in vals]).T,np.array([v[1] for v in vals]).T

def solve(J,C,g,idx):
    A=J[:,idx]; B=C[:,idx]; n=len(idx); k=len(A)
    res=linprog(np.r_[np.zeros(n),1.],A_ub=np.vstack([np.c_[A,-np.ones(k)],np.c_[-B,np.zeros(k)]]),b_ub=np.r_[np.zeros(k),np.full(k,-g)],A_eq=np.r_[np.ones(n),0.][None,:],b_eq=[1.],bounds=[(0,None)]*(n+1),method='highs')
    if not res.success: raise RuntimeError(res.message)
    w=np.maximum(res.x[:-1],0); w/=w.sum(); assert min(B@w)>=g-1e-7
    return [(idx[i],float(x)) for i,x in enumerate(w) if x>0],float(res.fun)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True); ap.add_argument('--instances',type=int,default=12); a=ap.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=False)
    ts=trees(H); lookup={t:i for i,t in enumerate(ts)}; allidx=list(range(len(ts))); schedules=[(s,[lookup[t] for t in trees(H,s)]) for s in itertools.product(range(3),repeat=H)]
    fixed_union=sorted(set(i for _,ids in schedules for i in ids)); rng=np.random.default_rng(20261220); rows=[]; frozen=[]; violations=0; checks=0
    for instance in range(a.instances):
        r=rng.normal(size=(2,3)); r/=np.linalg.norm(r,axis=1)[:,None]
        train=[environment(r,c,q,p) for c,q,p in itertools.product(CHANNELS,[.05,.25,.45],[.35,.5,.65])]; ref=environment(r,'depolarizing',.25,.5)
        test=[(c,q,p,m,environment(r,c,q,p,m)) for c,q,p,m in itertools.product(CHANNELS,[.15,.35,.55],[.2,.4,.6,.8],[False,True])]
        for regime,cost in enumerate([np.array([.01,.01,.01]),np.array([.01,.025,.05]),np.array([.05,.025,.01])]):
            J,C=matrices(ts,train,cost); Jr,Cr=matrices(ts,[ref],cost)
            for g in [.5,.7,.9]:
                adaptive,va=solve(J,C,g,allidx); fixed,vf=solve(J,C,g,fixed_union); nominal,vn=solve(Jr,Cr,g,allidx); stop,vs=solve(J,C,g,[0,1,2]); assert va<=vf+1e-7 and vf<=vs+1e-7
                # Strong fixed schedule comparator allows randomized schedules before any outcomes.
                for name,pol,objective in [('robust_adaptive',adaptive,va),('robust_fixed_schedule',fixed,vf),('nominal_adaptive',nominal,vn),('robust_stop',stop,vs)]:
                    frozen.append(dict(instance=instance,states=r.tolist(),regime=regime,cost=cost.tolist(),target=g,policy=name,training_objective=objective,trees=[(ts[i],w) for i,w in pol]))
                    base=[(w,evaluate(ts[i],ref,cost)) for i,w in pol]; r0=sum(w*v[0] for w,v in base); m0=np.concatenate([w*v[3] for w,v in base]); loss=np.concatenate([v[4] for w,v in base]); span=float(np.ptp(loss))
                    for c,q,p,comp,e in test:
                        vals=[(w,evaluate(ts[i],e,cost)) for i,w in pol]; risk=sum(w*v[0] for w,v in vals); cov=sum(w*v[1] for w,v in vals); expense=sum(w*v[2] for w,v in vals); mass=np.concatenate([w*v[3] for w,v in vals]); tv=float(np.abs(mass-m0).sum()/2)
                        delta=np.linalg.norm(e[0]-ref[0],axis=1)/2; glob=span*min(1.,abs(p-.5)+H*min(e[2]@delta,ref[2]@delta)); specific=span*tv; change=abs(risk-r0); violations+=int(change>specific+1e-9)+int(specific>glob+1e-9); checks+=2
                        rows.append(dict(instance=instance,regime=regime,target=g,policy=name,channel=c,strength=q,prior=p,composition=comp,objective=risk,coverage=cov,cost=expense,coverage_shortfall=max(0.,g-cov),global_bound=glob,policy_bound=specific))
        print('Completed instance',instance+1,flush=True)
    with (out/'evaluations.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (out/'frozen_policies.json').write_text(json.dumps(frozen,indent=2))
    aggregate={}
    for g in [.5,.7,.9]:
        aggregate[str(g)]={}
        for name in ['robust_adaptive','robust_fixed_schedule','nominal_adaptive','robust_stop']:
            rr=[r for r in rows if r['target']==g and r['policy']==name]; groups=[[r for r in rr if r['instance']==i and r['regime']==j] for i in range(a.instances) for j in range(3)]
            aggregate[str(g)][name]=dict(mean_objective=float(np.mean([r['objective'] for r in rr])),mean_worst_objective=float(np.mean([max(r['objective'] for r in z) for z in groups])),mean_coverage=float(np.mean([r['coverage'] for r in rr])),coverage_violation_rate=float(np.mean([r['coverage_shortfall']>1e-8 for r in rr])),mean_cost=float(np.mean([r['cost'] for r in rr])),mean_global_bound=float(np.mean([r['global_bound'] for r in rr])),mean_policy_bound=float(np.mean([r['policy_bound'] for r in rr])))
    summary=dict(status='PASS' if not violations else 'FAIL',instances=a.instances,trees=len(ts),evaluations=len(rows),inequality_checks=checks,violations=violations,aggregate=aggregate,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()); (out/'summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2)); assert not violations
if __name__=='__main__': main()
