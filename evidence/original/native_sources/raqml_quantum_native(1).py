import argparse, csv, json, itertools, hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

ALPHA=.35
H=3
COST=np.array([.01,.025,.05])
CHANNELS=('depolarizing','amplitude','phase_flip')

def states(angle, q, channel):
    # Two nonorthogonal pure states, represented by Bloch vectors.
    r=np.array([[np.sin(angle),0,np.cos(angle)],[-np.sin(angle),0,np.cos(angle)]])
    if channel=='depolarizing': r*=1-q
    elif channel=='amplitude':
        r[:,:2]*=np.sqrt(1-q); r[:,2]=(1-q)*r[:,2]+q
    else: r[:,:2]*=1-2*q
    assert np.max(np.linalg.norm(r,axis=1))<=1+1e-12
    return r

def env(angle, channel,q,p):
    r=states(angle,q,channel)
    return r, (1+r.T)/2, np.array([1-p,p])

def terminal(b):
    return np.array([b[1],b[0],ALPHA*b.sum()])

def optimize(envs, weights, fixed=None):
    P=np.array([e[1] for e in envs]); b=np.array([e[2] for e in envs])*weights[:,None]
    def rec(b,h):
        v=terminal(b.sum(axis=0)); a=int(v.argmin()); best=float(v[a]); tree=a
        if h:
            for j in (range(3) if fixed is None else [fixed]):
                l,lt=rec(b*P[:,j,:],h-1); r,rt=rec(b*(1-P[:,j,:]),h-1)
                val=l+r+COST[j]*b.sum()
                if val<best-1e-12: best,tree=val,(j,lt,rt)
        return best,tree
    return rec(b,H)[1]

def evaluate(tree,e):
    _,P,prior=e
    # joint distribution over class and terminal transcript, with path costs
    def rec(t,b,c,path):
        if isinstance(t,int):
            loss=np.array([0,1]) if t==0 else np.array([1,0]) if t==1 else np.full(2,ALPHA)
            return [(path,b,loss+c,t,c)]
        j,l,r=t
        return rec(l,b*P[j],c+COST[j],path+'+')+rec(r,b*(1-P[j]),c+COST[j],path+'-')
    rows=rec(tree,prior,0.,'')
    mass=np.concatenate([r[1] for r in rows]); losses=np.concatenate([r[2] for r in rows]);
    assert abs(mass.sum()-1)<1e-10
    return float(mass@losses),mass,losses,float(sum(r[1].sum()*r[4] for r in rows)),float(sum(r[1].sum() for r in rows if r[3]!=2))

def robust(envs):
    # Exact finite-horizon pricing with a restricted master LP.
    K=len(envs); trees=[0,1,2]; vals=[ [evaluate(t,e)[0] for e in envs] for t in trees]
    for it in range(500):
        A=np.array(vals).T; n=len(trees)
        res=linprog(np.r_[np.zeros(n),1.],A_ub=np.c_[A,-np.ones(K)],b_ub=np.zeros(K),A_eq=np.r_[np.ones(n),0.][None,:],b_eq=[1.],bounds=[(0,None)]*(n+1),method='highs')
        if not res.success: raise RuntimeError(res.message)
        w=-res.ineqlin.marginals; t=optimize(envs,w); v=np.array([evaluate(t,e)[0] for e in envs]); gap=float(res.fun-w@v)
        if gap<=1e-9:
            x=np.maximum(res.x[:-1],0); x/=x.sum(); return [(t,float(z)) for t,z in zip(trees,x) if z>0],gap,it+1
        if t in trees: raise RuntimeError('duplicate improving tree')
        trees.append(t); vals.append(v)
    raise RuntimeError('pricing iteration limit')

def mixture(policy,e):
    out=[(w,evaluate(t,e)) for t,w in policy]
    return sum(w*v[0] for w,v in out),np.concatenate([w*v[1] for w,v in out]),np.concatenate([v[2] for w,v in out]),sum(w*v[3] for w,v in out),sum(w*v[4] for w,v in out)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True); args=ap.parse_args(); out=Path(args.out); out.mkdir(parents=True,exist_ok=False)
    rows=[]; frozen=[]; checks=0; violations=0
    for angle in [.25,.5,.8,1.1]:
        train=[env(angle,c,q,p) for c,q,p in itertools.product(CHANNELS,[0.,.2,.4],[.3,.5,.7])]
        ref=env(angle,'depolarizing',.2,.5)
        rp,gap,it=robust(train)
        policies={'prior_only':[(2,1.)], 'nominal_adaptive':[(optimize([ref],np.ones(1)),1.)], 'robust_adaptive':rp}
        # Prior-only comparator optimized on the same nominal prior; robust stop-only comparator is also included.
        policies['prior_only']=[(int(terminal(ref[2]).argmin()),1.)]
        policies['robust_stop_only']=[(2,1.)]
        for j,name in enumerate(['X','Y','Z']): policies['fixed_basis_'+name]=[(optimize([ref],np.ones(1),fixed=j),1.)]
        frozen.append(dict(angle=angle,policies=policies,training_pricing_gap=gap,iterations=it))
        for c,q,p in itertools.product(CHANNELS,[.1,.3,.5,.7],[.15,.4,.6,.85]):
            e=env(angle,c,q,p)
            # CQ trace distance: block diagonal prior-weighted qubit states.
            # Hermitian 2x2 block eigenvalues = (a +/- norm(v))/2.
            a=e[2]-ref[2]; v=e[2][:,None]*e[0]-ref[2][:,None]*ref[0]; d=float(np.sum(np.maximum(np.abs(a),np.linalg.norm(v,axis=1)))/2)
            # H-copy joint state bound via prior shift and conditional telescoping.
            delta=np.linalg.norm(e[0]-ref[0],axis=1)/2
            dh=min(1.,abs(p-.5)+H*min(float(e[2]@delta),float(ref[2]@delta)))
            for name,pol in policies.items():
                r,m,l,cost,cov=mixture(pol,e); r0,m0,_,_,_=mixture(pol,ref)
                tv=float(np.abs(m-m0).sum()/2); span=float(l.max()-l.min()); change=abs(r-r0)
                b1=span*dh; b2=span*tv
                ok=change<=b2+1e-10 and b2<=b1+1e-10
                checks+=2; violations+=int(change>b2+1e-10)+int(b2>b1+1e-10)
                rows.append(dict(angle=angle,channel=c,strength=q,prior=p,policy=name,objective=r,nominal_objective=r0,measurement_cost=cost,coverage=cov,risk_change=change,single_copy_cq_distance=d,copy_bound=dh,transcript_tv=tv,global_bound=b1,policy_bound=b2,valid=ok))
    with (out/'evaluations.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (out/'frozen_policies.json').write_text(json.dumps(frozen,indent=2))
    agg={}
    for name in sorted({r['policy'] for r in rows}):
        a=[r for r in rows if r['policy']==name]; agg[name]={'mean_objective':float(np.mean([r['objective'] for r in a])),'mean_angle_worst_objective':float(np.mean([max(r['objective'] for r in a if r['angle']==z) for z in [.25,.5,.8,1.1]])),'mean_cost':float(np.mean([r['measurement_cost'] for r in a])),'mean_coverage':float(np.mean([r['coverage'] for r in a])),'mean_global_bound':float(np.mean([r['global_bound'] for r in a])),'mean_policy_bound':float(np.mean([r['policy_bound'] for r in a]))}
    summary=dict(status='PASS' if not violations else 'FAIL',evaluations=len(rows),inequality_checks=checks,violations=violations,aggregate=agg,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2)); assert not violations
if __name__=='__main__': main()
