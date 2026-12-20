import json, itertools, hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from raqml_m05 import solve

def trees(h):
    if not h:return [0,1,2]
    sub=trees(h-1)
    return [0,1,2]+[(a,l,r) for a in range(3) for l in sub for r in sub]

def evaluator(S,p,alpha,c):
    axes=np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]]); P=np.einsum('aij,kyji->kay',(np.eye(2)+axes)/2,S).real
    def ev(t):
        if isinstance(t,int):return np.broadcast_to([[0,1],[1,0],[alpha,alpha]][t],(len(p),2)),np.zeros((len(p),2))
        a,l,r=t; u=P[:,a,:]; ll,lc=ev(l);rl,rc=ev(r);return u*ll+(1-u)*rl,c[a]+u*lc+(1-u)*rc
    def val(t):return tuple((v*np.stack([1-p,p],axis=1)).sum(1) for v in ev(t))
    return val

def check(S,p,alpha,c,eps,h):
    p=np.array(p);c=np.array(c); K=len(p);val=evaluator(S,p,alpha,c);v=np.array([val(t) for t in trees(h)]);L=v[:,0];J=L+v[:,1];n=len(L)
    ref=linprog(np.r_[np.zeros(n),1],A_ub=np.vstack([np.c_[J.T,-np.ones(K)],np.c_[L.T,np.zeros(K)]]),b_ub=np.r_[np.zeros(K),np.full(K,eps)],A_eq=np.r_[np.ones(n),0][None,:],b_eq=[1],bounds=(0,None),method='highs')
    a=solve(S,p,alpha,c,eps,h,delta=0)
    if ref.status==2:
        assert a['status']=='INFEASIBLE_NUMERICAL' and a['lower_bound']>0
        return {'status':a['status']}
    assert ref.success and a['status'] in ('OPTIMAL_NUMERICAL','CERTIFIED_STOP_NUMERICAL'),a
    weights=np.array([x['weight'] for x in a['policy']]); vv=np.array([val(x['tree']) for x in a['policy']]);risk=weights@vv[:,0];obj=max(weights@(vv[:,0]+vv[:,1]));tol=1e-7
    assert min(weights)>=0 and abs(sum(weights)-1)<tol and max(risk)<=eps+tol
    assert abs(obj-a['objective'])<tol and abs(obj-ref.fun)<tol
    assert a['lower_bound']<=ref.fun+tol and abs(a['gap']-(obj-a['lower_bound']))<tol and a['gap']<=tol
    if 'dual_budget_residual' in a:assert a['dual_budget_residual']<=tol
    return {'status':a['status'],'objective':float(obj),'reference':float(ref.fun),'gap':a['gap'],'risk_violation':float(max(0,max(risk)-eps)),'normalisation_residual':float(abs(sum(weights)-1))}

def main():
    Z=np.diag([1.,0]);O=np.diag([0.,1]);I=np.eye(2)/2;X=np.array([[.5,.5],[.5,.5]]);Y=np.array([[.5,-.5j],[.5j,.5]])
    cases=[('stop_h0',np.array([[I,I],[I,I]]),[.2,.8],.8,[.02,.03,.04],1,0),('orthogonal_h1',np.array([[Z,O]]),[.5],.8,[.02,.03,.04],.01,1),('mixed_h2',np.array([[.8*Z+.2*I,.8*O+.2*I],[X,Y]]),[.4,.6],.35,[.02,.03,.04],.35,2),('infeasible',np.array([[I,I]]),[.5],.8,[.02,.03,.04],.1,2)]
    results={name:check(*args) for name,*args in cases}
    a=solve(np.array([[Z,O]]),[.5],.8,[.02,.03,.04],.01,1,delta=0,limit=1);assert a['status']=='ITERATION_LIMIT',a
    results['iteration_limit']=a
    print(json.dumps({'status':'PASS','solver_sha256':hashlib.sha256(Path(__file__).with_name('raqml_m05.py').read_bytes()).hexdigest(),'tests':results},indent=2))
if __name__=='__main__':main()
