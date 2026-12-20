"""RAQ-M05 standalone corrected solver; numerical, not interval-certified LP bounds."""
import numpy as np
from scipy.optimize import linprog
import json

def validate(S,p,alpha,costs,eps,h):
    S=np.asarray(S,complex);p=np.asarray(p,float);costs=np.asarray(costs,float)
    if p.ndim!=1 or not len(p) or S.shape!=(len(p),2,2,2) or costs.shape!=(3,): raise ValueError('shape')
    if not all(np.isfinite(x).all() for x in (S,p,costs,np.array([alpha,eps]))): raise ValueError('nonfinite')
    if np.any((p<0)|(p>1)) or np.any(costs<=0) or alpha<0 or eps<0 or not isinstance(h,int) or h<0: raise ValueError('parameters')
    if not np.allclose(S,S.swapaxes(-1,-2).conj(),atol=1e-10,rtol=0) or not np.allclose(np.trace(S,axis1=-2,axis2=-1),1,atol=1e-10,rtol=0) or np.min(np.linalg.eigvalsh(S)) < -1e-10: raise ValueError('density matrix')
    return S,p,costs

def solve(S,p,alpha,costs,eps,h=2,delta=.01,tol=1e-8,limit=1000):
    S,p,costs=validate(S,p,alpha,costs,eps,h);K=len(p)
    if not np.isfinite(delta) or delta<0 or not np.isfinite(tol) or tol<=0 or limit<1: raise ValueError('solver parameters')
    axes=np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]]); P=np.array([[[np.trace((np.eye(2)+a)@r/2).real for r in ss] for a in axes] for ss in S]); P=np.clip(P,0,1)
    prior=np.stack([1-p,p],1);loss=np.array([[0,1],[1,0],[alpha,alpha]])
    def evaluate(t):
        if isinstance(t,int): return np.broadcast_to(loss[t],prior.shape),np.zeros_like(prior)
        a,l,r=t;u=P[:,a,:];ll,lc=evaluate(l);rl,rc=evaluate(r);return u*ll+(1-u)*rl,costs[a]+u*lc+(1-u)*rc
    def values(t): return tuple((v*prior).sum(1) for v in evaluate(t))
    def pricing(w,mu):
        def rec(b,n):
            v=loss@((w+mu)[:,None]*b).sum(0);t=int(v.argmin());best=float(v[t])
            if n:
                for a,c in enumerate(costs):
                    u=P[:,a,:];l,lt=rec(b*u,n-1);r,rt=rec(b*(1-u),n-1);z=l+r+c*np.sum(w[:,None]*b)
                    if z<best:best,t=z,(a,lt,rt)
            return best,t
        return rec(prior,h)
    # Model-specific lower bound, same horizon as pricing.
    r=np.minimum(np.minimum(p,1-p),alpha);d=np.clip(np.linalg.norm(S[:,0]-S[:,1],ord='nuc',axis=(1,2))/2,0,1);g=1-(1-d)**h;k=min(.5,alpha)*d/min(costs);c=np.array([0 if a<=1 else min(h*max(costs),b*z/a) for a,b,z in zip(k,r,g)]);model=float(max(np.maximum(r*(1-g),r-k*c)+c))
    F=np.array([[np.trace(a@b).real+2*np.sqrt(max(0,np.linalg.det(a).real)*max(0,np.linalg.det(b).real)) for b in S[:,1]] for a in S[:,0]]);g=min(1,2*alpha)*(1-np.sqrt(np.maximum(0,1-np.clip(F,0,1)**h)))
    N=K*K+2*K;A=np.zeros((2*K,N));eq=np.zeros(N);eq[K*K:K*K+K]=1
    for i in range(K):
        A[i,i*K:(i+1)*K]=1;A[i,K*K+i]=A[i,K*K+K+i]=-(1-p[i]);A[K+i,i:K*K:K]=1;A[K+i,K*K+i]=A[K+i,K*K+K+i]=-p[i]
    z=linprog(np.r_[-g.ravel(),np.zeros(K),np.full(K,eps)],A_ub=A,b_ub=np.zeros(2*K),A_eq=eq[None,:],b_eq=[1],bounds=[(0,None)]*(K*K+K)+[(0,100)]*K,method='highs')
    if not z.success:raise RuntimeError(z.message)
    w=np.maximum(z.x[K*K:K*K+K],0);w/=w.sum();mu=np.maximum(z.x[-K:],0);T=np.maximum(z.x[:K*K].reshape(K,K),0);v=w+mu
    for i in range(K):
        if T[i].sum()>v[i]*(1-p[i]):T[i]*=v[i]*(1-p[i])/T[i].sum()
    for i in range(K):
        if T[:,i].sum()>v[i]*p[i]:T[:,i]*=v[i]*p[i]/T[:,i].sum()
    bound=max(0,model,float((T*g).sum()-eps*mu.sum()));ts=[0,1,2];vals=[values(t) for t in ts]
    def master(phase):
        L=np.array([v[0] for v in vals]);J=L+np.array([v[1] for v in vals]);n=len(ts)
        A=np.column_stack([L.T,-np.ones(K)]) if phase==1 else np.vstack([np.column_stack([J.T,-np.ones(K)]),np.column_stack([L.T,np.zeros(K)])]);b=np.full(K,eps) if phase==1 else np.r_[np.zeros(K),np.full(K,eps)]
        res=linprog(np.r_[np.zeros(n),1],A_ub=A,b_ub=b,A_eq=np.r_[np.ones(n),0][None,:],b_eq=[1],bounds=(0,None),method='highs');return res,L,J
    def result(status,x,L,J,**kw):
        return dict(status=status,horizon=h,objective=float(max(x@J)),risk_violation=float(max(0,max(x@L)-eps)),normalisation_residual=float(abs(x.sum()-1)),policy=[{'tree':t,'weight':float(a)} for t,a in zip(ts,x) if a>0],**kw)
    res,L,J=master(2)
    if res.success:
        x=np.maximum(res.x[:-1],0);x/=x.sum();u=float(max(x@J))
        if max(x@L)<=eps and 0<=u-bound<=delta:return result('CERTIFIED_STOP_NUMERICAL',x,L,J,lower_bound=bound,gap=u-bound)
    for phase in (1,2):
        for _ in range(limit):
            res,L,J=master(phase)
            if not res.success:return dict(status='NUMERICAL_UNRESOLVED',phase=phase,message=res.message)
            dual=np.maximum(-res.ineqlin.marginals,0);w=np.zeros(K) if phase==1 else dual[:K];mu=dual if phase==1 else dual[K:]
            # Repair dual budget; exact pricing then supplies feasible eta.
            a=mu if phase==1 else w
            if a.sum()>1:a/=a.sum()
            q,t=pricing(w,mu);eta=float(res.eqlin.marginals[0]);rc=q-eta;lower=q-eps*mu.sum();x=np.maximum(res.x[:-1],0);x/=x.sum();slack=float(max(0,max(x@L)-eps));upper=slack if phase==1 else float(max(x@J))
            if phase==1 and lower>tol:return dict(status='INFEASIBLE_NUMERICAL',lower_bound=float(lower),slack=slack)
            if rc>=-tol or t in ts:
                if phase==1:
                    if slack>tol:return dict(status='NUMERICAL_UNRESOLVED',phase=1,slack=slack,lower_bound=float(lower))
                    break
                gap=upper-lower
                return result('OPTIMAL_NUMERICAL' if slack<=tol and -tol<=gap<=tol else 'NUMERICAL_UNRESOLVED',x,L,J,lower_bound=float(lower),gap=float(gap),reduced_cost=float(rc),dual_budget_residual=float(max(0,w.sum()-1)),primal_objective=upper)
            ts.append(t);vals.append(values(t))
        else:return dict(status='ITERATION_LIMIT',phase=phase)
    raise RuntimeError('unexpected termination')

def selftest():
    I=np.eye(2)/2;S=np.tile(I,(3,2,1,1));p=[.1,.5,.9];c=[.02,.03,.04];tests={}
    for h in (0,1,2):
        a=solve(S,p,.8,c,1,h);assert abs(a['objective']-.5)<1e-7;tests[f'no_information_h{h}']=a['status']
    a=solve(S,p,.8,c,.1);assert a['status']=='INFEASIBLE_NUMERICAL';tests['infeasible']=a['status']
    S=np.array([[np.diag([1.,0]),np.diag([0.,1])]]);a=solve(S,[.5],.8,c,.01,1);assert abs(a['objective']-.04)<1e-7;tests['orthogonal']=a['status']
    for name,args in [('bad_cost',(S,[.5],.8,[0,.03,.04],1)),('bad_prior',(S,[1.5],.8,c,1)),('bad_state',(S*2,[.5],.8,c,1))]:
        try:solve(*args)
        except ValueError:tests[name]='PASS'
        else:raise AssertionError(name)
    print(json.dumps({'status':'PASS','tests':tests},indent=2))
if __name__=='__main__':selftest()
