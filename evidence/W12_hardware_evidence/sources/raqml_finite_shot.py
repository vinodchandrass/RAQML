import json, hashlib,itertools
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import beta
import raqml_c7 as c7
root=Path(__file__).parent
files={'counts.json':'6624c89a5a10330f469df59c82f0aa2ce75f7880defe93a0646bc2d62efc7476','policies.json':'c8771b27831b1fe6b6278c61f52a5678e3f8e532a0ffd8749e41c711cce3a842'}
for f,h in files.items(): assert hashlib.sha256((root/f).read_bytes()).hexdigest()==h
B,P=[json.loads((root/f).read_bytes()) for f in files]; assert len(B)==96 and len(P)==180
# simultaneous exact binomial intervals, conditional on stationary iid shots
q=.05/(2*96); D={}
for r in B:
 k=r['counts'].get('0',0); n=sum(r['counts'].values()); assert n==1024
 D[r['instance'],r['scenario'],r['basis'],r['label']]=(k/n,0 if k==0 else beta.ppf(q,k,n-k+1),1 if k==n else beta.ppf(1-q,k+1,n-k))
def bounds(t,lo,hi,y):
 if isinstance(t,int): return (float(t!=2),)*2
 j,l,r=t; a,b=bounds(l,lo,hi,y); c,d=bounds(r,lo,hi,y)
 return min(z*a+(1-z)*c for z in (lo[j,y],hi[j,y])),max(z*b+(1-z)*d for z in (lo[j,y],hi[j,y]))
rows=[]
for p in P:
 i=p['instance']; g=p['target']; cost=np.array([[.01,.01,.01],[.01,.025,.05],[.05,.025,.01]][p['regime']]); pol=p['trees']; assert abs(sum(w for t,w in pol)-1)<1e-8
 for s in ['reference','held_dep','held_amp','held_phase']:
  M,L,U=np.array([[D[i,s,j,y] for y in range(2)] for j in range(3)]).transpose(2,0,1)
  for prior in [.2,.4,.6,.8]:
   pr=np.array([1-prior,prior]); cov=sum(w*c7.evaluate(t,(None,M,pr),cost)[1] for t,w in pol)
   lo,hi=sum((w*sum(pr[y]*np.array(bounds(t,L,U,y)) for y in range(2)) for t,w in pol),start=np.zeros(2)); assert lo<=cov+1e-9 and cov<=hi+1e-9
   rows.append(dict(instance=i,scenario=s,regime=p['regime'],target=g,policy=p['policy'],prior=prior,coverage=cov,lower=lo,upper=hi,certified=lo>=g-1e-9,observed=cov>=g-1e-9))
x=pd.DataFrame(rows); x.to_csv(root/'raqml_finite_shot.csv',index=False); print(x.groupby(['policy','target'])[['certified','observed','lower']].agg({'certified':'sum','observed':'sum','lower':'min'}).to_string())
