import json,hashlib,csv
from pathlib import Path
import numpy as np
import raqml_c7 as c7
import raqml_c8 as c8
root=Path(__file__).parent
expected={'counts(1).json':'ab24bfb99a49ca961a017f49e936de8db8ca357026941cb76b5e9881b17b6bd3','counts.json':'6624c89a5a10330f469df59c82f0aa2ce75f7880defe93a0646bc2d62efc7476','policies.json':'c8771b27831b1fe6b6278c61f52a5678e3f8e532a0ffd8749e41c711cce3a842'}
for f,h in expected.items(): assert hashlib.sha256((root/f).read_bytes()).hexdigest()==h
A,B,P=[json.loads((root/f).read_bytes()) for f in expected]
D=[]
for batch in [A,B]:
 assert len(batch)==96 and len({r['name'] for r in batch})==96
 assert all(sum(r['counts'].values())==1024 and r['p0']==r['counts'].get('0',0)/1024 for r in batch)
 D.append({(r['instance'],r['scenario'],r['basis'],r['label']):r for r in batch})
assert D[0].keys()==D[1].keys()
assert all({k:v for k,v in D[0][n].items() if k not in ('counts','p0')}=={k:v for k,v in D[1][n].items() if k not in ('counts','p0')} for n in D[0])
def mat(d,i,s,key): return np.array([[d[i,s,j,y][key] for y in range(2)] for j in range(3)])
rows=[]
for p in P:
 i=p['instance']; g=p['target']; cost=np.array([[.01,.01,.01],[.01,.025,.05],[.05,.025,.01]][p['regime']]); pol=p['trees']; assert abs(sum(w for t,w in pol)-1)<1e-8
 for prior in [.2,.4,.6,.8]:
  pr=np.array([1-prior,prior]); ref=mat(D[0],i,'reference','p0')
  def vals(M,pr): return [c7.evaluate(t,(None,M,pr),cost) for t,w in pol]
  def agg(v,k): return sum(w*x[k] for (_,w),x in zip(pol,v))
  base=vals(ref,np.array([.5,.5]));
  for s in ['reference','held_dep','held_amp','held_phase']:
   M=mat(D[1],i,s,'p0'); v=vals(M,pr); ideal=vals(mat(D[1],i,s,'ideal_p0'),pr); h1=vals(mat(D[0],i,s,'p0'),pr)
   tv=sum(w*np.abs(x[3]-y[3]).sum()/2 for (_,w),x,y in zip(pol,v,base)); span=np.ptp(np.concatenate([x[4] for x in v])); delta=np.max(abs(M-ref),axis=0); glob=span*min(1,abs(prior-.5)+2*min(pr@delta,np.mean(delta))); change=abs(agg(v,0)-agg(base,0)); assert change<=span*tv+1e-9 and span*tv<=glob+1e-9
   lower=sum(w*max(0,x[1]- (0 if c8.coverage_depth(t)[1]==0 else min(1,abs(prior-.5)+c8.coverage_depth(t)[1]*max(delta)))) for (t,w),x in zip(pol,base)); assert lower<=agg(v,1)+1e-9
   rows.append(dict(instance=i,regime=p['regime'],target=g,policy=p['policy'],scenario=s,prior=prior,objective=agg(v,0),coverage=agg(v,1),cost=agg(v,2),ideal_objective=agg(ideal,0),h1_objective=agg(h1,0),shortfall=max(0,g-agg(v,1)),policy_bound=span*tv,global_bound=glob,coverage_lower=lower))
with (root/'raqml_hardware_replay.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
print(len(rows))
for name in sorted({r['policy'] for r in rows}):
 for g in [.5,.7,.9]:
  z=[r for r in rows if r['policy']==name and r['target']==g]; print(name,g,*[round(float(x),6) for x in [np.mean([r['objective'] for r in z]),np.mean([r['coverage'] for r in z]),np.mean([r['shortfall']>1e-8 for r in z]),np.mean([abs(r['objective']-r['ideal_objective']) for r in z]),np.mean([r['coverage_lower']>=g-1e-8 for r in z])]])
