"""Seed x trajectory paired statistics. Input [arm,seed,trajectory, (S,Q)]."""
from pathlib import Path as P
import csv,numpy as np,json,itertools
from scipy.stats import binomtest,t
def collect(jobs,names,seeds,scenes=(2,3,4,5)):
 expected={(i,name if i<0 else f'{name}_s{i}'):name for name in names for i in seeds}
 d={}
 for key,shard in jobs:
  f=P('results/link')/key/'r4_bg2_part4_per_trajectory.csv'
  with f.open() as z:
   for r in csv.DictReader(z):
    sc=int(r['scene_id'])
    if sc not in scenes:continue
    i=int(r['seed_idx']);a=r['method']
    if (i,a) not in expected:continue
    k=(expected[i,a],i,sc,shard,int(r['traj_id']))
    assert k not in d
    d[k]=(int(r['S']),int(r['Q']))
 ids=sorted(set(k[2:] for k in d))
 assert len(ids) and len(d)==len(ids)*len(names)*len(seeds)
 u=np.array([[[d[(a,i)+k] for k in ids] for i in seeds] for a in names],float)
 return u,np.array([s for s,_,_ in ids])
def ci(x,groups,names,reps=20000,seed=781021,orient=1):
 # Conservative floor based on a t critical value to supplement percentile inference.
 rng=np.random.default_rng(seed)
 a,n,N,_=x.shape
 rate=lambda z:z[...,0]/z[...,1]
 v=rate(x.sum(2));assert (v>0).all()
 obs=orient*100*(v[0]/v[1:]-1)
 blocks=[(groups==g).sum() for g in sorted(set(groups))]
 assert (np.diff(groups)>=0).all()
 z=x.transpose(0,1,3,2).reshape(-1,N)
 fixed=[];boot=[]
 for k in range(0,reps,256):
  b=min(256,reps-k)
  wt=np.hstack([rng.multinomial(l,np.full(l,1/l),size=b) for l in blocks])
  ws=rng.multinomial(n,np.full(n,1/n),size=b)
  score=rate((wt@z.T).reshape(b,a,n,2))
  if not (score[:,1:]>0).all():raise ArithmeticError('Undefined ratio, publish absolute differences')
  diff=orient*100*(score[:,0:1]/score[:,1:]-1)
  fixed.append(diff.mean(2));boot.append(np.einsum('bas,bs->ba',diff,ws)/n)
 boot=np.vstack(boot);fixed=np.vstack(fixed)
 out={}
 for j,d in enumerate(obs):
  w=int((d>0).sum());l=int((d<0).sum())
  pv=binomtest(w,w+l).pvalue if w+l else 1.
  lower=min(np.quantile(boot[:,j],.05/6),d.mean()-t.ppf(1-.05/6,n-1)*boot[:,j].std(ddof=1))
  out[names[j+1]]=dict(delta=d.mean(),per_seed=d.tolist(),wins=w,ties=n-w-l,sign=pv,ci=np.quantile(boot[:,j],[.025,.975]).tolist(),fixed=np.quantile(fixed[:,j],[.025,.975]).tolist(),lower=lower,absolute=(orient*(v[0]-v[j+1])*(1760/1027 if orient==1 else 1)).mean(),pooled=orient*100*(rate(x[0].sum((0,1)))/rate(x[j+1].sum((0,1)))-1))
 running=0
 for i,q in enumerate(sorted(out.values(),key=lambda o:o['sign'])):
  running=min(1,max(running,q['sign']*(len(out)-i)));q['holm_sign']=running
 return out
def validate():
 d=np.ones((2,8,10,2));d[0,:,:,0]=1.05
 r=ci(d,np.repeat([1,2],5),['X','Y'],1000)
 assert np.allclose(r['Y']['ci'],[5,5])
 d[0,:,0,0]=1
 d[1,:,0,0]=1
 assert abs(ci(d,np.repeat([1,2],5),['X','Y'],1000)['Y']['delta']-4.5)<1e-8
if __name__=='__main__':validate()

