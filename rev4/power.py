"""Planning approximation based on crossed Rev3 seed / trajectory influence functions.
No test data. Monte Carlo null check, development screen. Not a test on Rev4."""
import csv,numpy as np,json
from pathlib import Path as P
from scipy.stats import t
from collections import defaultdict
d=defaultdict(dict)
with open('archive/rev3/results/bg2/rev3_bg2_part1_per_trajectory.csv') as f:
 for r in csv.DictReader(f):
  if 2<=int(r['scene_id'])<=5:
   d[r['arm'],int(r['seed_idx'])][int(r['scene_id']),int(r['traj_id'])]=[int(r['S']),int(r['Q'])]
keys=sorted(d['B',0])
def variance(a,b):
 x,y=[np.array([[d[m,i][k] for k in keys] for i in range(5)],float) for m in (a,b)]
 def influence(x):
  return np.log(x.mean(1)[:,0]/x.mean(1)[:,1])[:,None]+x[:,:,0]/x[:,:,0].mean(1,keepdims=True)-x[:,:,1]/x[:,:,1].mean(1,keepdims=True)
 z=100*(influence(x)-influence(y));m=z.mean(1)
 groups=np.array(keys)[:,0]
 vtr=ver=0
 for g in np.unique(groups):
  p=z[:,groups==g]
  e=p-p.mean(1,keepdims=True)-p.mean(0)+p.mean()
  ve=(e*e).sum()/((p.shape[0]-1)*(p.shape[1]-1))
  vg=max(0,p.mean(0).var(ddof=1)-ve/5)
  vtr+=vg*p.shape[1]/len(keys)**2
  ver+=ve*p.shape[1]/len(keys)**2
 vs=max(m.var(ddof=1)-ver,0)
 return vs,vtr,ver
rng=np.random.default_rng(4098102)
rows=[]
for a,b,mu,gate in [('B','A_shared',3,2),('B','E',1.5,1),('B','D',1.5,1)]:
 vs,vt,ve=variance(a,b)
 for mult in (1,1.5):
  for n in (12,16,20,24,32,48):
   for k in [4,8,16]:
    v=mult*np.array([vs/n,vt/k,ve/n/k])
    df=np.array([n-1,100*k-4,(n-1)*(100*k-4)])
    g=rng.standard_normal(20000)*np.sqrt(v.sum())
    vv=rng.chisquare(df,(len(g),3))/df*v
    cutoff=t.ppf(1-.05/6,n-1)*np.sqrt(vv.sum(1))
    rows.append(dict(pair=a+'_'+b,variance_seed=vs,variance_track=vt,variance_residual=ve,factor=mult,seeds=n,tracks=100*k,null=float(np.mean(g>cutoff)),power=float(np.mean(g+mu>cutoff)),engineering=float(np.mean((g+mu>cutoff)&(g+mu>=gate)))))
with open('results/planning.csv','w',newline='') as f:
 w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
for r in rows:
 if r['seeds'] in (20,48) and r['tracks'] in (400,1600) and r['factor']==1:print(r['pair'],r['seeds'],r['tracks'],round(r['power'],3),round(r['engineering'],3))

