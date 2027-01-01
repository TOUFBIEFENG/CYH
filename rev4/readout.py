"""CPU only. No training imports. One readout after the final integrity gate."""
from inference import *
from hashlib import sha256
def offline(names,ids,root):
 y=[]
 for a in names:
  rows=[]
  for i in ids:
   with np.load(root/f'{a}_s{i}.npz') as f:
    keys=['test_600_','test_800_']
    xy=np.vstack([np.stack([f[k+j] for j in ('err','signal','snr','hist')],axis=1) for k in keys])
    if not rows and not y:tags=xy[:,2:].copy()
    assert np.array_equal(tags,xy[:,2:]) and len(xy)==4800
    rows.append(xy[:,:2])
  y.append(rows)
 x=np.array(y);g=np.repeat([600,800],2400)
 m=(tags[:,1]==5)&(tags[:,0]>=21.5)&(tags[:,0]<=24)
 assert (np.unique(g[m],return_counts=True)[1]>100).all()
 return x,g,m
def main(out):
 d=json.loads(P('HOLDOUT_LOCK.json').read_text())
 assert json.loads(P('results/complete.json').read_text())==dict(config=sha256(P('HOLDOUT_LOCK.json').read_bytes()).hexdigest(),jobs=len(d['jobs']))
 out.mkdir(exist_ok=False)
 ids=list(map(int,d['streams']))
 names=[q+'_fused' for q in d['primary']]
 others=[a['name'].rsplit('_s',1)[0] for a in d['arms'][6:10]]
 assert len(set(names+others))==10
 x,g,m=offline(names+others,ids,P('results/independent'))
 stats=dict(safety=ci(x[:2,:,m,:],g[m],names[:2],100000,d['others']['safety'],-1),matched_windows=int(m.sum()))
 for h in [600,800]:
  z=x[:,:,g==h].sum(2)
  stats[str(h)]={a:r.tolist() for a,r in zip(names+others,z[:,:,0]/z[:,:,1])}
 for flag in [False,True]:
  jobs=[(r['job'],r['shard']) for r in d['jobs'] if d['shards'][r['shard']]['ood']==flag]
  arms=names if flag else names+others
  for section,scenes in [('main',[2,3,4,5]),('dual500',[6]),('static',[1]),('mobile',[2,3,4,5,6])]:
   tag=('ood_' if flag else '')+section
   x,g=collect(jobs,arms,ids,scenes)
   ref,gr=collect(jobs,['ref_sup_fixed'],[-1],scenes)
   assert np.array_equal(g,gr)
   z=x.sum(2)
   stats[tag+'_se']={a:r.tolist() for a,r in zip(arms,1760/1027*z[:,:,0]/z[:,:,1])}
   stats[tag+'_ref']=float(1760/1027*ref[...,0].sum()/ref[...,1].sum())
   stats[tag+'_tracks']=len(g)
   np.savez(out/(tag+'.npz'),sq=x,groups=g,names=arms,seeds=ids,ref=ref)
   if (z[:,:,0]==0).any():stats[tag]=None;continue
   n=100000 if tag=='main' else 20000
   stats[tag]=ci(x[:6],g,names,n,d['others']['boot'])
   if tag=='main':stats['secondary']=ci(x[[0,6,7,8,9]],g,[names[0]]+others,20000,d['others']['boot'])
 if stats['main']:
  r=[stats['main'][a] for a in names[1:]]
  saf=stats['safety'][names[1]]
  pv=[v for v in r]+[saf]
  from skew_guard import critical
  for v in pv:
   v['nominal_lower']=v['lower']
   v['lower']=min(v['lower'],v['delta']-critical(len(ids))*np.std(v['per_seed'])/np.sqrt(len(ids)))
  last=0
  for j,v in enumerate(sorted(pv,key=lambda x:x['sign'])):
   last=max(last,min(1,(6-j)*v['sign']));v['holm_sign']=last
  stats['decision']=dict(H1=bool(r[0]['delta']>=2 and r[0]['lower']>0 and saf['lower']>-5),H2=all(v['delta']>=1 and v['lower']>0 for v in r[1:3]),H3_noninferior=all(v['lower']>-1 for v in r[3:]))
 (out/'confirm.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':
 import sys
 main(P(sys.argv[1]))
