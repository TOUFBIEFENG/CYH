"""Separate process, offline scoring. Reads frozen checkpoint only."""
from pathlib import Path as P
import torch,sys,json,numpy as np,scipy.io as sio
from links import descriptor,sha,methods,predict,pool,read
sys.path.insert(0,'D:/otfs_jepa_hsr_clean/src/models')
from models import EVADenoiseJEPAModel,DeployNewJEPAInfer
from naf import infer
from functools import lru_cache
@lru_cache(maxsize=3)
def net(path,h):
 assert sha(path)==h
 m=EVADenoiseJEPAModel(mode='lejepa_sadl_2d')
 m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['state_dict'],strict=True)
 return DeployNewJEPAInfer(m).cuda().eval()
@torch.no_grad()
def run_model(a,x):
 if a['kind']=='adapter':
  d=read(a['path'])
  if d['type']=='classical':return predict(d['method'],x)
  return infer(d,x)
 z=torch.cat([net(a['path'],a['sha'])(b) for b in torch.as_tensor(np.ascontiguousarray(x),device='cuda',dtype=torch.float32).split(512)])
 return torch.complex(z[:,0],z[:,1]).cpu().numpy()
def energy(u,y):
 row=lambda x:(np.abs(x.astype(np.complex128))**2).sum(1).reshape(-1,4)
 err=row(u-y);sig=row(y)
 strong=(sig>=.1*sig.sum(1,keepdims=True))&(sig>1e-12)
 empty=sig<=1e-12
 return dict(err=err.sum(1),signal=sig.sum(1),strong=(err*strong).sum(1),weak=(err*(~strong&~empty)).sum(1),empty=(err*empty).sum(1),strong_sig=(sig*strong).sum(1))
def score(data,arms,folder):
 folder=P(folder);folder.mkdir(exist_ok=True,parents=True)
 for a in arms:
  out=folder/(a['name']+'.npz')
  if out.exists():
   with np.load(out) as z:assert str(z['sha'])==a['sha']
   continue
  d={'sha':a['sha']}
  for k in ['test_600','test_800']:
   q=data[k]
   x=q.X_noisy
   y=q.X_clean[:,0,-1].astype(float)+1j*q.X_clean[:,1,-1]
   e=energy(run_model(a,x),y)
   e.update(snr=q.meta[::4,1],hist=q.meta[::4,3])
   d.update({k+'_'+m:v for m,v in e.items()})
  assert all(np.isfinite(v).all() for k,v in d.items() if k!='sha')
  np.savez(out,**d)
def devdata():
 return sio.loadmat(pool.parent/'stage3_fullspeed_data.mat',variable_names=['test_600','test_800'],squeeze_me=True,struct_as_record=False)
if __name__=='__main__':
 cfg=read('design.json')
 score(devdata(),[descriptor(a,i) for i in cfg['devSeeds'] for a in cfg['arms']],'results/offline/dev')

