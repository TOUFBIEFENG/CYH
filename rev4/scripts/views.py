"""Rev4 matched pretext tasks. All indices are zero-based."""
import numpy as np
import torch, hashlib

class Views:
 def __init__(self, arm, seed, pool):
  self.arm=arm
  self.seed=seed
  self.pool=pool
  self.g=np.random.default_rng(8400000+seed)
  self.map=None
  if arm=='Shuffle':
   ids=np.arange(len(pool))
   bins=(np.round(pool[:,2,-1,0]*-30)+30).astype(int)
   keys=(ids%4)*1000+100*pool[:,3,:,0].sum(1).astype(int)+bins
   self.map=np.empty(len(ids),int)
   for k in np.unique(keys):
    q=self.g.permutation(ids[keys==k])
    assert len(q)>1
    self.map[q]=np.roll(q,1)
   assert np.all(self.map//4!=ids//4)
 def epoch(self, ep, n, dev):
  gen=torch.Generator().manual_seed(self.seed+202)
  self.mix=[]
  for e in range(ep):
   mix=[]
   for i in range(n):
    drop=torch.rand(1,generator=gen).item()<.35
    early=torch.randint(3,(1,),generator=gen).item() if drop else -1
    mix.append((4,early,1.))
    if i%2:mix.append((torch.randint(1,4,(1,),generator=gen).item(),-1,.6))
  if self.arm=='M_mix':
   self.g.shuffle(mix); self.mix=mix
  self.stats=torch.zeros((5,5),dtype=torch.double,device=dev)
  self.digest=hashlib.sha256()
 def compute(self,x,raw,ids,bi,early,mid,sigma,net,head):
  arm=self.arm; g=self.g
  loss=0.
  for j,(t,drop,c) in enumerate([(4,early,1.)]+([(mid,-1,.6)] if mid>=1 else [])):
   if arm=='M_mix':t,drop,c=self.mix[bi+bi//2+j]
   if arm in ('P','Psingle'):
    if j and arm=='Psingle':continue
    t=4
    if j:drop=int(g.integers(3)) if g.random()<.35 else -1
   if arm in ('I','Isingle'):
    if j and arm=='Isingle':continue
    t=mid if j else int(g.integers(1,4))
    drop=-1
   if arm in ('M','M_tf'):
    t=int(g.integers(5))
    if drop>=0:drop=int(g.choice([q for q in range(5) if q!=t]))
   z=x.clone()
   if arm=='Shuffle':
    # Keep the target's known noise metadata and validity, use an independent matched window for visible I/Q.
    donor=torch.from_numpy(np.array(self.pool[self.map[ids],:2])).to(x.device)
    a=raw[:,:2]; b=x[:,:2]
    # Apply exactly the same orthogonal transform using the parameters retained by the caller.
    co,si,conj=self.transform
    u,v=donor.unbind(1);v=torch.where(conj,-v,v)
    z[:,0]=u*co-v*si;z[:,1]=u*si+v*co
   vis=z[:,3,:,0].clone()
   if drop>=0:
    z[:,0:2,drop]=0;z[:,3,drop]=0;vis[:,drop]=0
   vis[:,t]=0
   valid=x[:,3,t,0]*(vis.sum(-1)>0).float()
   if arm not in ('M','M_tf'):valid=x[:,3,t,0]*x[:,3,t-1,0]
   block=arm=='M_tf' and g.random()<.5
   start=int(g.integers(9)) if block else 0
   stop=start+8 if block else 16
   z[:,:2,t,start:stop]=0;z[:,3,t,start:stop]=0
   if arm=='Order':
    # Permute visible slots only; pad/mask indices stay fixed.
    ix=torch.arange(5,device=x.device).expand(len(x),5)
    rnd=torch.as_tensor(g.random((len(x),5)),device=x.device)
    order=torch.where(vis.bool(),rnd,ix+2.).argsort(1)
    rank=torch.where(vis.bool(),ix,ix+5).argsort(1).argsort(1)
    z=z.gather(2,order.gather(1,rank)[:,None,:,None].expand_as(z))
   self.digest.update(str((t,drop,c,start,stop)).encode())
   w=valid if arm=='Uniform' else valid/(sigma+.025)
   w=w/w.mean().clamp_min(1e-6)
   f,h=net.forward_fh(z)
   u=head(f[:,:,t],h)
   loss=loss+c*(w[:,None,None]*(u[:,:,start:stop]-x[:,:2,t,start:stop]).square()).mean()
   self.stats[t]+=torch.stack([valid.sum()*0+1,valid.sum(),valid.sum()*(stop-start),w.sum(),w.square().sum()]).detach()
  return loss

