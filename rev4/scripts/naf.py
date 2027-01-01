"""Multi-snapshot NAF adaptation, arXiv 2605.29777 equations 5-7.
DD region 4 x 16; train per-frame on last labeled snapshot only.
Independent estimator + time combining, no privileged alignment."""
from pathlib import Path as P
import torch,torch.nn as nn,numpy as np,json,hashlib,io,sys
from functools import lru_cache
class Block(nn.Module):
 def __init__(self,n):
  super().__init__()
  self.skip=nn.Conv2d(n,n,1)
  self.br=nn.Sequential(nn.Conv2d(n,2*n,1,groups=1),nn.Conv2d(2*n,2*n,3,padding=1,groups=2))
  self.nu=nn.LayerNorm(n);self.nv=nn.LayerNorm(n)
 def forward(self,x):
  a,b=self.br(x).permute(0,2,3,1).chunk(2,-1)
  return self.skip(x)+(self.nu(a)*self.nv(b)).permute(0,3,1,2)
class NAF(nn.Module):
 def __init__(self):
  super().__init__()
  self.layers=nn.Sequential(nn.Conv2d(2,64,3,padding=1),*[Block(64) for _ in range(4)],nn.Conv2d(64,64,3,padding=1),nn.Conv2d(64,2,1))
 def forward(self,y):
  z=torch.fft.fft(y,norm='ortho')
  out=self.layers(torch.stack((z.real,z.imag),1))
  return torch.fft.ifft(torch.complex(out[:,0],out[:,1]),norm='ortho')
def combine(m,x,method):
 y=torch.complex(x[:,0],x[:,1]).view(-1,4,5,16)
 if method=='NAFlast':return m(y[:,:,4]).flatten(0,1)
 z=m(y.transpose(1,2).reshape(-1,4,16)).reshape(-1,5,4,16).transpose(1,2)
 if method=='NAFalign':
  z=z*torch.exp(1j*torch.angle((z[:,:,4:]*z.conj()).sum(-1,keepdim=True)))
 mask=x[:,3].view(-1,4,5,16)
 return ((mask*z).sum(2)/mask.sum(2).clamp_min(1)).flatten(0,1)
@lru_cache(maxsize=48)
def model(path,h):
 b=P(path).read_bytes()
 assert hashlib.sha256(b).hexdigest()==h
 m=NAF()
 m.load_state_dict(torch.load(io.BytesIO(b),map_location='cpu',weights_only=True))
 return m.cuda().eval()
@torch.no_grad()
def infer(d,x):
 assert hashlib.sha256(P(d['weights']).read_bytes()).hexdigest()==d['sha']
 m=model(d['weights'],d['sha'])
 return torch.cat([combine(m,t,d['method']) for t in torch.tensor(x,device='cuda').split(512)]).cpu().numpy()
def fit(i):
 import scipy.io as sio,copy
 from classical import pool
 d=sio.loadmat(pool.parent/'stage3_fullspeed_data.mat',variable_names=['train'],squeeze_me=True,struct_as_record=False)['train']
 b=np.random.default_rng(51000+i).permutation(11000)[:110].reshape(-1,5)
 tr=np.sort(b[:,:4].flatten());va=np.sort(b[:,4])
 def data(ids):
  k=(ids[:,None]*4+np.arange(4)).ravel()
  xx=torch.tensor(d.X_noisy[k],device='cuda')
  yy=torch.tensor(d.X_clean[k,:,-1],device='cuda')
  return xx,torch.complex(yy[:,0],yy[:,1])
 x,y=data(tr);v,w=data(va)
 a=torch.complex(x[:,0,-1],x[:,1,-1]).view(-1,4,16)
 y=y.view_as(a)
 torch.manual_seed(52000+i);m=NAF().cuda()
 opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0002)
 sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,360,eta_min=1e-5)
 best=1.e15;curve=[]
 for ep in range(360):
  m.train()
  for k in torch.randperm(88,device='cuda').chunk(6):
   ang=torch.rand(len(k),1,1,device='cuda')*6.283185307
   sign=torch.rand(len(k),1,1,device='cuda')<.5
   dk=torch.rand(len(k),1,1,device='cuda')*.4-.2
   rot=torch.exp(1j*(ang+dk*torch.arange(16,device='cuda')*np.pi/8))
   aug=lambda z:torch.where(sign,z[k].conj(),z[k])*rot
   loss=(m(aug(a))-aug(y)).abs().square().mean()
   opt.zero_grad(set_to_none=True);loss.backward()
   torch.nn.utils.clip_grad_norm_(m.parameters(),2.0,error_if_nonfinite=True);opt.step()
  sch.step()
  if (ep+1)%5==0:
   m.eval()
   with torch.no_grad():
    er=(combine(m,v,'NAFlast')-w).abs().square()
    sc=(er.sum()/w.abs().square().sum()+.4*er.view(-1,4,16)[:,1:3].sum()/w.abs().square().view(-1,4,16)[:,1:3].sum()).item()
    curve.append(sc)
    if sc<best:best=sc;state=copy.deepcopy(m.state_dict());epoch=ep+1
 m.load_state_dict(state)
 out=P('results/naf');out.mkdir(exist_ok=True)
 pt=out/f'naf_s{i}.pt';torch.save(state,pt)
 sn=d.meta[va*4,1];k=np.where(sn>=22)[0]
 if len(k)<6:k=np.argsort(sn)[-8:]
 with torch.no_grad():
  for method in ('NAFlast','NAFmean','NAFalign'):
   err=(combine(m,v,method)-w).abs().square()
   obj=dict(type='naf',method=method,weights=str(pt.resolve()),sha=hashlib.sha256(pt.read_bytes()).hexdigest(),sigma=err.view(-1,4,16)[k].mean().item(),params=sum(p.numel() for p in m.parameters()),curve=curve,best_epoch=epoch,val=(err.sum()/w.abs().square().sum()).item())
   (out/f'{method}_s{i}.json').write_text(json.dumps(obj))
   print(i,method,epoch,obj['val'],flush=True)
if __name__=='__main__':fit(int(sys.argv[1]))

