"""CPU. Input X [rows,4,5,16]. Joint time-frequency column covariance per row."""
import numpy as np
from pathlib import Path
from scipy.special import expit
from functools import lru_cache
ROOT=Path(__file__).resolve().parents[1]
pool=Path('D:/otfs_jepa_v2_exp/data/unlabeled_hsr_320k_xnoisy.bin')
methods=['raw','mean','align','lmmse1','lmmse','wiener','sparse']
def unpack(x):
 return (x[:,0]+1j*x[:,1]).astype(complex),x[:,3,:,0]>0,10.**(3*x[:,2,:,0].astype(float)-3)
def fit():
 x=np.memmap(pool,'f4','r',shape=(320000,4,5,16))
 # All 4 delay rows pooled, no row-index shortcut.
 R=np.zeros((80,80),complex);n=0;noise=0.
 for i in range(0,len(x),4096):
  y,m,v=unpack(x[i:i+4096])
  f=m.all(1);Y=y[f].reshape(-1,80)
  R+=Y.T@Y.conj();noise+=v[f,-1].sum();n+=len(Y)
 R=(R-np.eye(80)*noise)/n
 e,Q=np.linalg.eigh(R)
 R=(Q*e.clip(0))@Q.conj().T
 R=.99*R+.01*np.eye(80)*R.trace().real/80
 assert np.min(np.linalg.eigvalsh(R))>0
 np.save(ROOT/'results/cov.npy',R)
 print('covariance fit',n,e.min(),e.max())
@lru_cache(maxsize=64)
def eig(key):
 R=np.load(ROOT/'results/cov.npy')
 z=np.repeat(np.array(key,dtype=bool),16)
 return np.linalg.eigh(R[z,:][:,z])
def aligned(y,m):
 ref=y[:,-1:]
 corr=(ref*y.conj()).sum(-1,keepdims=True)
 phase=np.exp(1j*np.angle(corr))
 return (y*phase*m[:,:,None]).sum(1)/m.sum(1,keepdims=True)
def predict(method,x):
 y,m,v=unpack(x)
 if method=='raw':return y[:,-1]
 if method=='mean':return (y*m[:,:,None]).sum(1)/m.sum(1,keepdims=True)
 if method=='align':return aligned(y,m)
 if method.startswith('lmmse'):
  if method=='lmmse1':m[:,:-1]=False
  out=np.zeros_like(y[:,-1])
  for key in np.unique(m,axis=0):
   ids=np.flatnonzero((m==key).all(1));e,Q=eig(tuple(key))
   data=y[ids][:,key].reshape(len(ids),-1);vv=v[ids][:,key]
   fixed=np.ptp(vv,axis=1)<1.e-10
   if fixed.any():
    out[ids[fixed]]=(((data[fixed]@Q.conj())*e/(e+vv[fixed,-1:]))@Q[-16:].T)
   for k in np.flatnonzero(~fixed):
    R=(Q*e)@Q.conj().T
    out[ids[k]]=R[-16:]@np.linalg.solve(R+np.diag(vv[k].repeat(16)),data[k])
  return out
 z=np.fft.fft(y,32,axis=-1)/4
 p=abs(z)**2/v[:,:,None];L=m.sum(1,keepdims=True)
 a=((p*m[:,:,None]).sum(1)-.75*p[:,-1])/(L-.75)
 if method=='wiener':g=np.maximum(0,1-1.8/a.clip(1e-10))
 elif method=='sparse':g=expit((a-3)*.75*np.sqrt(L))*np.maximum(0,1-1/a.clip(1e-10))
 else:raise KeyError(method)
 return np.fft.ifft(z[:,-1]*g,axis=-1)[:,:16]*4
if __name__=='__main__':
 import scipy.io as sio,json
 fit()
 d=sio.loadmat(pool.parent/'stage3_fullspeed_data.mat',squeeze_me=True,struct_as_record=False)
 o={}
 for key in ['test_600','test_800']:
  X=d[key].X_noisy;Y=d[key].X_clean
  truth=Y[:,0,-1].astype(float)+1j*Y[:,1,-1]
  sig=(abs(truth)**2).reshape(-1,64).sum(-1);D={'sig':sig}
  for method in methods:
   err=predict(method,X)-truth
   D[method]=(abs(err)**2).reshape(-1,64).sum(-1)
   print(key,method,D[method].sum()/sig.sum())
  np.savez(ROOT/f'results/{key}_classical.npz',**D)
  o[key]={k:v.sum()/sig.sum() for k,v in D.items() if k!='sig'}
 (ROOT/'results/classical.json').write_text(json.dumps(o,indent=2))
