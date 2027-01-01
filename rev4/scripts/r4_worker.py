from rev3_gpu_worker import *
from rev3_gpu_worker import main as legacy
from classical import predict
from pathlib import Path
import hashlib
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def adapter(w,path,h):
 raw,p,_=read_and_verify_bytes(path,h,w,'adapter',False)
 cfg=json.loads(raw)
 z=sio.loadmat(w/'gpu_tx_pack.mat')['X_jepa_all'].reshape(-1,4,5,16)
 if cfg['type']=='classical':
  if cfg['method'].startswith('lmmse'):assert digest(w.parents[1]/'results/cov.npy')==cfg['cov']
  u=predict(cfg['method'],z)
 elif cfg['type']=='naf':
  from naf import infer
  u=infer(cfg,z)
 else:raise ValueError(cfg)
 assert np.isfinite(u).all()
 sio.savemat(w/'gpu_jepa_out.mat',dict(U_jepa_gpu_r=u.real.reshape(-1,4,16),U_jepa_gpu_i=u.imag.reshape(-1,4,16)))
def run(w):
 print('READY',flush=True)
 for line in sys.stdin:
  req=line.strip()
  if req=='quit':break
  if not req:continue
  k,path,h=req.split('|')
  tx,rx=('gpu_fuse_pack.mat','gpu_mrc_out.mat') if k=='mrc_fixed' else ('gpu_tx_pack.mat','gpu_jepa_out.mat')
  inp=digest(w/tx)
  if k=='mrc_fixed':run_stage_mrc_fixed(str(w),path,h)
  elif k=='jepa':run_stage_jepa(str(w),path,h)
  elif k=='adapter':adapter(w,path,h)
  else:raise ValueError(k)
  with (w/'io.jsonl').open('a') as f:f.write(json.dumps([k,h,inp,digest(w/rx)])+'\n')
  print('DONE',flush=True)
if __name__=='__main__':run(Path(sys.argv[1]).resolve())

