import json,os,sys,subprocess,csv,hashlib,time,numpy as np
from pathlib import Path as P
from functools import lru_cache
import scipy.io as sio
from gate import sha,old
sys.path.insert(0,'scripts')
from classical import methods,predict,pool
read=lambda p:json.loads(P(p).read_text())
@lru_cache(None)
def training():return sio.loadmat(pool.parent/'stage3_fullspeed_data.mat',variable_names=['train'],squeeze_me=True,struct_as_record=False)['train']
def validation(i,pct=1):
 d=training()
 ids=np.sort(np.random.default_rng(51000+i).permutation(11000)[:110*pct].reshape(-1,5)[:,4])
 r=(4*ids[:,None]+np.arange(4)).ravel()
 x=d.X_noisy[r]
 y=d.X_clean[r,0,-1]+1j*d.X_clean[r,1,-1]
 snr=d.meta[r[::4],1]
 k=np.where(snr>=22)[0]
 if len(k)<6:k=np.argsort(snr)[-max(4,round(len(snr)*.35)):]
 return x,y,(4*k[:,None]+np.arange(4)).ravel()
def descriptor(a,i,mode='fused',base=P('.'),r='1pct_360ep',suffix=''):
 name=f'{a}_{mode}_s{i}'+suffix
 if a in methods:
  pt=P('results')/f'{a}.json'
  if not pt.exists():pt.write_text(json.dumps(dict(type='classical',method=a,cov=sha('results/cov.npy'))))
  x,y,k=validation(i)
  diff=abs(y-predict(a,x))**2
  h=sha(pt);q=diff[k].mean()
  kind='adapter'
 elif a.startswith('NAF'):
  pt=P(f'results/naf/{a}_s{i}.json')
  d=read(pt);h=sha(pt);q=d['sigma'];kind='adapter'
 else:
  d=read(base/f'results/finetune/{a}_{r}_protoU_s{i}.json')
  rec=d['checkpoints']['best_composite']
  pt=P(rec['path']);h=rec['sha256'];q=d['budget_calib_best_composite']['sigma2_budget']
  kind='jepa'
 assert sha(pt)==h
 return dict(name=name,seed=i,path=str(pt.resolve()),sha=h,sigma=float(q),kind=kind,mode=mode,rule='budget_validation')
def run(job,arms,offset=0,counts=(20,20,40,20,20,20),snr=-1,**kw):
 assert job.isidentifier() and len({a['name'] for a in arms})==len(arms)
 cfg=dict(kernel='3801d7c85c64b16dc12c9bcae01d352c36c801dbc0eb949f76b38aef14a696b4',arms=arms,offset=offset,counts=list(counts),snr=snr,**kw)
 path=P('work')/(job+'.json')
 res=P('results/link')/job
 if path.exists():assert read(path)==cfg
 else:path.write_text(json.dumps(cfg,indent=2))
 if not (res/'r4_bg2_part4.json').is_file():
  print(time.ctime(),job,len(arms),'arms',flush=True)
  with open(f'logs/{job}.log','x') as f:
   subprocess.run(['C:/MATLAB/bin/matlab.exe','-wait','-batch',f"addpath('scripts');r4_extended('{job}')"],check=True,stdout=f,stderr=f,creationflags=subprocess.CREATE_NO_WINDOW)
 j=read(res/'r4_bg2_part4.json')
 assert j['arm_keys']==[a['name'] for a in arms]
 with open(res/'r4_bg2_part4_per_tb.csv') as f:
  seen=set()
  for row in csv.DictReader(f):
   k=tuple(row[k] for k in ['scene_id','traj_id','tb_id','method'])
   assert k not in seen
   seen.add(k)
  assert len(seen)==sum(counts)*16*len(arms)
 for l in (res/'r4_bg2_part4_worker_audit.jsonl').read_text().splitlines():
  e=json.loads(l);assert e['verified_match'] and e['sha256']==e['expected_sha256']
 from audit_links import check
 check(job,False)
 print(job,'complete',flush=True)
 return j
if __name__=='__main__':
 args=[descriptor(a,0,'raw' if a=='raw' else 'net') for a in methods]+[descriptor('sparse',0)]+[descriptor(a,0,mode,old) for a in ['A_shared','B'] for mode in ['fused','net']]
 run(sys.argv[1],args)

