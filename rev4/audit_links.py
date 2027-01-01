"""Independent TB/trajectory and CRC, per-frame energy, audit provenance checks."""
import json,csv,collections,sys
from pathlib import Path as P
from gate import sha
import numpy as np
def rows(p):
 with open(p,encoding='utf-8-sig') as f:yield from csv.DictReader(f)
def check(job,show=True):
 root=P('results/link')/job
 cfg=json.loads((P('work')/(job+'.json')).read_text())
 read=lambda f:root/('r4_bg2_part4'+f)
 j=json.loads(read('.json').read_text())
 allowed={a['sha'] for a in cfg['arms']}|{cfg['kernel']}
 seen=set()
 for line in read('_worker_audit.jsonl').read_text().splitlines():
  r=json.loads(line)
  assert r['verified_match'] and r['sha256']==r['expected_sha256'] and r['sha256'] in allowed
  if r['sha256'] not in seen:assert r['sha256']==sha(r['abs_path'])
  seen.add(r['sha256'])
 key=lambda r:(r['method'],int(r['scene_id']),int(r['traj_id']))
 T={};frames=collections.defaultdict(list);F=collections.defaultdict(list)
 for r in rows(root/'frames.csv'):
  a=r['method'];sc=int(r['scene'])
  k=(a,sc,int(r['tr']),int(r['tb']))
  assert float(r['pilotgap'])<1e-9
  frames[k].append(tuple(int(r[x]) for x in ('r','frame','crc','ok')))
  if 2<=sc<=5 and r['r']=='1':
   F[a].append([float(r[k]) for k in ['energy','raw','net','fused','empty','falsepaths','strong','miss','errors','bits','ok','pilotgap']])
 for r in rows(read('_per_trajectory.csv')):
  k=key(r);assert k not in T;T[k]=[int(r['S']),int(r['Q'])]
 S=collections.defaultdict(lambda:[0,0]);errors=[];idx=set()
 for r in rows(read('_per_tb.csv')):
  k=key(r);tb=int(r['tb_id']);z=k+(tb,);assert z not in idx;idx.add(z)
  n,c,s,u,t,e=[int(r[q]) for q in ['n_tx','crc_ok','delivered','init_ok','start_frame','end_frame']]
  assert n in range(1,5) and s<=c and (n==4 or c) and u==int(n==1 and s) and e==t+4*(n-1)
  assert t==5+(tb-1)%4+16*((tb-1)//4)
  assert frames.pop(z)==[(o+1,t+4*o,c if o+1==n else 0,s if o+1==n else 0) for o in range(n)]
  S[k][0]+=s;S[k][1]+=n
  if c>s:errors.append(z)
 assert S==T and not frames and len(idx)==len(T)*16==16*len(cfg['arms'])*sum(cfg['counts'])
 obj={}
 for a in j['arm_keys']:
  energy,raw,net,fused,empty,false,strong,miss,err,bits,ok,_=np.array(F[a]).sum(0)
  se=[]
  for scs in [range(2,6),[6]]:
   s,q=np.array([v for k,v in T.items() if k[0]==a and k[1] in scs]).sum(0)
   se.append(1760*s/1027/q)
  assert abs(se[0]-j['pool4_1600tb'][a]['se_cp_pooled'])<1e-11
  obj[a]=dict(se4=se[0],se500=se[1],net_nmse=net/energy,fused_nmse=fused/energy,empty_fp=false/max(empty,1),strong_miss=miss/max(strong,1),ber=err/bits,bler=1-ok/len(F[a]),pilot_gap_max=float(np.array(F[a])[:,-1].max()))
  if show:print(a,*[round(float(x),6) for x in obj[a].values()])
 (root/'verified.json').write_text(json.dumps(dict(metrics=obj,crc_false=errors,ntb=len(idx)),indent=2))
 if show:print(len(idx),'TB verified',len(errors),'false ACK')
 return obj
if __name__=='__main__':
 for name in sys.argv[1:]:check(name)

