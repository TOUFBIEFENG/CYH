from stage2 import ext,extra,train,read,sha,P,time,sys,run,subprocess,json,os
from extended import descriptor,run as link
from holdplan import design
from plan_confirm import calc
import numpy as np
lock=P('HOLDOUT_LOCK.json')
tag='rev4-tvt-pre-holdout-r2'
def git(*args):return subprocess.check_output(['git',*args],text=True).strip()
def fixed(path,obj):
 if path.exists():assert read(path)==obj
 else:path.write_text(json.dumps(obj,indent=2))
def prepare():
 assert 'STAGE3_COMPLETE' in P('logs/third.log').read_text()
 plan=calc()
 d=design(plan['seeds'],plan['shards'])
 d['primary']=plan['methods']
 fixed(P('results/training_commitment.json'),d)
 arms=[]
 for key in d['streams']:
  i=int(key)
  print(time.ctime(),'confirmation training',i,flush=True)
  for a in d['primary'][:4]:train(a,i)
  ext(i)
  sp=read(f'results/finetune/splits_manifest_s{i}.json')
  b=np.random.default_rng(51000+i).permutation(11000)[:110].reshape(-1,5)
  assert set(sp['1pct_train_seq_ids'])==set(b[:,:4].ravel()) and set(sp['1pct_val_seq_ids'])==set(b[:,4])
  records=[read(f'results/finetune/{a}_1pct_360ep_protoU_s{i}.json') for a in d['primary'][:4]]
  assert len({q['batch_and_amp_accounting']['skipped_rows_sha256'] for q in records})==1
  for q in records:assert set(q['budget_calib_best_composite']['calib_seq_ids_used'])<=set(b[:,4])
  arms.extend(descriptor(a,i) for a in d['primary'])
  for j,a in enumerate(d['primary'][:3]+['A_shared']):
   regime='5pct_100ep' if j<3 else '100pct_85ep'
   extra(a,i,regime)
   row=descriptor(a,i,r=regime)
   row['name']=a+('_5pct' if j<3 else '_full')+f'_fused_s{i}'
   arms.append(row)
 ref=P('D:/otfs_jepa_hsr_clean/weights/stage15_5f_sup_best.pt')
 assert sha(ref)=='7f4649bcf71d4b63c7f6e6b06ce61014b099f42c38606b570406ed98c7338b06'
 d['reference']=dict(name='ref_sup_fixed',path=str(ref),sha=sha(ref),seed=-1,mode='fused',sigma=.00038761517498642206,kind='jepa',rule='historical')
 d['arms']=arms
 d['planning_hash']=sha('results/proposed_confirmation.json')
 d['cov']=sha('results/cov.npy')
 d['jobs']=[]
 for j,shard in enumerate(d['shards']):
  a=[x for x in arms if not shard['ood'] or x['name'].rsplit('_fused_s',1)[0] in d['primary']]
  for k in range(0,len(a),20):
   batch=a[k:k+20]+([d['reference']] if not k else [])
   d['jobs'].append(dict(job=f'blind{j:02d}part{k//20:02d}',shard=j,arms=[r['name'] for r in batch]))
 fixed(lock,d)
 print('PREPARED',sha(lock),flush=True)
def verify(d):
 assert git('rev-parse','HEAD')==git('rev-parse',tag+'^{commit}')
 assert not git('status','--porcelain','--untracked-files=no')
 assert sha('results/cov.npy')==d['cov']
 for a in d['arms']+[d['reference']]:
  assert sha(a['path'])==a['sha']
  if a['name'].startswith('NAF'):
   obj=read(a['path']);assert sha(obj['weights'])==obj['sha']
def offline():
 from score import score,sio
 d=read(lock);verify(d)
 score(sio.loadmat('results/holdout.mat',squeeze_me=True,struct_as_record=False),d['arms'],'results/independent')
def evaluate():
 d=read(lock);verify(d)
 seeds=d['others']
 if not P('results/holdout.mat').exists():
  with open('logs/holdgen.log','x') as f:
   subprocess.run(['C:/MATLAB/bin/matlab.exe','-wait','-batch',f"""addpath('scripts');make_holdout('results/holdout.mat',2400,{seeds['offline600']},{seeds['offline800']})"""],check=True,stdout=f,stderr=f,creationflags=subprocess.CREATE_NO_WINDOW)
 fixed(P('results/holdout_hash.json'),{'hash':sha('results/holdout.mat')})
 run('confirm.py','offline')
 byname={a['name']:a for a in d['arms']+[d['reference']]}
 for j,t in enumerate(d['jobs']):
  print(time.ctime(),j+1,len(d['jobs']),flush=True)
  link(t['job'],[byname[n] for n in t['arms']],**d['shards'][t['shard']])
 verify(d)
 fixed(P('results/complete.json'),dict(config=sha(lock),jobs=len(d['jobs'])))
 print('ALL_CHECKED',flush=True)
if __name__=='__main__':
 if 'wait' in sys.argv:
  while 'STAGE3_COMPLETE' not in P('logs/third.log').read_text(errors='replace'):
   if 'Traceback' in P('logs/third.err').read_text(errors='replace'):raise RuntimeError('Review stage 3')
   time.sleep(60)
 {'wait':prepare,'prepare':prepare,'offline':offline,'evaluate':evaluate}[sys.argv[1]]()
