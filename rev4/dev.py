from pathlib import Path as P
import json,subprocess,sys,time,os,hashlib
from gate import anchor,sha
def read(p):return json.loads(P(p).read_text(encoding='utf8'))
def run(*args):
 print(time.strftime('%F %T'),*args,flush=True)
 subprocess.run([sys.executable,'-B','-u',*args],check=True)
def train(a,i,r='1pct_360ep'):
 seed=53000+i
 if not a.startswith('A'):
  p=P(f'results/pretrain/pretrain_{a}_seed{seed}.json')
  if not p.exists():run('scripts/rev3_pretrain.py','--seed',str(seed),'--arm',a)
  d=read(p)
  assert d['arm']==a and d['checkpoint_sha256']==sha(d['checkpoint_path'])
  if i<5:
   ref=read(f'archive/rev3/results/pretrain/pretrain_B_seed{seed}.json')
   assert all(all(x[k]==y[k] for k in ('perm_sha256','mask_trace_sha256')) for x,y in zip(d['epoch_logs'],ref['epoch_logs']))
   if a=='B':
    print('B regression',d['final_component_sha256']==ref['final_component_sha256'],d['epoch_logs'][-1]['loss_total'],ref['epoch_logs'][-1]['loss_total'])
    assert abs(d['epoch_logs'][-1]['loss_total']/ref['epoch_logs'][-1]['loss_total']-1)<.03
 p=P(f'results/finetune/{a}_{r}_protoU_s{i}.json')
 if not p.exists():run('scripts/rev3_finetune.py','--seed_idx',str(i),'--arms',a,'--protocol','U','--regimes',r)
 d=read(p);assert all(sha(c['path'])==c['sha256'] for c in d['checkpoints'].values())
 assert d['batch_and_amp_accounting']['amp_overflow_skips']<.05*d['batch_and_amp_accounting']['executed_batches']
 return d['validation_summary']['best_composite']['nmse_all']
if __name__=='__main__':
 anchor()
 cfg=read('design.json')
 arms=cfg['arms']
 for part in [arms[:9],arms[9:]]:
  for i in cfg['devSeeds']:
   for a in part:
    print('VALIDATED',i,a,train(a,i),flush=True)
 print('DEV_PRIMARY_COMPLETE')

