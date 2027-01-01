from stage2 import extra,run,read,P,sys,time,sha
from extended import descriptor,run as link
from audit_links import check
import numpy as np
def main():
 c=read('results/dev_choice.json')
 core=['A_shared','B',c['M'],c['W']]
 for i in range(5):
  for j in [0,20]:check(f'dev{i}part{j//20}',False)
  check(f'devbudget{i}',False)
 run('stress.py')
 run('budget_score.py')
 for a in 'BXfull PXfull IXfull MXfull B8k B40k B8k20 B40k20'.split():
  for i in range(5):
   seed=53000+i
   p=P(f'results/pretrain/pretrain_{a}_seed{seed}.json')
   if not p.exists():run('scripts/sensitivity.py','--arm',a,'--seed',str(seed))
   d=read(p);assert d['checkpoint_sha256']==sha(d['checkpoint_path'])
   extra(a,i,'1pct_360ep')
 run('budget_score.py','sensitivity')
 # Screen all six environments across the full SNR range on matched trajectories.
 # Small development sweep; no inference on training population from one seed.
 arms=[descriptor(a,0) for a in core]
 for j,s in enumerate([4,6,8,10,11.5,13,14,16,18,21,24,27,30]):
  link(f'snr{j}',arms,offset=60000000,counts=[4,4,8,4,4,4],snr=s)
 for i in range(5):
  link(f'dev_ood{i}',[descriptor(a,i) for a in core],offset=71000000,ood=True)
 for flag in [False,True]:
  for b in [-6,-3,-1,1,3,6,'est']:
   link('bias'+str(int(flag))+str(b).replace('-','neg'),arms,offset=62000000,counts=[5,5,10,5,5,5],frontonly=flag,**({'estimate':True} if b=='est' else {'bias':b}))
 print('STAGE3_COMPLETE',flush=True)
if __name__=='__main__':
 if 'wait' in sys.argv:
  while 'STAGE2_COMPLETE' not in P('logs/second.log').read_text(errors='replace'):
   if 'Traceback' in P('logs/second.err').read_text(errors='replace'):raise RuntimeError('Review stage 2')
   time.sleep(60)
 main()

