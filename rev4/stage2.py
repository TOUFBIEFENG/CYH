from dev import *
from links import descriptor,methods,validation,predict,run as link
import numpy as np
def choose():
 v={}
 for a in ['P','I','M','M_tf','NAFalign','NAFlast','NAFmean']+methods:
  scores=[]
  for i in range(5):
   if a in methods:
    x,y,k=validation(i)
    val=np.sum(abs(predict(a,x)-y)**2)/np.sum(abs(y)**2)
   elif a.startswith('NAF'):
    val=read(f'results/naf/{a}_s{i}.json')['val']
   else:val=read(f'results/finetune/{a}_1pct_360ep_protoU_s{i}.json')['validation_summary']['best_composite']['nmse_all']
   scores.append(float(val))
  v[a]=scores
 def best(names):return min(names,key=lambda n:(np.mean(v[n]),n))
 obj=dict(M=best(['M','M_tf']),S=best(['P','I']),W=best(methods),L=best(['NAFalign','NAFlast','NAFmean']),validation=v)
 p=P('results/dev_choice.json')
 if p.exists():assert obj==read(p)
 else:p.write_text(json.dumps(obj,indent=2))
 print('SELECTION',obj,flush=True)
 return obj
def extra(a,i,r):
 p=P(f'results/finetune/{a}_{r}_protoU_s{i}.json')
 if not p.exists():run('scripts/extra_ft.py','--seed_idx',str(i),'--arms',a,'--protocol','U','--regimes',r)
 d=read(p)
 assert all(sha(c['path'])==c['sha256'] for c in d['checkpoints'].values())
 assert not set(d['train_ids'])&set(d['val_ids'])
def ext(i):
 if not P(f'results/naf/NAFalign_s{i}.json').exists():run('scripts/naf.py',str(i))
def main():
 assert all(P(f'results/finetune/{a}_1pct_360ep_protoU_s{i}.json').exists() for i in range(5) for a in read('design.json')['arms'])
 for i in range(5):ext(i)
 c=choose()
 run('score.py')
 core=['A_shared','B',c['M'],c['S']]
 for i in range(5):
  names=core+[c['L'],c['W'],'M_mix','Shuffle','Order','Uniform']
  arms=[descriptor(a,i) for a in names]+[descriptor(a,i,mode) for a in core+[c['L'],c['W']] for mode in ['net','net_fixed','fused_fixed','common','common_fixed']]
  for j in range(0,len(arms),20):link(f'dev{i}part{j//20}',arms[j:j+20])
 for r in ['1pct_120ep','5pct_100ep','1pct_720ep','2pct_220ep','10pct_90ep','25pct_85ep','100pct_85ep']:
  for i in range(5):
   for a in core[:3]:extra(a,i,r)
 for i in range(5):
  a=[descriptor(q,i,r='5pct_100ep',suffix='_5pct') for q in core[:3]]+[descriptor('A_shared',i,r='100pct_85ep',suffix='_full')]
  link(f'devbudget{i}',a)
 print('STAGE2_COMPLETE',flush=True)
if __name__=='__main__':
 if 'wait' in sys.argv:
  while 'DEV_PRIMARY_COMPLETE' not in P('logs/dev.log').read_text(errors='replace'):
   if 'Traceback' in P('logs/dev.err').read_text(errors='replace'):raise RuntimeError('Development failed; review before restart')
   time.sleep(30)
 main()

