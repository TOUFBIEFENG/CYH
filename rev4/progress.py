from pathlib import Path as P
import time,shutil,json
print(time.ctime(),round(shutil.disk_usage('.').free/1e9,2),'GB free')
for t in ['dev','second','third','confirm']:
 p=P('logs')/(t+'.log')
 if p.exists():print(t,p.read_text(errors='replace').strip().splitlines()[-1:] or 'waiting')
for p in P('logs').glob('*.err'):
 if p.stat().st_size:print('Review',p,p.read_text(errors='replace')[-380:])
for path,pat in [('pretrain','*.json'),('finetune','*protoU_s*.json'),('link','*/r4_bg2_part4.json'),('naf','NAFlast*.json'),('stress','*.npz')]:
 print(path,len(list((P('results')/path).glob(pat))))

