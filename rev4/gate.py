from pathlib import Path as P
import json,hashlib,subprocess,shutil,sys,csv
old=P('D:/otfs_jepa_v2_rev3_dejepa')
def sha(p):return hashlib.sha256(P(p).read_bytes()).hexdigest()
def check():
 for name,head in zip(['hsr_clean','v2_exp','v2_rev1','v2_rev2','v2_rev3_dejepa'],['49aa9b3','b624152','5c9591b','09fdccd','f4778f3']):
  git=lambda *a:subprocess.check_output(['git','--no-optional-locks','-C',f'D:/otfs_jepa_{name}',*a],text=True).strip()
  assert git('rev-parse','HEAD').startswith(head)
  st=git('status','--short')
  print(name,head,st)
  if head!='f4778f3':assert not st
 m=json.loads((old/'REV3_ARTIFACT_SHA256_MANIFEST.json').read_text())
 assert len(m['files'])==1161
 for fn,d in m['files'].items():
  p=old/fn;assert sha(p)==d['sha256'],fn
  b=P('archive/rev3')/fn
  if not b.exists():
   b.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,b)
  assert sha(b)==d['sha256']
 f='REV3_ARTIFACT_SHA256_MANIFEST.json'
 if not (P('archive/rev3')/f).exists():shutil.copyfile(old/f,P('archive/rev3')/f)
 for k,v in m['external_frozen_dependencies_sha256'].items():
  if isinstance(v,dict):
   for n,w in v.items():assert sha(P('D:/otfs_jepa_v2_rev1/checkpoints/de_jepa_interface')/n)==w
  else:
   assert any(p.is_file() and sha(p)==v for p in [P('D:/otfs_jepa_v2_exp/data')/k,P('D:/otfs_jepa_hsr_clean/weights')/k,P('D:/otfs_jepa_hsr_clean/src/kernels')/k])
 print('1161 verified, local second copy verified')
def anchor():
 def rows(p):
  with open(p,encoding='utf-8-sig') as f:return {(r['method'],r['scene_id'],r['traj_id'],r['tb_id']):r for r in csv.DictReader(f) if r['method'] in ['ref_sup_fixed','B_U_s0','A_shared_U_s0']}
 f='results/bg2/rev3_bg2_part1_per_tb.csv'
 x=rows(old/f);y=rows(f)
 assert x.keys()==y.keys() and len(x)==6720
 bad=[k for k in x if x[k]!=y[k]]
 print('anchor differences',len(bad),bad[:4]);assert not bad
if __name__=='__main__':(anchor if 'anchor' in sys.argv else check)()
