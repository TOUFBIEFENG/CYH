"""Stress calibration, not distribution-free. Critical values from a shifted negative chi-square(1)."""
from inference import *
def trial(n,seed):
 rng=np.random.default_rng(seed)
 return np.hstack([z.mean(1)/z.std(1)*np.sqrt(n) for z in [1-rng.normal(size=(10000,n))**2 for _ in range(40)]])
def critical(n):
 return json.loads(P('skew_limit.json').read_text())[str(n)]['cut']
if __name__=='__main__':
 out={}
 for n in [12,16,20,24,32,48]:
  z=trial(n,92488+n)
  c=float(np.ceil(np.quantile(z,.995)*10)/10)
  val=trial(n,71799+n)
  out[n]=dict(cut=c,independent_null=float((val>c).mean()))
 print(out)
 assert all(x['independent_null']<.007 for x in out.values())
 P('skew_limit.json').write_text(json.dumps(out,indent=2))
