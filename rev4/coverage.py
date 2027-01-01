"""Exact null paired exchangeability simulation of crossed seed x trajectory design."""
from inference import *
from scipy.stats import norm
def test(n,N,trials=3000):
 # linearized paired null. Include Gaussian, skew, and sparse retransmission noise
 # Bootstrap variance analytically for t bound (actual minimum can only reduce false positives).
 rng=np.random.default_rng(78319+n+N)
 out={}
 for form in ['gaussian','skew','sparse','reverse','mixed']:
  from skew_guard import critical
  cut=critical(n)
  errors=[]
  for _ in range(trials):
   a=rng.normal(size=(n,1)); b=rng.normal(size=(1,N)); e=rng.normal(size=(n,N))
   v=a+b+3*e
   if form=='skew':v=(1-a*a)+b+e
   if form in ('sparse','reverse'):v=((rng.random((n,N))<.04)*rng.choice([-1,1],size=(n,N)))+a*.02+b*.02
   if form=='reverse':v=-v
   if form=='mixed':v=a*b+e
   # law total variance for two independent sets of multinomial counts
   var=v.mean(1).var()/n
   for g in np.split(v,[N//5,3*N//5,4*N//5],axis=1):
    q=g-g.mean(1,keepdims=True)
    var+=(q.mean(0)**2+(q*q).mean(0)/n-q.mean(0)**2/n).sum()/N**2
   errors.append(v.mean()>max(t.ppf(1-.05/6,n-1)*np.sqrt(var),cut*v.mean(1).std()/np.sqrt(n)))
  out[form]=float(np.mean(errors))
 return out
if __name__=='__main__':
 d={f'{n}x{m}':test(n,m) for n,m in [(20,400),(48,400),(20,1600),(48,1600)]}
 print(d)
 P('results/coverage_guard.json').write_text(json.dumps(d,indent=2))
