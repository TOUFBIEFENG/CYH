"""Paired controls, complex convention E|N|^2=v; no OTA claims."""
from score import *
import csv
def simulate(n,seed,v=500,snr=13,rho=.98,case='full',bias=0,history=5):
 rng=np.random.default_rng(seed)
 cn=lambda shape:(rng.normal(size=shape)+1j*rng.normal(size=shape))/np.sqrt(2)
 k=rng.uniform(-1,1,(n,4))*v/3.6*4e9/3e8/937.5
 k[:,0]=v/3.6*4e9/3e8/937.5;k[:,1]=-k[:,0]
 if case=='cfo':k+=1.75
 if case=='static':k*=0;rho=1
 h=cn((n,4,5))*np.sqrt(np.array([.55,.22,.15,.08]))[None,:,None]
 if case=='single':h[:,1:]=0
 if case=='two':h[:,2:]=0
 for i in range(1,5):
  h[:,:,i]=rho*h[:,:,i-1]*np.exp(2j*np.pi*k*1027/1024)+np.sqrt(1-rho**2)*h[:,:,i]
 if case=='drop':h[:,0,4]*=.03
 if case=='recovery':h[:,0,2:4]*=.03
 clean=h[:,:,:,None]*np.exp(2j*np.pi*k[:,:,None,None]*(np.arange(16)/16+32/1024))/4
 if case=='delaymix':clean=.8*clean+.2*np.roll(clean,1,axis=1)
 noise=cn(clean.shape)
 if case=='colored':
  for t in range(1,5):noise[:,:,t]=.75*noise[:,:,t-1]+np.sqrt(1-.75**2)*noise[:,:,t]
 sd=10**(-(snr+10)/20)
 x=clean+noise*sd
 mask=np.ones(5);mask[:5-history]=0
 if case=='missing':mask[[0,2]]=0
 x*=mask[None,None,:,None]
 if bias=='est':
  spec=np.fft.fft(x,norm='ortho',axis=-1)
  est=np.sqrt((abs(spec[:,:,:,5:12])**2).sum((1,2,3),keepdims=True)/(4*7*mask.sum()))
 else:est=sd*10**(-bias/20)
 z=np.stack([x.real,x.imag,np.broadcast_to((np.log10(est)+1.5)/1.5,x.shape),np.broadcast_to(mask[None,None,:,None],x.shape)],axis=2)
 past=clean[:,:,3];cur=clean[:,:,4]
 corr=(past.conj()*cur).sum(-1)
 aligned=past*np.exp(1j*np.angle(corr))[:,:,None]
 diag=np.stack([(abs(cur-past)**2).mean((1,2))/sd**2,(abs(cur-aligned)**2).mean((1,2))/sd**2,
   abs(corr.sum(1))/np.sqrt((abs(past)**2).sum((1,2))*(abs(cur)**2).sum((1,2)))])
 return z.astype('f4').reshape(-1,4,5,16),cur.reshape(-1,16),diag
def main():
 c=read('results/dev_choice.json')
 arms=[descriptor(a,i) for i in range(5) for a in ['A_shared','B','P','I',c['M'],c['L']]]+[descriptor(m,0) for m in methods]
 conditions=[dict(v=v,snr=s) for v in (0,200,350,400,500,600,800) for s in (4,6,8,10,11.5,13,14,16,18,21,24,27,30)]
 conditions+=[dict(rho=r,snr=s) for r in (1,.995,.98,.9,.7,0) for s in (6,13,24)]
 conditions+=[dict(case=k,bias=b) for k in ('full','cfo','single','two','drop','recovery','delaymix','colored','missing','static') for b in (0,1,-1,3,-3,6,-6,'est')]
 conditions+=[dict(history=h) for h in range(1,6)]
 path=P('results/stress');path.mkdir(exist_ok=True)
 for j,kw in enumerate(conditions):
  q=path/f'case{j}.npz'
  if q.exists():continue
  x,y,diag=simulate(256,751803,**kw)
  out={'innovation':diag,'condition':json.dumps(kw),'signal':np.square(abs(y)).reshape(-1,64).sum(1)}
  for a in arms:out[a['name']]=energy(run_model(a,x),y)['err']
  np.savez(q,**out);print(j,kw,flush=True)
 with open(path/'summary.csv','w',newline='') as f:
  w=csv.writer(f);w.writerow(['id','condition','method','nmse','innovation_ratio','aligned_innovation','abs_correlation'])
  for j,kw in enumerate(conditions):
   with np.load(path/f'case{j}.npz') as d:
    for a in arms:w.writerow([j,json.dumps(kw),a['name'],d[a['name']].sum()/d['signal'].sum(),*d['innovation'].mean(1)])
if __name__=='__main__':main()

