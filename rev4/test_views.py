import sys,torch,numpy as np
sys.path.insert(0,'scripts')
from views import Views
from rev3_common import UNLABELED_BIN,phys_augment_gen
torch.set_num_threads(1)
mm=np.memmap(str(UNLABELED_BIN),mode='r',dtype='f4',shape=(320000,4,5,16))
class Echo:
 def forward_fh(self,z):
  self.z=z
  return z,None
net=Echo()
def head(f,h):
 assert ((f[:,:2]*(1-f[:,3:4]))==0).all()
 return f[:,:2]
for a in 'B P I M M_mix M_tf Order Uniform Shuffle'.split():
 v=Views(a,53000,mm)
 v.epoch(1,625,'cpu')
 v.params=[]
 raw=torch.tensor(mm[:512]); x=phys_augment_gen(raw,torch.Generator(),tracker=v)
 for i in range(10):
  loss=v.compute(x,raw,np.arange(512),i,1 if i%3==0 else -1,2 if i%2 else -1,10**(3*x[:,2,4,0]-3),net,head)
  assert torch.isfinite(loss)
 assert v.stats[:,0].sum()==15
 print(a,'ok')

