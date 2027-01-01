import hashlib,json
def code(s):
 return int(hashlib.sha256(('TVT-Rev4-fixed-holdout-v1/'+s).encode()).hexdigest()[:12],16)
def design(n,k):
 assert n in (20,24,32,48) and k in (4,8,16)
 def streams(i):
  return dict(split=51000+i,train=52000+i,init=53000+i,perm=53101+i,mask=53202+i,aug=53303+i,sig=53404+i,ft_aug=52777+i,ft_perm=52888+i,other=8453000+i,diag=62999+i)
 used={v for i in range(5) for v in streams(i).values()}
 runs={}
 for i in sorted(range(3700,4999),key=lambda i:code('train'+str(i))):
  if used.intersection(streams(i).values()):continue
  used.update(streams(i).values())
  runs[str(i)]=streams(i)
  if len(runs)==n:break
 assert len(runs)==n
 jobs=[]
 for j in range(k+4):
  offset=1000000000+j*10000000+code('offset'+str(j))%1000000
  counts=[10,20,40,20,20,20] if j<k else [20]*6
  for sc,m in enumerate(counts,1):
   for tr in range(1,m+1):
    values=[offset+v+sc*1000+tr for v in (31000000,32000000)]
    values.extend(offset+202615500+sc*100000+tr*100+f for f in range(1,69))
    values.extend(offset+420000000+sc*100000+tr*1000+f*10+r for f in range(1,17) for r in range(1,5))
    assert not used.intersection(values) and len(values)==len(set(values)) and max(values)<2**32
    used.update(values)
  jobs.append(dict(offset=offset,counts=counts,ood=j>=k))
 fresh={s:2000000000+code(s)%1000000000 for s in ['offline600','offline800','boot','safety']}
 assert len(set(fresh.values()))==len(fresh) and used.isdisjoint(fresh.values())
 return dict(streams=runs,shards=jobs,others=fresh)
if __name__=='__main__':
 for n in (20,24,32,48):
  for k in (4,8,16):design(n,k)
 print('stream checks passed')
