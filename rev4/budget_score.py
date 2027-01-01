from score import *
c=read('results/dev_choice.json')
if 'sensitivity' in sys.argv:
 jobs=[descriptor(a,i) for i in range(5) for a in 'BXfull PXfull IXfull MXfull B8k B40k B8k20 B40k20'.split()]
else:
 jobs=[descriptor(a,i,r=r,suffix='_'+r) for r in ['1pct_120ep','5pct_100ep','1pct_720ep','2pct_220ep','10pct_90ep','25pct_85ep','100pct_85ep'] for i in range(5) for a in ['A_shared','B',c['M']]]
 jobs.extend(descriptor(a,i) for a in ('NAFmean','NAFlast','NAFalign') for i in range(5))
score(devdata(),jobs,'results/offline/extra')

