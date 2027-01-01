"""Correlated-noise counterexample, stationary CN AR(1), E|X|^2=1."""
import numpy as np,csv
rng=np.random.default_rng(981743)
cn=lambda:(rng.normal(size=200000)+1j*rng.normal(size=200000))/np.sqrt(2)
u,z,n0,n1=[cn() for i in range(4)]
with open('results/risk.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow('rho,sigma2,noise_corr,gain,clean,expected_clean,noisy,noise,excess,expected_cross'.split(','))
 for rho in [0,.7,.9,.98,.995,1.]:
  x=rho*u+np.sqrt(1-rho**2)*z
  for v in [.01,.1,1.]:
   c=u+np.sqrt(v)*n0
   for h in [0,.5]:
    n=np.sqrt(v)*(h*n0+np.sqrt(1-h*h)*n1)
    for a in [0,rho/(1+v),(rho+h*v)/(1+v),1.]:
     r=a*c-x
     clean=np.mean(abs(r)**2);noisy=np.mean(abs(r-n)**2);noise=np.mean(abs(n)**2)
     excess=noisy-clean-noise
     assert abs(excess+2*a*h*v)<.025
     w.writerow([rho,v,h,a,clean,1+a*a*(1+v)-2*a*rho,noisy,noise,excess,-2*a*h*v])

