function tr=r4_ood(p,L,v)
% Independent stress family. Four occupied delays plus asymmetric counter-Doppler.
dt=(p.M*p.N+p.Ncp)/(p.M*p.N);
power=[.34;.19;.18;.12;.17];
c=@() sqrt(power/2).*(randn(5,1)+1j*randn(5,1));
h=c(); k=(v/3.6)*4e9/3e8/937.5*[1;.55;-.32;-.8;-1];
k=k+.08*randn(5,1);
tr=cell(L,1);
for t=1:L
 if t>1
  h=.96*h.*exp(2i*pi*dt*k)+sqrt(1-.96^2)*c();
 end
 he=h;
 if t>=26 && t<=35, he(1)=he(1)*.05;end
 ch=struct('P',5,'l',[0;1;2;3;0],'h',he,'k',k,'nu',k*p.dopp_res,'tau',[0;1;2;3;0]*p.delay_res,'pow',power);
 tr{t}=ch;
end
end
