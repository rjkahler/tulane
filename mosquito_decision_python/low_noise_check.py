import numpy as np
from scipy.optimize import brentq
k=0.25; y0=2.5; r_hit=0.5; h=2.5; beta=5.0; dt=0.01
rng=np.random.default_rng(7)
c1=np.array([0,y0-h]); c2=np.array([0,y0+h])
def pull(x,c):
    d=x-c; r=np.sqrt((d*d).sum(1))+1e-12
    return -k*np.exp(-k*r)[:,None]*d/r[:,None]
xc=brentq(lambda X: X**2-k*h**2*np.sqrt(X**2+h**2),1e-6,1e3)
print("x_c =",round(xc,2))
K=300
for sd in (0.2,0.05,0.01,0.002,0.0005):
    x=np.tile([5.,y0],(K,1)); alive=np.ones(K,bool); ch=np.zeros(K,int)
    lastx=np.full(K,np.nan); prev=np.zeros(K); tdone=np.full(K,np.nan)
    for i in range(int(200/dt)):
        if not alive.any(): break
        xn=x+dt*beta*(pull(x,c1)+pull(x,c2))+sd*np.sqrt(dt)*rng.standard_normal((K,2))
        x=np.where(alive[:,None],xn,x)
        s=np.sign(x[:,1]-y0); cross=alive&(prev!=0)&(s!=prev); lastx[cross]=x[cross,0]; prev=np.where(alive,s,prev)
        h2=alive&(np.linalg.norm(x-c2,axis=1)<r_hit); h1=alive&(np.linalg.norm(x-c1,axis=1)<r_hit)
        ch[h2]=1; ch[h1]=-1; tdone[h1|h2]=i*dt; alive&=~(h1|h2)
    print(f"sd={sd}: P_up={(ch==1).mean():.2f} unfinished(t<=200)={(ch==0).mean():.2f} median x_commit={np.nanmedian(lastx):.2f} median arrival time={np.nanmedian(tdone):.1f}")
# exact-midline noise-free
x=np.array([[5.,y0]]); 
for i in range(int(200/dt)):
    x=x+dt*beta*(pull(x,c1)+pull(x,c2))
print("noise-free, exact midline start, position at t=200:",np.round(x[0],3))
