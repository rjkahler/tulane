import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq
y0=2.5; r_hit=0.5; dt=0.01
BLUE="#257de0"; ORANGE="#f47230"; INK="#191919"; MUTE="#666666"; GRID="#e6e6e6"; GRAY="#9c9c9c"

def run(h,sd,beta,k,mu,K,rng,keep=False,tmax=200):
    c1=np.array([0,y0-h]); c2=np.array([0,y0+h])
    def pull(x,c):
        d=x-c; r=np.sqrt((d*d).sum(1))+1e-12
        return -k*np.exp(-k*r)[:,None]*d/r[:,None]
    x=np.tile([5.,y0],(K,1)); alive=np.ones(K,bool); ch=np.zeros(K,int); died=np.zeros(K,bool)
    tend=np.full(K,np.nan); traj=[x.copy()]; aliv=[alive.copy()]
    pdie=1-np.exp(-mu*dt)
    for i in range(int(tmax/dt)):
        if not alive.any(): break
        xn=x+dt*beta*(pull(x,c1)+pull(x,c2))+sd*np.sqrt(dt)*rng.standard_normal((K,2))
        x=np.where(alive[:,None],xn,x)
        h2=alive&(np.linalg.norm(x-c2,axis=1)<r_hit); h1=alive&(np.linalg.norm(x-c1,axis=1)<r_hit)
        ch[h2]=1; ch[h1]=-1; tend[h1|h2]=i*dt; alive&=~(h1|h2)
        dead=alive&(rng.random(K)<pdie)       # killed before reaching a house
        died|=dead; tend[dead]=i*dt; alive&=~dead
        if keep: traj.append(x.copy()); aliv.append(alive.copy())
    out=dict(ch=ch,died=died,tend=tend)
    if keep: out["T"]=np.array(traj); out["A"]=np.array(aliv)
    return out

xc=lambda h,k: brentq(lambda X: X**2-k*h**2*np.sqrt(X**2+h**2),1e-6,1e4)
rng=np.random.default_rng(11); h=2.5; k=0.25; beta=5.0

print("--- fixed k=0.25, sigma_d=0.2, vary mu (K=2000)")
for mu in (0.0,1/50,1/20,1/10):
    o=run(h,0.2,beta,k,mu,2000,rng)
    reach=(o["ch"]!=0); up=(o["ch"]==1)
    print(f"mu={mu:.3f}: reach a house={reach.mean():.2f}  died first={o['died'].mean():.2f}  P(upper | reached)={up[reach].mean():.2f}  median arrival(survivors)={np.nanmedian(o['tend'][reach]):.1f}")
print("--- mu=1/20, vary sigma_d (K=1000)")
for sd in (0.2,0.05,0.01,0.002):
    o=run(h,sd,beta,k,1/20,1000,rng)
    reach=(o["ch"]!=0)
    print(f"sd={sd}: reach a house={reach.mean():.2f}  died first={o['died'].mean():.2f}  P(upper|reached)={(o['ch']==1)[reach].mean():.2f}")
print("--- if k = mu/sigma_d as in the code: x_c(h=2.5)")
for mu,sd in ((1/20,0.2),(1/10,0.2),(1/50,0.2),(1/20,0.1),(1/20,0.05)):
    kk=mu/sd; print(f"mu={mu:.3f} sigma_d={sd}: k={kk:.2f}, x_c={xc(h,kk):.2f}")

# figure
o=run(h,0.2,beta,k,1/20,60,np.random.default_rng(4),keep=True)
plt.rcParams.update({"font.size":9,"axes.edgecolor":MUTE,"axes.labelcolor":INK,"xtick.color":MUTE,"ytick.color":MUTE,"axes.spines.top":False,"axes.spines.right":False})
fig,ax=plt.subplots(figsize=(6.2,3.4),dpi=200)
T,A=o["T"],o["A"]
for m in range(60):
    n=min(A[:,m].sum()+1,T.shape[0])
    col=BLUE if o["ch"][m]==1 else ORANGE if o["ch"][m]==-1 else GRAY
    ax.plot(T[:n,m,0],T[:n,m,1],color=col,alpha=0.5,lw=0.8)
    if o["died"][m]: ax.scatter([T[n-1,m,0]],[T[n-1,m,1]],marker="x",s=14,color=INK,linewidths=0.9,zorder=4)
ax.scatter([0,0],[y0-h,y0+h],s=55,color=INK,zorder=5)
ax.scatter([xc(h,k)],[y0],s=60,color="#ec4647",edgecolor="white",linewidth=1.2,zorder=6)
ax.plot([],[],color=BLUE,lw=1.5,label="reaches upper house")
ax.plot([],[],color=ORANGE,lw=1.5,label="reaches lower house")
ax.plot([],[],color=GRAY,lw=1.5,marker="x",mfc=INK,mec=INK,ms=4,label="dies first (x marks death)")
ax.legend(frameon=False,loc="lower right",fontsize=8)
ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_aspect("equal")
ax.set_xlim(-0.5,5.3); ax.set_ylim(y0-h-0.9,y0+h+0.9); ax.grid(color=GRID,lw=0.6); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig("fig_mortality.png"); plt.close(fig)
print("fig: reached",(o["ch"]!=0).sum(),"of 60; died",o["died"].sum())
