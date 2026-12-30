import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq

k=0.25; y0=2.5; dt=0.01; r_hit=0.5
BLUE="#257de0"; ORANGE="#f47230"; AQUA="#00b894"; INK="#191919"; MUTE="#666666"; GRID="#e6e6e6"

def xc(h): return brentq(lambda X: X**2-k*h**2*np.sqrt(X**2+h**2),1e-6,1e3)

def sim(h,sd,beta,K,rng,start_y=None,keep=False,steps=6000):
    c1=np.array([0,y0-h]); c2=np.array([0,y0+h])
    def pull(x,c):
        d=x-c; r=np.sqrt((d*d).sum(1))+1e-12
        return -k*np.exp(-k*r)[:,None]*d/r[:,None]
    sy = y0 if start_y is None else start_y
    x=np.tile([5.,sy],(K,1)); alive=np.ones(K,bool); ch=np.zeros(K,int)
    lastx=np.full(K,np.nan); prev=np.zeros(K)
    traj=[x.copy()]; aliv=[alive.copy()]
    for i in range(steps):
        if not alive.any(): break
        xn=x+dt*beta*(pull(x,c1)+pull(x,c2))+sd*np.sqrt(dt)*rng.standard_normal((K,2))
        x=np.where(alive[:,None],xn,x)
        s=np.sign(x[:,1]-y0)
        cross=alive&(prev!=0)&(s!=prev); lastx[cross]=x[cross,0]
        prev=np.where(alive,s,prev)
        h2=alive&(np.linalg.norm(x-c2,axis=1)<r_hit); h1=alive&(np.linalg.norm(x-c1,axis=1)<r_hit)
        ch[h2]=1; ch[h1]=-1; alive&=~(h1|h2)
        if keep: traj.append(x.copy()); aliv.append(alive.copy())
    if keep:
        T=np.array(traj); A=np.array(aliv)
        return ch,lastx,T,A
    return ch,lastx

plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.edgecolor":MUTE,
    "axes.labelcolor":INK,"xtick.color":MUTE,"ytick.color":MUTE,"axes.spines.top":False,"axes.spines.right":False})

# Figure 1
h=2.5; sd=0.2; beta=5.0; K=60
rng=np.random.default_rng(3)
ch,lx,T,A=sim(h,sd,beta,K,rng,keep=True)
fig,ax=plt.subplots(figsize=(6.2,3.4),dpi=200)
for m in range(K):
    n=A[:,m].sum()+1; n=min(n,T.shape[0])
    col = BLUE if ch[m]==1 else ORANGE if ch[m]==-1 else "#999999"
    ax.plot(T[:n,m,0],T[:n,m,1],color=col,alpha=0.45,lw=0.8)
for e in (1e-4,-1e-4):
    c_,l_,T2,A2=sim(h,0.0,beta,1,np.random.default_rng(0),start_y=y0+e,keep=True)
    n=min(A2[:,0].sum()+1,T2.shape[0])
    ax.plot(T2[:n,0,0],T2[:n,0,1],color=INK,lw=2)
ax.scatter([0,0],[y0-h,y0+h],s=55,color=INK,zorder=5)
ax.scatter([xc(h)],[y0],s=60,color="#ec4647",edgecolor="white",linewidth=1.2,zorder=6)
ax.annotate(f"$x_c$ = {xc(h):.2f}",(xc(h),y0),xytext=(xc(h)+0.35,y0+0.55),color=INK,fontsize=9,
            arrowprops=dict(arrowstyle="-",color=MUTE,lw=0.8))
ax.text(0.12,y0+h+0.12,"upper house",color=INK,fontsize=8,va="bottom")
ax.text(0.12,y0-h-0.12,"lower house",color=INK,fontsize=8,va="top")
ax.plot([],[],color=BLUE,lw=1.5,label="reaches upper house")
ax.plot([],[],color=ORANGE,lw=1.5,label="reaches lower house")
ax.plot([],[],color=INK,lw=2,label="noise-free branches")
ax.legend(frameon=False,loc="lower right",fontsize=8)
ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_aspect("equal")
ax.set_xlim(-0.5,5.3); ax.set_ylim(y0-h-0.9,y0+h+0.9)
ax.grid(color=GRID,lw=0.6); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig("fig_traj.png"); plt.close(fig)
print("fig1 choice:",(ch==1).mean(),(ch==-1).mean())

# Figure 2
hs=np.arange(1.0,3.01,0.5); K=400
rng=np.random.default_rng(5)
fig,ax=plt.subplots(figsize=(6.2,3.4),dpi=200)
ax.plot(hs,[xc(x) for x in hs],color=INK,lw=2,ls="--",label="theory $x_c$")
rows=[]
for sd,col in ((0.05,BLUE),(0.1,ORANGE),(0.2,AQUA)):
    med=[np.nanmedian(sim(x,sd,5.0,K,rng)[1]) for x in hs]
    rows.append((sd,med))
    ax.plot(hs,med,color=col,lw=1.8,marker="o",ms=5,label=f"simulated, $\\sigma_d$ = {sd}")
ax.set_xlabel("h (half-gap between houses)"); ax.set_ylabel("median x of last midline crossing")
ax.legend(frameon=False,loc="upper left",fontsize=8)
ax.grid(color=GRID,lw=0.6); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig("fig_commit.png"); plt.close(fig)
print("h",list(hs)); print("theory",[round(xc(x),2) for x in hs])
for sd,med in rows: print(sd,[round(m,2) for m in med])
