import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq
k=0.25; y0=2.5; r_hit=0.5; h=2.5; beta=5.0; dt=0.01; K=500
BLUE="#257de0"; ORANGE="#f47230"; AQUA="#00b894"; INK="#191919"; MUTE="#666666"; GRID="#e6e6e6"
rng=np.random.default_rng(21)
c1=np.array([0,y0-h]); c2=np.array([0,y0+h])
def pull(x,c):
    d=x-c; r=np.sqrt((d*d).sum(1))+1e-12
    return -k*np.exp(-k*r)[:,None]*d/r[:,None]
xc=brentq(lambda X: X**2-k*h**2*np.sqrt(X**2+h**2),1e-6,1e3)
eps_list=(0.02,0.05,0.1,0.2,0.35,0.5,0.75,1.0)
res={}
for sd in (0.2,0.05,0.01,0.002):
    x=np.tile([5.,y0],(K,1)); alive=np.ones(K,bool)
    lastmid=np.full(K,np.nan); prev=np.zeros(K)
    lb={e:np.full(K,np.nan) for e in eps_list}
    for i in range(int(200/dt)):
        if not alive.any(): break
        xn=x+dt*beta*(pull(x,c1)+pull(x,c2))+sd*np.sqrt(dt)*rng.standard_normal((K,2))
        x=np.where(alive[:,None],xn,x)
        dev=x[:,1]-y0; s=np.sign(dev)
        cr=alive&(prev!=0)&(s!=prev); lastmid[cr]=x[cr,0]; prev=np.where(alive,s,prev)
        for e in eps_list:
            inb=alive&(np.abs(dev)<=e); lb[e][inb]=x[inb,0]
        h2=alive&(np.linalg.norm(x-c2,axis=1)<r_hit); h1=alive&(np.linalg.norm(x-c1,axis=1)<r_hit)
        alive&=~(h1|h2)
    res[sd]=(np.nanmedian(lastmid),[np.nanmedian(lb[e]) for e in eps_list])
    print(sd, round(res[sd][0],2), [round(v,2) for v in res[sd][1]])
plt.rcParams.update({"font.size":9,"axes.edgecolor":MUTE,"axes.labelcolor":INK,"xtick.color":MUTE,"ytick.color":MUTE,"axes.spines.top":False,"axes.spines.right":False})
fig,ax=plt.subplots(figsize=(6.2,3.4),dpi=200)
ax.axhline(xc,color=INK,ls="--",lw=1.6,label="theory $x_c$ = 2.31")
for sd,col,xs in ((0.2,BLUE,0.0105),(0.05,ORANGE,0.0122),(0.01,AQUA,0.0142)):
    ax.plot(eps_list,res[sd][1],color=col,lw=1.8,marker="o",ms=5,label=f"band exit, $\\sigma_d$ = {sd}")
    ax.plot([xs],[res[sd][0]],color=col,marker="s",ms=6,ls="none")
ax.set_xscale("log"); ax.set_xlim(0.01,1.3)
ax.text(0.0105,2.75,"squares: last midline\ncrossing (same colors)",fontsize=7.5,color=MUTE,va="bottom")
ax.set_xlabel("band half-width $\\varepsilon$"); ax.set_ylabel("median x at last time inside the band")
ax.set_ylim(-0.1,3.9)
ax.legend(frameon=False,loc="upper right",fontsize=8)
ax.grid(color=GRID,lw=0.6); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig("fig_band.png"); plt.close(fig)
