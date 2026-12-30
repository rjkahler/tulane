"""
Two-house model with asymmetric arrangements and optional mortality (feeding state only).

    dX = beta * sum_i w_i * grad s_i(X) dt + sigma_d dW,    s_i(v) = exp(-k |v - c_i|)

Symmetric baseline: houses at (0, y0 + h) and (0, y0 - h), start (5, y0) on the midline, equal weights.
Asymmetries you can switch on (all independent):
    w_up, w_low : house strengths (baseline 1, 1)
    start_dy    : start height relative to the midline y0 (baseline 0)
    up_dx       : shift the upper house in x (positive = toward the start, i.e. closer)
    up_dy       : shift the upper house in y (positive = farther from the midline)
Mortality: constant death rate mu, each step a living mosquito dies with prob 1 - exp(-mu dt).

Usage:   python two_houses_asym.py   -> prints tables and writes asym_*.png
"""
from dataclasses import dataclass
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

UPPER, LOWER, NONE, DIED = 0, 1, -1, -2


@dataclass
class Params:
    k: float = 0.25
    beta: float = 5.0
    sigma_d: float = 0.2
    dt: float = 0.01
    t_final: float = 200.0
    r_hit: float = 0.5
    y0: float = 2.5
    h: float = 2.5
    start_x: float = 5.0
    start_dy: float = 0.0
    w_up: float = 1.0
    w_low: float = 1.0
    up_dx: float = 0.0
    up_dy: float = 0.0
    mu: float = 0.0

    def houses(self):
        centers = np.array([[self.up_dx, self.y0 + self.h + self.up_dy], [0.0, self.y0 - self.h]])
        return centers, np.array([self.w_up, self.w_low])


def drift(x, centers, weights, p):
    out = np.zeros_like(x)
    for c, w in zip(centers, weights):
        d = x - c
        r = np.sqrt((d * d).sum(axis=1)) + 1e-12
        out -= w * p.k * np.exp(-p.k * r)[:, None] * d / r[:, None]
    return p.beta * out


def simulate(p, K=500, seed=0, keep_paths=False):
    rng = np.random.default_rng(seed)
    centers, weights = p.houses()
    x = np.tile([p.start_x, p.y0 + p.start_dy], (K, 1))
    alive = np.ones(K, bool)
    outcome = np.full(K, NONE)
    t_end = np.full(K, np.nan)
    p_die = 1.0 - np.exp(-p.mu * p.dt)
    traj, alive_hist = [x.copy()], [alive.copy()]
    for i in range(int(p.t_final / p.dt)):
        if not alive.any():
            break
        x_new = x + p.dt * drift(x, centers, weights, p) + p.sigma_d * np.sqrt(p.dt) * rng.standard_normal((K, 2))
        x = np.where(alive[:, None], x_new, x)
        for j, c in enumerate(centers):
            hit = alive & (np.linalg.norm(x - c, axis=1) < p.r_hit)
            outcome[hit] = j
            t_end[hit] = (i + 1) * p.dt
            alive &= ~hit
        if p.mu > 0:
            dead = alive & (rng.random(K) < p_die)
            outcome[dead] = DIED
            t_end[dead] = (i + 1) * p.dt
            alive &= ~dead
        if keep_paths:
            traj.append(x.copy())
            alive_hist.append(alive.copy())
    out = {"outcome": outcome, "time": t_end}
    if keep_paths:
        out["paths"], out["alive"] = np.array(traj), np.array(alive_hist)
    return out


def summarize(res):
    o, t = res["outcome"], res["time"]
    arr = o >= 0
    up, low = o == UPPER, o == LOWER
    return dict(arrive=arr.mean(), upper_all=up.mean(), upper_share=(up.sum() / arr.sum() if arr.any() else np.nan),
                t_up=np.nanmedian(t[up]) if up.any() else np.nan, t_low=np.nanmedian(t[low]) if low.any() else np.nan)


def sweep(field, values, mus=(0.0, 1 / 50, 1 / 20), K=500, seed=1, **base):
    """Return {mu: [summary for each value]} for one asymmetry parameter."""
    return {mu: [summarize(simulate(Params(**{**base, field: v, "mu": mu}), K=K, seed=seed)) for v in values]
            for mu in mus}


def plot_sweep(field_label, values, table, fname):
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.3), dpi=200)
    cols = {0.0: "#222222", 1 / 50: "#6aa5e8", 1 / 20: "#0d4d9e"}
    for mu, rows in table.items():
        axes[0].plot(values, [r["upper_share"] for r in rows], "o-", color=cols[mu], ms=4, lw=1.6, label=f"mu = {mu:g}")
        axes[1].plot(values, [r["arrive"] for r in rows], "o-", color=cols[mu], ms=4, lw=1.6)
    axes[0].axhline(0.5, color="#bbbbbb", lw=0.8, ls="--")
    axes[0].set_ylabel("upper house share of arrivals"); axes[1].set_ylabel("fraction reaching a house")
    axes[0].set_ylim(-0.03, 1.03); axes[1].set_ylim(-0.03, 1.03)
    for ax in axes:
        ax.set_xlabel(field_label); ax.grid(color="#e5e5e5", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(fname); plt.close(fig)


def plot_paths(cases, mu=0.05, K=40, seed=3, ncols=3, t_final=120, fname="asym_paths.png"):
    """cases: list of (title, dict of Params overrides). Blue = upper house, orange = lower, grey x = died."""
    import math
    nrows = math.ceil(len(cases) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.9 * ncols, 2.5 * nrows + 0.5), dpi=200,
                             sharex=True, sharey=True, squeeze=False)
    col = {UPPER: "#2f7fdc", LOWER: "#ef6c2a"}
    for ax, (title, kw) in zip(axes.ravel(), cases):
        p = Params(mu=mu, t_final=t_final, **kw)
        res = simulate(p, K=K, seed=seed, keep_paths=True)
        T, A, out = res["paths"], res["alive"], res["outcome"]
        centers, _ = p.houses()
        for m in range(T.shape[1]):
            n = min(A[:, m].sum() + 1, T.shape[0])
            dead = out[m] < 0
            ax.plot(T[:n, m, 0], T[:n, m, 1], color="#9a9a9a" if dead else col[out[m]], alpha=0.5, lw=0.8)
            if dead:
                ax.plot(T[n - 1, m, 0], T[n - 1, m, 1], "x", color="#222222", ms=3, mew=0.7)
        ax.scatter(centers[:, 0], centers[:, 1], s=30, color="#222222", zorder=5)
        ax.set_aspect("equal"); ax.grid(color="#e5e5e5", lw=0.6)
        up = np.sum(out == UPPER); low = np.sum(out == LOWER)
        ax.set_title(f"{title}\nupper {up}, lower {low}, died {np.sum(out < 0)} (of {K})", fontsize=7)
        ax.tick_params(labelsize=7)
    for ax in axes.ravel()[len(cases):]:
        ax.axis("off")
    fig.suptitle(f"Asymmetric arrangements, mu = {mu:g}, sigma_d = 0.2 (blue: upper house, orange: lower, grey x: died)", fontsize=8)
    fig.tight_layout(); fig.savefig(fname); plt.close(fig)


def print_table(title, field, values, table):
    print(f"\n{title}\n  {field:>8} | " + " | ".join(f"mu={mu:.3f}: upper share / arrive" for mu in table))
    for i, v in enumerate(values):
        print(f"  {v:8.2f} | " + " | ".join(f"{table[mu][i]['upper_share']:.2f} / {table[mu][i]['arrive']:.2f}        " for mu in table))


if __name__ == "__main__":
    experiments = [
        ("A. upper house weaker/stronger (w_low = 1)", "w_up", [1.0, 0.9, 0.75, 0.5, 0.25], "upper house strength w_up", "asym_weight.png"),
        ("B. start above the midline", "start_dy", [0.0, 0.1, 0.25, 0.5, 1.0], "start height above midline", "asym_start.png"),
        ("C. upper house shifted toward the start (+) or away (-)", "up_dx", [-2.0, -1.0, 0.0, 1.0, 2.0], "upper house x shift", "asym_xshift.png"),
    ]
    for title, field, values, label, fname in experiments:
        table = sweep(field, values)
        print_table(title, field, values, table)
        plot_sweep(label, values, table, fname)
    plot_paths([("symmetric", {}), ("upper weight 0.9", dict(w_up=0.9)), ("upper weight 0.75", dict(w_up=0.75)),
                ("start 0.25 above midline", dict(start_dy=0.25)), ("upper house 1 closer in x", dict(up_dx=1.0)),
                ("upper house 1 farther in x", dict(up_dx=-1.0))])
