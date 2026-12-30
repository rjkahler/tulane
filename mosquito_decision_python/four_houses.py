"""
Four-house version of the mosquito SDE (feeding state only; optional mortality), laid out like the paper's Fig. 5e.

    dX = beta * sum_i grad exp(-k |X - c_i|) dt + sigma_d dW

Houses (mirrored so the mosquito travels toward smaller x, as in the earlier scripts):
    outer pair  (0, +5), (0, -5)
    inner pair  (-3, +3), (-3, -3)      <- farther along the route, like the paper's middle targets
Start on the midline y = 0 at x = 2.

Three things are examined:
  1. critical points of the signal landscape on the midline (and their stability),
  2. noise-free outcome as a function of the starting offset y (a scan for a cascade of alternating basins),
  3. noisy runs: which house is reached, and how much the paths backtrack in x.

Mortality: run(..., mu=mu) kills each living mosquito per step with probability 1 - exp(-mu*DT), independent of
position; mu = 0 (default) reproduces the earlier no-mortality results exactly.

Usage:  python four_houses.py
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

K_DECAY, BETA, DT, R_HIT = 0.25, 5.0, 0.01, 0.5
CENTERS = np.array([[0, 5], [0, -5], [-3, 3], [-3, -3]], float)
NAMES = ["outer upper", "outer lower", "inner upper", "inner lower"]
START_X = 2.0
NONE, DIED = -1, -2          # NONE = unfinished at t_final, DIED = killed before reaching a house


def drift(x):
    """beta * sum_i grad exp(-k|x - c_i|); x has shape (K, 2)."""
    out = np.zeros_like(x)
    for c in CENTERS:
        d = x - c
        r = np.sqrt((d * d).sum(axis=1)) + 1e-12
        out -= K_DECAY * np.exp(-K_DECAY * r)[:, None] * d / r[:, None]
    return BETA * out


def run(starts, sigma, seed=0, t_final=600.0, keep=False, mu=0.0):
    """Simulate from the given (K, 2) start points. Returns outcome index per run (or -1), plus
    backtrack = largest rise of x above its running minimum, 'time' (arrival or death time), and optionally the paths."""
    rng = np.random.default_rng(seed)
    x = np.array(starts, float)
    K = len(x)
    alive = np.ones(K, bool)
    outcome = np.full(K, NONE)
    t_end = np.full(K, np.nan)
    p_die = 1.0 - np.exp(-mu * DT)
    minx, back = x[:, 0].copy(), np.zeros(K)
    traj, hist = [x.copy()], [alive.copy()]
    for i in range(int(t_final / DT)):
        if not alive.any():
            break
        step = DT * drift(x)
        if sigma > 0:
            step = step + sigma * np.sqrt(DT) * rng.standard_normal((K, 2))
        x = np.where(alive[:, None], x + step, x)
        minx = np.where(alive, np.minimum(minx, x[:, 0]), minx)
        back = np.where(alive, np.maximum(back, x[:, 0] - minx), back)
        for j, c in enumerate(CENTERS):
            hit = alive & (np.linalg.norm(x - c, axis=1) < R_HIT)
            outcome[hit] = j
            t_end[hit] = (i + 1) * DT
            alive &= ~hit
        if mu > 0:
            dead = alive & (rng.random(K) < p_die)
            outcome[dead] = DIED
            t_end[dead] = (i + 1) * DT
            alive &= ~dead
        if keep:
            traj.append(x.copy()); hist.append(alive.copy())
    res = {"outcome": outcome, "backtrack": back, "time": t_end}
    if keep:
        res["paths"], res["alive"] = np.array(traj), np.array(hist)
    return res


def midline_critical_points():
    """Zeros of the x-drift on y = 0, with stability in x and in y (finite differences)."""
    xs = np.linspace(-5, 4, 9001)
    fx = drift(np.c_[xs, np.zeros_like(xs)])[:, 0]
    out = []
    for i in np.where(np.sign(fx[:-1]) != np.sign(fx[1:]))[0]:
        x0 = 0.5 * (xs[i] + xs[i + 1]); e = 1e-4
        dfx = (drift(np.array([[x0 + e, 0.0]]))[0, 0] - drift(np.array([[x0 - e, 0.0]]))[0, 0]) / (2 * e)
        dfy = (drift(np.array([[x0, e]]))[0, 1] - drift(np.array([[x0, -e]]))[0, 1]) / (2 * e)
        out.append((x0, "stable" if dfx < 0 else "unstable", "stable" if dfy < 0 else "unstable"))
    return out


def basin_scan(y_values):
    starts = np.c_[np.full(len(y_values), START_X), y_values]
    return run(starts, sigma=0.0)["outcome"]


def n_changes(labels):
    return int((labels[1:] != labels[:-1]).sum())


def mortality_table(inner_x, mu_values=(0.0, 1 / 50, 1 / 20, 1 / 10), K=1000, seed=5, sigma=0.2):
    """Move the inner pair to x = inner_x and report outcomes for several death rates."""
    global CENTERS
    saved = CENTERS
    CENTERS = np.array([[0, 5], [0, -5], [inner_x, 3], [inner_x, -3]], float)
    rows = []
    for mu in mu_values:
        r = run(np.tile([START_X, 0.0], (K, 1)), sigma, seed=seed, t_final=800, mu=mu)
        o, t = r["outcome"], r["time"]
        arrive = np.mean(o >= 0)
        outer, inner = np.isin(o, (0, 1)), np.isin(o, (2, 3))
        rows.append(dict(mu=mu, arrive=arrive, died=np.mean(o == DIED), outer_all=outer.mean(),
                         outer_share=outer.sum() / max((o >= 0).sum(), 1),
                         inner_upper_share=(o == 2).sum() / max(inner.sum(), 1),
                         median_arrival=float(np.nanmedian(t[o >= 0])) if (o >= 0).any() else float("nan")))
    CENTERS = saved
    return rows


if __name__ == "__main__":
    print("critical points on the midline y=0 (x, stability along x, stability along y):")
    for x0, sx, sy in midline_critical_points():
        print(f"   x = {x0:6.2f}   x-direction: {sx:8s}  y-direction: {sy}")

    print("\nnoise-free outcome vs starting offset y (start x = 2):")
    for lo, hi, n in ((-3, 3, 1201), (-0.1, 0.1, 801), (-0.001, 0.001, 401)):
        ys = np.linspace(lo, hi, n)
        lab = basin_scan(ys)
        print(f"   y in [{lo}, {hi}] ({n} starts): {n_changes(lab)} changes of destination;"
              f" destinations seen: {sorted(set(int(v) for v in lab))}")
    ys = np.linspace(-3, 3, 1201); lab = basin_scan(ys)
    edges = ys[1:][lab[1:] != lab[:-1]]
    print("   boundaries (y) in the coarse scan:", np.round(edges, 3))
    print("   destination at y = +0.5, +1, +2, +3:", [NAMES[v] if v >= 0 else "none" for v in basin_scan(np.array([0.5, 1, 2, 3]))])

    K = 600
    res = run(np.tile([START_X, 0.0], (K, 1)), sigma=0.2, seed=5)
    print("\nnoisy runs (sigma_d = 0.2, start on the midline, 600 runs):")
    for j, n in enumerate(NAMES):
        print(f"   {n:12s}: {np.mean(res['outcome'] == j):.2f}")
    print(f"   unfinished  : {np.mean(res['outcome'] == NONE):.2f}")
    print(f"   backtracking in x (rise above running minimum): median {np.median(res['backtrack']):.2f}, "
          f"95th percentile {np.percentile(res['backtrack'], 95):.2f}, max {res['backtrack'].max():.2f}")

    # figure
    cols = ["#257de0", "#f47230", "#00b894", "#7b61c9", "#9c9c9c"]
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#666666", "axes.spines.top": False,
                         "axes.spines.right": False})
    sim = run(np.tile([START_X, 0.0], (60, 1)), sigma=0.2, seed=3, keep=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
    for m in range(60):
        n = min(sim["alive"][:, m].sum() + 1, sim["paths"].shape[0])
        ax.plot(sim["paths"][:n, m, 0], sim["paths"][:n, m, 1], color=cols[sim["outcome"][m]], alpha=0.4, lw=0.8)
    for eps in (1e-3, 0.3, 0.8, 1.5):
        d = run(np.array([[START_X, eps], [START_X, -eps]]), sigma=0.0, keep=True)
        for m in range(2):
            n = min(d["alive"][:, m].sum() + 1, d["paths"].shape[0])
            ax.plot(d["paths"][:n, m, 0], d["paths"][:n, m, 1], color="#191919", lw=1.6)
    ax.scatter(CENTERS[:, 0], CENTERS[:, 1], s=55, color="#191919", zorder=5)
    for nm, c in zip(NAMES, CENTERS):
        ax.annotate(nm, c, xytext=(6, 5), textcoords="offset points", fontsize=8)
    ax.plot([], [], color="#191919", lw=1.6, label="noise-free paths")
    ax.plot([], [], color="#7f7f7f", lw=1, label="noisy paths (color = house reached)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8)
    ax.set_aspect("equal"); ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.grid(color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig("four_traj.png"); plt.close(fig)

    # mortality
    for inner_x in (-3.0, -6.0):
        print(f"\nmortality, inner pair at x = {inner_x}:  mu | arrive | died | outer of ALL | outer share of arrivals | "
              "upper share of inner arrivals | median arrival time")
        for r in mortality_table(inner_x):
            print(f"   {r['mu']:.3f} | {r['arrive']:.2f} | {r['died']:.2f} | {r['outer_all']:.3f} | "
                  f"{r['outer_share']:.3f} | {r['inner_upper_share']:.2f} | {r['median_arrival']:.1f}")
