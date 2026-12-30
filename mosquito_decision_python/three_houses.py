"""
Mosquito SDE with two edge houses and an optional central house (feeding state only; optional mortality).

Model (Euler-Maruyama):
    dX = beta * sum_i  w_i * grad s_i(X) dt + sigma_d dW,     s_i(v) = exp(-k * |v - c_i|)

Houses
    edge houses:   (0, y0 - h) and (0, y0 + h), weight 1
    central house: (x3, y0) on the midline y = y0, weight w3   (w3 = 0 removes it: original two-house model)
The mosquito starts on the midline at `start` and moves toward smaller x. x3 < 0 puts the central
house *behind* the edge pair (the geometry closest to the paper's three-target setup); 0 < x3 < start_x
puts it in front.

A run ends when the mosquito comes within r_hit of a house, or when it dies. Mortality (mu > 0) is a constant
per-time death rate, independent of position: each living mosquito dies in a step with probability
1 - exp(-mu * dt). mu = 0 (the default) reproduces the earlier no-mortality results exactly.

Usage:   python three_houses.py        -> prints a short report and writes two PNG figures
"""
from dataclasses import dataclass
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

UPPER, LOWER, CENTRAL, NONE, DIED = 0, 1, 2, -1, -2      # outcome codes (NONE = unfinished at t_final)


@dataclass
class Params:
    k: float = 0.25            # signal decay rate (in your notebook: mu / sigma_d)
    beta: float = 5.0          # attraction strength
    sigma_d: float = 0.2       # noise strength
    dt: float = 0.01
    t_final: float = 200.0
    r_hit: float = 0.5         # capture radius
    y0: float = 2.5            # midline height
    start_x: float = 5.0
    h: float = 2.5             # half-gap between the two edge houses
    x3: float = -3.0           # x position of the central house
    w3: float = 1.0            # central house strength relative to the edge houses (0 = no central house)
    mu: float = 0.0            # death rate (per unit time); 0 = no mortality. k is NOT tied to mu here.

    def houses(self):
        """Return (centers, weights), ordered [upper, lower, central]."""
        centers = [[0.0, self.y0 + self.h], [0.0, self.y0 - self.h]]
        weights = [1.0, 1.0]
        if self.w3 > 0:
            centers.append([self.x3, self.y0])
            weights.append(self.w3)
        return np.array(centers), np.array(weights)


def drift(x, centers, weights, p):
    """beta * sum_i w_i * grad exp(-k |x - c_i|); x has shape (K, 2). Points toward each house."""
    out = np.zeros_like(x)
    for c, w in zip(centers, weights):
        d = x - c
        r = np.sqrt((d * d).sum(axis=1)) + 1e-12
        out -= w * p.k * np.exp(-p.k * r)[:, None] * d / r[:, None]
    return p.beta * out


def simulate(p, K=500, seed=0, keep_paths=False):
    """Simulate K mosquitoes at once. Returns dict with 'outcome' (K,), 'time' (K,), optionally 'paths'."""
    rng = np.random.default_rng(seed)
    centers, weights = p.houses()
    x = np.tile([p.start_x, p.y0], (K, 1))
    alive = np.ones(K, bool)
    outcome = np.full(K, NONE)
    t_end = np.full(K, np.nan)                               # arrival time (or time of death)
    p_die = 1.0 - np.exp(-p.mu * p.dt)
    traj, alive_hist = [x.copy()], [alive.copy()]
    for i in range(int(p.t_final / p.dt)):
        if not alive.any():
            break
        x_new = x + p.dt * drift(x, centers, weights, p) + p.sigma_d * np.sqrt(p.dt) * rng.standard_normal((K, 2))
        x = np.where(alive[:, None], x_new, x)               # finished runs stay where they stopped
        for j, c in enumerate(centers):
            hit = alive & (np.linalg.norm(x - c, axis=1) < p.r_hit)
            outcome[hit] = j
            t_end[hit] = (i + 1) * p.dt
            alive &= ~hit
        if p.mu > 0:                                         # killed before reaching a house
            dead = alive & (rng.random(K) < p_die)
            outcome[dead] = DIED
            t_end[dead] = (i + 1) * p.dt
            alive &= ~dead
        if keep_paths:
            traj.append(x.copy())
            alive_hist.append(alive.copy())
    out = {"outcome": outcome, "time": t_end}
    if keep_paths:
        out["paths"] = np.array(traj)                        # shape (steps+1, K, 2)
        out["alive"] = np.array(alive_hist)
    return out


def fractions(outcome):
    return {"upper": float(np.mean(outcome == UPPER)), "lower": float(np.mean(outcome == LOWER)),
            "central": float(np.mean(outcome == CENTRAL)), "unfinished": float(np.mean(outcome == NONE)),
            "died": float(np.mean(outcome == DIED))}


# ---------- midline stability (noise-free theory) ----------
def transverse_rate(x, p):
    """lambda(x): growth rate of a small sideways offset from the midline at position x.
    Edge pair (destabilizing) + central house on the midline (stabilizing). Positive = midline unstable."""
    r = np.sqrt(x ** 2 + p.h ** 2)
    edge = 2 * p.k * np.exp(-p.k * r) / r ** 3 * (p.k * p.h ** 2 * r - x ** 2)
    if p.w3 > 0:
        rho = np.abs(x - p.x3) + 1e-9
        central = -p.w3 * p.k * np.exp(-p.k * rho) / rho
    else:
        central = 0.0
    return p.beta * (edge + central)


def unstable_window(p, margin=0.6, n=4000):
    """x-range (lo, hi) over which the midline is unstable along the mosquito's route, or None."""
    x_end = (p.x3 + margin) if p.w3 > 0 else 0.0
    xs = np.linspace(p.start_x, x_end, n)
    pos = xs[transverse_rate(xs, p) > 0]
    return (float(pos.min()), float(pos.max())) if pos.size else None


# ---------- figures ----------
BLUE, ORANGE, AQUA, GRAY, INK, MUTE, GRID = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919", "#666666", "#e6e6e6"
COLORS = {UPPER: BLUE, LOWER: ORANGE, CENTRAL: AQUA, NONE: GRAY}


def _style():
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTE, "axes.labelcolor": INK,
                         "xtick.color": MUTE, "ytick.color": MUTE,
                         "axes.spines.top": False, "axes.spines.right": False})


def plot_trajectories(p, K=60, seed=3, fname="three_traj.png"):
    _style()
    res = simulate(p, K=K, seed=seed, keep_paths=True)
    T, A = res["paths"], res["alive"]
    centers, _ = p.houses()
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
    for m in range(K):
        n = min(A[:, m].sum() + 1, T.shape[0])
        ax.plot(T[:n, m, 0], T[:n, m, 1], color=COLORS[res["outcome"][m]], alpha=0.45, lw=0.8)
    ax.scatter(centers[:, 0], centers[:, 1], s=55, color=INK, zorder=5)
    for lab, c in zip(("upper", "lower", "central"), centers):
        ax.annotate(lab, c, xytext=(6, 6), textcoords="offset points", fontsize=8, color=INK)
    ax.plot([], [], color=BLUE, label="reaches upper house")
    ax.plot([], [], color=ORANGE, label="reaches lower house")
    if p.w3 > 0:
        ax.plot([], [], color=AQUA, label="reaches central house")
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    ax.set_aspect("equal"); ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_title(f"x3 = {p.x3}, w3 = {p.w3}, sigma_d = {p.sigma_d}, beta = {p.beta}", fontsize=9, color=INK)
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(fname); plt.close(fig)


def plot_sigma_paths(x3_values=(-3.0, -5.0), sigmas=(0.2, 0.1, 0.05, 0.02, 0.002, 0.0), mu=0.05, K=40, seed=3,
                     t_final=150, ncols=None, fname="three_sigma_paths.png"):
    """Paths for several noise levels and central-house positions, with mortality mu.
    One block of panels per x3; ncols panels per row (default: all sigmas in one row).
    Grey paths end in a cross where the mosquito died; sigma = 0 is the noise-free path (drawn without death,
    so a cross there means it stalled)."""
    import math
    _style()
    ncols = ncols or len(sigmas)
    rows_per = math.ceil(len(sigmas) / ncols)
    nrows = rows_per * len(x3_values)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.1 * nrows + 0.6), dpi=200,
                             sharex=True, sharey=True, squeeze=False)
    dead_col = "#9a9a9a"
    for r, x3 in enumerate(x3_values):
        for c, sig in enumerate(sigmas):
            ax = axes[r * rows_per + c // ncols, c % ncols]
            p = Params(x3=x3, sigma_d=sig, mu=(0.0 if sig == 0 else mu), t_final=(60 if sig == 0 else t_final))
            res = simulate(p, K=(1 if sig == 0 else K), seed=seed, keep_paths=True)
            T, A, out = res["paths"], res["alive"], res["outcome"]
            centers, _ = p.houses()
            for m in range(T.shape[1]):
                n = min(A[:, m].sum() + 1, T.shape[0])
                col = dead_col if out[m] in (DIED, NONE) else COLORS[out[m]]
                ax.plot(T[:n, m, 0], T[:n, m, 1], color=col, alpha=0.5, lw=0.8)
                if out[m] in (DIED, NONE):
                    ax.plot(T[n - 1, m, 0], T[n - 1, m, 1], "x", color=INK, ms=3, mew=0.7)
            ax.scatter(centers[:, 0], centers[:, 1], s=30, color=INK, zorder=5)
            ax.set_aspect("equal"); ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
            arrive = np.mean(out >= 0)
            ax.set_title(f"central house x = {x3:g},  sigma = {sig:g}\narrive {arrive:.2f}" if sig > 0
                         else f"central house x = {x3:g},  sigma = 0\n(noise-free, no death)", fontsize=7, color=INK)
            ax.tick_params(labelsize=7)
    for ax in axes[:, 0]:
        ax.set_ylabel("y", fontsize=8)
    for ax in axes[-1, :]:
        ax.set_xlabel("x", fontsize=8)
    fig.suptitle(f"Paths for decreasing noise, mu = {mu:g}  (grey x = died or stalled)", fontsize=9, color=INK)
    fig.tight_layout(); fig.savefig(fname); plt.close(fig)


def sweep_central(x3_values, w_values, K=300, seed=1, **kw):
    """Fraction reaching the central house for each (w3, x3)."""
    out = np.zeros((len(w_values), len(x3_values)))
    for a, w in enumerate(w_values):
        for b, x3 in enumerate(x3_values):
            res = simulate(Params(x3=x3, w3=w, **kw), K=K, seed=seed)
            out[a, b] = np.mean(res["outcome"] == CENTRAL)
    return out


def plot_sweep(x3_values, w_values, frac, fname="three_sweep.png"):
    _style()
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
    for w, col in zip(w_values, (BLUE, ORANGE, AQUA)):
        ax.plot(x3_values, frac[list(w_values).index(w)], color=col, lw=1.8, marker="o", ms=4, label=f"w3 = {w}")
    ax.set_xlabel("x position of the central house (edge houses at x = 0)")
    ax.set_ylabel("fraction reaching the central house")
    ax.set_ylim(-0.03, 1.05); ax.legend(frameon=False, fontsize=8)
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(fname); plt.close(fig)


def mortality_sweep(x3_values, mu_values, K=500, seed=1, **kw):
    """Arrays indexed [mu, x3]: fraction of ALL mosquitoes that arrive at some house, fraction that reach the
    central house, and the central house's share of the ARRIVALS (central / arrive)."""
    arrive = np.zeros((len(mu_values), len(x3_values)))
    central = np.zeros_like(arrive)
    for a, mu in enumerate(mu_values):
        for b, x3 in enumerate(x3_values):
            o = simulate(Params(x3=x3, mu=mu, **kw), K=K, seed=seed)["outcome"]
            arrive[a, b], central[a, b] = np.mean(o >= 0), np.mean(o == CENTRAL)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = central / arrive
    return arrive, central, share


def plot_mortality(x3_values, mu_values, central, share, fname="three_mortality.png"):
    _style()
    shades = {0.0: INK}
    ramp = ["#6aa5e8", "#257de0", "#0d4d9e"]
    for mu, c in zip([m for m in mu_values if m > 0], ramp):
        shades[mu] = c
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.4), dpi=200, sharey=True)
    for ax, data, title in ((axes[0], share, "share of arrivals that are central"),
                            (axes[1], central, "fraction of all mosquitoes reaching the central house")):
        for a, mu in enumerate(mu_values):
            ax.plot(x3_values, data[a], color=shades[mu], lw=1.8, marker="o", ms=4,
                    ls="--" if mu == 0 else "-", label=f"mu = {mu:g}")
        ax.set_xlabel("x position of the central house"); ax.set_title(title, fontsize=8.5, color=INK)
        ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    axes[0].set_ylabel("fraction"); axes[0].set_ylim(-0.03, 1.05)
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(fname); plt.close(fig)


if __name__ == "__main__":
    p = Params()                                    # x3 = -3, w3 = 1
    print("midline unstable window:", unstable_window(p))
    print("outcomes:", fractions(simulate(p, K=500, seed=0)["outcome"]))
    plot_trajectories(p)

    x3_values = [-7, -6, -5, -4, -3, -2, -1, 0, 1.5, 3]
    w_values = (0.5, 1.0, 2.0)
    frac = sweep_central(x3_values, w_values)
    plot_sweep(x3_values, w_values, frac)
    for w, row in zip(w_values, frac):
        print(f"w3={w}:", " ".join(f"{x3}:{v:.2f}" for x3, v in zip(x3_values, row)))

    # mortality: how the choice between central and edge houses changes when mosquitoes can die en route
    x3_m, mu_m = [-5, -4.5, -4, -3.5, -3, -2], (0.0, 1 / 50, 1 / 20, 1 / 10)
    arrive, central, share = mortality_sweep(x3_m, mu_m)
    plot_mortality(x3_m, mu_m, central, share)
    for a, mu in enumerate(mu_m):
        print(f"mu={mu:.3f}: arrive " + " ".join(f"{v:.2f}" for v in arrive[a]) +
              " | central share of arrivals " + " ".join(f"{v:.2f}" for v in share[a]))
