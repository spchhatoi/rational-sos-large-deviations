"""Figure 1 from the data written by scripts/figure1_data.jl.

    python3 scripts/figure1.py        ->  figures/figure1.pdf

Panels: (a) potential, (b)-(d) particle positions over time (log colour scale)
for plain Monte Carlo, cloning and the SOS sampler, (e) invariant densities of
(1) ("original") and of (32) with a = a* ("controlled").
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

ALPHA, T, EVERY_T = 10, 32.0, 0.1
LOW, HIGH = -1.6, 1.6

curves = np.genfromtxt("results/figure1_curves.csv", delimiter=",", names=True)
panels = [("plain", "(b) plain Monte Carlo"), ("cloning", "(c) cloning"), ("sos", "(d) SOS sampler")]
counts = {name: np.loadtxt(f"results/figure1_{name}.csv", delimiter=",") for name, _ in panels}

# Critical points of V = α(x² − 1)² + 2x and the two barrier heights.
roots = np.sort(np.roots([4 * ALPHA, 0, -4 * ALPHA, 2]).real)
V = lambda x: ALPHA * (x**2 - 1) ** 2 + 2 * x
xminus, xbarrier, xplus = roots
dV_minus, dV_plus = V(xbarrier) - V(xminus), V(xbarrier) - V(xplus)

plt.rcParams.update({"font.size": 9})
fig, axes = plt.subplots(1, 5, figsize=(7.6, 3.0), sharey=True,
                         gridspec_kw={"width_ratios": [0.8, 1.6, 1.6, 1.6, 0.6]})

ax = axes[0]
ax.plot(curves["V"], curves["x"], color="black", lw=1.2)
ax.set_xlim(curves["V"].min() - 1, V(xbarrier) + 4)
for x, label, side in ((xplus, "favoured\nwell", 0.97), (xbarrier, "barrier", 0.05),
                       (xminus, "deep well\n(start)", 0.97)):
    ax.text(side, x, label, transform=ax.get_yaxis_transform(), ha="right" if side > 0.5 else "left",
            va="center", fontsize=7)
ax.set_title("(a) potential", fontsize=9)
ax.set_xlabel(r"$V(x)$")
ax.set_ylabel(r"$x$")
ax.text(0.05, 0.97, rf"$\Delta V_- \approx {dV_minus:.0f}$" + "\n" + rf"$\Delta V_+ \approx {dV_plus:.0f}$",
        transform=ax.transAxes, va="top", fontsize=7)

vmax = max(c.max() for c in counts.values())
for ax, (name, title) in zip(axes[1:4], panels):
    image = np.where(counts[name] > 0, counts[name], np.nan).T
    ax.imshow(image, origin="lower", aspect="auto", extent=(0, T, LOW, HIGH),
              norm=LogNorm(vmin=1, vmax=vmax), cmap="Blues", interpolation="nearest")
    for x in (xminus, xbarrier, xplus):
        ax.axhline(x, color="grey", lw=0.5, ls=":")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel(r"time $t$")

ax = axes[4]
ax.fill_betweenx(curves["x"], 0, curves["density_original"], color="0.75", label="original")
ax.plot(curves["density_controlled"], curves["x"], color="black", lw=1.2, label="controlled")
ax.text(0.95, xminus + 0.25, "original", transform=ax.get_yaxis_transform(), ha="right", fontsize=7, color="0.4")
ax.text(0.95, xplus + 0.25, "controlled\n" + r"$a = a^\star$", transform=ax.get_yaxis_transform(),
        ha="right", fontsize=7)
ax.set_xticks([])
ax.set_xlabel("density")
ax.set_title("(e)", fontsize=9)
ax.set_ylim(LOW, HIGH)

fig.tight_layout(w_pad=0.4)
fig.savefig("figures/figure1.pdf")
print("wrote figures/figure1.pdf")
