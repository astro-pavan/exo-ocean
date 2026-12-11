"""How many spherical-harmonic χ/ψ coefficients the emulator's near-surface winds need, in geographic and tidally locked coordinates:
re-emulate every solved planet of the convergence sweep, decompose its wind, and measure the reconstruction error when keeping the K most
energetic real coefficients per planet, or a fixed set of K chosen by median energy over the sweep.

    /data/pt426/ocean-venv/bin/python experiments/tests/wind_decomposition_test.py
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src", "climate"))
import climate_emulator as ce
from spherical_harmonic_winds import decompose_winds, mode_energy, truncate, reconstruct_winds, compare_winds, to_tidally_locked

SWEEP = os.path.join(ROOT, "output", "winds", "convergence_sweep.csv")
FIELDS = os.path.join(ROOT, "output", "winds", "sweep_fields.npz")
FIGURE = os.path.join(ROOT, "figures", "wind_decomposition_test.png")
ORDINAL_BLUE = ("#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b")  # as in src/climate/wind_scaling.py


def emulate_sweep_fields(path=SWEEP, out=FIELDS):
    """Lowest-level u, v and air density of every solved sweep planet, cached to `out`."""
    if os.path.exists(out):
        return dict(np.load(out))
    d = pd.read_csv(path)
    d = d[d.status == "ok"].reset_index(drop=True)
    u, v, rho = (np.empty((len(d), 32, 64)) for _ in range(3))
    for P_rot, g in d.groupby("P_rot"):
        inputs = {}
        for i in g.index:  # [Fe/H] differs between rows, so build each row's inputs and concatenate
            row = ce.planet_inputs(d.M_star[i], P_rot, d.CO2[i], d.P0[i], GCM=d.GCM[i], feh=d.feh[i])
            inputs = {k: list(inputs.get(k, [])) + list(np.atleast_1d(row[k])) for k in row}
        f = ce.predict({k: np.asarray(x) if k != "GCM" else x for k, x in inputs.items()}, ["u_0", "v_0", "temperature_0", "specific_humidity_0"])
        u[g.index], v[g.index] = f["u_0"], f["v_0"]
        rho[g.index] = ce.air_density(g.P0.values[:, None, None], g.CO2.values[:, None, None], 0.0, f["temperature_0"], f["specific_humidity_0"])
    fields = {"u": u, "v": v, "rho": rho} | {k: d[k].values.astype(float) for k in ("P_rot", "P0", "T_day", "T_night")}
    np.savez(out, **fields)
    return fields


def coeffs_needed(top, Ks, key, tol):
    """Smallest K in Ks with error < tol, per planet (NaN if never reached)."""
    n = len(top[Ks[0]][key])
    return np.array([next((K for K in Ks if top[K][key][i] < tol), np.nan) for i in range(n)])


def main():
    f = emulate_sweep_fields()
    lat, lon = ce.LAT, ce.LON
    frames = {"geographic": decompose_winds(f["u"], f["v"], lat, lon)}
    frames["tidally locked"] = to_tidally_locked(frames["geographic"])
    err = lambda hh: compare_winds(f["u"], f["v"], *reconstruct_winds(hh), lat, lon, f["rho"])
    keys = ("rel_wind", "rel_stress", "rel_curl")
    Ks = [1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 25, 30, 40, 50, 60, 80, 100]
    top = {}
    for name, h in frames.items():
        Ec, Ep = mode_energy(h)
        tot = Ec.sum(-1) + Ep.sum(-1)
        print(f"\n=== {name} frame ({len(f['u'])} planets); χ fraction of mean |u|^2: median {np.median(Ec.sum(-1) / tot):.2f}")
        E = np.concatenate([Ec, Ep], -1) / tot[:, None]
        labels = [f"χ({m},{n})" for m, n in zip(h["m"], h["n"])] + [f"ψ({m},{n})" for m, n in zip(h["m"], h["n"])]
        order = np.argsort(-np.median(E, 0))
        cum = np.cumsum(np.median(E, 0)[order])
        print("most energetic (m, n) modes: median [10th-90th pct] fraction of mean |u|^2, cumulative median")
        for k in order[:12]:
            print(f"  {labels[k]:>9}: {np.median(E[:, k]):.3f} [{np.percentile(E[:, k], 10):.3f}-{np.percentile(E[:, k], 90):.3f}]  cum {cum[list(order).index(k)]:.3f}")
        top[name] = {K: err(truncate(h, n_coeffs=K)) for K in Ks}
        print("K most energetic real coefficients per planet: median/90th pct error")
        for K in Ks:
            print(f"  K={K:3d}: " + "  ".join(f"{k} {np.median(top[name][K][k]):.3f}/{np.percentile(top[name][K][k], 90):.3f}" for k in keys))
        for k in keys[:2]:
            for tol in (0.2, 0.1, 0.05):
                need = coeffs_needed(top[name], Ks, k, tol)
                print(f"  real coeffs for {k} < {tol:.0%}: median {np.nanmedian(need):g}, 90th pct {np.nanpercentile(need, 90):g}, "
                      f"not reached by K={Ks[-1]}: {np.isnan(need).sum()}")

    # A fixed basis (same modes for every planet) is what a fitted analytic model would use: rank by median energy over the sweep
    print("\nfixed basis: the K real coefficients with the largest median energy over the sweep, used for every planet")
    fixed = {}
    for name, h in frames.items():
        w = np.where(h["m"] == 0, 0.5, 1.0) * h["n"] * (h["n"] + 1.0) / h["radius"] ** 2
        parts = [x for c in (h["chi"], h["psi"]) for x in (c.real, c.imag)]
        E = np.concatenate([w * x ** 2 for x in parts], -1)
        order = np.argsort(-np.median(E / E.sum(-1, keepdims=True), 0))
        fixed[name] = {}
        for K in Ks:
            keep = np.zeros(E.shape[-1], dtype=bool)
            keep[order[:K]] = True
            kp = np.split(keep, 4)
            hh = h | {"chi": np.where(kp[0], parts[0], 0) + 1j * np.where(kp[1], parts[1], 0),
                      "psi": np.where(kp[2], parts[2], 0) + 1j * np.where(kp[3], parts[3], 0)}
            fixed[name][K] = err(hh)
        print(f"  {name}: " + "  ".join(f"K={K} wind {np.median(fixed[name][K]['rel_wind']):.3f} stress {np.median(fixed[name][K]['rel_stress']):.3f}"
                                         for K in (4, 8, 16, 30, 60)))

    # Figure: median error vs real coefficients kept, per frame; solid = per-planet best K, dashed = fixed basis
    colours = {"geographic": "#2a78d6", "tidally locked": "#eb6834"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, k in zip(axes, keys):
        for name in frames:
            med = [np.median(top[name][K][k]) for K in Ks]
            ax.fill_between(Ks, [np.percentile(top[name][K][k], 10) for K in Ks], [np.percentile(top[name][K][k], 90) for K in Ks],
                            color=colours[name], alpha=0.15, lw=0)
            ax.plot(Ks, med, color=colours[name], lw=2, marker="o", ms=5, mec="white", label=f"{name}, per-planet modes")
            ax.plot(Ks, [np.median(fixed[name][K][k]) for K in Ks], color=colours[name], lw=1.5, ls="--", label=f"{name}, fixed basis")
        for tol in (0.1, 0.05):
            ax.axhline(tol, color="#9a9a9a", lw=1, ls=":")
        ax.set(xscale="log", yscale="log", xlabel="real coefficients kept", title=k.replace("rel_", "relative RMS error: "))
        ax.set_xticks(Ks[::2], [str(K) for K in Ks[::2]])
        ax.grid(alpha=0.25, lw=0.6)
    axes[0].set_ylabel("over sweep planets (median, 10-90%)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(FIGURE), exist_ok=True)
    fig.savefig(FIGURE, dpi=150)
    print(f"figure -> {os.path.normpath(FIGURE)}")


if __name__ == "__main__":
    main()
