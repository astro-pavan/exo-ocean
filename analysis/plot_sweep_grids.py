"""
Surface temperature relative to the forcing, (T − T_night)/(T_day − T_night), and currents of the 1 km sweeps as multi-panel figures.

Panels have T_day across and P_rot up: constkappa1km (one figure per wind pressure), nowind1km, and
norot (one row, 1000 m deep). Every panel of every figure shares one colour scale; the arrow scale is
shared within each sweep (no-wind currents are far weaker than wind-driven ones).

--colour u colours by the surface zonal velocity on a symmetric log scale, so weak and strong runs both show.
--colour w colours by the vertical velocity (W_FILTER_PASSES Shapiro passes, symmetric log scale) at the
  top cell or --depth, or averaged over the warm layer or the full depth with --w-layer warm|full, or the
  time mean of the _surface file (w on the top cell's lower face, with time-mean surface currents) with
  --w-layer mean.
--colour q_east colours by the depth-integrated eastward heat flux ρ₀c_p∫(T − T_night)u dz over (T_day − T_night).
--section draws the latitude-depth section through the substellar longitude instead (colour T or u,
  streamlines of (v, w)), for every κ given to --kv.

    /data/pt426/big-venv/bin/python analysis/plot_sweep_grids.py [--kv 1e-4] [--ref-speed 2] [--sweeps constkappa nowind norot] [--colour T|q_east]
"""

import argparse
import contextlib
import io
import os
import re
import sys
import tomllib
import warnings
from collections.abc import Callable, Iterator

import matplotlib.pyplot as plt
import netCDF4
import numpy as np
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import CenteredNorm, Normalize, SymLogNorm
from matplotlib.figure import Figure
from matplotlib.gridspec import SubplotSpec
from numpy.typing import NDArray

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from analysis.paths import FIG_DIR, OUTPUT_DIR  # noqa: E402
from analysis.plotting_2d import (  # noqa: E402
    COLOUR_MAPS,
    REFERENCE_PERCENTILE,
    W_FILTER_ORDER,
    arrow_key,
    horizontal_circulation,
    meridional_section,
    round_1sf,
)
from analysis.simulation_reader import (  # noqa: E402
    SECONDS_PER_DAY,
    SimulationData,
    faces_to_centres,
    nearest_index,
    open_output,
    shapiro_filter,
)

plt.switch_backend("Agg")

# run-name patterns: groups (T_day, P_rot, figure key, κ); norot has no rotation and is kept at 1000 m depth
SWEEPS = {
    "constkappa": re.compile(
        r"constkappa1km_Tday(?P<T_day>[\d.]+)_P(?P<P>[\d.]+)_wind(?P<key>[\d.]+)bar_kv(?P<kv>.+)$"
    ),
    "nowind": re.compile(
        r"nowind1km_Tday(?P<T_day>[\d.]+)_P(?P<P>[\d.]+)_kv(?P<kv>.+)$"
    ),
    "norot": re.compile(r"norot_Tday(?P<T_day>[\d.]+)_D1000m_kv(?P<kv>.+)$"),
}
COLOURS = {  # colour bar label and title fragment per --colour
    "T": ("(T − T_night) / (T_day − T_night)", "surface temperature relative to T_day"),
    "q_east": (
        "ρ₀c_p∫(T − T_night)u dz / (T_day − T_night)  (GW m⁻¹ K⁻¹)",
        "depth-integrated eastward heat flux per K of forcing",
    ),
    "u": (
        "Surface zonal velocity u (m/s), symmetric log scale",
        "surface zonal velocity",
    ),
    "w": (
        "Vertical velocity w (m/day, positive up), symmetric log scale",
        "vertical velocity",
    ),
}
ARROW_COLUMNS = 18  # quiver arrows across each panel
W_FILTER_PASSES = 2  # Shapiro passes on w, as plotting_2d's w_filter_passes
TOP_PERCENTILE = 99.9  # colour range: this percentile of |field| over all runs
LINEAR_PERCENTILE = 10  # symmetric log scales are linear below this percentile of the per-run median |field|
SECTION_DEPTH_TICKS = (0, 25, 100, 250, 500, 1000, 2000, 4000, 8000)  # m
DPI = 300


@contextlib.contextmanager
def quiet() -> Iterator[None]:
    """Silence warnings and printed output, e.g. SimulationData's loading messages."""
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        yield


def parameters(name: str) -> dict:
    """The run's parameter file."""
    with open(OUTPUT_DIR / f"{name}_parameters.toml", "rb") as f:
        return tomllib.load(f)


def sweep_figures(
    sweep: str, kv: str
) -> dict[tuple[str, str], dict[tuple[float, float], str]]:
    """{(file stem, title): {(P_rot, T_day): run name}} of the finished runs of one sweep and κ; P_rot is 0 for no rotation."""
    figures = {}
    for path in OUTPUT_DIR.glob("*.nc"):
        m = SWEEPS[sweep].match(path.stem)
        # skip other runs, and never read a run still being written
        if not m or m["kv"] != kv or "finished" not in parameters(path.stem):
            continue

        d = m.groupdict()
        if sweep == "constkappa":
            wind = float(d["key"])
            key = (
                f"kv{kv}_wind{wind:g}bar",
                f"constkappa1km, {wind:g} bar wind, κ = {kv} m²/s",
            )
        elif sweep == "nowind":
            key = (f"kv{kv}_nowind", f"nowind1km, no wind, κ = {kv} m²/s")
        else:
            key = (
                f"kv{kv}_norot",
                f"norot, no rotation or wind, 1000 m deep, κ = {kv} m²/s",
            )

        figures.setdefault(key, {})[(float(d.get("P") or 0), float(d["T_day"]))] = (
            path.stem
        )
    return figures


def run_names(figures: dict) -> list[str]:
    """Every run name in {figure group: {(stem, title): {(P_rot, T_day): run}}}."""
    return [
        name
        for group in figures.values()
        for cells in group.values()
        for name in cells.values()
    ]


def forcing(name: str) -> tuple[float, float]:
    """(T_day, T_night) of the run, °C."""
    planet = parameters(name)["planet"]
    return planet["T_day"], planet["T_night"]


def relative(T: NDArray, name: str) -> NDArray:
    """(T − T_night) / (T_day − T_night) with the run's forcing temperatures."""
    T_day, T_night = forcing(name)
    return (T - T_night) / (T_day - T_night)


def load(name: str) -> SimulationData:
    """The run's last snapshot, quietly."""
    with quiet():
        return SimulationData(str(OUTPUT_DIR / f"{name}.nc"))


def load_relative(name: str) -> SimulationData:
    """The run's last snapshot with T as the relative temperature, which only the colour uses here."""
    sim = load(name)
    sim.T = relative(sim.T, name)
    return sim


def per_run(
    names: list[str], compute: Callable[[str], NDArray | tuple], label: str
) -> dict[str, NDArray | tuple]:
    """{run: compute(run)} for every run, with a progress line."""
    maps = {}
    for n, name in enumerate(names, 1):
        maps[name] = compute(name)
        print(f"  {label} {n}/{len(names)}", end="\r", flush=True)
    return maps


def symlog_norm(top: float, medians: list[float]) -> SymLogNorm:
    """Symmetric log norm to ±top, linear below the LINEAR_PERCENTILE of the per-run medians, both rounded to 1 s.f."""
    linthresh = round_1sf(np.percentile(medians, LINEAR_PERCENTILE))
    return SymLogNorm(
        linthresh=linthresh, vmin=-round_1sf(top), vmax=round_1sf(top), base=10
    )


def heat_flux(name: str) -> NDArray:
    """ρ₀c_p∫(T − T_night)u dz / (T_day − T_night) in W m⁻¹ K⁻¹ on the (lat, lon) grid."""
    T_day, T_night = forcing(name)
    return load(name).column_eastward_heat_flux(T_ref=T_night) / (T_day - T_night)


def layer_mean_w(sim: SimulationData, layer: str) -> NDArray:
    """
    Thickness-weighted mean w (m/s) after W_FILTER_PASSES Shapiro passes, shape (lat, lon).

    layer is 'full' for the full depth or 'warm' for the surface to the local thermocline depth
    (the top cell where that is undefined, e.g. the nightside).
    """
    w = shapiro_filter(sim.w, order=W_FILTER_ORDER, passes=W_FILTER_PASSES)
    if layer == "full":
        return sim.vertical_mean(w)

    D = np.nan_to_num(sim.thermocline_depth(), nan=0.0)
    # cells above the thermocline, at least the top cell
    inside = sim.z[:, None, None] >= -np.maximum(D, -sim.z[-1])[None]
    return sim.vertical_mean(np.where(inside, w, np.nan))


def surface_mean(name: str) -> tuple[NDArray, NDArray, NDArray]:
    """
    Time means over every snapshot of the run's _surface file, each shape (lat, lon).

    w (m/s) on the top cell's lower face after W_FILTER_PASSES Shapiro passes, and u, v (m/s) of the
    top cell with v moved to the cell centres.
    """
    with open_output(OUTPUT_DIR / f"{name}_surface.nc") as ds:
        w, u, v = (
            np.asarray(ds[k][:, 0], dtype=float).mean(axis=0) for k in ("w", "u", "v")
        )

    return (
        shapiro_filter(w, order=W_FILTER_ORDER, passes=W_FILTER_PASSES),
        u,
        faces_to_centres(v, axis=0),
    )


def section_ranges(names: list[str]) -> tuple[float, float, float, list[float]]:
    """
    Colour ranges on the substellar meridional section (the column nearest lon = 0) of every run's last snapshot.

    Returns
    -------
    T_min, T_max : float
        Range of the relative temperature.
    u_top : float
        Largest TOP_PERCENTILE of |u| (m/s) over the runs.
    u_median : list of float
        Median |u| (m/s) of each run.
    """
    T_min, T_max, u_top, u_median = np.inf, -np.inf, [], []
    for name in names:
        with netCDF4.Dataset(OUTPUT_DIR / f"{name}.nc") as ds:
            i = nearest_index(ds["λ_caa"][:], 0)
            T = relative(np.asarray(ds["T"][-1, :, :, i], dtype=float), name)
            u = np.asarray(ds["u"][-1, :, :, i], dtype=float)

        T_min, T_max = min(T_min, np.nanmin(T)), max(T_max, np.nanmax(T))
        u_top.append(np.nanpercentile(np.abs(u), TOP_PERCENTILE))
        u_median.append(np.nanmedian(np.abs(u)))
    return T_min, T_max, max(u_top), u_median


def surface_ranges(names: list[str]) -> tuple[float, float, float, float, list[float]]:
    """
    Colour and arrow ranges over the top level of every run's last snapshot.

    Returns
    -------
    T_min, T_max : float
        Range of the relative temperature.
    ref_speed : float
        The 90th percentile over runs of their 95th-percentile surface speed (m/s), so only the
        fastest runs' arrows overrun their spacing.
    u_top : float
        Largest TOP_PERCENTILE of the surface |u| (m/s) over the runs.
    u_median : list of float
        Median surface |u| (m/s) of each run.
    """
    T_min, T_max, speeds, u_top, u_median = np.inf, -np.inf, [], [], []
    for name in names:
        with netCDF4.Dataset(OUTPUT_DIR / f"{name}.nc") as ds:
            # the top level is the last z index
            T = relative(np.asarray(ds["T"][-1, -1], dtype=float), name)
            u, v = (
                np.asarray(ds["u"][-1, -1], dtype=float),
                np.asarray(ds["v"][-1, -1], dtype=float),
            )

        T_min, T_max = min(T_min, np.nanmin(T)), max(T_max, np.nanmax(T))
        speeds.append(
            np.nanpercentile(
                np.hypot(u, faces_to_centres(v, axis=0)), REFERENCE_PERCENTILE
            )
        )
        u_top.append(np.nanpercentile(np.abs(u), TOP_PERCENTILE))
        u_median.append(np.nanmedian(np.abs(u)))
    return T_min, T_max, round_1sf(np.percentile(speeds, 90)), max(u_top), u_median


def w_ranges(names: list[str], depth: float | None) -> tuple[float, list[float]]:
    """Largest TOP_PERCENTILE of |w| (m/day) over all runs and the per-run medians, at the cell centre nearest depth (m; None for the top cell)."""
    w_top, w_median = [], []
    for name in names:
        with netCDF4.Dataset(OUTPUT_DIR / f"{name}.nc") as ds:
            z = np.asarray(ds["z_aac"][:])
            k = len(z) - 1 if depth is None else nearest_index(z, -depth)
            w_faces = (
                np.asarray(ds["w"][-1, k], dtype=float),
                np.asarray(ds["w"][-1, k + 1], dtype=float),
            )

        # faces k, k + 1 to centre k
        w = 0.5 * (w_faces[0] + w_faces[1]) * SECONDS_PER_DAY
        w = shapiro_filter(w, order=W_FILTER_ORDER, passes=W_FILTER_PASSES)
        w_top.append(np.nanpercentile(np.abs(w), TOP_PERCENTILE))
        w_median.append(np.nanmedian(np.abs(w)))
    return max(w_top), w_median


def panel_layout(
    cells: dict[tuple[float, float], str], panel_height: float
) -> tuple[Figure, list[tuple[int, int, float, float, str, SubplotSpec]], int]:
    """
    Figure for panels {(P_rot, T_day): run} with rows P_rot (increasing upward) and columns T_day.

    Returns
    -------
    fig : Figure
    panels : list of tuple
        (row, column, P_rot, T_day, run, gridspec cell) of each run.
    n_rows : int
    """
    T_days = sorted({t for _, t in cells})
    periods = sorted({p for p, _ in cells})
    fig = plt.figure(
        figsize=(3.2 * len(T_days) + 1.5, panel_height * len(periods) + 1.2),
        layout="constrained",
    )
    grid = fig.add_gridspec(len(periods), len(T_days))

    panels = [
        (row, col, P, T_day, cells[(P, T_day)], grid[row, col])
        for row, P in enumerate(reversed(periods))
        for col, T_day in enumerate(T_days)
        if (P, T_day) in cells
    ]
    return fig, panels, len(periods)


def period_label(P: float) -> str:
    return "no rotation" if P == 0 else f"P = {P:g} d"


def shared_colourbar(
    fig: Figure, axes: list[Axes], norm: Normalize, colour: str, label: str, n_rows: int
) -> None:
    """One colour bar for every panel."""
    fig.colorbar(
        ScalarMappable(norm, COLOUR_MAPS[colour]),
        ax=axes,
        label=label,
        extend="neither" if colour == "T" else "both",
        shrink=0.6 if n_rows > 2 else 1.0,
    )


def section_figure(
    cells: dict[tuple[float, float], str], title: str, norm: Normalize, colour: str
) -> Figure:
    """Substellar latitude-depth sections, coloured by colour ('T' relative, or 'u'), with streamlines of (v, w); layout as panel_layout."""
    fig, panels, n_rows = panel_layout(cells, panel_height=1.9)
    axes = []
    for row, col, P, T_day, name, slot in panels:
        sim = load_relative(name)
        with quiet():
            ax = meridional_section(
                sim,
                lon=0,
                style="stream",
                polar=False,
                colour=colour,
                slot=slot,
                norm=norm,
                colorbar=False,
                density=0.6,
            )

        bottom = float(np.sum(sim.dz))
        # square-root depth axis: room for the warm layer
        ax.set_yscale(
            "function", functions=(lambda d: np.sqrt(np.maximum(d, 0)), np.square)
        )
        ax.set(
            xlabel="",
            ylabel="",
            xticks=range(-60, 61, 30),
            ylim=(bottom, 0),
            yticks=[d for d in SECTION_DEPTH_TICKS if d <= bottom + 1],
        )
        ax.tick_params(labelbottom=row == n_rows - 1, labelleft=col == 0, labelsize=8)

        if row == 0:
            ax.set_title(f"T_day = {T_day:g} °C", fontsize=11)
        if col == 0:
            ax.set_ylabel(period_label(P) + "\ndepth (m)", fontsize=10)
        if row == n_rows - 1:
            ax.set_xlabel("Latitude (°)", fontsize=9)
        axes.append(ax)

    label = (
        "(T − T_night) / (T_day − T_night)"
        if colour == "T"
        else "Zonal velocity u (m/s), symmetric log scale"
    )
    shared_colourbar(fig, axes, norm, colour, label, n_rows)

    what = "temperature relative to T_day" if colour == "T" else "zonal velocity"
    fig.suptitle(
        f"{title}: {what} and (v, w) streamlines on the substellar meridian (T_night = 0 °C)",
        fontsize=13,
    )
    return fig


def grid_figure(
    cells: dict[tuple[float, float], str],
    title: str,
    norm: Normalize,
    ref_speed: float,
    colour: str = "T",
    heat_flux: dict[str, NDArray] | None = None,
    depth: float | None = None,
    w_maps: dict | None = None,
    w_layer: str = "top",
) -> Figure:
    """
    Surface maps of each run in cells {(P_rot, T_day): run}; layout as panel_layout.

    Parameters
    ----------
    ref_speed : float
        Speed (m/s) drawn one arrow spacing long.
    colour : str
        A key of COLOURS.
    heat_flux : dict or None
        {run: map} for colour = 'q_east'.
    depth : float or None
        Depth (m) of the level shown; None for the top cell.
    w_maps : dict or None
        {run: layer-mean w} or, for w_layer = 'mean', {run: (w, u, v)}, shown at the top level.
    w_layer : str
        'top', 'warm', 'full' or 'mean', as --w-layer.
    """
    fig, panels, n_rows = panel_layout(cells, panel_height=1.75)
    axes = []
    for row, col, P, T_day, name, slot in panels:
        sim = load_relative(name)

        if colour == "q_east":
            # the normalised map, as column_eastward_heat_flux's T_ref = 0
            sim._column_heat_flux = {0.0: heat_flux[name]}
        if w_maps is not None:  # shown at the top level, already filtered
            sim.w = sim.w.copy()
            if w_layer == "mean":
                sim.u, sim.v = sim.u.copy(), sim.v.copy()
                sim.w[-1], sim.u[-1], sim.v[-1] = w_maps[name]
            else:
                sim.w[-1] = w_maps[name]

        with quiet():
            level = -1 if depth is None else nearest_index(sim.z, -depth)
            ax = horizontal_circulation(
                sim,
                style="quiver",
                projection="mollweide",
                colour=colour,
                slot=slot,
                norm=norm,
                level=level,
                w_filter_passes=0 if w_maps is not None else W_FILTER_PASSES,
                ref_speed=ref_speed,
                n_arrows=(ARROW_COLUMNS, ARROW_COLUMNS // 2),
                colorbar=False,
                arrow_key=False,
                substellar=True,
            )

        ax.set(xlabel="", ylabel="", xticklabels=[], yticklabels=[])
        if row == 0:
            ax.set_title(f"T_day = {T_day:g} °C", fontsize=11)
        if col == 0:
            ax.set_ylabel(period_label(P), fontsize=11)
        axes.append(ax)

    shared_colourbar(fig, axes, norm, colour, COLOURS[colour][0], n_rows)
    fig.draw_without_rendering()
    # key in the bottom-right panel; arrows are one spacing (the equator over ARROW_COLUMNS) long at ref_speed
    last = axes[-1]
    arrow_key(last, last.bbox.width / ARROW_COLUMNS, f"{ref_speed:g} m/s")

    if colour == "w" and w_layer == "mean":
        what = "time-mean vertical velocity at 11 m and time-mean surface currents"
    elif colour == "w" and w_layer != "top":
        layer = "warm-layer" if w_layer == "warm" else "full-depth"
        what = f"{layer} mean vertical velocity and surface currents"
    elif colour == "w":
        where = "surface" if depth is None else f"{depth:g} m"
        what = f"{COLOURS[colour][1]} and currents at the {where}"
    else:
        what = f"{COLOURS[colour][1]}, and surface currents"
    fig.suptitle(f"{title}: {what} (T_night = 0 °C)", fontsize=13)
    return fig


def save(fig: Figure, name: str, n_panels: int) -> None:
    out = FIG_DIR / name
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    print(f"saved {out} ({n_panels} panels)", flush=True)


def section_main(args: argparse.Namespace) -> None:
    """--section: one figure per sweep, wind pressure and κ, all sharing one colour scale."""
    figures = {
        (kv, sweep): sweep_figures(sweep, kv) for kv in args.kv for sweep in args.sweeps
    }
    names = run_names(figures)
    T_min, T_max, u_max, u_median = section_ranges(names)

    if args.colour == "T":
        norm = Normalize(T_min, T_max)
    elif args.colour == "u":
        norm = symlog_norm(u_max, u_median)
    else:
        raise SystemExit("--section supports --colour T or u")

    linear = f", linear within ±{norm.linthresh:g}" if args.colour == "u" else ""
    print(
        f"{len(names)} runs; {args.colour} colour range {norm.vmin:.3g} to {norm.vmax:.3g}{linear}",
        flush=True,
    )

    for sweep_figs in figures.values():
        for (stem, title), cells in sorted(sweep_figs.items()):
            save(
                section_figure(cells, title, norm, args.colour),
                f"section_{args.colour}_grid_{stem}.png",
                len(cells),
            )


def surface_main(args: argparse.Namespace) -> None:
    """Surface maps: one figure per sweep and wind pressure, all sharing one colour scale."""
    if len(args.kv) > 1:
        raise SystemExit("surface maps take one --kv at a time")
    kv = args.kv[0]

    figures = {sweep: sweep_figures(sweep, kv) for sweep in args.sweeps}
    names = run_names(figures)
    ranges = {
        sweep: surface_ranges(run_names({sweep: f}))
        for sweep, f in figures.items()
        if f
    }

    heat_flux_maps = w_maps = None
    if args.colour == "T":
        norm = Normalize(
            min(r[0] for r in ranges.values()), max(r[1] for r in ranges.values())
        )
    elif args.colour == "u":
        norm = symlog_norm(
            max(r[3] for r in ranges.values()),
            [m for r in ranges.values() for m in r[4]],
        )
    elif args.colour == "w" and args.w_layer != "top":
        if args.w_layer == "mean":
            w_maps = per_run(names, surface_mean, "w")
        else:
            w_maps = per_run(
                names, lambda name: layer_mean_w(load(name), args.w_layer), "w"
            )
        w_abs = [
            np.abs(m[0] if args.w_layer == "mean" else m) * SECONDS_PER_DAY
            for m in w_maps.values()
        ]
        norm = symlog_norm(
            max(np.nanpercentile(a, TOP_PERCENTILE) for a in w_abs),
            [np.nanmedian(a) for a in w_abs],
        )
    elif args.colour == "w":
        norm = symlog_norm(*w_ranges(names, args.depth))
    else:
        heat_flux_maps = per_run(names, heat_flux, "heat flux")
        q_abs = np.abs(np.concatenate([q.ravel() for q in heat_flux_maps.values()]))
        # GW, as horizontal_circulation shows it
        norm = CenteredNorm(halfrange=np.percentile(q_abs, 99.5) / 1e9)

    linear = f", linear within ±{norm.linthresh:g}" if args.colour in ("u", "w") else ""
    arrows = ", ".join(f"{k} {r[2]:g} m/s" for k, r in ranges.items())
    print(
        f"{args.colour} colour range {norm.vmin:.3g} to {norm.vmax:.3g}{linear}; arrow scales {arrows}",
        flush=True,
    )

    depth = args.depth if args.colour == "w" else None
    if args.colour == "w" and args.w_layer != "top":
        tag = f"_{args.w_layer}"
    elif depth is not None:
        tag = f"_{depth:g}m"
    else:
        tag = ""

    for sweep, sweep_figs in figures.items():
        for (stem, title), cells in sorted(sweep_figs.items()):
            ref_speed = args.ref_speed or ranges[sweep][2]
            fig = grid_figure(
                cells,
                title,
                norm,
                ref_speed,
                args.colour,
                heat_flux_maps,
                depth,
                w_maps,
                args.w_layer,
            )
            save(fig, f"horizontal_{args.colour}{tag}_grid_{stem}.png", len(cells))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--kv",
        nargs="+",
        default=["1e-4"],
        help="κ_vertical as written in the run names (several with --section)",
    )
    parser.add_argument(
        "--section",
        action="store_true",
        help="substellar meridional sections instead of surface maps",
    )
    parser.add_argument(
        "--ref-speed",
        type=float,
        default=None,
        help="speed (m/s) drawn one arrow spacing long; default from the runs",
    )
    parser.add_argument(
        "--sweeps", nargs="+", default=list(SWEEPS), choices=list(SWEEPS)
    )
    parser.add_argument("--colour", default="T", choices=list(COLOURS))
    parser.add_argument(
        "--depth",
        type=float,
        default=None,
        help="--colour w only: depth (m) of the level shown; default the top cell",
    )
    parser.add_argument(
        "--w-layer",
        default="top",
        choices=("top", "warm", "full", "mean"),
        help="--colour w only: one level (top or --depth), the mean over the warm layer or the full depth, "
        "or the time mean of the _surface file",
    )

    args = parser.parse_args()
    if args.section:
        section_main(args)
    else:
        surface_main(args)
