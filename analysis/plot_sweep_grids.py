# Surface temperature relative to the forcing, (T − T_night)/(T_day − T_night), and currents of the 1 km sweeps as multi-panel figures with
# T_day across and P_rot up: constkappa1km (one figure per wind pressure), nowind1km, and norot (one row, 1000 m deep). Every panel of every
# figure shares one colour scale; the arrow scale is shared within each sweep (no-wind currents are far weaker than wind-driven ones).
# --colour u colours by the surface zonal velocity on a symmetric log scale, so weak and strong runs both show;
# --colour w colours by the vertical velocity (2 Shapiro passes against the grid-scale checkerboard, symmetric log scale) at
# the top cell or --depth, or averaged over the warm layer or the full depth with --w-layer warm|full, or the time mean of the
# _surface file (w on the top cell's lower face, with time-mean surface currents) with --w-layer mean;
# --section draws the latitude-depth section through the substellar longitude instead (colour T or u, streamlines of (v, w)),
# for every κ given to --kv;
# --colour q_east colours by the depth-integrated eastward heat flux ρ₀c_p∫(T − T_night)u dz over (T_day − T_night) instead.
#   /data/pt426/big-venv/bin/python analysis/plot_sweep_grids.py [--kv 1e-4] [--ref-speed 2] [--sweeps constkappa nowind norot] [--colour T|q_east]
import argparse
import contextlib
import io
import os
import re
import sys
import tomllib
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import netCDF4
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, CenteredNorm, SymLogNorm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from analysis.paths import OUTPUT_DIR, FIG_DIR
from analysis.simulation_reader import SimulationData, shapiro_filter
from analysis.plotting_2d import horizontal_circulation, meridional_section, COLOUR_MAPS, _round_1sf, _arrow_key

# run-name patterns: groups (T_day, P_rot, figure key, κ); norot has no rotation and is kept at 1000 m depth
SWEEPS = {
    'constkappa': re.compile(r'constkappa1km_Tday(?P<T_day>[\d.]+)_P(?P<P>[\d.]+)_wind(?P<key>[\d.]+)bar_kv(?P<kv>.+)$'),
    'nowind': re.compile(r'nowind1km_Tday(?P<T_day>[\d.]+)_P(?P<P>[\d.]+)_kv(?P<kv>.+)$'),
    'norot': re.compile(r'norot_Tday(?P<T_day>[\d.]+)_D1000m_kv(?P<kv>.+)$'),
}
ARROW_COLUMNS = 18    # quiver arrows across each panel


def finished(name):
    """True once the run has finished, so a run that is still being written is never read."""
    with open(OUTPUT_DIR / f'{name}_parameters.toml', 'rb') as f:
        return 'finished' in tomllib.load(f)


def sweep_figures(sweep, kv):
    """{(file stem, title): {(P_rot, T_day): run name}} for one sweep and κ; P_rot is 0 for no rotation."""
    figures = {}
    for path in OUTPUT_DIR.glob('*.nc'):
        m = SWEEPS[sweep].match(path.stem)
        if not m or m['kv'] != kv or not finished(path.stem):
            continue
        d = m.groupdict()
        if sweep == 'constkappa':
            key = (f'kv{kv}_wind{float(d["key"]):g}bar', f'constkappa1km, {float(d["key"]):g} bar wind, κ = {kv} m²/s')
        elif sweep == 'nowind':
            key = (f'kv{kv}_nowind', f'nowind1km, no wind, κ = {kv} m²/s')
        else:
            key = (f'kv{kv}_norot', f'norot, no rotation or wind, 1000 m deep, κ = {kv} m²/s')
        figures.setdefault(key, {})[(float(d.get('P') or 0), float(d['T_day']))] = path.stem
    return figures


def forcing(name):
    """(T_day, T_night) of the run, °C."""
    with open(OUTPUT_DIR / f'{name}_parameters.toml', 'rb') as f:
        planet = tomllib.load(f)['planet']
    return planet['T_day'], planet['T_night']


def relative(T, name):
    """(T − T_night) / (T_day − T_night) with the run's forcing temperatures."""
    T_day, T_night = forcing(name)
    return (T - T_night) / (T_day - T_night)


def load(name):
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter('ignore')
        return SimulationData(str(OUTPUT_DIR / f'{name}.nc'))


def heat_flux_maps(names):
    """{run: ρ₀c_p∫(T − T_night)u dz / (T_day − T_night)} in W m⁻¹ K⁻¹ on the (lat, lon) grid."""
    maps = {}
    for n, name in enumerate(names, 1):
        T_day, T_night = forcing(name)
        maps[name] = load(name).column_eastward_heat_flux(T_ref=T_night) / (T_day - T_night)
        print(f'  heat flux {n}/{len(names)}', end='\r', flush=True)
    return maps


def layer_mean_w(sim, layer):
    """Thickness-weighted mean w (m/s) over the warm layer (surface to the local thermocline depth; the top cell where that is
    undefined, e.g. the nightside) or the full depth, of w after W_FILTER_PASSES Shapiro passes."""
    w = shapiro_filter(sim.w, order=2, passes=W_FILTER_PASSES)
    if layer == 'full':
        return sim.vertical_mean(w)
    D = np.nan_to_num(sim.thermocline_depth(), nan=0.0)
    inside = sim.z[:, None, None] >= -np.maximum(D, -sim.z[-1])[None]    # cell centres above the thermocline, at least the top cell
    dz = sim.dz[:, None, None] * inside
    return np.sum(w * dz, axis=0) / np.sum(dz, axis=0)


def w_layer_maps(names, layer):
    """{run: layer-mean w (m/s)} for every run."""
    maps = {}
    for n, name in enumerate(names, 1):
        maps[name] = layer_mean_w(load(name), layer)
        print(f'  w {n}/{len(names)}', end='\r', flush=True)
    return maps


def surface_mean_maps(names):
    """{run: (w, u, v)} time means over every snapshot of the run's _surface file: w (m/s) on the top cell's lower face, after
    W_FILTER_PASSES Shapiro passes, and u, v (m/s) of the top cell with v moved to the cell centres."""
    maps = {}
    for n, name in enumerate(names, 1):
        with netCDF4.Dataset(OUTPUT_DIR / f'{name}_surface.nc') as ds:
            _, keep = np.unique(np.asarray(ds['time'][:]), return_index=True)    # a resumed run rewrites some snapshots
            w, u, v = (np.asarray(ds[k][:, 0], float)[keep].mean(axis=0) for k in ('w', 'u', 'v'))
        maps[name] = (shapiro_filter(w, order=2, passes=W_FILTER_PASSES), u, 0.5 * (v[1:] + v[:-1]))
        print(f'  w {n}/{len(names)} ({len(keep)} snapshots)', end='\r', flush=True)
    return maps


def section_ranges(names):
    """Range of the relative temperature, the 99.9th percentile of |u| and the per-run medians of |u| on the substellar meridional
    section (the column nearest lon = 0) of every run's last snapshot."""
    T_min, T_max, u_top, u_median = np.inf, -np.inf, [], []
    for name in names:
        with netCDF4.Dataset(OUTPUT_DIR / f'{name}.nc') as ds:
            i = int(np.argmin(np.abs(np.asarray(ds['λ_caa'][:]))))
            T = relative(np.asarray(ds['T'][-1, :, :, i], float), name)
            u = np.asarray(ds['u'][-1, :, :, i], float)
        T_min, T_max = min(T_min, np.nanmin(T)), max(T_max, np.nanmax(T))
        u_top.append(np.nanpercentile(np.abs(u), 99.9))
        u_median.append(np.nanmedian(np.abs(u)))
    return T_min, T_max, max(u_top), u_median


def section_figure(cells, title, norm, colour):
    """Substellar latitude-depth sections, coloured by colour ('T' relative, or 'u'), with streamlines of (v, w); layout as grid_figure."""
    T_days = sorted({t for _, t in cells})
    periods = sorted({p for p, _ in cells})
    fig = plt.figure(figsize=(3.2 * len(T_days) + 1.5, 1.9 * len(periods) + 1.2), layout='constrained')
    grid = fig.add_gridspec(len(periods), len(T_days))
    panels = []
    for row, P in enumerate(reversed(periods)):
        for col, T_day in enumerate(T_days):
            name = cells.get((P, T_day))
            if name is None:
                continue
            sim = load(name)
            sim.T = relative(sim.T, name)    # only the colour uses T here
            with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
                warnings.simplefilter('ignore')
                ax = meridional_section(sim, lon=0, style='stream', polar=False, colour=colour, slot=grid[row, col], norm=norm,
                                        colorbar=False, density=0.6)
            bottom = float(np.sum(sim.dz))
            ax.set_yscale('function', functions=(lambda d: np.sqrt(np.maximum(d, 0)), np.square))    # square-root depth axis: room for the warm layer
            ax.set(xlabel='', ylabel='', xticks=range(-60, 61, 30), ylim=(bottom, 0),
                   yticks=[d for d in (0, 25, 100, 250, 500, 1000, 2000, 4000, 8000) if d <= bottom + 1])
            ax.tick_params(labelbottom=row == len(periods) - 1, labelleft=col == 0, labelsize=8)
            if row == 0:
                ax.set_title(f'T_day = {T_day:g} °C', fontsize=11)
            if col == 0:
                ax.set_ylabel(('no rotation' if P == 0 else f'P = {P:g} d') + '\ndepth (m)', fontsize=10)
            if row == len(periods) - 1:
                ax.set_xlabel('Latitude (°)', fontsize=9)
            panels.append(ax)
            del sim
    label = '(T − T_night) / (T_day − T_night)' if colour == 'T' else 'Zonal velocity u (m/s), symmetric log scale'
    fig.colorbar(ScalarMappable(norm, COLOUR_MAPS[colour]), ax=panels, label=label, extend='neither' if colour == 'T' else 'both',
                 shrink=0.6 if len(periods) > 2 else 1.0)
    what = 'temperature relative to T_day' if colour == 'T' else 'zonal velocity'
    fig.suptitle(f'{title}: {what} and (v, w) streamlines on the substellar meridian (T_night = 0 °C)', fontsize=13)
    return fig


def section_main(args):
    """--section: one figure per sweep, wind pressure and κ, all sharing one colour scale."""
    figures = {(kv, sweep): sweep_figures(sweep, kv) for kv in args.kv for sweep in args.sweeps}
    names = [n for f in figures.values() for cells in f.values() for n in cells.values()]
    T_min, T_max, u_max, u_median = section_ranges(names)
    if args.colour == 'T':
        norm = Normalize(T_min, T_max)
    elif args.colour == 'u':
        norm = SymLogNorm(linthresh=_round_1sf(np.percentile(u_median, 10)), vmin=-_round_1sf(u_max), vmax=_round_1sf(u_max), base=10)
    else:
        raise SystemExit('--section supports --colour T or u')
    print(f'{len(names)} runs; {args.colour} colour range {norm.vmin:.3g} to {norm.vmax:.3g}' +
          (f', linear within ±{norm.linthresh:g}' if args.colour == 'u' else ''), flush=True)
    for (kv, sweep), sweep_figs in figures.items():
        for (stem, title), cells in sorted(sweep_figs.items()):
            fig = section_figure(cells, title, norm, args.colour)
            out = FIG_DIR / f'section_{args.colour}_grid_{stem}.png'
            fig.savefig(out, dpi=300)
            plt.close(fig)
            print(f'saved {out} ({len(cells)} panels)', flush=True)


def surface_ranges(names):
    """Range of the relative temperature over the top level of every run's last snapshot, the 90th percentile over runs of their
    95th-percentile surface speed, and the 99.9th percentile and per-run medians of the surface |u|."""
    T_min, T_max, speeds, u_top, u_median = np.inf, -np.inf, [], [], []
    for name in names:
        with netCDF4.Dataset(OUTPUT_DIR / f'{name}.nc') as ds:
            T = relative(np.asarray(ds['T'][-1, -1], float), name)    # top level is the last z index
            u, v = np.asarray(ds['u'][-1, -1], float), np.asarray(ds['v'][-1, -1], float)
        T_min, T_max = min(T_min, np.nanmin(T)), max(T_max, np.nanmax(T))
        speeds.append(np.nanpercentile(np.hypot(u, 0.5 * (v[1:] + v[:-1])), 95))
        u_top.append(np.nanpercentile(np.abs(u), 99.9))
        u_median.append(np.nanmedian(np.abs(u)))
    # arrow scale: the 90th percentile, so only the fastest runs' arrows overrun their spacing
    return T_min, T_max, _round_1sf(np.percentile(speeds, 90)), max(u_top), u_median


COLOURS = {'T': ('(T − T_night) / (T_day − T_night)', 'surface temperature relative to T_day'),
           'q_east': ('ρ₀c_p∫(T − T_night)u dz / (T_day − T_night)  (GW m⁻¹ K⁻¹)', 'depth-integrated eastward heat flux per K of forcing'),
           'u': ('Surface zonal velocity u (m/s), symmetric log scale', 'surface zonal velocity'),
           'w': ('Vertical velocity w (m/day, positive up), symmetric log scale', 'vertical velocity')}
W_FILTER_PASSES = 2    # Shapiro passes on w, as plotting_2d's w_filter_passes


def w_ranges(names, depth):
    """99.9th percentile of |w| (m/day) over all runs and the per-run medians, at the cell centre nearest depth (m; None = top cell)."""
    w_top, w_median = [], []
    for name in names:
        with netCDF4.Dataset(OUTPUT_DIR / f'{name}.nc') as ds:
            k = len(ds['z_aac']) - 1 if depth is None else int(np.argmin(np.abs(np.asarray(ds['z_aac'][:]) + depth)))
            w = 0.5 * (np.asarray(ds['w'][-1, k], float) + np.asarray(ds['w'][-1, k + 1], float)) * 86400    # faces k, k+1 to centre k
        w = shapiro_filter(w, order=2, passes=W_FILTER_PASSES)
        w_top.append(np.nanpercentile(np.abs(w), 99.9))
        w_median.append(np.nanmedian(np.abs(w)))
    return max(w_top), w_median


def grid_figure(cells, title, norm, ref_speed, colour='T', heat_flux=None, depth=None, w_maps=None, w_layer='top'):
    """Panels {(P_rot, T_day): run}: rows P_rot (increasing upward), columns T_day; heat_flux {run: map} for colour = 'q_east'."""
    T_days = sorted({t for _, t in cells})
    periods = sorted({p for p, _ in cells})
    fig = plt.figure(figsize=(3.2 * len(T_days) + 1.5, 1.75 * len(periods) + 1.2), layout='constrained')
    grid = fig.add_gridspec(len(periods), len(T_days))
    panels = []
    for row, P in enumerate(reversed(periods)):
        for col, T_day in enumerate(T_days):
            name = cells.get((P, T_day))
            if name is None:
                continue
            sim = load(name)
            sim.T = relative(sim.T, name)    # only the colour uses T here
            if colour == 'q_east':
                sim._column_heat_flux = {0.0: heat_flux[name]}    # the normalised map, in column_eastward_heat_flux's cache for T_ref = 0
            if w_maps is not None:
                sim.w = sim.w.copy()
                if w_layer == 'mean':    # the surface time means, shown at the top level (w already filtered)
                    sim.u, sim.v = sim.u.copy(), sim.v.copy()
                    sim.w[-1], sim.u[-1], sim.v[-1] = w_maps[name]
                else:
                    sim.w[-1] = w_maps[name]    # the layer mean, shown at the top level (already filtered)
            with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
                warnings.simplefilter('ignore')
                level = -1 if depth is None else int(np.argmin(np.abs(sim.z + depth)))
                ax = horizontal_circulation(sim, style='quiver', projection='mollweide', colour=colour, slot=grid[row, col], norm=norm,
                                            level=level, w_filter_passes=0 if w_maps is not None else W_FILTER_PASSES,
                                            ref_speed=ref_speed, n_arrows=(ARROW_COLUMNS, ARROW_COLUMNS // 2), colorbar=False,
                                            arrow_key=False, substellar=True)
            ax.set(xlabel='', ylabel='', xticklabels=[], yticklabels=[])
            if row == 0:
                ax.set_title(f'T_day = {T_day:g} °C', fontsize=11)
            if col == 0:
                ax.set_ylabel('no rotation' if P == 0 else f'P = {P:g} d', fontsize=11)
            panels.append(ax)
            del sim
    fig.colorbar(ScalarMappable(norm, COLOUR_MAPS[colour]), ax=panels, label=COLOURS[colour][0], extend='neither' if colour == 'T' else 'both',
                 shrink=0.6 if len(periods) > 2 else 1.0)
    fig.draw_without_rendering()
    last = panels[-1]    # bottom-right panel; arrows are one spacing (the equator over ARROW_COLUMNS) long at ref_speed
    _arrow_key(last, last.bbox.width / ARROW_COLUMNS, f'{ref_speed:g} m/s')
    where = 'surface' if depth is None else f'{depth:g} m'
    if colour == 'w' and w_layer != 'top':
        if w_layer == 'mean':
            fig.suptitle(f'{title}: time-mean vertical velocity at 11 m and time-mean surface currents (T_night = 0 °C)', fontsize=13)
            return fig
        layer = 'warm-layer' if w_layer == 'warm' else 'full-depth'
        fig.suptitle(f'{title}: {layer} mean vertical velocity and surface currents (T_night = 0 °C)', fontsize=13)
        return fig
    fig.suptitle(f'{title}: {COLOURS[colour][1]} and currents at the {where} (T_night = 0 °C)' if colour == 'w' else
                 f'{title}: {COLOURS[colour][1]}, and surface currents (T_night = 0 °C)', fontsize=13)
    return fig


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--kv', nargs='+', default=['1e-4'], help='κ_vertical as written in the run names (several with --section)')
    parser.add_argument('--section', action='store_true', help='substellar meridional sections instead of surface maps')
    parser.add_argument('--ref-speed', type=float, default=None, help='speed (m/s) drawn one arrow spacing long; default from the runs')
    parser.add_argument('--sweeps', nargs='+', default=list(SWEEPS), choices=list(SWEEPS))
    parser.add_argument('--colour', default='T', choices=list(COLOURS))
    parser.add_argument('--depth', type=float, default=None, help="--colour w only: depth (m) of the level shown; default the top cell")
    parser.add_argument('--w-layer', default='top', choices=('top', 'warm', 'full', 'mean'),
                        help='--colour w only: one level (top or --depth), the mean over the warm layer or the full depth, '
                             'or the time mean of the _surface file')
    args = parser.parse_args()
    if args.section:
        section_main(args)
        raise SystemExit
    if len(args.kv) > 1:
        raise SystemExit('surface maps take one --kv at a time')
    args.kv = args.kv[0]
    figures = {sweep: sweep_figures(sweep, args.kv) for sweep in args.sweeps}
    ranges = {sweep: surface_ranges([n for cells in f.values() for n in cells.values()]) for sweep, f in figures.items() if f}
    heat_flux = w_maps = None
    if args.colour == 'T':
        norm = Normalize(min(r[0] for r in ranges.values()), max(r[1] for r in ranges.values()))
    elif args.colour == 'u':
        u_max = _round_1sf(max(r[3] for r in ranges.values()))
        linthresh = _round_1sf(np.percentile([m for r in ranges.values() for m in r[4]], 10))    # linear below the weakest runs' typical speed
        norm = SymLogNorm(linthresh=linthresh, vmin=-u_max, vmax=u_max, base=10)
    elif args.colour == 'w' and args.w_layer != 'top':
        names = [n for f in figures.values() for cells in f.values() for n in cells.values()]
        w_maps = surface_mean_maps(names) if args.w_layer == 'mean' else w_layer_maps(names, args.w_layer)
        w_abs = [np.abs(m[0] if args.w_layer == 'mean' else m) * 86400 for m in w_maps.values()]
        w_max, w_median = max(np.nanpercentile(a, 99.9) for a in w_abs), [np.nanmedian(a) for a in w_abs]
        norm = SymLogNorm(linthresh=_round_1sf(np.percentile(w_median, 10)), vmin=-_round_1sf(w_max), vmax=_round_1sf(w_max), base=10)
    elif args.colour == 'w':
        w_max, w_median = w_ranges([n for f in figures.values() for cells in f.values() for n in cells.values()], args.depth)
        norm = SymLogNorm(linthresh=_round_1sf(np.percentile(w_median, 10)), vmin=-_round_1sf(w_max), vmax=_round_1sf(w_max), base=10)
    else:
        heat_flux = heat_flux_maps([n for f in figures.values() for cells in f.values() for n in cells.values()])
        norm = CenteredNorm(halfrange=np.percentile(np.abs(np.concatenate([q.ravel() for q in heat_flux.values()])), 99.5) / 1e9)    # GW, as horizontal_circulation shows it
    print(f'{args.colour} colour range {norm.vmin:.3g} to {norm.vmax:.3g}' + (f', linear within ±{norm.linthresh:g}' if args.colour in ('u', 'w') else '') + '; arrow scales ' + ', '.join(f'{k} {r[2]:g} m/s' for k, r in ranges.items()), flush=True)
    for sweep, sweep_figs in figures.items():
        for (stem, title), cells in sorted(sweep_figs.items()):
            fig = grid_figure(cells, title, norm, args.ref_speed or ranges[sweep][2], args.colour, heat_flux,
                              args.depth if args.colour == 'w' else None, w_maps, args.w_layer)
            depth_tag = f'_{args.depth:g}m' if args.colour == 'w' and args.depth is not None else ''
            depth_tag = f'_{args.w_layer}' if args.colour == 'w' and args.w_layer != 'top' else depth_tag
            out = FIG_DIR / f'horizontal_{args.colour}{depth_tag}_grid_{stem}.png'
            fig.savefig(out, dpi=300)
            plt.close(fig)
            print(f'saved {out} ({len(cells)} panels)', flush=True)
