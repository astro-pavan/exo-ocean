# Surface temperature and currents (Mollweide, quiver) for every finished main-stage run (a run with a <name>_spinup stage) in the output directory.
#   /data/pt426/big-venv/bin/python analysis/plot_all_horizontal_T.py [--overwrite] [--jobs N] [--match SUBSTRING]
import argparse
import contextlib
import io
import os
import sys
import tomllib
import warnings
from functools import partial
from multiprocessing import Pool

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from analysis.paths import OUTPUT_DIR, FIG_DIR
from analysis.simulation_reader import SimulationData
from analysis.plotting_2d import horizontal_circulation

SAVE_DIR = FIG_DIR / 'horizontal_T'
YEAR = 365 * 86400


def main_runs(match=''):
    """Names of the finished runs that have a spin-up stage, i.e. the main stages of the sweeps."""
    runs = []
    for path in sorted(OUTPUT_DIR.glob('*_spinup.nc')):
        name = path.name[:-len('_spinup.nc')]
        parameters = OUTPUT_DIR / f'{name}_parameters.toml'
        if match in name and (OUTPUT_DIR / f'{name}.nc').exists() and parameters.exists():
            with open(parameters, 'rb') as f:
                if 'finished' in tomllib.load(f):    # never read a run that is still being written
                    runs.append(name)
    return runs


def title(name, sim):
    """Run name and its planet, forcing and mixing settings."""
    p = sim.parameters
    planet, physics = p['planet'], p['physics']
    rotation = 'no rotation' if planet['rotational_period'] == 0 else f"P = {planet['rotational_period']:g} d"
    wind = f"{physics['surface_pressure']:g} bar wind" if physics.get('function_wind') or physics.get('emulator_wind') else 'no wind'
    settings = [rotation, f"ΔT = {planet['T_day'] - planet['T_night']:g} K", f"H = {planet['ocean_depth']:g} m", wind,
                f"κ = {physics['κ_vertical']:.0e} m²/s", f'year {sim.time / YEAR:.0f}']
    return f'{name}\n' + ', '.join(settings)


def plot(name, overwrite=False):
    out = SAVE_DIR / f'{name}.png'
    if out.exists() and not overwrite:
        return f'{name}: exists'
    try:
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter('ignore')
            sim = SimulationData(str(OUTPUT_DIR / f'{name}.nc'))
            ax = horizontal_circulation(sim, style='quiver', projection='mollweide', colour='T')
            ax.set_title(title(name, sim), pad=24, fontsize=10)
            ax.figure.savefig(out, dpi=150, bbox_inches='tight')
            plt.close(ax.figure)
    except Exception as err:    # a NaN or incomplete run shouldn't stop the batch
        plt.close('all')
        return f'{name}: FAILED ({type(err).__name__}: {err})'
    return f'{name}: saved'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--overwrite', action='store_true', help='replot runs that already have a png')
    parser.add_argument('--jobs', type=int, default=4, help='runs plotted in parallel')
    parser.add_argument('--match', default='', help='only runs whose name contains this')
    args = parser.parse_args()
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    runs = main_runs(args.match)
    print(f'{len(runs)} main runs -> {SAVE_DIR}', flush=True)
    with Pool(args.jobs) as pool:
        for n, message in enumerate(pool.imap_unordered(partial(plot, overwrite=args.overwrite), runs), 1):
            print(f'[{n}/{len(runs)}] {message}', flush=True)
