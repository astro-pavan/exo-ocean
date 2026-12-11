"""Compare experiments/tests/main_stage_grid_test.jl with the 0.5° and 1° runs of p3_resolution_test.jl: jet and thermocline over the last 3 saved years, and wall time.
    python analysis/main_stage_grid_test.py [output folder]"""
import contextlib
import io
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from analysis.p3_resolution_test import read_csv, time_series
from analysis.simulation_reader import SimulationData

CLOSE = 5    # % of the 0.5° run, the agreement docs/LLM/resolution_timestep_requirements.md accepts as converged


def last_years(directory, run):
    path = os.path.join(directory, f'{run}.nc')
    if not os.path.exists(path):
        return None
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter('ignore')
        data = SimulationData(path, time=slice(-3, None))
        speed, _, width, _, _ = data.eastward_jet_properties()
        _, thermocline, _ = data.deep_circulation_properties()
    return speed, width, thermocline


def wall_hours(directory, run):
    for folder in (directory, os.path.join(directory, 'fastdiag')):
        path = os.path.join(folder, f'{run}.csv')
        if os.path.exists(path) and os.path.getsize(path):
            return read_csv(path)['wall'][-1] / 3600
    return np.nan


def row(label, directory, runs, reference):
    state = last_years(directory, runs[-1])
    if state is None:
        return print(f'  {label:18s} not run yet')
    hours = sum(wall_hours(directory, run) for run in runs)
    speed, width, thermocline = state
    text = f'  {label:18s} {hours:5.1f} h  jet {speed:.3f} m/s  width {width:.2f}°  eq. thermocline {thermocline:.0f} m'
    if reference is not None:
        differences = [100 * (a / b - 1) for a, b in zip(state, reference)]
        verdict = 'within' if max(abs(d) for d in differences[:2]) <= CLOSE else 'outside'
        text += f'  | vs 0.5°: jet {differences[0]:+.1f}%, width {differences[1]:+.1f}%, eq. thermocline {differences[2]:+.1f}%  ({verdict} {CLOSE}%)'
    print(text)


def main(directory):
    for delta in (30, 1):
        print(f'P = 3 d, ΔT = {delta} K, last 3 saved years')
        base = f'fastdiag_p3res_dT{delta}'
        reference = last_years(directory, f'{base}_0.5deg')
        row('0.5° (reference)', directory, [f'{base}_0.5deg'], None)
        row('1°', directory, [f'{base}_1.0deg'], reference)
        row('1° × 0.5°', directory, [f'fastdiag_gridtest_dT{delta}_1x0.5deg'], reference)
        row('7 yr 1° + 3 yr 0.5°', directory, [f'fastdiag_ladder_dT{delta}_1deg', f'fastdiag_ladder_dT{delta}_0.5deg'], reference)
        for run in (f'fastdiag_gridtest_dT{delta}_1x0.5deg', f'fastdiag_ladder_dT{delta}_1deg', f'fastdiag_ladder_dT{delta}_0.5deg'):
            if os.path.exists(os.path.join(directory, f'{run}.nc')):
                print(f'  {run}:')
                time_series(run, directory)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..', 'output'))
