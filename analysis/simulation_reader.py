import os
import tomllib

import netCDF4
import xarray as xr
import numpy as np

import matplotlib.pyplot as plt


def rebin(arr, factors):
    """
    Rebins an array of any dimensionality by the given factors.
    factors: A tuple of integers representing the reduction factor for each axis.
             e.g., (1, 2, 2) reduces a 3D array's last two dimensions by half.
    """
    arr = np.asarray(arr)

    if len(factors) != arr.ndim:
        raise ValueError(f"Factors {factors} must match array dimensions {arr.ndim}")

    intermediate_shape = []
    for dim_size, f in zip(arr.shape, factors):
        if dim_size % f != 0:
            raise ValueError(f"Dimension size {dim_size} is not divisible by factor {f}")
        intermediate_shape.extend([dim_size // f, f])

    reshaped_arr = arr.reshape(intermediate_shape)
    reduce_axes = tuple(range(1, len(intermediate_shape), 2))
    return reshaped_arr.mean(axis=reduce_axes)


def _shapiro_1d(f, axis, order, periodic):
    """One Shapiro pass of half-order `order` along a single axis (see shapiro_filter)."""
    mode = 'wrap' if periodic else 'edge'
    pad_width = [(1, 1) if i == axis else (0, 0) for i in range(f.ndim)]
    lo = tuple(slice(0, -2) if i == axis else slice(None) for i in range(f.ndim))
    hi = tuple(slice(2, None) if i == axis else slice(None) for i in range(f.ndim))

    def second_diff_over_4(x):
        xp = np.pad(x, pad_width, mode=mode)
        return (xp[hi] - 2.0 * x + xp[lo]) / 4.0

    # S = δ²/4 has Fourier response -sin²(kΔ/2); applying it `order` times and forming
    # f - (-1)**order · Sᵒʳᵈᵉʳ f gives response (1 - sin(kΔ/2)**(2·order)): the 2Δ mode
    # (kΔ = π) is removed exactly, and larger `order` leaves resolved scales less damped.
    Sp = f
    for _ in range(order):
        Sp = second_diff_over_4(Sp)
    return f - ((-1) ** order) * Sp


def shapiro_filter(arr, order=2, passes=1, axes=(-2, -1), periodic=(-1,)):
    """
    Shapiro filter: removes 2-grid-length (2Δ) noise while preserving the resolved
    scales, without coarsening the grid (unlike `rebin`).

    The filter response is R(k) = 1 - sin(kΔ/2)**(2*order): it zeroes the 2Δ checkerboard
    mode exactly, and higher `order` gives a sharper cutoff that leaves well-resolved
    scales progressively less damped. `order=1` is the classic 1-2-1 filter.

    arr      : array to filter, e.g. an ocean field with dims (z, lat, lon).
    order    : half-order of the filter (>=1); response ~ 1 - sin**(2*order).
    passes   : number of times to apply the whole filter (stronger smoothing).
    axes     : axes to filter along; default = the last two (lat, lon).
    periodic : axes treated as periodic (wrap); the rest use replicate (edge)
               boundaries. Default: the last axis (longitude) is periodic.
    """
    out = np.array(arr, dtype=float)
    axes = [a % out.ndim for a in axes]
    periodic = {a % out.ndim for a in periodic}
    for _ in range(passes):
        for ax in axes:
            out = _shapiro_1d(out, ax, order, ax in periodic)
    return out


def _is_atmosphere(ds):
    return 'temp' in ds and 'layer' in ds.dims


def _select_time(da, time_sel):
    """Select a single snapshot (int index) or average over a range (slice)."""
    if isinstance(time_sel, (int, np.integer)):
        return da.isel(time=time_sel)
    return da.isel(time=time_sel).mean(dim='time')


def cell_faces(z):
    """Cell faces from the centres, working down from the surface at z = 0."""
    faces = np.zeros(len(z) + 1)
    for k in range(len(z) - 1, -1, -1):
        faces[k] = 2 * z[k] - faces[k + 1]
    return faces


def thermocline_depth(T, z, min_contrast=0.1):
    """
    Thermocline depth (m, positive down) of each column, the first moment of the warm anomaly over the coldest water:
    D = ∫ ΔT (-z) dz / ∫ ΔT dz with ΔT = T(z) - min_z T, the pycnocline depth of Gnanadesikan (1999, Science 283, note 11)
    written in temperature, which is equivalent here because the equation of state is linear in T with fixed salinity.
    """
    T = np.asarray(T, dtype=float)
    z = np.asarray(z, dtype=float)
    dz = np.diff(cell_faces(z))[:, None, None]

    anomaly = T - T.min(axis=0)
    D = (anomaly * -z[:, None, None] * dz).sum(axis=0) / (anomaly * dz).sum(axis=0)
    contrast = T.max(axis=0) - T.min(axis=0)
    return np.where(contrast > min_contrast * contrast.max(), D, np.nan)


def passive_tracer_mixing(release):
    """
    Diapycnal κ (m²/s) from a passive-tracer release (src/ocean/tracer_test.jl), a virtual Ledwell et al. (1993, Nature 364, 701) experiment.
    κ = ½ d(W²)/dt / ⟨(∂T/∂z)²⟩, with W = (q84 − q16)/2 the half-width of the tracer's distribution in T and the gradient averaged over the
    tracer between those quantiles, fitted between the release's skip and fit_end. z* (m) is the depth of the tracer's median isotherm in the
    sorted (Walin) reference profile of T at release. `release` is the path, without suffix, of the run's _moments.csv, _kappa.toml and .nc.
    Returns (z_star, kappa), one entry per tracer.
    """
    with open(f'{release}_kappa.toml', 'rb') as f:
        settings = tomllib.load(f)
    m = np.genfromtxt(f'{release}_moments.csv', delimiter=',', names=True)
    if 'c1_halfwidth' not in m.dtype.names or 'fit_end' not in settings:
        raise ValueError(f'{release} predates the robust tracer moments; rerun tracer_release')
    m = m[np.unique(m['t'], return_index=True)[1]]    # the recorder repeats the first and last rows
    fit = (m['t'] >= settings['skip']) & (m['t'] <= settings['fit_end'])
    if fit.sum() < 3:
        raise ValueError(f'{release}: fewer than 3 tracer moments between skip and fit_end')

    with netCDF4.Dataset(f'{release}.nc') as ds:
        T0 = np.asarray(ds['T'][0], dtype=float)    # (z, lat, lon) at release
        dz = np.diff(np.asarray(ds['z_aaf'][:], dtype=float))
        lat_faces = np.radians(np.asarray(ds['φ_afa'][:], dtype=float))
    V = dz[:, None, None] * np.diff(np.sin(lat_faces))[None, :len(T0[0]), None] * np.ones_like(T0)    # cell volume ∝ Δz Δ(sin φ)
    H = dz.sum()

    tracers = sorted({name.split('_')[0] for name in m.dtype.names[1:]}, key=lambda c: int(c[1:]))
    z_star, kappa = [], []
    for c in tracers:
        t, W2 = m['t'][fit], m[f'{c}_halfwidth'][fit] ** 2
        kappa.append(np.polyfit(t, W2, 1)[0] / 2 / np.mean(m[f'{c}_Tz2_core'][fit]))
        z_star.append(-H * (1 - V[T0 < np.mean(m[f'{c}_Tmedian'][fit])].sum() / V.sum()))
    return np.array(z_star), np.array(kappa)


def half_max_bounds(profile, coord, i):
    """Coordinates either side of index i where profile (normalised to 1 at i) first drops below 0.5; nan if it never does."""
    below = profile < 0.5
    lower, upper = np.nonzero(below[:i])[0], np.nonzero(below[i:])[0] + i
    lo = np.interp(0.5, profile[[lower[-1], lower[-1] + 1]], coord[[lower[-1], lower[-1] + 1]]) if len(lower) else np.nan
    hi = np.interp(0.5, profile[[upper[0], upper[0] - 1]], coord[[upper[0], upper[0] - 1]]) if len(upper) else np.nan
    return lo, hi


RHO_SEAWATER = 1026.0    # kg/m³, rho_seawater in src/ocean/constants.jl
CP_SEAWATER = 3994.0    # J/(kg K), cp_seawater in src/ocean/constants.jl
N2_MOLAR_MASS = 28.0134e-3    # kg/mol


def _large_yeager_cd(U):
    """Neutral 10 m drag coefficient of Large & Yeager (2004, NCAR TN-460, eq. 6a) with a 0.5 m/s floor, as in emulator_wind.jl."""
    U = np.maximum(U, 0.5)
    return 2.7e-3 / U + 1.42e-4 + 7.64e-5 * U


def _neutral_10m_speed(W, z):
    """Equivalent neutral 10 m speed from the speed W at height z (m), as neutral_10m_speed in emulator_wind.jl."""
    U10 = W
    for _ in range(5):
        U10 = W / (1 + np.sqrt(_large_yeager_cd(U10)) / 0.4 * np.log(z / 10))
    return U10


def _lowest_level_height(P0, rho, g=9.81):
    """Height (m) of CLERO's lowest level (σ = 0.925), as lowest_level_height in emulator_wind.jl."""
    return P0 * 1e5 / (rho * g) * np.log(1 / 0.925)


def pattern_wind(dT, P0, P_rot, lon, lat):
    """Closed-form wind (u, v) in m/s at CLERO's lowest level, a port of pattern_wind in src/ocean/pattern_wind.jl (lon, lat in degrees)."""
    L, l, r = np.log(dT / 40), np.log(P0 / 2), np.log(P_rot / 15)
    U_c, a_c = np.exp(3.510292 + 0.226779 * L), np.exp(-0.670852 - 0.394476 * l + 0.174005 * r)
    U_a, G = 3.099589 - 1.701344 * l, -11.156391 + 5.94797 * l
    J_l = -1.759867 + 1.924174 * L - 1.635126 * l + 2.833388 * r
    J_h = 3.396385 + 2.885027 * l - 4.17552 * r
    lam, phi = np.radians(lon), np.radians(lat)
    theta = np.arccos(np.clip(np.cos(phi) * np.cos(lam), -1, 1))
    alpha = np.arctan2(np.sin(phi), np.cos(phi) * np.sin(lam))
    profile = lambda a: 1 / (1 + (theta / a) ** 2)
    jet = lambda c, w: np.exp(-(np.abs(lat) - c) ** 2 / (2 * w ** 2))
    inflow = U_c * profile(a_c) + U_a * profile(2.017085) * np.cos(2 * alpha)
    tangential = G * profile(0.474006) * np.sin(alpha)
    jets = J_l * jet(69.2616, 42.0959) + J_h * jet(75.1794, 26.7884)
    u = -inflow * np.sin(lam) + tangential * np.sin(phi) * np.cos(lam) + jets
    v = -inflow * np.sin(phi) * np.cos(lam) - tangential * np.sin(lam)
    return u, v


def _emulator_wind(path, lon, lat):
    """Lowest-level wind (u, v), air density and P0, g from a CLERO wind file, bilinear (periodic in lon, clamped in lat) at lon, lat."""
    from scipy.interpolate import RegularGridInterpolator
    with netCDF4.Dataset(path) as ds:
        lon_w, lat_w = np.asarray(ds['lon'][:], float), np.asarray(ds['lat'][:], float)
        fields = [np.asarray(ds[k][:], float) for k in ('u_0', 'v_0', 'rho_air')]    # (lat, lon)
        P0, g = float(ds.P0_bar), float(ds.gravity_m_s2)
    lon_w = np.concatenate([lon_w[-1:] - 360, lon_w, lon_w[:1] + 360])
    points = np.column_stack([np.clip(lat, lat_w[0], lat_w[-1]).ravel(), ((lon + 180) % 360 - 180).ravel()])
    out = [RegularGridInterpolator((lat_w, lon_w), np.concatenate([f[:, -1:], f, f[:, :1]], axis=1))(points).reshape(lon.shape) for f in fields]
    return (*out, P0, g)


def surface_wind_stress(parameters, lon, lat, wind_dir='.'):
    """
    Wind stress (τx, τy) in N/m² on the ocean at rest (positive east/north) at lon, lat (degrees, broadcastable) for a run's parameter dict,
    rebuilt as pattern_wind_stress / emulator_wind_stress in src/ocean: τ = ρ_air C_D(U₁₀) U₁₀ U₁₀ (Large & Yeager 2004).
    wind_dir: where to look for an emulator wind file whose recorded path doesn't exist on this machine.
    """
    ph, planet = parameters['physics'], parameters['planet']
    if ph.get('wind_current_coupling', 1.0) != 1.0:
        raise NotImplementedError('wind_current_coupling != 1: the stress depends on the surface current')
    lon, lat = np.broadcast_arrays(np.asarray(lon, float), np.asarray(lat, float))
    if ph.get('function_wind', False):
        P0, T_day, T_night = ph['surface_pressure'], planet['T_day'], planet['T_night']
        molar_mass = ph.get('air_molar_mass', N2_MOLAR_MASS)
        rho = P0 * 1e5 * molar_mass / (8.314462618 * ((T_day + T_night) / 2 + 273.15))    # ideal_gas_air_density
        u, v = pattern_wind(T_day - T_night, P0, planet['rotational_period'], lon, lat)
        z = _lowest_level_height(P0, rho)
    elif ph.get('emulator_wind', False):
        path = ph['wind_file']
        if not os.path.exists(path):
            path = os.path.join(wind_dir, os.path.basename(path))
        u, v, rho, P0, g = _emulator_wind(path, lon, lat)
        z = _lowest_level_height(P0, rho, g)
    elif ph.get('wind_field', 'nothing') == 'nothing':
        return np.zeros(lon.shape), np.zeros(lon.shape)    # no wind
    else:
        raise ValueError('run used a custom wind_field, which is not recorded')
    W = np.hypot(u, v)
    U10 = _neutral_10m_speed(W, z)
    scale = ph.get('wind_stress_scale', 1.0) * rho * _large_yeager_cd(U10) * U10 * np.divide(U10, W, out=np.zeros_like(W), where=W > 0)
    return scale * u, scale * v


def _overlap(faces, lo, hi):
    """Length of each cell [faces[k], faces[k+1]] that lies inside [lo, hi]."""
    faces = np.asarray(faces, float)
    return np.clip(np.minimum(faces[1:], hi) - np.maximum(faces[:-1], lo), 0, None)


class SimulationData:
    def __init__(self, filename, lat_bin=False, time=slice(-1, None)):
        """
        filename: path to the NetCDF output file.
        time: which timestep(s) to load. Either an int (a single snapshot,
              e.g. -1 for the last one, 0 for the first) or a slice
              (a range of snapshots that will be averaged, e.g. slice(-10, None)).
        """
        try:
            ds = xr.open_dataset(filename, decode_times=False)
            ds = ds.drop_duplicates('time', keep='last')    # a resumed run rewrites the snapshots made after its last checkpoint
        except FileNotFoundError:
            raise FileNotFoundError(f"Could not find '{filename}'.")

        time_units = ds['time'].attrs.get('units', 'seconds')
        seconds_per_unit = 3600 if time_units.startswith('hours') else 1
        times = np.array(ds['time']) * seconds_per_unit
        print(f"t_final = {times[-1] / (3600 * 24)} days")

        if isinstance(time, (int, np.integer)):
            t_sel = times[time]
            print(f"Loading snapshot at index {time} (t = {t_sel / (3600 * 24 * 365.25):.4f} yrs)")
        else:
            t_sel = times[time]
            print(f"Averaging {len(t_sel)} snapshots from t = {t_sel[0] / (3600 * 24 * 365.25):.4f} "
                  f"to {t_sel[-1] / (3600 * 24 * 365.25):.4f} yrs")

        self.time_sel = time
        self.time = float(np.mean(t_sel))    # s, the mean over the averaged snapshots
        self.filename = filename

        self._load_ocean(ds, lat_bin)

        self.parameters = {}

        with open(self.filename[:-len('.nc')] + '_parameters.toml', 'rb') as f:
            self.parameters = tomllib.load(f)

    def _load_ocean(self, ds, lat_bin):
        self.sim_type = 'ocean'

        T_raw = _select_time(ds['T'], self.time_sel).squeeze()
        u_raw = _select_time(ds['u'], self.time_sel).squeeze()

        lon = ds[T_raw.dims[-1]]
        lat = ds[T_raw.dims[-2]]

        z_center_dim = [d for d in ds.dims if d.startswith('z') and 'c' in d][0]
        z = ds[z_center_dim].values

        if 'v' not in ds or 'w' not in ds:
            raise ValueError("Ocean output is missing 'v' or 'w'.")

        v_raw = _select_time(ds['v'], self.time_sel).squeeze()
        w_raw = _select_time(ds['w'], self.time_sel).squeeze()

        # Interpolate v from y-faces to y-centers if needed
        if v_raw.shape[1] > lat.shape[0]:
            v = 0.5 * (v_raw.values[:, :-1, :] + v_raw.values[:, 1:, :])
        else:
            v = v_raw.values

        # Interpolate w from z-faces to z-centers if needed
        if w_raw.shape[0] > z.shape[0]:
            w = 0.5 * (w_raw.values[:-1, :, :] + w_raw.values[1:, :, :])
        else:
            w = w_raw.values

        self.lon  = np.array(lon)
        self.lat  = np.array(lat)
        self.z    = np.array(z)
        self.radius = float(ds['Δy_cca'].values.flat[0] / np.radians(np.diff(self.lat[:2])[0]))  # planet radius from grid metrics
        self.u    = np.array(u_raw)
        self.v    = v
        self.w    = w
        self.T    = np.array(T_raw)
        self.eta  = np.array(_select_time(ds['η'], self.time_sel)) if 'η' in ds else None    # free-surface displacement (m), saved since 2026-11-23
        self.mslp = None
        self.vor  = None

        print('---- SHAPES ----')
        self._print_shapes()

        if lat_bin:
            self.lon = rebin(self.lon, [1])
            self.lat = rebin(self.lat, [2])
            self.z   = rebin(self.z,   [1])
            self.u   = rebin(self.u,   [1, 2, 1])
            self.v   = rebin(self.v,   [1, 2, 1])
            self.w   = rebin(self.w,   [1, 2, 1])
            self.T   = rebin(self.T,   [1, 2, 1])
            self.eta = None if self.eta is None else rebin(self.eta, [2, 1])

            print('-- NEW SHAPES --')
            self._print_shapes()

        self.dz = np.diff(cell_faces(self.z))

    def _print_shapes(self):
        print(f'sim_type: {self.sim_type}')
        print(f'lon: {self.lon.shape}')
        print(f'lat: {self.lat.shape}')
        print(f'z:   {self.z.shape}')
        print(f'u:   {self.u.shape}')
        print(f'v:   {self.v.shape}')
        print(f'w:   {self.w.shape if self.w is not None else "N/A"}')
        print(f'T:   {self.T.shape}')
        if self.mslp is not None:
            print(f'mslp:{self.mslp.shape}')
        if self.vor is not None:
            print(f'vor: {self.vor.shape}')

    def thermocline_depth(self, min_contrast=0.1):
        """Thermocline depth (m) on the (lat, lon) grid; see the module-level thermocline_depth."""
        return thermocline_depth(self.T, self.z, min_contrast)

    def vertical_mean(self, Q, levels=slice(None), sum=False):
        """Thickness-weighted mean of Q[levels] over axis 0 (depth), NaNs excluded."""
        Q = np.asarray(Q, dtype=float)[levels]
        dz = self.dz[levels].reshape((-1,) + (1,) * (Q.ndim - 1))
        valid = ~np.isnan(Q)
        normalize = 1 if sum else np.sum(np.where(valid, dz, 0), axis=0)
        return np.sum(np.where(valid, dz * Q, 0), axis=0) / normalize

    def area_mean(self, Q):
        """Area-weighted mean over the last two axes (lat, lon), NaNs excluded; a (z, lat, lon) field gives a profile."""
        Q = np.asarray(Q, dtype=float)
        dlat = np.radians(abs(self.lat[1] - self.lat[0]))
        lat_r = np.radians(self.lat)
        area = np.broadcast_to((np.sin(lat_r + dlat / 2) - np.sin(lat_r - dlat / 2))[:, None], Q.shape)    # cell area ∝ Δ(sin φ)
        valid = ~np.isnan(Q)
        return np.sum(np.where(valid, area * Q, 0), axis=(-2, -1)) / np.sum(np.where(valid, area, 0), axis=(-2, -1))

    def volume_mean(self, Q, levels=slice(None)):
        return self.area_mean(self.vertical_mean(Q, levels))

    def equatorial_mean(self, Q):
        """Mean over the rows either side of the equator (equal areas, so unweighted), over the last two axes."""
        equator = np.abs(self.lat) < abs(self.lat[1] - self.lat[0])
        return np.nanmean(Q[..., equator, :], axis=(-2, -1))

    def mean_temperatures(self):
        """Volume-mean T, and the area-mean SST of the day (|lon| < 90°) and night sides."""
        bulk_T = self.volume_mean(self.T)
        day = np.abs(self.lon) < 90
        sst = self.T[-1]    # the top level is the last index
        day_T_surface = self.area_mean(sst[:, day])
        night_T_surface = self.area_mean(sst[:, ~day])
        print(f'Mean T {bulk_T:.3f} °C, dayside SST {day_T_surface:.3f} °C, nightside SST {night_T_surface:.3f} °C')
        return bulk_T, day_T_surface, night_T_surface

    def eastward_jet_properties(self, wall_margin=5.0):

        u_zonal_mean = np.average(self.u, axis=2)

        # the core and max speed are searched for more than wall_margin degrees from the polar walls, which carry wind-driven boundary currents
        wall = np.max(np.abs(self.lat)) + np.abs(self.lat[1] - self.lat[0]) / 2
        away = np.abs(self.lat) < wall - wall_margin
        u_search = np.where(away[None, :], u_zonal_mean, -np.inf)

        u_jet_max = np.max(self.u[:, away, :])
        u_jet_mean = np.max(u_search)

        print(f'Jet core speed {u_jet_mean:.3f} m/s')
        print(f'Jet max speed {u_jet_max:.3f} m/s')

        i_core_depth, i_core_lat = np.unravel_index(np.argmax(u_search), u_search.shape)
        core_depth = self.z[i_core_depth]

        u_profile_normalised = u_zonal_mean[i_core_depth, :] / u_jet_mean

        # walk out from the core latitude to the first point below half maximum on each side, then interpolate linearly
        below = u_profile_normalised < 0.5
        south = np.nonzero(below[:i_core_lat])[0]
        north = np.nonzero(below[i_core_lat:])[0] + i_core_lat
        lat_south = np.interp(0.5, u_profile_normalised[[south[-1], south[-1] + 1]], self.lat[[south[-1], south[-1] + 1]]) if len(south) else np.nan
        lat_north = np.interp(0.5, u_profile_normalised[[north[0], north[0] - 1]], self.lat[[north[0], north[0] - 1]]) if len(north) else np.nan
        print(f'Jet core {self.lat[i_core_lat]:.1f}°, half maximum at {lat_south:.1f}° and {lat_north:.1f}° (width {lat_north - lat_south:.1f}°)')

        jet_width = lat_north - lat_south

        # the same walk vertically at the core latitude; a jet above half maximum all the way up has its top at the surface
        u_column_normalised = u_zonal_mean[:, i_core_lat] / u_jet_mean
        below = u_column_normalised < 0.5
        lower = np.nonzero(below[:i_core_depth])[0]
        upper = np.nonzero(below[i_core_depth:])[0] + i_core_depth
        z_bottom = np.interp(0.5, u_column_normalised[[lower[-1], lower[-1] + 1]], self.z[[lower[-1], lower[-1] + 1]]) if len(lower) else np.nan
        z_top = np.interp(0.5, u_column_normalised[[upper[0], upper[0] - 1]], self.z[[upper[0], upper[0] - 1]]) if len(upper) else 0.0
        jet_height = z_top - z_bottom
        print(f'Jet core at {core_depth:.1f} m, half maximum at {z_bottom:.1f} m and {z_top:.1f} m (height {jet_height:.1f} m)')

        return u_jet_mean, core_depth, jet_width, jet_height, u_jet_max

    def westward_jet_properties(self, wall_margin=5.0, equator_margin=5.0):
        """Speed (m/s, positive westward), core latitude (°), core depth (m), width (°) and height (m) of the strongest westward
        zonal-mean flow in each hemisphere, as {'south': (...), 'north': (...)}; widths and heights are full widths at half maximum."""
        u_zonal_mean = -np.mean(self.u, axis=2)    # westward positive
        wall = np.max(np.abs(self.lat)) + abs(self.lat[1] - self.lat[0]) / 2
        jets = {}
        for name, hemisphere in (('south', self.lat < 0), ('north', self.lat > 0)):
            search = hemisphere & (np.abs(self.lat) > equator_margin) & (np.abs(self.lat) < wall - wall_margin)
            u_search = np.where(search[None, :], u_zonal_mean, -np.inf)
            k, j = np.unravel_index(np.argmax(u_search), u_search.shape)
            speed = u_zonal_mean[k, j]
            lat_s, lat_n = half_max_bounds(u_zonal_mean[k] / speed, self.lat, j)
            z_bottom, z_top = half_max_bounds(u_zonal_mean[:, j] / speed, self.z, k)
            z_top = 0.0 if np.isnan(z_top) else z_top    # above half maximum all the way up: the top is the surface
            jets[name] = (speed, self.lat[j], self.z[k], lat_n - lat_s, z_top - z_bottom)
            print(f'{name} westward jet {speed:.3f} m/s at {self.lat[j]:.1f}°, {self.z[k]:.1f} m; half maximum {lat_s:.1f}° to {lat_n:.1f}° '
                  f'(width {lat_n - lat_s:.1f}°), {z_bottom:.1f} m to {z_top:.1f} m (height {z_top - z_bottom:.1f} m)')
        return jets

    def deep_circulation_properties(self):

        thermocline = thermocline_depth(self.T, self.z)

        # dT = self.T - self.T[0, :, :]
        # above_thermocline = (dT > dT[-1, :, :] / (4 * np.e))
        # print(above_thermocline.shape)
        # i_thermocline = np.argmax(above_thermocline, axis=0)
        # z_therm = self.z[i_thermocline] / 4

        D_mean = self.area_mean(thermocline)
        D_equator = self.equatorial_mean(thermocline)
        print(f'Thermocline depth: area-weighted mean {D_mean:.1f} m, '
              f'equatorial mean {D_equator:.1f} m')

        deep_T = self.volume_mean(self.T, levels=self.z < -D_mean)    # D is positive down, z negative
        print(f'Mean T below the thermocline {deep_T:.3f} °C')

        return D_mean, D_equator, deep_T

    def _snapshots(self, var, **index):
        """var at the selected snapshot(s) with isel `index`, as (time, ...), read from the file so time means are of products."""
        time = [self.time_sel] if isinstance(self.time_sel, (int, np.integer)) else self.time_sel
        with xr.open_dataset(self.filename, decode_times=False) as ds:
            ds = ds.drop_duplicates('time', keep='last')
            coords = {k: ds[k].values for k in ('λ_faa', 'λ_caa', 'φ_afa', 'φ_aca', 'z_aaf')}
            return np.asarray(ds[var].isel(time=time, **index).values, float), coords

    def _heat_transport(self, flux, T, widths, z_faces, depth_range, T_ref, label):
        """ρ₀ c_p ∫∫ (T − T_ref) U dA and ∫∫ U dA over a section, U and T as (time, z, along), widths (m) along the section."""
        dz = _overlap(z_faces, -depth_range[1], -depth_range[0])    # depths positive down
        dA = dz[:, None] * widths[None, :]
        heat = RHO_SEAWATER * CP_SEAWATER * np.mean(np.nansum((T - T_ref) * flux * dA, axis=(1, 2)))
        volume = np.mean(np.nansum(flux * dA, axis=(1, 2)))
        print(f'{label}: heat {heat / 1e15:.4g} PW ({heat / dA.sum():.4g} W/m² over {dA.sum():.3g} m²), volume {volume / 1e6:.4g} Sv')
        return heat, volume

    def eastward_heat_flux(self, lon, lat_range=(-90, 90), depth_range=(0, np.inf), T_ref=0.0):
        """
        Eastward heat transport (W) and volume transport (m³/s) through the meridional plane at the u-face nearest lon (°),
        over lat_range (°) and depth_range (m, positive down); cells partly inside count by their overlap.
        Heat is ρ₀ c_p (T − T_ref) u with T at the face (mean of the two neighbouring cells), averaged over the selected snapshots;
        it depends on T_ref (°C) unless the volume transport through the section is zero.
        """
        _, c = self._snapshots('T', λ_caa=[0])
        i = int(np.argmin(np.abs((c['λ_faa'] - lon + 180) % 360 - 180)))
        u, _ = self._snapshots('u', λ_faa=i)
        T, _ = self._snapshots('T', λ_caa=[i - 1, i])    # u-face i lies between cells i − 1 and i (periodic)
        widths = self.radius * _overlap(np.radians(c['φ_afa']), *np.radians(lat_range))
        return self._heat_transport(u, T.mean(axis=-1), widths, c['z_aaf'], depth_range, T_ref,
                                    f'Eastward through lon = {c["λ_faa"][i]:.1f}°, lat {lat_range[0]}° to {lat_range[1]}°, '
                                    f'{depth_range[0]} to {depth_range[1]} m')

    def northward_heat_flux(self, lat, lon_range=(-180, 180), depth_range=(0, np.inf), T_ref=0.0):
        """
        Northward heat transport (W) and volume transport (m³/s) through the zonal plane at the v-face nearest lat (°),
        over lon_range (°, west to east within −180 to 180) and depth_range (m, positive down); otherwise as eastward_heat_flux.
        """
        _, c = self._snapshots('T', λ_caa=[0])
        j = int(np.argmin(np.abs(c['φ_afa'] - lat)))
        if j in (0, len(c['φ_afa']) - 1):
            return 0.0, 0.0    # the polar walls
        v, _ = self._snapshots('v', φ_afa=j)
        T, _ = self._snapshots('T', φ_aca=[j - 1, j])
        lon_faces = np.append(c['λ_faa'], c['λ_faa'][0] + 360)
        widths = self.radius * np.cos(np.radians(c['φ_afa'][j])) * _overlap(np.radians(lon_faces), *np.radians(lon_range))
        return self._heat_transport(v, T.mean(axis=-2), widths, c['z_aaf'], depth_range, T_ref,
                                    f'Northward through lat = {c["φ_afa"][j]:.1f}°, lon {lon_range[0]}° to {lon_range[1]}°, '
                                    f'{depth_range[0]} to {depth_range[1]} m')

    def column_eastward_heat_flux(self, T_ref=0.0):
        """
        Vertically integrated eastward heat flux ρ₀ c_p ∫(T − T_ref) u dz (W/m) on the (lat, lon) cell centres, the mean of the
        two neighbouring u-faces; averaged over the selected snapshots after multiplying. Depends on T_ref where ∫u dz ≠ 0.
        """
        cache = self.__dict__.setdefault('_column_heat_flux', {})    # rotating_globe asks once per frame
        if T_ref not in cache:
            u, c = self._snapshots('u')
            T, _ = self._snapshots('T')
            dz = np.diff(c['z_aaf'])[None, :, None, None]
            F = RHO_SEAWATER * CP_SEAWATER * np.mean(np.nansum(0.5 * (T + np.roll(T, 1, axis=-1) - 2 * T_ref) * u * dz, axis=1), axis=0)
            cache[T_ref] = 0.5 * (F + np.roll(F, -1, axis=-1))    # u-face i is the west face of cell i
        return cache[T_ref]

    def wind_stress(self):
        """Wind stress (τx, τy) in N/m² (positive east/north) at the (lat, lon) cell centres, from the run's parameter file; see surface_wind_stress."""
        return surface_wind_stress(self.parameters, self.lon[None, :], self.lat[:, None], os.path.join(os.path.dirname(self.filename), 'winds'))

    def vertical_profile(self):

        dT_dz = np.gradient(self.T, self.z, axis=0)
        d2T_dz2 = np.gradient(dT_dz, self.z, axis=0)

        kappa = self.w * (dT_dz / d2T_dz2)

        kappa_mean = self.area_mean(kappa)
        T_profile = self.area_mean(self.T)

        return T_profile, kappa_mean

    def passive_tracer_mixing(self, release=None):
        """Tracer-release κ profile (z*, κ) of this run; `release` defaults to tracer_release's own name, <run>_tracers, next to the run."""
        release = release or self.filename[:-len('.nc')] + '_tracers'
        if not os.path.exists(f'{release}_kappa.toml'):
            raise FileNotFoundError(f'No tracer release at {release}; run tracer_release (src/ocean/tracer_test.jl) on this run first.')
        with open(f'{release}_kappa.toml', 'rb') as f:
            run = tomllib.load(f)['run']
        if run != os.path.basename(self.filename)[:-len('.nc')]:
            print(f'Warning: {release} is a release in {run}, not in this run')
        z_star, kappa = passive_tracer_mixing(release)
        print('Tracer κ: ' + ', '.join(f'{k:.2e} m²/s at {z:.0f} m' for z, k in zip(z_star, kappa)))
        return z_star, kappa

    def force_balance(self, layer_depth, eta_levels=(100.0, 750.0)):
        """
        Momentum balance of the layer from the surface to layer_depth (m), each term as a force per unit area ρ₀∫(acceleration)dz in N/m²
        (east, north) on the (lat, lon) grid: Coriolis, baroclinic pressure (thermal_force), wind stress, advection −(u·∇)u and the
        surface-slope pressure −g∇η. η comes from the output if saved, else the run's checkpoint at this snapshot's time, otherwise from
        surface_slope_gradient fitted between the depths eta_levels (m). The remainder (−sum) is friction at layer_depth, horizontal
        viscosity and the time change.
        """
        dz = _overlap(cell_faces(self.z), -layer_depth, 0)[:, None, None]    # thickness of each cell inside the layer
        integrate = lambda a: RHO_SEAWATER * np.sum(a * dz, axis=0)
        coriolis_east, coriolis_north = (integrate(a) for a in self.coriolis_force())
        thermal_east, thermal_north = (integrate(a) for a in self.thermal_force())
        advection_east, advection_north = (integrate(a) for a in self.advection())
        wind_east, wind_north = self.wind_stress()
        g_eta_x, g_eta_y = self.surface_slope_gradient(eta_levels)
        thickness = RHO_SEAWATER * dz.sum()
        eta_east, eta_north = -thickness * g_eta_x, -thickness * g_eta_y
        return (coriolis_east, coriolis_north, thermal_east, thermal_north, wind_east, wind_north, advection_east, advection_north,
                eta_east, eta_north)

    def zonal_momentum_budget(self, lat_edges, layer_depth=None):
        """
        Zonal (relative angular) momentum budget of latitude bands between lat_edges (°, snapped to v-faces) over the full depth, or the
        layer from the surface to layer_depth (m, snapped to a w-face), in the flux form of Zeng & Yang (2021, ApJ 909, 141, eq. 1).
        Integrated around full latitude circles the zonal pressure force vanishes, and advection only moves momentum between regions.
        Each term is a torque divided by ∫ a cos φ dA of the band, i.e. an equivalent zonal stress in N/m² (positive eastward):
          wind, bottom_drag (full depth only), coriolis (ρ₀ f v),
          lateral_mean / lateral_stationary / lateral_transient: convergence of ρ₀ u v across the band edges, split as
              [ū][v̄] + [ū*v̄*] + [u'v'] (brackets zonal mean, bars the mean over the selected snapshots),
          vertical_mean / vertical_stationary / vertical_transient: ρ₀ u w into the layer through its base,
          remainder: −(sum), i.e. friction at the layer base, numerical dissipation and the time change.
        Returns a dict of arrays, one value per band, with 'lat_edges' and 'layer_depth' as used.
        """
        u, c = self._snapshots('u')
        v, _ = self._snapshots('v')
        w, _ = self._snapshots('w')
        u = 0.5 * (u + np.roll(u, -1, axis=-1))    # to cell centres: u-face i is the west face of cell i
        a, lat_f, z_f = self.radius, c['φ_afa'], c['z_aaf']
        dlon = np.radians(c['λ_faa'][1] - c['λ_faa'][0])
        cos_f, cos_c = np.cos(np.radians(lat_f)), np.cos(np.radians(self.lat))
        area_c = a ** 2 * dlon * len(self.lon) * np.diff(np.sin(np.radians(lat_f)))    # area of each latitude row
        j_edges = np.array([np.argmin(np.abs(lat_f - e)) for e in lat_edges])
        k_base = 0 if layer_depth is None else int(np.argmin(np.abs(z_f + layer_depth)))
        dz = np.diff(z_f)[:, None]
        layer = np.arange(len(self.z)) >= k_base

        def split(p, q):
            """Zonal-mean ⟨[pq]⟩ split into mean, stationary-eddy and transient-eddy parts; p, q are (time, ..., lon)."""
            pm, qm = p.mean(axis=0), q.mean(axis=0)
            total, steady = (p * q).mean(axis=(0, -1)), (pm * qm).mean(axis=-1)
            mean = pm.mean(axis=-1) * qm.mean(axis=-1)
            return mean, steady - mean, total - steady

        # ρ₀ ∮∫ u v a cos φ dx dz across every v-face, x = a cos φ λ; walls carry none
        u_f = np.concatenate([u[:, :, :1] * 0, 0.5 * (u[:, :, 1:] + u[:, :, :-1]), u[:, :, -1:] * 0], axis=2)
        lateral = [RHO_SEAWATER * a * cos_f * 2 * np.pi * a * cos_f * np.sum((part * dz)[layer], axis=0) for part in split(u_f, v)]
        # ρ₀ ∫ u w a cos φ dA up through the layer base (none through the bottom)
        if k_base > 0:
            u_base = 0.5 * (u[:, k_base - 1] + u[:, k_base])
            vertical = [RHO_SEAWATER * a * cos_c * area_c * part for part in split(u_base, w[:, k_base])]
        else:
            vertical = [np.zeros(len(self.lat))] * 3

        omega = 7.29e-5 / self.parameters['planet']['rotational_period']    # omega_Earth / P, as in src/ocean/ocean_sim.jl
        v_c = 0.5 * (v[:, :, 1:] + v[:, :, :-1]).mean(axis=(0, -1))
        coriolis = RHO_SEAWATER * 2 * omega * np.sin(np.radians(self.lat)) * a * cos_c * area_c * np.sum((v_c * dz)[layer], axis=0)
        wind = np.mean(self.wind_stress()[0], axis=-1) * a * cos_c * area_c
        u_b, v_b = u[:, 0], 0.5 * (v[:, 0, 1:] + v[:, 0, :-1])
        bottom_drag = -RHO_SEAWATER * 1e-2 * np.mean(u_b * np.hypot(u_b, v_b), axis=(0, -1)) * a * cos_c * area_c    # C_Bottom_Drag u|u|
        if k_base > 0:
            bottom_drag = np.zeros_like(bottom_drag)

        out = {'lat_edges': lat_f[j_edges], 'layer_depth': -z_f[k_base]}
        norm = np.array([np.sum(a * cos_c[j0:j1] * area_c[j0:j1]) for j0, j1 in zip(j_edges[:-1], j_edges[1:])])
        band = lambda per_row: np.array([per_row[j0:j1].sum() for j0, j1 in zip(j_edges[:-1], j_edges[1:])]) / norm
        converge = lambda flux: (flux[j_edges[:-1]] - flux[j_edges[1:]]) / norm    # in through the south edge, out through the north
        out |= dict(wind=band(wind), bottom_drag=band(bottom_drag), coriolis=band(coriolis))
        for name, part in zip(('mean', 'stationary', 'transient'), lateral):
            out[f'lateral_{name}'] = converge(part)
        for name, part in zip(('mean', 'stationary', 'transient'), vertical):
            out[f'vertical_{name}'] = band(part)
        out['remainder'] = -sum(out[k] for k in out if k not in ('lat_edges', 'layer_depth'))
        return out

    def box_momentum_budget(self, lon_range=(-90, 90), lat_range=(-90, 90), layer_depth=None, eta_levels=(100.0, 750.0)):
        """
        Zonal (relative angular) momentum budget of the box lon_range × lat_range (°, snapped to u- and v-faces) over the full depth or the
        layer from the surface to layer_depth (m, snapped to a w-face); the default is the dayside. As zonal_momentum_budget, each term is a
        torque divided by ∫ a cos φ dA of the box, an equivalent zonal stress in N/m² (positive eastward):
          wind, bottom_drag (full depth only), coriolis (ρ₀ f v),
          pressure_west / pressure_east: push of the pressure p = ρ₀(gη − gα∫_z^0 T dz') on the west face minus that on the east face,
              split into the surface_slope (gη) and baroclinic parts as pressure_slope / pressure_baroclinic,
          advection_west / _east / _south / _north / _base: ρ₀ u (u·n) carried in through each face, of which advection_transient
              is the part from changes between the selected snapshots,
          remainder: −(sum), i.e. friction at the layer base and on the faces, numerical dissipation and the time change.
        """
        u, c = self._snapshots('u')
        v, _ = self._snapshots('v')
        w, _ = self._snapshots('w')
        a, lon_f, lat_f, z_f = self.radius, c['λ_faa'], c['φ_afa'], c['z_aaf']
        nx = len(lon_f)
        dlon, dlat = np.radians(lon_f[1] - lon_f[0]), np.radians(lat_f[1] - lat_f[0])
        wrap = lambda lon: (lon + 180) % 360 - 180
        i0, i1 = (int(np.argmin(np.abs(wrap(lon_f - x)))) for x in lon_range)    # west and east u-faces
        cols = np.arange(i0, i0 + (i1 - i0) % nx) % nx if (i1 - i0) % nx else np.arange(nx)    # cells between them, eastward
        j0, j1 = (int(np.argmin(np.abs(lat_f - x))) for x in lat_range)
        rows = np.arange(j0, j1)
        k_base = 0 if layer_depth is None else int(np.argmin(np.abs(z_f + layer_depth)))
        dz = np.diff(z_f)[k_base:]
        cos_c = np.cos(np.radians(self.lat[rows]))
        area = (a ** 2 * dlon * np.diff(np.sin(np.radians(lat_f)))[rows])[:, None] * np.ones(len(cols))    # (rows, cols)
        arm = a * cos_c[:, None]
        norm = np.sum(arm * area)
        box = lambda f: np.sum(f[..., rows[:, None], cols[None, :]] * arm * area)    # f on (lat, lon) cell centres

        def flux(p, q):
            """⟨p q⟩ and its transient part ⟨p q⟩ − ⟨p⟩⟨q⟩ over the snapshots."""
            total = (p * q).mean(axis=0)
            return total, total - p.mean(axis=0) * q.mean(axis=0)

        out = {'lon_edges': lon_f[[i0, i1]], 'lat_edges': lat_f[[j0, j1]], 'layer_depth': -z_f[k_base]}
        layer = slice(k_base, None)
        transient = 0.0
        # zonal faces: m = u a cos φ carried by u itself, at the u-faces (u-face i is the west face of cell i)
        for name, i, sign in (('west', i0, 1), ('east', i1, -1)):
            if not (i1 - i0) % nx:
                out[f'advection_{name}'] = 0.0
                continue
            total, eddy = flux(u[:, layer, rows, i], u[:, layer, rows, i])
            face = RHO_SEAWATER * np.sum((dz[:, None] * a * dlat) * arm[:, 0] * total)
            out[f'advection_{name}'] = sign * face / norm
            transient += sign * RHO_SEAWATER * np.sum((dz[:, None] * a * dlat) * arm[:, 0] * eddy) / norm
        # meridional faces: u at the v-face (mean of the rows either side, centred in longitude) times v
        u_c = 0.5 * (u + np.roll(u, -1, axis=-1))
        for name, j, sign in (('south', j0, 1), ('north', j1, -1)):
            if j in (0, len(lat_f) - 1):
                out[f'advection_{name}'] = 0.0    # wall
                continue
            u_face = 0.5 * (u_c[:, layer, j - 1][..., cols] + u_c[:, layer, j][..., cols])
            total, eddy = flux(u_face, v[:, layer, j][..., cols])
            weight = dz[:, None] * a * np.cos(np.radians(lat_f[j])) * dlon * a * np.cos(np.radians(lat_f[j]))
            out[f'advection_{name}'] = sign * RHO_SEAWATER * np.sum(weight * total) / norm
            transient += sign * RHO_SEAWATER * np.sum(weight * eddy) / norm
        # base: u at the w-face times w, upward into the layer
        if k_base > 0:
            u_base = 0.5 * (u_c[:, k_base - 1] + u_c[:, k_base])
            total, eddy = flux(u_base, w[:, k_base])
            out['advection_base'] = RHO_SEAWATER * box(total) / norm
            transient += RHO_SEAWATER * box(eddy) / norm
        else:
            out['advection_base'] = 0.0
        out['advection_transient'] = transient    # already inside the face terms

        # pressure on the zonal faces, at the u-faces between the cells either side; the constant in gη cancels
        g_eta = self.surface_geopotential(eta_levels)
        g_alpha = 9.81 * 2e-4    # g_Earth × THERMAL_EXPANSION in src/ocean
        layer_T = self.T * self.dz[:, None, None]
        hydrostatic = -g_alpha * (np.cumsum(layer_T[::-1], axis=0)[::-1] - 0.5 * layer_T)    # −gα ∫_z^0 T dz' to each centre
        out['pressure_slope'] = out['pressure_baroclinic'] = 0.0
        if (i1 - i0) % nx:
            for i, sign in ((i0, 1), (i1, -1)):
                face = lambda f: 0.5 * (f[..., i - 1] + f[..., i % nx])
                weight = (dz[:, None] * a * dlat) * arm[:, 0]
                out['pressure_slope'] += sign * RHO_SEAWATER * np.sum(weight * face(g_eta)[rows]) / norm
                out['pressure_baroclinic'] += sign * RHO_SEAWATER * np.sum(weight * face(hydrostatic)[layer][:, rows]) / norm
        out['pressure'] = out['pressure_slope'] + out['pressure_baroclinic']

        omega = 7.29e-5 / self.parameters['planet']['rotational_period']    # omega_Earth / P, as in src/ocean/ocean_sim.jl
        v_c = 0.5 * (v[:, :, 1:] + v[:, :, :-1]).mean(axis=0)
        f = 2 * omega * np.sin(np.radians(self.lat))[:, None]
        out['coriolis'] = RHO_SEAWATER * box(f * np.sum(v_c[layer] * dz[:, None, None], axis=0)) / norm
        out['wind'] = box(self.wind_stress()[0]) / norm
        u_b, v_b = u_c[:, 0], 0.5 * (v[:, 0, 1:] + v[:, 0, :-1])
        drag = -RHO_SEAWATER * 1e-2 * np.mean(u_b * np.hypot(u_b, v_b), axis=0)    # C_Bottom_Drag u|u|
        out['bottom_drag'] = box(drag) / norm if k_base == 0 else 0.0

        parts = ('wind', 'bottom_drag', 'coriolis', 'pressure', 'advection_west', 'advection_east', 'advection_south', 'advection_north',
                 'advection_base')
        out['remainder'] = -sum(out[k] for k in parts)
        return out

    def _gradient(self, F):
        """Horizontal gradient (∂x, ∂y) of a (..., lat, lon) field on the sphere at the cell centres, periodic in longitude."""
        lat = np.radians(self.lat)[:, None]
        dlon = np.radians(self.lon[1] - self.lon[0])
        F_x = (np.roll(F, -1, axis=-1) - np.roll(F, 1, axis=-1)) / (2 * dlon * self.radius * np.cos(lat))
        return F_x, np.gradient(F, np.radians(self.lat) * self.radius, axis=-2)

    def advection(self):
        """Advective acceleration −(u·∇)u with the spherical metric terms (Vallis 2017, §2.2), in m/s² (east, north), with u moved to the cell centres."""
        u = 0.5 * (self.u + np.roll(self.u, -1, axis=2))    # u-face i is the west face of cell i
        tan_lat = np.tan(np.radians(self.lat))[:, None] / self.radius
        terms = []
        for q in (u, self.v):
            q_x, q_y = self._gradient(q)
            terms.append(-(u * q_x + self.v * q_y + self.w * np.gradient(q, self.z, axis=0)))
        return terms[0] + u * self.v * tan_lat, terms[1] - u ** 2 * tan_lat

    def _checkpoint_eta(self):
        """Free-surface displacement η (m) on the (lat, lon) grid from a checkpoint of this run at this snapshot's time, or None."""
        import glob
        import h5py
        run = os.path.basename(self.filename)[:-len('.nc')]
        for path in glob.glob(os.path.join(os.path.dirname(self.filename), 'checkpoints', f'{run}_iteration*.jld2')):
            with h5py.File(path, 'r') as f:
                if not np.isclose(f['simulation/model/clock'][()][0], self.time):
                    continue
                eta = f['simulation/model/free_surface/displacement/data'][0]
            hy, hx = (np.array(eta.shape) - (len(self.lat), len(self.lon))) // 2    # strip the halos
            return eta[hy:hy + len(self.lat), hx:hx + len(self.lon)]
        return None

    def surface_slope_gradient(self, eta_levels=(100.0, 750.0)):
        """g∇η in m/s² (east, north) at the cell centres, with gη from surface_geopotential."""
        return self._gradient(self.surface_geopotential(eta_levels))

    def surface_geopotential(self, eta_levels=(100.0, 750.0)):
        """
        gη in m²/s² on the (lat, lon) grid, up to a constant. From the saved η, else the run's checkpoint if there is one at this snapshot's
        time; otherwise the least-squares gη whose gradient matches the depth-mean of Coriolis + baroclinic + advection between the depths
        eta_levels (m), where the flow is taken as inviscid and steady (about 10% too weak against checkpoint η).
        """
        if self.eta is not None:
            print('η from the output')
            return 9.81 * self.eta
        eta = self._checkpoint_eta()
        if eta is not None:
            print('η from the checkpoint')
            return 9.81 * eta
        cache = self.__dict__.setdefault('_g_eta', {})
        if tuple(eta_levels) in cache:
            return cache[tuple(eta_levels)]
        from scipy.sparse import coo_matrix
        from scipy.sparse.linalg import lsqr
        levels = (self.z < -eta_levels[0]) & (self.z > -eta_levels[1])
        balance = [c + t + a for c, t, a in zip(self.coriolis_force(), self.thermal_force(), self.advection())]
        target_x, target_y = (self.vertical_mean(b, levels) for b in balance)

        # least squares on the C-grid: (gη_i − gη_{i−1}) / Δ at every interior face against the target averaged to that face
        ny, nx = len(self.lat), len(self.lon)
        index = np.arange(ny * nx).reshape(ny, nx)
        dlon, dlat = np.radians(self.lon[1] - self.lon[0]), np.radians(self.lat[1] - self.lat[0])
        lat_c, lat_f = np.radians(self.lat), np.radians(self.lat[:-1]) + dlat / 2
        dx = (self.radius * np.cos(lat_c) * dlon)[:, None] * np.ones(nx)
        dy = self.radius * dlat * np.ones((ny - 1, nx))
        weight_x, weight_y = np.sqrt(np.cos(lat_c))[:, None] * np.ones(nx), np.sqrt(np.cos(lat_f))[:, None] * np.ones(nx)    # area weights
        east, west = index, np.roll(index, 1, axis=1)
        north, south = index[1:], index[:-1]
        rows = np.arange(east.size + north.size)
        cols = np.concatenate([east.ravel(), west.ravel(), north.ravel(), south.ravel()])
        vals = np.concatenate([(weight_x / dx).ravel(), (-weight_x / dx).ravel(), (weight_y / dy).ravel(), (-weight_y / dy).ravel()])
        A = coo_matrix((vals, (np.concatenate([rows[:east.size], rows[:east.size], rows[east.size:], rows[east.size:]]), cols)),
                       shape=(rows.size, ny * nx)).tocsr()
        b = np.concatenate([(weight_x * 0.5 * (target_x + np.roll(target_x, 1, axis=1))).ravel(),
                            (weight_y * 0.5 * (target_y[1:] + target_y[:-1])).ravel()])
        g_eta = lsqr(A, b, atol=1e-12, btol=1e-12, iter_lim=20000)[0].reshape(ny, nx)
        print(f'η reconstructed from the balance between {eta_levels[0]:.0f} and {eta_levels[1]:.0f} m')
        cache[tuple(eta_levels)] = g_eta
        return g_eta

    def coriolis_force(self):
        """Coriolis acceleration (f v, −f u) in m/s² (east, north), with Ω = omega_Earth / P as in src/ocean/ocean_sim.jl."""
        omega = 7.29e-5 / self.parameters['planet']['rotational_period']
        f = 2 * omega * np.sin(np.radians(self.lat))[:, None]
        return f * self.v, -f * self.u

    def thermal_force(self):
        """Baroclinic pressure-gradient acceleration gα ∫_z^0 ∇T dz' in m/s² (east, north); excludes the unsaved surface term −g∇η."""
        g_alpha = 9.81 * 2e-4    # g_Earth × THERMAL_EXPANSION in src/ocean
        lat = np.radians(self.lat)[None, :, None]
        dlon = np.radians(self.lon[1] - self.lon[0])
        dT_dx = (np.roll(self.T, -1, axis=2) - np.roll(self.T, 1, axis=2)) / (2 * dlon * self.radius * np.cos(lat))
        dT_dy = np.gradient(self.T, np.radians(self.lat) * self.radius, axis=1)

        def from_surface(G):    # ∫ from the surface down to each cell centre: the cells above plus half of this one
            layer = G * self.dz[:, None, None]
            return np.cumsum(layer[::-1], axis=0)[::-1] - 0.5 * layer

        return g_alpha * from_surface(dT_dx), g_alpha * from_surface(dT_dy)

    def vertical_viscosity(self):
        """Shear stress ρ₀ ν ∂(u, v)/∂z in N/m² (east, north) at the cell centres, with the background ν_vertical only (CATKE's ν isn't saved)."""
        mu_vertical = RHO_SEAWATER * self.parameters['physics']['ν_vertical']
        return mu_vertical * np.gradient(self.u, self.z, axis=0), mu_vertical * np.gradient(self.v, self.z, axis=0)


if __name__ == '__main__':

    data = SimulationData('output/dchain4km_Tday10_P30_wind2bar_kv1e-4.nc')
    data.eastward_jet_properties()
    data.deep_circulation_properties()
    data.wind_stress()
