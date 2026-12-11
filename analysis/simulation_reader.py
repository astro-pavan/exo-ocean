"""Reader and diagnostics for the ocean model's NetCDF output."""

import contextlib
import glob
import os
import tomllib
from collections.abc import Iterator

import h5py
import netCDF4
import numpy as np
import xarray as xr
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr

RHO_SEAWATER = 1026.0  # kg/m³, rho_seawater in src/ocean/constants.jl
CP_SEAWATER = 3994.0  # J/(kg K), cp_seawater in src/ocean/constants.jl
THERMAL_EXPANSION = 2e-4  # 1/K, THERMAL_EXPANSION in src/ocean
BOTTOM_DRAG_COEFFICIENT = 1e-2  # C_Bottom_Drag in src/ocean, quadratic drag u|u|
G_EARTH = 9.81  # m/s²
G_ALPHA = G_EARTH * THERMAL_EXPANSION  # m/(s² K), buoyancy per kelvin
OMEGA_EARTH = 7.29e-5  # rad/s; the model uses Ω = OMEGA_EARTH / P (P in days)
N2_MOLAR_MASS = 28.0134e-3  # kg/mol
GAS_CONSTANT = 8.314462618  # J/(mol K)
ZERO_CELSIUS = 273.15  # K
PA_PER_BAR = 1e5
VON_KARMAN = 0.4
LOWEST_SIGMA = 0.925  # σ of CLERO's lowest level
# m/s, floor on U₁₀ in the drag coefficient, as in src/ocean/winds/bulk_formula.jl
MIN_WIND_SPEED = 0.5
SECONDS_PER_HOUR = 3600.0
SECONDS_PER_DAY = 86400.0
SECONDS_PER_YEAR = 365.25 * SECONDS_PER_DAY


def rebin(arr: ArrayLike, factors: tuple[int, ...]) -> NDArray:
    """
    Block-mean an array by an integer factor along each axis.

    Parameters
    ----------
    arr : array_like
        Array of any dimensionality.
    factors : tuple of int
        Reduction factor per axis, e.g. (1, 2, 2) halves the last two axes.

    Returns
    -------
    ndarray
        The block means, shape ``arr.shape[i] // factors[i]``.
    """
    arr = np.asarray(arr)
    if len(factors) != arr.ndim:
        raise ValueError(f"Factors {factors} must match array dimensions {arr.ndim}")

    blocks = []
    for size, factor in zip(arr.shape, factors):
        if size % factor != 0:
            raise ValueError(
                f"Dimension size {size} is not divisible by factor {factor}"
            )
        blocks.extend([size // factor, factor])
    return arr.reshape(blocks).mean(axis=tuple(range(1, len(blocks), 2)))


def _shapiro_1d(f: NDArray, axis: int, order: int, periodic: bool) -> NDArray:
    """One Shapiro filter pass f − (−1)ᵒʳᵈᵉʳ (δ²/4)ᵒʳᵈᵉʳ f along one axis; see shapiro_filter."""
    mode = "wrap" if periodic else "edge"
    pad_width = [(1, 1) if i == axis else (0, 0) for i in range(f.ndim)]
    lo = tuple(slice(0, -2) if i == axis else slice(None) for i in range(f.ndim))
    hi = tuple(slice(2, None) if i == axis else slice(None) for i in range(f.ndim))

    smoothed = f
    for _ in range(order):
        padded = np.pad(smoothed, pad_width, mode=mode)
        smoothed = (padded[hi] - 2.0 * smoothed + padded[lo]) / 4.0
    return f - (-1) ** order * smoothed


def shapiro_filter(
    arr: ArrayLike,
    order: int = 2,
    passes: int = 1,
    axes: tuple[int, ...] = (-2, -1),
    periodic: tuple[int, ...] = (-1,),
) -> NDArray:
    """
    Shapiro filter, which removes 2Δ grid noise while keeping the grid (Shapiro 1970, Rev. Geophys. 8, 359).

    The response R(k) = 1 − sin(kΔ/2)^(2 order) zeroes the 2Δ mode exactly; higher order damps
    resolved scales less. order = 1 is the 1-2-1 filter.

    Parameters
    ----------
    arr : array_like
        Field to filter, e.g. (z, lat, lon).
    order : int
        Half-order of the filter, at least 1.
    passes : int
        Number of times the whole filter is applied.
    axes : tuple of int
        Axes to filter along; default the last two (lat, lon).
    periodic : tuple of int
        Axes with periodic (wrap) boundaries; the others replicate the edge value.

    Returns
    -------
    ndarray
        The filtered field, same shape as arr.
    """
    out = np.array(arr, dtype=float)
    axes = [a % out.ndim for a in axes]
    periodic = {a % out.ndim for a in periodic}

    for _ in range(passes):
        for axis in axes:
            out = _shapiro_1d(out, axis, order, axis in periodic)
    return out


def _select_time(da: xr.DataArray, time_sel: int | slice) -> xr.DataArray:
    """One snapshot (int index) or the mean over a range of snapshots (slice)."""
    if isinstance(time_sel, (int, np.integer)):
        return da.isel(time=time_sel)
    return da.isel(time=time_sel).mean(dim="time")


@contextlib.contextmanager
def open_output(path: str | os.PathLike) -> Iterator[xr.Dataset]:
    """Open a model output file with each snapshot once, keeping the rewrite where a resumed run rewrote snapshots."""
    with xr.open_dataset(path, decode_times=False) as ds:
        yield ds.drop_duplicates("time", keep="last")


def wrap_longitude(lon: ArrayLike) -> NDArray:
    """Longitude (°) wrapped into [−180, 180)."""
    return (np.asarray(lon) + 180) % 360 - 180


def nearest_index(coord: ArrayLike, value: float) -> int:
    """Index of the entry of coord nearest value."""
    return int(np.argmin(np.abs(np.asarray(coord) - value)))


def nearest_longitude_index(lon: ArrayLike, value: float) -> int:
    """Index of the longitude (°) nearest value, allowing for the wrap at ±180°."""
    return int(np.argmin(np.abs(wrap_longitude(np.asarray(lon) - value))))


def pad_periodic_longitude(lon: NDArray, f: NDArray) -> tuple[NDArray, NDArray]:
    """lon (°) and a (..., lon) field with one column added at each end, for longitude-periodic interpolation."""
    lon = np.concatenate([lon[-1:] - 360, lon, lon[:1] + 360])
    return lon, np.concatenate([f[..., -1:], f, f[..., :1]], axis=-1)


def faces_to_centres(a: NDArray, axis: int) -> NDArray:
    """Mean of neighbouring face values along axis, giving the n − 1 cell-centre values."""
    a = np.moveaxis(a, axis, 0)
    return np.moveaxis(0.5 * (a[1:] + a[:-1]), 0, axis)


def _u_to_centres(u: NDArray) -> NDArray:
    """Zonal velocity from the u-faces to the cell centres; u-face i is the west face of cell i."""
    return 0.5 * (u + np.roll(u, -1, axis=-1))


def cell_faces(z: ArrayLike) -> NDArray:
    """Cell faces (m) from the cell centres z (m), working down from the surface at z = 0."""
    faces = np.zeros(len(z) + 1)
    for k in range(len(z) - 1, -1, -1):
        faces[k] = 2 * z[k] - faces[k + 1]
    return faces


def cell_area_weights(lat: ArrayLike) -> NDArray:
    """Relative cell areas Δ(sin φ) of evenly spaced latitude rows centred on lat (°)."""
    lat = np.radians(np.asarray(lat, dtype=float))
    half_dlat = abs(lat[1] - lat[0]) / 2
    return np.sin(lat + half_dlat) - np.sin(lat - half_dlat)


def _integral_from_surface(G: NDArray, dz: NDArray) -> NDArray:
    """∫ G dz' from the surface down to each cell centre of a (z, ...) field: the cells above plus half of this one."""
    layer = G * dz.reshape((-1,) + (1,) * (G.ndim - 1))
    return np.cumsum(layer[::-1], axis=0)[::-1] - 0.5 * layer


def _overlap(faces: ArrayLike, lo: float, hi: float) -> NDArray:
    """Length of each cell [faces[k], faces[k+1]] that lies inside [lo, hi]."""
    faces = np.asarray(faces, dtype=float)
    return np.clip(np.minimum(faces[1:], hi) - np.maximum(faces[:-1], lo), 0, None)


def thermocline_depth(T: ArrayLike, z: ArrayLike, min_contrast: float = 0.1) -> NDArray:
    """
    Thermocline depth of each column, the first moment of the warm anomaly over the coldest water.

    D = ∫ ΔT (−z) dz / ∫ ΔT dz with ΔT = T(z) − min_z T: the pycnocline depth of Gnanadesikan
    (1999, Science 283, note 11) in temperature, equivalent here as the equation of state is linear in T.

    Parameters
    ----------
    T : array_like
        Temperature (°C), shape (z, lat, lon).
    z : array_like
        Cell-centre heights (m, negative down), shape (z,).
    min_contrast : float
        Columns whose top-to-bottom contrast is below this fraction of the largest are NaN.

    Returns
    -------
    ndarray
        D (m, positive down), shape (lat, lon).
    """
    T = np.asarray(T, dtype=float)
    z = np.asarray(z, dtype=float)
    dz = np.diff(cell_faces(z))[:, None, None]

    anomaly = T - T.min(axis=0)
    D = (anomaly * -z[:, None, None] * dz).sum(axis=0) / (anomaly * dz).sum(axis=0)

    contrast = T.max(axis=0) - T.min(axis=0)
    return np.where(contrast > min_contrast * contrast.max(), D, np.nan)


def passive_tracer_mixing(release: str) -> tuple[NDArray, NDArray]:
    """
    Diapycnal κ from a passive-tracer release (src/ocean/tracer_test.jl), a virtual Ledwell et al. (1993, Nature 364, 701) experiment.

    κ = ½ d(W²)/dt / ⟨(∂T/∂z)²⟩, with W = (q84 − q16)/2 the half-width of the tracer's distribution
    in T and the gradient averaged over the tracer between those quantiles, fitted between the
    release's skip and fit_end. z* is the depth of the tracer's median isotherm in the sorted (Walin)
    reference profile of T at release.

    Parameters
    ----------
    release : str
        Path, without suffix, of the run's _moments.csv, _kappa.toml and .nc.

    Returns
    -------
    z_star : ndarray
        Depth (m, negative down) of each tracer, shape (n_tracers,).
    kappa : ndarray
        Diapycnal diffusivity (m²/s) of each tracer, shape (n_tracers,).
    """
    with open(f"{release}_kappa.toml", "rb") as f:
        settings = tomllib.load(f)
    m = np.genfromtxt(f"{release}_moments.csv", delimiter=",", names=True)
    if "c1_halfwidth" not in m.dtype.names or "fit_end" not in settings:
        raise ValueError(
            f"{release} predates the robust tracer moments; rerun tracer_release"
        )

    # the recorder repeats the first and last rows
    m = m[np.unique(m["t"], return_index=True)[1]]
    fit = (m["t"] >= settings["skip"]) & (m["t"] <= settings["fit_end"])
    if fit.sum() < 3:
        raise ValueError(
            f"{release}: fewer than 3 tracer moments between skip and fit_end"
        )

    with netCDF4.Dataset(f"{release}.nc") as ds:
        T0 = np.asarray(ds["T"][0], dtype=float)  # (z, lat, lon) at release
        dz = np.diff(np.asarray(ds["z_aaf"][:], dtype=float))
        lat_faces = np.radians(np.asarray(ds["φ_afa"][:], dtype=float))
    lat_widths = np.diff(np.sin(lat_faces))[: len(T0[0])]
    # cell volume ∝ Δz Δ(sin φ)
    volume = dz[:, None, None] * lat_widths[None, :, None] * np.ones_like(T0)
    depth = dz.sum()

    tracers = sorted(
        {name.split("_")[0] for name in m.dtype.names[1:]}, key=lambda c: int(c[1:])
    )
    z_star, kappa = [], []
    for c in tracers:
        t, W2 = m["t"][fit], m[f"{c}_halfwidth"][fit] ** 2
        kappa.append(np.polyfit(t, W2, 1)[0] / 2 / np.mean(m[f"{c}_Tz2_core"][fit]))
        colder = T0 < np.mean(m[f"{c}_Tmedian"][fit])
        z_star.append(-depth * (1 - volume[colder].sum() / volume.sum()))
    return np.array(z_star), np.array(kappa)


def half_max_bounds(profile: NDArray, coord: NDArray, i: int) -> tuple[float, float]:
    """
    Coordinates either side of index i where profile first drops below one half, linearly interpolated.

    Parameters
    ----------
    profile : ndarray
        Profile normalised to 1 at index i, shape (n,).
    coord : ndarray
        Coordinate of each entry, shape (n,).
    i : int
        Index of the maximum.

    Returns
    -------
    lo, hi : float
        Coordinates of the half maximum below and above i; NaN where the profile never drops below one half.
    """
    below = profile < 0.5
    lower, upper = np.nonzero(below[:i])[0], np.nonzero(below[i:])[0] + i

    lo = hi = np.nan
    if len(lower):
        pair = [lower[-1], lower[-1] + 1]
        lo = np.interp(0.5, profile[pair], coord[pair])
    if len(upper):
        pair = [upper[0], upper[0] - 1]
        hi = np.interp(0.5, profile[pair], coord[pair])
    return lo, hi


def _large_yeager_cd(U: NDArray) -> NDArray:
    """Neutral 10 m drag coefficient of Large & Yeager (2004, NCAR TN-460, eq. 6a) at U₁₀ (m/s), as in bulk_formula.jl."""
    U = np.maximum(U, MIN_WIND_SPEED)
    return 2.7e-3 / U + 1.42e-4 + 7.64e-5 * U


def _neutral_10m_speed(W: NDArray, z: float) -> NDArray:
    """Equivalent neutral 10 m speed (m/s) from the speed W (m/s) at height z (m), as neutral_10m_speed in bulk_formula.jl."""
    U10 = W
    for _ in range(5):
        U10 = W / (1 + np.sqrt(_large_yeager_cd(U10)) / VON_KARMAN * np.log(z / 10))
    return U10


def _lowest_level_height(
    P0: float, rho: NDArray | float, g: float = G_EARTH
) -> NDArray | float:
    """Height (m) of CLERO's lowest level for surface pressure P0 (bar) and air density rho (kg/m³), as in bulk_formula.jl."""
    return P0 * PA_PER_BAR / (rho * g) * np.log(1 / LOWEST_SIGMA)


def pattern_wind(
    dT: float, P0: float, P_rot: float, lon: NDArray, lat: NDArray
) -> tuple[NDArray, NDArray]:
    """
    Closed-form wind at CLERO's lowest level, a port of pattern_wind in src/ocean/winds/pattern_wind.jl.

    Parameters
    ----------
    dT : float
        Day-night forcing contrast T_day − T_night (K).
    P0 : float
        Surface pressure (bar).
    P_rot : float
        Rotation period (days).
    lon, lat : ndarray
        Longitude and latitude (°), broadcastable.

    Returns
    -------
    u, v : ndarray
        Eastward and northward wind (m/s).
    """
    # fitted coefficients, as in src/ocean/winds/pattern_wind.jl
    log_dT, log_P0, log_P = np.log(dT / 40), np.log(P0 / 2), np.log(P_rot / 15)
    U_c = np.exp(3.510292 + 0.226779 * log_dT)
    a_c = np.exp(-0.670852 - 0.394476 * log_P0 + 0.174005 * log_P)
    U_a, G = 3.099589 - 1.701344 * log_P0, -11.156391 + 5.94797 * log_P0
    J_l = -1.759867 + 1.924174 * log_dT - 1.635126 * log_P0 + 2.833388 * log_P
    J_h = 3.396385 + 2.885027 * log_P0 - 4.17552 * log_P

    lam, phi = np.radians(lon), np.radians(lat)
    # angle from the substellar point
    theta = np.arccos(np.clip(np.cos(phi) * np.cos(lam), -1, 1))
    alpha = np.arctan2(np.sin(phi), np.cos(phi) * np.sin(lam))

    def profile(a: float) -> NDArray:
        return 1 / (1 + (theta / a) ** 2)

    def jet(centre: float, width: float) -> NDArray:
        return np.exp(-((np.abs(lat) - centre) ** 2) / (2 * width**2))

    inflow = U_c * profile(a_c) + U_a * profile(2.017085) * np.cos(2 * alpha)
    tangential = G * profile(0.474006) * np.sin(alpha)
    jets = J_l * jet(69.2616, 42.0959) + J_h * jet(75.1794, 26.7884)
    u = -inflow * np.sin(lam) + tangential * np.sin(phi) * np.cos(lam) + jets
    v = -inflow * np.sin(phi) * np.cos(lam) - tangential * np.sin(lam)
    return u, v


def _emulator_wind(
    path: str, lon: NDArray, lat: NDArray
) -> tuple[NDArray, NDArray, NDArray, float, float]:
    """Lowest-level (u, v) (m/s), air density (kg/m³), P0 (bar) and g (m/s²) of a CLERO wind file, bilinear at lon, lat (°)."""
    with netCDF4.Dataset(path) as ds:
        lon_w = np.asarray(ds["lon"][:], dtype=float)
        lat_w = np.asarray(ds["lat"][:], dtype=float)
        # (lat, lon) fields
        fields = [np.asarray(ds[k][:], dtype=float) for k in ("u_0", "v_0", "rho_air")]
        P0, g = float(ds.P0_bar), float(ds.gravity_m_s2)

    points = np.column_stack(
        [np.clip(lat, lat_w[0], lat_w[-1]).ravel(), wrap_longitude(lon).ravel()]
    )

    out = []
    for f in fields:
        lon_wrapped, f_wrapped = pad_periodic_longitude(lon_w, f)
        interpolator = RegularGridInterpolator((lat_w, lon_wrapped), f_wrapped)
        out.append(interpolator(points).reshape(lon.shape))
    return (*out, P0, g)


def surface_wind_stress(
    parameters: dict, lon: ArrayLike, lat: ArrayLike, wind_dir: str = "."
) -> tuple[NDArray, NDArray]:
    """
    Wind stress on the ocean at rest, rebuilt as pattern_wind_stress / emulator_wind_stress in src/ocean.

    τ = ρ_air C_D(U₁₀) U₁₀ U₁₀ (Large & Yeager 2004, NCAR TN-460).

    Parameters
    ----------
    parameters : dict
        The run's parameter file.
    lon, lat : array_like
        Longitude and latitude (°), broadcastable.
    wind_dir : str
        Where to look for an emulator wind file whose recorded path doesn't exist on this machine.

    Returns
    -------
    tau_x, tau_y : ndarray
        Eastward and northward stress (N/m²).
    """
    physics, planet = parameters["physics"], parameters["planet"]
    if physics.get("wind_current_coupling", 1.0) != 1.0:
        raise NotImplementedError(
            "wind_current_coupling != 1: the stress depends on the surface current"
        )

    lon, lat = np.broadcast_arrays(
        np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)
    )
    if physics.get("function_wind", False):
        P0, T_day, T_night = (
            physics["surface_pressure"],
            planet["T_day"],
            planet["T_night"],
        )
        molar_mass = physics.get("air_molar_mass", N2_MOLAR_MASS)
        T_air = (T_day + T_night) / 2 + ZERO_CELSIUS
        # ideal_gas_air_density
        rho = P0 * PA_PER_BAR * molar_mass / (GAS_CONSTANT * T_air)
        u, v = pattern_wind(T_day - T_night, P0, planet["rotational_period"], lon, lat)
        z = _lowest_level_height(P0, rho)
    elif physics.get("emulator_wind", False):
        path = physics["wind_file"]
        if not os.path.exists(path):
            path = os.path.join(wind_dir, os.path.basename(path))
        u, v, rho, P0, g = _emulator_wind(path, lon, lat)
        z = _lowest_level_height(P0, rho, g)
    elif physics.get("wind_field", "nothing") == "nothing":
        return np.zeros(lon.shape), np.zeros(lon.shape)
    else:
        raise ValueError("run used a custom wind_field, which is not recorded")

    W = np.hypot(u, v)
    U10 = _neutral_10m_speed(W, z)
    U10_over_W = np.divide(U10, W, out=np.zeros_like(W), where=W > 0)
    scale = (
        physics.get("wind_stress_scale", 1.0)
        * rho
        * _large_yeager_cd(U10)
        * U10
        * U10_over_W
    )
    return scale * u, scale * v


class SimulationData:
    """Time-mean (or snapshot) ocean fields of one run on the (z, lat, lon) cell centres, with diagnostics."""

    def __init__(
        self, filename: str, lat_bin: bool = False, time: int | slice = slice(-1, None)
    ):
        """
        Parameters
        ----------
        filename : str
            Path to the NetCDF output file; its _parameters.toml must sit beside it.
        lat_bin : bool
            Halve the latitude resolution by averaging pairs of rows.
        time : int or slice
            A single snapshot (e.g. −1 for the last) or a range of snapshots to average (e.g. slice(−10, None)).
        """
        self.filename = filename
        self.time_sel = time
        self._column_heat_flux: dict[float, NDArray] = {}
        self._g_eta: dict[tuple[float, float], NDArray] = {}

        with open_output(filename) as ds:
            time_units = ds["time"].attrs.get("units", "seconds")
            seconds_per_unit = SECONDS_PER_HOUR if time_units.startswith("hours") else 1
            times = np.array(ds["time"]) * seconds_per_unit
            t_sel = times[time]
            self.time = float(np.mean(t_sel))  # s, the mean over the averaged snapshots
            print(f"t_final = {times[-1] / SECONDS_PER_DAY} days")
            if isinstance(time, (int, np.integer)):
                print(
                    f"Loading snapshot at index {time} (t = {t_sel / SECONDS_PER_YEAR:.4f} yrs)"
                )
            else:
                print(
                    f"Averaging {len(t_sel)} snapshots from t = {t_sel[0] / SECONDS_PER_YEAR:.4f} "
                    f"to {t_sel[-1] / SECONDS_PER_YEAR:.4f} yrs"
                )

            self._load_ocean(ds, lat_bin)
        with open(filename[: -len(".nc")] + "_parameters.toml", "rb") as f:
            self.parameters = tomllib.load(f)

    def _load_ocean(self, ds: xr.Dataset, lat_bin: bool) -> None:
        self.sim_type = "ocean"  # sim_type, mslp and vor are read by visualisation.py
        self.mslp = None
        self.vor = None

        T = _select_time(ds["T"], self.time_sel).squeeze()
        z_centre_dim = [d for d in ds.dims if d.startswith("z") and "c" in d][0]
        self.lon = np.array(ds[T.dims[-1]])
        self.lat = np.array(ds[T.dims[-2]])
        self.z = np.array(ds[z_centre_dim].values)
        self.T = np.array(T)
        self.u = np.array(_select_time(ds["u"], self.time_sel).squeeze())
        self.v = np.array(_select_time(ds["v"], self.time_sel).squeeze())
        self.w = np.array(_select_time(ds["w"], self.time_sel).squeeze())

        if self.v.shape[1] > len(self.lat):
            self.v = faces_to_centres(self.v, axis=1)
        if self.w.shape[0] > len(self.z):
            self.w = faces_to_centres(self.w, axis=0)

        # free-surface displacement (m), saved since 2026-11-23
        self.eta = np.array(_select_time(ds["η"], self.time_sel)) if "η" in ds else None
        # planet radius (m) from the grid metrics
        self.radius = float(
            ds["Δy_cca"].values.flat[0] / np.radians(np.diff(self.lat[:2])[0])
        )

        print("---- SHAPES ----")
        self._print_shapes()

        if lat_bin:
            self.lat = rebin(self.lat, (2,))
            self.u, self.v, self.w, self.T = (
                rebin(a, (1, 2, 1)) for a in (self.u, self.v, self.w, self.T)
            )
            self.eta = None if self.eta is None else rebin(self.eta, (2, 1))
            print("-- NEW SHAPES --")
            self._print_shapes()

        self.dlat = abs(self.lat[1] - self.lat[0])  # °, latitude spacing
        self.dz = np.diff(cell_faces(self.z))

    def _print_shapes(self) -> None:
        print(f"sim_type: {self.sim_type}")
        for name in ("lon", "lat", "z", "u", "v", "w", "T"):
            print(f"{name + ':':<4} {getattr(self, name).shape}")

    def wall_latitude(self) -> float:
        """Latitude (°) of the polar walls, the outer face of the last row."""
        return np.max(np.abs(self.lat)) + self.dlat / 2

    def _coriolis_parameter(self) -> NDArray:
        """f = 2Ω sin φ (1/s) on the latitude rows, with Ω = OMEGA_EARTH / P as in src/ocean/ocean_sim.jl."""
        omega = OMEGA_EARTH / self.parameters["planet"]["rotational_period"]
        return 2 * omega * np.sin(np.radians(self.lat))

    def thermocline_depth(self, min_contrast: float = 0.1) -> NDArray:
        """Thermocline depth (m, positive down) on the (lat, lon) grid; see the module-level thermocline_depth."""
        return thermocline_depth(self.T, self.z, min_contrast)

    def vertical_mean(
        self, Q: ArrayLike, levels: slice | NDArray = slice(None), total: bool = False
    ) -> NDArray:
        """
        Thickness-weighted mean of Q over its first (depth) axis, NaNs excluded.

        Parameters
        ----------
        Q : array_like
            Field of shape (z, ...).
        levels : slice or boolean ndarray
            Levels to include.
        total : bool
            Return the integral ∫ Q dz instead of the mean.

        Returns
        -------
        ndarray
            Shape Q.shape[1:].
        """
        Q = np.asarray(Q, dtype=float)[levels]
        dz = self.dz[levels].reshape((-1,) + (1,) * (Q.ndim - 1))
        valid = ~np.isnan(Q)
        normalise = 1 if total else np.sum(np.where(valid, dz, 0), axis=0)
        return np.sum(np.where(valid, dz * Q, 0), axis=0) / normalise

    def area_mean(self, Q: ArrayLike) -> NDArray | float:
        """Area-weighted mean over the last two axes (lat, lon), NaNs excluded; a (z, lat, lon) field gives a profile."""
        Q = np.asarray(Q, dtype=float)
        area = np.broadcast_to(cell_area_weights(self.lat)[:, None], Q.shape)
        valid = ~np.isnan(Q)
        return np.sum(np.where(valid, area * Q, 0), axis=(-2, -1)) / np.sum(
            np.where(valid, area, 0), axis=(-2, -1)
        )

    def volume_mean(self, Q: ArrayLike, levels: slice | NDArray = slice(None)) -> float:
        """Volume-weighted mean of a (z, lat, lon) field over levels, NaNs excluded."""
        return self.area_mean(self.vertical_mean(Q, levels))

    def equatorial_mean(self, Q: NDArray) -> NDArray | float:
        """Mean over the two rows either side of the equator (equal areas, so unweighted), over the last two axes."""
        equator = np.abs(self.lat) < self.dlat
        return np.nanmean(Q[..., equator, :], axis=(-2, -1))

    def mean_temperatures(self) -> tuple[float, float, float]:
        """Volume-mean T, and the area-mean SST of the day (|lon| < 90°) and night sides, all in °C."""
        bulk_T = self.volume_mean(self.T)

        day = np.abs(self.lon) < 90
        sst = self.T[-1]  # the top level is the last index
        day_T_surface = self.area_mean(sst[:, day])
        night_T_surface = self.area_mean(sst[:, ~day])

        print(
            f"Mean T {bulk_T:.3f} °C, dayside SST {day_T_surface:.3f} °C, nightside SST {night_T_surface:.3f} °C"
        )
        return bulk_T, day_T_surface, night_T_surface

    def eastward_jet_properties(
        self, wall_margin: float = 5.0
    ) -> tuple[float, float, float, float, float]:
        """
        The strongest eastward zonal-mean flow, searched more than wall_margin (°) from the polar walls.

        Width and height are full widths at half maximum, walked out from the core and linearly
        interpolated; a jet above half maximum up to the surface has its top at z = 0.

        Returns
        -------
        u_jet_mean : float
            Zonal-mean speed at the core (m/s).
        core_depth : float
            Height of the core (m, negative down).
        jet_width : float
            Width (° latitude).
        jet_height : float
            Height (m).
        u_jet_max : float
            Largest u away from the walls (m/s).
        """
        u_zonal_mean = np.average(self.u, axis=2)
        # clear of the wind-driven wall currents
        away = np.abs(self.lat) < self.wall_latitude() - wall_margin
        u_search = np.where(away[None, :], u_zonal_mean, -np.inf)
        u_jet_max = np.max(self.u[:, away, :])
        u_jet_mean = np.max(u_search)
        print(f"Jet core speed {u_jet_mean:.3f} m/s")
        print(f"Jet max speed {u_jet_max:.3f} m/s")

        k, j = np.unravel_index(np.argmax(u_search), u_search.shape)
        core_depth = self.z[k]
        lat_south, lat_north = half_max_bounds(
            u_zonal_mean[k] / u_jet_mean, self.lat, j
        )
        jet_width = lat_north - lat_south
        print(
            f"Jet core {self.lat[j]:.1f}°, half maximum at {lat_south:.1f}° and {lat_north:.1f}° (width {jet_width:.1f}°)"
        )

        z_bottom, z_top = half_max_bounds(u_zonal_mean[:, j] / u_jet_mean, self.z, k)
        z_top = 0.0 if np.isnan(z_top) else z_top
        jet_height = z_top - z_bottom
        print(
            f"Jet core at {core_depth:.1f} m, half maximum at {z_bottom:.1f} m and {z_top:.1f} m (height {jet_height:.1f} m)"
        )
        return u_jet_mean, core_depth, jet_width, jet_height, u_jet_max

    def westward_jet_properties(
        self, wall_margin: float = 5.0, equator_margin: float = 5.0
    ) -> dict[str, tuple]:
        """
        The strongest westward zonal-mean flow in each hemisphere, between equator_margin and wall_margin (°) from the equator and walls.

        Returns
        -------
        dict
            {'south': ..., 'north': ...}, each (speed (m/s, positive westward), core latitude (°),
            core depth (m), width (°), height (m)); widths and heights are full widths at half maximum.
        """
        u_zonal_mean = -np.mean(self.u, axis=2)  # westward positive
        wall = self.wall_latitude()
        jets = {}

        for name, hemisphere in (("south", self.lat < 0), ("north", self.lat > 0)):
            search = (
                hemisphere
                & (np.abs(self.lat) > equator_margin)
                & (np.abs(self.lat) < wall - wall_margin)
            )
            u_search = np.where(search[None, :], u_zonal_mean, -np.inf)
            k, j = np.unravel_index(np.argmax(u_search), u_search.shape)
            speed = u_zonal_mean[k, j]

            lat_s, lat_n = half_max_bounds(u_zonal_mean[k] / speed, self.lat, j)
            z_bottom, z_top = half_max_bounds(u_zonal_mean[:, j] / speed, self.z, k)
            # above half maximum all the way up: the top is the surface
            z_top = 0.0 if np.isnan(z_top) else z_top
            jets[name] = (
                speed,
                self.lat[j],
                self.z[k],
                lat_n - lat_s,
                z_top - z_bottom,
            )
            print(
                f"{name} westward jet {speed:.3f} m/s at {self.lat[j]:.1f}°, {self.z[k]:.1f} m; "
                f"half maximum {lat_s:.1f}° to {lat_n:.1f}° (width {lat_n - lat_s:.1f}°), "
                f"{z_bottom:.1f} m to {z_top:.1f} m (height {z_top - z_bottom:.1f} m)"
            )
        return jets

    def deep_circulation_properties(self) -> tuple[float, float, float]:
        """
        Thermocline depth and the deep temperature.

        Returns
        -------
        D_mean : float
            Area-weighted mean thermocline depth over valid columns (m).
        D_equator : float
            Mean thermocline depth over the two rows straddling the equator (m).
        deep_T : float
            Volume-mean T below D_mean (°C).
        """
        thermocline = thermocline_depth(self.T, self.z)
        D_mean = self.area_mean(thermocline)
        D_equator = self.equatorial_mean(thermocline)
        print(
            f"Thermocline depth: area-weighted mean {D_mean:.1f} m, equatorial mean {D_equator:.1f} m"
        )

        # D is positive down, z negative
        deep_T = self.volume_mean(self.T, levels=self.z < -D_mean)
        print(f"Mean T below the thermocline {deep_T:.3f} °C")
        return D_mean, D_equator, deep_T

    def _snapshots(self, var: str, **index) -> tuple[NDArray, dict[str, NDArray]]:
        """var at the selected snapshot(s) with isel index, as (time, ...), read from the file so time means are of products; and the grid faces."""
        time = (
            [self.time_sel]
            if isinstance(self.time_sel, (int, np.integer))
            else self.time_sel
        )

        with open_output(self.filename) as ds:
            coords = {
                k: ds[k].values for k in ("λ_faa", "λ_caa", "φ_afa", "φ_aca", "z_aaf")
            }
            data = np.asarray(ds[var].isel(time=time, **index).values, dtype=float)
        return data, coords

    def _heat_transport(
        self,
        flux: NDArray,
        T: NDArray,
        widths: NDArray,
        z_faces: NDArray,
        depth_range: tuple[float, float],
        T_ref: float,
        label: str,
    ) -> tuple[float, float]:
        """ρ₀ c_p ∫∫ (T − T_ref) U dA (W) and ∫∫ U dA (m³/s) over a section; U and T as (time, z, along), widths (m) along the section."""
        dz = _overlap(z_faces, -depth_range[1], -depth_range[0])  # depths positive down
        dA = dz[:, None] * widths[None, :]

        heat = (
            RHO_SEAWATER
            * CP_SEAWATER
            * np.mean(np.nansum((T - T_ref) * flux * dA, axis=(1, 2)))
        )
        volume = np.mean(np.nansum(flux * dA, axis=(1, 2)))

        print(
            f"{label}: heat {heat / 1e15:.4g} PW ({heat / dA.sum():.4g} W/m² over {dA.sum():.3g} m²), "
            f"volume {volume / 1e6:.4g} Sv"
        )
        return heat, volume

    def eastward_heat_flux(
        self,
        lon: float,
        lat_range: tuple[float, float] = (-90, 90),
        depth_range: tuple[float, float] = (0, np.inf),
        T_ref: float = 0.0,
    ) -> tuple[float, float]:
        """
        Eastward heat and volume transport through the meridional plane at the u-face nearest lon.

        Cells partly inside the section count by their overlap. Heat is ρ₀ c_p (T − T_ref) u with T at
        the face (mean of the two neighbouring cells), averaged over the selected snapshots; it depends
        on T_ref unless the volume transport through the section is zero.

        Parameters
        ----------
        lon : float
            Longitude of the section (°).
        lat_range : tuple of float
            Latitudes (°) of the section.
        depth_range : tuple of float
            Depths (m, positive down) of the section.
        T_ref : float
            Reference temperature (°C).

        Returns
        -------
        heat : float
            Heat transport (W).
        volume : float
            Volume transport (m³/s).
        """
        _, c = self._snapshots("T", λ_caa=[0])
        i = nearest_longitude_index(c["λ_faa"], lon)

        u, _ = self._snapshots("u", λ_faa=i)
        # u-face i lies between cells i − 1 and i (periodic)
        T, _ = self._snapshots("T", λ_caa=[i - 1, i])

        widths = self.radius * _overlap(np.radians(c["φ_afa"]), *np.radians(lat_range))
        label = (
            f"Eastward through lon = {c['λ_faa'][i]:.1f}°, lat {lat_range[0]}° to {lat_range[1]}°, "
            f"{depth_range[0]} to {depth_range[1]} m"
        )
        return self._heat_transport(
            u, T.mean(axis=-1), widths, c["z_aaf"], depth_range, T_ref, label
        )

    def northward_heat_flux(
        self,
        lat: float,
        lon_range: tuple[float, float] = (-180, 180),
        depth_range: tuple[float, float] = (0, np.inf),
        T_ref: float = 0.0,
    ) -> tuple[float, float]:
        """
        Northward heat (W) and volume (m³/s) transport through the zonal plane at the v-face nearest lat (°).

        lon_range (°) runs west to east within −180 to 180; otherwise as eastward_heat_flux.
        """
        _, c = self._snapshots("T", λ_caa=[0])
        j = nearest_index(c["φ_afa"], lat)
        if j in (0, len(c["φ_afa"]) - 1):
            return 0.0, 0.0  # the polar walls

        v, _ = self._snapshots("v", φ_afa=j)
        T, _ = self._snapshots("T", φ_aca=[j - 1, j])

        lon_faces = np.append(c["λ_faa"], c["λ_faa"][0] + 360)
        widths = (
            self.radius
            * np.cos(np.radians(c["φ_afa"][j]))
            * _overlap(np.radians(lon_faces), *np.radians(lon_range))
        )
        label = (
            f"Northward through lat = {c['φ_afa'][j]:.1f}°, lon {lon_range[0]}° to {lon_range[1]}°, "
            f"{depth_range[0]} to {depth_range[1]} m"
        )
        return self._heat_transport(
            v, T.mean(axis=-2), widths, c["z_aaf"], depth_range, T_ref, label
        )

    def column_eastward_heat_flux(self, T_ref: float = 0.0) -> NDArray:
        """
        Depth-integrated eastward heat flux ρ₀ c_p ∫(T − T_ref) u dz (W/m), shape (lat, lon).

        The cell-centre value is the mean of the two neighbouring u-faces, averaged over the selected
        snapshots after multiplying. It depends on T_ref (°C) where ∫u dz ≠ 0.
        """
        # cached: rotating_globe asks once per frame
        if T_ref not in self._column_heat_flux:
            u, c = self._snapshots("u")
            T, _ = self._snapshots("T")
            dz = np.diff(c["z_aaf"])[None, :, None, None]
            T_face = 0.5 * (T + np.roll(T, 1, axis=-1))
            F = (
                RHO_SEAWATER
                * CP_SEAWATER
                * np.mean(np.nansum((T_face - T_ref) * u * dz, axis=1), axis=0)
            )
            self._column_heat_flux[T_ref] = _u_to_centres(F)
        return self._column_heat_flux[T_ref]

    def wind_stress(self) -> tuple[NDArray, NDArray]:
        """Wind stress (τx, τy) in N/m² (positive east/north), shape (lat, lon), from the run's parameters; see surface_wind_stress."""
        wind_dir = os.path.join(os.path.dirname(self.filename), "winds")
        return surface_wind_stress(
            self.parameters, self.lon[None, :], self.lat[:, None], wind_dir
        )

    def vertical_profile(self) -> tuple[NDArray, NDArray]:
        """Area-mean T (°C) and advective-diffusive κ = w (∂T/∂z)/(∂²T/∂z²) (m²/s) profiles, shape (z,)."""
        dT_dz = np.gradient(self.T, self.z, axis=0)
        d2T_dz2 = np.gradient(dT_dz, self.z, axis=0)
        kappa = self.w * (dT_dz / d2T_dz2)
        return self.area_mean(self.T), self.area_mean(kappa)

    def passive_tracer_mixing(
        self, release: str | None = None
    ) -> tuple[NDArray, NDArray]:
        """Tracer-release κ profile (z* in m, κ in m²/s) of this run; release defaults to tracer_release's <run>_tracers beside the run."""
        release = release or self.filename[: -len(".nc")] + "_tracers"
        if not os.path.exists(f"{release}_kappa.toml"):
            raise FileNotFoundError(
                f"No tracer release at {release}; run tracer_release (src/ocean/tracer_test.jl) on this run first."
            )

        with open(f"{release}_kappa.toml", "rb") as f:
            run = tomllib.load(f)["run"]
        if run != os.path.basename(self.filename)[: -len(".nc")]:
            print(f"Warning: {release} is a release in {run}, not in this run")

        z_star, kappa = passive_tracer_mixing(release)
        print(
            "Tracer κ: "
            + ", ".join(f"{k:.2e} m²/s at {z:.0f} m" for z, k in zip(z_star, kappa))
        )
        return z_star, kappa

    def force_balance(
        self, layer_depth: float, eta_levels: tuple[float, float] = (100.0, 750.0)
    ) -> tuple[NDArray, ...]:
        """
        Momentum balance of the layer from the surface to layer_depth (m), as forces per unit area ρ₀∫(acceleration)dz.

        The surface-slope pressure −g∇η uses gη from surface_geopotential(eta_levels). The remainder
        (−sum) is friction at layer_depth, horizontal viscosity and the time change.

        Returns
        -------
        tuple of ndarray
            (east, north) pairs of the Coriolis, baroclinic pressure (thermal_force), wind stress,
            advection −(u·∇)u and surface-slope terms, each in N/m² with shape (lat, lon).
        """
        # thickness of each cell inside the layer
        dz = _overlap(cell_faces(self.z), -layer_depth, 0)[:, None, None]

        def integrate(a: NDArray) -> NDArray:
            return RHO_SEAWATER * np.sum(a * dz, axis=0)

        coriolis_east, coriolis_north = (integrate(a) for a in self.coriolis_force())
        thermal_east, thermal_north = (integrate(a) for a in self.thermal_force())
        advection_east, advection_north = (integrate(a) for a in self.advection())
        wind_east, wind_north = self.wind_stress()

        g_eta_x, g_eta_y = self.surface_slope_gradient(eta_levels)
        mass = RHO_SEAWATER * dz.sum()

        return (
            coriolis_east,
            coriolis_north,
            thermal_east,
            thermal_north,
            wind_east,
            wind_north,
            advection_east,
            advection_north,
            -mass * g_eta_x,
            -mass * g_eta_y,
        )

    def _budget_fields(self, layer_depth: float | None) -> tuple:
        """
        Snapshots and layer base shared by the momentum budgets.

        Returns
        -------
        u, v, w : ndarray
            Velocities (m/s) on their faces at the selected snapshots, shape (time, z, lat, lon).
        coords : dict
            Grid faces, as _snapshots.
        k_base : int
            w-face at the layer base nearest layer_depth (m); 0, the bottom, for None.
        u_base : ndarray or None
            u at the cell centres on that w-face, shape (time, lat, lon); None for the full depth.
        """
        u, coords = self._snapshots("u")
        v, _ = self._snapshots("v")
        w, _ = self._snapshots("w")

        k_base = (
            0 if layer_depth is None else nearest_index(coords["z_aaf"], -layer_depth)
        )
        u_base = None
        if k_base > 0:
            u_c = _u_to_centres(u)
            u_base = 0.5 * (u_c[:, k_base - 1] + u_c[:, k_base])
        return u, v, w, coords, k_base, u_base

    def _bottom_drag(self, u_centres: NDArray, v: NDArray) -> NDArray:
        """Time-mean quadratic bottom drag −ρ₀ C_D u_b |u_b| (N/m²), shape (lat, lon), from (time, z, ...) u at centres and v at faces."""
        u_b, v_b = u_centres[:, 0], faces_to_centres(v[:, 0], axis=-2)
        return (
            -RHO_SEAWATER
            * BOTTOM_DRAG_COEFFICIENT
            * np.mean(u_b * np.hypot(u_b, v_b), axis=0)
        )

    def zonal_momentum_budget(
        self, lat_edges: ArrayLike, layer_depth: float | None = None
    ) -> dict[str, NDArray]:
        """
        Zonal (relative angular) momentum budget of latitude bands, in the flux form of Zeng & Yang (2021, ApJ 909, 141, eq. 1).

        Integrated around full latitude circles the zonal pressure force vanishes, and advection only
        moves momentum between regions. Each term is a torque divided by ∫ a cos φ dA of the band,
        an equivalent zonal stress in N/m² (positive eastward).

        Parameters
        ----------
        lat_edges : array_like
            Band edges (°), snapped to v-faces.
        layer_depth : float or None
            Integrate from the surface to this depth (m, snapped to a w-face); None for the full depth.

        Returns
        -------
        dict
            One value per band for each of: wind; bottom_drag (full depth only); coriolis (ρ₀ f v);
            lateral_mean / _stationary / _transient, the convergence of ρ₀ u v across the band edges
            split as [ū][v̄] + [ū*v̄*] + [u'v'] (brackets zonal mean, bars the mean over the selected
            snapshots); vertical_mean / _stationary / _transient, ρ₀ u w into the layer through its base;
            remainder, −(sum): friction at the layer base, numerical dissipation and the time change.
            Also 'lat_edges' and 'layer_depth' as used.
        """
        u, v, w, c, k_base, u_base = self._budget_fields(layer_depth)
        u = _u_to_centres(u)

        a, lat_f, z_f = self.radius, c["φ_afa"], c["z_aaf"]
        dlon = np.radians(c["λ_faa"][1] - c["λ_faa"][0])
        cos_f, cos_c = np.cos(np.radians(lat_f)), np.cos(np.radians(self.lat))
        row_area = a**2 * dlon * len(self.lon) * np.diff(np.sin(np.radians(lat_f)))
        row_arm_area = a * cos_c * row_area

        j_edges = np.array([nearest_index(lat_f, e) for e in lat_edges])
        dz = np.diff(z_f)[:, None]
        layer = np.arange(len(self.z)) >= k_base

        def split(p: NDArray, q: NDArray) -> tuple[NDArray, NDArray, NDArray]:
            """Zonal-mean ⟨[pq]⟩ split into mean, stationary-eddy and transient-eddy parts; p, q are (time, ..., lon)."""
            pm, qm = p.mean(axis=0), q.mean(axis=0)
            total, steady = (p * q).mean(axis=(0, -1)), (pm * qm).mean(axis=-1)
            mean = pm.mean(axis=-1) * qm.mean(axis=-1)
            return mean, steady - mean, total - steady

        # ρ₀ ∮∫ u v a cos φ dx dz across every v-face, x = a cos φ λ; walls carry none
        zero = np.zeros_like(u[:, :, :1])
        u_f = np.concatenate([zero, faces_to_centres(u, axis=2), zero], axis=2)
        lateral = [
            RHO_SEAWATER
            * a
            * cos_f
            * 2
            * np.pi
            * a
            * cos_f
            * np.sum((part * dz)[layer], axis=0)
            for part in split(u_f, v)
        ]

        # ρ₀ ∫ u w a cos φ dA up through the layer base (none through the bottom)
        if k_base > 0:
            vertical = [
                RHO_SEAWATER * row_arm_area * part
                for part in split(u_base, w[:, k_base])
            ]
        else:
            vertical = [np.zeros(len(self.lat))] * 3

        v_c = faces_to_centres(v, axis=2).mean(axis=(0, -1))
        coriolis = (
            RHO_SEAWATER
            * self._coriolis_parameter()
            * row_arm_area
            * np.sum((v_c * dz)[layer], axis=0)
        )

        wind = np.mean(self.wind_stress()[0], axis=-1) * row_arm_area
        bottom_drag = self._bottom_drag(u, v).mean(axis=-1) * row_arm_area
        if k_base > 0:
            bottom_drag = np.zeros_like(bottom_drag)

        bands = list(zip(j_edges[:-1], j_edges[1:]))
        norm = np.array([row_arm_area[j0:j1].sum() for j0, j1 in bands])

        def band(per_row: NDArray) -> NDArray:
            return np.array([per_row[j0:j1].sum() for j0, j1 in bands]) / norm

        def converge(flux: NDArray) -> NDArray:
            # in through the south edge, out through the north
            return (flux[j_edges[:-1]] - flux[j_edges[1:]]) / norm

        terms = dict(
            wind=band(wind), bottom_drag=band(bottom_drag), coriolis=band(coriolis)
        )

        parts = ("mean", "stationary", "transient")
        terms |= {
            f"lateral_{name}": converge(part) for name, part in zip(parts, lateral)
        }
        terms |= {f"vertical_{name}": band(part) for name, part in zip(parts, vertical)}

        terms["remainder"] = -sum(terms.values())
        return {"lat_edges": lat_f[j_edges], "layer_depth": -z_f[k_base]} | terms

    def box_momentum_budget(
        self,
        lon_range: tuple[float, float] = (-90, 90),
        lat_range: tuple[float, float] = (-90, 90),
        layer_depth: float | None = None,
        eta_levels: tuple[float, float] = (100.0, 750.0),
    ) -> dict[str, float | NDArray]:
        """
        Zonal (relative angular) momentum budget of a lat-lon box; as zonal_momentum_budget, each term is an equivalent zonal stress.

        Parameters
        ----------
        lon_range : tuple of float
            West and east edges (°, snapped to u-faces), running eastward; the default is the dayside.
        lat_range : tuple of float
            South and north edges (°, snapped to v-faces).
        layer_depth : float or None
            Integrate from the surface to this depth (m, snapped to a w-face); None for the full depth.
        eta_levels : tuple of float
            Depths (m) passed to surface_geopotential.

        Returns
        -------
        dict
            Terms in N/m² (positive eastward): wind; bottom_drag (full depth only); coriolis (ρ₀ f v);
            pressure, the push of p = ρ₀(gη − gα∫_z^0 T dz') on the west face minus that on the east
            face, split as pressure_slope (gη) and pressure_baroclinic; advection_west / _east / _south /
            _north / _base, ρ₀ u (u·n) carried in through each face, of which advection_transient is
            the part from changes between the snapshots; remainder, −(sum): friction at the base and
            on the faces, numerical dissipation and the time change. Also the edges and layer_depth as used.
        """
        u, v, w, c, k_base, u_base = self._budget_fields(layer_depth)

        a, lon_f, lat_f, z_f = self.radius, c["λ_faa"], c["φ_afa"], c["z_aaf"]
        nx = len(lon_f)
        dlon, dlat = np.radians(lon_f[1] - lon_f[0]), np.radians(lat_f[1] - lat_f[0])

        # west and east u-faces
        i0, i1 = (nearest_longitude_index(lon_f, x) for x in lon_range)
        n_cols = (i1 - i0) % nx
        # cells between them, eastward
        cols = np.arange(i0, i0 + n_cols) % nx if n_cols else np.arange(nx)
        j0, j1 = (nearest_index(lat_f, x) for x in lat_range)
        rows = np.arange(j0, j1)
        layer = slice(k_base, None)
        dz = np.diff(z_f)[layer]

        arm = a * np.cos(np.radians(self.lat[rows]))[:, None]
        row_area = a**2 * dlon * np.diff(np.sin(np.radians(lat_f)))[rows]
        area = row_area[:, None] * np.ones(len(cols))  # (rows, cols)
        norm = np.sum(arm * area)
        # (z, rows), per unit stress on a u-face column
        zonal_face_weight = (dz[:, None] * a * dlat) * arm[:, 0]

        def box(f: NDArray) -> float:
            """Torque of a (lat, lon) cell-centre field over the box."""
            return np.sum(f[..., rows[:, None], cols[None, :]] * arm * area)

        def flux(p: NDArray, q: NDArray) -> tuple[NDArray, NDArray]:
            """⟨p q⟩ and its transient part ⟨p q⟩ − ⟨p⟩⟨q⟩ over the snapshots."""
            total = (p * q).mean(axis=0)
            return total, total - p.mean(axis=0) * q.mean(axis=0)

        out = {
            "lon_edges": lon_f[[i0, i1]],
            "lat_edges": lat_f[[j0, j1]],
            "layer_depth": -z_f[k_base],
        }

        transient = 0.0
        # zonal faces: m = u a cos φ carried by u itself, at the u-faces
        for name, i, sign in (("west", i0, 1), ("east", i1, -1)):
            if not n_cols:
                out[f"advection_{name}"] = 0.0
                continue
            total, eddy = flux(u[:, layer, rows, i], u[:, layer, rows, i])
            out[f"advection_{name}"] = (
                sign * RHO_SEAWATER * np.sum(zonal_face_weight * total) / norm
            )
            transient += sign * RHO_SEAWATER * np.sum(zonal_face_weight * eddy) / norm

        # meridional faces: u at the v-face (mean of the rows either side, centred in longitude) times v
        u_c = _u_to_centres(u)
        for name, j, sign in (("south", j0, 1), ("north", j1, -1)):
            if j in (0, len(lat_f) - 1):
                out[f"advection_{name}"] = 0.0  # wall
                continue
            u_face = 0.5 * (
                u_c[:, layer, j - 1][..., cols] + u_c[:, layer, j][..., cols]
            )
            total, eddy = flux(u_face, v[:, layer, j][..., cols])
            cos_j = np.cos(np.radians(lat_f[j]))
            weight = dz[:, None] * a * cos_j * dlon * a * cos_j
            out[f"advection_{name}"] = (
                sign * RHO_SEAWATER * np.sum(weight * total) / norm
            )
            transient += sign * RHO_SEAWATER * np.sum(weight * eddy) / norm

        # base: u at the w-face times w, upward into the layer
        if k_base > 0:
            total, eddy = flux(u_base, w[:, k_base])
            out["advection_base"] = RHO_SEAWATER * box(total) / norm
            transient += RHO_SEAWATER * box(eddy) / norm
        else:
            out["advection_base"] = 0.0
        out["advection_transient"] = transient  # already inside the face terms

        # pressure on the zonal faces, at the u-faces between the cells either side; the constant in gη cancels
        g_eta = self.surface_geopotential(eta_levels)
        hydrostatic = -G_ALPHA * _integral_from_surface(self.T, self.dz)
        out["pressure_slope"] = out["pressure_baroclinic"] = 0.0
        if n_cols:
            for i, sign in ((i0, 1), (i1, -1)):

                def face(f: NDArray) -> NDArray:
                    return 0.5 * (f[..., i - 1] + f[..., i % nx])

                out["pressure_slope"] += (
                    sign
                    * RHO_SEAWATER
                    * np.sum(zonal_face_weight * face(g_eta)[rows])
                    / norm
                )
                baroclinic = face(hydrostatic)[layer][:, rows]
                out["pressure_baroclinic"] += (
                    sign * RHO_SEAWATER * np.sum(zonal_face_weight * baroclinic) / norm
                )
        out["pressure"] = out["pressure_slope"] + out["pressure_baroclinic"]

        v_c = faces_to_centres(v, axis=2).mean(axis=0)
        f = self._coriolis_parameter()[:, None]
        out["coriolis"] = (
            RHO_SEAWATER
            * box(f * np.sum(v_c[layer] * dz[:, None, None], axis=0))
            / norm
        )

        out["wind"] = box(self.wind_stress()[0]) / norm
        out["bottom_drag"] = (
            box(self._bottom_drag(u_c, v)) / norm if k_base == 0 else 0.0
        )

        parts = ("wind", "bottom_drag", "coriolis", "pressure")
        parts += tuple(
            f"advection_{face}" for face in ("west", "east", "south", "north", "base")
        )
        out["remainder"] = -sum(out[k] for k in parts)
        return out

    def _gradient(self, F: NDArray) -> tuple[NDArray, NDArray]:
        """Horizontal gradient (∂x, ∂y) of a (..., lat, lon) field on the sphere at the cell centres, periodic in longitude."""
        lat = np.radians(self.lat)[:, None]
        dlon = np.radians(self.lon[1] - self.lon[0])
        F_x = (np.roll(F, -1, axis=-1) - np.roll(F, 1, axis=-1)) / (
            2 * dlon * self.radius * np.cos(lat)
        )
        return F_x, np.gradient(F, np.radians(self.lat) * self.radius, axis=-2)

    def advection(self) -> tuple[NDArray, NDArray]:
        """Advective acceleration −(u·∇)u (m/s², east, north) with the spherical metric terms (Vallis 2017, §2.2), u at the cell centres."""
        u = _u_to_centres(self.u)
        tan_lat = np.tan(np.radians(self.lat))[:, None] / self.radius

        terms = []
        for q in (u, self.v):
            q_x, q_y = self._gradient(q)
            terms.append(
                -(u * q_x + self.v * q_y + self.w * np.gradient(q, self.z, axis=0))
            )
        return terms[0] + u * self.v * tan_lat, terms[1] - u**2 * tan_lat

    def _checkpoint_eta(self) -> NDArray | None:
        """Free-surface displacement η (m), shape (lat, lon), from a checkpoint of this run at this snapshot's time, or None."""
        run = os.path.basename(self.filename)[: -len(".nc")]
        pattern = os.path.join(
            os.path.dirname(self.filename), "checkpoints", f"{run}_iteration*.jld2"
        )

        for path in glob.glob(pattern):
            with h5py.File(path, "r") as f:
                if not np.isclose(f["simulation/model/clock"][()][0], self.time):
                    continue
                eta = f["simulation/model/free_surface/displacement/data"][0]
            # strip the halos
            hy, hx = (np.array(eta.shape) - (len(self.lat), len(self.lon))) // 2
            return eta[hy : hy + len(self.lat), hx : hx + len(self.lon)]
        return None

    def surface_slope_gradient(
        self, eta_levels: tuple[float, float] = (100.0, 750.0)
    ) -> tuple[NDArray, NDArray]:
        """g∇η (m/s², east, north) at the cell centres, with gη from surface_geopotential."""
        return self._gradient(self.surface_geopotential(eta_levels))

    def surface_geopotential(
        self, eta_levels: tuple[float, float] = (100.0, 750.0)
    ) -> NDArray:
        """
        gη (m²/s²) up to a constant, shape (lat, lon).

        From the saved η, else the run's checkpoint at this snapshot's time; otherwise the least-squares
        gη whose gradient matches the depth mean of Coriolis + baroclinic + advection between the depths
        eta_levels (m), where the flow is taken as inviscid and steady (about 10% too weak against checkpoint η).
        """
        if self.eta is not None:
            print("η from the output")
            return G_EARTH * self.eta

        eta = self._checkpoint_eta()
        if eta is not None:
            print("η from the checkpoint")
            return G_EARTH * eta

        key = tuple(eta_levels)
        if key in self._g_eta:
            return self._g_eta[key]

        levels = (self.z < -eta_levels[0]) & (self.z > -eta_levels[1])
        balance = [
            c + t + a
            for c, t, a in zip(
                self.coriolis_force(), self.thermal_force(), self.advection()
            )
        ]
        target_x, target_y = (self.vertical_mean(b, levels) for b in balance)

        # least squares on the C-grid: (gη_i − gη_{i−1}) / Δ at every interior face against the target averaged to that face
        ny, nx = len(self.lat), len(self.lon)
        index = np.arange(ny * nx).reshape(ny, nx)
        dlon, dlat = np.radians(self.lon[1] - self.lon[0]), np.radians(self.dlat)
        lat_c, lat_f = np.radians(self.lat), np.radians(self.lat[:-1]) + dlat / 2
        dx = (self.radius * np.cos(lat_c) * dlon)[:, None] * np.ones(nx)
        dy = self.radius * dlat * np.ones((ny - 1, nx))
        weight_x = np.sqrt(np.cos(lat_c))[:, None] * np.ones(nx)  # area weights
        weight_y = np.sqrt(np.cos(lat_f))[:, None] * np.ones(nx)

        east, west = index, np.roll(index, 1, axis=1)
        north, south = index[1:], index[:-1]
        rows_x, rows_y = np.arange(east.size), east.size + np.arange(north.size)
        rows = np.concatenate([rows_x, rows_x, rows_y, rows_y])
        cols = np.concatenate(
            [east.ravel(), west.ravel(), north.ravel(), south.ravel()]
        )
        vals = np.concatenate(
            [
                (weight_x / dx).ravel(),
                (-weight_x / dx).ravel(),
                (weight_y / dy).ravel(),
                (-weight_y / dy).ravel(),
            ]
        )
        A = coo_matrix(
            (vals, (rows, cols)), shape=(east.size + north.size, ny * nx)
        ).tocsr()

        b = np.concatenate(
            [
                (weight_x * 0.5 * (target_x + np.roll(target_x, 1, axis=1))).ravel(),
                (weight_y * faces_to_centres(target_y, axis=0)).ravel(),
            ]
        )

        g_eta = lsqr(A, b, atol=1e-12, btol=1e-12, iter_lim=20000)[0].reshape(ny, nx)
        print(
            f"η reconstructed from the balance between {eta_levels[0]:.0f} and {eta_levels[1]:.0f} m"
        )
        self._g_eta[key] = g_eta
        return g_eta

    def coriolis_force(self) -> tuple[NDArray, NDArray]:
        """Coriolis acceleration (f v, −f u) in m/s² (east, north), shape (z, lat, lon)."""
        f = self._coriolis_parameter()[:, None]
        return f * self.v, -f * self.u

    def thermal_force(self) -> tuple[NDArray, NDArray]:
        """Baroclinic pressure-gradient acceleration gα ∫_z^0 ∇T dz' in m/s² (east, north); excludes the surface term −g∇η."""
        dT_dx, dT_dy = self._gradient(self.T)
        force_x = G_ALPHA * _integral_from_surface(dT_dx, self.dz)
        force_y = G_ALPHA * _integral_from_surface(dT_dy, self.dz)
        return force_x, force_y

    def vertical_viscosity(self) -> tuple[NDArray, NDArray]:
        """Shear stress ρ₀ ν ∂(u, v)/∂z in N/m² (east, north) with the background ν_vertical only (CATKE's ν isn't saved)."""
        mu_vertical = RHO_SEAWATER * self.parameters["physics"]["ν_vertical"]
        stress_x = mu_vertical * np.gradient(self.u, self.z, axis=0)
        stress_y = mu_vertical * np.gradient(self.v, self.z, axis=0)
        return stress_x, stress_y


if __name__ == "__main__":
    data = SimulationData("output/dchain4km_Tday10_P30_wind2bar_kv1e-4.nc")
    data.eastward_jet_properties()
    data.deep_circulation_properties()
    data.wind_stress()
