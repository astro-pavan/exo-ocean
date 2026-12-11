"""2D circulation plots: a velocity field drawn as streamlines or quiver arrows over a coloured background."""

import io
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import CenteredNorm, Normalize
from matplotlib.figure import Figure
from matplotlib.gridspec import SubplotSpec
from matplotlib.projections.geo import GeoAxes
from matplotlib.ticker import MaxNLocator
from numpy.typing import ArrayLike, NDArray
from PIL import Image
from scipy.interpolate import RegularGridInterpolator

from analysis.simulation_reader import (
    SECONDS_PER_DAY,
    SimulationData,
    cell_area_weights,
    nearest_index,
    nearest_longitude_index,
    pad_periodic_longitude,
    shapiro_filter,
)

try:  # cartopy (ocean-venv) is only needed for the orthographic globe
    import cartopy.crs as ccrs
    from cartopy.mpl.geoaxes import GeoAxes as CartopyAxes
except ImportError:
    ccrs = CartopyAxes = None

# day-night boundary at lon = ±90°
TERMINATOR_STYLE = dict(color="0.3", linestyle="--", linewidth=0.8)
SUBSTELLAR_STYLE = dict(
    marker="*", markersize=14, color="gold", mec="k", zorder=5, clip_on=False
)
ARROW_STYLE = dict(width=0.0025, headwidth=4, color="k")
STRESS_COLOUR = "tab:red"  # wind-stress arrows drawn over the ocean flow
SECTION_LINE_STYLE = dict(color="black", linewidth=1.5)
DAY_NIGHT_LABELS = (
    (-135, "Nightside"),
    (-45, "Dayside"),
    (0, "Substellar"),
    (45, "Dayside"),
    (135, "Nightside"),
)
W_FILTER_ORDER = 2  # Shapiro filter half-order for w
REFERENCE_PERCENTILE = 95  # arrow keys show a round speed near this percentile

# layer momentum balance terms, plus 'Remainder'
FORCE_TERMS = ("Coriolis", "Wind", "Advection", "Pressure")
# e.g. 'coriolis_east'; 'ageostrophic' is −(Coriolis + pressure), the force left once geostrophy is taken out
FORCE_COLOURS = tuple(
    f"{term.lower()}_{c}"
    for term in (*FORCE_TERMS, "Remainder", "Ageostrophic")
    for c in ("east", "north")
)
# horizontal_circulation only: no section counterpart
MAP_ONLY_COLOURS = ("q_east", *FORCE_COLOURS)
COLOUR_MAPS = {
    "u": "PiYG",
    "v": "RdBu_r",
    "w": "RdBu_r",
    "speed": "Blues",
    "T": "RdBu_r",
    "q_east": "PiYG",
    "force": "RdBu_r",
} | {name: "RdBu_r" for name in FORCE_COLOURS}

MOMENTUM_TERMS = {  # labels and line styles of zonal_momentum_budget_profile
    "wind": ("Wind stress", "tab:blue", "-"),
    "bottom_drag": ("Bottom drag", "tab:brown", "-"),
    "coriolis": ("Coriolis", "tab:purple", "-"),
    "lateral_mean": ("Mean circulation", "tab:green", "-"),
    "lateral_stationary": ("Stationary eddies", "tab:red", "-"),
    "lateral_transient": ("Transient eddies", "tab:orange", "-"),
    "vertical": ("Vertical transport at base", "tab:cyan", "--"),
    "remainder": ("Remainder", "0.4", ":"),
}
BOX_TERMS = {  # bars of box_momentum_budget_bars, top to bottom
    "wind": "Wind stress",
    "bottom_drag": "Bottom drag",
    "coriolis": "Coriolis",
    "pressure_slope": "Pressure: surface slope",
    "pressure_baroclinic": "Pressure: baroclinic",
    "advection_west": "Advection in: west face",
    "advection_east": "Advection in: east face",
    "advection_south": "Advection in: south face",
    "advection_north": "Advection in: north face",
    "advection_base": "Advection in: base",
    "remainder": "Remainder",
}


def round_1sf(x: float) -> float:
    """x rounded to one significant figure."""
    return float(f"{x:.1g}")


def reference_speed(speed: ArrayLike) -> float:
    """Round reference speed for an arrow key: the REFERENCE_PERCENTILE of speed, to one significant figure."""
    return round_1sf(np.nanpercentile(speed, REFERENCE_PERCENTILE))


def _interp(
    x: NDArray, y: NDArray, field: NDArray, xi: NDArray, yi: NDArray
) -> NDArray:
    """Bilinearly interpolate a (y, x) field onto the grid (yi, xi)."""
    points = np.stack(np.meshgrid(yi, xi, indexing="ij"), axis=-1)
    return RegularGridInterpolator((y, x), field)(points)


def _cell_centres(a: NDArray, n: int) -> NDArray:
    """n evenly spaced points at the centres of n equal cells spanning a."""
    edges = np.linspace(a.min(), a.max(), n + 1)
    return 0.5 * (edges[1:] + edges[:-1])


def _zonal_rate(u: NDArray, lat: NDArray | float, radius: float) -> NDArray:
    """Zonal velocity (m/s) as an angular rate (° longitude per second) at latitude lat (°)."""
    return np.degrees(u / (radius * np.cos(np.radians(lat))))


def _map_axis_units(projection: str | None) -> Callable[[NDArray], NDArray]:
    """Converts degrees to the data units of a map: radians on matplotlib world-map projections."""
    return np.radians if projection else np.asarray


def _streamplot(
    ax: Axes, x: NDArray, y: NDArray, u: NDArray, v: NDArray, density: float
) -> None:
    """Streamlines of (u, v) on the (y, x) grid, oversampled to a uniform grid so stretched grids keep their detail."""
    xs, ys = (np.linspace(a.min(), a.max(), 2 * a.size) for a in (x, y))
    us, vs = (_interp(x, y, f, xs, ys) for f in (u, v))
    # plain streamplot: the grid is already in the axes' coordinates, and cartopy's would re-interpolate it
    Axes.streamplot(
        ax, xs, ys, us, vs, density=density, color="k", linewidth=0.6, arrowsize=0.8
    )


def _to_pixels(ax: Axes, x: NDArray, y: NDArray) -> NDArray:
    """Map data points (x, y) of any shape to display pixels, shape (..., 2)."""
    return ax.transData.transform(np.stack([x.ravel(), y.ravel()], axis=-1)).reshape(
        *x.shape, 2
    )


def _pixel_speed(
    ax: Axes, x: NDArray, y: NDArray, u: NDArray, v: NDArray, h: float = 1e-6
) -> NDArray:
    """Speed of (u, v) in display pixels per unit time, via the local data-to-pixel Jacobian (works on polar axes)."""
    p0 = _to_pixels(ax, x, y)
    hx, hy = h * np.ptp(ax.get_xlim()), h * np.ptp(ax.get_ylim())
    dx = (_to_pixels(ax, x + hx, y) - p0) / hx
    dy = (_to_pixels(ax, x, y + hy) - p0) / hy
    return np.linalg.norm(dx * u[..., None] + dy * v[..., None], axis=-1)


def arrow_key(
    ax: Axes, length: float, label: str, color: str = "k", key_x: float = 0.86
) -> None:
    """
    Reference arrow with its label at the bottom of the axes.

    Parameters
    ----------
    ax : Axes
        Axes to draw in.
    length : float
        Arrow length (display pixels).
    label : str
        Text drawn to the left of the arrow.
    color : str
        Arrow and label colour.
    key_x : float
        Position of the arrow's tail (axes fraction).
    """
    # curved axes leave the bottom corners empty
    x, y = (key_x, -0.12) if ax.name == "rectilinear" else (key_x, 0.02)
    frac = length / ax.bbox.width
    # the key lives in axes coordinates and must not stretch the data limits
    ax.autoscale(False)

    # plain matplotlib quiver: cartopy's would try to reproject the key
    Axes.quiver(
        ax,
        x,
        y,
        frac,
        0,
        transform=ax.transAxes,
        scale_units="width",
        scale=1,
        pivot="tail",
        clip_on=False,
        **(ARROW_STYLE | dict(color=color)),
    )
    ax.text(
        x - 0.01, y, label, transform=ax.transAxes, ha="right", va="center", color=color
    )


def _draw_arrows(
    ax: Axes,
    xq: NDArray,
    yq: NDArray,
    uq: NDArray,
    vq: NDArray,
    sq: NDArray,
    thin: bool = True,
    spacing: float | None = None,
    ref_speed: float | None = None,
    units: str = "m/s",
    color: str = "k",
    key_x: float = 0.86,
    key: bool = True,
) -> None:
    """
    Arrows at the rows of points (xq, yq) (NaN hidden) along (uq, vq), with length ∝ physical speed sq, plus a key.

    Parameters
    ----------
    thin : bool
        Drop arrows from rows squeezed on screen; False when the rows are already thinned.
    spacing : float or None
        Arrow spacing in data units of isotropic axes (e.g. the globe); None measures it on screen.
    ref_speed : float or None
        Speed drawn one spacing long; None uses a round value near the 95th percentile.
    units, color, key_x : str, str, float
        Key label units, arrow colour and key position, e.g. for wind stress over the flow.
    key : bool
        Draw the arrow key.
    """
    ax.figure.draw_without_rendering()  # settle the layout so the axes' pixel size is final
    pixels = _to_pixels(ax, xq, yq)

    def gaps(axis: int) -> np.ma.MaskedArray:
        """On-screen distances between neighbouring arrows, ignoring hidden ones."""
        return np.ma.masked_invalid(np.linalg.norm(np.diff(pixels, axis=axis), axis=-1))

    if spacing is not None:
        spacing = np.linalg.norm(
            np.diff(ax.transData.transform([(0, 0), (spacing, 0)]), axis=0)
        )

    keep = np.isfinite(xq) & np.isfinite(uq)
    if thin:  # thin rows that are squeezed on screen (high latitudes on a map, inner radii on a ring)
        row_spacing = np.ma.median(gaps(1), axis=1)
        spacing = spacing or min(row_spacing.max(), np.ma.median(gaps(0)))
        stride = np.maximum(
            1, np.round(np.ma.divide(spacing, row_spacing)).filled(1)
        ).astype(int)
        keep &= np.arange(xq.shape[1]) % stride[:, None] == 0
    elif spacing is None:
        spacing = np.ma.median(gaps(0))
    xq, yq, uq, vq, sq = xq[keep], yq[keep], uq[keep], vq[keep], sq[keep]

    ref = ref_speed or reference_speed(sq)
    pixels = _pixel_speed(ax, xq, yq, uq, vq)
    scale = np.divide(
        spacing * sq / ref, pixels, out=np.zeros_like(pixels), where=pixels > 0
    )

    arrow_style = ARROW_STYLE | dict(color=color)
    ax.quiver(
        xq,
        yq,
        uq * scale,
        vq * scale,
        angles="xy",
        scale_units="xy",
        scale=1,
        pivot="mid",
        **arrow_style,
    )

    if key:
        arrow_key(ax, spacing, f"{ref:g} {units}", color, key_x)


def _quiver(
    ax: Axes,
    x: NDArray,
    y: NDArray,
    u: NDArray,
    v: NDArray,
    speed: NDArray,
    n_arrows: tuple[int, int],
    ref_speed: float | None = None,
    shift: bool = False,
    **arrow_kw,
) -> None:
    """Arrows on an even n_arrows = (nx, ny) grid of the axes' data coordinates; shift moves them half a cell in x (one fewer column)."""
    xq, yq = (_cell_centres(a, n) for a, n in zip((x, y), n_arrows))
    if shift:
        xq = 0.5 * (xq[1:] + xq[:-1])
    uq, vq, sq = (_interp(x, y, f, xq, yq) for f in (u, v, speed))
    _draw_arrows(ax, *np.meshgrid(xq, yq), uq, vq, sq, ref_speed=ref_speed, **arrow_kw)


def plot_flow(
    ax: Axes,
    x: NDArray,
    y: NDArray,
    u: NDArray,
    v: NDArray,
    speed: NDArray,
    background: NDArray,
    label: str,
    style: str = "stream",
    cmap: str = "Blues",
    norm: Normalize | None = None,
    extend: str = "neither",
    n_arrows: tuple[int, int] = (36, 16),
    density: float = 1.5,
    cax: Axes | None = None,
    arrows: dict | None = None,
    ref_speed: float | None = None,
    units: str = "m/s",
    colorbar: bool = True,
    arrow_key: bool = True,
) -> None:
    """
    Colour background on the (y, x) grid and overlay the flow (u, v) as streamlines or arrows.

    Parameters
    ----------
    x, y : ndarray
        Grid coordinates, shapes (nx,) and (ny,).
    u, v : ndarray
        Flow in the units of the x and y axes per unit time, so it is drawn along its true path; shape (ny, nx).
    speed : ndarray
        Physical flow speed (m/s) setting the quiver arrow lengths, shape (ny, nx).
    background : ndarray
        Field to colour, shape (ny, nx).
    label : str
        Colour bar label.
    style : str
        'stream' (streamplot) or 'quiver' (arrows on an n_arrows = (nx, ny) grid, length ∝ speed).
    cmap, norm, extend
        Colour map, norm and colour bar extension.
    density : float
        Streamplot line density.
    cax : Axes or None
        Axes for a horizontal colour bar; None puts a vertical one beside ax.
    arrows : dict or None
        _draw_arrows arguments for precomputed quiver rows, e.g. on a lon/lat graticule.
    ref_speed : float or None
        Quiver speed drawn one arrow spacing long; None picks one from the arrows shown.
    units : str
        Units of speed for the arrow key.
    colorbar, arrow_key : bool
        False to leave them out, e.g. in multi-panel figures that share one scale.
    """
    mesh = ax.pcolormesh(x, y, background, cmap=cmap, norm=norm, shading="nearest")
    if cax is None:
        placement = dict(ax=ax, shrink=1 if ax.name == "rectilinear" else 0.7)
    else:
        placement = dict(cax=cax, orientation="horizontal")
    if colorbar:
        ax.figure.colorbar(mesh, label=label, extend=extend, **placement)

    if style == "stream":
        _streamplot(ax, x, y, u, v, density)
    elif style == "quiver":
        if arrows is None:
            _quiver(
                ax, x, y, u, v, speed, n_arrows, ref_speed, units=units, key=arrow_key
            )
        else:
            _draw_arrows(ax, **arrows, ref_speed=ref_speed, units=units, key=arrow_key)
    else:
        raise ValueError(f"style must be 'stream' or 'quiver', not {style!r}")


def _longitude_label(theta: float, _) -> str:
    """Polar tick label: angle (rad) as longitude in (−180°, 180°]."""
    lon = np.degrees(theta) % 360
    lon = lon - 360 if lon > 180.5 else lon
    return "Substellar\n0°" if round(lon) == 0 else f"{lon:.0f}°"


def _latitude_label(theta: float, _) -> str:
    """Polar tick label: angle (rad) as latitude with N/S."""
    lat = round(np.degrees(theta))
    return f"{abs(lat)}°" + ("N" if lat > 0 else "S" if lat < 0 else "")


def _sample_lonlat(
    lon: NDArray, lat: NDArray, f: NDArray, lon_pts: NDArray, lat_pts: NDArray
) -> NDArray:
    """Bilinear, longitude-periodic interpolation of a (lat, lon) field at points (NaN where hidden or outside the data)."""
    lon_wrapped, f_wrapped = pad_periodic_longitude(lon, f)

    out = np.full(np.shape(lon_pts), np.nan)
    ok = np.isfinite(lon_pts) & np.isfinite(lat_pts)
    interpolator = RegularGridInterpolator(
        (lat, lon_wrapped), f_wrapped, bounds_error=False
    )
    out[ok] = interpolator(np.column_stack([lat_pts[ok], lon_pts[ok]]))
    return out


def _project_flow(
    proj, lon_pts: NDArray, lat_pts: NDArray, dlon: NDArray, dlat: NDArray
) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """Projected positions and flow components for lon/lat points and rates (°/s); NaN where hidden or without data."""
    xy = proj.transform_points(ccrs.PlateCarree(), lon_pts, lat_pts)[..., :2]
    ok = np.all(np.isfinite(xy), axis=-1) & np.isfinite(dlon)
    xy[~ok] = np.nan

    ux, uy = np.full(dlon.shape, np.nan), np.full(dlon.shape, np.nan)
    ux[ok], uy[ok] = proj.transform_vectors(
        ccrs.PlateCarree(), lon_pts[ok], lat_pts[ok], dlon[ok], dlat[ok]
    )
    return xy[..., 0], xy[..., 1], ux, uy


def _orthographic_regrid(
    proj,
    lon: NDArray,
    lat: NDArray,
    scalars: tuple[NDArray, ...],
    rates: tuple[NDArray, NDArray],
    n: int = 400,
) -> tuple[NDArray, NDArray, NDArray, NDArray, list[NDArray]]:
    """Lon-lat scalars and rates (°/s) on an even n × n grid of the orthographic projection proj (NaN off the disc), rates as projected flow."""
    x, y = (np.linspace(*limits, n) for limits in (proj.x_limits, proj.y_limits))
    lonlat = ccrs.PlateCarree().transform_points(proj, *np.meshgrid(x, y))
    lon_t, lat_t = lonlat[..., 0], lonlat[..., 1]
    dlon, dlat = (_sample_lonlat(lon, lat, r, lon_t, lat_t) for r in rates)
    _, _, ux, uy = _project_flow(proj, lon_t, lat_t, dlon, dlat)
    return x, y, ux, uy, [_sample_lonlat(lon, lat, f, lon_t, lat_t) for f in scalars]


def _graticule_arrows(
    proj,
    lon: NDArray,
    lat: NDArray,
    rates: tuple[NDArray, NDArray],
    speed: NDArray,
    step: float,
    lon_offset: float = 0,
) -> dict:
    """_draw_arrows arguments for arrows at lon/lat graticule points every step degrees (+ lon_offset), projected by proj."""
    lon_q, lat_q = np.meshgrid(
        np.arange(-180, 180, step), np.arange(-90 + step, 90, step)
    )

    # even spacing on the sphere: keep every n-th arrow along a latitude, n ≈ 1/cos(lat) rounded to a power of 3,
    # so the kept arrows stay on the meridians drawn every 3 steps
    stride = 3 ** np.round(np.log(1 / np.cos(np.radians(lat_q))) / np.log(3))
    lon_q = np.where(
        np.round((lon_q + 180) / step) % stride == 0, lon_q + lon_offset, np.nan
    )

    dlon, dlat, sq = (
        _sample_lonlat(lon, lat, f, lon_q, lat_q) for f in (*rates, speed)
    )
    xq, yq, uq, vq = _project_flow(proj, lon_q, lat_q, dlon, dlat)
    # fixed spacing (arc length of one step) keeps arrows comparable between views
    radius = np.ptp(proj.x_limits) / 2
    return dict(
        xq=xq, yq=yq, uq=uq, vq=vq, sq=sq, thin=False, spacing=radius * np.radians(step)
    )


def _mark_day_night(
    ax: Axes, labels: bool = True, substellar_y: float | None = None
) -> None:
    """
    Draw the terminators (lon = ±90°), optionally label the day and night sides and mark the substellar point.

    substellar_y : y coordinate (latitude, or height on a section) of the substellar marker at lon = 0; None for no marker.
    """
    # globe: lat/lon via transforms, only where visible
    if CartopyAxes is not None and isinstance(ax, CartopyAxes):
        lat = np.linspace(-90, 90, 181)
        for lon in (-90, 90):
            ax.plot(
                np.full_like(lat, lon),
                lat,
                transform=ccrs.Geodetic(),
                **TERMINATOR_STYLE,
            )

        if labels:
            for lon, side in ((0, "Dayside"), (180, "Nightside")):
                xy = ax.projection.transform_point(lon, 50, ccrs.PlateCarree())
                if np.all(np.isfinite(xy)):
                    ax.text(
                        *xy,
                        side,
                        ha="center",
                        va="center",
                        bbox=dict(fc="w", ec="none", alpha=0.7, pad=1.5),
                    )

        if substellar_y is not None:
            xy = ax.projection.transform_point(0, substellar_y, ccrs.PlateCarree())
            if np.all(np.isfinite(xy)):
                ax.plot(*xy, **SUBSTELLAR_STYLE)
        return

    if ax.name == "polar":
        ax.plot([0, 1], [0.5, 0.5], transform=ax.transAxes, **TERMINATOR_STYLE)
        if labels:
            for y, side in ((0.56, "Dayside"), (0.44, "Nightside")):
                ax.text(
                    0.5,
                    y,
                    side,
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=11,
                )
    elif isinstance(ax, GeoAxes):  # world map: data are (lon, lat) in radians
        lat = np.linspace(-np.pi / 2, np.pi / 2, 181)
        for lon in (-np.pi / 2, np.pi / 2):
            ax.plot(np.full_like(lat, lon), lat, **TERMINATOR_STYLE)
        if labels:
            to_axes = ax.transData + ax.transAxes.inverted()
            for lon, side in DAY_NIGHT_LABELS:
                ax.text(
                    to_axes.transform((np.radians(lon), 0))[0],
                    1.02,
                    side,
                    transform=ax.transAxes,
                    ha="center",
                )
    else:
        for lon in (-90, 90):
            ax.axvline(lon, **TERMINATOR_STYLE)
        if labels:
            top = ax.secondary_xaxis("top")
            top.set_xticks(*zip(*DAY_NIGHT_LABELS))
            top.tick_params(length=0)

    if substellar_y is not None:
        ax.plot(0, substellar_y, **SUBSTELLAR_STYLE)


def _colour_field(
    colour: str,
    u: NDArray,
    v: NDArray,
    w: NDArray,
    T: NDArray,
    extra: dict[str, tuple[NDArray, str]] | None = None,
) -> dict:
    """Background field and its plot_flow styling for colour = 'u', 'v', 'w', 'speed', 'T', or a map-only field in extra {name: (field, label)}."""
    fields = {
        "u": (u, "Zonal velocity $u$ (m/s)"),
        "v": (v, "Meridional velocity $v$ (m/s)"),
        "w": (w * SECONDS_PER_DAY, "Vertical velocity $w$ (m/day)"),
        "speed": (np.hypot(u, v), "Horizontal speed (m/s)"),
        "T": (T, "Temperature (C)"),
    }

    fields |= extra or {}
    if colour not in fields:
        raise ValueError(
            f"colour must be one of {list(fields)} or, on maps, {list(MAP_ONLY_COLOURS)}, not {colour!r}"
        )

    field, label = fields[colour]
    style = dict(background=field, label=label, cmap=COLOUR_MAPS[colour])

    # colour ranges come from the whole field, so a partial view (e.g. one side of the globe) keeps the same scale
    if colour == "speed":
        return style | dict(norm=Normalize(0, np.nanmax(field)))
    if colour == "T":
        return style | dict(norm=Normalize(np.nanmin(field), np.nanmax(field)))

    # clip at the 99th percentile so isolated grid-scale spikes (notably in w) don't wash out the scale
    return style | dict(
        norm=CenteredNorm(halfrange=np.nanpercentile(np.abs(field), 99)), extend="both"
    )


def _vertical_velocity(sim: SimulationData, passes: int) -> NDArray:
    """sim.w, optionally Shapiro-filtered in (lat, lon) against the 2Δ checkerboard of the diagnosed w."""
    return (
        shapiro_filter(sim.w, order=W_FILTER_ORDER, passes=passes)
        if passes > 0
        else sim.w
    )


def _axes(
    xlabel: str,
    ylabel: str,
    title: str | None,
    figsize: tuple[float, float] = (10, 5),
    projection=None,
    slot: SubplotSpec | None = None,
) -> Axes:
    """Labelled axes in a new figure, or in the gridspec cell slot of an existing one."""
    if slot is None:
        _, ax = plt.subplots(
            figsize=figsize, layout="constrained", subplot_kw={"projection": projection}
        )
    else:
        ax = slot.get_gridspec().figure.add_subplot(slot, projection=projection)

    ax.set(xlabel=xlabel, ylabel=ylabel)
    if title is not None:
        # curved axes: clear the day/night labels
        ax.set_title(title, pad=6 if projection is None else 24)
    return ax


def _section_axes(
    sim: SimulationData,
    xlabel: str,
    title: str,
    polar: bool,
    theta_formatter: Callable | None = None,
    theta_zero: str = "N",
    theta_direction: int = 1,
    thetalim: tuple[float, float] | None = None,
    figsize: tuple[float, float] = (8, 7),
    slot: SubplotSpec | None = None,
) -> Axes:
    """Axes for a vertical section: flat with depth downwards, or polar with height as radius and a hole as deep as the ocean."""
    if not polar:
        ax = _axes(f"{xlabel} (°)", "Depth (m)", None, slot=slot)
        ax.invert_yaxis()
        return ax

    ax = _axes(xlabel, "", title, figsize=figsize, projection="polar", slot=slot)
    ax.set_theta_zero_location(theta_zero)
    ax.set_theta_direction(theta_direction)
    if thetalim is not None:
        ax.set_thetalim(*np.radians(thetalim))
    ax.xaxis.set_major_formatter(theta_formatter)
    ax.yaxis.set_major_formatter(lambda r, _: f"{abs(r):.0f} m")
    ax.set_rlabel_position(-22.5)

    bottom = 1.5 * sim.z[0] - 0.5 * sim.z[1]  # bottom cell edge
    ax.set_ylim(bottom, 0)
    ax.set_rorigin(2 * bottom)
    return ax


def _section_coords(
    ax: Axes, sim: SimulationData, coord: NDArray, rate: NDArray, w: NDArray
) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """Section (x, y, dx/dt, dy/dt) from a horizontal coordinate and its rate in degrees: radians and height on polar axes, depth on flat ones."""
    if ax.name == "polar":
        return np.radians(coord), sim.z, np.radians(rate), w
    return coord, -sim.z, rate, -w


def equatorial_section(
    sim: SimulationData,
    style: str = "stream",
    polar: bool = False,
    colour: str = "u",
    w_filter_passes: int = 0,
    substellar: bool = True,
    **kwargs,
) -> Axes:
    """
    Longitude-depth section of (u, w) along the latitude row nearest the equator.

    Parameters
    ----------
    sim : SimulationData
        The run.
    style : str
        'stream' or 'quiver', as in plot_flow.
    polar : bool
        Draw the section as a ring seen from the north pole (longitude as angle, height as radius,
        substellar point at the top), with a central hole as wide as the ocean is deep.
    colour : str
        Background field: 'u', 'v', 'w', 'speed' or 'T'.
    w_filter_passes : int
        Shapiro-filter passes applied to w (colour and arrows) for display; 0 for raw.
    substellar : bool
        Mark the substellar point at the surface.
    **kwargs
        Passed to plot_flow.
    """
    i = nearest_index(sim.lat, 0)
    u, v, w = (
        sim.u[:, i, :],
        sim.v[:, i, :],
        _vertical_velocity(sim, w_filter_passes)[:, i, :],
    )
    T = sim.T[:, i, :]

    title = f"Equatorial circulation (lat = {sim.lat[i]:.1f}°)"
    ax = _section_axes(sim, "Longitude", title, polar, theta_formatter=_longitude_label)

    kwargs.setdefault("n_arrows", (48, 5) if polar else (36, 12))
    x, y, dx_dt, dy_dt = _section_coords(
        ax, sim, sim.lon, _zonal_rate(u, sim.lat[i], sim.radius), w
    )
    plot_flow(
        ax,
        x,
        y,
        dx_dt,
        dy_dt,
        np.hypot(u, w),
        style=style,
        **_colour_field(colour, u, v, w, T),
        **kwargs,
    )

    # ylim[1] is the surface on both axes
    _mark_day_night(ax, substellar_y=ax.get_ylim()[1] if substellar else None)
    return ax


def meridional_section(
    sim: SimulationData,
    lon: float = 0,
    style: str = "stream",
    polar: bool = True,
    landscape: bool = False,
    colour: str = "u",
    w_filter_passes: int = 0,
    substellar: bool = True,
    slot: SubplotSpec | None = None,
    **kwargs,
) -> Axes:
    """
    Latitude-depth section of (v, w) along the longitude column nearest lon (°, default substellar).

    Parameters
    ----------
    polar : bool
        Draw the section as a semicircle seen from the side (latitude as angle, north at the top,
        height as radius) with a hole as deep as the ocean; False gives a flat latitude-depth plot.
    landscape : bool
        Lay the semicircle flat side down (equator up, north on the right) instead of upright.
    style, colour, w_filter_passes, substellar
        As in equatorial_section; arrow lengths use the in-plane speed |(v, w)|.
    slot : SubplotSpec or None
        Gridspec cell of an existing figure to draw in; None makes a new figure.
    **kwargs
        Passed to plot_flow; they override the colour styling (e.g. norm to fix the colour range).
    """
    j = nearest_longitude_index(sim.lon, lon)
    u, v, w = (
        sim.u[:, :, j],
        sim.v[:, :, j],
        _vertical_velocity(sim, w_filter_passes)[:, :, j],
    )
    T = sim.T[:, :, j]
    side = "dayside" if abs(sim.lon[j]) < 90 else "nightside"

    if landscape:
        orientation = dict(theta_zero="N", theta_direction=-1, figsize=(7, 6.2))
    else:
        orientation = dict(theta_zero="E", figsize=(6, 7))
    title = f"Meridional circulation (lon = {sim.lon[j]:.1f}°, {side})"
    ax = _section_axes(
        sim,
        "Latitude",
        title,
        polar,
        theta_formatter=_latitude_label,
        thetalim=(-90, 90),
        slot=slot,
        **orientation,
    )

    if polar and landscape:
        # the half disc fills only the middle of the square polar box: keep title and colorbar inside that box
        ax.set_title(ax.get_title(), y=0.84, pad=0)
        ax.set_xlabel("")
        # depth labels share the short flat edge
        ax.yaxis.set_major_locator(MaxNLocator(3))
        kwargs.setdefault("cax", ax.inset_axes([0.2, 0.13, 0.55, 0.03]))

    kwargs.setdefault("n_arrows", (24, 5) if polar else (32, 12))
    x, y, dx_dt, dy_dt = _section_coords(
        ax, sim, sim.lat, np.degrees(v / sim.radius), w
    )
    plot_flow(
        ax,
        x,
        y,
        dx_dt,
        dy_dt,
        np.hypot(v, w),
        style=style,
        **(_colour_field(colour, u, v, w, T) | kwargs),
    )

    # the section passes through the substellar point
    if substellar and abs(sim.lon[j]) < np.diff(sim.lon[:2])[0]:
        ax.plot(0, 0 if polar else -sim.z[-1], **SUBSTELLAR_STYLE)
    return ax


def horizontal_circulation(
    sim: SimulationData,
    level: int = -1,
    style: str = "stream",
    colour: str = "speed",
    w_filter_passes: int = 0,
    projection: str | None = None,
    centre: tuple[float, float] = (0, 0),
    arrow_step: float = 10,
    substellar: bool = True,
    slot: SubplotSpec | None = None,
    wind_stress: str | None = None,
    ref_stress: float | None = None,
    T_ref: float = 0.0,
    layer_depth: float = 50.0,
    **kwargs,
) -> Axes:
    """
    Latitude-longitude map of (u, v) at one depth level.

    Parameters
    ----------
    level : int
        Depth index; −1 is the top cell.
    style, w_filter_passes
        As in equatorial_section.
    colour : str
        As in equatorial_section; also 'q_east', the full-depth eastward heat flux ρ₀ c_p ∫(T − T_ref) u dz
        (any level), or a term of the momentum balance of the top layer_depth (m) in N/m² (any level), as in
        force_balance_maps: 'coriolis_east', 'coriolis_north', 'wind_…', 'advection_…', 'pressure_…'
        (baroclinic + surface slope), 'remainder_…' or 'ageostrophic_…' (−(Coriolis + pressure)).
    projection : str or None
        None for a flat lon-lat map, a matplotlib world-map projection ('mollweide', 'hammer', 'aitoff'),
        or 'orthographic' for the sphere seen from space (needs cartopy, e.g. ocean-venv).
    centre : tuple of float
        (lat, lon) (°) at the centre of the orthographic globe; default the substellar point.
    arrow_step : float
        Globe quiver arrows sit on the lon/lat graticule every arrow_step (°); gridlines every 3 steps.
    substellar : bool
        Mark the substellar point (lon = lat = 0).
    slot : SubplotSpec or None
        Gridspec cell of an existing figure to draw in; None makes a new figure.
    wind_stress : str or None
        'replace' draws the wind stress (N/m², rebuilt from the run's parameters) instead of the flow;
        'overlay' adds it as STRESS_COLOUR arrows over the flow.
    ref_stress : float or None
        Stress (N/m²) drawn one arrow spacing long; None picks one from the arrows shown.
    T_ref : float
        Reference temperature (°C) of 'q_east'.
    layer_depth : float
        Depth (m) of the layer of the force-balance colours.
    **kwargs
        Passed to plot_flow; they override the colour styling (e.g. norm).
    """
    if wind_stress not in (None, "replace", "overlay"):
        raise ValueError(
            f"wind_stress must be None, 'replace' or 'overlay', not {wind_stress!r}"
        )

    u, v, w = (
        sim.u[level],
        sim.v[level],
        _vertical_velocity(sim, w_filter_passes)[level],
    )
    T = sim.T[level]

    if colour == "q_east":
        extra = {
            "q_east": (
                sim.column_eastward_heat_flux(T_ref) / 1e9,
                "Depth-integrated eastward heat flux (GW/m)",
            )
        }
    elif colour in FORCE_COLOURS:
        extra = _force_fields(sim, layer_depth)
    else:
        extra = None
    colour_kw = _colour_field(colour, u, v, w, T, extra)

    speed = np.hypot(u, v)
    dlon_dt, dlat_dt = (
        _zonal_rate(u, sim.lat[:, None], sim.radius),
        np.degrees(v / sim.radius),
    )

    if wind_stress is not None:
        tau_x, tau_y = sim.wind_stress()
        # stress as pseudo-rates (°/s per N/m²): only their direction is used, the arrow length comes from |τ|
        tau = (
            _zonal_rate(tau_x, sim.lat[:, None], sim.radius),
            np.degrees(tau_y / sim.radius),
            np.hypot(tau_x, tau_y),
        )
        if wind_stress == "replace":
            dlon_dt, dlat_dt, speed = tau
            kwargs |= dict(units="N/m²", ref_speed=ref_stress)

    if projection == "orthographic":
        if ccrs is None:
            raise ImportError(
                "projection='orthographic' needs cartopy (installed in ocean-venv)"
            )
        proj = ccrs.Orthographic(
            central_longitude=centre[1], central_latitude=centre[0]
        )
        ax = _axes("", "", None, figsize=(7, 6), projection=proj, slot=slot)
        ax.set_global()

        grid_step = 3 * arrow_step
        ax.gridlines(
            color="0.6",
            linewidth=0.4,
            xlocs=np.arange(-180, 180, grid_step),
            ylocs=np.arange(-90, 91, grid_step),
        )

        kwargs.setdefault(
            "arrows",
            _graticule_arrows(
                proj, sim.lon, sim.lat, (dlon_dt, dlat_dt), speed, arrow_step
            ),
        )
        if wind_stress == "overlay":
            stress_arrows = _graticule_arrows(
                proj, sim.lon, sim.lat, tau[:2], tau[2], arrow_step, arrow_step / 2
            )

        x, y, dx_dt, dy_dt, (colour_kw["background"], speed) = _orthographic_regrid(
            proj, sim.lon, sim.lat, (colour_kw["background"], speed), (dlon_dt, dlat_dt)
        )
    else:
        to_axis = _map_axis_units(projection)
        ax = _axes(
            "Longitude (°)", "Latitude (°)", None, projection=projection, slot=slot
        )
        if projection:
            ax.grid(color="0.6", linewidth=0.4)
        x, y, dx_dt, dy_dt = (to_axis(a) for a in (sim.lon, sim.lat, dlon_dt, dlat_dt))

    plot_flow(ax, x, y, dx_dt, dy_dt, speed, style=style, **(colour_kw | kwargs))

    if wind_stress == "overlay":
        # clear of the curved map's latitude labels
        key_x = 0.25 if ax.name == "rectilinear" else 0.12
        stress_kw = dict(
            ref_speed=ref_stress, units="N/m²", color=STRESS_COLOUR, key_x=key_x
        )
        if projection == "orthographic":
            _draw_arrows(ax, **stress_arrows, **stress_kw)
        else:
            to_axis = _map_axis_units(projection)
            tau_rates = (to_axis(t) for t in tau[:2])
            _quiver(
                ax,
                x,
                y,
                *tau_rates,
                tau[2],
                kwargs.get("n_arrows", (36, 16)),
                shift=True,
                **stress_kw,
            )
    _mark_day_night(ax, labels=False, substellar_y=0 if substellar else None)
    return ax


def _force_fields(
    sim: SimulationData, layer_depth: float
) -> dict[str, tuple[NDArray, str]]:
    """{'coriolis_east': (map in N/m², label), ...} of the layer balance from SimulationData.force_balance, cached on sim per layer_depth."""
    # cached: rotating_globe asks once per frame
    cache = sim.__dict__.setdefault("_force_fields", {})
    if layer_depth not in cache:
        (
            cor_e,
            cor_n,
            thermal_e,
            thermal_n,
            wind_e,
            wind_n,
            adv_e,
            adv_n,
            eta_e,
            eta_n,
        ) = sim.force_balance(layer_depth)

        terms = {
            "east": dict(zip(FORCE_TERMS, (cor_e, wind_e, adv_e, thermal_e + eta_e))),
            "north": dict(zip(FORCE_TERMS, (cor_n, wind_n, adv_n, thermal_n + eta_n))),
        }

        fields = {}
        for component, t in terms.items():
            t["Remainder"] = -sum(t.values())
            # = wind + advection + remainder
            t["Ageostrophic"] = -(t["Coriolis"] + t["Pressure"])
            for term, field in t.items():
                label = f"{term} force, {component}ward, top {layer_depth:g} m (N/m²)"
                fields[f"{term.lower()}_{component}"] = (field, label)
        cache[layer_depth] = fields
    return cache[layer_depth]


def force_balance_maps(
    sim: SimulationData,
    layer_depth: float = 50.0,
    components: tuple[str, ...] = ("east", "north"),
    projection: str | None = None,
    remainder: bool = True,
    max_lat: float | None = None,
    substellar: bool = True,
    figsize: tuple[float, float] | None = None,
) -> Figure:
    """
    Maps of the layer momentum balance from SimulationData.force_balance, as forces per unit area (N/m²).

    One row per component ('east', 'north'), one column per term, on the layer from the surface to
    layer_depth (m). Pressure is the baroclinic (thermal_force) plus the surface-slope (−g∇η) part;
    Remainder is −(sum of the terms): friction at layer_depth, viscosity and time change. Each row
    shares one colour scale, clipped at the 99th percentile of its terms.

    Parameters
    ----------
    projection : str or None
        None for flat lon-lat maps, or a matplotlib world-map projection ('mollweide', 'hammer', 'aitoff').
    remainder : bool
        Include the Remainder column.
    max_lat : float or None
        Blank out latitudes beyond ±max_lat (°), e.g. 70 to hide the wall rows where the balance doesn't close.
    """
    fields = _force_fields(sim, layer_depth)
    names = (*FORCE_TERMS, "Remainder") if remainder else FORCE_TERMS
    blank = np.abs(sim.lat)[:, None] > (np.inf if max_lat is None else max_lat)
    terms = {
        c: {n: np.where(blank, np.nan, fields[f"{n.lower()}_{c}"][0]) for n in names}
        for c in components
    }

    n_cols = len(names)
    fig = plt.figure(
        figsize=figsize or (3.6 * n_cols, 2.4 * len(components) + 0.6),
        layout="constrained",
    )
    grid = fig.add_gridspec(len(components), n_cols)

    to_axis = _map_axis_units(projection)
    x, y = to_axis(sim.lon), to_axis(sim.lat)
    for row, component in enumerate(components):
        row_fields = terms[component]
        norm = CenteredNorm(
            halfrange=np.nanpercentile(np.abs(np.stack(list(row_fields.values()))), 99)
        )
        for col, (name, field) in enumerate(row_fields.items()):
            ax = fig.add_subplot(grid[row, col], projection=projection)
            mesh = ax.pcolormesh(
                x, y, field, cmap=COLOUR_MAPS["force"], norm=norm, shading="nearest"
            )
            ax.set_title(
                f"{name}, {component}ward",
                fontsize=10,
                pad=6 if projection is None else 12,
            )
            if projection:
                ax.grid(color="0.6", linewidth=0.4)
                ax.set_xticklabels([])
                ax.set_yticklabels([])
            else:
                ax.set(xticks=range(-180, 181, 90), yticks=range(-60, 61, 30))
                ax.tick_params(
                    labelbottom=row == len(components) - 1,
                    labelleft=col == 0,
                    labelsize=8,
                )
            _mark_day_night(ax, labels=False, substellar_y=0 if substellar else None)

        label = f"{component.capitalize()}ward force (N/m²)"
        fig.colorbar(
            mesh, ax=fig.axes[-n_cols:], label=label, extend="both", shrink=0.9
        )

    fig.suptitle(f"Momentum balance of the top {layer_depth:g} m")
    return fig


def _budget_layer_label(layer_depth: float | None, used_depth: float) -> str:
    """Title fragment for a momentum budget over the full depth or the top used_depth (m)."""
    return "full depth" if layer_depth is None else f"top {used_depth:.0f} m"


def zonal_momentum_budget_profile(
    sim: SimulationData,
    layer_depth: float | None = None,
    band_width: float = 4.0,
    max_lat: float | None = None,
    slot: SubplotSpec | None = None,
) -> Axes:
    """
    Zonal momentum budget of latitude bands, from SimulationData.zonal_momentum_budget, against latitude.

    Each term is an equivalent zonal stress (N/m², positive eastward) on the full depth or the top
    layer_depth (m). Lateral advection is split into mean circulation, stationary and transient eddies
    (Zeng & Yang 2021, ApJ 909, 141); the three vertical parts are summed. Load several snapshots
    (time=slice(...)) for transient eddies.

    Parameters
    ----------
    band_width : float
        Width of each band (°).
    max_lat : float or None
        Outermost band edge (°); None for the walls.
    slot : SubplotSpec or None
        Gridspec cell of an existing figure to draw in; None makes a new figure.
    """
    edge = max_lat or float(np.floor(sim.wall_latitude()))
    edges = np.arange(-edge, edge + band_width / 2, band_width)
    budget = sim.zonal_momentum_budget(edges, layer_depth)
    budget["vertical"] = (
        budget["vertical_mean"]
        + budget["vertical_stationary"]
        + budget["vertical_transient"]
    )
    centres = 0.5 * (budget["lat_edges"][1:] + budget["lat_edges"][:-1])

    layer = _budget_layer_label(layer_depth, budget["layer_depth"])
    ax = _axes(
        "Zonal force (N/m²)",
        "Latitude (°)",
        f"Zonal momentum budget, {layer}",
        figsize=(6, 7),
        slot=slot,
    )

    ax.axvline(0, color="k", linewidth=0.6)
    for key, (label, colour, line) in MOMENTUM_TERMS.items():
        if np.any(budget[key] != 0):
            ax.plot(budget[key], centres, label=label, color=colour, linestyle=line)
    ax.set_ylim(budget["lat_edges"][0], budget["lat_edges"][-1])
    ax.grid(color="0.85", linewidth=0.5)
    # below the axes
    ax.legend(fontsize=8, ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    return ax


def box_momentum_budget_bars(
    sim: SimulationData,
    boxes: dict[str, tuple[tuple[float, float], tuple[float, float]]] | None = None,
    layer_depth: float | None = None,
    slot: SubplotSpec | None = None,
) -> Axes:
    """
    Zonal momentum budget of lat-lon boxes from SimulationData.box_momentum_budget as horizontal bars, one colour per box.

    Each term is an equivalent zonal stress (N/m², positive eastward) on the full depth or the top layer_depth (m).

    Parameters
    ----------
    boxes : dict or None
        {label: (lon_range, lat_range)} in °; default the dayside and nightside between ±10° latitude.
        A lon_range runs eastward, so the nightside is (90, −90).
    slot : SubplotSpec or None
        Gridspec cell of an existing figure to draw in; None makes a new figure.
    """
    boxes = boxes or {
        "Dayside, 10°S–10°N": ((-90, 90), (-10, 10)),
        "Nightside, 10°S–10°N": ((90, -90), (-10, 10)),
    }
    budgets = {
        label: sim.box_momentum_budget(lons, lats, layer_depth)
        for label, (lons, lats) in boxes.items()
    }

    keys = [k for k in BOX_TERMS if any(b[k] != 0 for b in budgets.values())]

    layer = _budget_layer_label(
        layer_depth, next(iter(budgets.values()))["layer_depth"]
    )
    figsize = (8, 0.45 * len(keys) * max(1, len(boxes) / 2) + 1.5)
    ax = _axes(
        "Zonal force (N/m²)",
        "",
        f"Zonal momentum budget, {layer}",
        figsize=figsize,
        slot=slot,
    )

    height = 0.8 / len(budgets)
    y = np.arange(len(keys))
    for n, (label, budget) in enumerate(budgets.items()):
        ax.barh(
            y - 0.4 + height * (n + 0.5),
            [budget[k] for k in keys],
            height=height,
            label=label,
        )

    ax.set_yticks(y, [BOX_TERMS[k] for k in keys])
    ax.invert_yaxis()
    ax.axvline(0, color="k", linewidth=0.6)
    ax.grid(axis="x", color="0.85", linewidth=0.5)
    ax.legend(fontsize=8)
    return ax


def meridional_mean_temperature(
    sim: SimulationData,
    level: int = -1,
    lat_range: tuple[float, float] = (-90, 90),
    slot: SubplotSpec | None = None,
    **line_kw,
) -> Axes:
    """
    Area-weighted mean temperature over latitudes within lat_range (°) against longitude at one depth level, with the terminators marked.

    Parameters
    ----------
    level : int
        Depth index; −1 is the top cell.
    slot : SubplotSpec or None
        Gridspec cell of an existing figure to draw in; None makes a new figure.
    **line_kw
        Passed to ax.plot (e.g. label, color), so several runs can share an axis.
    """
    in_range = (sim.lat >= lat_range[0]) & (sim.lat <= lat_range[1])
    weight = np.where(in_range, cell_area_weights(sim.lat), 0)[:, None]
    T = sim.T[level]
    valid = np.isfinite(T)
    T_mean = np.sum(np.where(valid, T, 0) * weight, axis=0) / np.sum(
        valid * weight, axis=0
    )

    depth = "Surface" if level == -1 else f"{-sim.z[level]:.0f} m"
    band = (
        "" if tuple(lat_range) == (-90, 90) else f", {lat_range[0]}° to {lat_range[1]}°"
    )

    ax = _axes("Longitude (°)", "Temperature (C)", None, figsize=(8, 4), slot=slot)
    # pad clears the day/night labels
    ax.set_title(f"{depth} temperature averaged over latitude{band}", pad=20)

    ax.plot(sim.lon, T_mean, **({"color": "k"} | line_kw))
    if "label" in line_kw:
        ax.legend()
    ax.set_xlim(-180, 180)
    ax.grid(color="0.85", linewidth=0.5)
    _mark_day_night(ax)
    return ax


def _save_animation(frames: list[Image.Image], path: Path, fps: float) -> None:
    """Write frames to a looping GIF (Pillow) or an H.264 MP4 (imageio-ffmpeg)."""
    if path.suffix == ".gif":
        # GIFs hold 256 colours per frame; max-coverage quantizing keeps small features such as the gold marker
        frames = [f.quantize(256, method=Image.Quantize.MAXCOVERAGE) for f in frames]
        frames[0].save(
            path,
            save_all=True,
            append_images=frames[1:],
            duration=round(1000 / fps),
            loop=0,
        )
        return

    try:
        import imageio_ffmpeg
    except ImportError:
        raise ImportError(
            "MP4 output needs imageio-ffmpeg (pip install imageio-ffmpeg); or save a .gif"
        ) from None

    width, height = (n - n % 2 for n in frames[0].size)  # H.264 needs even dimensions
    writer = imageio_ffmpeg.write_frames(
        str(path), (width, height), fps=fps, macro_block_size=1
    )
    writer.send(None)  # start the ffmpeg process
    for frame in frames:
        writer.send(frame.crop((0, 0, width, height)).tobytes())
    writer.close()


def _globe_frame(
    sim: SimulationData, centre: tuple[float, float], section_kw: dict | None, **kwargs
) -> Axes:
    """Orthographic globe centred on (lat, lon), beside the section along its central meridian if section_kw is given."""
    if section_kw is None:
        return horizontal_circulation(
            sim, projection="orthographic", centre=centre, **kwargs
        )

    fig = plt.figure(figsize=(12, 6), layout="constrained")
    globe_slot, section_slot = fig.add_gridspec(1, 2, width_ratios=(7, 5))
    ax = horizontal_circulation(
        sim, projection="orthographic", centre=centre, slot=globe_slot, **kwargs
    )

    ax.plot(
        np.full(181, centre[1]),
        np.linspace(-90, 90, 181),
        transform=ccrs.Geodetic(),
        **SECTION_LINE_STYLE,
    )
    meridional_section(sim, lon=centre[1], slot=section_slot, **section_kw)
    return ax


def _fixed_section_scales(
    sim: SimulationData, colour: str, w_filter_passes: int
) -> dict:
    """Colour norm and arrow reference speed from the whole ocean, so they don't change as a section moves."""
    w = _vertical_velocity(sim, w_filter_passes)
    return dict(
        norm=_colour_field(colour, sim.u, sim.v, w, sim.T)["norm"],
        ref_speed=reference_speed(np.hypot(sim.v, w)),
    )


def rotating_globe(
    sim: SimulationData,
    path: str | Path,
    lat: float = 20,
    n_frames: int = 72,
    fps: float = 12,
    dpi: float = 100,
    style: str = "quiver",
    section: bool = False,
    section_kw: dict | None = None,
    **kwargs,
) -> Path:
    """
    Animate horizontal_circulation on the orthographic globe turning once eastward, seen from latitude lat (°).

    The colour scale and the arrow reference speed come from the whole level, so they are fixed between frames.

    Parameters
    ----------
    path : str or Path
        Output file, '.gif' (Pillow) or '.mp4' (needs imageio-ffmpeg).
    section : bool
        Also show the full-depth meridional section along the globe's central meridian (marked on the globe).
    section_kw : dict or None
        Passed to meridional_section (colour, style, n_arrows, ...); style and any colour, w_filter_passes
        or substellar given for the globe are used unless overridden here.
    **kwargs
        Passed to horizontal_circulation (level, colour, w_filter_passes, arrow_step, substellar, ref_speed, ...).

    Returns
    -------
    Path
        The output file.
    """
    path = Path(path)
    if path.suffix not in (".gif", ".mp4"):
        raise ValueError(f"path must end in .gif or .mp4, not {path.suffix!r}")

    level = kwargs.get("level", -1)
    kwargs.setdefault(
        "ref_speed", reference_speed(np.hypot(sim.u[level], sim.v[level]))
    )
    if kwargs.get("wind_stress"):
        kwargs.setdefault("ref_stress", reference_speed(np.hypot(*sim.wind_stress())))

    if section:
        shared = {
            k: kwargs[k]
            for k in ("colour", "w_filter_passes", "substellar")
            if k in kwargs
        }
        # a map-only field: the section keeps its default colour
        if shared.get("colour") in MAP_ONLY_COLOURS:
            del shared["colour"]
        section_kw = {"style": style, **shared, **(section_kw or {})}
        scales = _fixed_section_scales(
            sim, section_kw.get("colour", "u"), section_kw.get("w_filter_passes", 0)
        )
        section_kw = scales | section_kw
    else:
        section_kw = None

    frames = []
    # the view moves west, so the surface turns east
    for lon in -np.linspace(0, 360, n_frames, endpoint=False):
        ax = _globe_frame(sim, (lat, lon), section_kw, style=style, **kwargs)
        buffer = io.BytesIO()
        ax.figure.savefig(buffer, format="png", dpi=dpi)
        plt.close(ax.figure)
        frames.append(Image.open(buffer).convert("RGB"))

    _save_animation(frames, path, fps)
    return path


if __name__ == "__main__":
    data = SimulationData("output/constkappa1km_Tday50_P3_wind2bar_kv1e-4.nc")

    horizontal_circulation(data, style="quiver", projection="mollweide", colour="T")
    horizontal_circulation(
        data, style="quiver", projection="mollweide", colour="wind_east"
    )
    force_balance_maps(data)
    plt.show()
