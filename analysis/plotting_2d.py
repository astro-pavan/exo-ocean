"""2D circulation plots: a velocity field drawn as streamlines or quiver arrows over a coloured background."""

import io
from pathlib import Path

from analysis.simulation_reader import SimulationData, shapiro_filter
from analysis.paths import OCEAN_DIR

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import CenteredNorm, Normalize
from matplotlib.projections.geo import GeoAxes
from matplotlib.ticker import MaxNLocator
from scipy.interpolate import RegularGridInterpolator
from PIL import Image

try:  # cartopy (ocean-venv) is only needed for the orthographic globe
    import cartopy.crs as ccrs
    from cartopy.mpl.geoaxes import GeoAxes as CartopyAxes
except ImportError:
    ccrs = CartopyAxes = None

import cmasher as cmr

TERMINATOR_STYLE = dict(color='0.3', linestyle='--', linewidth=0.8)  # day-night boundary at lon = ±90° (substellar at lon = lat = 0)
SUBSTELLAR_STYLE = dict(marker='*', markersize=14, color='gold', mec='k', zorder=5, clip_on=False)
ARROW_STYLE = dict(width=0.0025, headwidth=4, color='k')
STRESS_COLOUR = 'tab:red'  # wind-stress arrows drawn over the ocean flow
SECTION_LINE_STYLE = dict(color='black', linewidth=1.5)
DAY_NIGHT_LABELS = ((-135, 'Nightside'), (-45, 'Dayside'), (0, 'Substellar'), (45, 'Dayside'), (135, 'Nightside'))


def _interp(x, y, field, xi, yi):
    """Bilinearly interpolate a (y, x) field onto the grid (yi, xi)."""
    points = np.stack(np.meshgrid(yi, xi, indexing='ij'), axis=-1)
    return RegularGridInterpolator((y, x), field)(points)


def _cell_centres(a, n):
    """n evenly spaced points at the centres of n equal cells spanning a."""
    edges = np.linspace(a.min(), a.max(), n + 1)
    return 0.5 * (edges[1:] + edges[:-1])


def _zonal_rate(u, lat, radius):
    """Zonal velocity in m/s -> angular rate in degrees longitude per second."""
    return np.degrees(u / (radius * np.cos(np.radians(lat))))


def _streamplot(ax, x, y, u, v, density):
    # streamplot needs a uniform grid; oversample so stretched (e.g. vertical) grids keep their detail
    xs, ys = (np.linspace(a.min(), a.max(), 2 * a.size) for a in (x, y))
    us, vs = (_interp(x, y, f, xs, ys) for f in (u, v))
    # plain streamplot: the grid is already in the axes' coordinates, and cartopy's would re-interpolate it
    Axes.streamplot(ax, xs, ys, us, vs, density=density, color='k', linewidth=0.6, arrowsize=0.8)


def _to_pixels(ax, x, y):
    """Map data points (x, y) of any shape to display pixels, shape (..., 2)."""
    return ax.transData.transform(np.stack([x.ravel(), y.ravel()], axis=-1)).reshape(*x.shape, 2)


def _pixel_speed(ax, x, y, u, v, h=1e-6):
    """Speed of (u, v) in display pixels per unit time, via the local data->pixel Jacobian (works on polar axes)."""
    p0 = _to_pixels(ax, x, y)
    hx, hy = h * np.ptp(ax.get_xlim()), h * np.ptp(ax.get_ylim())
    dx = (_to_pixels(ax, x + hx, y) - p0) / hx
    dy = (_to_pixels(ax, x, y + hy) - p0) / hy
    return np.linalg.norm(dx * u[..., None] + dy * v[..., None], axis=-1)


def _arrow_key(ax, length, label, color='k', key_x=0.86):
    """Reference arrow `length` pixels long with its label, at the bottom of the axes (key_x: axes fraction of its tail)."""
    x, y = (key_x, -0.12) if ax.name == 'rectilinear' else (key_x, 0.02)  # curved axes leave the bottom corners empty
    frac = length / ax.bbox.width
    ax.autoscale(False)  # the key lives in axes coordinates and must not stretch the data limits
    # plain matplotlib quiver: cartopy's would try to reproject the key
    Axes.quiver(ax, x, y, frac, 0, transform=ax.transAxes, scale_units='width', scale=1, pivot='tail',
                clip_on=False, **(ARROW_STYLE | dict(color=color)))
    ax.text(x - 0.01, y, label, transform=ax.transAxes, ha='right', va='center', color=color)


def _round_1sf(x):
    return float(f'{x:.1g}')


def _draw_arrows(ax, xq, yq, uq, vq, sq, thin=True, spacing=None, ref_speed=None, units='m/s', color='k', key_x=0.86, key=True):
    """
    Arrows at the rows of points (xq, yq) (NaN = hidden) along (uq, vq), length ∝ physical speed sq, plus a key.

    thin      : drop arrows from rows squeezed on screen; False when the rows are already thinned.
    spacing   : arrow spacing in data units of isotropic axes (e.g. the globe); None measures it on screen.
    ref_speed : speed (m/s) drawn one spacing long; None uses a round value near the 95th percentile.
    units, color, key_x : key label units, arrow colour and key position, e.g. for wind stress over the flow.
    """
    ax.figure.draw_without_rendering()  # settle the layout so the axes' pixel size is final
    pixels = _to_pixels(ax, xq, yq)

    def gaps(axis):  # on-screen distances between neighbouring arrows, ignoring hidden ones
        return np.ma.masked_invalid(np.linalg.norm(np.diff(pixels, axis=axis), axis=-1))

    if spacing is not None:
        spacing = np.linalg.norm(np.diff(ax.transData.transform([(0, 0), (spacing, 0)]), axis=0))
    keep = np.isfinite(xq) & np.isfinite(uq)
    if thin:  # thin rows that are squeezed on screen (high latitudes on a map, inner radii on a ring)
        row_spacing = np.ma.median(gaps(1), axis=1)
        spacing = spacing or min(row_spacing.max(), np.ma.median(gaps(0)))
        stride = np.maximum(1, np.round(np.ma.divide(spacing, row_spacing)).filled(1)).astype(int)
        keep &= np.arange(xq.shape[1]) % stride[:, None] == 0
    elif spacing is None:
        spacing = np.ma.median(gaps(0))
    xq, yq, uq, vq, sq = xq[keep], yq[keep], uq[keep], vq[keep], sq[keep]

    ref = ref_speed or _round_1sf(np.nanpercentile(sq, 95))
    pixels = _pixel_speed(ax, xq, yq, uq, vq)
    scale = np.divide(spacing * sq / ref, pixels, out=np.zeros_like(pixels), where=pixels > 0)

    ax.quiver(xq, yq, uq * scale, vq * scale, angles='xy', scale_units='xy', scale=1, pivot='mid', **(ARROW_STYLE | dict(color=color)))
    if key:
        _arrow_key(ax, spacing, f'{ref:g} {units}', color, key_x)


def _quiver(ax, x, y, u, v, speed, n_arrows, ref_speed=None, shift=False, **arrow_kw):
    # arrows on an even n_arrows grid of the axes' data coordinates; shift moves them half a cell in x (one fewer column)
    xq, yq = (_cell_centres(a, n) for a, n in zip((x, y), n_arrows))
    if shift:
        xq = 0.5 * (xq[1:] + xq[:-1])
    uq, vq, sq = (_interp(x, y, f, xq, yq) for f in (u, v, speed))
    _draw_arrows(ax, *np.meshgrid(xq, yq), uq, vq, sq, ref_speed=ref_speed, **arrow_kw)


def plot_flow(ax, x, y, u, v, speed, background, label, style='stream', cmap='Blues', norm=None, extend='neither',
              n_arrows=(36, 16), density=1.5, cax=None, arrows=None, ref_speed=None, units='m/s', colorbar=True, arrow_key=True):
    """
    Colour `background` on the (y, x) grid and overlay the flow (u, v) as streamlines or arrows.

    u, v must be in the units of the x and y axes per unit time, so the flow is drawn along its true path.
    speed    : physical flow speed (m/s) setting the quiver arrow lengths.
    style    : 'stream' (streamplot) or 'quiver' (arrows on an n_arrows = (nx, ny) grid, length ∝ speed).
    density  : streamplot line density.
    cax      : axes to draw a horizontal colorbar in; None puts a vertical one beside ax.
    arrows   : _draw_arrows arguments for precomputed quiver rows, e.g. on a lon/lat graticule.
    ref_speed: quiver speed (m/s) drawn one arrow spacing long; None picks one from the arrows shown.
    units    : units of speed for the arrow key.
    colorbar, arrow_key : False to leave them out, e.g. in multi-panel figures that share one scale.
    """
    mesh = ax.pcolormesh(x, y, background, cmap=cmap, norm=norm, shading='nearest')
    placement = dict(ax=ax, shrink=1 if ax.name == 'rectilinear' else 0.7) if cax is None else \
        dict(cax=cax, orientation='horizontal')
    if colorbar:
        ax.figure.colorbar(mesh, label=label, extend=extend, **placement)
    if style == 'stream':
        _streamplot(ax, x, y, u, v, density)
    elif style == 'quiver':
        if arrows is None:
            _quiver(ax, x, y, u, v, speed, n_arrows, ref_speed, units=units, key=arrow_key)
        else:
            _draw_arrows(ax, **arrows, ref_speed=ref_speed, units=units, key=arrow_key)
    else:
        raise ValueError(f"style must be 'stream' or 'quiver', not {style!r}")


def _longitude_label(theta, _):
    """Polar tick label: angle in radians -> longitude in (-180°, 180°]."""
    lon = np.degrees(theta) % 360
    lon = lon - 360 if lon > 180.5 else lon
    return 'Substellar\n0°' if round(lon) == 0 else f'{lon:.0f}°'


def _latitude_label(theta, _):
    """Polar tick label: angle in radians -> latitude with N/S."""
    lat = round(np.degrees(theta))
    return f'{abs(lat)}°' + ('N' if lat > 0 else 'S' if lat < 0 else '')


def _sample_lonlat(lon, lat, f, lon_pts, lat_pts):
    """Bilinear, longitude-periodic interpolation of a (lat, lon) field at points (NaN where hidden or outside the data)."""
    lon_wrapped = np.concatenate([lon[-1:] - 360, lon, lon[:1] + 360])
    f_wrapped = np.concatenate([f[:, -1:], f, f[:, :1]], axis=1)
    out = np.full(np.shape(lon_pts), np.nan)
    ok = np.isfinite(lon_pts) & np.isfinite(lat_pts)
    out[ok] = RegularGridInterpolator((lat, lon_wrapped), f_wrapped, bounds_error=False)(
        np.column_stack([lat_pts[ok], lon_pts[ok]]))
    return out


def _project_flow(proj, lon_pts, lat_pts, dlon, dlat):
    """Projected positions and flow components for lon/lat points and rates (°/s); NaN where hidden or without data."""
    xy = proj.transform_points(ccrs.PlateCarree(), lon_pts, lat_pts)[..., :2]
    ok = np.all(np.isfinite(xy), axis=-1) & np.isfinite(dlon)
    xy[~ok] = np.nan
    ux, uy = np.full(dlon.shape, np.nan), np.full(dlon.shape, np.nan)
    ux[ok], uy[ok] = proj.transform_vectors(ccrs.PlateCarree(), lon_pts[ok], lat_pts[ok], dlon[ok], dlat[ok])
    return xy[..., 0], xy[..., 1], ux, uy


def _orthographic_regrid(proj, lon, lat, scalars, rates, n=400):
    """
    Sample lon-lat fields on an even n×n grid of the orthographic projection `proj` (NaN off the visible disc).

    rates (dlon/dt, dlat/dt) in °/s become flow components along the projected x, y axes.
    """
    x, y = (np.linspace(*limits, n) for limits in (proj.x_limits, proj.y_limits))
    lonlat = ccrs.PlateCarree().transform_points(proj, *np.meshgrid(x, y))
    lon_t, lat_t = lonlat[..., 0], lonlat[..., 1]
    dlon, dlat = (_sample_lonlat(lon, lat, r, lon_t, lat_t) for r in rates)
    _, _, ux, uy = _project_flow(proj, lon_t, lat_t, dlon, dlat)
    return x, y, ux, uy, [_sample_lonlat(lon, lat, f, lon_t, lat_t) for f in scalars]


def _graticule_arrows(proj, lon, lat, rates, speed, step, lon_offset=0):
    """_draw_arrows arguments for arrows at lon/lat graticule points every `step` degrees (+ lon_offset), projected by `proj`."""
    lon_q, lat_q = np.meshgrid(np.arange(-180, 180, step), np.arange(-90 + step, 90, step))
    # even spacing on the sphere: keep every n-th arrow along a latitude, n ≈ 1/cos(lat) rounded to a power of 3
    # so the kept arrows stay on the meridians drawn every 3 steps
    stride = 3 ** np.round(np.log(1 / np.cos(np.radians(lat_q))) / np.log(3))
    lon_q = np.where(np.round((lon_q + 180) / step) % stride == 0, lon_q + lon_offset, np.nan)
    dlon, dlat, sq = (_sample_lonlat(lon, lat, f, lon_q, lat_q) for f in (*rates, speed))
    xq, yq, uq, vq = _project_flow(proj, lon_q, lat_q, dlon, dlat)
    radius = np.ptp(proj.x_limits) / 2  # fixed spacing (arc length of one step) keeps arrows comparable between views
    return dict(xq=xq, yq=yq, uq=uq, vq=vq, sq=sq, thin=False, spacing=radius * np.radians(step))


def _mark_day_night(ax, labels=True, substellar_y=None):
    """
    Draw the terminators (lon = ±90°), optionally label the day/night sides and mark the substellar longitude.

    substellar_y : y coordinate (latitude, or height on a section) of the substellar marker at lon = 0; None = no marker.
    """
    if CartopyAxes is not None and isinstance(ax, CartopyAxes):  # globe: lat/lon via transforms, only where visible
        lat = np.linspace(-90, 90, 181)
        for lon in (-90, 90):
            ax.plot(np.full_like(lat, lon), lat, transform=ccrs.Geodetic(), **TERMINATOR_STYLE)
        if labels:
            for lon, side in ((0, 'Dayside'), (180, 'Nightside')):
                xy = ax.projection.transform_point(lon, 50, ccrs.PlateCarree())
                if np.all(np.isfinite(xy)):
                    ax.text(*xy, side, ha='center', va='center', bbox=dict(fc='w', ec='none', alpha=0.7, pad=1.5))
        if substellar_y is not None:
            xy = ax.projection.transform_point(0, substellar_y, ccrs.PlateCarree())
            if np.all(np.isfinite(xy)):
                ax.plot(*xy, **SUBSTELLAR_STYLE)
        return

    if ax.name == 'polar':
        ax.plot([0, 1], [0.5, 0.5], transform=ax.transAxes, **TERMINATOR_STYLE)
        if labels:
            for y, side in ((0.56, 'Dayside'), (0.44, 'Nightside')):
                ax.text(0.5, y, side, transform=ax.transAxes, ha='center', va='center', fontsize=11)
    elif isinstance(ax, GeoAxes):  # world map: data are (lon, lat) in radians
        lat = np.linspace(-np.pi / 2, np.pi / 2, 181)
        for lon in (-np.pi / 2, np.pi / 2):
            ax.plot(np.full_like(lat, lon), lat, **TERMINATOR_STYLE)
        if labels:
            to_axes = ax.transData + ax.transAxes.inverted()
            for lon, side in DAY_NIGHT_LABELS:
                ax.text(to_axes.transform((np.radians(lon), 0))[0], 1.02, side, transform=ax.transAxes, ha='center')
    else:
        for lon in (-90, 90):
            ax.axvline(lon, **TERMINATOR_STYLE)
        if labels:
            top = ax.secondary_xaxis('top')
            top.set_xticks(*zip(*DAY_NIGHT_LABELS))
            top.tick_params(length=0)
    if substellar_y is not None:
        ax.plot(0, substellar_y, **SUBSTELLAR_STYLE)


FORCE_TERMS = ('Coriolis', 'Wind', 'Advection', 'Pressure')    # layer momentum balance terms, plus 'Remainder'
# e.g. 'coriolis_east'; 'ageostrophic' is −(Coriolis + pressure), the force the other terms leave once geostrophy is taken out
FORCE_COLOURS = tuple(f'{term.lower()}_{c}' for term in (*FORCE_TERMS, 'Remainder', 'Ageostrophic') for c in ('east', 'north'))
MAP_ONLY_COLOURS = ('q_east', *FORCE_COLOURS)    # horizontal_circulation only: they have no section counterpart
COLOUR_MAPS = {'u': 'PiYG', 'v': 'RdBu_r', 'w': 'RdBu_r', 'speed': 'Blues', 'T': 'RdBu_r', 'q_east': 'PiYG', 'force': 'RdBu_r'} | \
              {name: 'RdBu_r' for name in FORCE_COLOURS}    # background colour map per quantity


def _colour_field(colour, u, v, w, T, extra=None):
    """Background field and its plot_flow styling for colour = 'u', 'v', 'w', 'speed', 'T', or a map-only field in extra {name: (field, label)}."""
    fields = {
        'u': (u, 'Zonal velocity $u$ (m/s)'),
        'v': (v, 'Meridional velocity $v$ (m/s)'),
        'w': (w * 86400, 'Vertical velocity $w$ (m/day)'),
        'speed': (np.hypot(u, v), 'Horizontal speed (m/s)'),
        'T': (T, 'Temperature (C)')
    }
    fields |= extra or {}
    if colour not in fields:
        raise ValueError(f"colour must be one of {list(fields)} or, on maps, {list(MAP_ONLY_COLOURS)}, not {colour!r}")
    field, label = fields[colour]
    style = dict(background=field, label=label, cmap=COLOUR_MAPS[colour])
    # colour ranges come from the whole field, so a partial view (e.g. one side of the globe) keeps the same scale
    if colour == 'speed':
        return style | dict(norm=Normalize(0, np.nanmax(field)))
    if colour == 'T':
        return style | dict(norm=Normalize(np.nanmin(field), np.nanmax(field)))
    # clip at the 99th percentile so isolated grid-scale spikes (notably in w) don't wash out the scale
    return style | dict(norm=CenteredNorm(halfrange=np.nanpercentile(np.abs(field), 99)), extend='both')


def _vertical_velocity(sim, passes):
    """sim.w, optionally Shapiro-filtered in (lat, lon) to remove the 2Δ checkerboard of the diagnosed w."""
    return shapiro_filter(sim.w, order=2, passes=passes) if passes > 0 else sim.w


def _axes(xlabel, ylabel, title, figsize=(10, 5), projection=None, slot=None):
    """Labelled axes in a new figure, or in the gridspec cell `slot` of an existing one."""
    if slot is None:
        _, ax = plt.subplots(figsize=figsize, layout='constrained', subplot_kw={'projection': projection})
    else:
        ax = slot.get_gridspec().figure.add_subplot(slot, projection=projection)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    if title is not None:
        ax.set_title(title, pad=6 if projection is None else 24)  # curved axes: clear the day/night labels
    return ax


def _section_axes(sim, xlabel, title, polar, theta_formatter=None, theta_zero='N', theta_direction=1, thetalim=None,
                  figsize=(8, 7), slot=None):
    """Axes for a vertical section: flat with depth downwards, or polar with height as radius and a hole as deep as the ocean."""
    if not polar:
        ax = _axes(f'{xlabel} (°)', 'Depth (m)', None, slot=slot)
        ax.invert_yaxis()
        return ax
    ax = _axes(xlabel, '', title, figsize=figsize, projection='polar', slot=slot)
    ax.set_theta_zero_location(theta_zero)
    ax.set_theta_direction(theta_direction)
    if thetalim is not None:
        ax.set_thetalim(*np.radians(thetalim))
    ax.xaxis.set_major_formatter(theta_formatter)
    ax.yaxis.set_major_formatter(lambda r, _: f'{abs(r):.0f} m')
    ax.set_rlabel_position(-22.5)
    bottom = 1.5 * sim.z[0] - 0.5 * sim.z[1]  # bottom cell edge
    ax.set_ylim(bottom, 0)
    ax.set_rorigin(2 * bottom)
    return ax


def _section_coords(ax, sim, coord, rate, w):
    """Section (x, y, dx/dt, dy/dt) for a horizontal coordinate and its rate in degrees: radians and height on polar axes, depth on flat ones."""
    if ax.name == 'polar':
        return np.radians(coord), sim.z, np.radians(rate), w
    return coord, -sim.z, rate, -w


def equatorial_section(sim: SimulationData, style='stream', polar=False, colour='u', w_filter_passes=0, substellar=True,
                       **kwargs):
    """
    Longitude-depth section of (u, w) along the latitude row nearest the equator.

    colour : background field, 'u', 'v', 'w', 'speed' or 'T'.
    w_filter_passes : Shapiro-filter passes applied to w (colour and arrows) for display; 0 = raw.
    polar  : draw the section as a ring viewed from the north pole (longitude as angle, height as
             radius, substellar point at the top), with a central hole as wide as the ocean is deep.
    substellar : mark the substellar point at the surface.
    """
    i = np.argmin(np.abs(sim.lat))
    u, v, w = sim.u[:, i, :], sim.v[:, i, :], _vertical_velocity(sim, w_filter_passes)[:, i, :]
    T = sim.T[:, i, :]

    ax = _section_axes(sim, 'Longitude', f'Equatorial circulation (lat = {sim.lat[i]:.1f}°)', polar,
                       theta_formatter=_longitude_label)
    kwargs.setdefault('n_arrows', (48, 5) if polar else (36, 12))
    x, y, dx_dt, dy_dt = _section_coords(ax, sim, sim.lon, _zonal_rate(u, sim.lat[i], sim.radius), w)
    plot_flow(ax, x, y, dx_dt, dy_dt, np.hypot(u, w), style=style, **_colour_field(colour, u, v, w, T), **kwargs)
    _mark_day_night(ax, substellar_y=ax.get_ylim()[1] if substellar else None)  # ylim[1] is the surface on both axes
    return ax


def meridional_section(sim: SimulationData, lon=0, style='stream', polar=True, landscape=False, colour='u',
                       w_filter_passes=0, substellar=True, slot=None, **kwargs):
    """
    Latitude-depth section of (v, w) along the longitude column nearest `lon` (default: substellar).

    polar : draw the section as a semicircle seen from the side (latitude as angle, north at the top,
            height as radius) with a hole as deep as the ocean; False gives a flat latitude-depth plot.
    landscape : lay the semicircle flat-side down (equator up, north on the right) instead of upright.
    colour, w_filter_passes, substellar as in equatorial_section; arrow lengths use the in-plane speed |(v, w)|.
    slot : gridspec cell of an existing figure to draw in; None makes a new figure.
    kwargs : passed to plot_flow, and override the colour styling (e.g. norm to fix the colour range).
    """
    j = np.argmin(np.abs((sim.lon - lon + 180) % 360 - 180))
    u, v, w = sim.u[:, :, j], sim.v[:, :, j], _vertical_velocity(sim, w_filter_passes)[:, :, j]
    T = sim.T[:, :, j]
    side = 'dayside' if abs(sim.lon[j]) < 90 else 'nightside'

    orientation = dict(theta_zero='N', theta_direction=-1, figsize=(7, 6.2)) if landscape else \
        dict(theta_zero='E', figsize=(6, 7))
    ax = _section_axes(sim, 'Latitude', f'Meridional circulation (lon = {sim.lon[j]:.1f}°, {side})', polar,
                       theta_formatter=_latitude_label, thetalim=(-90, 90), slot=slot, **orientation)
    if polar and landscape:
        # the half disc fills only the middle of the square polar box: keep title and colorbar inside that box
        ax.set_title(ax.get_title(), y=0.84, pad=0)
        ax.set_xlabel('')
        ax.yaxis.set_major_locator(MaxNLocator(3))  # depth labels share the short flat edge
        kwargs.setdefault('cax', ax.inset_axes([0.2, 0.13, 0.55, 0.03]))
    kwargs.setdefault('n_arrows', (24, 5) if polar else (32, 12))
    x, y, dx_dt, dy_dt = _section_coords(ax, sim, sim.lat, np.degrees(v / sim.radius), w)
    plot_flow(ax, x, y, dx_dt, dy_dt, np.hypot(v, w), style=style, **(_colour_field(colour, u, v, w, T) | kwargs))
    if substellar and abs(sim.lon[j]) < np.diff(sim.lon[:2])[0]:  # section passes through the substellar point
        ax.plot(0, 0 if polar else -sim.z[-1], **SUBSTELLAR_STYLE)
    return ax


def horizontal_circulation(sim: SimulationData, level=-1, style='stream', colour='speed', w_filter_passes=0,
                           projection=None, centre=(0, 0), arrow_step=10, substellar=True, slot=None, wind_stress=None,
                           ref_stress=None, T_ref=0.0, layer_depth=50.0, **kwargs):
    """
    Latitude-longitude map of (u, v) at one depth level; colour and w_filter_passes as in equatorial_section.

    projection : None for a flat lon-lat map, a matplotlib world-map projection ('mollweide', 'hammer', 'aitoff'),
                 or 'orthographic' for the sphere seen from space (needs cartopy, e.g. ocean-venv).
    centre     : (lat, lon) at the centre of the orthographic globe; default is the substellar point.
    arrow_step : globe quiver arrows sit on the lon/lat graticule every arrow_step degrees (gridlines every 3 steps).
    substellar : mark the substellar point (lon = lat = 0).
    slot       : gridspec cell of an existing figure to draw in; None makes a new figure.
    wind_stress: None; 'replace' to draw the wind stress (N/m², rebuilt from the run's parameters) instead of the flow;
                 'overlay' to add it as STRESS_COLOUR arrows over the flow.
    ref_stress : stress (N/m²) drawn one arrow spacing long; None picks one from the arrows shown.
    colour     : also 'q_east', the full-depth eastward heat flux ρ₀ c_p ∫(T − T_ref) u dz (any level), with T_ref in °C; or a term of
                 the momentum balance of the top layer_depth m in N/m² (any level), as in force_balance_maps: 'coriolis_east',
                 'coriolis_north', 'wind_…', 'advection_…', 'pressure_…' (baroclinic + surface slope), 'remainder_…' or
                 'ageostrophic_…' (−(Coriolis + pressure): what is left once the geostrophic balance is taken out).
    """
    if wind_stress not in (None, 'replace', 'overlay'):
        raise ValueError(f"wind_stress must be None, 'replace' or 'overlay', not {wind_stress!r}")
    u, v, w = sim.u[level], sim.v[level], _vertical_velocity(sim, w_filter_passes)[level]
    T = sim.T[level]
    extra = {'q_east': (sim.column_eastward_heat_flux(T_ref) / 1e9, 'Depth-integrated eastward heat flux (GW/m)')} if colour == 'q_east' else \
            _force_fields(sim, layer_depth) if colour in FORCE_COLOURS else None
    colour_kw = _colour_field(colour, u, v, w, T, extra)
    speed = np.hypot(u, v)
    dlon_dt, dlat_dt = _zonal_rate(u, sim.lat[:, np.newaxis], sim.radius), np.degrees(v / sim.radius)
    if wind_stress is not None:
        tau_x, tau_y = sim.wind_stress()
        # stress as pseudo-rates (°/s per N/m²): only their direction is used, the arrow length comes from |τ|
        tau = (_zonal_rate(tau_x, sim.lat[:, np.newaxis], sim.radius), np.degrees(tau_y / sim.radius), np.hypot(tau_x, tau_y))
        if wind_stress == 'replace':
            dlon_dt, dlat_dt, speed = tau
            kwargs |= dict(units='N/m²', ref_speed=ref_stress)

    if projection == 'orthographic':
        if ccrs is None:
            raise ImportError("projection='orthographic' needs cartopy (installed in ocean-venv)")
        proj = ccrs.Orthographic(central_longitude=centre[1], central_latitude=centre[0])
        ax = _axes('', '', None, figsize=(7, 6), projection=proj, slot=slot)
        ax.set_global()
        grid_step = 3 * arrow_step
        ax.gridlines(color='0.6', linewidth=0.4, xlocs=np.arange(-180, 180, grid_step),
                     ylocs=np.arange(-90, 91, grid_step))
        kwargs.setdefault('arrows', _graticule_arrows(proj, sim.lon, sim.lat, (dlon_dt, dlat_dt), speed, arrow_step))
        if wind_stress == 'overlay':
            stress_arrows = _graticule_arrows(proj, sim.lon, sim.lat, tau[:2], tau[2], arrow_step, lon_offset=arrow_step / 2)
        x, y, dx_dt, dy_dt, (colour_kw['background'], speed) = _orthographic_regrid(
            proj, sim.lon, sim.lat, (colour_kw['background'], speed), (dlon_dt, dlat_dt))
    else:
        to_axis = np.radians if projection else np.asarray  # world-map projections take (lon, lat) in radians
        ax = _axes('Longitude (°)', 'Latitude (°)', None, projection=projection, slot=slot)
        if projection:
            ax.grid(color='0.6', linewidth=0.4)
        x, y, dx_dt, dy_dt = (to_axis(a) for a in (sim.lon, sim.lat, dlon_dt, dlat_dt))

    plot_flow(ax, x, y, dx_dt, dy_dt, speed, style=style, **(colour_kw | kwargs))    # kwargs (e.g. norm) override the colour styling
    if wind_stress == 'overlay':
        stress_kw = dict(ref_speed=ref_stress, units='N/m²', color=STRESS_COLOUR,
                         key_x=0.25 if ax.name == 'rectilinear' else 0.12)  # clear of the curved map's latitude labels
        if projection == 'orthographic':
            _draw_arrows(ax, **stress_arrows, **stress_kw)
        else:
            to_axis = np.radians if projection else np.asarray
            _quiver(ax, x, y, *(to_axis(t) for t in tau[:2]), tau[2], kwargs.get('n_arrows', (36, 16)), shift=True, **stress_kw)
    _mark_day_night(ax, labels=False, substellar_y=0 if substellar else None)
    return ax




def _force_fields(sim, layer_depth):
    """{'coriolis_east': (N/m² map, label), ...} of the layer balance from SimulationData.force_balance, cached on sim per layer_depth."""
    cache = sim.__dict__.setdefault('_force_fields', {})    # rotating_globe asks once per frame
    if layer_depth not in cache:
        cor_e, cor_n, thermal_e, thermal_n, wind_e, wind_n, adv_e, adv_n, eta_e, eta_n = sim.force_balance(layer_depth)
        terms = {'east': dict(zip(FORCE_TERMS, (cor_e, wind_e, adv_e, thermal_e + eta_e))),
                 'north': dict(zip(FORCE_TERMS, (cor_n, wind_n, adv_n, thermal_n + eta_n)))}
        fields = {}
        for component, t in terms.items():
            t['Remainder'] = -sum(t.values())
            t['Ageostrophic'] = -(t['Coriolis'] + t['Pressure'])    # = wind + advection + remainder
            for term, field in t.items():
                fields[f'{term.lower()}_{component}'] = (field, f'{term} force, {component}ward, top {layer_depth:g} m (N/m²)')
        cache[layer_depth] = fields
    return cache[layer_depth]


def force_balance_maps(sim: SimulationData, layer_depth=50.0, components=('east', 'north'), projection=None, remainder=True,
                       max_lat=None, substellar=True, figsize=None):
    """
    Maps of the layer momentum balance from SimulationData.force_balance, as forces per unit area (N/m²) on the layer from the
    surface to layer_depth (m): one row per component ('east', 'north'), one column per term. Pressure is the baroclinic
    (thermal_force) plus the surface-slope (−g∇η) part; Remainder is −(sum of the terms): friction at layer_depth, viscosity
    and time change. Each row shares one colour scale, clipped at the 99th percentile of its terms.

    projection : None for flat lon-lat maps, or a matplotlib world-map projection ('mollweide', 'hammer', 'aitoff').
    max_lat    : blank out latitudes beyond ±max_lat (°), e.g. 70 to hide the wall rows where the balance doesn't close.
    """
    fields = _force_fields(sim, layer_depth)
    names = (*FORCE_TERMS, 'Remainder') if remainder else FORCE_TERMS
    blank = np.abs(sim.lat)[:, None] > (np.inf if max_lat is None else max_lat)
    terms = {c: {n: np.where(blank, np.nan, fields[f'{n.lower()}_{c}'][0]) for n in names} for c in components}

    n_cols = len(FORCE_TERMS) + remainder
    fig = plt.figure(figsize=figsize or (3.6 * n_cols, 2.4 * len(components) + 0.6), layout='constrained')
    grid = fig.add_gridspec(len(components), n_cols)
    to_axis = np.radians if projection else np.asarray    # world-map projections take (lon, lat) in radians
    x, y = to_axis(sim.lon), to_axis(sim.lat)
    for row, component in enumerate(components):
        fields = terms[component]
        norm = CenteredNorm(halfrange=np.nanpercentile(np.abs(np.stack(list(fields.values()))), 99))
        for col, (name, field) in enumerate(fields.items()):
            ax = fig.add_subplot(grid[row, col], projection=projection)
            mesh = ax.pcolormesh(x, y, field, cmap=COLOUR_MAPS['force'], norm=norm, shading='nearest')
            ax.set_title(f'{name}, {component}ward', fontsize=10, pad=6 if projection is None else 12)
            if projection:
                ax.grid(color='0.6', linewidth=0.4)
                ax.set_xticklabels([])
                ax.set_yticklabels([])
            else:
                ax.set(xticks=range(-180, 181, 90), yticks=range(-60, 61, 30))
                ax.tick_params(labelbottom=row == len(components) - 1, labelleft=col == 0, labelsize=8)
            _mark_day_night(ax, labels=False, substellar_y=0 if substellar else None)
        fig.colorbar(mesh, ax=fig.axes[-n_cols:], label=f'{component.capitalize()}ward force (N/m²)', extend='both', shrink=0.9)
    fig.suptitle(f'Momentum balance of the top {layer_depth:g} m')
    return fig


MOMENTUM_TERMS = {'wind': ('Wind stress', 'tab:blue', '-'), 'bottom_drag': ('Bottom drag', 'tab:brown', '-'), 'coriolis': ('Coriolis', 'tab:purple', '-'),
                  'lateral_mean': ('Mean circulation', 'tab:green', '-'), 'lateral_stationary': ('Stationary eddies', 'tab:red', '-'),
                  'lateral_transient': ('Transient eddies', 'tab:orange', '-'), 'vertical': ('Vertical transport at base', 'tab:cyan', '--'),
                  'remainder': ('Remainder', '0.4', ':')}    # labels and styles of zonal_momentum_budget_profile


def zonal_momentum_budget_profile(sim: SimulationData, layer_depth=None, band_width=4.0, max_lat=None, slot=None):
    """
    Zonal momentum budget of latitude bands band_width (°) wide, from SimulationData.zonal_momentum_budget, against latitude:
    each term as an equivalent zonal stress (N/m², positive eastward) on the full depth or the top layer_depth m. Lateral advection is
    split into mean circulation, stationary and transient eddies (Zeng & Yang 2021, ApJ 909, 141); the three vertical parts are summed.
    Load several snapshots (time=slice(...)) for transient eddies.
    """
    edge = max_lat or float(np.floor(np.max(np.abs(sim.lat)) + abs(sim.lat[1] - sim.lat[0]) / 2))
    edges = np.arange(-edge, edge + band_width / 2, band_width)
    budget = sim.zonal_momentum_budget(edges, layer_depth)
    budget['vertical'] = budget['vertical_mean'] + budget['vertical_stationary'] + budget['vertical_transient']
    centres = 0.5 * (budget['lat_edges'][1:] + budget['lat_edges'][:-1])
    layer = 'full depth' if layer_depth is None else f'top {budget["layer_depth"]:.0f} m'
    ax = _axes('Zonal force (N/m²)', 'Latitude (°)', f'Zonal momentum budget, {layer}', figsize=(6, 7), slot=slot)
    ax.axvline(0, color='k', linewidth=0.6)
    for key, (label, colour, line) in MOMENTUM_TERMS.items():
        if np.any(budget[key] != 0):
            ax.plot(budget[key], centres, label=label, color=colour, linestyle=line)
    ax.set_ylim(budget['lat_edges'][0], budget['lat_edges'][-1])
    ax.grid(color='0.85', linewidth=0.5)
    ax.legend(fontsize=8, ncols=2, loc='upper center', bbox_to_anchor=(0.5, -0.1))    # below the axes, clear of the profiles
    return ax


BOX_TERMS = {'wind': 'Wind stress', 'bottom_drag': 'Bottom drag', 'coriolis': 'Coriolis', 'pressure_slope': 'Pressure: surface slope',
             'pressure_baroclinic': 'Pressure: baroclinic', 'advection_west': 'Advection in: west face', 'advection_east': 'Advection in: east face',
             'advection_south': 'Advection in: south face', 'advection_north': 'Advection in: north face', 'advection_base': 'Advection in: base',
             'remainder': 'Remainder'}    # bars of box_momentum_budget_bars, top to bottom


def box_momentum_budget_bars(sim: SimulationData, boxes=None, layer_depth=None, slot=None):
    """
    Zonal momentum budget of lat-lon boxes from SimulationData.box_momentum_budget as horizontal bars, one colour per box: each term an
    equivalent zonal stress (N/m², positive eastward) on the full depth or the top layer_depth m.
    boxes : {label: (lon_range, lat_range)}; default the dayside and nightside between ±10° latitude. A lon_range runs eastward, so the
            nightside is (90, -90).
    """
    boxes = boxes or {'Dayside, 10°S–10°N': ((-90, 90), (-10, 10)), 'Nightside, 10°S–10°N': ((90, -90), (-10, 10))}
    budgets = {label: sim.box_momentum_budget(lon_range, lat_range, layer_depth) for label, (lon_range, lat_range) in boxes.items()}
    keys = [k for k in BOX_TERMS if any(b[k] != 0 for b in budgets.values())]
    layer = 'full depth' if layer_depth is None else f'top {next(iter(budgets.values()))["layer_depth"]:.0f} m'
    ax = _axes('Zonal force (N/m²)', '', f'Zonal momentum budget, {layer}', figsize=(8, 0.45 * len(keys) * max(1, len(boxes) / 2) + 1.5), slot=slot)
    height = 0.8 / len(budgets)
    y = np.arange(len(keys))
    for n, (label, budget) in enumerate(budgets.items()):
        ax.barh(y - 0.4 + height * (n + 0.5), [budget[k] for k in keys], height=height, label=label)
    ax.set_yticks(y, [BOX_TERMS[k] for k in keys])
    ax.invert_yaxis()
    ax.axvline(0, color='k', linewidth=0.6)
    ax.grid(axis='x', color='0.85', linewidth=0.5)
    ax.legend(fontsize=8)
    return ax


def meridional_mean_temperature(sim: SimulationData, level=-1, lat_range=(-90, 90), slot=None, **line_kw):
    """
    Temperature averaged over latitude (area-weighted, within lat_range in °) against longitude at one depth level
    (default: the surface) as a line plot, with the terminators and day/night sides marked.

    slot    : gridspec cell of an existing figure to draw in; None makes a new figure.
    line_kw : passed to ax.plot (e.g. label, color), so several runs can share an axis.
    """
    dlat = np.radians(abs(sim.lat[1] - sim.lat[0]))
    weight = np.sin(np.radians(sim.lat) + dlat / 2) - np.sin(np.radians(sim.lat) - dlat / 2)    # cell area ∝ Δ(sin φ)
    weight = np.where((sim.lat >= lat_range[0]) & (sim.lat <= lat_range[1]), weight, 0)
    T = sim.T[level]
    valid = np.isfinite(T)
    T_mean = np.sum(np.where(valid, T, 0) * weight[:, None], axis=0) / np.sum(valid * weight[:, None], axis=0)

    depth = 'Surface' if level == -1 else f'{-sim.z[level]:.0f} m'
    band = '' if tuple(lat_range) == (-90, 90) else f', {lat_range[0]}° to {lat_range[1]}°'
    ax = _axes('Longitude (°)', 'Temperature (C)', None, figsize=(8, 4), slot=slot)
    ax.set_title(f'{depth} temperature averaged over latitude{band}', pad=20)  # clear of the day/night labels
    ax.plot(sim.lon, T_mean, **({'color': 'k'} | line_kw))
    if 'label' in line_kw:
        ax.legend()
    ax.set_xlim(-180, 180)
    ax.grid(color='0.85', linewidth=0.5)
    _mark_day_night(ax)
    return ax


def _save_animation(frames, path, fps):
    """Write PIL frames to a looping GIF (Pillow) or an H.264 MP4 (imageio-ffmpeg)."""
    if path.suffix == '.gif':
        # GIFs hold 256 colours per frame; max-coverage quantizing keeps small features such as the gold marker
        frames = [f.quantize(256, method=Image.Quantize.MAXCOVERAGE) for f in frames]
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=round(1000 / fps), loop=0)
        return
    try:
        import imageio_ffmpeg
    except ImportError:
        raise ImportError("MP4 output needs imageio-ffmpeg (pip install imageio-ffmpeg); or save a .gif") from None
    width, height = (n - n % 2 for n in frames[0].size)  # H.264 needs even dimensions
    writer = imageio_ffmpeg.write_frames(str(path), (width, height), fps=fps, macro_block_size=1)
    writer.send(None)  # start the ffmpeg process
    for frame in frames:
        writer.send(frame.crop((0, 0, width, height)).tobytes())
    writer.close()


def _globe_frame(sim, centre, section_kw, **kwargs):
    """Orthographic globe centred on (lat, lon), beside the section along its central meridian if section_kw is given."""
    if section_kw is None:
        return horizontal_circulation(sim, projection='orthographic', centre=centre, **kwargs)
    fig = plt.figure(figsize=(12, 6), layout='constrained')
    globe_slot, section_slot = fig.add_gridspec(1, 2, width_ratios=(7, 5))
    ax = horizontal_circulation(sim, projection='orthographic', centre=centre, slot=globe_slot, **kwargs)
    ax.plot(np.full(181, centre[1]), np.linspace(-90, 90, 181), transform=ccrs.Geodetic(), **SECTION_LINE_STYLE)
    meridional_section(sim, lon=centre[1], slot=section_slot, **section_kw)
    return ax


def _fixed_section_scales(sim, colour, w_filter_passes):
    """Colour norm and arrow reference speed from the whole ocean, so they don't change as a section moves."""
    w = _vertical_velocity(sim, w_filter_passes)
    return dict(norm=_colour_field(colour, sim.u, sim.v, w, sim.T)['norm'],
                ref_speed=_round_1sf(np.nanpercentile(np.hypot(sim.v, w), 95)))


def rotating_globe(sim: SimulationData, path, lat=20, n_frames=72, fps=12, dpi=100, style='quiver', section=False,
                   section_kw=None, **kwargs):
    """
    Animate horizontal_circulation on the orthographic globe turning once eastward, seen from latitude `lat`.

    path   : output file, '.gif' (Pillow) or '.mp4' (needs imageio-ffmpeg).
    section : also show the full-depth meridional section along the globe's central meridian (marked on the globe).
    section_kw : passed to meridional_section (colour, style, n_arrows, ...); style and any colour, w_filter_passes
                 or substellar given for the globe are used unless overridden here.
    kwargs : passed to horizontal_circulation (level, colour, w_filter_passes, arrow_step, substellar, ref_speed, ...).
    The colour scale and the arrow reference speed come from the whole level, so they are fixed between frames.
    """
    path = Path(path)
    if path.suffix not in ('.gif', '.mp4'):
        raise ValueError(f"path must end in .gif or .mp4, not {path.suffix!r}")
    level = kwargs.get('level', -1)
    kwargs.setdefault('ref_speed', _round_1sf(np.nanpercentile(np.hypot(sim.u[level], sim.v[level]), 95)))
    if kwargs.get('wind_stress'):
        kwargs.setdefault('ref_stress', _round_1sf(np.nanpercentile(np.hypot(*sim.wind_stress()), 95)))
    if section:
        shared = {k: kwargs[k] for k in ('colour', 'w_filter_passes', 'substellar') if k in kwargs}
        if shared.get('colour') in MAP_ONLY_COLOURS:  # a map-only field: the section keeps its default colour
            del shared['colour']
        section_kw = {'style': style, **shared, **(section_kw or {})}
        section_kw = _fixed_section_scales(sim, section_kw.get('colour', 'u'), section_kw.get('w_filter_passes', 0)) | section_kw
    else:
        section_kw = None

    frames = []
    for lon in -np.linspace(0, 360, n_frames, endpoint=False):  # view moves west, so the surface turns east
        ax = _globe_frame(sim, (lat, lon), section_kw, style=style, **kwargs)
        buffer = io.BytesIO()
        ax.figure.savefig(buffer, format='png', dpi=dpi)
        plt.close(ax.figure)
        frames.append(Image.open(buffer).convert('RGB'))
    _save_animation(frames, path, fps)
    return path


if __name__ == '__main__':

    data = SimulationData('output/constkappa1km_Tday50_P3_wind2bar_kv1e-4.nc')

    horizontal_circulation(data, style='quiver', projection='mollweide', colour='T')
    horizontal_circulation(data, style='quiver', projection='mollweide', colour='wind_east')
    # horizontal_circulation(data, style='quiver', projection='mollweide', colour='q_east')
    # equatorial_section(data, style='quiver', polar=True, colour='T')
    # meridional_section(data, style='quiver', colour='u', landscape=True)
    # meridional_mean_temperature(data)
    force_balance_maps(data)
    # horizontal_circulation(data, style='quiver', projection='orthographic', colour='u', centre=(30, 60)))

    plt.show()
    
    # rotating_globe(data, 'figures/globe3.mp4', section=True, colour='T', substellar=False, n_frames=240, fps=24) 
