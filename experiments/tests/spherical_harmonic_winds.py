"""Spherical-harmonic Helmholtz decomposition of the emulator's near-surface winds, u = ∇χ + k̂×∇ψ (exploratory; superseded by the
parametric wind in src/climate/parameterise_winds.py).

Fields are on the CLERO grid (climate_emulator.LAT/LON): Gaussian latitudes S->N, longitudes with the substellar point at 0, shaped
(..., lat, lon). Coefficients are pyspharm's complex spectral coefficients of χ and ψ (m^2/s), indexed by (m, n) from
spharm.getspecindx, with the phase referred to true longitude, so a mode c·P̄_n^m(sin φ)·e^{imλ} has λ = 0 at the substellar point.
Run with /data/pt426/ocean-venv/bin/python (pyspharm comes with windspharm there).
"""

import numpy as np
from spharm import Spharmt, getspecindx

EARTH_RADIUS = 6.371e6  # m; CLERO planets default to 1 R_earth

_spharm = {}


def _transform(nlat, nlon, radius):
    key = (nlat, nlon, radius)
    if key not in _spharm:
        _spharm[key] = Spharmt(nlon, nlat, rsphere=radius, gridtype="gaussian")
    return _spharm[key]


def _to_spharm(f):
    """(..., lat S->N, lon) -> (lat N->S, lon, batch) float64, as pyspharm expects."""
    f = np.asarray(f, dtype=np.float64)
    return np.moveaxis(f.reshape(-1, *f.shape[-2:]), 0, -1)[::-1].copy()


def _from_spharm(f, lead):
    return np.moveaxis(f[::-1], -1, 0).reshape(*lead, *f.shape[:2])


def decompose_winds(u, v, lat, lon, radius=EARTH_RADIUS, ntrunc=None):
    """Spectral coefficients of velocity potential χ and streamfunction ψ (m^2/s) of the wind (u, v), triangular truncation ntrunc
    (default nlat - 1). Returns a dict with chi, psi (..., n_modes), the mode indices m, n, and the grid/radius needed to reconstruct."""
    lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    if not np.all(np.diff(lat) > 0):
        raise ValueError("lat must be S->N (the CLERO grid)")
    nlat, nlon = lat.size, lon.size
    ntrunc = nlat - 1 if ntrunc is None else ntrunc
    s = _transform(nlat, nlon, radius)
    lead = np.shape(u)[:-2]
    vrt, div = s.getvrtdivspec(_to_spharm(u), _to_spharm(v), ntrunc=ntrunc)
    m, n = getspecindx(ntrunc)
    lap = -n * (n + 1.0) / radius ** 2  # eigenvalues of ∇² (n = 0 has no flow)
    inv = np.where(n > 0, 1.0 / np.where(n > 0, lap, 1.0), 0.0)[:, None]
    phase = np.exp(-1j * m * np.radians(lon[0]))[:, None]  # pyspharm's longitude origin is the first grid column
    out = lambda spec: np.moveaxis(spec * inv * phase, -1, 0).reshape(*lead, m.size)
    return {"chi": out(div), "psi": out(vrt), "m": m, "n": n, "radius": radius, "lat": lat, "lon": lon, "ntrunc": ntrunc,
            "frame": "geographic"}


def mode_energy(h):
    """Area-mean squared speed (m^2/s^2) carried by each χ and ψ mode; they sum to the field's mean |u|^2 (vector harmonics are orthogonal)."""
    w = np.where(h["m"] == 0, 0.5, 1.0) * h["n"] * (h["n"] + 1.0) / h["radius"] ** 2  # mean |∇Y|^2 per |c|^2 in pyspharm's normalisation
    return w * np.abs(h["chi"]) ** 2, w * np.abs(h["psi"]) ** 2


def truncate(h, ntrunc=None, n_coeffs=None):
    """Copy of h keeping modes with n <= ntrunc and/or only the n_coeffs most energetic real coefficients (real and imaginary parts of
    the χ and ψ coefficients ranked together, per field)."""
    keep = np.ones(h["chi"].shape, dtype=bool) if ntrunc is None else np.broadcast_to(h["n"] <= ntrunc, h["chi"].shape)
    parts = [np.where(keep, x, 0) for c in (h["chi"], h["psi"]) for x in (c.real, c.imag)]
    if n_coeffs is not None:
        w = np.where(h["m"] == 0, 0.5, 1.0) * h["n"] * (h["n"] + 1.0) / h["radius"] ** 2
        E = np.concatenate([w * x ** 2 for x in parts], axis=-1)
        top = np.argsort(np.argsort(-E, axis=-1), axis=-1) < n_coeffs
        parts = [np.where(t, x, 0) for t, x in zip(np.split(top, 4, axis=-1), parts)]
    return h | {"chi": parts[0] + 1j * parts[1], "psi": parts[2] + 1j * parts[3]}


def reconstruct_winds(h):
    """(u, v) in m/s on h's geographic grid from its χ and ψ coefficients (tidally locked coefficients are rotated back first)."""
    if h.get("frame") == "tidally_locked":
        h = to_geographic(h)
    lat, lon, m, n, a = h["lat"], h["lon"], h["m"], h["n"], h["radius"]
    s = _transform(lat.size, lon.size, a)
    lead = h["chi"].shape[:-1]
    to_spec = lambda c: np.moveaxis(c.reshape(-1, m.size), 0, -1) * (np.exp(1j * m * np.radians(lon[0])) * -n * (n + 1.0) / a ** 2)[:, None]
    u, v = s.getuv(to_spec(h["psi"]), to_spec(h["chi"]))
    return _from_spharm(u, lead), _from_spharm(v, lead)


def compare_winds(u, v, u_rec, v_rec, lat, lon, rho=None, lat_max=80.0, radius=EARTH_RADIUS):
    """Area-weighted errors of a reconstructed wind over |lat| <= lat_max (the ocean grid), per field (leading dims kept).

    rel_wind: RMS vector error / RMS speed; rel_stress: same for the bulk stress ρ|U|U (C_D cancels; ρ = 1 if not given);
    rel_curl: same for curl(ρ|U|U), which drives Ekman pumping; max_wind: largest vector error, m/s.
    """
    lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    u, v, u_rec, v_rec = (np.asarray(x, dtype=float) for x in (u, v, u_rec, v_rec))
    rho = np.ones_like(u) if rho is None else np.broadcast_to(rho, u.shape)
    w = (np.cos(np.radians(lat)) * (np.abs(lat) <= lat_max))[:, None] * np.ones(lon.size)
    mean = lambda f: (f * w).sum(axis=(-2, -1)) / w.sum()
    rel = lambda dx, dy, x, y: np.sqrt(mean(dx ** 2 + dy ** 2) / mean(x ** 2 + y ** 2))
    stress = lambda uu, vv: (rho * np.hypot(uu, vv) * uu, rho * np.hypot(uu, vv) * vv)
    tx, ty = stress(u, v)
    tx_r, ty_r = stress(u_rec, v_rec)
    s = _transform(lat.size, lon.size, radius)
    curl = lambda x, y: _from_spharm(s.spectogrd(s.getvrtdivspec(_to_spharm(x), _to_spharm(y))[0]), u.shape[:-2])
    c, c_r = curl(tx, ty), curl(tx_r, ty_r)
    return {"rel_wind": rel(u_rec - u, v_rec - v, u, v),
            "rel_stress": rel(tx_r - tx, ty_r - ty, tx, ty),
            "rel_curl": np.sqrt(mean((c_r - c) ** 2) / mean(c ** 2)),
            "max_wind": np.max(np.hypot(u_rec - u, v_rec - v) * (w > 0), axis=(-2, -1))}


# --- Tidally locked coordinates (Koll & Abbot 2015, ApJ 802, 21) -------------------------------------------------------
# The substellar point is the north pole: sin φ' = cos φ cos λ and λ' = atan2(sin φ, cos φ sin λ), so the geographic north pole sits on
# the terminator at λ' = 90°. A rotation mixes harmonics only within each degree n, so triangular truncation errors are frame-independent;
# the frame only changes how the energy at each n is spread over m.

_resample = {}


def _coeffs_to_grid(c, h):
    m, s = h["m"], _transform(h["lat"].size, h["lon"].size, h["radius"])
    spec = np.moveaxis(c.reshape(-1, m.size), 0, -1) * np.exp(1j * m * np.radians(h["lon"][0]))[:, None]
    return _from_spharm(s.spectogrd(spec), c.shape[:-1])


def _grid_to_coeffs(f, h):
    m, s = h["m"], _transform(h["lat"].size, h["lon"].size, h["radius"])
    spec = s.grdtospec(_to_spharm(f), ntrunc=h["ntrunc"]) * np.exp(-1j * m * np.radians(h["lon"][0]))[:, None]
    return np.moveaxis(spec, -1, 0).reshape(*f.shape[:-2], m.size)


def _resample_matrix(lat, lon, ntrunc, inverse):
    """Real (n_grid, n_grid) matrix taking a field band-limited to n <= ntrunc on the (lat, lon) Gaussian grid in one frame to its values
    on the same grid in the other frame (geographic -> tidally locked, or back if inverse), exactly via Gaussian quadrature."""
    key = (lat.size, lon.size, ntrunc, inverse)
    if key not in _resample:
        from scipy.special import sph_harm_y
        P, L = np.meshgrid(np.radians(lat), np.radians(lon), indexing="ij")
        if inverse:  # geographic grid points in tidally locked coordinates
            P_src, L_src = np.arcsin(np.cos(P) * np.cos(L)), np.arctan2(np.sin(P), np.cos(P) * np.sin(L))
        else:  # tidally locked grid points in geographic coordinates
            P_src, L_src = np.arcsin(np.cos(P) * np.sin(L)), np.arctan2(np.cos(P) * np.cos(L), np.sin(P))
        nm = [(n, m) for n in range(ntrunc + 1) for m in range(-n, n + 1)]
        Y = lambda p, l: np.stack([sph_harm_y(n, m, np.pi / 2 - p.ravel(), l.ravel()) for n, m in nm], -1)
        w = np.polynomial.legendre.leggauss(lat.size)[1][np.argsort(lat)]  # Gaussian weights in grid (S->N) order
        dA = (w[:, None] * np.full(lon.size, 2 * np.pi / lon.size)).ravel()
        _resample[key] = (Y(P_src, L_src) @ (Y(P, L).conj().T * dA)).real
    return _resample[key]


def _rotate(h, inverse):
    M = _resample_matrix(h["lat"], h["lon"], h["ntrunc"], inverse)
    out = {}
    for k in ("chi", "psi"):
        g = _coeffs_to_grid(h[k], h)
        out[k] = _grid_to_coeffs((g.reshape(-1, M.shape[1]) @ M.T).reshape(g.shape), h)
    return h | out | {"frame": "geographic" if inverse else "tidally_locked"}


def to_tidally_locked(h):
    """h with χ and ψ coefficients in tidally locked coordinates; reconstruct_winds rotates back automatically."""
    if h.get("frame") == "tidally_locked":
        return h
    return _rotate(h, inverse=False)


def to_geographic(h):
    if h.get("frame", "geographic") == "geographic":
        return h
    return _rotate(h, inverse=True)
