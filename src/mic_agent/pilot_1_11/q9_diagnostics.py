"""Q9 panel. Diagnostic only: nothing here changes a detection or a thickness value."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates

D_PERIOD_NM = 67.0
D_TOL_NM = 10.0
MIN_PERIODS = 3
PROFILE_STEP_NM = 4.0
PROFILE_HALF_NM = 260.0


def consecutive_periods(profile: np.ndarray, step_nm: float, *, min_amp: float = 0.0, period_nm: float = D_PERIOD_NM,
                        tol_nm: float = D_TOL_NM) -> int:
    """Longest run of consecutive crest-to-crest spacings within ``period +- tol`` nm.

    Two basement-membrane rails 60-90 nm apart give one real spacing (two at most with high-pass side lobes), not three.
    """
    p = np.asarray(profile, float)
    x = gaussian_filter1d(p, 8.0 / step_nm) - gaussian_filter1d(p, 55.0 / step_nm)
    up = np.flatnonzero((x[1:-1] >= x[:-2]) & (x[1:-1] > x[2:])) + 1
    crests: list[int] = []
    for j in up:
        if crests and x[crests[-1]:j + 1].min() > min(x[crests[-1]], x[j]) - min_amp:
            if x[j] > x[crests[-1]]:                                 # the dip between them is too shallow: one crest
                crests[-1] = int(j)
            continue
        crests.append(int(j))
    if crests and min_amp > 0:
        crests = [j for j in crests if x[j] - x[max(0, j - int(45 / step_nm)):j + int(45 / step_nm) + 1].min() >= min_amp]
    best = run = 0
    for a, b in zip(crests[:-1], crests[1:]):
        run = run + 1 if abs((b - a) * step_nm - period_nm) <= tol_nm else 0
        best = max(best, run)
    return best


def line_profile(img: np.ndarray, centre: np.ndarray, axis: np.ndarray, px_nm: float, half_nm: float = PROFILE_HALF_NM,
                 width_nm: float = 24.0) -> np.ndarray:
    """Profile along ``axis`` (unit row, col), averaged over ``width_nm`` across it, at 4 nm steps."""
    s = np.arange(-half_nm, half_nm + 1e-6, PROFILE_STEP_NM) / px_nm
    w = np.arange(-width_nm / 2, width_nm / 2 + 1e-6, 6.0) / px_nm
    perp = np.array([-axis[1], axis[0]])
    r = centre[0] + s[:, None] * axis[0] + w * perp[0]
    c = centre[1] + s[:, None] * axis[1] + w * perp[1]
    return map_coordinates(img, [r, c], order=1, mode='nearest').mean(1)


def structure_angle(img: np.ndarray, px_nm: float, sigma_nm: float = 10.0, window_nm: float = 70.0) -> np.ndarray:
    """Dominant gradient direction (radians, row = sin, col = cos)."""
    g = gaussian_filter(img, sigma_nm / px_nm)
    gr, gc = np.gradient(g)
    s = window_nm / px_nm
    jrr, jcc, jrc = (gaussian_filter(v, s) for v in (gr * gr, gc * gc, gr * gc))
    return 0.5 * np.arctan2(2 * jrc, jcc - jrr)


def collagen_grid(img: np.ndarray, px_nm: float, level_mad: float, stride_px: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """(points, longest D-band run) on a regular grid. Both structure-tensor axes are tried at each point."""
    ang = structure_angle(img, px_nm)
    m = int(np.ceil(PROFILE_HALF_NM / px_nm)) + 2
    rr, cc = np.meshgrid(np.arange(m, img.shape[0] - m, stride_px), np.arange(m, img.shape[1] - m, stride_px), indexing='ij')
    pts = np.c_[rr.ravel(), cc.ravel()]
    amp = 0.3 * level_mad
    out = np.zeros(len(pts), int)
    for i, p in enumerate(pts):
        a = ang[p[0], p[1]]
        for b in (a, a + np.pi / 2):
            out[i] = max(out[i], consecutive_periods(line_profile(img, p, np.array([np.sin(b), np.cos(b)]), px_nm),
                                                     PROFILE_STEP_NM, min_amp=amp))
    return pts, out


def band_periodicity(img: np.ndarray, pts: np.ndarray, nrm: np.ndarray, px_nm: float, level_mad: float,
                     every: int = 10) -> dict[str, Any]:
    """D-band run along the band axis and across it at every ``every``-th site, with flank polarity."""
    along, across, opposed = [], [], []
    for p, n in zip(pts[::every], nrm[::every]):
        t = np.array([n[1], -n[0]])
        along.append(consecutive_periods(line_profile(img, p, t, px_nm), PROFILE_STEP_NM, min_amp=0.3 * level_mad))
        x = line_profile(img, p, n, px_nm)
        across.append(consecutive_periods(x, PROFILE_STEP_NM, min_amp=0.3 * level_mad))
        mid = len(x) // 2
        k = int(80 / PROFILE_STEP_NM)
        core = x[mid - 5:mid + 6].mean()
        opposed.append((core - x[mid - k:mid - k // 2].mean()) * (core - x[mid + k // 2:mid + k].mean()) > 0)
    return {'n': len(along), 'n_collagen_like_along': int(np.sum(np.array(along) >= MIN_PERIODS)),
            'n_collagen_like_across': int(np.sum(np.array(across) >= MIN_PERIODS)),
            'n_band_like_flanks': int(np.sum(opposed))}


def biomarkers(thickness_nm: np.ndarray) -> dict[str, float | int | None]:
    """BM-only arithmetic, median and Weibel-Knight harmonic thickness over equal arc steps."""
    t = np.asarray(thickness_nm, float)
    t = t[np.isfinite(t) & (t > 0)]
    if not len(t):
        return {'n': 0, 'mean_nm': None, 'median_nm': None, 'iqr_nm': None, 'harmonic_bm_only_nm': None, 'tau_ratio': None}
    harm = len(t) / np.sum(1.0 / t)
    q = np.percentile(t, [25, 75])
    return {'n': int(len(t)), 'mean_nm': round(float(t.mean()), 2), 'median_nm': round(float(np.median(t)), 2),
            'iqr_nm': round(float(q[1] - q[0]), 2), 'harmonic_bm_only_nm': round(float(harm), 2),
            'tau_ratio': round(float(t.mean() / harm), 4)}


def iur_reference(b: dict[str, Any]) -> dict[str, Any]:
    """Hypothetical isotropic-uniform-random reference values. Never a correction: the section orientation is unknown."""
    if not b['n']:
        return {'label': 'hypothetical IUR reference values, not a correction', 'pi_over_4_mean_nm': None,
                'eight_over_3pi_harmonic_nm': None}
    return {'label': 'hypothetical IUR reference values, not a correction',
            'pi_over_4_mean_nm': round(np.pi / 4 * b['mean_nm'], 2),
            'eight_over_3pi_harmonic_nm': round(8 / (3 * np.pi) * b['harmonic_bm_only_nm'], 2)}


def curvature_per_um(pts: np.ndarray, px_nm: float, smooth_sites: float = 5.0) -> np.ndarray:
    """Unsigned curvature of the stroke axis (1/um) at equal 10 nm steps."""
    p = gaussian_filter1d(pts * px_nm / 1000.0, smooth_sites, axis=0, mode='nearest')
    d1 = np.gradient(p, 0.01, axis=0)
    d2 = np.gradient(d1, 0.01, axis=0)
    return np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.maximum((d1 ** 2).sum(1) ** 1.5, 1e-9)
