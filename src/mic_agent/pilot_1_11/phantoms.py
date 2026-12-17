"""Synthetic test images with known band thickness. Used for design and tests; never for a gate."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.spatial import cKDTree

from .strokes import ARC_STEP_NM, Chain, normals, rasterise_brush, resample


def random_curve(shape: tuple[int, int], px_nm: float, length_nm: float, rng: np.random.Generator,
                 margin_nm: float = 300.0, bend: float = 0.002) -> np.ndarray | None:
    """Smooth random path (row, col in px) that stays ``margin_nm`` inside the frame."""
    n = int(length_nm / ARC_STEP_NM)
    m = margin_nm / px_nm
    for _ in range(200):
        kappa = gaussian_filter1d(rng.standard_normal(n + 400), 40)[200:200 + n]
        kappa *= bend / max(kappa.std(), 1e-9)
        th = rng.uniform(0, 2 * np.pi) + np.cumsum(kappa) * ARC_STEP_NM
        p = np.c_[np.sin(th), np.cos(th)].cumsum(0) * ARC_STEP_NM / px_nm
        p += np.array([rng.uniform(m, shape[0] - m), rng.uniform(m, shape[1] - m)]) - p[n // 2]
        if (p >= m).all() and (p[:, 0] < shape[0] - m).all() and (p[:, 1] < shape[1] - m).all():
            return p
    return None


def make_chain(path: np.ndarray, px_nm: float, brush_nm: float = 80.0) -> Chain:
    q = resample(path, px_nm)
    arc = np.arange(len(q)) * ARC_STEP_NM
    return Chain(1, 0, q, normals(q), arc, np.full(len(q), brush_nm), np.minimum(arc, arc[-1] - arc))


def implant_band(img: np.ndarray, path: np.ndarray, thickness_nm: np.ndarray, px_nm: float, rng: np.random.Generator, *,
                 band: float = 148.0, membrane: float = 108.0, membrane_nm: float = 14.0, psf_nm: float = 5.0,
                 cytoplasm: float = 126.0, cytoplasm_nm: float = 0.0,
                 noise_keep: float = 1.0, drop: np.ndarray | None = None) -> np.ndarray:
    """Draw a band with opposing membranes over a (real or synthetic) background, keeping its fine noise."""
    t = np.linspace(0, len(path) - 1, len(path) * 4)
    dense = np.c_[np.interp(t, np.arange(len(path)), path[:, 0]), np.interp(t, np.arange(len(path)), path[:, 1])]
    thick = np.interp(t, np.arange(len(path)), thickness_nm)
    dropped = np.zeros(len(t), bool) if drop is None else np.interp(t, np.arange(len(path)), drop.astype(float)) > 0.5
    nrm = normals(dense, 8.0)
    reach = (thick.max() / 2 + membrane_nm + cytoplasm_nm + 30) / px_nm
    lo = np.maximum(np.floor(dense.min(0) - reach).astype(int), 0)
    hi = np.minimum(np.ceil(dense.max(0) + reach).astype(int) + 1, img.shape)
    rr, cc = np.mgrid[lo[0]:hi[0], lo[1]:hi[1]]
    q = np.c_[rr.ravel(), cc.ravel()].astype(float)
    d, idx = cKDTree(dense).query(q, distance_upper_bound=reach)
    ok = np.isfinite(d)
    q, idx = q[ok], idx[ok]
    u = ((q - dense[idx]) * nrm[idx]).sum(1) * px_nm
    half = thick[idx] / 2
    sub = img[lo[0]:hi[0], lo[1]:hi[1]].astype(float)
    fine = sub - gaussian_filter(sub, 2.0)
    base = gaussian_filter(sub, 2.0)
    flat = base.ravel().copy()
    pos = np.flatnonzero(ok)
    inside = np.abs(u) <= half
    mem = (np.abs(u) > half) & (np.abs(u) <= half + membrane_nm) & ~(dropped[idx] & (u > 0))
    flat[pos[(np.abs(u) > half + membrane_nm) & (np.abs(u) <= half + membrane_nm + cytoplasm_nm)]] = cytoplasm
    flat[pos[inside]] = band
    flat[pos[mem]] = membrane
    out = gaussian_filter(flat.reshape(base.shape), psf_nm / px_nm) + noise_keep * fine
    weight = np.zeros(base.size)
    weight[pos[np.abs(u) <= half + membrane_nm + cytoplasm_nm + 10]] = 1.0
    weight = weight.reshape(base.shape)
    res = img.astype(np.float32).copy()
    res[lo[0]:hi[0], lo[1]:hi[1]] = weight * out + (1 - weight) * sub
    return res


def clutter_background(shape: tuple[int, int], px_nm: float, rng: np.random.Generator) -> np.ndarray:
    """Plain synthetic tissue: smooth regions, short random dark membranes, shot-like noise."""
    img = 135.0 + 14.0 * gaussian_filter(rng.standard_normal(shape), 120 / px_nm) * (2 * np.sqrt(np.pi) * 120 / px_nm)
    img = np.clip(img, 95, 185)
    n = int(shape[0] * shape[1] * px_nm ** 2 / 4e5)
    dark = np.zeros(shape, bool)
    for _ in range(n):
        p = random_curve(shape, px_nm, rng.uniform(150, 900), rng, margin_nm=20, bend=0.006)
        if p is not None:
            t = np.linspace(0, len(p) - 1, len(p) * 6)
            rc = np.rint(np.c_[np.interp(t, np.arange(len(p)), p[:, 0]), np.interp(t, np.arange(len(p)), p[:, 1])]).astype(int)
            dark[rc[:, 0], rc[:, 1]] = True
    line = gaussian_filter(dark.astype(float), 5.0 / px_nm)
    img -= 35.0 * line / max(line.max(), 1e-9)
    return (img + 7.0 * rng.standard_normal(shape)).astype(np.float32)


def collagen_patch(shape: tuple[int, int], px_nm: float, angle: float, period_nm: float = 67.0, n_periods: float = 99.0,
                   amp: float = 18.0, rng: np.random.Generator | None = None, noise: float = 5.0) -> np.ndarray:
    """Fibril bundle whose D-banding runs along ``angle`` for ``n_periods`` periods."""
    r, c = np.mgrid[:shape[0], :shape[1]].astype(float)
    r, c = (r - shape[0] / 2) * px_nm, (c - shape[1] / 2) * px_nm
    s = r * np.sin(angle) + c * np.cos(angle)
    v = -r * np.cos(angle) + c * np.sin(angle)
    on = (np.abs(s) <= 0.5 * n_periods * period_nm) & (np.abs(v) <= 150)
    img = 140.0 + amp * np.cos(2 * np.pi * s / period_nm) * on
    return (img + (0 if rng is None else noise * rng.standard_normal(shape))).astype(np.float32)


__all__ = ['random_curve', 'make_chain', 'implant_band', 'clutter_background', 'collagen_patch', 'rasterise_brush']
