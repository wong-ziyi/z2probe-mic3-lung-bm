"""Brush strokes to ordered centre lines at 10 nm physical steps, and back to synthetic brush masks."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import convolve, distance_transform_edt, gaussian_filter1d, label
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

ARC_STEP_NM = 10.0
PATH_SMOOTH_NM = 40.0
MIN_CHAIN_NM = 200.0
END_MARGIN_NM = 30.0
EIGHT = np.ones((3, 3), dtype=int)


@dataclass
class Chain:
    """One unbranched stroke piece. ``pts`` are (row, col) in native px; arrays are per site."""
    component: int
    chain: int
    pts: np.ndarray
    normal: np.ndarray
    arc_nm: np.ndarray
    brush_nm: np.ndarray
    end_dist_nm: np.ndarray
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.pts)


def _order(pixels: np.ndarray) -> np.ndarray:
    """Order the pixels of one unbranched 8-connected chain from one end to the other."""
    index = {tuple(p): i for i, p in enumerate(pixels)}
    nb = [[index[q] for dr in (-1, 0, 1) for dc in (-1, 0, 1)
           if (dr or dc) and (q := (p[0] + dr, p[1] + dc)) in index] for p in map(tuple, pixels)]
    start = min((i for i in range(len(nb)) if len(nb[i]) <= 1), default=0)
    seen, path, cur = {start}, [start], start
    while True:
        cand = [j for j in nb[cur] if j not in seen]
        if not cand:
            break
        cur = min(cand, key=lambda j: (np.abs(pixels[j] - pixels[cur]).sum(), j))      # 4-neighbours first
        seen.add(cur)
        path.append(cur)
    return pixels[path]


def _split(skel: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    nb = convolve(skel.astype(int), EIGHT, mode='constant') - 1
    junction = skel & (nb >= 3)
    lab, n = label(skel & ~junction, structure=EIGHT)
    if not n:
        return [], np.argwhere(junction)
    rc = np.argwhere(lab)
    ids = lab[rc[:, 0], rc[:, 1]]
    order = np.argsort(ids, kind='stable')
    parts = np.split(rc[order], np.flatnonzero(np.diff(ids[order])) + 1)
    return [_order(p) for p in parts], np.argwhere(junction)


def _prune(skel: np.ndarray, edt: np.ndarray, rounds: int = 2) -> np.ndarray:
    """Remove side spurs no longer than the local brush width: they are skeleton artefacts, not strokes."""
    out = skel.copy()
    for _ in range(rounds):
        parts, junction = _split(out)
        if not len(junction):
            break
        tree = cKDTree(junction)
        changed = False
        for p in parts:
            ends = np.array([p[0], p[-1]])
            near = tree.query(ends)[0] <= 2.3
            if near.sum() == 1 and len(p) <= 2.0 * edt[p[:, 0], p[:, 1]].max() + 2:
                out[p[:, 0], p[:, 1]] = False
                changed = True
        if not changed:
            break
        out = skeletonize(out)
    return out


def resample(path: np.ndarray, px_nm: float, smooth_nm: float = PATH_SMOOTH_NM) -> np.ndarray:
    """Smooth an ordered pixel path and resample it at 10 nm arc steps."""
    d = np.r_[0.0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))] * px_nm
    if d[-1] < ARC_STEP_NM:
        return path[:1].astype(float)
    s = np.arange(0.0, d[-1], ARC_STEP_NM / 2)
    q = np.c_[np.interp(s, d, path[:, 0]), np.interp(s, d, path[:, 1])]
    pad = int(round(4 * smooth_nm / (ARC_STEP_NM / 2)))
    pad = min(pad, len(q) - 1)
    ext = np.r_[2 * q[0] - q[pad:0:-1], q, 2 * q[-1] - q[-2:-pad - 2:-1]] if pad > 0 else q     # odd reflection keeps the ends
    q = gaussian_filter1d(ext, smooth_nm / (ARC_STEP_NM / 2), axis=0, mode='nearest')[pad:pad + len(q)]
    d = np.r_[0.0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))] * px_nm
    s = np.arange(0.0, d[-1], ARC_STEP_NM)
    return np.c_[np.interp(s, d, q[:, 0]), np.interp(s, d, q[:, 1])]


def normals(pts: np.ndarray, smooth_sites: float = 2.0) -> np.ndarray:
    t = np.gradient(pts, axis=0)
    t = gaussian_filter1d(t, smooth_sites, axis=0, mode='nearest')
    t /= np.maximum(np.hypot(t[:, 0], t[:, 1])[:, None], 1e-9)
    return np.c_[-t[:, 1], t[:, 0]]


def trace_mask(mask: np.ndarray, px_nm: float) -> tuple[list[Chain], dict[str, float]]:
    """Skeletonise every connected stroke on its own and return its unbranched chains."""
    lab, n = label(mask, structure=EIGHT)
    chains: list[Chain] = []
    stats = {'n_components': int(n), 'total_skeleton_nm': 0.0, 'dropped_short_nm': 0.0}
    if not n:
        return chains, stats
    from scipy.ndimage import find_objects
    for comp, sl in enumerate(find_objects(lab), 1):
        sub = np.pad(lab[sl] == comp, 2)
        off = np.array([sl[0].start - 2, sl[1].start - 2])
        # Painted pixels that touch the frame edge go on outside it, so the edge must not bend the skeleton.
        edt = distance_transform_edt(sub)
        skel = _prune(skeletonize(sub), edt)
        parts, junction = _split(skel)
        tree = cKDTree(junction) if len(junction) else None
        for p in parts:
            length = float(np.hypot(*np.diff(p, axis=0).T).sum() * px_nm) if len(p) > 1 else 0.0
            stats['total_skeleton_nm'] += length
            if length < MIN_CHAIN_NM:
                stats['dropped_short_nm'] += length
                continue
            pts = resample(p.astype(float), px_nm)
            if len(pts) < 5:
                stats['dropped_short_nm'] += length
                continue
            rc = np.clip(np.rint(pts).astype(int), 0, np.array(sub.shape) - 1)
            brush = 2.0 * edt[rc[:, 0], rc[:, 1]] * px_nm
            arc = np.arange(len(pts)) * ARC_STEP_NM
            end = np.minimum(arc, arc[-1] - arc)
            if tree is not None:
                end = np.minimum(end, tree.query(pts)[0] * px_nm)
            chains.append(Chain(comp, len(chains), pts + off, normals(pts), arc, brush, end))
    return chains, stats


def eligible_sites(c: Chain, shape: tuple[int, int], px_nm: float, search_nm: float, flank_nm: float) -> np.ndarray:
    """Sites away from stroke ends and branch points whose whole search corridor lies inside the frame."""
    reach = (search_nm + flank_nm) / px_nm
    ok = c.end_dist_nm >= np.maximum(END_MARGIN_NM, 0.5 * np.median(c.brush_nm))
    for sign in (-1, 1):
        e = c.pts + sign * reach * c.normal
        ok &= (e[:, 0] >= 0) & (e[:, 1] >= 0) & (e[:, 0] <= shape[0] - 1) & (e[:, 1] <= shape[1] - 1)
    return ok


def shift_chain(c: Chain, shift_nm: float, px_nm: float) -> Chain | None:
    """Parallel-shifted copy of a stroke centre line, resampled at 10 nm."""
    pts = c.pts + normals(c.pts, 15.0) * shift_nm / px_nm
    q = resample(pts, px_nm)
    if len(q) < 5:
        return None
    arc = np.arange(len(q)) * ARC_STEP_NM
    return Chain(c.component, c.chain, q, normals(q), arc, np.full(len(q), float(np.median(c.brush_nm))),
                 np.minimum(arc, arc[-1] - arc), {'shift_nm': shift_nm})


def rasterise_brush(chains: list[Chain], shape: tuple[int, int], px_nm: float, width_nm: float, jitter_nm: float,
                    corr_nm: float, rng: np.random.Generator) -> np.ndarray:
    """Round-brush mask of one physical width around each centre line with smooth lateral hand jitter."""
    seeds = np.ones(shape, dtype=bool)
    for c in chains:
        noise = gaussian_filter1d(rng.standard_normal(c.n + 200), corr_nm / ARC_STEP_NM)[100:100 + c.n]
        noise *= jitter_nm / max(np.sqrt(1.0 / (2 * np.sqrt(np.pi) * corr_nm / ARC_STEP_NM)), 1e-9)
        noise = np.clip(noise, -2.5 * jitter_nm, 2.5 * jitter_nm)
        p = c.pts + c.normal * (noise / px_nm)[:, None]
        t = np.linspace(0, len(p) - 1, int(len(p) * 10 * ARC_STEP_NM / 10 / max(px_nm, 1)) + 2)
        rc = np.rint(np.c_[np.interp(t, np.arange(len(p)), p[:, 0]), np.interp(t, np.arange(len(p)), p[:, 1])]).astype(int)
        keep = (rc >= 0).all(1) & (rc[:, 0] < shape[0]) & (rc[:, 1] < shape[1])
        seeds[rc[keep, 0], rc[keep, 1]] = False
    return distance_transform_edt(seeds) <= 0.5 * width_nm / px_nm
