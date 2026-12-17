# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""SPEC-1.11-RD-06 (RD-M4, DEC-41b / DEC-41c): decoupled apparent 2D width morphometry, exhaustive 7-class site and
6-class gap taxonomies, the continuity interval ``[C_lo, C_hi]``, the manual-vs-automated stroke concordance, the
shifted-null abstention control, the ``SF-09`` brush-correspondence audit and the unrounded one-shot ``H1-2b`` check.

Original NumPy / SciPy / scikit-image code (MIT). Torch-free importable; no ``timm`` / ``peft`` / ``ultralytics`` /
``bm3d`` / ``sam2`` dependency (L-2). Every threshold below is the frozen RD-M0 / DEC-41c value
(``bench/results/2026-12-15-1-11-rd-m0/m0_frozen_thresholds.json``) and is never tuned here (B-2 / B-3).

Profiles: ``line_profile_50nm`` calls the frozen pilot ``q9_diagnostics.line_profile`` with an EXPLICIT
``width_nm=50.0`` (its own default is 24 nm and is never used here). A stripped public export without
``mic_agent.pilot_1_11`` falls back to an identical ``scipy.ndimage.map_coordinates`` implementation, so the module is
clean-clone safe.

Claim ceiling (DEC-39, unconditional): brush-invariant apparent 2D width; never physical thickness accuracy without
independent width ground truth.
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.spatial import cKDTree

from .sbfsem_3d import png_chunk_types, write_png_stripped  # noqa: F401  (re-exported clean PNG writer)

try:                                     # frozen pilot helpers (read-only); absent in a stripped public export
    from mic_agent.pilot_1_11 import q9_diagnostics as _Q9
except ImportError:                      # pragma: no cover - exercised only in a stripped clone
    _Q9 = None

# ------------------------------------------------------------------------------------------------ frozen constants
SITE_CLASSES = ('X_tier', 'X_fov', 'X_collagen', 'M_grazing', 'M_low_contrast_or_unmeasurable', 'M_single', 'M_dual')
GAP_CLASSES = ('G_fov', 'G_artifact', 'G_grazing', 'G_fade', 'G_candidate', 'G_unresolved_other')
GAP_LENGTH_KEYS = ('L_res', 'L_grazing', 'L_fade', 'L_other', 'L_candidate', 'L_censored')
# where each gap class's arc length goes in the length partition (L_res holds the resolved skeleton arc)
GAP_CLASS_TO_LENGTH = {'G_fov': 'L_censored', 'G_artifact': 'L_censored', 'G_grazing': 'L_grazing',
                       'G_fade': 'L_fade', 'G_candidate': 'L_candidate', 'G_unresolved_other': 'L_other'}
ABSTAIN_CLASSES = ('X_tier', 'X_fov', 'X_collagen', 'M_grazing', 'M_low_contrast_or_unmeasurable')
# plan §4.2:194 -- an inserted interruption must never be called continuous: these labels count as non-continuous
NONCONTINUOUS_GAP_CLASSES = ('G_candidate', 'G_fade', 'G_unresolved_other')
H1_2B_WIDTHS_NM = (44, 65, 90, 120, 144)

PROFILE_WIDTH_NM = 50.0
PROFILE_HALF_NM = 260.0
PROFILE_STEP_NM = 4.0
ARC_STEP_NM = 10.0

MIN_GAP_NM_PRIMARY = 25.0
MIN_GAP_NM_SECONDARY = 50.0
MAX_GAP_PAIR_NM = 400.0
L_FADE_NM = 50.0
X_FOV_EDGE_NM = 200.0
X_TIER_MIN_NM_PER_PX = 12.13
MIN_SITES_FOR_AGG = 30
Z_MIN_MAD = 1.0
C_MIN_COHERENCY = 0.25
H1_2B_MATCH_NM = 50.0
H1_2B_MAX_SHIFT_NM = 5.0
H1_2B_K_MIN = 8
GAP_RECALL_TARGET = 0.80
FALSE_BRIDGE_MAX = 0.10
NULL_SHIFTS_NM = (450.0, 600.0, 750.0)
NULL_MIN_CLEAR_NM = 210.0

# profile-geometry windows of measure_profile_pair (nm from the profile centre)
CORE_WINDOW_NM = 40.0
CREST_WINDOW_NM = (15.0, 180.0)
BASELINE_WINDOW_NM = (150.0, 260.0)

DEC39_CLAIM_CEILING = ('DEC-39: brush-invariant apparent 2D width ceiling (never physical thickness accuracy without '
                       'independent width GT)')
AWAITING_HUMAN_LOCK = 'AWAITING_HUMAN_LOCK'
PASS, FAIL, UNRESOLVED = 'PASS', 'FAIL', 'UNRESOLVED'


def w_sharp_nm(px_nm: float) -> float:
    """Frozen operational sharpness cutoff ``max(2 * pixel_size_nm, 10 nm)``."""
    return max(2.0 * float(px_nm), 10.0)


def format_tier_key(px_nm: float) -> str:
    """Magnification-tier key as in ``m0_frozen_thresholds.json`` (``3.37705``, ``7.345147``, ``7.0``)."""
    s = f'{float(px_nm):.6f}'.rstrip('0')
    return s + '0' if s.endswith('.') else s


def _isfin(v: Any) -> bool:
    try:
        return v is not None and math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def _f(v: Any) -> float | None:
    """JSON-safe float (``None`` for missing / non-finite)."""
    return float(v) if _isfin(v) else None


# ----------------------------------------------------------------------------------------------- profile adapter
def _line_profile_local(img: np.ndarray, centre: np.ndarray, axis: np.ndarray, px_nm: float,
                        half_nm: float = PROFILE_HALF_NM, width_nm: float = PROFILE_WIDTH_NM) -> np.ndarray:
    """Identical re-implementation of ``q9_diagnostics.line_profile`` (used only when the pilot package is absent)."""
    s = np.arange(-half_nm, half_nm + 1e-6, PROFILE_STEP_NM) / px_nm
    w = np.arange(-width_nm / 2, width_nm / 2 + 1e-6, 6.0) / px_nm
    perp = np.array([-axis[1], axis[0]])
    r = centre[0] + s[:, None] * axis[0] + w * perp[0]
    c = centre[1] + s[:, None] * axis[1] + w * perp[1]
    return map_coordinates(img, [r, c], order=1, mode='nearest').mean(1)


def line_profile_50nm(img: np.ndarray, centre: Sequence[float], axis: Sequence[float], px_nm: float) -> np.ndarray:
    """Native-grid profile along ``axis`` averaged over an EXPLICIT 50 nm across it (4 nm steps, +-260 nm)."""
    c = np.asarray(centre, float)
    a = np.asarray(axis, float)
    if _Q9 is not None:
        return _Q9.line_profile(img, c, a, px_nm, half_nm=PROFILE_HALF_NM, width_nm=PROFILE_WIDTH_NM)
    return _line_profile_local(img, c, a, px_nm, half_nm=PROFILE_HALF_NM, width_nm=PROFILE_WIDTH_NM)


def _consecutive_periods_local(profile: np.ndarray, step_nm: float, *, min_amp: float = 0.0,
                               period_nm: float = 67.0, tol_nm: float = 10.0) -> int:
    """Identical re-implementation of ``q9_diagnostics.consecutive_periods`` (fallback only)."""
    p = np.asarray(profile, float)
    x = gaussian_filter1d(p, 8.0 / step_nm) - gaussian_filter1d(p, 55.0 / step_nm)
    up = np.flatnonzero((x[1:-1] >= x[:-2]) & (x[1:-1] > x[2:])) + 1
    crests: list[int] = []
    for j in up:
        if crests and x[crests[-1]:j + 1].min() > min(x[crests[-1]], x[j]) - min_amp:
            if x[j] > x[crests[-1]]:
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


def consecutive_periods(profile: np.ndarray, step_nm: float = PROFILE_STEP_NM, *, min_amp: float = 0.0) -> int:
    """Longest run of consecutive ~67 nm D-band spacings (collagen periodicity)."""
    if _Q9 is not None:
        return int(_Q9.consecutive_periods(profile, step_nm, min_amp=min_amp))
    return int(_consecutive_periods_local(profile, step_nm, min_amp=min_amp))


def structure_angle_and_coherency(img: np.ndarray, px_nm: float, sigma_nm: float = 10.0,
                                  window_nm: float = 70.0) -> tuple[np.ndarray, np.ndarray]:
    """Dominant gradient direction (radians; row = sin, col = cos; same formula as ``q9_diagnostics.structure_angle``)
    and structure-tensor coherency ``sqrt((Jcc - Jrr)^2 + 4 Jrc^2) / (Jcc + Jrr)`` in ``[0, 1]``."""
    g = gaussian_filter(np.asarray(img, float), sigma_nm / px_nm)
    gr, gc = np.gradient(g)
    s = window_nm / px_nm
    jrr, jcc, jrc = (gaussian_filter(v, s) for v in (gr * gr, gc * gc, gr * gc))
    ang = 0.5 * np.arctan2(2 * jrc, jcc - jrr)
    tr = jrr + jcc
    coh = np.sqrt((jcc - jrr) ** 2 + 4 * jrc ** 2) / np.maximum(tr, 1e-12)
    coh = np.where(tr > 1e-12, np.clip(coh, 0.0, 1.0), 0.0)
    return ang, coh


def estimate_level_mad(img: np.ndarray, mask: np.ndarray | None, px_nm: float, max_samples: int = 200_000) -> float:
    """Intensity level scale ``1.4826 * MAD`` of the off-band image (>= 260 nm from the mask), floor ``1e-6``."""
    x = np.asarray(img, float)
    if mask is not None and np.asarray(mask, bool).any():
        bg = ndi.distance_transform_edt(~np.asarray(mask, bool)) * px_nm >= PROFILE_HALF_NM
        v = x[bg] if bg.any() else x.ravel()
    else:
        v = x.ravel()
    v = v[np.isfinite(v)]
    if v.size > max_samples:
        v = v[:: int(math.ceil(v.size / max_samples))]
    if not v.size:
        return 1e-6
    med = float(np.median(v))
    return float(max(1.4826 * float(np.median(np.abs(v - med))), 1e-6))


# --------------------------------------------------------------------------------------------- 7-class site taxonomy
def classify_site_7class(*, px_nm: float, dist_to_edge_nm: float, trs_excluded: bool = False,
                         collagen_periods: int = 0, edge_ramps_nm: Sequence[float] = (float('nan'), float('nan')),
                         flank_z: Sequence[float] = (0.0, 0.0), coherency: float = 1.0,
                         w_sharp: float | None = None) -> str:
    """Exhaustive 7-class site label in the frozen precedence order of ``SITE_CLASSES``.

    ``X_tier -> X_fov -> X_collagen -> M_grazing -> {0, 1, 2} valid flanks`` where a flank is valid iff its ramp is
    finite and ``<= w_sharp`` and its prominence ``z`` is finite and ``>= Z_MIN_MAD``.
    """
    ws = w_sharp_nm(px_nm) if w_sharp is None else float(w_sharp)
    if float(px_nm) >= X_TIER_MIN_NM_PER_PX:
        return 'X_tier'
    if bool(trs_excluded) or not float(dist_to_edge_nm) >= X_FOV_EDGE_NM:
        return 'X_fov'
    if int(collagen_periods) >= 3:
        return 'X_collagen'
    ramps = [float(r) if _isfin(r) else float('nan') for r in edge_ramps_nm]
    zs = [float(z) if _isfin(z) else float('nan') for z in flank_z]
    if len(ramps) != 2 or len(zs) != 2:
        raise ValueError('edge_ramps_nm and flank_z must hold exactly two flanks')
    finite = [r for r in ramps if math.isfinite(r)]
    if any(r > ws for r in finite) or (finite and not float(coherency) >= C_MIN_COHERENCY):
        return 'M_grazing'
    n_valid = sum(1 for r, z in zip(ramps, zs)
                  if math.isfinite(r) and r <= ws and math.isfinite(z) and z >= Z_MIN_MAD)
    return ('M_low_contrast_or_unmeasurable', 'M_single', 'M_dual')[n_valid]


def _crossing(p: np.ndarray, x: np.ndarray, idx: Sequence[int], level: float, below: bool) -> float:
    """First crossing of ``level`` walking ``idx`` (linear interpolation); ``below`` = value goes below the level."""
    prev = None
    for k in idx:
        hit = p[k] < level if below else p[k] >= level
        if hit:
            if prev is None:
                return float(x[k])
            dv = p[k] - p[prev]
            fr = 0.0 if dv == 0 else (level - p[prev]) / dv
            return float(x[prev] + fr * (x[k] - x[prev]))
        prev = k
    return float('nan')


def measure_profile_pair(profile_1d: Sequence[float], step_nm: float = PROFILE_STEP_NM,
                         level_mad: float = 1.0) -> dict[str, Any]:
    """Decoupled apparent-width observables of one dark-core profile centred at 0 (``[-260, +260]`` nm).

    * basin: minimum within ``+-40 nm``; crests: interior maxima in ``[-180, -15]`` / ``[+15, +180]`` nm (a maximum at
      the window edge is a monotone flank and counts as absent); baseline: median over ``150..260 nm``.
    * ``tau_rail_nm``: outer crest-to-crest distance. ``tau_densa_nm``: FWHM of the dark dip below the local shoulder.
      Shoulder rule (F-08, frozen RD-M0 / DEC-41c implementation, recorded verbatim in ``out['shoulder']``): when at
      least one interior crest exists the shoulder is ``min(crest_vals)`` (the LOWER crest, i.e. both crests present
      -> ``min(left_crest, right_crest)``); only when no crest exists does it fall back to the local ``baseline``
      (median over ``150..260 nm``). The half-depth level is ``0.5 * (shoulder + basin)``. Crest-overshoot
      distinction: when the crests overshoot the surrounding background (``min(crest_vals) > baseline``) this
      crest-referenced half-depth sits ABOVE a local-baseline half-depth ``0.5 * (baseline + basin)``, so
      ``tau_densa_nm`` is a crest-referenced apparent width (e.g. basin 0, baseline 60, lower crest 100 -> crossing
      level 50, not 30). ``out['baseline']`` is always logged so the baseline-referenced variant can be recomputed.
      F-08 clarification note: whenever either crest exists, ``shoulder = min(crest_vals)`` (both crests present ->
      the lower crest, which exceeds the distant ``150..260 nm`` local baseline whenever dense shoulders overshoot);
      the local baseline is used directly as the shoulder ONLY when no crest is present.
    * ``edge_ramps_nm``: 10 %-90 % crest-to-basin transition width per flank (``nan`` if the flank is absent).
    * ``flank_z``: crest prominence above the basin in ``level_mad`` (``1.4826 * MAD``) units.
    """
    p = np.asarray(profile_1d, float).ravel()
    n = p.size
    lvl = float(level_mad)
    if not math.isfinite(lvl) or lvl <= 0:
        raise ValueError('level_mad must be finite and > 0')
    nan = float('nan')
    out: dict[str, Any] = {'basin_nm': nan, 'basin_value': nan, 'left_crest_nm': nan, 'right_crest_nm': nan,
                           'baseline': nan, 'shoulder': nan, 'tau_rail_nm': nan, 'tau_densa_nm': nan,
                           'edge_ramps_nm': (nan, nan), 'flank_z': (nan, nan), 'contrast_z': nan,
                           'half_width_lower_bound_nm': (nan, nan)}
    if n < 7 or not np.all(np.isfinite(p)):
        return out
    x = (np.arange(n) - (n - 1) / 2.0) * float(step_nm)
    core = np.flatnonzero(np.abs(x) <= CORE_WINDOW_NM + 1e-9)
    if not core.size:
        return out
    i0 = int(core[np.argmin(p[core])])
    bv = float(p[i0])
    out['basin_nm'], out['basin_value'] = float(x[i0]), bv
    bl = np.flatnonzero((np.abs(x) >= BASELINE_WINDOW_NM[0] - 1e-9) & (np.abs(x) <= BASELINE_WINDOW_NM[1] + 1e-9))
    baseline = float(np.median(p[bl])) if bl.size else float(np.median(p))
    out['baseline'] = baseline

    def crest(side: int):
        lo, hi = CREST_WINDOW_NM
        sel = (x * side >= lo - 1e-9) & (x * side <= hi + 1e-9)
        idx = np.flatnonzero(sel)
        idx = idx[idx < i0] if side < 0 else idx[idx > i0]
        if idx.size < 3:
            return None
        j = int(idx[np.argmax(p[idx])])
        if p[j] <= bv:
            return None                                        # no crest above the basin
        tol = 0.02 * (p[j] - bv)
        a = b = j
        while a - 1 >= idx[0] and p[a - 1] >= p[j] - tol:
            a -= 1
        while b + 1 <= idx[-1] and p[b + 1] >= p[j] - tol:
            b += 1
        outer_hit = a == idx[0] if side < 0 else b == idx[-1]
        inner_nb = b + 1 if side < 0 else a - 1                # next sample towards the basin (always exists)
        if outer_hit or p[inner_nb] >= p[j] - tol:
            return None                                        # monotone flank / step: not an interior crest
        return j, float(x[a:b + 1].mean()), float(p[j])

    cl, cr = crest(-1), crest(+1)
    ramps, zs, hw = [nan, nan], [nan, nan], [nan, nan]
    for k, (c, side) in enumerate(((cl, -1), (cr, +1))):
        if c is None:
            continue
        j, pos, cv = c
        amp = cv - bv
        walk = list(range(j, i0 + 1)) if side < 0 else list(range(j, i0 - 1, -1))   # crest -> basin
        x_hi = _crossing(p, x, walk, bv + 0.9 * amp, below=True)
        x_lo = _crossing(p, x, walk, bv + 0.1 * amp, below=True)
        ramps[k] = abs(x_lo - x_hi) if math.isfinite(x_hi) and math.isfinite(x_lo) else nan
        zs[k] = amp / lvl
        hw[k] = abs(pos - float(x[i0]))
    if cl is not None:
        out['left_crest_nm'] = cl[1]
    if cr is not None:
        out['right_crest_nm'] = cr[1]
    if cl is not None and cr is not None:
        out['tau_rail_nm'] = float(cr[1] - cl[1])
    crest_vals = [c[2] for c in (cl, cr) if c is not None]
    shoulder = min(crest_vals) if crest_vals else baseline   # F-08: lower crest when any crest exists, else baseline
    out['shoulder'] = float(shoulder)
    if shoulder > bv:
        half = 0.5 * (shoulder + bv)
        lstop = cl[0] if cl is not None else 0
        rstop = cr[0] if cr is not None else n - 1
        xl = _crossing(p, x, list(range(i0, lstop - 1, -1)), half, below=False)
        xr = _crossing(p, x, list(range(i0, rstop + 1)), half, below=False)
        if math.isfinite(xl) and math.isfinite(xr):
            out['tau_densa_nm'] = float(xr - xl)
        out['contrast_z'] = float((shoulder - bv) / lvl)
    else:
        out['contrast_z'] = 0.0
    out['edge_ramps_nm'] = (float(ramps[0]), float(ramps[1]))
    out['flank_z'] = (float(zs[0]), float(zs[1]))
    out['half_width_lower_bound_nm'] = (float(hw[0]), float(hw[1]))
    return out


def n_valid_flanks(meas: Mapping[str, Any], px_nm: float) -> int:
    ws = w_sharp_nm(px_nm)
    return sum(1 for r, z in zip(meas['edge_ramps_nm'], meas['flank_z'])
               if _isfin(r) and float(r) <= ws and _isfin(z) and float(z) >= Z_MIN_MAD)


# --------------------------------------------------------------------------------------------- skeleton sampling
_NB8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _skeletonize(mask: np.ndarray) -> np.ndarray:
    from skimage.morphology import skeletonize
    m = np.asarray(mask, bool)
    return skeletonize(m) if m.any() else np.zeros_like(m)


def _component_edges(pts_set: set[tuple[int, int]]) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """EVERY unique undirected 8-neighbour adjacency edge ``(p, q)`` (``p < q``) of one skeleton component (F-03,
    F-03-R2).

    No edge is pruned: orthogonal and diagonal neighbours are both kept, including the diagonals beside a T-junction
    or an L-corner that share an orthogonal corner pixel, so the edge set equals the independently enumerated
    8-connected adjacency set (``max(|dr|, |dc|) == 1``); true diagonal runs, every branch-junction edge and every
    cycle-closing edge are therefore part of ``L_res_skeleton_nm``."""
    edges = []
    for p in sorted(pts_set):
        for dr, dc in _NB8:
            q = (p[0] + dr, p[1] + dc)
            if q not in pts_set or not p < q:
                continue
            edges.append((p, q))
    return edges


def _order_edges_or_branches(pts_set: set[tuple[int, int]],
                             edges: Sequence[tuple[tuple[int, int], tuple[int, int]]]) -> list[np.ndarray]:
    """Deterministic DFS edge chains covering EVERY edge of one component exactly once (F-03).

    Starts at the smallest free endpoint (degree 1; the smallest pixel for a closed cycle), always follows the smallest
    unused edge and, when a chain is stuck, backtracks along the DFS stack to the most recent pixel with an unused edge
    (a branch junction / cycle vertex) and starts a new chain THERE, so the branch-entry edge and the cycle-closing
    edge stay inside a chain. An isolated pixel yields one single-point chain."""
    adj: dict[tuple[int, int], list[tuple[int, int]]] = {p: [] for p in pts_set}
    for p, q in edges:
        adj[p].append(q)
        adj[q].append(p)
    for p in adj:
        adj[p].sort()
    if not edges:
        return [np.asarray([min(pts_set)], float).reshape(-1, 2)]
    ends = sorted(p for p in pts_set if len(adj[p]) == 1)
    used: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    ptr = {p: 0 for p in adj}

    def next_free(p):
        nb = adj[p]
        while ptr[p] < len(nb) and (min(p, nb[ptr[p]]), max(p, nb[ptr[p]])) in used:
            ptr[p] += 1
        return nb[ptr[p]] if ptr[p] < len(nb) else None

    chains: list[np.ndarray] = []
    ends_set = set(ends)
    starts = ends + sorted(p for p in pts_set if p not in ends_set)
    si = 0
    while len(used) < len(edges):
        while next_free(starts[si]) is None:          # (defensive) next start with an unused edge
            si += 1
        stack = [starts[si]]
        cur = [starts[si]]
        while stack:
            p = cur[-1]
            q = next_free(p)
            if q is not None:
                used.add((min(p, q), max(p, q)))
                cur.append(q)
                stack.append(q)
                continue
            if len(cur) > 1:
                chains.append(np.asarray(cur, float).reshape(-1, 2))
            while stack and next_free(stack[-1]) is None:
                stack.pop()
            cur = [stack[-1]] if stack else []
    return chains


def _skeleton_graph(mask: np.ndarray) -> dict[str, Any]:
    """Skeleton, labelled components, complete 8-connected edge sets, DFS edge chains, per-component arc length (px)
    ``sum(hypot(q - p))`` over EVERY edge (branches and cycle-closing edges included, F-03) and free endpoints."""
    sk = _skeletonize(mask)
    lab, n = ndi.label(sk, structure=np.ones((3, 3), int))
    rc = np.argwhere(sk)
    labs = lab[sk]
    order_idx = np.argsort(labs, kind='stable')
    rc, labs = rc[order_idx], labs[order_idx]
    bounds = np.searchsorted(labs, np.arange(1, n + 2))
    chains, arcs, n_edges = [], [], []
    for b in range(n):
        pts_set = {(int(r), int(c)) for r, c in rc[bounds[b]:bounds[b + 1]]}
        edges = _component_edges(pts_set)
        chains.append(_order_edges_or_branches(pts_set, edges))
        arcs.append(float(math.fsum(math.hypot(q[0] - p[0], q[1] - p[1]) for p, q in edges)))
        n_edges.append(len(edges))
    deg = ndi.convolve(sk.astype(np.int32), np.ones((3, 3), np.int32), mode='constant') - 1
    end_rc = np.argwhere(sk & (deg <= 1))
    return {'skeleton': sk, 'labels': lab, 'n_components': int(n), 'chains': chains,
            'orders': [np.concatenate(c, axis=0) for c in chains], 'arc_px': arcs, 'n_edges': n_edges,
            'endpoints_rc': end_rc, 'endpoint_branch': lab[tuple(end_rc.T)] if len(end_rc) else np.zeros(0, int)}


def _sample_sites(graph: Mapping[str, Any], px_nm: float, step_nm: float) -> list[tuple[float, float, int]]:
    """Deterministic arc-step sites ``(row, col, branch_id)`` along every skeleton component, walking the DFS edge
    chains of ``_skeleton_graph`` (every edge once; F-03). The first pixel of a component is a site; ``cum`` resets at
    the start of each further chain (a junction / cycle vertex jump) and the branch-entry edge is then counted."""
    step_px = float(step_nm) / float(px_nm)
    out = []
    for b, chs in enumerate(graph['chains'], start=1):
        for ci, o in enumerate(chs):
            cum = 0.0
            for i, pt in enumerate(o):
                if i == 0:
                    if ci == 0:
                        out.append((float(pt[0]), float(pt[1]), b))
                    continue
                cum += float(np.hypot(*(pt - o[i - 1])))
                if cum >= step_px - 1e-9:
                    out.append((float(pt[0]), float(pt[1]), b))
                    cum = 0.0
    return out


def _unit_normal(angle: float) -> np.ndarray:
    n = np.array([math.sin(angle), math.cos(angle)])
    if n[0] < 0 or (n[0] == 0 and n[1] < 0):
        n = -n
    return n


def robust_summary(values: Iterable[Any], *, min_n: int = MIN_SITES_FOR_AGG) -> dict[str, Any]:
    """Median / IQR / raw MAD (nm). The primary aggregate is ``None`` below ``min_n`` sites; the descriptive values
    and the raw ``n_sites`` are always recorded."""
    v = np.asarray([float(x) for x in values if _isfin(x)], float)
    n = int(v.size)
    rec: dict[str, Any] = {'n_sites': n, 'min_sites_for_agg': int(min_n), 'aggregate_ok': bool(n >= min_n and n > 0),
                           'median_nm': None, 'iqr_nm': None, 'mad_nm': None, 'descriptive_median_nm': None,
                           'descriptive_iqr_nm': None, 'descriptive_mad_nm': None}
    if n:
        med = float(np.median(v))
        q = np.percentile(v, [25, 75])
        mad = float(np.median(np.abs(v - med)))
        rec.update(descriptive_median_nm=med, descriptive_iqr_nm=float(q[1] - q[0]), descriptive_mad_nm=mad)
        if rec['aggregate_ok']:
            rec.update(median_nm=med, iqr_nm=float(q[1] - q[0]), mad_nm=mad)
    return rec


# ------------------------------------------------------------------------------------------- no-silent-bridge guard
def assert_no_silent_bridge(base_mask: np.ndarray, diag_bridge_mask: np.ndarray | None,
                            evaluated_mask: np.ndarray) -> dict[str, Any]:
    """The evaluated mask must equal the base prediction exactly; a diagnostic bridge layer may exist but adds 0 px
    (and 0 nm) to ``L_res``. Raises ``ValueError`` on any silent bridge."""
    base = np.asarray(base_mask, bool)
    ev = np.asarray(evaluated_mask, bool)
    if base.shape != ev.shape:
        raise ValueError(f'evaluated mask shape {ev.shape} != base mask shape {base.shape}')
    n_diag = 0
    if diag_bridge_mask is not None:
        d = np.asarray(diag_bridge_mask, bool)
        if d.shape != base.shape:
            raise ValueError(f'bridge_diag_mask shape {d.shape} != base mask shape {base.shape}')
        n_diag = int(np.count_nonzero(d & ~base))
    if not np.array_equal(ev, base):
        added = ev & ~base
        via = int(np.count_nonzero(added & np.asarray(diag_bridge_mask, bool))) if diag_bridge_mask is not None else 0
        raise ValueError(f'silent bridge: evaluated mask differs from the base prediction ({int(added.sum())} px added, '
                         f'{via} from the diagnostic bridge layer, {int((base & ~ev).sum())} px removed); diagnostic '
                         f'bridges must add 0 px to L_res')
    return {'no_silent_bridge': True, 'evaluated_equals_base': True, 'bridge_diag_px': n_diag,
            'bridge_px_added_to_L_res': 0, 'bridge_nm_added_to_L_res': 0.0}


# ---------------------------------------------------------------------------------------- per-mask morphometry
def _site_context(img: np.ndarray, mask: np.ndarray, px_nm: float, step_nm: float, max_sites: int,
                  level_mad: float | None):
    graph = _skeleton_graph(mask)
    sites = _sample_sites(graph, px_nm, step_nm)
    if len(sites) > max_sites:
        sel = np.unique(np.linspace(0, len(sites) - 1, int(max_sites)).round().astype(int))
        sites = [sites[i] for i in sel]
    lvl = estimate_level_mad(img, mask, px_nm) if level_mad is None else float(level_mad)
    ang, coh = structure_angle_and_coherency(img, px_nm)
    return graph, sites, lvl, ang, coh


def _measure_site(img, r, c, nrm, px_nm, lvl, coh_val, shape, trs_crop_rows):
    h, w = shape
    p = np.array([r, c], float)
    dist_edge = float(min(r, c, h - 1 - r, w - 1 - c)) * px_nm
    trs = bool(trs_crop_rows > 0 and r >= h - trs_crop_rows)
    prof = line_profile_50nm(img, p, nrm, px_nm)
    meas = measure_profile_pair(prof, PROFILE_STEP_NM, lvl)
    periods = 0
    if float(px_nm) < X_TIER_MIN_NM_PER_PX and not trs and dist_edge >= X_FOV_EDGE_NM:
        tng = np.array([nrm[1], -nrm[0]])
        amp = 0.3 * lvl
        periods = max(consecutive_periods(line_profile_50nm(img, p, tng, px_nm), PROFILE_STEP_NM, min_amp=amp),
                      consecutive_periods(prof, PROFILE_STEP_NM, min_amp=amp))
    cls = classify_site_7class(px_nm=px_nm, dist_to_edge_nm=dist_edge, trs_excluded=trs, collagen_periods=periods,
                               edge_ramps_nm=meas['edge_ramps_nm'], flank_z=meas['flank_z'], coherency=coh_val)
    return cls, meas, dist_edge, periods


def measure_mask_morphometry(img: np.ndarray, mask: np.ndarray, px_nm: float, frame_id: str = '', *,
                             bridge_diag_mask: np.ndarray | None = None, trs_crop_rows: int = 0,
                             step_nm: float = ARC_STEP_NM, max_sites: int = 1500,
                             level_mad: float | None = None) -> dict[str, Any]:
    """Native-grid decoupled apparent 2D width on ``mask`` ONLY (``bridge_diag_mask`` never feeds a site or a width).

    Sites are sampled deterministically every ``step_nm`` along each skeleton component; the normal and coherency come
    from the structure tensor; each site gets an explicit 50 nm-wide profile, a collagen-periodicity check and an
    exhaustive 7-class label. ``tau_rail`` / ``tau_densa`` primary aggregates use ``M_dual`` sites only
    (``>= MIN_SITES_FOR_AGG``); the unfiltered ``M_dual + M_grazing`` comparator is always logged.
    """
    im = np.asarray(img, float)
    m = np.asarray(mask, bool)
    if im.shape != m.shape or im.ndim != 2:
        raise ValueError(f'img {im.shape} and mask {m.shape} must be equal 2D shapes')
    px = float(px_nm)
    nsb = assert_no_silent_bridge(m, bridge_diag_mask, m)       # widths are taken on the base mask itself
    graph, sites, lvl, ang, coh = _site_context(im, m, px, step_nm, max_sites, level_mad)
    counts = {k: 0 for k in SITE_CLASSES}
    recs: list[dict[str, Any]] = []
    for r, c, b in sites:
        ri, ci = int(round(r)), int(round(c))
        nrm = _unit_normal(float(ang[ri, ci]))
        cv = float(coh[ri, ci])
        cls, meas, dist_edge, periods = _measure_site(im, r, c, nrm, px, lvl, cv, im.shape, trs_crop_rows)
        counts[cls] += 1
        recs.append({'pts_rc': [r, c], 'normals': [float(nrm[0]), float(nrm[1])], 'branch_id': int(b),
                     'site_class': cls, 'tau_rail_nm': _f(meas['tau_rail_nm']),
                     'tau_densa_nm': _f(meas['tau_densa_nm']),
                     'edge_ramps_nm': [_f(v) for v in meas['edge_ramps_nm']],
                     'flank_z': [_f(v) for v in meas['flank_z']], 'coherency': cv, 'collagen_periods': int(periods),
                     'dist_to_edge_nm': dist_edge,
                     'half_width_lower_bound_nm': [_f(v) for v in meas['half_width_lower_bound_nm']]})
    n_total = len(recs)
    fr = {k: (counts[k] / n_total if n_total else 0.0) for k in SITE_CLASSES}

    def tau(key, classes, min_n=MIN_SITES_FOR_AGG):
        return robust_summary((s[key] for s in recs if s['site_class'] in classes), min_n=min_n)

    def single_hw(s):
        ws = w_sharp_nm(px)
        vals = [h for h, rr, z in zip(s['half_width_lower_bound_nm'], s['edge_ramps_nm'], s['flank_z'])
                if _isfin(h) and _isfin(rr) and rr <= ws and _isfin(z) and z >= Z_MIN_MAD]
        return vals[0] if vals else None

    return {'frame_id': str(frame_id), 'px_nm': px, 'tier_key': format_tier_key(px), 'w_sharp_nm': w_sharp_nm(px),
            'level_mad': lvl, 'profile_width_nm': PROFILE_WIDTH_NM, 'profile_half_nm': PROFILE_HALF_NM,
            'profile_step_nm': PROFILE_STEP_NM, 'arc_step_nm': float(step_nm), 'site_classes': list(SITE_CLASSES),
            'n_total_sites': n_total, 'site_counts': counts, 'site_fractions': fr,
            'm_grazing_excluded_frac': fr['M_grazing'],
            'tau_rail': tau('tau_rail_nm', ('M_dual',)), 'tau_densa': tau('tau_densa_nm', ('M_dual',)),
            'tau_rail_dual_plus_grazing_unfiltered': tau('tau_rail_nm', ('M_dual', 'M_grazing'), 0),
            'tau_densa_dual_plus_grazing_unfiltered': tau('tau_densa_nm', ('M_dual', 'M_grazing'), 0),
            'm_single_half_width_lower_bound': robust_summary(
                (single_hw(s) for s in recs if s['site_class'] == 'M_single')),
            'L_res_skeleton_nm': float(sum(graph['arc_px']) * px), 'n_branches': graph['n_components'],
            'no_silent_bridge': nsb, 'bridge_diag_used_for_sites': False, 'sites': recs,
            'claim_ceiling': DEC39_CLAIM_CEILING}


def stratify_sites_by_tier(frame_morph_records: Iterable[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]]
                           ) -> dict[str, Any]:
    """Exact 7-class counts, ``M_dual`` / ``M_grazing`` shares and pooled ``M_dual`` tau medians per pixel-size tier."""
    recs = list(frame_morph_records.values()) if isinstance(frame_morph_records, Mapping) else list(frame_morph_records)
    tiers: dict[str, dict[str, Any]] = {}
    pooled: dict[str, dict[str, list[float]]] = {}
    for r in recs:
        key = format_tier_key(r['px_nm'])
        t = tiers.setdefault(key, {'px_nm': float(r['px_nm']), 'n_frames': 0, 'frame_ids': [],
                                   'site_counts': {k: 0 for k in SITE_CLASSES}})
        t['n_frames'] += 1
        t['frame_ids'].append(r.get('frame_id', ''))
        for k in SITE_CLASSES:
            t['site_counts'][k] += int(r['site_counts'].get(k, 0))
        pl = pooled.setdefault(key, {'tau_rail_nm': [], 'tau_densa_nm': []})
        for s in r.get('sites', []):
            if s.get('site_class') == 'M_dual':
                for k in pl:
                    if _isfin(s.get(k)):
                        pl[k].append(float(s[k]))
    for key, t in tiers.items():
        n = sum(t['site_counts'].values())
        t['n_total_sites'] = n
        t['m_dual_share'] = t['site_counts']['M_dual'] / n if n else None
        t['m_grazing_share'] = t['site_counts']['M_grazing'] / n if n else None
        for k, name in (('tau_rail_nm', 'tau_rail'), ('tau_densa_nm', 'tau_densa')):
            t[name] = robust_summary(pooled[key][k])
    return {'tiers': dict(sorted(tiers.items(), key=lambda kv: kv[1]['px_nm'])), 'site_classes': list(SITE_CLASSES)}


# --------------------------------------------------------------------------------- DEC-41b concordance & controls
def _brush_thickness_along(brush: np.ndarray, p: np.ndarray, nrm: np.ndarray, px_nm: float,
                           match_nm: float = H1_2B_MATCH_NM) -> float:
    """Local perpendicular brush thickness (nm): length of the True run along the normal nearest the site, if that
    run comes within ``match_nm`` of it."""
    s = np.arange(-PROFILE_HALF_NM, PROFILE_HALF_NM + 1e-6, 1.0)
    rr = np.rint(p[0] + s / px_nm * nrm[0]).astype(int)
    cc = np.rint(p[1] + s / px_nm * nrm[1]).astype(int)
    ok = (rr >= 0) & (rr < brush.shape[0]) & (cc >= 0) & (cc < brush.shape[1])
    v = np.zeros(s.size, bool)
    v[ok] = brush[rr[ok], cc[ok]]
    if not v.any():
        return float('nan')
    lab, n = ndi.label(v)
    best, best_d = None, float('inf')
    for k in range(1, n + 1):
        idx = np.flatnonzero(lab == k)
        d = 0.0 if s[idx[0]] <= 0 <= s[idx[-1]] else float(min(abs(s[idx[0]]), abs(s[idx[-1]])))
        if d < best_d:
            best, best_d = idx, d
    if best is None or best_d > match_nm:
        return float('nan')
    return float(best.size * 1.0)


def _bias_summary(bias: np.ndarray) -> dict[str, Any]:
    b = bias[np.isfinite(bias)]
    if not b.size:
        return {'n_matched': 0, 'median_signed_bias_nm': None, 'mad_nm': None, 'iqr_nm': None}
    med = float(np.median(b))
    q = np.percentile(b, [25, 75])
    return {'n_matched': int(b.size), 'median_signed_bias_nm': med, 'mad_nm': float(np.median(np.abs(b - med))),
            'iqr_nm': float(q[1] - q[0])}


def compute_stroke_concordance(pred_morph: Mapping[str, Any], brush_mask: np.ndarray, px_nm: float) -> dict[str, Any]:
    """DEC-41b manual-vs-automated concordance on ``M_dual`` sites: median signed bias (``automated - brush``, nm),
    MAD and IQR for ``tau_rail`` and ``tau_densa``. Descriptive only (manual edge jitter is unavoidable)."""
    brush = np.asarray(brush_mask, bool)
    rows = [s for s in pred_morph.get('sites', []) if s.get('site_class') == 'M_dual']
    bw = np.array([_brush_thickness_along(brush, np.asarray(s['pts_rc'], float), np.asarray(s['normals'], float),
                                          px_nm) for s in rows], float)
    out: dict[str, Any] = {'definition': 'per M_dual site: automated apparent width - local perpendicular brush '
                                         'thickness (nm); median signed bias + MAD + IQR',
                           'n_m_dual_sites': len(rows), 'n_brush_matched': int(np.isfinite(bw).sum()),
                           'brush_thickness': robust_summary(bw, min_n=0), 'claim_ceiling': DEC39_CLAIM_CEILING}
    for key, name in (('tau_rail_nm', 'tau_rail'), ('tau_densa_nm', 'tau_densa')):
        a = np.array([float(s[key]) if _isfin(s.get(key)) else np.nan for s in rows], float)
        out[name] = _bias_summary(a - bw if rows else np.zeros(0))
    return out


def shifted_null_width_abstention(img: np.ndarray, pred_mask: np.ndarray, px_nm: float, *,
                                  shifts_nm: Sequence[float] = NULL_SHIFTS_NM, min_clear_nm: float = NULL_MIN_CLEAR_NM,
                                  step_nm: float = ARC_STEP_NM, max_sites: int = 1500,
                                  level_mad: float | None = None) -> dict[str, Any]:
    """Shift every predicted centre-line site by ``+-450 / 600 / 750 nm`` along its normal into background more than
    ``min_clear_nm`` from the mask, measure and classify there. Records ``null_m_dual_frac`` and
    ``null_abstained_frac`` (``X_* + M_grazing + M_low_contrast_or_unmeasurable``)."""
    im = np.asarray(img, float)
    m = np.asarray(pred_mask, bool)
    px = float(px_nm)
    graph, sites, lvl, ang, coh = _site_context(im, m, px, step_nm, max_sites, level_mad)
    clear = ndi.distance_transform_edt(~m) * px if m.any() else np.full(m.shape, np.inf)
    h, w = m.shape
    counts = {k: 0 for k in SITE_CLASSES}
    per_shift = {f'{float(s):g}': {k: 0 for k in SITE_CLASSES} for s in shifts_nm}
    for r, c, _b in sites:
        nrm = _unit_normal(float(ang[int(round(r)), int(round(c))]))
        for s in shifts_nm:
            for sign in (-1.0, 1.0):
                q = np.array([r, c]) + sign * float(s) / px * nrm
                qi, qj = int(round(q[0])), int(round(q[1]))
                if not (0 <= qi < h and 0 <= qj < w) or clear[qi, qj] <= min_clear_nm:
                    continue
                cls, _meas, _d, _p = _measure_site(im, float(q[0]), float(q[1]), nrm, px, lvl, float(coh[qi, qj]),
                                                   im.shape, 0)
                counts[cls] += 1
                per_shift[f'{float(s):g}'][cls] += 1
    n = sum(counts.values())
    abst = sum(counts[k] for k in ABSTAIN_CLASSES)
    return {'shifts_nm': [float(s) for s in shifts_nm], 'min_clear_nm': float(min_clear_nm), 'n_null_sites': n,
            'site_counts': counts, 'per_shift_counts': per_shift,
            'null_m_dual_frac': counts['M_dual'] / n if n else None,
            'null_m_single_frac': counts['M_single'] / n if n else None,
            'null_abstained_frac': abst / n if n else None}


# --------------------------------------------------------------------------- 6-class gaps & continuity interval
# F-01 (plan §4.2) operational thresholds of the biological gap criteria (prospective; never applied to the frozen
# e4a5388 summary_m4.json, which was produced at 03a49ff under the one-flank grazing proxy).
PSF_BOUND_NM = 30.0
ARTIFACT_EXTREME_FRAC = 0.5          # chord occupancy at the image intensity extremes (fold / tear / occlusion)
ARTIFACT_CHATTER_CV = 0.45           # std(diff(chord)) / robust image range (knife chatter banding)
ARTIFACT_TEAR_JUMP_FRAC = 0.6        # max |diff(chord)| / robust image range between 10 nm samples (sharp tear)
ORIENTATION_COS_MIN = 0.70           # |cos(local BM tangent, gap chord)| at BOTH endpoints (continuous orientation)
MEMBRANE_OFFSETS_NM = (100.0, 140.0, 180.0)   # parallel offset lines beside the BM core (adjacent cell membranes)
MEMBRANE_MODULATION_MIN = 0.2        # std(inside gap) / std(beyond the endpoints) on the offset lines
FILL_MODULATION_MIN = 0.25           # std(gap fill strip) / level_mad (excludes flat empty resin / tear voids)


def _endpoint_ramp_groups(endpoint_ramps_nm: Sequence[Any]) -> list[list[float]]:
    """Per-endpoint finite ramps: 4 values = ``(e0_left, e0_right, e1_left, e1_right)``; 2 values = one per endpoint."""
    r = list(endpoint_ramps_nm)
    if len(r) == 4:
        groups = [r[0:2], r[2:4]]
    elif len(r) == 2:
        groups = [r[0:1], r[1:2]]
    else:
        return []
    return [[float(v) for v in g if _isfin(v)] for g in groups]


def symmetric_widening_from_ramps(endpoint_ramps_nm: Sequence[Any], w_sharp: float) -> bool:
    """§4.2 grazing blur ramp on BOTH endpoints: ``min(r_left, r_right) > w_sharp`` at both endpoints OR mean ramp
    ``mean_end_0 > w_sharp and mean_end_1 > w_sharp``; a single asymmetric flank ramp is never symmetric widening."""
    g = _endpoint_ramp_groups(endpoint_ramps_nm)
    if len(g) != 2 or not all(g):
        return False
    ws = float(w_sharp)
    return bool(all(min(v) > ws for v in g) or all(sum(v) / len(v) > ws for v in g))


def abrupt_ends_from_ramps(endpoint_ramps_nm: Sequence[Any], psf_bound_nm: float = PSF_BOUND_NM) -> bool:
    """Abrupt termination proxy: both endpoints carry finite edge ramps with ``max(mean_end_0, mean_end_1) <= 2 *
    psf_bound_nm`` (the endpoint BM edges resolve within twice the PSF bound)."""
    g = _endpoint_ramp_groups(endpoint_ramps_nm)
    if len(g) != 2 or not all(g):
        return False
    return bool(max(sum(v) / len(v) for v in g) <= 2.0 * float(psf_bound_nm))


def classify_gap_6class(*, touches_fov: bool = False, artifact_flag: bool = False,
                        endpoint_ramps_nm: Sequence[float] = (), w_sharp: float = 10.0, monotonic_fade: bool = False,
                        decay_len_nm: float = 0.0, endpoint_sep_nm: float = float('inf'),
                        sharp_dual_flanks: bool = False, sbfsem_persist_slices: int | None = None,
                        l_fade_nm: float = L_FADE_NM, psf_bound_nm: float = PSF_BOUND_NM,
                        symmetric_widening: bool | None = None, fading_contrast: bool = True,
                        continuous_orientation: bool = True, adjacent_membranes_intact: bool = True,
                        abrupt_ends: bool = True, non_bm_tissue_fill: bool = True) -> str:
    """Exhaustive 6-class gap label in the frozen order ``G_fov -> G_artifact -> G_grazing -> G_fade -> G_candidate ->
    G_unresolved_other`` with the plan §4.2 biological criteria (F-01):

    * ``G_artifact``: fold / tear / chatter / extreme occlusion (``artifact_flag``, measured by ``_gap_features``).
    * ``G_grazing``: SYMMETRIC widening blur ramp at both endpoints (``symmetric_widening``; ``None`` derives it from
      ``endpoint_ramps_nm`` via ``symmetric_widening_from_ramps``) AND ``fading_contrast`` AND
      ``continuous_orientation`` (``orientation_cos >= 0.70``); one asymmetric flank ramp is never grazing.
    * ``G_fade``: monotone contrast decay over ``>= l_fade_nm`` AND ``adjacent_membranes_intact``.
    * ``G_candidate``: sharp dual flanks at both endpoints, separation beyond the PSF bound, ``abrupt_ends`` (within
      ``2 * psf_bound_nm``; ``_gap_features`` also requires the longitudinal dark-core drop, F-01-R2),
      ``non_bm_tissue_fill`` (no empty resin / tear void, no fold-dark occlusion, no intact BM core left in the image)
      and (when an SBF-SEM stack exists) persistence over >= 2 slices.

    The optional biological flags default permissively for direct unit calls; ``_gap_features`` measures every one
    of them on real images and ``extract_gaps_and_continuity`` always passes them explicitly."""
    if touches_fov:
        return 'G_fov'
    if artifact_flag:
        return 'G_artifact'
    sym = symmetric_widening_from_ramps(endpoint_ramps_nm, w_sharp) if symmetric_widening is None \
        else bool(symmetric_widening)
    if sym and bool(fading_contrast) and bool(continuous_orientation):
        return 'G_grazing'
    if monotonic_fade and _isfin(decay_len_nm) and float(decay_len_nm) >= float(l_fade_nm) \
            and bool(adjacent_membranes_intact):
        return 'G_fade'
    if sharp_dual_flanks and _isfin(endpoint_sep_nm) and float(endpoint_sep_nm) > float(psf_bound_nm) \
            and bool(abrupt_ends) and bool(non_bm_tissue_fill) \
            and (sbfsem_persist_slices is None or int(sbfsem_persist_slices) >= 2):
        return 'G_candidate'
    return 'G_unresolved_other'


def compute_continuity_interval(l_res: float, l_grazing: float, l_fade: float, l_other: float, l_candidate: float,
                                l_censored: float, *, tol: float = 1e-6) -> dict[str, Any]:
    """Exact length partition and ``[C_lo, C_hi] = [L_res / L_eval, (L_res + L_grazing + L_fade + L_other) / L_eval]``
    with ``L_eval = L_total - L_censored``; ``'NA'`` (both bounds ``None``) when ``L_eval <= 0``."""
    vals = dict(zip(GAP_LENGTH_KEYS, (l_res, l_grazing, l_fade, l_other, l_candidate, l_censored)))
    for k, v in vals.items():
        if not _isfin(v) or float(v) < 0.0:
            raise ValueError(f'{k} must be finite and >= 0, got {v!r}')
    vals = {k: float(v) for k, v in vals.items()}
    l_total = math.fsum(vals.values())
    l_eval = l_total - vals['L_censored']
    rec: dict[str, Any] = {**vals, 'L_total': l_total, 'L_eval': l_eval, 'tol': float(tol),
                           'length_partition_ok': bool(abs(math.fsum(vals.values()) - l_total)
                                                       <= tol * max(1.0, l_total))}
    if l_eval <= 0.0:
        rec.update(C_lo=None, C_hi=None, continuity_status='NA')
        return rec
    c_lo = vals['L_res'] / l_eval
    c_hi = (vals['L_res'] + vals['L_grazing'] + vals['L_fade'] + vals['L_other']) / l_eval
    c_lo, c_hi = min(max(c_lo, 0.0), 1.0), min(max(c_hi, 0.0), 1.0)
    rec.update(C_lo=c_lo, C_hi=c_hi, continuity_status='OK')
    if not 0.0 <= c_lo <= c_hi <= 1.0:
        raise ValueError(f'continuity interval violated: {c_lo} {c_hi}')
    return rec


def _fade(zs: Sequence[float]) -> tuple[bool, float]:
    """Monotone contrast decay from an endpoint into the gap; decay length = distance to half contrast."""
    z = [float(v) if _isfin(v) else 0.0 for v in zs]
    if len(z) < 2 or z[0] < Z_MIN_MAD:
        return False, 0.0
    thr = max(Z_MIN_MAD, 0.5 * z[0])
    k = next((i for i, v in enumerate(z) if v < thr), None)
    if k is None:
        return False, 0.0
    mono = all(z[i + 1] <= z[i] + 0.1 * z[0] for i in range(k))
    return bool(mono), float(k * ARC_STEP_NM)


def _image_stats(img: np.ndarray) -> dict[str, float]:
    """Global intensity extremes and robust ``p99 - p1`` range (subsampled) shared by every gap of one image."""
    x = np.asarray(img, float)
    lo, hi = float(np.nanmin(x)), float(np.nanmax(x))
    sub = x[::4, ::4] if x.size > 250_000 else x
    sub = sub[np.isfinite(sub)]
    dyn = float(np.percentile(sub, 99) - np.percentile(sub, 1)) if sub.size else 0.0
    if not dyn > 0:
        dyn = hi - lo if hi > lo else 0.0
    return {'lo': lo, 'hi': hi, 'dyn': dyn}


def _local_tangent(img: np.ndarray, p: np.ndarray, px: float) -> np.ndarray | None:
    """Local BM tangent (unit, row/col) at ``p`` from the structure tensor of a small crop (same sigma / window as
    ``structure_angle_and_coherency``)."""
    h, w = img.shape
    half = int(math.ceil(3.0 * (10.0 + 70.0) / px)) + 2
    r0, c0 = int(round(float(p[0]))), int(round(float(p[1])))
    ra, ca = max(0, r0 - half), max(0, c0 - half)
    crop = np.asarray(img[ra:min(h, r0 + half + 1), ca:min(w, c0 + half + 1)], float)
    if crop.shape[0] < 3 or crop.shape[1] < 3 or not np.all(np.isfinite(crop)):
        return None
    ang, _coh = structure_angle_and_coherency(crop, px)
    a = float(ang[min(r0 - ra, crop.shape[0] - 1), min(c0 - ca, crop.shape[1] - 1)])
    return np.array([math.cos(a), -math.sin(a)])          # perpendicular to the normal (sin a, cos a)


def _gap_features(img, a, b, px, lvl, trs_crop_rows, *, img_stats: Mapping[str, float] | None = None,
                  psf_bound_nm: float = PSF_BOUND_NM):
    """Measured §4.2 gap features (F-01): FOV contact, artifact evidence (non-finite / extreme occupancy / chatter /
    tear jump), endpoint ramps + symmetric widening, fading contrast, continuous orientation, monotone fade,
    adjacent-membrane integrity (parallel offset lines at ``|off|`` 100..180 nm), abrupt endpoint termination
    (F-01-R2: sharp transverse ramps AND a longitudinal dark-core contrast drop within ``2 * psf_bound_nm`` from each
    endpoint with a collapsed interior) and non-BM tissue fill (finite, modulated, not an extreme void, a core strip
    brighter than the endpoint dark-core ceiling and no persisting interior dark-core contrast)."""
    h, w = img.shape
    st = _image_stats(img) if img_stats is None else img_stats
    lo, hi, dyn = float(st['lo']), float(st['hi']), float(st['dyn'])
    v = b - a
    sep_px = float(np.hypot(*v))
    sep_nm = sep_px * px
    t = v / max(sep_px, 1e-12)
    nrm = np.array([-t[1], t[0]])
    ws = w_sharp_nm(px)

    def edge_nm(p):
        return float(min(p[0], p[1], h - 1 - p[0], w - 1 - p[1])) * px

    touches = any(edge_nm(p) < X_FOV_EDGE_NM or (trs_crop_rows > 0 and p[0] >= h - trs_crop_rows) for p in (a, b))
    ds = np.arange(0.0, sep_nm + 1e-6, ARC_STEP_NM)
    chord = a[None, :] + (ds / px)[:, None] * t[None, :]
    vals = map_coordinates(img, chord.T, order=1, mode='nearest')
    finite_chord = bool(np.all(np.isfinite(vals)))
    extreme_frac = float(np.mean((vals <= lo) | (vals >= hi))) if hi > lo and finite_chord else 0.0
    dv = np.abs(np.diff(vals)) if finite_chord and vals.size >= 2 else np.zeros(0)
    chatter_cv = float(np.std(np.diff(vals)) / dyn) if dyn > 0 and vals.size >= 3 and finite_chord else 0.0
    tear_jump = float(dv.max() / dyn) if dyn > 0 and dv.size else 0.0
    artifact = bool((not finite_chord) or extreme_frac >= ARTIFACT_EXTREME_FRAC
                    or chatter_cv >= ARTIFACT_CHATTER_CV or tear_jump >= ARTIFACT_TEAR_JUMP_FRAC)

    meas = [measure_profile_pair(line_profile_50nm(img, p, nrm, px), PROFILE_STEP_NM, lvl) for p in (a, b)]
    ramps = [*meas[0]['edge_ramps_nm'], *meas[1]['edge_ramps_nm']]
    sharp_dual = all(n_valid_flanks(m, px) == 2 for m in meas)
    sym = symmetric_widening_from_ramps(ramps, ws)
    groups = _endpoint_ramp_groups(ramps)
    mean_end = [float(sum(g) / len(g)) if g else None for g in groups] if groups else [None, None]
    ramp_abrupt = abrupt_ends_from_ramps(ramps, psf_bound_nm)    # transverse flank ramps only (F-01-R2: insufficient)

    # fading contrast: the dark-core contrast at the gap midpoint is below that of both endpoints
    z_end = [float(m['contrast_z']) if _isfin(m['contrast_z']) else 0.0 for m in meas]
    mid = (a + b) / 2.0
    z_mid_raw = measure_profile_pair(line_profile_50nm(img, mid, nrm, px), PROFILE_STEP_NM, lvl)['contrast_z']
    z_mid = float(z_mid_raw) if _isfin(z_mid_raw) else 0.0
    fading_contrast = bool(z_mid < min(z_end))

    # continuous orientation: local BM tangent at both endpoints aligned with the gap chord
    cos_v = []
    for p in (a, b):
        tg = _local_tangent(img, p, px)
        cos_v.append(abs(float(tg @ t)) if tg is not None else 0.0)
    orientation_cos = float(min(cos_v))
    continuous_orientation = bool(orientation_cos >= ORIENTATION_COS_MIN)

    fades, z_dirs = [], []
    for start, sgn in ((a, 1.0), (b, -1.0)):
        zs = [measure_profile_pair(line_profile_50nm(img, start + sgn * (d / px) * t, nrm, px), PROFILE_STEP_NM,
                                   lvl)['contrast_z'] for d in ds]
        fades.append(_fade(zs))
        z_dirs.append([float(z) if _isfin(z) else 0.0 for z in zs])
    mono = [d for f, d in fades if f]

    # F-01-R2 longitudinal BM termination (the transverse flank ramps stay sharp along an UNINTERRUPTED BM, so they
    # cannot show termination). z_gap = dark-core contrast sampled a -> b along the chord every ARC_STEP_NM; from EACH
    # endpoint (a forward along t, b backward along -t) it must drop below max(Z_MIN_MAD, 0.5 * z_end_i) within
    # 2 * psf_bound_nm, and the interior (20..80 % of the chord, else the sample nearest the centre) plus the midpoint
    # must stay collapsed below the dark-core persistence level max(Z_MIN_MAD, 0.5 * min(z_end)). An intact BM keeps
    # its full endpoint contrast across the chord and is rejected. The persistence level is endpoint-relative (the
    # same half-contrast rule as ``_fade``) because any modulated tissue fill (std >= FILL_MODULATION_MIN * lvl) yields
    # a few-MAD random-profile contrast_z, so a bare ``< Z_MIN_MAD`` interior test would reject every real fill.
    z_gap = np.asarray(z_dirs[0], float)
    int_sel = (ds >= 0.20 * sep_nm - 1e-9) & (ds <= 0.80 * sep_nm + 1e-9)
    if ds.size and not int_sel.any():
        int_sel = np.zeros(ds.size, bool)
        int_sel[int(np.argmin(np.abs(ds - 0.5 * sep_nm)))] = True
    z_int_med = float(np.median(z_gap[int_sel])) if int_sel.any() else z_mid
    endpoints_dark = bool(min(z_end) >= Z_MIN_MAD)
    core_z_thr = float(max(Z_MIN_MAD, 0.5 * min(z_end)))
    drop_nm: list[float | None] = []
    for z_e, z_dir in zip(z_end, z_dirs):
        thr_i = max(Z_MIN_MAD, 0.5 * z_e)
        k_drop = next((i for i, zv in enumerate(z_dir) if zv < thr_i), None)
        drop_nm.append(float(ds[k_drop]) if k_drop is not None else None)
    interior_core_intact = bool(endpoints_dark and (z_mid >= core_z_thr or z_int_med >= core_z_thr))
    longitudinal_abrupt = bool(endpoints_dark and not interior_core_intact
                               and all(d is not None and d <= 2.0 * float(psf_bound_nm) for d in drop_nm))
    abrupt = bool(ramp_abrupt and longitudinal_abrupt)

    # adjacent cell membranes: parallel offset lines outside the BM core, inside the gap vs beyond its endpoints
    s_nm = np.arange(-L_FADE_NM, sep_nm + L_FADE_NM + 1e-6, ARC_STEP_NM)
    inside = (s_nm > 0.0) & (s_nm < sep_nm)
    side_ok = []
    side_rec = []
    for sgn in (-1.0, 1.0):
        vin, vout = [], []
        for off in MEMBRANE_OFFSETS_NM:
            pts = a[None, :] + (s_nm / px)[:, None] * t[None, :] + (sgn * off / px) * nrm[None, :]
            vv = map_coordinates(img, pts.T, order=1, mode='nearest')
            vin.append(vv[inside])
            vout.append(vv[~inside])
        vin_a, vout_a = np.concatenate(vin), np.concatenate(vout)
        fin = bool(vin_a.size and np.all(np.isfinite(vin_a)) and np.all(np.isfinite(vout_a)))
        ext = float(np.mean((vin_a <= lo) | (vin_a >= hi))) if fin and hi > lo else 1.0
        sd_in = float(np.std(vin_a)) if fin else 0.0
        sd_out = float(np.std(vout_a)) if fin and vout_a.size else 0.0
        mod = bool(sd_in > 0 and (sd_in >= MEMBRANE_MODULATION_MIN * sd_out or sd_in >= FILL_MODULATION_MIN * lvl))
        cont = bool(fin and abs(float(np.median(vin_a)) - float(np.median(vout_a))) <= max(3.0 * lvl, 0.25 * dyn))
        side_ok.append(bool(fin and ext < ARTIFACT_EXTREME_FRAC and mod and cont))
        side_rec.append({'extreme_frac': ext, 'std_inside': sd_in, 'std_beyond': sd_out, 'continuous': cont})
    membranes_intact = bool(all(side_ok))

    # non-BM tissue fill: a 50 nm-wide strip over the interior 15..85 % of the chord
    along = np.arange(0.15 * sep_nm, 0.85 * sep_nm + 1e-6, px)
    across = np.arange(-PROFILE_WIDTH_NM / 2, PROFILE_WIDTH_NM / 2 + 1e-6, 6.0)
    if along.size:
        sp = (a[None, None, :] + (along / px)[:, None, None] * t[None, None, :]
              + (across / px)[None, :, None] * nrm[None, None, :]).reshape(-1, 2)
        fill = map_coordinates(img, sp.T, order=1, mode='nearest')
    else:
        fill = np.zeros(0)
    # F-01-R2 core-aware fill: a narrow +-8 nm core strip over the interior 25..75 % of the chord, centred on the
    # endpoint BM core (mean endpoint basin offset along the normal), must be BRIGHTER than a dark-core ceiling that
    # lies strictly above the endpoint BM basin and below the local tissue reference. The pre-R2 threshold
    # ``min(basins) - Z_MIN_MAD * lvl`` sat BELOW the dark core, so an intact BM accepted itself as "tissue".
    basin_off = [float(m['basin_nm']) for m in meas if _isfin(m['basin_nm'])]
    core_off_nm = float(np.mean(basin_off)) if basin_off else 0.0
    core_along = np.arange(0.25 * sep_nm, 0.75 * sep_nm + 1e-6, px)
    core_across = np.arange(-8.0, 8.0 + 1e-6, 4.0) + core_off_nm
    if core_along.size:
        cp = (a[None, None, :] + (core_along / px)[:, None, None] * t[None, None, :]
              + (core_across / px)[None, :, None] * nrm[None, None, :]).reshape(-1, 2)
        core_fill = map_coordinates(img, cp.T, order=1, mode='nearest')
    else:
        core_fill = np.zeros(0)
    basins = [float(m['basin_value']) for m in meas if _isfin(m['basin_value'])]
    # tissue reference per endpoint = min(shoulder, local baseline) (capped below the bright rails / shoulders)
    refs = [(float(m['basin_value']), min(float(m['shoulder']), float(m['baseline']))) for m in meas
            if _isfin(m['basin_value']) and _isfin(m['shoulder']) and _isfin(m['baseline'])
            and min(float(m['shoulder']), float(m['baseline'])) > float(m['basin_value'])]
    if refs:
        dark_core_ceil = min(max(bv for bv, _r in refs) + 0.5 * min(r - bv for bv, r in refs),
                             min(r for _bv, r in refs))
    elif basins:
        dark_core_ceil = max(basins) + Z_MIN_MAD * lvl
    else:
        dark_core_ceil = lo + 0.05 * dyn
    fill_ok = bool(fill.size and np.all(np.isfinite(fill)) and core_fill.size and np.all(np.isfinite(core_fill)))
    fill_med = float(np.median(fill)) if fill_ok else None
    core_mid_med = float(np.median(core_fill)) if fill_ok else None
    fill_mod = float(np.std(fill) / lvl) if fill_ok and lvl > 0 else 0.0
    fill_ext = float(np.mean((fill <= lo) | (fill >= hi))) if fill_ok and hi > lo else (0.0 if fill_ok else 1.0)
    non_bm_fill = bool(fill_ok and fill_ext < ARTIFACT_EXTREME_FRAC and fill_mod >= FILL_MODULATION_MIN
                       and core_mid_med > dark_core_ceil and not interior_core_intact)

    return {'touches_fov': bool(touches), 'artifact_flag': artifact, 'endpoint_ramps_nm': [_f(r) for r in ramps],
            'monotonic_fade': bool(mono), 'decay_len_nm': float(max(mono)) if mono else 0.0,
            'endpoint_sep_nm': sep_nm, 'sharp_dual_flanks': bool(sharp_dual),
            'symmetric_widening': bool(sym), 'fading_contrast': fading_contrast,
            'continuous_orientation': continuous_orientation, 'adjacent_membranes_intact': membranes_intact,
            'abrupt_ends': bool(abrupt), 'non_bm_tissue_fill': non_bm_fill,
            'measured': {'extreme_frac': extreme_frac, 'chatter_cv': chatter_cv, 'tear_jump_frac': tear_jump,
                         'mean_endpoint_ramp_nm': [_f(m) for m in mean_end], 'w_sharp_nm': ws,
                         'psf_bound_nm': float(psf_bound_nm), 'endpoint_contrast_z': z_end, 'mid_contrast_z': z_mid,
                         'orientation_cos': orientation_cos, 'membrane_sides': side_rec,
                         'fill_median': fill_med, 'fill_modulation_mad': fill_mod, 'fill_extreme_frac': fill_ext,
                         'ramp_abrupt': bool(ramp_abrupt), 'longitudinal_abrupt': longitudinal_abrupt,
                         'longitudinal_drop_nm': drop_nm, 'interior_contrast_z_median': z_int_med,
                         'core_collapse_z_threshold': core_z_thr, 'interior_core_intact': interior_core_intact,
                         'core_interior_median': core_mid_med, 'core_offset_nm': core_off_nm,
                         'dark_core_ceiling': float(dark_core_ceil)}}


GAP_FEATURE_KEYS = ('touches_fov', 'artifact_flag', 'endpoint_ramps_nm', 'monotonic_fade', 'decay_len_nm',
                    'endpoint_sep_nm', 'sharp_dual_flanks', 'symmetric_widening', 'fading_contrast',
                    'continuous_orientation', 'adjacent_membranes_intact', 'abrupt_ends', 'non_bm_tissue_fill')


def _partition(arc_nm: float, pairs: list[dict[str, Any]], min_gap_nm: float) -> dict[str, Any]:
    lengths = {k: 0.0 for k in GAP_LENGTH_KEYS}
    counts = {k: 0 for k in GAP_CLASSES}
    sub_n, sub_nm = 0, 0.0
    for g in pairs:
        if g['sep_nm'] < min_gap_nm:
            sub_n += 1
            sub_nm += g['sep_nm']
        else:
            counts[g['gap_class']] += 1
            lengths[GAP_CLASS_TO_LENGTH[g['gap_class']]] += g['sep_nm']
    lengths['L_res'] = arc_nm + sub_nm
    return {'min_gap_nm': float(min_gap_nm), 'gap_counts': counts, 'n_gaps': int(sum(counts.values())),
            'lengths_nm': lengths, 'continuity': compute_continuity_interval(*(lengths[k] for k in GAP_LENGTH_KEYS)),
            'subthreshold': {'threshold_nm': float(min_gap_nm), 'count': sub_n, 'total_nm': sub_nm,
                             'kept_in_L_res': True}}


def extract_gaps_and_continuity(img: np.ndarray, pred_mask: np.ndarray, px_nm: float, *,
                                bridge_diag_mask: np.ndarray | None = None, min_gap_nm: float = MIN_GAP_NM_PRIMARY,
                                secondary_gap_nm: float = MIN_GAP_NM_SECONDARY, trs_crop_rows: int = 0,
                                sbfsem_persist_slices: int | None = None,
                                level_mad: float | None = None) -> dict[str, Any]:
    """Skeleton arc of ``pred_mask`` is ``L_res``; free-endpoint pairs across components (greedy by separation,
    ``<= 400 nm``) are interruptions. Those ``>= min_gap_nm`` get a 6-class label and move their chord length into the
    matching ``L_*`` bucket; shorter ones stay inside ``L_res`` (count logged). The secondary ``50 nm`` threshold is
    reported in its own block. ``bridge_diag_mask`` never changes ``L_res`` (``no_silent_bridge``)."""
    im = np.asarray(img, float)
    m = np.asarray(pred_mask, bool)
    px = float(px_nm)
    nsb = assert_no_silent_bridge(m, bridge_diag_mask, m)
    lvl = estimate_level_mad(im, m, px) if level_mad is None else float(level_mad)
    graph = _skeleton_graph(m)
    arc_nm = float(sum(graph['arc_px']) * px)
    ends, eb = graph['endpoints_rc'].astype(float), graph['endpoint_branch']
    cands = []
    if len(ends) >= 2:
        for i, j in sorted(cKDTree(ends).query_pairs(MAX_GAP_PAIR_NM / px)):
            if eb[i] != eb[j]:
                cands.append((float(np.hypot(*(ends[i] - ends[j]))) * px, int(i), int(j)))
    cands.sort()
    used, pairs = set(), []
    lo_thr = min(float(min_gap_nm), float(secondary_gap_nm))
    stats = _image_stats(im) if cands else None
    for sep, i, j in cands:
        if i in used or j in used:
            continue
        used.update((i, j))
        rec: dict[str, Any] = {'a_rc': ends[i].tolist(), 'b_rc': ends[j].tolist(), 'branch_a': int(eb[i]),
                               'branch_b': int(eb[j]), 'sep_nm': sep, 'mid_rc': ((ends[i] + ends[j]) / 2).tolist()}
        if sep >= lo_thr:
            feats = _gap_features(im, ends[i], ends[j], px, lvl, trs_crop_rows, img_stats=stats)
            rec['features'] = feats
            rec['gap_class'] = classify_gap_6class(**{k: feats[k] for k in GAP_FEATURE_KEYS}, w_sharp=w_sharp_nm(px),
                                                   psf_bound_nm=PSF_BOUND_NM,
                                                   sbfsem_persist_slices=sbfsem_persist_slices)
        else:
            rec['gap_class'] = None
        pairs.append(rec)
    primary = _partition(arc_nm, pairs, float(min_gap_nm))
    secondary = _partition(arc_nm, pairs, float(secondary_gap_nm))
    return {'px_nm': px, 'min_gap_nm': float(min_gap_nm), 'secondary_gap_nm': float(secondary_gap_nm),
            'gap_classes': list(GAP_CLASSES), 'L_res_skeleton_nm': arc_nm, 'n_components': graph['n_components'],
            'n_endpoints': int(len(ends)), 'gap_counts': primary['gap_counts'], 'n_gaps': primary['n_gaps'],
            'lengths_nm': primary['lengths_nm'], 'continuity': primary['continuity'],
            'subthreshold': primary['subthreshold'],
            'gaps': [g for g in pairs if g['sep_nm'] >= float(min_gap_nm)],
            'secondary': secondary, 'no_silent_bridge': nsb, 'level_mad': lvl}


def synthetic_known_gap_recall(img: np.ndarray, mask: np.ndarray, px_nm: float, *, gap_nm: float = 75.0,
                               n_gaps: int = 10, seed: int = 41, min_spacing_nm: float = 600.0,
                               erase_image: bool = False) -> dict[str, Any]:
    """Splice ``n_gaps`` clean gaps of ``gap_nm`` (``>= 50 nm``) across high-confidence ``M_dual`` sites (``0`` inside
    each gap of the evaluated mask), then score ``extract_gaps_and_continuity``: recall (target ``>= 0.80``), the
    non-continuous fraction and ``false_bridge_rate = 1 - non-continuous fraction``. Per plan §4.2 (F-02) an inserted
    interruption counts as NON-continuous when it is classified ``G_candidate``, ``G_fade`` or ``G_unresolved_other``
    (never a continuous run); undetected, ``G_grazing``, ``G_artifact`` and ``G_fov`` insertions count as false
    bridges."""
    if float(gap_nm) < MIN_GAP_NM_SECONDARY:
        raise ValueError(f'gap_nm must be >= {MIN_GAP_NM_SECONDARY} nm')
    im = np.array(img, float, copy=True)
    m = np.asarray(mask, bool)
    px = float(px_nm)
    morph = measure_mask_morphometry(im, m, px)
    margin = X_FOV_EDGE_NM + float(gap_nm) + MAX_GAP_PAIR_NM / 2
    cands = [s for s in morph['sites'] if s['site_class'] == 'M_dual' and s['dist_to_edge_nm'] >= margin]
    rng = np.random.default_rng(seed)
    chosen: list[dict[str, Any]] = []
    for k in rng.permutation(len(cands)):
        s = cands[int(k)]
        p = np.asarray(s['pts_rc'], float)
        if all(np.hypot(*(p - np.asarray(c['pts_rc']))) * px >= min_spacing_nm for c in chosen):
            chosen.append(s)
        if len(chosen) >= n_gaps:
            break
    ev = m.copy()
    rr, cc = np.mgrid[0:m.shape[0], 0:m.shape[1]]
    bg_val = float(np.median(im[~m])) if (~m).any() else float(np.median(im))
    strips = []
    for s in chosen:
        p, n = np.asarray(s['pts_rc'], float), np.asarray(s['normals'], float)
        t = np.array([n[1], -n[0]])
        along = ((rr - p[0]) * t[0] + (cc - p[1]) * t[1]) * px
        across = ((rr - p[0]) * n[0] + (cc - p[1]) * n[1]) * px
        strip = (np.abs(along) <= gap_nm / 2) & (np.abs(across) <= 400.0)
        ev[strip] = False
        if erase_image:
            im[strip & (np.abs(across) <= 120.0)] = bg_val
        strips.append(strip)
    res = extract_gaps_and_continuity(im, ev, px)
    per = []
    for s, strip in zip(chosen, strips):
        p = np.asarray(s['pts_rc'], float)
        hit = [g for g in res['gaps'] if np.hypot(*(np.asarray(g['mid_rc']) - p)) * px <= gap_nm / 2 + 150.0]
        g = min(hit, key=lambda g: np.hypot(*(np.asarray(g['mid_rc']) - p))) if hit else None
        per.append({'site_rc': p.tolist(), 'detected': g is not None, 'gap_class': g['gap_class'] if g else None,
                    'sep_nm': g['sep_nm'] if g else None, 'eval_mask_zero_in_gap': bool(not ev[strip].any())})
    n = len(per)
    det = sum(q['detected'] for q in per)
    nonc = sum(q['gap_class'] in NONCONTINUOUS_GAP_CLASSES for q in per)
    return {'gap_nm': float(gap_nm), 'n_requested': int(n_gaps), 'n_inserted': n, 'seed': int(seed),
            'n_detected': int(det), 'recall': det / n if n else None,
            'noncontinuous_frac': nonc / n if n else None, 'false_bridge_rate': (n - nonc) / n if n else None,
            'recall_target': GAP_RECALL_TARGET, 'recall_ok': bool(n and det / n >= GAP_RECALL_TARGET),
            'false_bridge_max': FALSE_BRIDGE_MAX, 'noncontinuous_classes': list(NONCONTINUOUS_GAP_CLASSES),
            'per_gap': per, 'continuity': res['continuity'],
            'gap_counts': res['gap_counts'], 'erase_image': bool(erase_image)}


# ------------------------------------------------------------------ SF-09 brush correspondence & unrounded H1-2b
def _dual_arrays(morph: Mapping[str, Any]):
    rows = [s for s in morph.get('sites', []) if s.get('site_class') == 'M_dual'
            and _isfin(s.get('tau_rail_nm')) and _isfin(s.get('tau_densa_nm'))]
    pts = np.asarray([s['pts_rc'] for s in rows], float).reshape(-1, 2)
    return (pts, np.asarray([float(s['tau_rail_nm']) for s in rows], float),
            np.asarray([float(s['tau_densa_nm']) for s in rows], float),
            np.asarray([int(s.get('branch_id', 0)) for s in rows], int))


def _width_key(width_morphs: Mapping[Any, Any], w: float):
    for k in width_morphs:
        if float(k) == float(w):
            return k
    return None


def audit_brush_correspondence(width_morphs: Mapping[int | float, dict], px_nm: float, *,
                               match_nm: float = H1_2B_MATCH_NM, base_width: int | float = 90) -> dict[str, Any]:
    """Match each reference-width ``M_dual`` site to the nearest ``M_dual`` site of every brush width within
    ``match_nm`` (``cKDTree``) and report unrounded per-width medians, ``width_shift_nm = ptp(medians)`` and
    ``median_per_site_range_nm`` for ``tau_rail`` and ``tau_densa`` on sites matched at EVERY width, plus the ``SF-09``
    audit: collisions (one width-``w`` site claimed by several reference sites), branch switches (a matched site whose
    width-``w`` branch differs from the modal branch of its reference branch), attrition and per-width misses."""
    bk = _width_key(width_morphs, base_width)
    if bk is None:
        raise ValueError(f'base_width {base_width} not in {sorted(width_morphs)}')
    widths = sorted(width_morphs, key=float)
    px = float(px_nm)
    match_px = float(match_nm) / px
    pb, _, _, brb = _dual_arrays(width_morphs[bk])
    nb = int(len(pb))
    rail = np.full((len(widths), nb), np.nan)
    dens = np.full((len(widths), nb), np.nan)
    coll = sw = claims = 0
    missing: dict[str, int] = {}
    for wi, w in enumerate(widths):
        pw, tr, td, brw = _dual_arrays(width_morphs[w])
        if nb == 0:
            missing[f'{float(w):g}'] = 0
            continue
        if len(pw) == 0:
            missing[f'{float(w):g}'] = nb
            continue
        d, idx = cKDTree(pw).query(pb)
        ok = d <= match_px + 1e-9
        rail[wi, ok], dens[wi, ok] = tr[idx[ok]], td[idx[ok]]
        missing[f'{float(w):g}'] = int(nb - ok.sum())
        if w == bk:
            continue
        cl = idx[ok]
        claims += int(cl.size)
        coll += int(cl.size - np.unique(cl).size)
        for bb in np.unique(brb[ok]):
            got = brw[idx[ok & (brb == bb)]]
            vals, cnt = np.unique(got, return_counts=True)
            mode = vals[np.argmax(cnt)]
            sw += int(np.sum(got != mode))
    common = np.isfinite(rail).all(0) & np.isfinite(dens).all(0) if nb else np.zeros(0, bool)
    n_common = int(common.sum())

    def tau_block(arr):
        if not n_common:
            return {'per_width_median_nm': None, 'width_shift_nm': None, 'median_per_site_range_nm': None}
        med = np.median(arr[:, common], axis=1)
        return {'per_width_median_nm': {f'{float(w):g}': float(v) for w, v in zip(widths, med)},
                'width_shift_nm': float(np.ptp(med)),
                'median_per_site_range_nm': float(np.median(np.ptp(arr[:, common], axis=0)))}

    return {'widths_nm': [float(w) for w in widths], 'base_width_nm': float(bk), 'match_nm': float(match_nm),
            'widths_complete': {float(w) for w in widths} == {float(w) for w in H1_2B_WIDTHS_NM},
            'n_base_sites': nb, 'n_common': n_common, 'tau_rail': tau_block(rail), 'tau_densa': tau_block(dens),
            'collision_count': int(coll), 'collision_rate': coll / claims if claims else 0.0,
            'branch_switch_count': int(sw), 'branch_switch_rate': sw / claims if claims else 0.0,
            # F-07: undefined (None) without base-width M_dual sites, never a 0 / max(0, 1) "100 % attrition"
            'matched_site_attrition': (1.0 - n_common / nb) if nb else None, 'missing_sites_by_width': missing,
            'comparison': 'unrounded'}


def evaluate_h1_2b_unrounded(per_frame_audits: Mapping[str, dict], *, k_min: int = H1_2B_K_MIN,
                             max_shift_nm: float = H1_2B_MAX_SHIFT_NM,
                             min_common: int = MIN_SITES_FOR_AGG) -> dict[str, Any]:
    """One-shot ``H1-2b``: on eligible frames (``n_common >= min_common``, all 5 widths, finite shifts) every
    ``float(width_shift_nm) <= max_shift_nm`` compared UNROUNDED, separately for ``tau_rail`` and ``tau_densa``.
    ``FAIL`` if any eligible frame exceeds; else ``UNRESOLVED`` with fewer than ``k_min`` eligible frames; else
    ``PASS``. The human blind packet stays ``AWAITING_HUMAN_LOCK``."""
    if isinstance(k_min, bool) or not isinstance(k_min, int) or k_min < H1_2B_K_MIN:
        raise ValueError(f'k_min must be an integer >= {H1_2B_K_MIN} (reserved-pool integrity)')
    elig, inelig = [], {}
    for fid, a in sorted(per_frame_audits.items()):
        why = []
        if int(a.get('n_common', 0)) < int(min_common):
            why.append(f"n_common {a.get('n_common')} < {min_common}")
        if a.get('widths_complete') is not True:
            why.append('widths incomplete')
        for tk in ('tau_rail', 'tau_densa'):
            if not _isfin((a.get(tk) or {}).get('width_shift_nm')):
                why.append(f'{tk} shift missing')
        if why:
            inelig[fid] = why
        else:
            elig.append(fid)
    blocks = {}
    for tk in ('tau_rail', 'tau_densa'):
        shifts = {fid: float(per_frame_audits[fid][tk]['width_shift_nm']) for fid in elig}
        fails = sorted(fid for fid, v in shifts.items() if not v <= float(max_shift_nm))
        st = FAIL if fails else UNRESOLVED if len(elig) < k_min else PASS
        blocks[tk] = {'status': st, 'per_frame_shift_nm': shifts, 'failing_frames': fails,
                      'max_shift_nm_unrounded': max(shifts.values()) if shifts else None, 'n_eligible': len(elig)}
    sts = [blocks[t]['status'] for t in blocks]
    status = FAIL if FAIL in sts else UNRESOLVED if UNRESOLVED in sts else PASS
    return {'status': status, 'tau_rail': blocks['tau_rail'], 'tau_densa': blocks['tau_densa'],
            'n_frames': len(per_frame_audits), 'eligible_frames': elig, 'ineligible_frames': inelig,
            'k_min': int(k_min), 'max_shift_nm': float(max_shift_nm), 'min_common': int(min_common),
            'comparison': 'unrounded', 'human_blind_lock_status': AWAITING_HUMAN_LOCK,
            'claim_ceiling': DEC39_CLAIM_CEILING}


# ------------------------------------------------------------------------------------- DEC-41c.1 transparency logs
# Descriptive only: none of the helpers below changes the frozen H1-2b statistic (``width_shift_nm = ptp(medians)``),
# its eligibility rule or its PASS / FAIL / UNRESOLVED verdict.
H1_2B_SHIFT_STATISTIC = ('width_shift_nm = ptp(per_width_medians across 44/65/90/120/144 nm paired to base_width=90 nm '
                         'within 50.0 nm)')
H1_2B_INCONCLUSIVE_RULE = ('eligible frame: n_common >= 30 M_dual sites matched at ALL 5 widths + finite tau_rail / '
                           'tau_densa shifts (X_tier >= 12.13 nm/px excluded); any eligible frame > 5.0 nm unrounded -> '
                           'FAIL; else < k_min = 8 eligible frames -> UNRESOLVED (INCONCLUSIVE), never a PASS by skipping '
                           'frames; else PASS')
BRUSH_PIXEL_SETS = ('syn_brush', 'core_P', 'excluded_rim', 'unlabelled_U', 'lumen_N')


def max_abs_shift_vs_base(tau_block: Mapping[str, Any] | None, base_width_nm: float) -> float | None:
    """``max_w |median(w) - median(base)|`` from an ``audit_brush_correspondence`` tau block (``None`` when no common
    site exists). Logged beside, never instead of, the frozen ``width_shift_nm = ptp(medians)`` (which bounds it)."""
    med = (tau_block or {}).get('per_width_median_nm')
    if not med:
        return None
    bk = next((k for k in med if float(k) == float(base_width_nm)), None)
    if bk is None or not _isfin(med[bk]):
        return None
    vals = [abs(float(v) - float(med[bk])) for v in med.values() if _isfin(v)]
    return max(vals) if vals else None


def brush_pixel_sets(syn_brush: np.ndarray, tgt: np.ndarray) -> dict[str, np.ndarray]:
    """The 5 training-signal pixel sets of one synthetic brush + its ``eroded_rim_255`` target ``{0, 1, 255}``:
    ``syn_brush``, ``core_P`` (``tgt == 1``), ``excluded_rim`` (``brush & tgt == 255``), ``unlabelled_U``
    (``~brush & tgt == 255``) and ``lumen_N`` (``tgt == 0``)."""
    b = np.asarray(syn_brush, bool)
    t = np.asarray(tgt)
    if b.shape != t.shape:
        raise ValueError(f'brush {b.shape} and target {t.shape} differ')
    ign = t == 255
    return {'syn_brush': b, 'core_P': t == 1, 'excluded_rim': b & ign, 'unlabelled_U': ~b & ign, 'lumen_N': t == 0}


def _pair_key(a, b) -> str:
    return f'{float(a):g}_vs_{float(b):g}'


def compute_brush_manipulation_stats(per_frame: Mapping[str, Mapping[Any, tuple]], *,
                                     base_width: int | float = 90) -> dict[str, Any]:
    """Manipulation check of the synthetic brush widths. ``per_frame[fid][w] = (syn_brush, tgt)`` on ONE grid.
    Returns pooled (over frames) exact pixel counts of every ``BRUSH_PIXEL_SETS`` member per width and, for each
    width vs the base (``base_width`` if present, else the smallest width) and for the extreme pair (smallest vs
    largest width): ``n_sym_diff = |A ^ B|``, ``n_union``, ``n_base``, ``sym_diff_frac_of_union = |A ^ B| / max(|A | B|,
    1)`` and ``sym_diff_frac_of_base = |A ^ B| / max(|base|, 1)``. Every frame must hold the same widths."""
    fids = sorted(per_frame)
    if not fids:
        raise ValueError('no frames')
    widths = sorted(per_frame[fids[0]], key=float)
    if any(sorted(per_frame[f], key=float) != widths for f in fids):
        raise ValueError('every frame must hold the same brush widths')
    base = next((w for w in widths if float(w) == float(base_width)), widths[0])
    pairs = [(w, base) for w in widths if w != base]
    ext = (widths[0], widths[-1])
    if len(widths) > 1 and ext not in pairs and (ext[1], ext[0]) not in pairs:
        pairs.append(ext)
    counts = {k: {f'{float(w):g}': 0 for w in widths} for k in BRUSH_PIXEL_SETS}
    acc = {k: {_pair_key(a, b): [0, 0, 0] for a, b in pairs} for k in BRUSH_PIXEL_SETS}   # sym_diff, union, |b|
    n_px = 0
    for fid in fids:
        sets = {w: brush_pixel_sets(*per_frame[fid][w]) for w in widths}
        n_px += int(next(iter(sets.values()))['syn_brush'].size)
        for k in BRUSH_PIXEL_SETS:
            for w in widths:
                counts[k][f'{float(w):g}'] += int(sets[w][k].sum())
            for a, b in pairs:
                A, B = sets[a][k], sets[b][k]
                r = acc[k][_pair_key(a, b)]
                r[0] += int(np.count_nonzero(A ^ B))
                r[1] += int(np.count_nonzero(A | B))
                r[2] += int(B.sum())
    pairwise = {k: {pk: {'n_sym_diff': v[0], 'n_union': v[1], 'n_base': v[2],
                         'sym_diff_frac_of_union': v[0] / max(v[1], 1), 'sym_diff_frac_of_base': v[0] / max(v[2], 1)}
                    for pk, v in acc[k].items()} for k in BRUSH_PIXEL_SETS}
    return {'widths_nm': [float(w) for w in widths], 'base_width_nm': float(base),
            'extreme_pair': _pair_key(*ext) if len(widths) > 1 else None, 'frames': fids, 'n_pixels_pooled': n_px,
            'pixel_sets': list(BRUSH_PIXEL_SETS), 'counts_px': counts, 'pairwise': pairwise,
            'definitions': {'syn_brush': 'synthetic brush', 'core_P': 'tgt == 1 (eroded core, nnPU P)',
                            'excluded_rim': 'brush & tgt == 255', 'unlabelled_U': '~brush & tgt == 255',
                            'lumen_N': 'tgt == 0 (audited lumen bg0)'}}


def compute_mask_disagreement(masks_by_width: Mapping[Any, np.ndarray], *, base_width: int | float = 90) -> dict:
    """Predicted binary masks of ONE frame per brush width: ``pred_fg_frac`` per width and, vs the base mask
    (``base_width`` if present, else the smallest width), ``disagreement_frac = |M_w ^ M_base| / (H * W)`` and
    ``iou_vs_base = |M_w & M_base| / max(|M_w | M_base|, 1)`` (``1.0`` when both are empty)."""
    widths = sorted(masks_by_width, key=float)
    if not widths:
        raise ValueError('no masks')
    base = next((w for w in widths if float(w) == float(base_width)), widths[0])
    mb = np.asarray(masks_by_width[base], bool)
    out = {'base_width_nm': float(base), 'pred_fg_frac': {}, 'disagreement_frac_vs_base': {}, 'iou_vs_base': {}}
    for w in widths:
        m = np.asarray(masks_by_width[w], bool)
        if m.shape != mb.shape:
            raise ValueError(f'mask shape {m.shape} != base {mb.shape}')
        k = f'{float(w):g}'
        uni = int(np.count_nonzero(m | mb))
        out['pred_fg_frac'][k] = float(m.mean())
        out['disagreement_frac_vs_base'][k] = float(np.count_nonzero(m ^ mb)) / max(int(m.size), 1)
        out['iou_vs_base'][k] = float(np.count_nonzero(m & mb)) / uni if uni else 1.0
    return out


def summarize_mask_disagreement(per_frame: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Mean over frames of every ``compute_mask_disagreement`` field, plus the per-frame records."""
    fids = sorted(per_frame)
    mean: dict[str, dict[str, float]] = {}
    for fld in ('pred_fg_frac', 'disagreement_frac_vs_base', 'iou_vs_base'):
        keys = sorted({k for f in fids for k in per_frame[f][fld]}, key=float)
        mean[fld] = {k: float(np.mean([per_frame[f][fld][k] for f in fids if k in per_frame[f][fld]])) for k in keys}
    return {'n_frames': len(fids), 'mean': mean, 'per_frame': {f: dict(per_frame[f]) for f in fids}}


def _retention_row(sc: Mapping[str, int], n_total: int) -> dict[str, Any]:
    n = max(int(n_total), 1)
    abst = sum(int(sc.get(k, 0)) for k in ('X_collagen', 'M_grazing', 'M_low_contrast_or_unmeasurable'))
    return {'n_total_sites': int(n_total), 'n_m_dual': int(sc.get('M_dual', 0)),
            'm_dual_retention_frac': int(sc.get('M_dual', 0)) / n, 'abstained_frac': abst / n,
            'm_grazing_frac': int(sc.get('M_grazing', 0)) / n, 'site_counts': {k: int(sc.get(k, 0)) for k in SITE_CLASSES}}


def summarize_width_retention(site_counts: Mapping[str, Mapping[Any, Mapping[str, int]]],
                              audits: Mapping[str, Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """Per ``(fid, w)`` and pooled per width ``w``: ``n_total_sites``, ``n_m_dual``, ``m_dual_retention_frac =
    n_m_dual / max(n_total, 1)``, ``abstained_frac = (X_collagen + M_grazing + M_low_contrast_or_unmeasurable) /
    max(n_total, 1)``, ``m_grazing_frac``; with ``audits`` (``audit_brush_correspondence`` per fid) also
    ``common_of_m_dual_frac = n_common / n_m_dual`` and ``attrition = 1 - common_of_m_dual_frac``.
    ``site_counts[fid][w]`` is the 7-class count dict of that mask (``n_total`` = its sum).

    F-07: with ``n_m_dual == 0`` both ratios are UNDEFINED and recorded as ``None`` (rendered ``-``), never the
    ``0 / max(0, 1)`` "100 % attrition". ``n_common`` counts BASE-width sites while the denominator is the width-``w``
    ``M_dual`` count, so this is a descriptive per-width retention ratio, not the conditional matched-site attrition
    (that is ``audit_brush_correspondence``'s ``matched_site_attrition`` at the base width); many-to-one width-``w``
    correspondence collisions can push it above 1 (``common_exceeds_m_dual`` flags this; attrition then < 0)."""
    audits = audits or {}

    def ratios(row: dict[str, Any], n_common: int) -> None:
        row['n_common'] = int(n_common)
        if row['n_m_dual'] > 0:
            row['common_of_m_dual_frac'] = int(n_common) / row['n_m_dual']
            row['attrition'] = 1.0 - row['common_of_m_dual_frac']
            row['common_exceeds_m_dual'] = bool(int(n_common) > row['n_m_dual'])
        else:
            row['common_of_m_dual_frac'] = None
            row['attrition'] = None
            row['common_exceeds_m_dual'] = False
    per_fw: dict[str, dict[str, dict]] = {}
    pooled: dict[str, dict[str, int]] = {}
    for fid in sorted(site_counts):
        nc = (audits.get(fid) or {}).get('n_common')
        for w in sorted(site_counts[fid], key=float):
            sc = site_counts[fid][w]
            n_total = sum(int(sc.get(k, 0)) for k in SITE_CLASSES)
            row = _retention_row(sc, n_total)
            if nc is not None:
                ratios(row, int(nc))
            wk = f'{float(w):g}'
            per_fw.setdefault(fid, {})[wk] = row
            p = pooled.setdefault(wk, {**{k: 0 for k in SITE_CLASSES}, '_n_common': 0, '_has_common': 0})
            for k in SITE_CLASSES:
                p[k] += int(sc.get(k, 0))
            if nc is not None:
                p['_n_common'] += int(nc)
                p['_has_common'] = 1
    per_w = {}
    for wk in sorted(pooled, key=float):
        p = pooled[wk]
        sc = {k: p[k] for k in SITE_CLASSES}
        row = _retention_row(sc, sum(sc.values()))
        if p['_has_common']:
            ratios(row, p['_n_common'])
        per_w[wk] = row
    return {'per_width': per_w, 'per_frame_width': per_fw,
            'abstained_classes': ['X_collagen', 'M_grazing', 'M_low_contrast_or_unmeasurable'],
            'note': 'n_common counts base-width M_dual sites matched at EVERY width (SF-09); X_tier / X_fov are '
                    'excluded from the abstention numerator but stay in n_total_sites; common_of_m_dual_frac / '
                    'attrition divide by the width-w M_dual count (descriptive retention, not the base-width '
                    'conditional matched_site_attrition; > 1 / < 0 only through width-w correspondence collisions) '
                    'and are None (undefined) when n_m_dual == 0'}


# ------------------------------------------------------------------------------------------------ RD-06 summary
def _check_continuity(c: Mapping[str, Any], where: str, errs: list[str], tol: float = 1e-5) -> None:
    try:
        vals = [float(c[k]) for k in GAP_LENGTH_KEYS]
    except (KeyError, TypeError, ValueError):
        errs.append(f'{where}: missing / non-numeric length keys {list(GAP_LENGTH_KEYS)}')
        return
    if not all(math.isfinite(v) and v >= 0 for v in vals):
        errs.append(f'{where}: lengths must be finite and >= 0')
        return
    lt, le = c.get('L_total'), c.get('L_eval')
    if not _isfin(lt) or abs(math.fsum(vals) - float(lt)) > tol * max(1.0, float(lt)):
        errs.append(f'{where}: length partition sum {math.fsum(vals)} != L_total {lt}')
        return
    if not _isfin(le) or abs(float(le) - (float(lt) - float(c['L_censored']))) > tol * max(1.0, float(lt)):
        errs.append(f'{where}: L_eval != L_total - L_censored')
        return
    if float(le) <= 0:
        if c.get('C_lo') is not None or c.get('C_hi') is not None or c.get('continuity_status') != 'NA':
            errs.append(f'{where}: L_eval == 0 must give C_lo = C_hi = None and continuity_status NA')
        return
    lo, hi = c.get('C_lo'), c.get('C_hi')
    if not (_isfin(lo) and _isfin(hi)) or c.get('continuity_status') == 'NA':
        errs.append(f'{where}: C_lo / C_hi missing with L_eval > 0')
        return
    if abs(float(lo) - float(c['L_res']) / float(le)) > tol or \
            abs(float(hi) - (vals[0] + vals[1] + vals[2] + vals[3]) / float(le)) > tol:
        errs.append(f'{where}: C_lo / C_hi do not match the length partition')
    if not 0.0 <= float(lo) <= float(hi) <= 1.0:
        errs.append(f'{where}: need 0 <= C_lo <= C_hi <= 1')


def _is_count(v: Any) -> bool:
    """Strict non-bool ``int`` (JSON integer) site count."""
    return isinstance(v, int) and not isinstance(v, bool)


def _check_h1_2b_audit_counts(fid: Any, a: Mapping[str, Any], errs: list[str]) -> bool:
    """F-05-R2: integer site-count consistency of ONE correspondence audit; ``False`` (error logged) when impossible.

    ``n_base_sites`` / ``n_common`` are non-bool ints with ``0 <= n_common <= n_base_sites``; a common site needs a
    match at EVERY width, so ``n_common <= n_base_sites - max(missing_sites_by_width)``; ``n_common == 0`` admits no
    ``tau_rail`` / ``tau_densa`` ``width_shift_nm`` / ``per_width_median_nm``; a finite per-width median mapping must
    reproduce ``width_shift_nm == ptp(per_width_median_nm)`` (``<= 1e-9``)."""
    nb, nc = a.get('n_base_sites'), a.get('n_common')
    if not (_is_count(nb) and _is_count(nc) and 0 <= nc <= nb):
        errs.append(f'h1_2b.audits[{fid}]: n_common {nc!r} / n_base_sites {nb!r} must be non-bool ints with '
                    f'0 <= n_common <= n_base_sites')
        return False
    ok = True
    if 'missing_sites_by_width' in a:
        miss = a.get('missing_sites_by_width')
        if not isinstance(miss, Mapping) or not miss or not all(_is_count(v) and v >= 0 for v in miss.values()):
            errs.append(f'h1_2b.audits[{fid}]: missing_sites_by_width must be a non-empty mapping of non-negative ints')
            ok = False
        elif nc > nb - max(miss.values()):
            errs.append(f'h1_2b.audits[{fid}]: n_common {nc} > n_base_sites {nb} - max(missing_sites_by_width) '
                        f'{max(miss.values())}')
            ok = False
    for tk in ('tau_rail', 'tau_densa'):
        blk = a.get(tk)
        blk = blk if isinstance(blk, Mapping) else {}
        ws, pw = blk.get('width_shift_nm'), blk.get('per_width_median_nm')
        if nc == 0:
            if ws is not None or pw is not None:
                errs.append(f'h1_2b.audits[{fid}].{tk}: n_common == 0 admits no width_shift_nm / '
                            f'per_width_median_nm (got {ws!r} / {pw!r})')
                ok = False
        elif isinstance(pw, Mapping) and pw and all(_isfin(v) for v in pw.values()):
            ptp = float(np.ptp([float(v) for v in pw.values()]))
            if not _isfin(ws) or abs(float(ws) - ptp) > 1e-9:
                errs.append(f'h1_2b.audits[{fid}].{tk}.width_shift_nm {ws!r} != ptp(per_width_median_nm) {ptp}')
                ok = False
    return ok


def _check_h1_2b_audits(h: Mapping[str, Any], errs: list[str]) -> None:
    """F-05: recompute H1-2b eligibility and every recorded shift from ``h1_2b['audits']`` (no fabricated success).
    F-05-R2: called unconditionally (a missing ``audits`` mapping is an error) and every audit must pass
    ``_check_h1_2b_audit_counts``; an audit with impossible counts is never eligible."""
    audits = h.get('audits')
    if not isinstance(audits, Mapping):
        errs.append('h1_2b.audits must be a mapping')
        return
    if h.get('n_frames') != len(audits):
        errs.append(f"h1_2b.n_frames {h.get('n_frames')} != len(audits) {len(audits)}")
    mc = h.get('min_common')
    mc = int(mc) if isinstance(mc, int) and not isinstance(mc, bool) else MIN_SITES_FOR_AGG
    mx = float(h['max_shift_nm']) if _isfin(h.get('max_shift_nm')) else H1_2B_MAX_SHIFT_NM
    re_elig = []
    for fid, a in audits.items():
        if not isinstance(a, Mapping):
            errs.append(f'h1_2b.audits[{fid}] must be a mapping')
            continue
        if not _check_h1_2b_audit_counts(fid, a, errs):
            continue
        nc = int(a['n_common'])
        if nc >= mc and a.get('widths_complete') is True and \
                all(_isfin((a.get(tk) or {}).get('width_shift_nm')) for tk in ('tau_rail', 'tau_densa')):
            re_elig.append(fid)
    re_elig = sorted(re_elig)
    if list(h.get('eligible_frames') or []) != re_elig:
        errs.append(f"h1_2b.eligible_frames {h.get('eligible_frames')} != recomputed from audits {re_elig}")
    for tk in ('tau_rail', 'tau_densa'):
        b = h.get(tk) or {}
        sd = b.get('per_frame_shift_nm') or {}
        if not isinstance(sd, Mapping):
            errs.append(f'h1_2b.{tk}.per_frame_shift_nm must be a mapping')
            continue
        if len(sd) != len(re_elig) or b.get('n_eligible') != len(re_elig) or set(sd) != set(re_elig):
            errs.append(f'h1_2b.{tk}: per_frame_shift_nm keys {sorted(sd)} / n_eligible {b.get("n_eligible")} != '
                        f'audit-eligible frames {re_elig}')
            continue
        bad = [fid for fid in re_elig if not _isfin(sd[fid])
               or abs(float(sd[fid]) - float(audits[fid][tk]['width_shift_nm'])) > 1e-9]
        if bad:
            errs.append(f'h1_2b.{tk}: per_frame_shift_nm differs from audits width_shift_nm for {bad}')
            continue
        exp_fail = [fid for fid in re_elig if not float(sd[fid]) <= mx]
        if list(b.get('failing_frames') or []) != exp_fail:
            errs.append(f"h1_2b.{tk}.failing_frames {b.get('failing_frames')} != recomputed {exp_fail}")


def validate_summary_m4(s: Mapping[str, Any]) -> bool:
    """RD-06 invariants of ``summary_m4.json``; raises ``ValueError`` listing every violation."""
    errs: list[str] = []
    st = s.get('site_taxonomy') or {}
    if list(st.get('classes') or []) != list(SITE_CLASSES):
        errs.append(f'site_taxonomy.classes must be {list(SITE_CLASSES)} in order')
    sc = st.get('site_counts') or {}
    if set(sc) != set(SITE_CLASSES) or not all(isinstance(v, int) and v >= 0 for v in sc.values()):
        errs.append('site_taxonomy.site_counts must hold all 7 classes as non-negative integers')
    elif sum(sc.values()) != st.get('n_total_sites'):
        errs.append(f"site counts sum {sum(sc.values())} != n_total_sites {st.get('n_total_sites')}")
    elif st.get('n_total_sites') and 'site_fractions' in st:
        if abs(math.fsum(float(v) for v in st['site_fractions'].values()) - 1.0) > 1e-9:
            errs.append('site_fractions must sum to 1')
    gt = s.get('gap_taxonomy') or {}
    if list(gt.get('classes') or []) != list(GAP_CLASSES):
        errs.append(f'gap_taxonomy.classes must be {list(GAP_CLASSES)} in order')
    gc = gt.get('gap_counts') or {}
    if set(gc) != set(GAP_CLASSES) or not all(isinstance(v, int) and v >= 0 for v in gc.values()):
        errs.append('gap_taxonomy.gap_counts must hold all 6 classes as non-negative integers')
    cont = s.get('continuity')
    if not isinstance(cont, Mapping):
        errs.append('continuity block missing')
    else:
        _check_continuity(cont, 'continuity', errs)
    nsb = s.get('no_silent_bridge') or {}
    if nsb.get('no_silent_bridge') is not True or nsb.get('bridge_px_added_to_L_res') != 0:
        errs.append('no_silent_bridge must be True with 0 bridge px added to L_res')
    if s.get('profile_width_nm') != PROFILE_WIDTH_NM:
        errs.append('profile_width_nm must be the frozen 50.0')
    if s.get('claim_ceiling') != DEC39_CLAIM_CEILING:
        errs.append('claim_ceiling must be the DEC-39 apparent 2D width wording')
    h = s.get('h1_2b') or {}
    if h.get('comparison') != 'unrounded':
        errs.append("h1_2b.comparison must be 'unrounded'")
    if h.get('human_blind_lock_status') != AWAITING_HUMAN_LOCK:
        errs.append(f'h1_2b.human_blind_lock_status must be {AWAITING_HUMAN_LOCK}')
    if h.get('claim_ceiling') != DEC39_CLAIM_CEILING:
        errs.append('h1_2b.claim_ceiling must be the DEC-39 wording')
    k = h.get('k_min')
    if isinstance(k, bool) or not isinstance(k, int) or k < H1_2B_K_MIN:
        errs.append(f'h1_2b.k_min must be an integer >= {H1_2B_K_MIN}')
    if h.get('max_shift_nm') != H1_2B_MAX_SHIFT_NM or not isinstance(h.get('min_common'), int) \
            or h['min_common'] < MIN_SITES_FOR_AGG:
        errs.append('h1_2b frozen max_shift_nm 5.0 / min_common >= 30 violated')
    if h.get('status') not in (PASS, FAIL, UNRESOLVED):
        errs.append('h1_2b.status must be PASS / FAIL / UNRESOLVED')
    elif isinstance(k, int) and not isinstance(k, bool):
        for tk in ('tau_rail', 'tau_densa'):
            b = h.get(tk) or {}
            shifts = [float(v) for v in (b.get('per_frame_shift_nm') or {}).values()]
            exp = FAIL if any(not v <= H1_2B_MAX_SHIFT_NM for v in shifts) else \
                UNRESOLVED if len(shifts) < k else PASS
            if b.get('status') != exp:
                errs.append(f'h1_2b.{tk}.status {b.get("status")} != unrounded recomputation {exp}')
        sts = [(h.get(t) or {}).get('status') for t in ('tau_rail', 'tau_densa')]
        exp = FAIL if FAIL in sts else UNRESOLVED if UNRESOLVED in sts else PASS
        if h.get('status') != exp:
            errs.append(f"h1_2b.status {h.get('status')} != {exp}")
    _check_h1_2b_audits(h, errs)
    # F-02: the RD-06 real-tissue false-bridge acceptance (<= FALSE_BRIDGE_MAX) is enforced, not merely range-checked
    gi = s.get('gap_insertion')
    if not isinstance(gi, Mapping):
        errs.append('gap_insertion block missing (RD-06 false_bridge_rate <= 0.10 acceptance)')
    else:
        fb = gi.get('false_bridge_rate')
        if not (_isfin(fb) and 0.0 <= float(fb) <= FALSE_BRIDGE_MAX):
            errs.append(f'gap_insertion.false_bridge_rate {fb!r} must be finite and within [0, {FALSE_BRIDGE_MAX}]')
        if gi.get('ok') is not True:
            errs.append('gap_insertion.ok must be True')
    if errs:
        raise ValueError('; '.join(errs))
    return True
