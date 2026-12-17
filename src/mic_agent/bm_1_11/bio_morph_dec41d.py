# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""DEC-41d dual-modality biological concordance, irregularity triage and confounder-audited archetypes (0.0 GPU-h).

Original NumPy / SciPy code (MIT). Only the standard library, ``numpy``, ``scipy`` and the MIT sibling modules
``correspondence_audit`` (``CA``) and ``sbfsem_3d`` (``S3``) are imported; no ``torch`` / ``transformers`` /
``sklearn`` / ``timm`` / ``peft`` / ``ultralytics`` / ``bm3d`` / ``sam2`` / ``pilot_1_11`` dependency, and importing this
module makes zero ``import torch`` attempts (``S3`` resolves its optional PyTorch symbols lazily).

Sections
--------
1. TEM Goal 3: per-site summary statistics, unfiltered-site selection, matched-vs-unknown stratification against the
   raw brush (``cKDTree``, 50 nm), paired per-frame Bland-Altman + exact paired TOST, 1D Wasserstein distance.
2. TEM Goal 4: branch-wise three-point curvature (rad/um), robust ``z_thick`` focal thickening / thinning scores, and
   ranking of grazing / unresolved gaps by lamina-densa core contrast drop.
3. Goal 5: standardised 2D PCA (SVD), deterministic k-means++ (relabelled thin -> thick), bias-corrected Cramer's V,
   exact Hubert-Arabie ARI, ANOVA eta^2, and an honest confounder verdict.
4. SBF-SEM Goals 3-5 (single specimen, 7 slices ``0025..0031``): Part A descriptive concordance on the labelled
   ``0031`` validation half with spatial block-bootstrap CIs; Part B per-slice stability, axial persistence dropouts
   (qualitative continuity QC only, no 3D ground truth) and two labelled archetype audits, with the paired
   ``{50, 70}`` nm Z-pitch 3D-normal width (DEC-39, diagnostic only).

MAD convention: ``site_summary_stats`` / ``S3.robust_stats`` report the UNSCALED MAD ``median(|x - med|)``;
``compute_z_thick`` uses the scaled MAD ``1.4826 * median(|x - med|)``.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats as sps
from scipy.spatial import cKDTree

from . import correspondence_audit as CA
from . import sbfsem_3d as S3

# ================================================================================================ constants ==
DEFAULT_MATCH_NM = 50.0
DEFAULT_TOST_MARGIN_NM = 15.0
DEFAULT_Z_THICK_HIGH = 2.0
DEFAULT_Z_THICK_LOW = -1.5
DEFAULT_BLOCK_PX = 256
DEFAULT_BOOT_N = 500
DEFAULT_SEED = 42
TEM_ARCH_FEATURES = ('log_tau_densa_nm', 'log_tau_rail_nm', 'log_max_flank_ramp_nm', 'log1p_curvature_rad_per_um')
SBF_ARCH_FEATURES = ('log_in_plane_width_nm', 'log1p_lateral_drift_nm_per_slice', 'persistence_run_slices')

MAD_SCALE = 1.4826
UNFILTERED_SITE_CLASSES = ('M_dual', 'M_grazing')
CRAMERS_V_TRACKED = 0.30
PC_ETA2_TRACKED = 0.25
SILHOUETTE_MAX_N = 1500
SBF_PART_A_CAVEAT = ('n = 1 labelled SBF-SEM slice (0031 right half cols [2391, 4638)): descriptive spatial '
                     'block-bootstrap CI only, NEVER multi-frame TOST.')
SBF_PART_B_CAVEAT = ('single specimen Os80_IIb, 7 slices 0025..0031; only 0031 is labelled. Axial persistence and '
                     'slice-to-slice dropouts are qualitative continuity QC only (no 3D ground truth).')
DEC39_DISCLOSURES = (CA.DEC39_CLAIM_CEILING, S3.DEC39_DISCLOSURE)


# ================================================================================================ helpers ==
def _f(v: Any) -> float | None:
    """Finite float or ``None``."""
    if v is None:
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _aligned(vals: Any) -> np.ndarray:
    """1D float array aligned with ``vals`` (``nan`` for ``None`` / non-numeric entries)."""
    if isinstance(vals, np.ndarray) and vals.dtype.kind in 'fiub':
        return vals.astype(float).ravel()
    seq = list(vals)
    out = np.full(len(seq), np.nan)
    for i, v in enumerate(seq):
        x = _f(v)
        if x is not None:
            out[i] = x
    return out


def _finite(vals: Any) -> np.ndarray:
    a = _aligned(vals)
    return a[np.isfinite(a)]


def _quantiles(v: np.ndarray, qs: Sequence[float] = (50, 75, 95)) -> dict[str, float | None]:
    v = v[np.isfinite(v)]
    keys = {50: 'median', 75: 'q75', 95: 'q95', 25: 'q25', 5: 'q05'}
    if not len(v):
        return {keys.get(q, f'q{q}'): None for q in qs}
    return {keys.get(q, f'q{q}'): float(np.percentile(v, q)) for q in qs}


def _site_rc(site: Mapping[str, Any]) -> tuple[float, float]:
    p = site.get('pts_rc', site.get('rc'))
    if p is None or len(p) < 2:
        return math.nan, math.nan
    r, c = _f(p[0]), _f(p[1])
    return (math.nan if r is None else r), (math.nan if c is None else c)


def _sites_xy(sites: Sequence[Mapping[str, Any]]) -> np.ndarray:
    return np.asarray([_site_rc(s) for s in sites], float).reshape(-1, 2)


def _lookup(d: np.ndarray, pts: np.ndarray) -> np.ndarray:
    rc = np.clip(np.rint(np.asarray(pts, float)).astype(int), 0, np.array(d.shape) - 1)
    return d[rc[:, 0], rc[:, 1]]


def _hashable(v: Any) -> Any:
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and v != v:
        return '__nan__'
    if isinstance(v, (list, tuple, np.ndarray)):
        return tuple(_hashable(t) for t in v)
    return v


def _codes(x: Sequence[Any]) -> tuple[np.ndarray, int]:
    keys: dict[Any, int] = {}
    seq = list(x)
    out = np.empty(len(seq), np.int64)
    for i, v in enumerate(seq):
        out[i] = keys.setdefault(_hashable(v), len(keys))
    return out, len(keys)


def _contingency(a: Sequence[Any], b: Sequence[Any]) -> np.ndarray:
    ca, na = _codes(a)
    cb, nb = _codes(b)
    if len(ca) != len(cb):
        raise ValueError(f'length mismatch {len(ca)} != {len(cb)}')
    t = np.zeros((na, nb), np.int64)
    np.add.at(t, (ca, cb), 1)
    return t


def pearson_r2(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Squared Pearson correlation over finite pairs; ``None`` if ``n < 3`` or either side is constant."""
    a, b = _aligned(x), _aligned(y)
    if len(a) != len(b):
        raise ValueError(f'length mismatch {len(a)} != {len(b)}')
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return None
    a, b = a[ok], b[ok]
    if a.std() <= 1e-12 or b.std() <= 1e-12:
        return None
    r = float(np.corrcoef(a, b)[0, 1])
    return float(min(1.0, max(0.0, r * r))) if math.isfinite(r) else None


def _even_subsample(idx: np.ndarray, n: int) -> np.ndarray:
    """Deterministic equidistant subsample of ``idx`` to ``<= n`` entries (order preserved)."""
    idx = np.asarray(idx)
    if len(idx) <= n:
        return idx
    return idx[np.unique(np.linspace(0, len(idx) - 1, int(n)).round().astype(int))]


# ======================================================================================= 1. TEM Goal 3 ==
def site_summary_stats(vals: Sequence[float]) -> dict[str, Any]:
    """Median / mean / IQR / unscaled MAD / quartiles / ``iqr / median`` roughness over finite values."""
    v = _finite(vals)
    if not len(v):
        return {'n_sites': 0, 'median_nm': None, 'mean_nm': None, 'iqr_nm': None, 'mad_nm': None, 'q25_nm': None,
                'q75_nm': None, 'roughness_iqr_over_med': None}
    med = float(np.median(v))
    q25, q75 = (float(t) for t in np.percentile(v, (25, 75)))
    iqr = q75 - q25
    return {'n_sites': int(len(v)), 'median_nm': med, 'mean_nm': float(v.mean()), 'iqr_nm': iqr,
            'mad_nm': float(np.median(np.abs(v - med))), 'q25_nm': q25, 'q75_nm': q75,
            'roughness_iqr_over_med': (iqr / med) if med > 0 else None}


def max_flank_ramp_nm(site: Mapping[str, Any]) -> float:
    """Max over finite ``site['edge_ramps_nm']`` entries, else ``nan``."""
    ramps = site.get('edge_ramps_nm')
    v = _finite(() if ramps is None else ramps)
    return float(v.max()) if len(v) else math.nan


def filter_unfiltered_sites(sites: Sequence[Mapping[str, Any]], *,
                            require_tau_rail: bool = False) -> list[dict[str, Any]]:
    """Copies of ``M_dual`` / ``M_grazing`` sites with finite ``tau_densa_nm > 0``; with ``require_tau_rail`` also
    finite ``tau_rail_nm > 0`` and a finite ``max_flank_ramp_nm``. Every copy carries ``max_flank_ramp_nm`` (``nan``
    when no finite ramp) and keeps any attached key (e.g. ``curvature_rad_per_um``)."""
    out: list[dict[str, Any]] = []
    for s in sites:
        if s.get('site_class') not in UNFILTERED_SITE_CLASSES:
            continue
        td = _f(s.get('tau_densa_nm'))
        if td is None or td <= 0:
            continue
        ramp = max_flank_ramp_nm(s)
        if require_tau_rail:
            tr = _f(s.get('tau_rail_nm'))
            if tr is None or tr <= 0 or not math.isfinite(ramp):
                continue
        rec = dict(s)
        rec['max_flank_ramp_nm'] = ramp
        if 'curvature_rad_per_um' in s:
            rec['curvature_rad_per_um'] = s['curvature_rad_per_um']
        out.append(rec)
    return out


def stratify_matched_vs_unknown(c2_sites: Sequence[Mapping[str, Any]], rb_sites: Sequence[Mapping[str, Any]],
                                px_nm: float, match_nm: float = DEFAULT_MATCH_NM) -> dict[str, Any]:
    """Partition C2 sites into ``matched`` (nearest raw-brush site ``<= match_nm``) and ``c2_only_unknown``.

    ``c2_only_unknown`` sites are unpainted-U (not negatives): the brush is positive-unlabelled. Each returned site is
    a copy carrying ``nn_dist_nm`` (``inf`` when there is no brush site)."""
    n_c2, n_rb = len(c2_sites), len(rb_sites)
    if n_rb == 0 or n_c2 == 0:
        nn = np.full(n_c2, np.inf)
    else:
        rb = _sites_xy(rb_sites)
        rb = rb[np.all(np.isfinite(rb), 1)]
        c2 = _sites_xy(c2_sites)
        nn = np.full(n_c2, np.inf)
        ok = np.all(np.isfinite(c2), 1)
        if len(rb) and ok.any():
            nn[ok] = cKDTree(rb * float(px_nm)).query(c2[ok] * float(px_nm), k=1)[0]
    matched, unknown = [], []
    for s, d in zip(c2_sites, nn):
        rec = dict(s)
        rec['nn_dist_nm'] = float(d)
        (matched if d <= match_nm else unknown).append(rec)
    if n_rb == 0:
        unknown = [dict(s, nn_dist_nm=math.inf) for s in c2_sites]
        matched = []
    return {'match_nm': float(match_nm), 'px_nm': float(px_nm), 'n_c2_sites': n_c2, 'n_rb_sites': n_rb,
            'n_matched': len(matched), 'n_c2_only_unknown': len(unknown),
            'matched_frac': (len(matched) / n_c2) if n_c2 else None,
            'unpainted_u_frac': (len(unknown) / n_c2) if n_c2 else None,
            'nn_dist_nm': _quantiles(nn), 'matched': matched, 'c2_only_unknown': unknown,
            'note': 'c2_only_unknown = unpainted-U relative to the positive-unlabelled raw brush, never negatives'}


def paired_concordance_stats(c2_frame_vals: Sequence[float], rb_frame_vals: Sequence[float], *,
                             margin_nm: float = DEFAULT_TOST_MARGIN_NM) -> dict[str, Any]:
    """Per-frame paired C2 vs raw-brush concordance: bias, Bland-Altman LoA (asymptotic and exact-t), exact paired
    TOST at ``[-margin_nm, +margin_nm]``. Requires ``>= 2`` complete pairs."""
    a, b = _aligned(c2_frame_vals), _aligned(rb_frame_vals)
    if len(a) != len(b):
        raise ValueError(f'paired inputs differ in length: {len(a)} != {len(b)}')
    ok = np.isfinite(a) & np.isfinite(b)
    n = int(ok.sum())
    m = float(margin_nm)
    if n < 2:
        return {'valid': False, 'n_pairs': n, 'margin_nm': m, 'reason': 'needs >= 2 complete pairs (df = n - 1)',
                'equivalent_at_alpha_0_05': False}
    a, b = a[ok], b[ok]
    d = a - b
    df = n - 1
    mean = float(d.mean())
    sd = float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    t975 = float(sps.t.ppf(0.975, df))
    if se <= 1e-12:
        t_low = math.inf if mean > -m else -math.inf
        t_high = math.inf if mean < m else -math.inf
        p_low = 0.0 if mean > -m else 1.0
        p_high = 0.0 if mean < m else 1.0
        p_tost = 0.0 if abs(mean) < m else 1.0
        t_crit_90 = float(sps.t.ppf(0.95, df))
        ci90 = [mean, mean]
    else:
        t_low = (mean + m) / se
        t_high = (m - mean) / se
        p_low = float(1.0 - sps.t.cdf(t_low, df))
        p_high = float(1.0 - sps.t.cdf(t_high, df))
        p_tost = max(p_low, p_high)
        t_crit_90 = float(sps.t.ppf(0.95, df))
        ci90 = [mean - t_crit_90 * se, mean + t_crit_90 * se]
    return {'valid': True, 'n_pairs': n, 'df': df, 'margin_nm': m,
            'c2_median': float(np.median(a)), 'rb_median': float(np.median(b)),
            'c2_mean': float(a.mean()), 'rb_mean': float(b.mean()),
            'median_bias_nm': float(np.median(d)), 'mean_bias_nm': mean, 'sd_diff_nm': sd, 'se_diff_nm': se,
            'bland_altman': {'loa95_classic_nm': [mean - 1.96 * sd, mean + 1.96 * sd],
                             'loa95_exact_t_nm': [mean - t975 * sd, mean + t975 * sd], 't_0975_df': t975},
            'tost': {'t_low': t_low, 't_high': t_high, 'p_low': p_low, 'p_high': p_high, 'p_tost': p_tost,
                     't_crit_90': t_crit_90, 'ci90_mean_diff_nm': ci90,
                     'degenerate_zero_se': bool(se <= 1e-12)},
            'equivalent_at_alpha_0_05': bool(p_tost < 0.05)}


def wasserstein_1d_nm(a: Sequence[float], b: Sequence[float]) -> float | None:
    """1D earth mover's distance (nm) between finite values; ``None`` if either side is empty."""
    x, y = _finite(a), _finite(b)
    if not len(x) or not len(y):
        return None
    return float(sps.wasserstein_distance(x, y))


# ======================================================================================= 2. TEM Goal 4 ==
def compute_branch_curvature_rad_per_um(sites: Sequence[Mapping[str, Any]], px_nm: float, *, chord_step: int = 2,
                                        max_edge_nm: float = 50.0) -> np.ndarray:
    """Three-point (circumcircle) curvature in rad/um, aligned 1:1 with ``sites`` (``nan`` where invalid).

    Sites are grouped by ``branch_id`` in list order (branches are traced sequentially). For a branch of length
    ``L >= 3``, ``k = chord_step`` if ``L >= 2 k + 1`` else ``1``; at each interior index every step inside
    ``[i - k, i + k]`` must be ``<= max_edge_nm``; ``kappa = 4 * area / (a * b * c)`` (a circle of radius 0.5 um
    gives exactly 2.0 rad/um)."""
    n = len(sites)
    out = np.full(n, np.nan)
    if n == 0:
        return out
    pts_um = _sites_xy(sites) * float(px_nm) * 1e-3
    groups: dict[Any, list[int]] = {}
    for i, s in enumerate(sites):
        groups.setdefault(_hashable(s.get('branch_id', 0)), []).append(i)
    for idx_list in groups.values():
        L = len(idx_list)
        if L < 3:
            continue
        k = int(chord_step) if L >= 2 * int(chord_step) + 1 else 1
        k = max(1, k)
        if L < 2 * k + 1:
            continue
        idx = np.asarray(idx_list)
        p = pts_um[idx]
        step_nm = np.linalg.norm(np.diff(p, axis=0), axis=1) * 1e3
        bad = ~(step_nm <= float(max_edge_nm))
        cb = np.concatenate([[0], np.cumsum(bad)])
        i = np.arange(k, L - k)
        nbad = cb[i + k] - cb[i - k]
        p0, p1, p2 = p[i - k], p[i], p[i + k]
        a = np.linalg.norm(p1 - p0, axis=1)
        b = np.linalg.norm(p2 - p1, axis=1)
        c = np.linalg.norm(p2 - p0, axis=1)
        area = 0.5 * np.abs((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1])
                            - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0]))
        abc = a * b * c
        good = (nbad == 0) & np.isfinite(abc) & (abc > 1e-18)
        kap = np.full(len(i), np.nan)
        kap[good] = 4.0 * area[good] / abc[good]
        out[idx[i]] = kap
    return out


def compute_z_thick(vals: Sequence[float]) -> dict[str, Any]:
    """Robust focal-thickening score ``z = (x - median) / (1.4826 * MAD)``; invalid (all ``nan``) when fewer than 3
    finite values or the scaled MAD is ``<= 1e-9``."""
    v = _aligned(vals)
    fin = np.isfinite(v)
    nf = int(fin.sum())
    med = float(np.median(v[fin])) if nf else None
    smad = float(MAD_SCALE * np.median(np.abs(v[fin] - med))) if nf else None
    z = np.full(len(v), np.nan)
    if nf < 3 or smad is None or smad <= 1e-9:
        return {'z_thick': z, 'median_nm': med, 'scaled_mad_nm': smad, 'valid': False, 'n_thickening_gt_2': 0,
                'n_thinning_lt_neg1_5': 0, 'frac_thickening': None, 'frac_thinning': None}
    z[fin] = (v[fin] - med) / smad
    n_hi = int((z[fin] > DEFAULT_Z_THICK_HIGH).sum())
    n_lo = int((z[fin] < DEFAULT_Z_THICK_LOW).sum())
    return {'z_thick': z, 'median_nm': med, 'scaled_mad_nm': smad, 'valid': True, 'n_thickening_gt_2': n_hi,
            'n_thinning_lt_neg1_5': n_lo, 'frac_thickening': n_hi / nf, 'frac_thinning': n_lo / nf}


def sample_disk_mean(img_norm: np.ndarray, rc: Sequence[float], radius_px: float) -> float:
    """Mean of finite pixels inside the disk of ``radius_px`` around ``rc``, clipped to the image (``nan`` if empty)."""
    im = np.asarray(img_norm)
    r0, c0, rad = _f(rc[0]), _f(rc[1]), _f(radius_px)
    if r0 is None or c0 is None or rad is None or rad < 0:
        return math.nan
    h, w = im.shape[:2]
    rlo, rhi = max(0, int(math.floor(r0 - rad))), min(h - 1, int(math.ceil(r0 + rad)))
    clo, chi = max(0, int(math.floor(c0 - rad))), min(w - 1, int(math.ceil(c0 + rad)))
    if rlo > rhi or clo > chi:
        return math.nan
    rr, cc = np.mgrid[rlo:rhi + 1, clo:chi + 1]
    m = (rr - r0) ** 2 + (cc - c0) ** 2 <= rad * rad
    v = np.asarray(im[rlo:rhi + 1, clo:chi + 1][m], float)
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else math.nan


def rank_gaps_by_contrast_drop(gaps: Sequence[Mapping[str, Any]], img_norm: np.ndarray, px_nm: float, *,
                               radius_nm: float = 12.0,
                               classes: Sequence[str] = ('G_grazing', 'G_unresolved_other')) -> dict[str, Any]:
    """Rank gaps by ``core_contrast_drop_mad = mid - 0.5 * (a + b)`` (MAD units). The lamina densa core is negative
    in the MAD-normalised image, so a positive drop means the core brightens / attenuates at the gap relative to the
    flanking BM ends."""
    cls = set(classes)
    sel = [g for g in gaps if g.get('gap_class') in cls]
    r_px = max(1.0, float(radius_nm) / float(px_nm))
    rows: list[dict[str, Any]] = []
    for g in sel:
        a_rc, b_rc = g.get('a_rc'), g.get('b_rc')
        if a_rc is None or b_rc is None:
            continue
        mid = g.get('mid_rc')
        if mid is None:
            mid = [(float(a_rc[0]) + float(b_rc[0])) / 2.0, (float(a_rc[1]) + float(b_rc[1])) / 2.0]
        a_val = sample_disk_mean(img_norm, a_rc, r_px)
        b_val = sample_disk_mean(img_norm, b_rc, r_px)
        mid_val = sample_disk_mean(img_norm, mid, r_px)
        drop = float(mid_val - 0.5 * (a_val + b_val))
        if not math.isfinite(drop):
            continue
        rows.append({'frame_id': g.get('frame_id'), 'gap_class': g.get('gap_class'), 'sep_nm': _f(g.get('sep_nm')),
                     'decay_len_nm': _f(g.get('decay_len_nm')), 'mid_rc': [float(mid[0]), float(mid[1])],
                     'a_val_mad': a_val, 'b_val_mad': b_val, 'mid_val_mad': mid_val,
                     'core_contrast_drop_mad': drop})
    rows.sort(key=lambda r: -r['core_contrast_drop_mad'])
    drops = np.asarray([r['core_contrast_drop_mad'] for r in rows], float)
    keys = ('frame_id', 'gap_class', 'sep_nm', 'decay_len_nm', 'mid_rc', 'core_contrast_drop_mad')
    summary = ({'median': float(np.median(drops)), 'q25': float(np.percentile(drops, 25)),
                'q75': float(np.percentile(drops, 75)), 'max': float(drops.max()),
                'n_positive_drop': int((drops > 0).sum())} if len(drops) else
               {'median': None, 'q25': None, 'q75': None, 'max': None, 'n_positive_drop': 0})
    return {'classes': list(classes), 'radius_nm': float(radius_nm), 'radius_px': r_px, 'n_candidates': len(sel),
            'n_evaluated': len(rows), 'ranked': rows, 'top_10': [{k: r[k] for k in keys} for r in rows[:10]],
            'summary': summary,
            'sign_convention': 'positive = lamina-densa core brighter (attenuated) at gap midpoint vs flanking ends'}


# ============================================================================================ 3. Goal 5 ==
def pca_2d_svd(X: np.ndarray) -> dict[str, Any]:
    """Z-scored PCA on finite rows (column std ``<= 1e-12 -> 1``) by thin SVD; each component's max-abs loading is
    made non-negative so signs are deterministic. ``X_std`` and ``row_mask`` are returned for downstream use."""
    x = np.asarray(X, float)
    if x.ndim == 1:
        x = x[:, None]
    mask = np.all(np.isfinite(x), axis=1)
    xf = x[mask]
    n, d = xf.shape
    if n < 2 or d < 1:
        return {'valid': False, 'n_rows': int(n), 'row_mask': mask, 'scores_2d': np.zeros((n, 0)),
                'components_2d': np.zeros((0, d)), 'explained_variance_ratio': [], 'mean': None, 'scale': None,
                'X_std': np.zeros((n, d))}
    mean = xf.mean(0)
    scale = xf.std(0)
    scale = np.where(scale <= 1e-12, 1.0, scale)
    z = (xf - mean) / scale
    _, s, vt = np.linalg.svd(z, full_matrices=False)
    var = s ** 2
    evr = var / var.sum() if var.sum() > 0 else np.zeros_like(var)
    nc = min(2, vt.shape[0])
    comps = vt[:nc].copy()
    for j in range(nc):
        if comps[j, int(np.argmax(np.abs(comps[j])))] < 0:
            comps[j] *= -1.0
    return {'valid': True, 'n_rows': int(n), 'row_mask': mask, 'scores_2d': z @ comps.T, 'components_2d': comps,
            'explained_variance_ratio': [float(t) for t in evr[:nc]], 'mean': mean, 'scale': scale, 'X_std': z}


def _sqdist(x: np.ndarray, c: np.ndarray) -> np.ndarray:
    return ((x[:, None, :] - c[None, :, :]) ** 2).sum(-1)


def _kmeanspp(x: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = len(x)
    c = np.empty((k, x.shape[1]))
    c[0] = x[int(rng.integers(n))]
    d2 = ((x - c[0]) ** 2).sum(1)
    for j in range(1, k):
        tot = float(d2.sum())
        idx = int(rng.integers(n)) if not (tot > 0 and math.isfinite(tot)) else int(rng.choice(n, p=d2 / tot))
        c[j] = x[idx]
        d2 = np.minimum(d2, ((x - c[j]) ** 2).sum(1))
    return c


def _silhouette_subsample(x: np.ndarray, labels: np.ndarray, max_n: int = SILHOUETTE_MAX_N) -> float | None:
    """Exact silhouette on ``<= max_n`` equidistant rows (deterministic)."""
    n = len(x)
    if n < 3:
        return None
    idx = np.unique(np.linspace(0, n - 1, min(n, max_n)).round().astype(int))
    xs, ls = x[idx], labels[idx]
    uniq = np.unique(ls)
    if len(uniq) < 2:
        return None
    sq = (xs ** 2).sum(1)
    dist = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2.0 * (xs @ xs.T), 0.0))
    li = np.searchsorted(uniq, ls)
    cnt = np.bincount(li, minlength=len(uniq)).astype(float)
    sums = np.stack([dist[:, li == j].sum(1) for j in range(len(uniq))], 1)
    own_cnt = cnt[li]
    a = np.where(own_cnt > 1, sums[np.arange(len(xs)), li] / np.maximum(own_cnt - 1, 1), 0.0)
    other = sums / cnt[None, :]
    other[np.arange(len(xs)), li] = np.inf
    b = other.min(1)
    den = np.maximum(a, b)
    s = np.where((own_cnt > 1) & (den > 0), (b - a) / np.where(den > 0, den, 1.0), 0.0)
    return float(s.mean())


def kmeans_deterministic(X_std: np.ndarray, k: int, *, seed: int = DEFAULT_SEED, n_init: int = 10,
                         max_iter: int = 100) -> dict[str, Any]:
    """Seeded k-means++ / Lloyd with empty-cluster re-seeding (farthest point), best of ``n_init`` by inertia.
    Clusters are relabelled ``0..k-1`` by ascending mean of ``X_std[:, 0]`` (cluster 0 = thinnest)."""
    x = np.asarray(X_std, float)
    if x.ndim == 1:
        x = x[:, None]
    n = len(x)
    k = int(k)
    if k < 1 or n < k or not np.all(np.isfinite(x)):
        return {'valid': False, 'k': k, 'n': int(n), 'reason': 'needs n >= k >= 1 and all-finite X_std'}
    rng = np.random.default_rng(seed)
    best: tuple[float, np.ndarray, np.ndarray, int] | None = None
    for _ in range(max(1, int(n_init))):
        c = _kmeanspp(x, k, rng)
        n_iter = 0
        for it in range(max(1, int(max_iter))):
            n_iter = it + 1
            dmat = _sqdist(x, c)
            lab = dmat.argmin(1)
            cnt = np.bincount(lab, minlength=k)
            new_c = c.copy()
            for j in range(k):
                if cnt[j] > 0:
                    new_c[j] = x[lab == j].mean(0)
            empties = np.flatnonzero(cnt == 0)
            if len(empties):
                dmin = dmat[np.arange(n), lab].copy()
                for j in empties:
                    far = int(np.argmax(dmin))
                    new_c[j] = x[far]
                    dmin[far] = -1.0
            shift = float(np.abs(new_c - c).max())
            c = new_c
            if shift <= 1e-10 and not len(empties):
                break
        dmat = _sqdist(x, c)
        lab = dmat.argmin(1)
        inertia = float(dmat[np.arange(n), lab].sum())
        if best is None or inertia < best[0] - 1e-12:
            best = (inertia, c.copy(), lab.copy(), n_iter)
    assert best is not None
    inertia, c, lab, n_iter = best
    key = np.array([x[lab == j, 0].mean() if np.any(lab == j) else c[j, 0] for j in range(k)])
    order = np.argsort(key, kind='stable')
    remap = np.empty(k, np.int64)
    remap[order] = np.arange(k)
    labels = remap[lab]
    cent = c[order]
    return {'valid': True, 'k': k, 'n': int(n), 'seed': int(seed), 'n_init': int(n_init), 'labels': labels,
            'centroids': cent, 'inertia': inertia, 'n_iter_best': int(n_iter),
            'cluster_sizes': [int(t) for t in np.bincount(labels, minlength=k)],
            'silhouette_approx': _silhouette_subsample(x, labels),
            'silhouette_method': f'exact silhouette on <= {SILHOUETTE_MAX_N} equidistant rows',
            'relabel_rule': 'clusters ordered by ascending mean of X_std[:, 0] (cluster 0 = thinnest)'}


def cramers_v_bias_corrected(x: Sequence[Any], y: Sequence[Any]) -> float:
    """Bias-corrected Cramer's V (Bergsma 2013), clamped to ``[0, 1]``; ``0.0`` for degenerate tables."""
    t = _contingency(x, y).astype(float)
    n = float(t.sum())
    r, k = t.shape
    if n < 2 or r < 2 or k < 2:
        return 0.0
    e = np.outer(t.sum(1), t.sum(0)) / n
    nz = e > 0
    chi2 = float((((t - e) ** 2)[nz] / e[nz]).sum())
    phi2 = chi2 / n
    phi2c = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
    rc = r - (r - 1) ** 2 / (n - 1)
    kc = k - (k - 1) ** 2 / (n - 1)
    den = min(kc - 1.0, rc - 1.0)
    if den <= 0:
        return 0.0
    return float(min(1.0, max(0.0, math.sqrt(phi2c / den))))


def adjusted_rand_index(a: Sequence[Any], b: Sequence[Any]) -> float:
    """Exact Hubert-Arabie ARI from the contingency table (``1.0`` when both partitions are trivially identical)."""
    t = _contingency(a, b)
    n = int(t.sum())
    if n < 2:
        return 1.0

    def c2(m: np.ndarray) -> int:
        m = m.astype(np.int64)
        return int((m * (m - 1) // 2).sum())

    s_ij, s_a, s_b = c2(t), c2(t.sum(1)), c2(t.sum(0))
    tot = n * (n - 1) // 2
    exp = s_a * s_b / tot
    mx = 0.5 * (s_a + s_b)
    if mx == exp:
        return 1.0
    return float((s_ij - exp) / (mx - exp))


def anova_eta_squared(y: Sequence[float], groups: Sequence[Any]) -> float:
    """``SS_between / SS_total`` over finite ``y``; ``0.0`` if ``SS_total <= 1e-15`` or fewer than 2 groups."""
    v = _aligned(y)
    g, _ = _codes(groups)
    if len(v) != len(g):
        raise ValueError(f'length mismatch {len(v)} != {len(g)}')
    ok = np.isfinite(v)
    v, g = v[ok], g[ok]
    if len(v) < 2:
        return 0.0
    _, gi = np.unique(g, return_inverse=True)
    gi = gi.reshape(-1)
    if gi.max(initial=0) < 1:
        return 0.0
    mu = float(v.mean())
    sst = float(((v - mu) ** 2).sum())
    if sst <= 1e-15:
        return 0.0
    cnt = np.bincount(gi).astype(float)
    means = np.bincount(gi, weights=v) / np.maximum(cnt, 1.0)
    ssb = float((cnt * (means - mu) ** 2).sum())
    return float(min(1.0, max(0.0, ssb / sst)))


def audit_archetypes_and_confounders(X: np.ndarray, feature_names: Sequence[str],
                                     confounders_cat: Mapping[str, Sequence[Any]],
                                     confounders_cont: Mapping[str, Sequence[float]] | None = None, *,
                                     raw_features_for_cluster_stats: Mapping[str, np.ndarray] | None = None,
                                     ks: Sequence[int] = (2, 3), seed: int = DEFAULT_SEED,
                                     include_labels: bool = False) -> dict[str, Any]:
    """PCA + deterministic k-means archetypes audited against imaging / cohort confounders.

    All confounder and raw-feature sequences are aligned with the rows of ``X``. Verdict: ``CONFOUNDER_TRACKED`` if
    ``max_cramers_v >= 0.30`` (cluster labels vs a categorical confounder, any ``k``) or ``max_pc_eta2 >= 0.25``
    (PC1 / PC2 variance explained by a categorical confounder, eta^2, or by a continuous one, Pearson r^2), else
    ``CONFOUNDER_WEAK``; ``NOT_AUDITED`` when no confounder is supplied. ``dominant_confounder`` is the confounder with
    the largest value relative to its threshold."""
    x = np.asarray(X, float)
    if x.ndim == 1:
        x = x[:, None]
    names = list(feature_names)
    if len(names) != x.shape[1]:
        raise ValueError(f'{len(names)} feature names for {x.shape[1]} columns')
    n_total = len(x)
    cont_in = dict(confounders_cont or {})
    for nm, seq in (*confounders_cat.items(), *cont_in.items(), *(raw_features_for_cluster_stats or {}).items()):
        if len(seq) != n_total:
            raise ValueError(f'confounder/raw feature {nm!r} has {len(seq)} rows, X has {n_total}')
    mask = np.all(np.isfinite(x), axis=1)
    idx = np.flatnonzero(mask)
    n = int(len(idx))
    ks = [int(k) for k in ks]
    min_n = max(ks) * 5 if ks else 0
    base = {'feature_names': names, 'n_rows_total': int(n_total), 'n_valid': n, 'min_required': int(min_n),
            'ks': ks, 'seed': int(seed)}
    if n < min_n or n < 3:
        return {**base, 'valid': False, 'reason': f'n_valid {n} < max(ks) * 5 = {min_n}',
                'confounder_verdict': {'verdict': 'NOT_AUDITED', 'dominant_confounder': None}}
    xv = x[idx]
    cat: dict[str, Any] = {}
    for k, v in confounders_cat.items():
        if isinstance(v, np.ndarray):
            cat[k] = v[idx]
        else:
            seq = list(v)
            cat[k] = [seq[i] for i in idx]
    cont = {k: _aligned(v)[idx] for k, v in cont_in.items()}
    raw = {k: _aligned(v)[idx] for k, v in (raw_features_for_cluster_stats or {}).items()}

    pca = pca_2d_svd(xv)
    pcs: dict[str, Any] = {}
    for j in range(pca['scores_2d'].shape[1]):
        sc = pca['scores_2d'][:, j]
        pcs[f'PC{j + 1}'] = {'explained_variance_ratio': pca['explained_variance_ratio'][j],
                             'loadings': {nm: float(w) for nm, w in zip(names, pca['components_2d'][j])},
                             'categorical_eta2': {k: anova_eta_squared(sc, v) for k, v in cat.items()},
                             'continuous_pearson_r2': {k: pearson_r2(sc, v) for k, v in cont.items()}}

    clusters: dict[str, Any] = {}
    labels_by_k: dict[str, Any] = {}
    for k in ks:
        km = kmeans_deterministic(pca['X_std'], k, seed=seed)
        if not km.get('valid'):
            clusters[f'k{k}'] = km
            continue
        lab = km['labels']
        per_cluster = []
        for c in range(k):
            sel = lab == c
            rec: dict[str, Any] = {'cluster': c, 'n': int(sel.sum()),
                                   'feature_medians': {nm: float(np.median(xv[sel, j])) if sel.any() else None
                                                       for j, nm in enumerate(names)}}
            if raw:
                rec['raw_feature_stats'] = {nm: site_summary_stats(v[sel]) for nm, v in raw.items()}
            per_cluster.append(rec)
        clusters[f'k{k}'] = {
            'k': k, 'inertia': km['inertia'], 'cluster_sizes': km['cluster_sizes'],
            'silhouette_approx': km['silhouette_approx'],
            'centroids_std': km['centroids'].tolist(),
            'categorical': {nm: {'cramers_v_bc': cramers_v_bias_corrected(lab, v), 'ari': adjusted_rand_index(lab, v)}
                            for nm, v in cat.items()},
            'continuous_eta2': {nm: anova_eta_squared(v, lab) for nm, v in cont.items()},
            'per_cluster': per_cluster}
        if include_labels:
            labels_by_k[f'k{k}'] = lab

    # ---- verdict
    cands: list[tuple[float, str, str, float]] = []      # (ratio, name, metric, value)
    max_v, max_eta = 0.0, 0.0
    for kk, rec in clusters.items():
        for nm, m in rec.get('categorical', {}).items():
            v = m['cramers_v_bc']
            max_v = max(max_v, v)
            cands.append((v / CRAMERS_V_TRACKED, nm, f'cramers_v_bc@{kk}', v))
    for pc, rec in pcs.items():
        for nm, v in rec['categorical_eta2'].items():
            max_eta = max(max_eta, v)
            cands.append((v / PC_ETA2_TRACKED, nm, f'eta2@{pc}', v))
        for nm, v in rec['continuous_pearson_r2'].items():
            if v is not None:
                max_eta = max(max_eta, v)
                cands.append((v / PC_ETA2_TRACKED, nm, f'pearson_r2@{pc}', v))
    max_cl_cont = max((v for rec in clusters.values() for v in rec.get('continuous_eta2', {}).values()),
                      default=None)
    n_conf = len(cat) + len(cont)
    if n_conf == 0:
        verdict, dom = 'NOT_AUDITED', None
    else:
        verdict = 'CONFOUNDER_TRACKED' if (max_v >= CRAMERS_V_TRACKED or max_eta >= PC_ETA2_TRACKED) \
            else 'CONFOUNDER_WEAK'
        top = max(cands, key=lambda t: t[0]) if cands else None
        dom = {'name': top[1], 'metric': top[2], 'value': top[3]} if top else None
    out = {**base, 'valid': True,
           'pca': {'explained_variance_ratio': pca['explained_variance_ratio'],
                   'standardisation': {'mean': pca['mean'].tolist(), 'scale': pca['scale'].tolist()}, 'pcs': pcs},
           'clusters': clusters,
           'confounder_verdict': {'verdict': verdict, 'max_cramers_v': max_v, 'max_pc_eta2': max_eta,
                                  'max_cluster_eta2_continuous_info_only': max_cl_cont,
                                  'thresholds': {'cramers_v': CRAMERS_V_TRACKED, 'pc_eta2': PC_ETA2_TRACKED},
                                  'n_confounders_audited': n_conf,
                                  'confounders': sorted([*cat, *cont]),
                                  'dominant_confounder': dom}}
    if include_labels:
        out['labels_by_k'] = labels_by_k
        out['row_index'] = idx
    return out


# ================================================================================ 4. SBF-SEM helpers ==
def _block_keys(pts: np.ndarray, block_px: int) -> np.ndarray:
    return np.floor(np.asarray(pts, float) / float(block_px)).astype(np.int64)


def _clean_pts_vals(pts_rc: np.ndarray, vals: Any) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(pts_rc, float).reshape(-1, 2)
    v = _aligned(vals)
    if len(p) != len(v):
        raise ValueError(f'{len(p)} points for {len(v)} values')
    ok = np.isfinite(v) & np.all(np.isfinite(p), 1)
    return p[ok], v[ok]


def _split_groups(vals: np.ndarray, inv: np.ndarray, n_groups: int) -> list[np.ndarray]:
    order = np.argsort(inv, kind='stable')
    cnt = np.bincount(inv, minlength=n_groups)
    return np.split(vals[order], np.cumsum(cnt)[:-1])


def spatial_block_bootstrap_ci(pts_rc: np.ndarray, vals: np.ndarray, *, block_px: int = DEFAULT_BLOCK_PX,
                               n_boot: int = DEFAULT_BOOT_N, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Median with a 95 % spatial block-bootstrap percentile CI: sites are grouped into ``block_px`` square blocks,
    ``B`` blocks are redrawn with replacement and the pooled median of their sites is recomputed ``n_boot`` times."""
    p, v = _clean_pts_vals(pts_rc, vals)
    base = {'n_sites': int(len(v)), 'block_px': int(block_px), 'n_boot': int(n_boot), 'seed': int(seed),
            'method': 'spatial block bootstrap (blocks resampled with replacement, pooled median), percentile 95% CI'}
    if not len(v):
        return {**base, 'median': None, 'ci95_low': None, 'ci95_high': None, 'n_blocks': 0}
    _, inv = np.unique(_block_keys(p, block_px), axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    nb = int(inv.max()) + 1
    groups = _split_groups(v, inv, nb)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, nb, size=(int(n_boot), nb))
    meds = np.asarray([np.median(np.concatenate([groups[j] for j in row])) for row in draws])
    lo, hi = np.percentile(meds, (2.5, 97.5)) if len(meds) else (np.nan, np.nan)
    return {**base, 'median': float(np.median(v)), 'ci95_low': _f(lo), 'ci95_high': _f(hi), 'n_blocks': nb}


def paired_block_bootstrap_diff_ci(pts_a: np.ndarray, vals_a: np.ndarray, pts_b: np.ndarray, vals_b: np.ndarray, *,
                                   block_px: int = DEFAULT_BLOCK_PX, n_boot: int = DEFAULT_BOOT_N,
                                   seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """95 % CI of ``median(a) - median(b)``: blocks are drawn with replacement from the UNION of both sets' blocks
    (shared blocks keep the spatial pairing); a replicate counts only when both draws are non-empty."""
    pa, va = _clean_pts_vals(pts_a, vals_a)
    pb, vb = _clean_pts_vals(pts_b, vals_b)
    base = {'n_a': int(len(va)), 'n_b': int(len(vb)), 'block_px': int(block_px), 'n_boot': int(n_boot),
            'seed': int(seed), 'method': 'paired spatial block bootstrap over the union of blocks, percentile 95% CI'}
    if not len(va) or not len(vb):
        return {**base, 'median_a': _f(np.median(va)) if len(va) else None,
                'median_b': _f(np.median(vb)) if len(vb) else None, 'diff_median': None, 'ci95_low': None,
                'ci95_high': None, 'n_blocks_union': 0, 'n_blocks_shared': 0, 'n_boot_valid': 0}
    keys = np.vstack([_block_keys(pa, block_px), _block_keys(pb, block_px)])
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    nu = int(inv.max()) + 1
    ia, ib = inv[:len(va)], inv[len(va):]
    ga, gb = _split_groups(va, ia, nu), _split_groups(vb, ib, nu)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, nu, size=(int(n_boot), nu))
    diffs = []
    for row in draws:
        a = np.concatenate([ga[j] for j in row])
        b = np.concatenate([gb[j] for j in row])
        if len(a) and len(b):
            diffs.append(float(np.median(a) - np.median(b)))
    d = np.asarray(diffs)
    lo, hi = np.percentile(d, (2.5, 97.5)) if len(d) else (np.nan, np.nan)
    ma, mb = float(np.median(va)), float(np.median(vb))
    return {**base, 'median_a': ma, 'median_b': mb, 'diff_median': ma - mb, 'ci95_low': _f(lo), 'ci95_high': _f(hi),
            'n_blocks_union': nu, 'n_blocks_shared': int(len(np.intersect1d(np.unique(ia), np.unique(ib)))),
            'n_boot_valid': int(len(d))}


def _mask_sites_fwhm(mask: np.ndarray, img_norm: np.ndarray, px_nm: float,
                     max_sites: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sites = S3.skeleton_sites(mask, max_sites=max_sites)
    normals = S3.site_normals(mask, sites)
    fwhm = S3.dark_band_fwhm_nm(img_norm, sites, normals, px_nm)
    return sites, normals, fwhm


def _set_stats(pts: np.ndarray, vals: np.ndarray, ref_vals: np.ndarray, *, block_px: int, n_boot: int,
               seed: int) -> dict[str, Any]:
    return {**site_summary_stats(vals), 'wasserstein_vs_raw_brush_nm': wasserstein_1d_nm(vals, ref_vals),
            'block_bootstrap': spatial_block_bootstrap_ci(pts, vals, block_px=block_px, n_boot=n_boot, seed=seed)}


def _part_a_one(mask: np.ndarray, img: np.ndarray, rb_sites: np.ndarray, rb_fwhm: np.ndarray, rb_tree: Any, *,
                px_nm: float, match_nm: float, block_px: int, n_boot: int, seed: int) -> dict[str, Any]:
    sites, _, fw = _mask_sites_fwhm(mask, img, px_nm, 20000)
    nn = np.full(len(sites), np.inf)
    if rb_tree is not None and len(sites):
        nn = rb_tree.query(sites.astype(float) * px_nm, k=1)[0]
    m = nn <= match_nm
    n = len(sites)
    kw = dict(block_px=block_px, n_boot=n_boot, seed=seed)
    return {'n_sites': int(n), 'n_fwhm_valid': int(np.isfinite(fw).sum()),
            'matched_frac': (float(m.mean()) if n else None),
            'vfm_only_unknown_frac': (float((~m).mean()) if n else None),
            'nn_dist_nm': _quantiles(nn),
            'matched': _set_stats(sites[m], fw[m], rb_fwhm, **kw),
            'vfm_only_unknown': _set_stats(sites[~m], fw[~m], rb_fwhm, **kw),
            'all_vfm': _set_stats(sites, fw, rb_fwhm, **kw),
            'diff_vfm_matched_minus_raw_brush': paired_block_bootstrap_diff_ci(sites[m], fw[m], rb_sites, rb_fwhm,
                                                                               **kw),
            'diff_vfm_all_minus_raw_brush': paired_block_bootstrap_diff_ci(sites, fw, rb_sites, rb_fwhm, **kw),
            '_fw': fw, '_matched': m}


def _pick_representative(keys: Sequence[str], want: int = DEFAULT_SEED) -> str | None:
    ks = list(keys)
    for k in ks:
        digits = ''.join(ch for ch in str(k) if ch.isdigit())
        if digits and int(digits) == want:
            return k
    return sorted(ks)[0] if ks else None


def sbfsem_part_a_concordance(vfm_masks_by_seed: Mapping[str, np.ndarray], rb_mask: np.ndarray,
                              img_val_norm: np.ndarray, *, px_nm: float = 7.0, match_nm: float = DEFAULT_MATCH_NM,
                              block_px: int = DEFAULT_BLOCK_PX, n_boot: int = DEFAULT_BOOT_N,
                              seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Part A descriptive concordance of VFM-predicted dark-band widths vs the raw brush on the ``0031`` validation
    half. Every seed is evaluated separately (``max_sites = 20000`` each); a multi-seed aggregate, a strict-majority
    consensus mask and the seed-42 representative are reported. Width = ``S3.dark_band_fwhm_nm`` on the image at
    each mask's skeleton sites."""
    img = np.asarray(img_val_norm, np.float32)
    rb = np.asarray(rb_mask, bool)
    if rb.shape != img.shape:
        raise ValueError(f'rb_mask {rb.shape} != image {img.shape}')
    for k, m in vfm_masks_by_seed.items():
        if np.asarray(m).shape != img.shape:
            raise ValueError(f'VFM mask {k!r} {np.asarray(m).shape} != image {img.shape}')
    px = float(px_nm)
    rb_sites, _, rb_fw = _mask_sites_fwhm(rb, img, px, 20000)
    tree = cKDTree(rb_sites.astype(float) * px) if len(rb_sites) else None
    kw = dict(px_nm=px, match_nm=float(match_nm), block_px=int(block_px), n_boot=int(n_boot), seed=int(seed))
    per_seed: dict[str, Any] = {}
    pooled_fw, pooled_m = [], []
    for k in sorted(vfm_masks_by_seed, key=str):
        rec = _part_a_one(np.asarray(vfm_masks_by_seed[k], bool), img, rb_sites, rb_fw, tree, **kw)
        pooled_fw.append(rec.pop('_fw'))
        pooled_m.append(rec.pop('_matched'))
        per_seed[str(k)] = rec
    consensus = None
    if len(vfm_masks_by_seed) >= 2:
        stack = np.stack([np.asarray(m, bool) for m in vfm_masks_by_seed.values()])
        cmask = stack.sum(0) * 2 > len(stack)
        consensus = _part_a_one(cmask, img, rb_sites, rb_fw, tree, **kw)
        consensus.pop('_fw')
        consensus.pop('_matched')
        consensus['rule'] = 'strict majority of seeds (sum * 2 > n_seeds)'

    def across(path: Sequence[str]) -> dict[str, Any]:
        vals = []
        for rec in per_seed.values():
            cur: Any = rec
            for p in path:
                cur = cur.get(p) if isinstance(cur, Mapping) else None
            if _f(cur) is not None:
                vals.append(float(cur))
        return ({'median_across_seeds': float(np.median(vals)), 'min': float(min(vals)), 'max': float(max(vals)),
                 'n_seeds': len(vals)} if vals else {'median_across_seeds': None, 'min': None, 'max': None,
                                                     'n_seeds': 0})

    fw_all = np.concatenate(pooled_fw) if pooled_fw else np.zeros(0)
    m_all = np.concatenate(pooled_m) if pooled_m else np.zeros(0, bool)
    aggregate = {'matched_median_nm': across(('matched', 'median_nm')),
                 'vfm_only_unknown_median_nm': across(('vfm_only_unknown', 'median_nm')),
                 'all_vfm_median_nm': across(('all_vfm', 'median_nm')),
                 'matched_frac': across(('matched_frac',)),
                 'diff_vfm_matched_minus_raw_brush_nm': across(('diff_vfm_matched_minus_raw_brush', 'diff_median')),
                 'diff_vfm_all_minus_raw_brush_nm': across(('diff_vfm_all_minus_raw_brush', 'diff_median')),
                 'pooled_across_seeds_descriptive_only': {
                     'note': 'sites repeat across seeds; pooled summary is descriptive only (no CI)',
                     'matched': site_summary_stats(fw_all[m_all]),
                     'vfm_only_unknown': site_summary_stats(fw_all[~m_all]),
                     'all_vfm': site_summary_stats(fw_all)}}
    rep = _pick_representative(list(per_seed))
    out = {'label': S3.PART_A_LABEL, 'px_nm': px, 'match_nm': float(match_nm), 'block_px': int(block_px),
           'n_boot': int(n_boot), 'seed': int(seed), 'n_vfm_seeds': len(per_seed),
           'raw_brush': {'n_sites': int(len(rb_sites)), 'n_fwhm_valid': int(np.isfinite(rb_fw).sum()),
                         **site_summary_stats(rb_fw),
                         'block_bootstrap': spatial_block_bootstrap_ci(rb_sites, rb_fw, block_px=block_px,
                                                                       n_boot=n_boot, seed=seed)},
           'per_seed': per_seed, 'multi_seed_aggregate': aggregate, 'consensus': consensus,
           'representative_seed': rep, 'representative': per_seed.get(rep) if rep is not None else None,
           'width_source': 'S3.dark_band_fwhm_nm on img_val_norm at each mask\'s skeleton sites (site_normals)',
           'stratification': f'VFM sites matched iff nearest raw-brush skeleton site <= {float(match_nm)} nm '
                             '(cKDTree); vfm_only_unknown = unpainted-U, never negatives',
           'mad_definition': 'unscaled median absolute deviation',
           'inference_caveat': SBF_PART_A_CAVEAT, 'disclosure': list(DEC39_DISCLOSURES)}
    return S3.json_safe(out)


def _ls_slope(y: np.ndarray, x: np.ndarray) -> float:
    ok = np.isfinite(y)
    if ok.sum() < 3:
        return math.nan
    xm, ym = x[ok].mean(), y[ok].mean()
    den = float(((x[ok] - xm) ** 2).sum())
    return float(((x[ok] - xm) * (y[ok] - ym)).sum() / den) if den > 0 else math.nan


def _zpitch_pair(w_xy: np.ndarray, slope: np.ndarray, z_pitches_nm: Sequence[float]) -> dict[str, Any]:
    good = np.isfinite(w_xy) & np.isfinite(slope)
    pair: dict[str, Any] = {}
    for dz in z_pitches_nm:
        tan_phi = np.abs(slope[good]) / float(dz)
        w3 = w_xy[good] / np.sqrt(1.0 + tan_phi ** 2)
        pair[f'{int(round(dz))}_nm'] = {'z_pitch_nm': float(dz), **S3.robust_stats(w3),
                                        'median_tilt_deg': (float(np.degrees(np.median(np.arctan(tan_phi))))
                                                            if len(tan_phi) else None)}
    return pair


def _dropouts(runs: np.ndarray, min_run: int, z_ref: int, fids: Sequence[str]) -> dict[str, Any]:
    n_other = z_ref
    considered = runs >= min_run
    dropped = considered & (runs < n_other)
    brk = z_ref - 1 - runs[dropped]
    hist = {str(fids[z]): int((brk == z).sum()) for z in range(z_ref)}
    nd = int(dropped.sum())
    top = max(hist.items(), key=lambda t: (t[1], -list(hist).index(t[0]))) if nd else None
    return {'min_run': int(min_run), 'min_slices': int(min_run) + 1, 'n_considered': int(considered.sum()),
            'n_dropped': nd, 'n_reached_first_slice': int((considered & (runs >= n_other)).sum()),
            'dropout_slice_histogram': hist,
            'top_dropout_slice': ({'fid': top[0], 'count': top[1], 'share_of_dropped': top[1] / nd} if top else None),
            'rule': f'dropout slice = z_ref - 1 - run (first slice where continuity within tol breaks), run < {n_other}'}


def sbfsem_part_b_irregularity_and_dropouts(masks_7z: np.ndarray, vol_7z_norm: np.ndarray, fids: Sequence[str],
                                            shifts_px: Mapping[str, Sequence[float]], *, px_nm: float = 7.0,
                                            z_tol_nm: float = 50.0, max_sites_per_slice: int = 8000,
                                            z_pitches_nm: Sequence[float] = (50.0, 70.0),
                                            seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Part B (qualitative propagation QC) Goals 3-5 on the aligned 7-slice stack (``z = 0..6`` = ``0025..0031``).

    ``shifts_px[fid]`` is the registration shift ``(dy, dx)`` (px) as supplied by the caller; its Euclidean norm is
    the ``registration_shift_norm_px`` confounder. Nothing on ``0025..0030`` is scored against labels."""
    masks = np.asarray(masks_7z, bool)
    vol = np.asarray(vol_7z_norm, np.float32)
    if masks.ndim != 3 or vol.shape != masks.shape:
        raise ValueError(f'masks {masks.shape} / volume {vol.shape} must be equal (Z, H, W)')
    nz = masks.shape[0]
    fids = [str(f) for f in fids]
    if len(fids) != nz:
        raise ValueError(f'{len(fids)} fids for {nz} slices')
    if nz < 2:
        raise ValueError('Part B needs >= 2 slices')
    px = float(px_nm)
    tol_px = float(z_tol_nm) / px
    block_px = DEFAULT_BLOCK_PX
    shift_norm = []
    for f in fids:
        s = shifts_px.get(f)
        shift_norm.append(float(math.hypot(float(s[0]), float(s[1]))) if s is not None and len(s) >= 2 else math.nan)

    # ---- per-slice Goal 3/4 stability & focal thickening
    sl: list[dict[str, Any]] = []
    per_slice = []
    for z in range(nz):
        sites, normals, fw = _mask_sites_fwhm(masks[z], vol[z], px, max_sites_per_slice)
        zt = compute_z_thick(fw)
        st = site_summary_stats(fw)
        sl.append({'sites': sites, 'normals': normals, 'fwhm': fw, 'z_thick': zt['z_thick']})
        per_slice.append({'fid': fids[z], 'slice_index': z, 'n_sites': int(len(sites)),
                          'n_fwhm_valid': st['n_sites'], 'median_nm': st['median_nm'], 'iqr_nm': st['iqr_nm'],
                          'mad_nm': st['mad_nm'], 'roughness_iqr_over_med': st['roughness_iqr_over_med'],
                          'z_thick_valid': zt['valid'], 'z_thick_scaled_mad_nm': zt['scaled_mad_nm'],
                          'n_thickening_gt_2': zt['n_thickening_gt_2'],
                          'frac_thickening_gt_2': zt['frac_thickening'],
                          'n_thinning_lt_neg1_5': zt['n_thinning_lt_neg1_5'], 'frac_thinning_lt_neg1_5':
                              zt['frac_thinning'], 'registration_shift_norm_px': _f(shift_norm[z])})

    # ---- axial persistence anchored on the reference (last) slice
    dists = S3.distance_maps_px(masks)
    z_ref = nz - 1
    ref_sites = S3.skeleton_sites(masks[z_ref], max_sites=20000)
    ref_normals = S3.site_normals(masks[z_ref], ref_sites)
    runs = S3.z_runs(dists[z_ref - 1::-1], ref_sites, tol_px=tol_px)
    order = [z_ref] + list(range(z_ref - 1, -1, -1))
    off = S3.track_offsets_nm(masks, ref_sites, ref_normals, order, px, tol_nm=float(z_tol_nm))
    kk = np.arange(len(order), dtype=float)
    slopes = np.full(len(ref_sites), np.nan)
    for i in np.flatnonzero(runs >= 2):
        nu = int(runs[i]) + 1
        slopes[i] = _ls_slope(off[i, :nu], kk[:nu])
    w_ref = S3.dark_band_fwhm_nm(vol[z_ref], ref_sites, ref_normals, px)
    axial = {'ref_fid': fids[z_ref], 'ref_slice_index': z_ref, 'tol_nm': float(z_tol_nm),
             'n_ref_sites': int(len(ref_sites)),
             'run_histogram_other_slices': {str(k): int((runs == k).sum()) for k in range(z_ref + 1)},
             'total_slices_definition': 'total continuous slices anchored on the reference = 1 + run',
             'ref_drift_abs_nm_per_slice': S3.robust_stats(np.abs(slopes[runs >= 2])),
             'drift_rule': 'least-squares slope of track_offsets_nm over the persisting slices (>= 3 finite)',
             'dropouts_run_ge1': _dropouts(runs, 1, z_ref, fids),
             'dropouts_run_ge2_sensitivity': _dropouts(runs, 2, z_ref, fids),
             'qualitative_continuity_qc_only': True}

    # ---- slice-to-slice dropout (z -> z-1) + adjacent-pair tracked features
    adjacent = []
    adj_rows: list[tuple[np.ndarray, ...]] = []
    for z in range(nz - 1, 0, -1):
        sites, normals, fw = sl[z]['sites'], sl[z]['normals'], sl[z]['fwhm']
        if not len(sites):
            adjacent.append({'from_fid': fids[z], 'to_fid': fids[z - 1], 'n_sites': 0, 'frac_within_tol': None,
                             'frac_dropout': None})
            continue
        within = _lookup(dists[z - 1], sites) * px <= float(z_tol_nm)
        adjacent.append({'from_fid': fids[z], 'to_fid': fids[z - 1], 'n_sites': int(len(sites)),
                         'frac_within_tol': float(within.mean()), 'frac_dropout': float(1.0 - within.mean())})
        step = np.abs(S3.track_offsets_nm(masks, sites, normals, [z - 1], px, tol_nm=float(z_tol_nm))[:, 0])
        run_z = S3.z_runs(dists[z - 1::-1], sites, tol_px=tol_px)
        adj_rows.append((np.full(len(sites), z), sites, fw, step, run_z + 1.0))
    slice_qc = {'tol_nm': float(z_tol_nm), 'pairs': adjacent, 'qualitative_continuity_qc_only': True}

    # ---- Goal 5 audit 1: 0031-anchored 3D sites
    sel3 = np.flatnonzero((runs >= 2) & np.isfinite(w_ref) & (w_ref > 0) & np.isfinite(slopes))
    audit_ref: dict[str, Any] = {'label': '0031-anchored 3D sites (run >= 2, i.e. >= 3 slices)',
                                 'n_valid': int(len(sel3)), 'min_required': 60}
    if len(sel3) >= 60:
        w3, s3, r3, p3 = w_ref[sel3], slopes[sel3], runs[sel3] + 1.0, ref_sites[sel3]
        feats = np.column_stack([np.log(w3), np.log1p(np.abs(s3)), r3])
        bk = _block_keys(p3, block_px)
        tilt50 = np.degrees(np.arctan(np.abs(s3) / float(z_pitches_nm[0])))
        res = audit_archetypes_and_confounders(
            feats, SBF_ARCH_FEATURES,
            {'row_block': bk[:, 0].tolist(), 'col_block': bk[:, 1].tolist(),
             'spatial_block': [f'{a}_{b}' for a, b in bk]}, None,
            raw_features_for_cluster_stats={'in_plane_width_nm': w3, 'lateral_drift_abs_nm_per_slice': np.abs(s3)},
            seed=seed, include_labels=True)
        labels_by_k = res.pop('labels_by_k', {})
        rows = res.pop('row_index', np.arange(len(sel3)))
        widths: dict[str, Any] = {}
        for kname, lab in labels_by_k.items():
            ww, ss, tt = w3[rows], s3[rows], tilt50[rows]
            widths[kname] = {
                'tilt_eta2_expected_by_construction': anova_eta_squared(tt, lab),
                'clusters': [{'cluster': int(c), 'in_plane_width_nm': S3.robust_stats(ww[lab == c]),
                              'thickness_3d_normal': {'z_pitch_pair_nm': _zpitch_pair(ww[lab == c], ss[lab == c],
                                                                                      z_pitches_nm),
                                                      'disclosure': S3.DEC39_DISCLOSURE}}
                             for c in range(int(lab.max()) + 1)]}
        audit_ref.update({'audit': res, 'per_cluster_widths': widths,
                          'thickness_3d_all': {'z_pitch_pair_nm': _zpitch_pair(w3, s3, z_pitches_nm),
                                               'disclosure': S3.DEC39_DISCLOSURE},
                          'note': 'tilt is monotone in the drift feature, so its association with clusters is '
                                  'expected by construction and is excluded from the confounder verdict'})
    else:
        audit_ref['valid'] = False

    # ---- Goal 5 audit 2a: across all slices, per-slice width & z_thick vs slice_index / registration shift
    cap7 = 2000
    valid_per = [np.flatnonzero(np.isfinite(d['fwhm']) & (d['fwhm'] > 0)) for d in sl]
    nonempty = [len(v) for v in valid_per if len(v)]
    n_per = min(min(nonempty), cap7) if nonempty else 0
    cols: dict[str, list[Any]] = {'z': [], 'w': [], 'zt': [], 'r': [], 'c': []}
    for z, v in enumerate(valid_per):
        if not len(v) or n_per == 0:
            continue
        pick = _even_subsample(v, n_per)
        cols['z'] += [z] * len(pick)
        cols['w'] += sl[z]['fwhm'][pick].tolist()
        cols['zt'] += sl[z]['z_thick'][pick].tolist()
        cols['r'] += sl[z]['sites'][pick, 0].tolist()
        cols['c'] += sl[z]['sites'][pick, 1].tolist()
    zi = np.asarray(cols['z'], int)
    logw = np.log(np.asarray(cols['w'], float)) if len(cols['w']) else np.zeros(0)
    ztk = np.asarray(cols['zt'], float)
    shift_site = np.asarray([shift_norm[z] for z in zi], float)
    bk7 = _block_keys(np.column_stack([cols['r'], cols['c']]) if len(zi) else np.zeros((0, 2)), block_px)
    sb7 = [f'{a}_{b}' for a, b in bk7]
    kruskal = None
    groups_k = [logw[zi == z] for z in np.unique(zi)] if len(zi) else []
    if len(groups_k) >= 2 and all(len(g) >= 2 for g in groups_k):
        kr = sps.kruskal(*groups_k)
        kruskal = {'H': float(kr.statistic), 'p': float(kr.pvalue), 'descriptive_only': True}
    audit_7 = {'label': f'across all {nz} aligned slices ({fids[0]}..{fids[-1]}), sites sampled evenly per slice',
               'n_per_slice': int(n_per), 'n_sites': int(len(zi)),
               'direct': {'log_width_eta2_slice_index': anova_eta_squared(logw, zi.tolist()) if len(zi) else None,
                          'log_width_r2_registration_shift_norm_px': pearson_r2(logw, shift_site) if len(zi) else None,
                          'z_thick_eta2_slice_index': anova_eta_squared(ztk, zi.tolist()) if len(zi) else None,
                          'kruskal_log_width_by_slice': kruskal,
                          'note': 'z_thick is standardised within each slice, so its slice-level eta^2 is near 0 by '
                                  'construction; the width terms are the informative slice tests'},
               'audit': (audit_archetypes_and_confounders(
                   np.column_stack([logw, ztk]), ('log_in_plane_width_nm', 'slice_local_z_thick'),
                   {'slice_index': zi.tolist(), 'spatial_block': sb7},
                   {'registration_shift_norm_px': shift_site}, seed=seed) if len(zi) else {'valid': False})}

    # ---- Goal 5 audit 2b: adjacent-pair tracked sites (z -> z-1) across 0026..0031
    audit_adj: dict[str, Any] = {'label': 'adjacent-pair tracked sites (z -> z-1), slices '
                                          f'{fids[1]}..{fids[-1]}, sampled evenly per slice'}
    good_rows = []
    for zarr, sites, fw, step, pers in adj_rows:
        ok = np.flatnonzero(np.isfinite(fw) & (fw > 0) & np.isfinite(step))
        good_rows.append((zarr, sites, fw, step, pers, ok))
    counts = [len(t[5]) for t in good_rows if len(t[5])]
    n_adj = min(min(counts), SILHOUETTE_MAX_N) if counts else 0
    az, aw, ast, ap, ar, ac = [], [], [], [], [], []
    for zarr, sites, fw, step, pers, ok in good_rows:
        if not len(ok) or n_adj == 0:
            continue
        pick = _even_subsample(ok, n_adj)
        az += zarr[pick].tolist()
        aw += fw[pick].tolist()
        ast += step[pick].tolist()
        ap += pers[pick].tolist()
        ar += sites[pick, 0].tolist()
        ac += sites[pick, 1].tolist()
    if az:
        az_a = np.asarray(az, int)
        feats_adj = np.column_stack([np.log(aw), np.log1p(ast), np.asarray(ap, float)])
        bka = _block_keys(np.column_stack([ar, ac]), block_px)
        cat_adj = {'slice_index': az_a.tolist(), 'spatial_block': [f'{a}_{b}' for a, b in bka]}
        cont_adj = {'registration_shift_norm_px': np.asarray([shift_norm[z] for z in az_a], float)}
        raw_adj = {'in_plane_width_nm': np.asarray(aw, float), 'abs_step_drift_nm': np.asarray(ast, float)}
        audit_adj.update({
            'n_per_slice': int(n_adj), 'n_sites': int(len(az_a)),
            'features': ['log_in_plane_width_nm', 'log1p_abs_step_drift_nm', 'persistence_run_slices'],
            'audit': audit_archetypes_and_confounders(feats_adj, ('log_in_plane_width_nm',
                                                                  'log1p_abs_step_drift_nm',
                                                                  'persistence_run_slices'),
                                                      cat_adj, cont_adj, raw_features_for_cluster_stats=raw_adj,
                                                      seed=seed),
            'audit_without_persistence': audit_archetypes_and_confounders(
                feats_adj[:, :2], ('log_in_plane_width_nm', 'log1p_abs_step_drift_nm'), cat_adj, cont_adj,
                raw_features_for_cluster_stats=raw_adj, seed=seed),
            'structural_coupling_note': 'persistence_run_slices from slice z is bounded by z + 1, so part of its '
                                        'association with slice_index is by construction; the variant without '
                                        'persistence isolates width and drift'})
    else:
        audit_adj['valid'] = False

    out = {'label': S3.PART_B_LABEL, 'px_nm': px, 'z_tol_nm': float(z_tol_nm), 'fids': fids,
           'max_sites_per_slice': int(max_sites_per_slice), 'block_px': block_px, 'seed': int(seed),
           'z_pitches_nm': [float(t) for t in z_pitches_nm],
           'per_slice_stability': per_slice,
           'axial_persistence': axial, 'slice_to_slice_dropout': slice_qc,
           'goal5_archetypes': {'audit_1_ref_anchored_3d': audit_ref, 'audit_2a_all_slices_width': audit_7,
                                'audit_2b_adjacent_pairs': audit_adj},
           'qualitative_continuity_qc_only': True, 'caveat': SBF_PART_B_CAVEAT,
           'mad_definition': 'site stats: unscaled MAD; z_thick: 1.4826-scaled MAD',
           'disclosure': list(DEC39_DISCLOSURES)}
    out = S3.json_safe(out)
    S3.validate_zpitch_pair(out)
    return out


# ================================================================================================ figure ==
def render_concordance_overlay(img_norm: np.ndarray, rb_mask: np.ndarray, vfm_mask: np.ndarray, px_nm: float, *,
                               title: str | None = None, bar_nm: float = 1000.0) -> np.ndarray:
    """RGB overlay: VFM mask cyan, raw brush yellow (drawn last), 1 um scale bar, optional label. Write it with
    ``S3.write_png_stripped``."""
    rgb = S3.gray_u8(img_norm)
    rgb = S3.tint(rgb, np.asarray(vfm_mask, bool), (0, 220, 255), 0.35)
    rgb = S3.tint(rgb, np.asarray(rb_mask, bool), (255, 210, 0), 0.45)
    rgb = S3.draw_scale_bar(rgb, float(px_nm), float(bar_nm), f'{int(round(bar_nm))} nm')
    return S3.draw_label(rgb, title) if title else rgb
