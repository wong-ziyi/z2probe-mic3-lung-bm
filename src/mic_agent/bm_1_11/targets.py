"""SPEC-1.11-RD-02: strict trinary training targets ``{0, 1, 255}`` for Challenge 1.11 (RD-M0).

Rules (knowledge/handoff/plan_1_11_redesigned_roadmap.md section 4.3 and RD-02):

* ``1`` (BM foreground) lives strictly inside the painted brush.
  - ``mode='eroded_rim_255'`` (primary): only interior brush pixels (never on the brush boundary) within
    ``floor(core_half_nm / px)`` px (Euclidean) of the 1-px main medial skeleton, so the core is at most
    ``2 * floor(core_half_nm / px) + 1`` px across whatever the painted width (odd or even). Locally 1-2 px thin
    strokes keep only their 1-px main skeleton. The raw brush width never enters a target. The rest of the brush (the
    rim) is ``255``.
  - ``mode='rough_brush'``: the whole brush is ``1`` (only for the ``A0_rough_L1`` ablation comparator).
* ``0`` (background) requires BOTH a confirmed non-BM provenance mask (``confirmed_bg_mask``, recorded in
  ``bg_confirmation_manifest.json``) AND a brush distance ``>= bg_min_dist_nm`` (450 nm). Distance alone never makes
  a ``0``.
* Everything else (unreviewed tissue, the brush rim, the collar, confirmed background near a stroke) is ``255``.

No continuous width / EDT map is returned: the only training target is the ``uint8`` trinary array.

``audit_empty_lumen_bg`` implements the DEC-41 audited empty-lumen / airspace fallback used when no human-confirmed
negative masks exist. It is a limited-negative fallback, not a human confirmation.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

IGNORE = 255
BG_MIN_DIST_NM = 450.0
CORE_HALF_NM = 15.0
RIDGE_WINDOW_MAX_NM = 150.0
MODES = ('eroded_rim_255', 'rough_brush')
FLAT_EPS = 1e-6
BG_METHOD = 'audited_empty_lumen_airspace_fallback'


# ------------------------------------------------------------------------------------------------- helpers --
def _as_bool(mask: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f'{name} must be 2D, got shape {arr.shape}')
    if arr.dtype != bool:
        vals = np.unique(arr)
        if not set(vals.tolist()) <= {0, 1}:
            raise ValueError(f'{name} must be boolean or 0/1, got values {vals[:8].tolist()}')
        arr = arr.astype(bool)
    return arr


def brush_distance_nm(brush_mask: np.ndarray, px_nm: float) -> np.ndarray:
    """Euclidean distance (nm) from every pixel to the nearest brush pixel; ``inf`` everywhere if no brush."""
    brush = _as_bool(brush_mask, 'brush_mask')
    if not brush.any():
        return np.full(brush.shape, np.inf)
    return ndi.distance_transform_edt(~brush) * float(px_nm)


def mask_sha256(mask: np.ndarray) -> str:
    arr = np.ascontiguousarray(np.asarray(mask, dtype=bool))
    h = hashlib.sha256()
    h.update(f'{arr.shape[0]}x{arr.shape[1]}:'.encode())
    h.update(np.packbits(arr, axis=None).tobytes())
    return h.hexdigest()


def _check_px(px_nm: float) -> float:
    px = float(px_nm)
    if not math.isfinite(px) or px <= 0:
        raise ValueError(f'pixel size must be finite and > 0, got {px_nm!r}')
    return px


def _check_bg_min_dist(bg_min_dist_nm: float) -> float:
    """The frozen ``>= 450 nm`` rule may be tightened by a caller but never loosened (RD-02, B-3)."""
    d = float(bg_min_dist_nm)
    if not math.isfinite(d) or d < BG_MIN_DIST_NM:
        raise ValueError(f'bg_min_dist_nm must be finite and >= {BG_MIN_DIST_NM} nm, got {bg_min_dist_nm!r}')
    return d


# ------------------------------------------------------------------------------------------------- core --
def erode_brush_core(brush_mask: np.ndarray, px_nm: float, core_half_nm: float = CORE_HALF_NM,
                     ridge_window_max_nm: float = RIDGE_WINDOW_MAX_NM) -> np.ndarray:
    """Central core of a painted brush: interior pixels within ``floor(core_half_nm / px)`` px of the main skeleton.

    ``r(x)`` is the inscribed radius (EDT, px; ``r == 1`` on the brush boundary) and ``R(x)`` its local maximum over a
    window just wider than the brush half-width. ``skeletonize`` gives a 1-px medial line; its main part
    ``main_skel = skel & (r >= R / 2)`` drops spurs. With ``k = floor(core_half_nm / px)`` a pixel is core when

    * ``r > 1`` (strictly interior, never a boundary pixel) and its Euclidean distance to ``main_skel`` is ``<= k`` px;
      so the core is at most ``2 * k + 1`` px across for every painted width, odd or even (9 px at 3.37705 nm/px); or
    * it lies on ``main_skel`` where the brush is locally 1-2 px thin (``R <= 1``, e.g. 44 nm at 15.61 nm/px), where no
      interior pixel exists; there the core is the 1-px skeleton only (never the whole 2-px brush).

    Every core pixel is a brush pixel.
    """
    brush = _as_bool(brush_mask, 'brush_mask')
    px = _check_px(px_nm)
    if not brush.any():
        return np.zeros_like(brush)
    edt = ndi.distance_transform_edt(brush)
    skel = skeletonize(brush)
    if not skel.any():
        return np.zeros_like(brush)
    win = int(math.ceil(float(np.percentile(edt[skel], 99)))) + 1
    win = max(1, min(win, int(math.ceil(ridge_window_max_nm / px))))
    local_max = ndi.maximum_filter(edt, size=2 * win + 1, mode='constant', cval=0.0)
    main_skel = skel & (edt >= 0.5 * local_max)
    if not main_skel.any():
        return np.zeros_like(brush)
    max_off_px = math.floor(float(core_half_nm) / px)
    d_skel_px = ndi.distance_transform_edt(~main_skel)
    interior = brush & (edt > 1.0) & (d_skel_px <= max_off_px)
    thin_skel = main_skel & (local_max <= 1.0)
    return (interior | thin_skel) & brush


def build_trinary_target(brush_mask: np.ndarray, px_nm: float, confirmed_bg_mask: np.ndarray | None = None,
                         mode: str = 'eroded_rim_255', bg_min_dist_nm: float = BG_MIN_DIST_NM,
                         core_half_nm: float = CORE_HALF_NM) -> np.ndarray:
    """Return the ``uint8`` trinary target (``0`` bg, ``1`` BM, ``255`` ignore). See the module docstring."""
    if mode not in MODES:
        raise ValueError(f'unknown mode {mode!r}; expected one of {MODES}')
    brush = _as_bool(brush_mask, 'brush_mask')
    px = _check_px(px_nm)
    min_dist = _check_bg_min_dist(bg_min_dist_nm)
    target = np.full(brush.shape, IGNORE, dtype=np.uint8)
    if confirmed_bg_mask is not None:
        conf = _as_bool(confirmed_bg_mask, 'confirmed_bg_mask')
        if conf.shape != brush.shape:
            raise ValueError(f'confirmed_bg_mask shape {conf.shape} != brush shape {brush.shape}')
        bg0 = conf & ~brush & (brush_distance_nm(brush, px) >= min_dist)
        target[bg0] = 0
    core = brush if mode == 'rough_brush' else erode_brush_core(brush, px, core_half_nm)
    target[core] = 1
    return target


def validate_trinary_target_contract(target: np.ndarray, brush_mask: np.ndarray,
                                     confirmed_bg_mask: np.ndarray | None, px_nm: float,
                                     bg_min_dist_nm: float = BG_MIN_DIST_NM) -> dict[str, Any]:
    """Raise ``ValueError`` on any RD-02 violation; return pixel counts on success."""
    t = np.asarray(target)
    if t.ndim != 2 or not np.issubdtype(t.dtype, np.integer):
        raise ValueError(f'target must be a 2D integer array, got {t.dtype} {t.shape}')
    vals = set(np.unique(t).tolist())
    if not vals <= {0, 1, IGNORE}:
        raise ValueError(f'target values {sorted(vals - {0, 1, IGNORE})} outside {{0, 1, 255}}')
    brush = _as_bool(brush_mask, 'brush_mask')
    if brush.shape != t.shape:
        raise ValueError(f'brush shape {brush.shape} != target shape {t.shape}')
    conf = np.zeros_like(brush) if confirmed_bg_mask is None else _as_bool(confirmed_bg_mask, 'confirmed_bg_mask')
    if conf.shape != t.shape:
        raise ValueError(f'confirmed_bg_mask shape {conf.shape} != target shape {t.shape}')
    px = _check_px(px_nm)
    min_dist = _check_bg_min_dist(bg_min_dist_nm)
    zero, one = t == 0, t == 1
    if (zero & ~conf).any():
        raise ValueError(f'{int((zero & ~conf).sum())} zero pixels lie outside the confirmed background mask')
    dist = brush_distance_nm(brush, px)
    near = zero & (dist < min_dist)
    if near.any():
        raise ValueError(f'{int(near.sum())} zero pixels lie < {bg_min_dist_nm} nm from a brush stroke')
    if (one & ~brush).any():
        raise ValueError(f'{int((one & ~brush).sum())} foreground pixels lie outside the brush')
    offbrush_unconfirmed = ~brush & ~conf
    if (t[offbrush_unconfirmed] != IGNORE).any():
        raise ValueError('an off-brush pixel outside the confirmed background mask is not 255 (ignore)')
    return {'n_fg': int(one.sum()), 'n_bg0': int(zero.sum()), 'n_ignore': int((t == IGNORE).sum()),
            'n_brush': int(brush.sum()), 'min_bg0_brush_dist_nm': float(dist[zero].min()) if zero.any() else None}


# ------------------------------------------------------------------------------------------------- bg audit --
def _local_mean_sd(img: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    mu = ndi.gaussian_filter(img, sigma)
    var = ndi.gaussian_filter(img * img, sigma) - mu * mu
    return mu, np.sqrt(np.clip(var, 0.0, None))


def _mad(x: np.ndarray) -> float:
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def _open_erode(mask: np.ndarray, radius_px: int) -> np.ndarray:
    """Disk opening then disk erosion of radius ``radius_px`` (exact Euclidean, via distance transforms)."""
    if not mask.any():
        return mask.copy()
    eroded = ndi.distance_transform_edt(mask) > radius_px
    opened = ndi.distance_transform_edt(~eroded) <= radius_px if eroded.any() else eroded
    return ndi.distance_transform_edt(opened) > radius_px if opened.any() else opened


def audit_empty_lumen_bg(img: np.ndarray, brush_mask: np.ndarray, px_nm: float, modality: str,
                         max_bboxes: int = 64) -> tuple[np.ndarray, dict[str, Any]]:
    """Bright, spatially uniform empty-lumen / airspace regions (DEC-41 fallback). Returns ``(mask, record)``.

    The ``>= 450 nm`` brush-distance rule is applied later, in ``build_trinary_target``; the record carries the
    criteria and component statistics for ``bg_confirmation_manifest.json``.
    """
    im = np.asarray(img, dtype=np.float64)
    if im.ndim != 2:
        raise ValueError('img must be 2D')
    brush = _as_bool(brush_mask, 'brush_mask')
    if brush.shape != im.shape:
        raise ValueError(f'brush shape {brush.shape} != image shape {im.shape}')
    px = _check_px(px_nm)
    if not np.isfinite(im).all():
        raise ValueError('img contains non-finite values')
    mod = modality.strip().upper().replace('-', '').replace('_', '')
    # Fail closed (empty mask) on flat / zero-contrast input: a uniform black or constant frame is not evidence of a
    # bright empty lumen, and the percentile / MAD rules degenerate there (thr == median, MAD == 0).
    eps = FLAT_EPS
    frame_ptp = float(np.ptp(im)) if im.size else 0.0
    if mod == 'TEM':
        sigma = max(2.0, 20.0 / px)
        mu, sd = _local_mean_sd(im, sigma)
        frame_mad = _mad(im)
        med = float(np.median(im))
        thr_mu = float(np.percentile(im, 85.0))
        spread = frame_mad
        raw = (mu >= thr_mu) & (sd <= 0.35 * frame_mad)
        criteria = {'smooth_sigma_px': sigma, 'mean_percentile': 85.0, 'mean_threshold': thr_mu,
                    'sd_rule': 'local_sd <= 0.35 * frame_MAD', 'frame_mad': frame_mad, 'frame_median': med}
    elif mod == 'SBFSEM':
        s_den = max(1.0, 14.0 / px)
        den = ndi.gaussian_filter(im, s_den)
        d_mad = _mad(den)
        med = float(np.median(den))
        sigma = max(2.0, 42.0 / px)
        mu, sd = _local_mean_sd(den, sigma)
        thr_mu = float(np.percentile(den, 80.0))
        spread = d_mad
        raw = (mu >= thr_mu) & (sd <= 0.40 * d_mad)
        criteria = {'denoise_sigma_px': s_den, 'smooth_sigma_px': sigma, 'mean_percentile': 80.0,
                    'mean_threshold': thr_mu, 'sd_rule': 'local_sd(denoised) <= 0.40 * denoised_MAD',
                    'denoised_mad': d_mad, 'denoised_median': med}
    else:
        raise ValueError(f'unsupported modality {modality!r}')
    reasons = []
    if not frame_ptp > eps:
        reasons.append(f'flat image: ptp {frame_ptp:.3g} <= {eps:g}')
    if not spread > eps:
        reasons.append(f'zero contrast: MAD {spread:.3g} <= {eps:g}')
    if not thr_mu > med:
        reasons.append(f'mean threshold {thr_mu:.6g} not strictly above the median {med:.6g}')
    if reasons:
        raw = np.zeros(im.shape, dtype=bool)
    criteria['fail_closed_rule'] = (f'empty mask unless ptp > {eps:g} AND MAD > {eps:g} AND mean threshold > median')
    criteria['fail_closed'] = reasons or None
    radius = max(1, int(round(60.0 / px)))
    min_px = max(100, int(round((200.0 / px) ** 2)))
    cleaned = _open_erode(raw, radius)
    lab, n = ndi.label(cleaned)
    if n:
        sizes = np.bincount(lab.ravel())[1:]
        keep_ids = np.flatnonzero(sizes >= min_px) + 1
        mask = np.isin(lab, keep_ids)
    else:
        keep_ids, sizes, mask = np.array([], dtype=int), np.array([], dtype=int), np.zeros_like(cleaned)
    mask &= ~brush
    lab2, n2 = ndi.label(mask)
    boxes = []
    if n2:
        sl = ndi.find_objects(lab2)
        areas = np.bincount(lab2.ravel())[1:]
        order = np.argsort(-areas, kind='stable')
        for i in order[:max_bboxes]:
            s = sl[i]
            boxes.append([int(s[0].start), int(s[1].start), int(s[0].stop), int(s[1].stop)])
    criteria.update({'morph': 'disk opening then disk erosion (Euclidean)', 'morph_radius_px': radius,
                     'min_component_px': min_px, 'brush_pixels_removed': True})
    record = {'modality': 'TEM' if mod == 'TEM' else 'SBFSEM', 'method': BG_METHOD, 'criteria': criteria,
              'n_components': int(n2), 'component_bboxes_rc': boxes,
              'component_bboxes_truncated': bool(n2 > max_bboxes), 'confirmed_lumen_px': int(mask.sum())}
    return mask, record
