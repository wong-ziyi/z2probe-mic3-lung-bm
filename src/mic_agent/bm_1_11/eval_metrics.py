"""SPEC-1.11-RD-03 unified RD-M1 frame / cohort evaluator for Challenge 1.11 (dev only).

Frozen code is imported read-only and never edited: ``scripts/mic_bio_loss_registry.py`` (overlap metrics, null-FP,
gap matching) and ``mic_agent.pilot_1_11`` (stroke tracing, shifted-null geometry, window starts, AUC, frame noise).

Metric families (plan sections 4.2, 5.2):

* **Overlap vs rough brush** (``vs_rough_brush``; agreement with a hand-painted brush, never physical truth):
  ``centerline_f1_50nm``, ``centerline_f1_25nm``, ``cldice``, ``ms_dice_10nm``, ``assd_nm``. Rough-brush ``fg_dice``
  is returned only under ``ablation_diagnostics`` and is excluded from ``HEADLINE_METRICS``.
* **Shifted-null strip controls** (pilot geometry: parallel shifts of +-450/600/750 nm, >= 210 nm paint clearance,
  20-site windows): site score = max probability over +-50 nm along the normal (``pilot_1_11.baselines.
  response_at_sites``); window score = mean of 20 sites. Both ``window_roc_auc_all`` and ``window_roc_auc_nonblank``
  (null windows on featureless ground removed with the pilot rule, ``pilot_1_11/pipeline.py:_blank``) are emitted,
  plus ``shifted_null_fp_pct`` (eligible null sites with score >= 0.5).
* **Confirmed background FP**: ``null_fp_area_rate(pred, bg0)`` with ``bg0`` from the RD-M0 manifest.
* **Real-tissue artificial-gap insertion** (``plan_gap_insertions`` / ``evaluate_artificial_gap_insertion``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy import ndimage as ndi

from . import load_script_module
from mic_agent.pilot_1_11 import baselines as PB
from mic_agent.pilot_1_11 import strokes as ST
from mic_agent.pilot_1_11.dual_rail_dp import RailConfig, auc, frame_noise, window_starts
from mic_agent.pilot_1_11.pipeline import P as PILOT_P
from mic_agent.pilot_1_11.pipeline import _blank as pilot_blank

REG = load_script_module('mic_bio_loss_registry')

THRESHOLD = 0.5
NULL_SHIFTS_NM = tuple(float(v) for v in PILOT_P['null_shifts_nm'])
NULL_CLEAR_NM = float(PILOT_P['null_clear_of_paint_nm'])
WINDOW_SITES = int(PILOT_P['window_sites'])
REACH_NM = 50.0
NOISE_SEED = int(PILOT_P['seed'])
RAIL_CFG = RailConfig()

HEADLINE_METRICS = ('centerline_f1_50nm', 'centerline_f1_25nm', 'cldice', 'ms_dice_10nm', 'assd_nm',
                    'window_roc_auc_all', 'window_roc_auc_nonblank', 'shifted_null_fp_pct', 'confirmed_bg_fp_rate',
                    'false_bridge_rate', 'gap_recall')
ABLATION_ONLY_METRICS = ('fg_dice_vs_rough_brush',)
FORBIDDEN_HEADLINE_SUBSTRINGS = ('fg_dice', 'fgdice')
PROMPTED_METHODS = ('dual_rail_dp', 'dual_rail_dp_zero_center', 'biophysical_combo', 'member1_erf_refiner',
                    'raw_brush')
LOWER_IS_BETTER = ('assd_nm', 'shifted_null_fp_pct', 'confirmed_bg_fp_rate', 'false_bridge_rate')

GAP = {'max_gaps_per_frame': 4, 'segment_nm': 400.0, 'max_chord_dev_nm': 15.0, 'gap_nm': (75.0, 120.0),
       'feather_nm': 10.0, 'band_margin_nm': 50.0, 'min_center_sep_nm': 1000.0, 'crop_px': 768,
       'search_radius_nm': 25.0, 'min_gap_nm': 25.0, 'match_tol_nm': 40.0, 'flank_present_min': 0.5,
       'pre_present_min': 0.5, 'fallback_uniform_quantile': 0.10, 'seed': 20261215}


def _r(v: Any, n: int = 4) -> Any:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v
    return round(f, n) if math.isfinite(f) else None


# ================================================================================================ frame geometry ==
@dataclass
class FrameGeometry:
    """Model-independent scoring geometry of one reviewed frame (computed once, shared by every method)."""
    frame_id: str
    px_nm: float
    shape: tuple[int, int]
    chains: list
    ok: list
    nulls: list
    null_ok: list
    blank: list
    level_mad: float
    level_median: float
    stroke_stats: dict = field(default_factory=dict)

    @property
    def n_pos_windows(self) -> int:
        return sum(len(window_starts(o, WINDOW_SITES)) for o in self.ok)

    @property
    def n_null_windows(self) -> int:
        return len(self.blank)


def build_frame_geometry(frame_id: str, img: np.ndarray, brush: np.ndarray, px_nm: float) -> FrameGeometry:
    """Painted centre lines, pilot eligibility, shifted-null chains and the pilot blank-window flags."""
    img = np.asarray(img, dtype=np.float32)
    brush = np.asarray(brush, dtype=bool)
    noise = frame_noise(img, px_nm, RAIL_CFG, NOISE_SEED)
    chains, stats = ST.trace_mask(brush, px_nm)
    ok = [ST.eligible_sites(c, img.shape, px_nm, RAIL_CFG.search_nm, RAIL_CFG.flank_nm) for c in chains]
    far = ndi.distance_transform_edt(~brush) * px_nm
    nulls, null_ok = [], []
    for c in chains:
        for d in NULL_SHIFTS_NM:
            q = ST.shift_chain(c, d, px_nm)
            if q is None:
                continue
            rc = np.clip(np.rint(q.pts).astype(int), 0, np.array(img.shape) - 1)
            o = ST.eligible_sites(q, img.shape, px_nm, RAIL_CFG.search_nm, RAIL_CFG.flank_nm) & (
                far[rc[:, 0], rc[:, 1]] > NULL_CLEAR_NM)
            if o.sum() >= WINDOW_SITES:
                nulls.append(q)
                null_ok.append(o)
    blank = pilot_blank(img, [{'chain': q, 'ok': o} for q, o in zip(nulls, null_ok)], noise['level_mad'])
    return FrameGeometry(frame_id, float(px_nm), tuple(img.shape), chains, ok, nulls, null_ok, list(blank),
                         float(noise['level_mad']), float(noise['level_median']), dict(stats))


# ================================================================================================ null windows ==
def site_scores(prob: np.ndarray, chain, px_nm: float) -> np.ndarray:
    return PB.response_at_sites(np.asarray(prob, dtype=np.float32), chain.pts, chain.normal, px_nm, REACH_NM)


def null_window_scores(prob: np.ndarray, geom: FrameGeometry) -> dict[str, Any]:
    """Window and site scores on painted strokes (positives) and shifted-null corridors (negatives)."""
    w = WINDOW_SITES
    pos, pos_sites = [], []
    for c, o in zip(geom.chains, geom.ok):
        v = site_scores(prob, c, geom.px_nm)
        pos += [float(v[i:i + w].mean()) for i in window_starts(o, w)]
        pos_sites.append(v[o])
    neg, neg_sites = [], []
    for c, o in zip(geom.nulls, geom.null_ok):
        v = site_scores(prob, c, geom.px_nm)
        neg += [float(v[i:i + w].mean()) for i in window_starts(o, w)]
        neg_sites.append(v[o])
    if len(neg) != len(geom.blank):
        raise RuntimeError('null windows and blank flags disagree')
    return {'pos': np.asarray(pos, float), 'neg': np.asarray(neg, float), 'blank': np.asarray(geom.blank, bool),
            'pos_sites': np.concatenate(pos_sites) if pos_sites else np.zeros(0),
            'neg_sites': np.concatenate(neg_sites) if neg_sites else np.zeros(0)}


def null_metrics_from_scores(s: Mapping[str, np.ndarray], threshold: float = THRESHOLD) -> dict[str, Any]:
    pos, neg, blank = s['pos'], s['neg'], s['blank']
    nonblank = neg[~blank]
    out = {
        'window_roc_auc_all': _r(auc(pos, neg)),
        'window_roc_auc_nonblank': _r(auc(pos, nonblank)),
        'shifted_null_fp_pct': _r(100.0 * float((s['neg_sites'] >= threshold).mean()), 3) if len(s['neg_sites']) else None,
        'shifted_null_window_fp_pct': _r(100.0 * float((neg >= threshold).mean()), 3) if len(neg) else None,
        'on_bm_site_acceptance_pct': _r(100.0 * float((s['pos_sites'] >= threshold).mean()), 3) if len(s['pos_sites']) else None,
        'n_pos_windows': int(len(pos)), 'n_null_windows': int(len(neg)), 'n_null_windows_nonblank': int(len(nonblank)),
        'n_null_windows_blank': int(blank.sum()), 'n_null_sites': int(len(s['neg_sites'])),
        'n_pos_sites': int(len(s['pos_sites'])),
    }
    return out


def pooled_null_metrics(score_list: Sequence[Mapping[str, np.ndarray]]) -> dict[str, Any]:
    """Raw window / site scores pooled over frames (pilot pooling), then the same statistics."""
    keys = ('pos', 'neg', 'blank', 'pos_sites', 'neg_sites')
    pooled = {k: np.concatenate([np.asarray(s[k]) for s in score_list]) if score_list else np.zeros(0) for k in keys}
    pooled['blank'] = pooled['blank'].astype(bool)
    return null_metrics_from_scores(pooled)


# ================================================================================================ overlap / bg ==
def overlap_vs_brush(pred_mask: np.ndarray, brush: np.ndarray, px_nm: float) -> dict[str, Any]:
    """Agreement with the rough hand-painted brush (v2r2 convention: brush is 1, everything else 0, no ignore)."""
    p = np.asarray(pred_mask, dtype=bool)
    g = np.asarray(brush, dtype=bool)
    cf50 = REG.centerline_f1_nm(p, g, px_nm, tol_nm=50.0)
    cf25 = REG.centerline_f1_nm(p, g, px_nm, tol_nm=25.0)
    cl = REG.cldice(p, g)
    ms = REG.ms_dice(p, g, pixel_size_nm=px_nm, tolerance_nm=10.0)
    sd = REG.surface_distances_nm(p, g, px_nm)
    return {
        'centerline_f1_50nm': _r(cf50['f1']), 'centerline_prec_50nm': _r(cf50['precision']),
        'centerline_rec_50nm': _r(cf50['recall']), 'centerline_f1_25nm': _r(cf25['f1']),
        'cldice': _r(cl['cldice']), 'ms_dice_10nm': _r(ms['ms_dice']), 'assd_nm': _r(sd['assd_nm'], 2),
        'hd95_nm': _r(sd['hd95_nm'], 2),
        '_fg_dice': _r(REG.fg_dice(p, g)),
    }


def confirmed_bg_fp_rate(pred_mask: np.ndarray, bg0: np.ndarray) -> float | None:
    bg = np.asarray(bg0, dtype=bool)
    if not bg.any():
        return None
    return _r(REG.null_fp_area_rate(np.asarray(pred_mask, dtype=bool), bg), 6)


def evaluate_frame(prob: np.ndarray, brush: np.ndarray, bg0: np.ndarray, geom: FrameGeometry,
                   threshold: float = THRESHOLD) -> dict[str, Any]:
    """Full per-frame panel. Returns ``headline`` / ``ablation_diagnostics`` / ``diagnostics`` and raw null scores."""
    pred = np.asarray(prob) >= threshold
    ov = overlap_vs_brush(pred, brush, geom.px_nm)
    fg = ov.pop('_fg_dice')
    scores = null_window_scores(prob, geom)
    nm = null_metrics_from_scores(scores, threshold)
    headline = {k: ov[k] for k in ('centerline_f1_50nm', 'centerline_f1_25nm', 'cldice', 'ms_dice_10nm', 'assd_nm')}
    headline.update({k: nm[k] for k in ('window_roc_auc_all', 'window_roc_auc_nonblank', 'shifted_null_fp_pct')})
    headline['confirmed_bg_fp_rate'] = confirmed_bg_fp_rate(pred, bg0)
    diag = {k: v for k, v in ov.items() if k not in headline}
    diag.update({k: v for k, v in nm.items() if k not in headline})
    diag['pred_fg_px'] = int(pred.sum())
    return {'frame_id': geom.frame_id, 'px_nm': geom.px_nm, 'overlap_reference': 'vs_rough_brush',
            'headline': headline, 'ablation_diagnostics': {'fg_dice_vs_rough_brush': fg}, 'diagnostics': diag,
            '_null_scores': scores}


# ================================================================================================ gap insertion ==
@dataclass
class GapPlan:
    frame_id: str
    gap_index: int
    crop_box: tuple[int, int, int, int]            # r0, c0, r1, c1 on the native frame
    edited_crop: np.ndarray
    route_pts: np.ndarray                          # (N, 2) in crop coordinates
    true_interval: tuple[int, int]                 # (start index, length) on route_pts
    meta: dict


def _chord_dev_nm(pts: np.ndarray, px_nm: float) -> float:
    a, b = pts[0], pts[-1]
    d = b - a
    L = float(np.hypot(*d))
    if L < 1e-9:
        return float('inf')
    rel = pts - a
    return float(np.abs(rel[:, 0] * d[1] - rel[:, 1] * d[0]).max() / L * px_nm)


def _rank(frame_id: str, chain: int, start: int, seed: int) -> int:
    import hashlib
    return int(hashlib.sha256(f'{seed}:{frame_id}:{chain}:{start}'.encode()).hexdigest()[:12], 16)


def plan_gap_insertions(frame_id: str, img: np.ndarray, brush: np.ndarray, bg0: np.ndarray, geom: FrameGeometry,
                        params: Mapping[str, Any] = GAP) -> tuple[list[GapPlan], dict[str, Any]]:
    """Choose up to 4 straight, clean, >= 400 nm reviewed stroke segments and splice a 75-120 nm gap into each.

    Model independent (brush geometry + salted hash only), so every method is scored on identical edits. The gap is a
    patch of same-frame confirmed-null (``bg0``) texture, or a far (>= 450 nm), low-texture fallback region when
    ``bg0`` cannot hold the patch, blended with a 10 nm linear feather. Nothing is resampled.
    """
    px = float(geom.px_nm)
    img = np.asarray(img, dtype=np.float32)
    h, w = img.shape
    seg_sites = int(round(params['segment_nm'] / ST.ARC_STEP_NM)) + 1
    half = seg_sites // 2
    cands = []
    for ci, (c, o) in enumerate(zip(geom.chains, geom.ok)):
        for s0 in range(0, c.n - seg_sites + 1, 5):
            if not o[s0:s0 + seg_sites].all():
                continue
            pts = c.pts[s0:s0 + seg_sites]
            dev = _chord_dev_nm(pts, px)
            if dev > params['max_chord_dev_nm']:
                continue
            cands.append((_rank(frame_id, ci, s0, params['seed']), ci, s0, dev))
    cands.sort()
    chosen = []
    sep_px = params['min_center_sep_nm'] / px
    for _, ci, s0, dev in cands:
        ctr = geom.chains[ci].pts[s0 + half]
        if all(np.hypot(*(ctr - geom.chains[cj].pts[t0 + half])) >= sep_px for cj, t0, _ in chosen):
            chosen.append((ci, s0, dev))
        if len(chosen) >= params['max_gaps_per_frame']:
            break
    rng = np.random.default_rng([params['seed'], int(frame_id.rsplit('_', 1)[-1]) if frame_id[-2:].isdigit() else 0])
    bg = np.asarray(bg0, dtype=bool)
    bg_edt = ndi.distance_transform_edt(bg) if bg.any() else np.zeros(bg.shape)
    fallback_edt = None
    plans: list[GapPlan] = []
    f_nm = params['feather_nm']
    crop = int(params['crop_px'])
    for gi, (ci, s0, dev) in enumerate(chosen):
        c = geom.chains[ci]
        idx = s0 + half
        centre = c.pts[idx]
        nrm = c.normal[idx] / max(np.hypot(*c.normal[idx]), 1e-9)
        tan = np.array([nrm[1], -nrm[0]])
        gap_nm = float(rng.uniform(*params['gap_nm']))
        band_half_nm = 0.5 * float(np.median(c.brush_nm[s0:s0 + seg_sites])) + params['band_margin_nm']
        need_px = math.hypot(gap_nm / 2 + f_nm, band_half_nm + f_nm) / px + 1.0
        src_kind = 'confirmed_bg0'
        cand = np.argwhere(bg_edt >= need_px)
        if not len(cand):
            if fallback_edt is None:
                far = ndi.distance_transform_edt(~np.asarray(brush, bool)) * px >= 450.0
                m = ndi.uniform_filter(img, 31)
                sd = np.sqrt(np.maximum(ndi.uniform_filter(img * img, 31) - m * m, 0))
                thr = np.quantile(sd[far], params['fallback_uniform_quantile']) if far.any() else -1
                fallback_edt = ndi.distance_transform_edt(far & (sd <= thr))
            cand = np.argwhere(fallback_edt >= need_px)
            src_kind = 'far_uniform_fallback'
        if not len(cand):
            continue
        src = cand[rng.integers(len(cand))].astype(float)
        r0 = int(np.clip(round(centre[0]) - crop // 2, 0, max(0, h - crop)))
        c0 = int(np.clip(round(centre[1]) - crop // 2, 0, max(0, w - crop)))
        r1, c1 = min(h, r0 + crop), min(w, c0 + crop)
        sub = img[r0:r1, c0:c1].copy()
        rr, cc = np.mgrid[r0:r1, c0:c1].astype(float)
        dr, dc = rr - centre[0], cc - centre[1]
        a_nm = (dr * tan[0] + dc * tan[1]) * px
        b_nm = (dr * nrm[0] + dc * nrm[1]) * px
        alpha = np.clip(np.minimum((gap_nm / 2 + f_nm - np.abs(a_nm)) / f_nm,
                                   (band_half_nm + f_nm - np.abs(b_nm)) / f_nm), 0.0, 1.0)
        box = alpha > 0
        sr = src[0] + (a_nm[box] * tan[0] + b_nm[box] * nrm[0]) / px
        sc = src[1] + (a_nm[box] * tan[1] + b_nm[box] * nrm[1]) / px
        patch = ndi.map_coordinates(img, [sr, sc], order=1, mode='nearest')
        sub[box] = (1.0 - alpha[box]) * sub[box] + alpha[box] * patch
        route = c.pts[s0:s0 + seg_sites] - np.array([r0, c0], float)
        arc = (np.arange(seg_sites) - half) * ST.ARC_STEP_NM
        inside = np.flatnonzero(np.abs(arc) <= gap_nm / 2)
        plans.append(GapPlan(frame_id, gi, (r0, c0, r1, c1), sub, route, (int(inside[0]), int(len(inside))),
                             {'chain': int(ci), 'start_site': int(s0), 'centre_rc': [_r(centre[0], 1), _r(centre[1], 1)],
                              'gap_nm': _r(gap_nm, 2), 'band_half_nm': _r(band_half_nm, 2), 'feather_nm': f_nm,
                              'chord_dev_nm': _r(dev, 2), 'source': src_kind,
                              'source_rc': [int(src[0]), int(src[1])]}))
    info = {'n_candidates': len(cands), 'n_planned': len(plans),
            'sources': sorted({p.meta['source'] for p in plans}), 'bg0_px': int(bg.sum())}
    return plans, info


def _presence(pred_mask: np.ndarray, pts: np.ndarray, px_nm: float, radius_nm: float) -> np.ndarray:
    if not pred_mask.any():
        return np.zeros(len(pts), bool)
    d = ndi.distance_transform_edt(~pred_mask)
    rc = np.clip(np.rint(pts).astype(int), 0, np.array(pred_mask.shape) - 1)
    return d[rc[:, 0], rc[:, 1]] * px_nm <= radius_nm


def evaluate_artificial_gap_insertion(predict_crop: Callable[[np.ndarray, tuple[int, int, int, int]], np.ndarray],
                                      plans: Sequence[GapPlan], original_img: np.ndarray, px_nm: float,
                                      params: Mapping[str, Any] = GAP, threshold: float = THRESHOLD
                                      ) -> dict[str, Any]:
    """Run ``predict_crop(crop_img, crop_box) -> prob`` on the original and the edited crop of every planned gap.

    ``false_bridge_rate`` = share of *evaluable* inserted gaps the predicted mask (``prob >= 0.5``) bridges (the
    registry ``gap_interval_f1`` rule: the route is "present" over more than half of the inserted interval). A gap is
    evaluable when the unedited prediction covered the inserted interval (>= 50 % present) and the edited prediction
    still covers both flanks (>= 50 % present each): otherwise the method never detected this membrane and a missing
    bridge would be trivial. ``gap_recall`` = share of evaluable gaps matched one-to-one by a predicted gap.
    """
    rad = params['search_radius_nm']
    recs = []
    img = np.asarray(original_img, dtype=np.float32)
    for p in plans:
        r0, c0, r1, c1 = p.crop_box
        pre = np.asarray(predict_crop(img[r0:r1, c0:c1], p.crop_box)) >= threshold
        post = np.asarray(predict_crop(p.edited_crop, p.crop_box)) >= threshold
        s, n = p.true_interval
        idx = np.arange(len(p.route_pts))
        in_gap = (idx >= s) & (idx < s + n)
        feather_sites = int(math.ceil(params['feather_nm'] / ST.ARC_STEP_NM))
        left = idx < s - feather_sites
        right = idx >= s + n + feather_sites
        pre_present = _presence(pre, p.route_pts, px_nm, rad)
        post_present = _presence(post, p.route_pts, px_nm, rad)
        evaluable = bool(pre_present[in_gap].mean() >= params['pre_present_min']
                         and post_present[left].mean() >= params['flank_present_min']
                         and post_present[right].mean() >= params['flank_present_min'])
        g = REG.gap_interval_f1(post, np.zeros(post.shape, np.uint8), p.route_pts, true_gap_intervals=[(s, n)],
                                pixel_size_nm=px_nm, tol_nm=params['match_tol_nm'], min_gap_nm=params['min_gap_nm'],
                                search_radius_nm=rad)
        recs.append({'gap_index': p.gap_index, **p.meta, 'evaluable': evaluable,
                     'bridged': bool(g['false_bridge_rate'] is not None and g['false_bridge_rate'] >= 1.0),
                     'gap_detected': bool(g['tp'] and g['tp'] > 0),
                     'pre_present_in_gap': _r(pre_present[in_gap].mean(), 3),
                     'post_present_in_gap': _r(post_present[in_gap].mean(), 3),
                     'post_present_left': _r(post_present[left].mean(), 3),
                     'post_present_right': _r(post_present[right].mean(), 3)})
    return summarize_gap_records(recs)


def summarize_gap_records(recs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    ev = [r for r in recs if r['evaluable']]
    return {'n_inserted': len(recs), 'n_evaluable': len(ev),
            'false_bridge_rate': _r(np.mean([r['bridged'] for r in ev])) if ev else None,
            'gap_recall': _r(np.mean([r['gap_detected'] for r in ev])) if ev else None,
            'false_bridge_rate_all_inserted': _r(np.mean([r['bridged'] for r in recs])) if recs else None,
            'records': list(recs)}


# ================================================================================================ aggregation ==
def mean_of(rows: Sequence[Mapping[str, Any]], key: str) -> float | None:
    vals = [float(r[key]) for r in rows if r.get(key) is not None and math.isfinite(float(r[key]))]
    return _r(float(np.mean(vals))) if vals else None


def cohort_headline(frame_rows: Sequence[Mapping[str, Any]], null_scores: Sequence[Mapping[str, np.ndarray]],
                    gap_records: Sequence[Mapping[str, Any]] | None) -> dict[str, Any]:
    """Macro (unweighted frame mean) headline metrics + pooled null AUCs + pooled gap insertion summary."""
    heads = [r['headline'] for r in frame_rows]
    out = {f'mean_{k}': mean_of(heads, k) for k in ('centerline_f1_50nm', 'centerline_f1_25nm', 'cldice',
                                                    'ms_dice_10nm', 'assd_nm', 'window_roc_auc_all',
                                                    'window_roc_auc_nonblank', 'shifted_null_fp_pct',
                                                    'confirmed_bg_fp_rate')}
    pooled = pooled_null_metrics(null_scores)
    for k in ('window_roc_auc_all', 'window_roc_auc_nonblank', 'shifted_null_fp_pct', 'shifted_null_window_fp_pct',
              'on_bm_site_acceptance_pct', 'n_pos_windows', 'n_null_windows', 'n_null_windows_nonblank'):
        out[f'pooled_{k}'] = pooled[k]
    if gap_records is not None:
        g = summarize_gap_records(gap_records)
        out.update({'false_bridge_rate': g['false_bridge_rate'], 'gap_recall': g['gap_recall'],
                    'n_gaps_inserted': g['n_inserted'], 'n_gaps_evaluable': g['n_evaluable'],
                    'false_bridge_rate_all_inserted': g['false_bridge_rate_all_inserted']})
    out['n_frames'] = len(frame_rows)
    return out


# ================================================================================================ report validator ==
def _walk_keys(obj: Any, path: str = ''):
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            p = f'{path}.{k}' if path else str(k)
            yield p, k, v
            yield from _walk_keys(v, p)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from _walk_keys(v, f'{path}[{i}]')


def validate_rd_m1_report_separation(report: Mapping[str, Any], split: Mapping[str, Any] | None = None) -> None:
    """Raise ``ValueError`` unless the RD-M1 report keeps the tables apart (SPEC-1.11-RD-03).

    * ``autonomous_b5_baselines`` and ``prompted_diagnostics`` are distinct top-level tables with disjoint method keys,
      and no prompted method (``PROMPTED_METHODS``) appears in any autonomous table (baselines or neural arms);
    * ``headline_metrics`` (and every ``headline`` block) omits rough-brush ``fgDice``;
    * ``rfs_4fold`` uses exactly the ``F0..F3`` validation folds of ``split`` (each val frame scored by models whose
      training set excludes every frame of its own fold).
    """
    for key in ('autonomous_b5_baselines', 'prompted_diagnostics', 'headline_metrics'):
        if key not in report:
            raise ValueError(f'report lacks top-level key {key!r}')
    auto = report['autonomous_b5_baselines']
    prompted = report['prompted_diagnostics']
    if not isinstance(auto, Mapping) or not isinstance(prompted, Mapping):
        raise ValueError('autonomous_b5_baselines and prompted_diagnostics must be separate tables (mappings)')
    if auto is prompted:
        raise ValueError('autonomous and prompted tables are the same object')
    prompted_methods = set(prompted.get('methods', prompted).keys()) if isinstance(prompted.get('methods', prompted),
                                                                                   Mapping) else set()
    autonomous_tables = {'autonomous_b5_baselines': auto}
    if isinstance(report.get('tier1_neural_arms'), Mapping):
        autonomous_tables['tier1_neural_arms'] = report['tier1_neural_arms']
    for tname, table in autonomous_tables.items():
        bad = sorted(set(table) & set(PROMPTED_METHODS))
        if bad:
            raise ValueError(f'prompted methods {bad} appear in autonomous table {tname!r}')
        mixed = sorted(set(table) & (prompted_methods - {'source', 'note', 'split', 'role'}))
        if mixed:
            raise ValueError(f'methods {mixed} appear in both {tname!r} and prompted_diagnostics')
        for m, rec in table.items():
            if isinstance(rec, Mapping) and rec.get('prompted') is True:
                raise ValueError(f'{tname}.{m} is flagged prompted')
    heads = report['headline_metrics']
    if isinstance(heads, Mapping):
        heads = list(heads)
    for h in heads:
        if any(s in str(h).lower().replace('-', '_') for s in FORBIDDEN_HEADLINE_SUBSTRINGS):
            raise ValueError(f'rough-brush fgDice {h!r} appears in headline_metrics')
    for path, k, v in _walk_keys({t: report[t] for t in ('autonomous_b5_baselines', 'tier1_neural_arms')
                                  if t in report}):
        if str(k) == 'headline' and isinstance(v, Mapping):
            bad = [m for m in v if any(s in str(m).lower() for s in FORBIDDEN_HEADLINE_SUBSTRINGS)]
            if bad:
                raise ValueError(f'rough-brush fgDice {bad} appears in a headline block at {path}')
    if 'rfs_4fold' in auto:
        rfs = auto['rfs_4fold']
        folds = rfs.get('folds') if isinstance(rfs, Mapping) else None
        if not isinstance(folds, Mapping):
            raise ValueError('rfs_4fold lacks its fold record')
        if split is not None:
            ref = {k: sorted(v['val']) for k, v in split['tem_cv_folds'].items()}
            got = {k: sorted(v['val']) for k, v in folds.items()}
            if got != ref:
                raise ValueError(f'rfs_4fold folds {got} differ from split F0..F3 {ref}')
        for k, v in folds.items():
            train = set(v.get('train', []))
            leak = train & set(v['val'])
            if leak:
                raise ValueError(f'rfs_4fold fold {k} trains on its own validation frames {sorted(leak)}')
            if split is not None:
                others = {f for kk, vv in split['tem_cv_folds'].items() if kk != k for f in vv['val']}
                if train != others:
                    raise ValueError(f'rfs_4fold fold {k} training set {sorted(train)} != other folds {sorted(others)}')
