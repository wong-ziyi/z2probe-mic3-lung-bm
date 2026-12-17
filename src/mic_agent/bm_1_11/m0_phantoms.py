"""RD-M0 phantom calibration: freeze measurability thresholds from synthetic data only (B-2, plan section 1.3).

Two synthetic checks, no tissue pixels:

1. Known ``(t, theta, s)`` planar-slab projection. A band of true thickness ``t`` whose normal is tilted by ``theta``
   inside a section of thickness ``s`` is projected numerically along the beam. The measured support width must equal
   ``w_app = t / cos(theta) + s * tan(theta)`` and the measured edge ramp must equal ``s * tan(theta)``. ``M_grazing``
   is purely observable: a site is grazing iff its measured ramp exceeds the operational sharpness cutoff
   ``w_op(px) = max(2 * px, 10 nm)`` (the true angle is never available on tissue and is never used). Under this ideal
   model a site is measurable iff ``theta <= atan(w_op / s)``: 11.31..16.37 deg at ``s = 50 nm`` and 8.13..11.85 deg at
   ``s = 70 nm`` across the eligible tiers 2.547548..7.345147 nm/px. Every tier passes 0..8 deg; ``>= 15 deg`` is
   flagged at every tier ``<= 5.510343 nm/px`` and ``>= 18 deg`` at every tier including 7.345147 nm/px (where
   ``50 * tan(15 deg) = 13.40 nm < 14.69 nm`` is still measurable).
2. ``scripts/mic_bio_loss_registry.py:generate_em_bm_phantom`` (seeds 9000..9005, ``rough_brush`` mode): the RD-02
   ``eroded_rim_255`` core is compared with the rough brush against the phantom's true membrane.

The single sharpness threshold ``w_sharp_nm == w_blur_max_nm == 10.0`` (operational ``max(2 * px, 10 nm)``) is frozen
here and never loosened after RD-M1 (B-3).
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from . import REPO_ROOT, load_script_module
from .targets import BG_MIN_DIST_NM, CORE_HALF_NM, erode_brush_core

SCHEMA = '1.11_rd_m0_thresholds/v1'
W_SHARP_NM = 10.0
W_BLUR_MAX_NM = 10.0
T_GRID_NM = (45.0, 70.0, 95.0)
S_GRID_NM = (50.0, 70.0)
THETA_GRID_DEG = (0.0, 5.0, 8.0, 11.0, 15.0, 18.0, 22.0, 30.0)
GRAZING_DEG = 15.0            # guaranteed flag angle at tiers <= GRAZING_15_MAX_TIER_NM (not a ground-truth rule)
GRAZING_DEG_ALL_TIERS = 18.0  # guaranteed flag angle at every eligible tier
GRAZING_15_MAX_TIER_NM = 5.510343
PHANTOM_SEEDS = tuple(range(9000, 9006))
QUALIFICATION = ('conditional on ideal planar-slab geometry; real-tissue PSF/defocus can widen ramps independently '
                 'of tilt')
TIERS_NM_PER_PX = (2.547548, 3.37705, 4.187873, 5.510343, 7.345147, 7.0)
ELIGIBLE_TIERS_NM_PER_PX = (2.547548, 3.37705, 4.187873, 5.510343, 7.345147)   # TEM <= 7.35 nm/px


def operational_w_sharp_nm(pixel_size_nm: float, w_sharp_nm: float = W_SHARP_NM) -> float:
    return max(2.0 * float(pixel_size_nm), float(w_sharp_nm))


def projected_profile(t_nm: float, theta_deg: float, s_nm: float, dx_nm: float = 0.02,
                      nz: int = 2001) -> tuple[np.ndarray, np.ndarray]:
    """Beam path length through a tilted slab ``|x cos(th) + (z - s/2) sin(th)| <= t/2`` for ``z in [0, s]``."""
    th = math.radians(theta_deg)
    half_extent = (t_nm + s_nm * math.sin(th)) / (2.0 * math.cos(th)) + 5.0
    x = np.arange(-half_extent, half_extent + dx_nm, dx_nm)
    z = np.linspace(0.0, s_nm, nz)
    dz = s_nm / (nz - 1)
    inside = np.abs(x[:, None] * math.cos(th) + (z[None, :] - s_nm / 2.0) * math.sin(th)) <= t_nm / 2.0
    w = np.full(nz, dz)
    w[0] = w[-1] = dz / 2.0
    return x, (inside * w[None, :]).sum(axis=1)


def measure_profile(x: np.ndarray, p: np.ndarray, rel_tol: float = 1e-3) -> dict[str, float]:
    """Support width (``p > 0``) and the mean of the two edge ramps (support edge to ``(1 - rel_tol)`` of the plateau)."""
    top = float(p.max())
    on = np.flatnonzero(p > rel_tol * top)
    plateau = np.flatnonzero(p >= (1.0 - rel_tol) * top)
    support = float(x[on[-1]] - x[on[0]])
    ramp = 0.5 * (float(x[plateau[0]] - x[on[0]]) + float(x[on[-1]] - x[plateau[-1]]))
    return {'support_nm': support, 'ramp_nm': ramp, 'plateau_nm': float(x[plateau[-1]] - x[plateau[0]])}


def theta_max_deg(w_sharp_nm: float, s_nm: float) -> float:
    """Largest tilt whose ideal ramp ``s * tan(theta)`` stays within ``w_sharp_nm``."""
    return math.degrees(math.atan(float(w_sharp_nm) / float(s_nm)))


def grazing_flag(ramp_nm: float, pixel_size_nm: float, w_sharp_nm: float = W_SHARP_NM) -> bool:
    """Observable ``M_grazing`` rule: the measured edge ramp exceeds ``max(2 * px, w_sharp)``. No true angle is used."""
    return bool(float(ramp_nm) > operational_w_sharp_nm(pixel_size_nm, w_sharp_nm))


def slab_calibration(t_grid: Sequence[float] = T_GRID_NM, s_grid: Sequence[float] = S_GRID_NM,
                     theta_grid: Sequence[float] = THETA_GRID_DEG, w_sharp_nm: float = W_SHARP_NM,
                     tiers_nm_per_px: Sequence[float] = TIERS_NM_PER_PX, tol_nm: float = 0.5) -> dict[str, Any]:
    """Numerical slab projections, judged at every pixel-size tier with the operational cutoff ``max(2 * px, 10)``.

    Raises ``ValueError`` unless (a) the projection matches the slab formula, (b) 0..8 deg is measurable at every tier
    and section thickness, (c) every ``>= 15 deg`` site is flagged at every tier ``<= 5.510343 nm/px`` and (d) every
    ``>= 18 deg`` site is flagged at every tier. (c) and (d) are checked only when the grid holds such angles.
    """
    geo, max_err_w, max_err_r = [], 0.0, 0.0
    for s in s_grid:
        for t in t_grid:
            for th in theta_grid:
                x, p = projected_profile(t, th, s)
                m = measure_profile(x, p)
                w_pred = t / math.cos(math.radians(th)) + s * math.tan(math.radians(th))
                r_pred = s * math.tan(math.radians(th))
                if s * math.tan(math.radians(th)) > t / math.cos(math.radians(th)):
                    r_pred = t / math.cos(math.radians(th))        # no plateau: ramp ends at the peak
                err_w, err_r = abs(m['support_nm'] - w_pred), abs(m['ramp_nm'] - r_pred)
                max_err_w, max_err_r = max(max_err_w, err_w), max(max_err_r, err_r)
                geo.append({'t_nm': t, 's_nm': s, 'theta_deg': th, 'w_app_pred_nm': round(w_pred, 4),
                            'w_app_meas_nm': round(m['support_nm'], 4), 'ramp_pred_nm': round(r_pred, 4),
                            'ramp_meas_nm': round(m['ramp_nm'], 4), '_ramp': m['ramp_nm']})
    if max_err_w > tol_nm or max_err_r > tol_nm:
        raise ValueError(f'numerical projection disagrees with the slab formula: {max_err_w:.3f} / {max_err_r:.3f} nm')
    # Base rows at the frozen w_sharp (10 nm): grazing is purely the observable ramp rule, never the true angle.
    rows = []
    for g in geo:
        measurable = g['_ramp'] <= w_sharp_nm
        rows.append({k: v for k, v in g.items() if k != '_ramp'} | {'measurable_ramp_le_w_sharp': measurable,
                                                                     'grazing_flag': not measurable})
    theta_max = {f'{s:.1f}': round(theta_max_deg(w_sharp_nm, s), 2) for s in s_grid}
    by_theta = {}
    for th in theta_grid:
        sel = [r for r in rows if r['theta_deg'] == th]
        by_theta[f'{th:g}'] = {'measurable_fraction': sum(r['measurable_ramp_le_w_sharp'] for r in sel) / len(sel),
                               'grazing_fraction': sum(r['grazing_flag'] for r in sel) / len(sel)}
    # Every tier at its operational cutoff max(2 * px, w_sharp).
    per_tier, ok_0_8, ok_15, ok_18 = {}, True, True, True
    for px in sorted(tiers_nm_per_px):
        w_op = operational_w_sharp_nm(px, w_sharp_nm)
        flags = [(g['theta_deg'], grazing_flag(g['_ramp'], px, w_sharp_nm)) for g in geo]
        pass_0_8 = all(not f for th, f in flags if th <= 8.0)
        ge15 = [f for th, f in flags if th >= GRAZING_DEG]
        ge18 = [f for th, f in flags if th >= GRAZING_DEG_ALL_TIERS]
        flag_15, flag_18 = bool(ge15) and all(ge15), bool(ge18) and all(ge18)
        ok_0_8 &= pass_0_8
        if ge15 and px <= GRAZING_15_MAX_TIER_NM:
            ok_15 &= flag_15
        if ge18:
            ok_18 &= flag_18
        per_tier[repr(float(px))] = {
            'w_op_nm': round(w_op, 6),
            'theta_max_deg_by_section_nm': {f'{s:.1f}': round(theta_max_deg(w_op, s), 2) for s in s_grid},
            'passes_0_to_8_deg': pass_0_8, 'flags_ge_15_deg': flag_15, 'flags_ge_18_deg': flag_18,
            'measurable_fraction_by_theta_deg': {f'{th:g}': sum(not f for t2, f in flags if t2 == th) /
                                                 sum(1 for t2, _ in flags if t2 == th) for th in theta_grid}}
    if not (ok_0_8 and ok_15 and ok_18):
        raise ValueError(f'phantom calibration failed at the operational cutoffs: 0..8 deg pass {ok_0_8}, '
                         f'>= {GRAZING_DEG:g} deg flagged at tiers <= {GRAZING_15_MAX_TIER_NM} {ok_15}, '
                         f'>= {GRAZING_DEG_ALL_TIERS:g} deg flagged at all tiers {ok_18}')
    return {'rows': rows, 'max_abs_err_support_nm': round(max_err_w, 4), 'max_abs_err_ramp_nm': round(max_err_r, 4),
            'tolerance_nm': tol_nm, 'theta_max_deg_by_section_nm': theta_max, 'by_theta_deg': by_theta,
            'grazing_rule': 'grazing_flag = measured ramp > max(2 * px, w_sharp_nm); no ground-truth angle',
            'per_tier': per_tier,
            'passes_0_to_8_deg': ok_0_8,
            'flags_ge_15_deg_at_tiers_le_5_510343': ok_15,
            'flags_ge_18_deg_at_all_tiers': ok_18,
            'flags_ge_15_deg_at_all_tiers': all(v['flags_ge_15_deg'] for v in per_tier.values())}


def registry_phantom_check(seeds: Sequence[int] = PHANTOM_SEEDS) -> dict[str, Any]:
    """Core vs rough brush against the true membrane of the registry's synthetic EM phantoms."""
    reg = load_script_module('mic_bio_loss_registry', REPO_ROOT)
    out = []
    for seed in seeds:
        ph = reg.generate_em_bm_phantom(seed, size=192, label_mode='rough_brush')
        brush = ph['train_target'] == 1
        truth = ph['gt_true'].astype(bool)
        px = float(ph['pixel_size_nm'])
        core = erode_brush_core(brush, px)
        out.append({'seed': seed, 'pixel_size_nm': px, 'brush_px': int(brush.sum()), 'core_px': int(core.sum()),
                    'brush_precision_vs_truth': round(float((brush & truth).sum() / max(1, brush.sum())), 4),
                    'core_precision_vs_truth': round(float((core & truth).sum() / max(1, core.sum())), 4),
                    'core_subset_of_brush': bool(not (core & ~brush).any())})
    return {'seeds': list(seeds), 'per_seed': out,
            'mean_brush_precision': round(float(np.mean([r['brush_precision_vs_truth'] for r in out])), 4),
            'mean_core_precision': round(float(np.mean([r['core_precision_vs_truth'] for r in out])), 4),
            'evidence': 'measured (synthetic)'}


def frozen_thresholds(include_registry_phantoms: bool = True) -> dict[str, Any]:
    if W_SHARP_NM != W_BLUR_MAX_NM:
        raise ValueError('w_sharp_nm must equal w_blur_max_nm')
    slab = slab_calibration()
    out = {
        'schema_version': SCHEMA,
        'date_jst': '2026-12-15',
        'frozen_before': 'RD-M1 (B-2); never loosened after any RD-M1 run (B-3)',
        'tissue_pixels_read': 0,
        'inputs': 'synthetic only: numerical planar-slab projection + mic_bio_loss_registry.generate_em_bm_phantom',
        'w_sharp_nm': W_SHARP_NM,
        'w_blur_max_nm': W_BLUR_MAX_NM,
        'operational_w_sharp_rule': 'max(2.0 * pixel_size_nm, 10.0)',
        'operational_w_sharp_nm_by_tier': {repr(float(px)): operational_w_sharp_nm(px) for px in TIERS_NM_PER_PX},
        'valid_flank': 'ramp <= w_sharp AND z >= z_min',
        'section_thickness_nm_candidates': list(S_GRID_NM),
        'theta_max_deg_by_section_nm': slab['theta_max_deg_by_section_nm'],
        'theta_max_deg_by_tier_and_section_nm': {k: v['theta_max_deg_by_section_nm']
                                                 for k, v in slab['per_tier'].items()},
        'grazing_rule': 'M_grazing iff measured edge ramp > max(2.0 * pixel_size_nm, 10.0) (observable only; the '
                        'true tilt is never used)',
        'grazing_guaranteed_deg': {f'tiers_le_{GRAZING_15_MAX_TIER_NM:g}_nm_per_px': GRAZING_DEG,
                                   'all_tiers': GRAZING_DEG_ALL_TIERS},
        'qualification': QUALIFICATION,
        'site_taxonomy_order': ['X_tier', 'X_fov', 'X_collagen', 'M_grazing', 'M_low_contrast_or_unmeasurable',
                                'M_single', 'M_dual'],
        'x_tier_min_nm_per_px': 12.13,
        'x_fov_edge_nm': 200.0,
        'min_sites_for_agg': 30,
        'min_gap_nm_primary': 25.0,
        'min_gap_nm_secondary': 50.0,
        'profile_width_nm': 50.0,
        'thickness_cutoff_nm_per_px': 7.35,
        'targets': {'core_half_nm': CORE_HALF_NM, 'bg_min_dist_nm': BG_MIN_DIST_NM,
                    'primary_mode': 'eroded_rim_255', 'ablation_mode': 'rough_brush (A0_rough_L1 only)',
                    'lambda_edt_on_brush_rims': 0.0},
        'h1_2b': {'widths_nm': [44, 65, 90, 120, 144], 'jitter_fraction': 0.1, 'jitter_corr_nm': 150.0,
                  'match_nm': 50.0, 'max_median_shift_nm': 5.0, 'comparison': 'unrounded',
                  'min_common_m_dual_sites_per_frame': 30, 'k_min_frames': 8,
                  'k_min_rule': 'actual count of <= 7.35 nm/px frames in the RD-M0 reserved pool (8 of 8)',
                  'train_fold': 'F0', 'claim_ceiling': 'brush-invariant apparent 2D width (never physical thickness '
                                                       'accuracy; DEC-39)'},
        'slab_calibration': slab,
    }
    if include_registry_phantoms:
        out['registry_phantoms'] = registry_phantom_check()
    return out
