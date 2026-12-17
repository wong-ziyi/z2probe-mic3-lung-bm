#!/usr/bin/env python3
"""Plug-and-play Evaluation Metric Suite, Loss Function Registry (L0-L8),
and Controlled Synthetic Biophysical Phantom Benchmark for MIC Hackathon 3
Challenges 1.11 (Lung Basement Membrane) and 1.19 (TileBac Envelope).

MIT-clean implementation (no GPL/AGPL/non-commercial dependencies).
Works in pure NumPy/SciPy/scikit-image for all metrics and reference loss
evaluations, and provides full autograd PyTorch nn.Module / functional APIs
when PyTorch is installed.

Loss Registry (all support ignore_index=255 and empty-foreground safe fallback):
  L0: ce                         Cross-entropy on valid pixels
  L1: ce_dice                    0.5 CE + 0.5 foreground soft Dice (nnU-Net / #1 default)
  L2: mse                        Squared probability error (Weka/Timm-style)
  L3: dice                       Pure foreground soft Dice
  L4: ce_dice_cldice             0.5 CE + 0.25 Dice + 0.25 soft-clDice (Shit et al. CVPR 2021)
  L5: partial_ce_skeleton_recall 0.5 partial CE + 0.5 Skeleton Recall (Kirchhoff et al. ECCV 2024)
  L6: ce_dice_cbdice_surrogate   CE and Dice with a custom cbDice-inspired term
  L7: ce_dice_image_tv_crf       CE and Dice with normalized image-weighted total variation
  L8: ce_dice_z_continuity       Native-voxel 3D anisotropic CE/Dice + Z-continuity (Fatehi et al. 2026)

Usage:
  python scripts/mic_bio_loss_registry.py --list
  ~/.venvs/mic_toolcards/bin/python scripts/mic_bio_loss_registry.py \\
      --run-phantom-benchmark \\
      --out /tmp/mic-bio-phantom-v2.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import scipy
import skimage
from scipy.ndimage import (
    binary_dilation,
    binary_erosion,
    convolve,
    distance_transform_edt,
    gaussian_filter,
    gaussian_filter1d,
    maximum_filter,
    minimum_filter,
)
from scipy.optimize import linear_sum_assignment
from scipy.special import expit
from scipy.stats import rankdata
from skimage.filters import sato
from skimage.morphology import skeletonize

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover - verified explicitly in no-torch venv
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False


REPO_ROOT = Path(__file__).resolve().parents[1]
IGNORE_INDEX = 255


# ============================================================================
# 1. LOSS REGISTRY METADATA
# ============================================================================
@dataclass(frozen=True)
class LossSpec:
    loss_id: str
    name: str
    formula: str
    reference: str
    needs_image: bool = False
    is_3d: bool = False
    handles_ignore_255: bool = True
    empty_fg_fallback: str = "ce_on_valid_pixels"
    recommended_for: str = ""


LOSS_SPECS: tuple[LossSpec, ...] = (
    LossSpec(
        loss_id="L0",
        name="ce",
        formula="CE(logits, target; ignore_index=255)",
        reference="Standard pixel cross-entropy baseline",
        recommended_for="Control baseline; under-weights thin <5% foreground bands",
    ),
    LossSpec(
        loss_id="L1",
        name="ce_dice",
        formula="0.5 * CE + 0.5 * (1 - fg_soft_Dice)",
        reference="nnU-Net default (Isensee et al. 2021); Sireesiru 1.19 U-Net; Member #1 L1",
        recommended_for="Default strong segmentation baseline for imbalanced (<5% fg) EM membranes",
    ),
    LossSpec(
        loss_id="L2",
        name="mse",
        formula="mean((p_fg - y)^2) on valid pixels (target != 255)",
        reference="Fiji/Weka 3.8 MultilayerPerceptron squared error (Kerkhoff & Timm 2026); Koch L2",
        recommended_for="Host-paper ablation comparator only; weaker gradients near 0/1 than CE",
    ),
    LossSpec(
        loss_id="L3",
        name="dice",
        formula="1 - fg_soft_Dice (per-foreground-sample mean; CE fallback if batch has no fg)",
        reference="Milletari et al. (2016) V-Net Dice loss",
        recommended_for="Severe foreground imbalance ablation; can be noisy without CE anchor",
    ),
    LossSpec(
        loss_id="L4",
        name="ce_dice_cldice",
        formula="0.5 * CE + 0.25 * (1 - fg_soft_Dice) + 0.25 * (1 - soft_clDice)",
        reference="Shit et al. (CVPR 2021) clDice: topology-preserving tubular segmentation",
        recommended_for="Fixing broken contours; audit false-bridge rate on real biological gaps",
    ),
    LossSpec(
        loss_id="L5",
        name="partial_ce_skeleton_recall",
        formula="0.5 * partial_CE(valid) + 0.5 * (1 - SkeletonRecall(p_fg, skel(y==1)))",
        reference="Adapted from Kirchhoff et al. (ECCV 2024) with partial CE, foreground-only skeleton dilation and Dice omitted",
        recommended_for="Rough/incomplete curvilinear annotations (1.11): enforces interior connectivity without overfitting rough brush edges",
    ),
    LossSpec(
        loss_id="L6",
        name="ce_dice_cbdice_surrogate",
        formula="0.5 * CE + 0.25 * (1 - fg_soft_Dice) + 0.25 * (1 - mean(H, ring_Dice)); H alone if ring lacks either class",
        reference="Custom surrogate inspired by Shi et al. (MICCAI 2024). H is the harmonic mean of soft skeleton precision and inverse-GT-radius-weighted skeleton recall. Ring Dice uses the one-pixel dilated GT boundary on valid pixels.",
        recommended_for="Jointly preserving centerline topology and physical width/boundary fidelity across mixed magnifications",
    ),
    LossSpec(
        loss_id="L7",
        name="ce_dice_image_tv_crf",
        formula="0.5 * partial_CE(valid) + 0.35 * (1 - fg_soft_Dice) + 0.15 * sum(w_ij * |p_i - p_j|) / max(sum(w_ij), 1e-8)",
        reference="Inspired by Obukhov et al. (2019) Potts energy, adapted to normalized TV on probabilities. Within the spatial radius, w_ij = exp(-d_ij^2/(2*sigma_xy^2) - (I_i-I_j)^2/(2*sigma_i^2)); optionally require both pixels valid.",
        needs_image=True,
        recommended_for="Rough brush labels with 255 collars: penalizes probability changes more strongly in regions of similar intensity",
    ),
    LossSpec(
        loss_id="L8",
        name="ce_dice_z_continuity",
        formula="alpha * (0.5*CE + 0.5*Dice)(valid) + beta * mean(|p_z - p_{z-1}|) over all Z pairs",
        reference="Sparse-Z adaptation of Fatehi et al. (2026): supervised CE/Dice with adjacent probability differences on every Z pair",
        is_3d=True,
        recommended_for="Anisotropic 3D SBF-SEM stacks with sparse Z-slice labels (e.g. slice 0031 + unlabelled 0025-0030)",
    ),
)

LOSS_ALIAS_MAP: dict[str, str] = {}
for _spec in LOSS_SPECS:
    LOSS_ALIAS_MAP[_spec.loss_id.lower()] = _spec.loss_id
    LOSS_ALIAS_MAP[_spec.name.lower()] = _spec.loss_id

LOSS_ALIAS_MAP.update({"ce_dice_cbdice": "L6", "ce_dice_gated_crf": "L7"})

SPEC_BY_ID: dict[str, LossSpec] = {s.loss_id: s for s in LOSS_SPECS}


def resolve_loss_id(name_or_id: str) -> str:
    key = name_or_id.strip().lower()
    if key not in LOSS_ALIAS_MAP:
        raise ValueError(
            f"Unknown loss {name_or_id!r}. Valid IDs/names: "
            + ", ".join(f"{s.loss_id} ({s.name})" for s in LOSS_SPECS)
        )
    return LOSS_ALIAS_MAP[key]


# ============================================================================
# 2. UNIFIED EVALUATION METRIC SUITE (PURE NUMPY/SCIPY/SKIMAGE)
# ============================================================================
def _binary_mask(mask: np.ndarray, name: str, *, allow_ignore: bool = False) -> np.ndarray:
    raw = np.asarray(mask)
    if raw.dtype == bool:
        return raw
    allowed = (0, 1, IGNORE_INDEX) if allow_ignore else (0, 1)
    if not np.issubdtype(raw.dtype, np.integer) or not np.isin(raw, allowed).all():
        raise ValueError(f"{name} must be boolean or contain only integer labels {allowed}")
    return raw == 1


def _unified_ignore(gt: np.ndarray, ignore_mask: np.ndarray | None) -> np.ndarray:
    raw = np.asarray(gt)
    ignored = raw == IGNORE_INDEX
    if ignore_mask is not None:
        explicit = _binary_mask(ignore_mask, "ignore_mask", allow_ignore=False)
        if explicit.shape != raw.shape:
            raise ValueError(f"ignore_mask shape {explicit.shape} != {raw.shape}")
        ignored |= explicit
    return ignored


def _apply_ignore(
    pred: np.ndarray,
    gt: np.ndarray,
    ignore_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p = _binary_mask(pred, "pred")
    g = _binary_mask(gt, "gt", allow_ignore=True)
    if p.shape != g.shape:
        raise ValueError(f"Shape mismatch: pred {p.shape} vs gt {g.shape}")
    valid = ~_unified_ignore(gt, ignore_mask)
    return p & valid, g & valid, valid


def fg_dice(
    pred: np.ndarray,
    gt: np.ndarray,
    ignore_mask: np.ndarray | None = None,
) -> float | None:
    """Foreground Dice coefficient on valid (non-ignored) pixels."""
    p, g, valid = _apply_ignore(pred, gt, ignore_mask)
    if not valid.any():
        return None
    denom = int(p.sum()) + int(g.sum())
    if denom == 0:
        return 1.0
    tp = int((p & g).sum())
    return float(2.0 * tp / denom)


def _skeleton_arc_weights(skel: np.ndarray) -> np.ndarray:
    """Per-pixel arc-length weights (in px) correcting sqrt(2) diagonal steps."""
    sk = np.asarray(skel, dtype=bool)
    if not sk.any():
        return np.zeros(sk.shape, dtype=np.float64)
    k4 = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.float64)
    kd = np.array([[1, 0, 1], [0, 0, 0], [1, 0, 1]], dtype=np.float64)
    n4 = convolve(sk.astype(np.float64), k4, mode="constant", cval=0.0)
    nd = convolve(sk.astype(np.float64), kd, mode="constant", cval=0.0)
    w = 0.5 * (n4 + math.sqrt(2.0) * nd)
    # Endpoints (deg 1) get half-step >= 0.5; isolated pixels get 1.0
    w[sk & ((n4 + nd) == 0)] = 1.0
    return w * sk


def ms_dice(
    pred: np.ndarray,
    gt: np.ndarray,
    tolerance_px: float = 1.5,
    ignore_mask: np.ndarray | None = None,
    *,
    pixel_size_nm: float | None = None,
    tolerance_nm: float | None = None,
) -> dict[str, float | None]:
    """Midsurface / skeleton-tolerance Dice (Seghiri et al. 2026, TomoSegNet).

    Computes 1-px skeletons S_pred and S_gt inside valid pixels; a skeleton pixel
    is matched if within ``tolerance_px`` Euclidean distance of the opposite skeleton.
    """
    if (pixel_size_nm is None) != (tolerance_nm is None):
        raise ValueError("pixel_size_nm and tolerance_nm must be provided together")
    if pixel_size_nm is not None and tolerance_nm is not None:
        if not all(math.isfinite(x) and x > 0 for x in (pixel_size_nm, tolerance_nm)):
            raise ValueError("pixel_size_nm and tolerance_nm must be finite and positive")
        tolerance_px = float(tolerance_nm) / float(pixel_size_nm)
    p, g, valid = _apply_ignore(pred, gt, ignore_mask)
    if not valid.any():
        return {"ms_dice": None, "ms_precision": None, "ms_recall": None}
    sp = skeletonize(p) if p.any() else np.zeros_like(p)
    sg = skeletonize(g) if g.any() else np.zeros_like(g)
    np_pts = int(sp.sum())
    ng_pts = int(sg.sum())
    if np_pts == 0 and ng_pts == 0:
        return {"ms_dice": 1.0, "ms_precision": 1.0, "ms_recall": 1.0}
    if np_pts == 0 or ng_pts == 0:
        return {"ms_dice": 0.0, "ms_precision": 0.0, "ms_recall": 0.0}
    dt_g = distance_transform_edt(~sg)
    dt_p = distance_transform_edt(~sp)
    prec = float((dt_g[sp] <= tolerance_px).mean())
    rec = float((dt_p[sg] <= tolerance_px).mean())
    denom = prec + rec
    score = float(2.0 * prec * rec / denom) if denom > 0.0 else 0.0
    return {"ms_dice": score, "ms_precision": prec, "ms_recall": rec}


def cldice(
    pred: np.ndarray,
    gt: np.ndarray,
    ignore_mask: np.ndarray | None = None,
) -> dict[str, float | None]:
    """Hard topological clDice (Shit et al. CVPR 2021)."""
    p, g, valid = _apply_ignore(pred, gt, ignore_mask)
    if not valid.any():
        return {"cldice": None, "tprec": None, "tsens": None}
    sp = skeletonize(p) if p.any() else np.zeros_like(p)
    sg = skeletonize(g) if g.any() else np.zeros_like(g)
    np_pts = int(sp.sum())
    ng_pts = int(sg.sum())
    if np_pts == 0 and ng_pts == 0:
        return {"cldice": 1.0, "tprec": 1.0, "tsens": 1.0}
    if np_pts == 0 or ng_pts == 0:
        return {"cldice": 0.0, "tprec": 0.0, "tsens": 0.0}
    tprec = float((sp & g).sum() / np_pts)
    tsens = float((sg & p).sum() / ng_pts)
    denom = tprec + tsens
    score = float(2.0 * tprec * tsens / denom) if denom > 0.0 else 0.0
    return {"cldice": score, "tprec": tprec, "tsens": tsens}


def centerline_f1_nm(
    pred: np.ndarray,
    gt: np.ndarray,
    pixel_size_nm: float,
    tol_nm: float = 50.0,
    ignore_mask: np.ndarray | None = None,
) -> dict[str, float | None]:
    """Arc-length-weighted bidirectional centerline precision/recall/F1 within tol_nm."""
    if not math.isfinite(pixel_size_nm) or pixel_size_nm <= 0.0:
        raise ValueError(f"pixel_size_nm must be finite > 0, got {pixel_size_nm}")
    p, g, valid = _apply_ignore(pred, gt, ignore_mask)
    if not valid.any():
        return {"f1": None, "precision": None, "recall": None, "pred_len_nm": 0.0, "gt_len_nm": 0.0}
    sp = skeletonize(p) if p.any() else np.zeros_like(p)
    sg = skeletonize(g) if g.any() else np.zeros_like(g)
    wp = _skeleton_arc_weights(sp) * pixel_size_nm
    wg = _skeleton_arc_weights(sg) * pixel_size_nm
    len_p = float(wp.sum())
    len_g = float(wg.sum())
    if len_p == 0.0 and len_g == 0.0:
        return {
            "f1": 1.0,
            "precision": 1.0,
            "recall": 1.0,
            "pred_len_nm": 0.0,
            "gt_len_nm": 0.0,
        }
    if len_p == 0.0 or len_g == 0.0:
        return {
            "f1": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "pred_len_nm": len_p,
            "gt_len_nm": len_g,
        }
    tol_px = tol_nm / pixel_size_nm
    dt_g = distance_transform_edt(~sg)
    dt_p = distance_transform_edt(~sp)
    prec = float(wp[sp & (dt_g <= tol_px)].sum() / len_p)
    rec = float(wg[sg & (dt_p <= tol_px)].sum() / len_g)
    denom = prec + rec
    f1 = float(2.0 * prec * rec / denom) if denom > 0.0 else 0.0
    return {
        "f1": f1,
        "precision": prec,
        "recall": rec,
        "pred_len_nm": len_p,
        "gt_len_nm": len_g,
    }


def surface_distances_nm(
    pred: np.ndarray,
    gt: np.ndarray,
    pixel_size_nm: float,
    ignore_mask: np.ndarray | None = None,
) -> dict[str, float | None]:
    """Average Symmetric Surface Distance (ASSD) and 95th-percentile Hausdorff (HD95) in nm."""
    p, g, valid = _apply_ignore(pred, gt, ignore_mask)
    if not p.any() or not g.any():
        return {"assd_nm": None, "hd95_nm": None}
    struct = np.ones((3, 3), dtype=bool)
    bp = p & ~binary_erosion(p, structure=struct, border_value=0)
    bg = g & ~binary_erosion(g, structure=struct, border_value=0)
    ign_adj = binary_dilation(~valid, structure=struct) & valid
    bp = bp & ~ign_adj
    bg = bg & ~ign_adj
    if not bp.any() or not bg.any():
        return {"assd_nm": None, "hd95_nm": None}
    dt_g = distance_transform_edt(~bg) * pixel_size_nm
    dt_p = distance_transform_edt(~bp) * pixel_size_nm
    d_pg = dt_g[bp]
    d_gp = dt_p[bg]
    assd = float(0.5 * (float(d_pg.mean()) + float(d_gp.mean())))
    all_d = np.concatenate([d_pg, d_gp])
    hd95 = float(np.percentile(all_d, 95.0))
    return {"assd_nm": assd, "hd95_nm": hd95}


def null_fp_area_rate(
    pred: np.ndarray, confirmed_bg_mask: np.ndarray, ignore_mask: np.ndarray | None = None
) -> float | None:
    """Fraction of confirmed-background pixels predicted as positive."""
    bg_checked = _binary_mask(confirmed_bg_mask, "confirmed_bg_mask", allow_ignore=False)
    p, bg, _ = _apply_ignore(pred, bg_checked, ignore_mask)
    denom = int(bg.sum())
    if denom == 0:
        return None
    return float((p & bg).sum() / denom)


def median_width_px(mask: np.ndarray, ignore_mask: np.ndarray | None = None) -> float | None:
    """Estimate width as twice the median EDT sampled on valid skeletons bounded by confirmed background.

    For straight bands the discrete EDT adds 1 px to odd widths (a 1 px line
    has EDT 1 and estimated width 2 px). Even widths such as 4, 10 and 14 px
    are exact. Returns None if mask has no valid foreground, no confirmed
    background, or every skeleton pixel sits closer to an ignore region than
    to confirmed background.
    """
    raw = np.asarray(mask)
    m = _binary_mask(raw, "mask", allow_ignore=True)
    valid = ~_unified_ignore(raw, ignore_mask)
    m_valid = m & valid
    confirmed_bg = (~m) & valid
    if not m_valid.any() or not confirmed_bg.any():
        return None
    sk = skeletonize(m_valid)
    if not sk.any():
        return None
    d_bg = distance_transform_edt(~confirmed_bg)
    if (~valid).any():
        d_ign = distance_transform_edt(valid)
        sk = sk & (d_bg < d_ign)
        if not sk.any():
            return None
    return float(2.0 * np.median(d_bg[sk]))


def _linear_runs(flag: np.ndarray, min_len: int = 5) -> list[tuple[int, int]]:
    arr = np.asarray(flag, dtype=bool)
    if not arr.any():
        return []
    padded = np.r_[False, arr, False]
    starts = np.flatnonzero(padded[1:] & ~padded[:-1])
    ends = np.flatnonzero(~padded[1:] & padded[:-1])
    return [
        (int(s), int(e - s))
        for s, e in zip(starts, ends)
        if int(e - s) >= min_len
    ]


def gap_interval_f1(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    route_pts: np.ndarray,
    *,
    true_gap_intervals: Sequence[tuple[int, int]] | None = None,
    pixel_size_nm: float = 5.0,
    tol_nm: float = 40.0,
    min_gap_nm: float = 25.0,
    search_radius_nm: float = 15.0,
    min_overlap_frac: float = 0.25,
    ignore_mask: np.ndarray | None = None,
    tol_samples: float | None = None,
    min_gap_len: int | None = None,
    search_radius_px: float | None = None,
) -> dict[str, float | int | None]:
    """Match gap events one-to-one on the sampled route, excluding unscored points."""
    pts = np.asarray(route_pts, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"route_pts must have shape (N, 2), got {pts.shape}")
    if not math.isfinite(pixel_size_nm) or pixel_size_nm <= 0:
        raise ValueError("pixel_size_nm must be finite and positive")
    p, g, valid = _apply_ignore(pred_mask, gt_mask, ignore_mask)
    in_bounds = ((pts >= 0) & (pts < p.shape)).all(axis=1)
    indices = np.flatnonzero(in_bounds)
    # An in-bounds subpixel position at the outer edge samples the last pixel.
    rr, cc = np.minimum(np.rint(pts[indices]).astype(int), np.asarray(p.shape) - 1).T
    keep = valid[rr, cc]
    indices, rr, cc = indices[keep], rr[keep], cc[keep]
    if not len(indices):
        return {
            "gap_f1": None, "gap_precision": None, "gap_recall": None,
            "false_bridge_rate": None, "gap_free_specificity": None,
            "n_true_gaps": 0, "n_pred_gaps": 0, "tp": 0,
        }

    local_pairs = in_bounds[:-1] & in_bounds[1:]
    steps_px = np.linalg.norm(pts[1:][local_pairs] - pts[:-1][local_pairs], axis=1)
    steps_px = steps_px[steps_px > 0]
    step_nm = pixel_size_nm * (float(np.median(steps_px)) if steps_px.size else 1.0)
    tol_samp = tol_nm / step_nm if tol_samples is None else tol_samples
    min_len = max(1, math.ceil(min_gap_nm / step_nm)) if min_gap_len is None else min_gap_len
    search_rad_px = search_radius_nm / pixel_size_nm if search_radius_px is None else search_radius_px

    def absent(mask: np.ndarray) -> np.ndarray:
        if not mask.any():
            return np.ones(len(indices), dtype=bool)
        return distance_transform_edt(~mask)[rr, cc] > search_rad_px

    pred_absent = absent(p)
    pred_gaps = _linear_runs(pred_absent, min_len)
    if true_gap_intervals is None:
        true_gaps = _linear_runs(absent(g), min_len)
    else:
        true_gaps = []
        for start, length in true_gap_intervals:
            lo, hi = np.searchsorted(indices, (start, start + length))
            if hi - lo >= min_len:
                true_gaps.append((int(lo), int(hi - lo)))

    n_pred, n_true = len(pred_gaps), len(true_gaps)
    tp = 0
    if not n_true:
        return {
            "gap_f1": None, "gap_precision": None, "gap_recall": None,
            "false_bridge_rate": None, "gap_free_specificity": float(n_pred == 0),
            "n_true_gaps": 0, "n_pred_gaps": n_pred, "tp": 0,
        }

    bridged = np.array([pred_absent[start:start + length].mean() <= 0.5 for start, length in true_gaps])
    if n_pred:
        ps, pl = np.asarray(pred_gaps).T[:, :, None]
        ts, tl = np.asarray(true_gaps).T[:, None, :]
        dist = np.abs(ps + 0.5 * pl - ts - 0.5 * tl)
        inter = np.maximum(0, np.minimum(ps + pl, ts + tl) - np.maximum(ps, ts))
        eligible = (dist <= tol_samp) & (inter / np.maximum(1, np.minimum(pl, tl)) >= min_overlap_frac)
        eligible &= ~bridged[None, :]
        penalty = (min(n_pred, n_true) + 1) * (tol_samp + 1.0)
        rows, cols = linear_sum_assignment(np.where(eligible, dist, penalty))
        tp = int(eligible[rows, cols].sum())

    return {
        "gap_f1": 2.0 * tp / (n_pred + n_true),
        "gap_precision": tp / n_pred if n_pred else 0.0,
        "gap_recall": tp / n_true,
        "false_bridge_rate": float(bridged.mean()),
        "gap_free_specificity": None,
        "n_true_gaps": n_true,
        "n_pred_gaps": n_pred,
        "tp": tp,
    }


def evaluate_segmentation_mask(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    pixel_size_nm: float,
    *,
    ignore_mask: np.ndarray | None = None,
    confirmed_bg_mask: np.ndarray | None = None,
    route_pts: np.ndarray | None = None,
    true_gap_intervals: Sequence[tuple[int, int]] | None = None,
    distractor_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run the full unified metric panel on one 2D binary prediction mask."""
    ign = _unified_ignore(gt_mask, ignore_mask)
    gt_bool = np.asarray(gt_mask) == 1
    dice_val = fg_dice(pred_mask, gt_mask, ignore_mask=ign)
    ms = ms_dice(pred_mask, gt_mask, pixel_size_nm=pixel_size_nm, tolerance_nm=10.0, ignore_mask=ign)
    cl = cldice(pred_mask, gt_mask, ignore_mask=ign)
    cf50 = centerline_f1_nm(pred_mask, gt_mask, pixel_size_nm, tol_nm=50.0, ignore_mask=ign)
    cf25 = centerline_f1_nm(pred_mask, gt_mask, pixel_size_nm, tol_nm=25.0, ignore_mask=ign)
    sd = surface_distances_nm(pred_mask, gt_mask, pixel_size_nm, ignore_mask=ign)
    w_pred = median_width_px(pred_mask, ignore_mask=ign)
    w_gt = median_width_px(gt_mask, ignore_mask=ign)
    out: dict[str, Any] = {
        "fg_dice": dice_val,
        "ms_dice": ms["ms_dice"],
        "ms_precision": ms["ms_precision"],
        "ms_recall": ms["ms_recall"],
        "cldice": cl["cldice"],
        "cl_tprec": cl["tprec"],
        "cl_tsens": cl["tsens"],
        "centerline_f1_50nm": cf50["f1"],
        "centerline_prec_50nm": cf50["precision"],
        "centerline_rec_50nm": cf50["recall"],
        "centerline_f1_25nm": cf25["f1"],
        "assd_nm": sd["assd_nm"],
        "hd95_nm": sd["hd95_nm"],
        "pred_median_width_px": w_pred,
        "gt_median_width_px": w_gt,
        "width_bias_px": (w_pred - w_gt) if (w_pred is not None and w_gt is not None) else None,
        "width_bias_nm": ((w_pred - w_gt) * pixel_size_nm) if (w_pred is not None and w_gt is not None) else None,
    }
    if confirmed_bg_mask is not None:
        out["null_fp_area_rate"] = null_fp_area_rate(pred_mask, confirmed_bg_mask, ignore_mask=ign)
    if distractor_mask is not None:
        out["distractor_fp_rate"] = null_fp_area_rate(pred_mask, distractor_mask, ignore_mask=ign)
    if route_pts is not None:
        out.update(gap_interval_f1(
            pred_mask, gt_mask, route_pts, true_gap_intervals=true_gap_intervals,
            pixel_size_nm=pixel_size_nm, ignore_mask=ign,
        ))
    return out


# ============================================================================
# 3. PURE-NUMPY REFERENCE LOSS FUNCTIONS (L0-L8)
# ============================================================================
def _validate_loss_shapes(
    lid: str, logits_shape: tuple[int, ...], targets_shape: tuple[int, ...], *, multilabel: bool = False
) -> None:
    ndim = 5 if lid == "L8" else 4
    if len(logits_shape) != ndim or (lid == "L8" and logits_shape[2] < 2):
        expected = "[B,C,D>=2,H,W]" if lid == "L8" else "[B,C,H,W]"
        raise ValueError(f"{lid} requires logits {expected}, got {logits_shape}")
    if multilabel:
        last_slice_shape = logits_shape[:2] + logits_shape[-2:]
        if targets_shape not in (last_slice_shape, logits_shape) or logits_shape[1] < 1:
            raise ValueError(f"Incompatible multilabel logits {logits_shape} and targets {targets_shape}")
        return
    if logits_shape[1] not in (1, 2) or targets_shape != logits_shape[:1] + logits_shape[2:]:
        raise ValueError(f"Incompatible logits {logits_shape} and targets {targets_shape}")


def _validate_loss_options(
    smooth: float, cldice_iters: int | None, crf_radius: int, crf_sigma_xy: float,
    crf_sigma_i: float, z_alpha: float, z_beta: float,
) -> None:
    if not all(math.isfinite(x) and x >= 0 for x in (smooth, z_alpha, z_beta)):
        raise ValueError("smooth, z_alpha and z_beta must be finite and nonnegative")
    if not isinstance(crf_radius, (int, np.integer)) or crf_radius < 1:
        raise ValueError("crf_radius must be an integer >= 1")
    if not all(math.isfinite(x) and x > 0 for x in (crf_sigma_xy, crf_sigma_i)):
        raise ValueError("CRF sigmas must be finite and positive")
    if cldice_iters is not None and (
        not isinstance(cldice_iters, (int, np.integer)) or cldice_iters < 0
    ):
        raise ValueError("cldice_iters must be a nonnegative integer or None")


def _skeleton_iters(yb_bool: np.ndarray, requested: int | None) -> int:
    if requested is not None:
        return requested
    return max(3, min(20, math.ceil(distance_transform_edt(yb_bool).max()) + 1))


def _nearest_valid_fill_numpy(arr_2d: np.ndarray, valid_2d: np.ndarray) -> np.ndarray:
    """Extend nearest valid values through ignore collars before thinning."""
    if valid_2d.all():
        return arr_2d
    if not valid_2d.any():
        return np.zeros_like(arr_2d)
    _, (ri, ci) = distance_transform_edt(~valid_2d, return_indices=True)
    return arr_2d[ri, ci]


def _numpy_fg_prob_and_ce(
    logits: np.ndarray,
    targets: np.ndarray,
    ignore_index: int = IGNORE_INDEX,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float | None]:
    """Compute foreground probability, valid mask, binary fg target, and mean valid CE."""
    lg = np.asarray(logits, dtype=np.float64)
    tg = np.asarray(targets)
    if lg.ndim not in (4, 5):
        raise ValueError(f"logits must be 4D [B,C,H,W] or 5D [B,C,D,H,W], got {lg.shape}")
    if lg.shape[0] != tg.shape[0] or lg.shape[2:] != tg.shape[1:]:
        raise ValueError(f"logits {lg.shape} incompatible with targets {tg.shape}")
    valid = tg != ignore_index
    if not np.isin(tg[valid], (0, 1)).all():
        raise ValueError("Non-ignored targets must contain only 0 or 1")
    y = (tg == 1).astype(np.float64)
    c = lg.shape[1]
    if c == 1:
        z = lg[:, 0]
        p = expit(z)
        ce_map = np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))
    elif c == 2:
        m = np.max(lg, axis=1, keepdims=True)
        ex = np.exp(lg - m)
        sm = ex / np.sum(ex, axis=1, keepdims=True)
        p = sm[:, 1]
        log_sm = (lg - m) - np.log(np.sum(ex, axis=1, keepdims=True))
        ce_map = -(y * log_sm[:, 1] + (1.0 - y) * log_sm[:, 0])
    else:
        raise ValueError(f"Expected 1 or 2 channels in logits, got {c}")
    if not valid.any():
        return p, valid, y, None
    return p, valid, y, float(ce_map[valid].mean())


def _numpy_soft_skel_2d(img: np.ndarray, iters: int = 3) -> np.ndarray:
    """Differentiable-equivalent morphological soft-skeletonization in NumPy."""
    def soft_erode(x: np.ndarray) -> np.ndarray:
        e1 = minimum_filter(x, size=(3, 1), mode="nearest")
        e2 = minimum_filter(x, size=(1, 3), mode="nearest")
        return np.minimum(e1, e2)

    def soft_open(x: np.ndarray) -> np.ndarray:
        return maximum_filter(soft_erode(x), size=(3, 3), mode="nearest")

    cur = np.asarray(img, dtype=np.float64)
    skel = np.maximum(cur - soft_open(cur), 0.0)
    for _ in range(iters):
        cur = soft_erode(cur)
        delta = np.maximum(cur - soft_open(cur), 0.0)
        skel = skel + np.maximum(delta - skel * delta, 0.0)
    return skel


def _numpy_fg_soft_dice_loss(
    p: np.ndarray,
    y: np.ndarray,
    valid: np.ndarray,
    smooth: float = 1e-5,
) -> float | None:
    """Foreground soft Dice averaged ONLY over samples in the batch containing y==1."""
    losses = []
    for b in range(p.shape[0]):
        vb = valid[b]
        yb = y[b] * vb
        if yb.sum() <= 0.0:
            continue
        pb = p[b] * vb
        inter = float((pb * yb).sum())
        denom = float(pb.sum() + yb.sum())
        losses.append(1.0 - (2.0 * inter + smooth) / (denom + smooth))
    if not losses:
        return None
    return float(np.mean(losses))


def compute_loss_numpy(
    loss_id: str,
    logits: np.ndarray,
    targets: np.ndarray,
    *,
    image: np.ndarray | None = None,
    ignore_index: int = IGNORE_INDEX,
    smooth: float = 1e-5,
    cldice_iters: int | None = None,
    crf_radius: int = 3,
    crf_sigma_xy: float = 3.0,
    crf_sigma_i: float = 0.12,
    crf_gate_only_valid: bool = False,
    allow_unnormalized_image: bool = False,
    z_alpha: float = 0.7,
    z_beta: float = 0.3,
) -> float | None:
    """Pure-NumPy reference implementation of losses L0-L8. Returns None if all pixels are ignored."""
    lid = resolve_loss_id(loss_id)
    logits, targets = np.asarray(logits), np.asarray(targets)
    _validate_loss_shapes(lid, logits.shape, targets.shape)
    _validate_loss_options(smooth, cldice_iters, crf_radius, crf_sigma_xy, crf_sigma_i, z_alpha, z_beta)
    if not np.isfinite(logits).all():
        raise ValueError("logits must be finite")
    if image is not None:
        image = np.asarray(image, dtype=np.float64)
        if not np.isfinite(image).all():
            raise ValueError("image must be finite")
    if lid == "L7" and image is not None:
        if image.shape not in (targets.shape, (targets.shape[0], 1, *targets.shape[1:])):
            raise ValueError(f"Invalid L7 image shape {image.shape} for targets {targets.shape}")
        if not allow_unnormalized_image and ((image < -0.5) | (image > 1.5)).any():
            raise ValueError("L7 image must be in [-0.5, 1.5]")
    p, valid, y, ce = _numpy_fg_prob_and_ce(logits, targets, ignore_index=ignore_index)
    if ce is None:
        return None
    if lid == "L0":
        return ce
    if lid == "L2":
        return float(((p[valid] - y[valid]) ** 2).mean())

    dice_l = _numpy_fg_soft_dice_loss(p, y, valid, smooth=smooth)
    if lid == "L1":
        return ce if dice_l is None else 0.5 * ce + 0.5 * dice_l
    if lid == "L3":
        return ce if dice_l is None else dice_l
    if lid == "L4":
        if dice_l is None:
            return ce
        cl_losses = []
        for b in range(p.shape[0]):
            vb = valid[b].astype(np.float64)
            yb = y[b] * vb
            if yb.sum() <= 0.0:
                continue
            pb = p[b] * vb
            iters = _skeleton_iters(yb > 0.5, cldice_iters)
            sp = _numpy_soft_skel_2d(_nearest_valid_fill_numpy(p[b], valid[b]), iters) * vb
            sg = _numpy_soft_skel_2d(_nearest_valid_fill_numpy(yb, valid[b]), iters) * vb
            tprec = (float((sp * yb).sum()) + smooth) / max(float(sp.sum()) + smooth, 1e-12)
            tsens = (float((sg * pb).sum()) + smooth) / max(float(sg.sum()) + smooth, 1e-12)
            cl_losses.append(1.0 - (2.0 * tprec * tsens) / max(tprec + tsens + smooth, 1e-12))
        return ce if not cl_losses else 0.5 * ce + 0.25 * dice_l + 0.25 * float(np.mean(cl_losses))
    if lid == "L5":
        if dice_l is None:
            return ce
        rec_losses = []
        for b in range(p.shape[0]):
            vb = valid[b]
            yb_bool = (y[b] > 0.5) & vb
            if not yb_bool.any():
                continue
            sg = skeletonize(yb_bool)
            if not sg.any():
                sg = yb_bool
            sg_w = binary_dilation(sg, iterations=1) & yb_bool & vb
            rec = (float((p[b] * sg_w).sum()) + smooth) / (float(sg_w.sum()) + smooth)
            rec_losses.append(1.0 - rec)
        return ce if not rec_losses else 0.5 * ce + 0.5 * float(np.mean(rec_losses))
    if lid == "L6":
        if dice_l is None:
            return ce
        cb_losses = []
        for b in range(p.shape[0]):
            vb = valid[b].astype(np.float64)
            yb_bool = (y[b] > 0.5) & (vb > 0.5)
            if not yb_bool.any():
                continue
            pb = p[b] * vb
            yb = y[b] * vb
            edt_gt = distance_transform_edt(yb_bool)
            q_gt = 1.0 / np.maximum(edt_gt, 1.0)
            q_gt = np.where(yb_bool, q_gt, 0.0)
            iters = _skeleton_iters(yb_bool, cldice_iters)
            sp = _numpy_soft_skel_2d(_nearest_valid_fill_numpy(p[b], valid[b]), iters) * vb
            sg = skeletonize(yb_bool).astype(np.float64)
            if sg.sum() <= 0.0:
                sg = yb
            # Radius-normalized centerline recall + boundary-weighted precision (cbDice spirit)
            q_skel = q_gt * sg
            tsens = (float((q_skel * pb).sum()) + smooth) / (float(q_skel.sum()) + smooth)
            tprec = (float((sp * yb).sum()) + smooth) / max(float(sp.sum()) + smooth, 1e-12)
            cb = (2.0 * tprec * tsens) / max(tprec + tsens + smooth, 1e-12)
            bd_gt = yb_bool & ~binary_erosion(yb_bool)
            bd_ring = binary_dilation(bd_gt, iterations=1) & valid[b]
            if (yb_bool & bd_ring).any() and (~yb_bool & bd_ring).any():
                bd_dice = (2.0 * float((pb * yb * bd_ring).sum()) + smooth) / (
                    float((pb * bd_ring).sum() + (yb * bd_ring).sum()) + smooth
                )
                cb = 0.5 * (cb + bd_dice)
            cb_losses.append(1.0 - cb)
        return ce if not cb_losses else 0.5 * ce + 0.25 * dice_l + 0.25 * float(np.mean(cb_losses))
    if lid == "L7":
        if image is None:
            raise ValueError("L7 requires image [B,1,H,W] or [B,H,W]")
        img = image[:, 0] if image.ndim == 4 else image
        crf_total = 0.0
        w_sum = 0.0
        r = max(1, int(crf_radius))
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if (dy == 0 and dx == 0) or abs(dy) >= p.shape[1] or abs(dx) >= p.shape[2]:
                    continue
                d2 = float(dy * dy + dx * dx)
                if d2 > r * r + 0.25:
                    continue
                sy0, sy1 = max(0, dy), p.shape[1] + min(0, dy)
                sx0, sx1 = max(0, dx), p.shape[2] + min(0, dx)
                ty0, ty1 = max(0, -dy), p.shape[1] + min(0, -dy)
                tx0, tx1 = max(0, -dx), p.shape[2] + min(0, -dx)
                di = img[:, sy0:sy1, sx0:sx1] - img[:, ty0:ty1, tx0:tx1]
                w = np.exp(-d2 / (2.0 * crf_sigma_xy**2) - (di * di) / (2.0 * crf_sigma_i**2))
                if crf_gate_only_valid:
                    w *= valid[:, sy0:sy1, sx0:sx1] & valid[:, ty0:ty1, tx0:tx1]
                dp = np.abs(p[:, sy0:sy1, sx0:sx1] - p[:, ty0:ty1, tx0:tx1])
                crf_total += float((w * dp).sum())
                w_sum += float(w.sum())
        crf_loss = crf_total / max(w_sum, 1e-8)
        if dice_l is None:
            return 0.85 * ce + 0.15 * crf_loss
        return 0.50 * ce + 0.35 * dice_l + 0.15 * crf_loss
    if lid == "L8":
        sup = ce if dice_l is None else (0.5 * ce + 0.5 * dice_l)
        z_cont = float(np.abs(p[:, 1:] - p[:, :-1]).mean())
        return z_alpha * sup + z_beta * z_cont
    raise AssertionError(f"Unhandled loss_id {lid}")


def compute_multilabel_loss_numpy(
    loss_id: str, logits: np.ndarray, targets: np.ndarray, **kwargs: Any
) -> float | None:
    """Mean of available independent binary channel losses.

    For L8, 4D targets supervise the final slice. Supply 5D targets for
    explicit per-slice supervision.
    """
    lid = resolve_loss_id(loss_id)
    logits, targets = np.asarray(logits), np.asarray(targets)
    _validate_loss_shapes(lid, logits.shape, targets.shape, multilabel=True)
    if lid == "L8" and targets.ndim == 4:
        sparse = np.full(logits.shape, kwargs.get("ignore_index", IGNORE_INDEX), dtype=np.result_type(targets, np.int64))
        sparse[:, :, -1] = targets
        targets = sparse
    losses = [
        loss for k in range(logits.shape[1])
        if (loss := compute_loss_numpy(lid, logits[:, k:k + 1], targets[:, k], **kwargs)) is not None
    ]
    return float(np.mean(losses)) if losses else None


# ============================================================================
# 4. PYTORCH AUTOGRAD LOSS FUNCTIONS (L0-L8)
# ============================================================================
if HAS_TORCH:

    def _torch_soft_erode(img: torch.Tensor) -> torch.Tensor:
        p1 = -F.max_pool2d(-img, kernel_size=(3, 1), stride=1, padding=(1, 0))
        p2 = -F.max_pool2d(-img, kernel_size=(1, 3), stride=1, padding=(0, 1))
        return torch.minimum(p1, p2)

    def _torch_soft_dilate(img: torch.Tensor) -> torch.Tensor:
        return F.max_pool2d(img, kernel_size=3, stride=1, padding=1)

    def _torch_soft_open(img: torch.Tensor) -> torch.Tensor:
        return _torch_soft_dilate(_torch_soft_erode(img))

    def _torch_soft_skel(img: torch.Tensor, iters: int = 3) -> torch.Tensor:
        cur = img
        skel = F.relu(cur - _torch_soft_open(cur))
        for _ in range(iters):
            cur = _torch_soft_erode(cur)
            delta = F.relu(cur - _torch_soft_open(cur))
            skel = skel + F.relu(delta - skel * delta)
        return skel

    def _nearest_valid_fill_torch(t_2d: torch.Tensor, valid_2d: np.ndarray) -> torch.Tensor:
        # Gathering only valid logits gives ignored pixels exactly zero gradient.
        if valid_2d.all():
            return t_2d
        if not valid_2d.any():
            return torch.zeros_like(t_2d)
        _, (ri, ci) = distance_transform_edt(~valid_2d, return_indices=True)
        rows = torch.as_tensor(ri, dtype=torch.long, device=t_2d.device)
        cols = torch.as_tensor(ci, dtype=torch.long, device=t_2d.device)
        return t_2d[rows, cols]

    def _torch_fg_prob_and_ce(
        logits: torch.Tensor,
        targets: torch.Tensor,
        ignore_index: int = IGNORE_INDEX,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if logits.ndim not in (4, 5):
            raise ValueError(f"logits must be 4D [B,C,H,W] or 5D [B,C,D,H,W], got {tuple(logits.shape)}")
        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()
        valid = targets != ignore_index
        if bool((valid & (targets != 0) & (targets != 1)).any().item()):
            raise ValueError("Non-ignored targets must contain only 0 or 1")
        if not bool(valid.any().item()):
            p_dummy = torch.zeros_like(targets, dtype=logits.dtype)
            return p_dummy, valid, p_dummy, None
        y = (targets == 1).to(dtype=logits.dtype)
        c = logits.shape[1]
        if c == 1:
            z = logits[:, 0]
            p = torch.sigmoid(z)
            ce_map = F.binary_cross_entropy_with_logits(z, y, reduction="none")
            ce = ce_map[valid].mean()
        elif c == 2:
            p = torch.softmax(logits, dim=1)[:, 1]
            ce = F.cross_entropy(logits, targets.long(), ignore_index=ignore_index, reduction="mean")
        else:
            raise ValueError(f"Expected 1 or 2 channels in logits, got {c}")
        return p, valid, y, ce

    def _torch_fg_soft_dice_loss(
        p: torch.Tensor,
        y: torch.Tensor,
        valid: torch.Tensor,
        smooth: float = 1e-5,
    ) -> torch.Tensor | None:
        losses = []
        v = valid.to(dtype=p.dtype)
        for b in range(p.shape[0]):
            yb = y[b] * v[b]
            if float(yb.sum().item()) <= 0.0:
                continue
            pb = p[b] * v[b]
            inter = (pb * yb).sum()
            denom = pb.sum() + yb.sum()
            losses.append(1.0 - (2.0 * inter + smooth) / (denom + smooth))
        if not losses:
            return None
        return torch.stack(losses).mean()

    def _torch_gt_skeleton_and_inv_edt(
        y_bool_np: np.ndarray,
        valid_np: np.ndarray,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute CPU morphological GT skeleton (1-px dilated), inv-EDT radius weight, and boundary ring."""
        sk = skeletonize(y_bool_np)
        if not sk.any():
            sk = y_bool_np
        sk_dil = binary_dilation(sk, iterations=1) & y_bool_np & valid_np
        edt = distance_transform_edt(y_bool_np)
        inv_edt = np.where(y_bool_np, 1.0 / np.maximum(edt, 1.0), 0.0)
        q_skel = inv_edt * sk.astype(np.float64)
        bd = y_bool_np & ~binary_erosion(y_bool_np)
        bd_ring = (binary_dilation(bd, iterations=1) & valid_np).astype(np.float64)
        return (
            torch.as_tensor(sk_dil.astype(np.float32), device=device, dtype=dtype),
            torch.as_tensor(q_skel.astype(np.float32), device=device, dtype=dtype),
            torch.as_tensor(bd_ring.astype(np.float32), device=device, dtype=dtype),
        )

    def _torch_gated_crf(
        p: torch.Tensor,
        image: torch.Tensor,
        radius: int = 3,
        sigma_xy: float = 3.0,
        sigma_i: float = 0.12,
        gate_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        img = image[:, 0] if image.ndim == 4 else image
        if img.shape != p.shape:
            raise ValueError(f"image shape {tuple(img.shape)} != prob shape {tuple(p.shape)}")
        h, w_dim = p.shape[1], p.shape[2]
        r = max(1, int(radius))
        num = p.new_zeros(())
        den = p.new_zeros(())
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if (dy == 0 and dx == 0) or abs(dy) >= h or abs(dx) >= w_dim:
                    continue
                d2 = float(dy * dy + dx * dx)
                if d2 > r * r + 0.25:
                    continue
                sy0, sy1 = max(0, dy), h + min(0, dy)
                sx0, sx1 = max(0, dx), w_dim + min(0, dx)
                ty0, ty1 = max(0, -dy), h + min(0, -dy)
                tx0, tx1 = max(0, -dx), w_dim + min(0, -dx)
                di = img[:, sy0:sy1, sx0:sx1] - img[:, ty0:ty1, tx0:tx1]
                w_aff = torch.exp(-d2 / (2.0 * sigma_xy**2) - (di * di) / (2.0 * sigma_i**2))
                if gate_mask is not None:
                    gm = gate_mask[:, sy0:sy1, sx0:sx1] * gate_mask[:, ty0:ty1, tx0:tx1]
                    w_aff = w_aff * gm
                dp = torch.abs(p[:, sy0:sy1, sx0:sx1] - p[:, ty0:ty1, tx0:tx1])
                num = num + (w_aff * dp).sum()
                den = den + w_aff.sum()
        return num / torch.clamp(den, min=1e-8)

    def compute_loss_torch(
        loss_id: str,
        logits: torch.Tensor,
        targets: torch.Tensor,
        *,
        image: torch.Tensor | None = None,
        ignore_index: int = IGNORE_INDEX,
        smooth: float = 1e-5,
        cldice_iters: int | None = None,
        crf_radius: int = 3,
        crf_sigma_xy: float = 3.0,
        crf_sigma_i: float = 0.12,
        crf_gate_only_valid: bool = False,
        allow_unnormalized_image: bool = False,
        z_alpha: float = 0.7,
        z_beta: float = 0.3,
    ) -> torch.Tensor | None:
        """PyTorch autograd implementation of losses L0-L8. Returns None if all pixels are ignored."""
        lid = resolve_loss_id(loss_id)
        _validate_loss_shapes(lid, tuple(logits.shape), tuple(targets.shape))
        _validate_loss_options(smooth, cldice_iters, crf_radius, crf_sigma_xy, crf_sigma_i, z_alpha, z_beta)
        if not bool(torch.isfinite(logits).all().item()):
            raise ValueError("logits must be finite")
        if image is not None:
            if image.dtype in (torch.float16, torch.bfloat16):
                image = image.float()
            if not bool(torch.isfinite(image).all().item()):
                raise ValueError("image must be finite")
        if lid == "L7" and image is not None:
            if image.shape not in (targets.shape, (targets.shape[0], 1, *targets.shape[1:])):
                raise ValueError(f"Invalid L7 image shape {image.shape} for targets {targets.shape}")
            if not allow_unnormalized_image and bool(((image < -0.5) | (image > 1.5)).any().item()):
                raise ValueError("L7 image must be in [-0.5, 1.5]")
        p, valid, y, ce = _torch_fg_prob_and_ce(logits, targets, ignore_index=ignore_index)
        if ce is None:
            return None
        if lid == "L0":
            return ce
        if lid == "L2":
            return ((p[valid] - y[valid]) ** 2).mean()

        dice_l = _torch_fg_soft_dice_loss(p, y, valid, smooth=smooth)
        if lid == "L1":
            return ce if dice_l is None else 0.5 * ce + 0.5 * dice_l
        if lid == "L3":
            return ce if dice_l is None else dice_l
        if lid == "L4":
            if dice_l is None:
                return ce
            v = valid.to(dtype=p.dtype)
            cl_losses = []
            valid_np = valid.detach().cpu().numpy()
            y_np = (y > 0.5).detach().cpu().numpy()
            for b in range(p.shape[0]):
                yb = (y[b] * v[b]).unsqueeze(0).unsqueeze(0)
                if float(yb.sum().item()) <= 0.0:
                    continue
                pb = (p[b] * v[b]).unsqueeze(0).unsqueeze(0)
                vb = v[b].unsqueeze(0).unsqueeze(0)
                iters = _skeleton_iters(y_np[b], cldice_iters)
                filled_p = _nearest_valid_fill_torch(p[b], valid_np[b])[None, None]
                filled_y = _nearest_valid_fill_torch(y[b], valid_np[b])[None, None]
                sp = _torch_soft_skel(filled_p, iters) * vb
                sg = _torch_soft_skel(filled_y, iters) * vb
                tprec = ((sp * yb).sum() + smooth) / (sp.sum() + smooth).clamp_min(1e-12)
                tsens = ((sg * pb).sum() + smooth) / (sg.sum() + smooth).clamp_min(1e-12)
                cl_losses.append(1.0 - (2.0 * tprec * tsens) / (tprec + tsens + smooth).clamp_min(1e-12))
            if not cl_losses:
                return ce
            return 0.5 * ce + 0.25 * dice_l + 0.25 * torch.stack(cl_losses).mean()
        if lid == "L5":
            if dice_l is None:
                return ce
            rec_losses = []
            valid_np_all = valid.detach().cpu().numpy()
            y_np_all = (y > 0.5).detach().cpu().numpy() & valid_np_all
            for b in range(p.shape[0]):
                if not y_np_all[b].any():
                    continue
                sk_dil, _, _ = _torch_gt_skeleton_and_inv_edt(
                    y_np_all[b], valid_np_all[b], p.device, p.dtype
                )
                rec = ((p[b] * sk_dil).sum() + smooth) / (sk_dil.sum() + smooth)
                rec_losses.append(1.0 - rec)
            if not rec_losses:
                return ce
            return 0.5 * ce + 0.5 * torch.stack(rec_losses).mean()
        if lid == "L6":
            if dice_l is None:
                return ce
            v = valid.to(dtype=p.dtype)
            valid_np_all = valid.detach().cpu().numpy()
            y_np_all = (y > 0.5).detach().cpu().numpy() & valid_np_all
            cb_losses = []
            for b in range(p.shape[0]):
                if not y_np_all[b].any():
                    continue
                _, q_skel, bd_ring = _torch_gt_skeleton_and_inv_edt(
                    y_np_all[b], valid_np_all[b], p.device, p.dtype
                )
                pb = p[b] * v[b]
                yb = y[b] * v[b]
                iters = _skeleton_iters(y_np_all[b], cldice_iters)
                filled_p = _nearest_valid_fill_torch(p[b], valid_np_all[b])[None, None]
                sp = _torch_soft_skel(filled_p, iters)[0, 0] * v[b]
                tsens = ((q_skel * pb).sum() + smooth) / (q_skel.sum() + smooth)
                tprec = ((sp * yb).sum() + smooth) / (sp.sum() + smooth).clamp_min(1e-12)
                cb = (2.0 * tprec * tsens) / (tprec + tsens + smooth).clamp_min(1e-12)
                if bool((yb * bd_ring).any()) and bool(((v[b] - yb) * bd_ring).any()):
                    bd_dice = (2.0 * (pb * yb * bd_ring).sum() + smooth) / (
                        (pb * bd_ring).sum() + (yb * bd_ring).sum() + smooth
                    )
                    cb = 0.5 * (cb + bd_dice)
                cb_losses.append(1.0 - cb)
            if not cb_losses:
                return ce
            return 0.5 * ce + 0.25 * dice_l + 0.25 * torch.stack(cb_losses).mean()
        if lid == "L7":
            if image is None:
                raise ValueError("L7 requires image [B,1,H,W] or [B,H,W]")
            gate = valid.to(dtype=p.dtype) if crf_gate_only_valid else None
            crf = _torch_gated_crf(
                p,
                image.to(device=p.device, dtype=p.dtype),
                radius=crf_radius,
                sigma_xy=crf_sigma_xy,
                sigma_i=crf_sigma_i,
                gate_mask=gate,
            )
            if dice_l is None:
                return 0.85 * ce + 0.15 * crf
            return 0.50 * ce + 0.35 * dice_l + 0.15 * crf
        if lid == "L8":
            sup = ce if dice_l is None else (0.5 * ce + 0.5 * dice_l)
            z_cont = torch.abs(p[:, 1:] - p[:, :-1]).mean()
            return z_alpha * sup + z_beta * z_cont
        raise AssertionError(f"Unhandled loss_id {lid}")

    def compute_multilabel_loss_torch(
        loss_id: str, logits: torch.Tensor, targets: torch.Tensor, **kwargs: Any
    ) -> torch.Tensor | None:
        """Mean independent binary channel losses, with 4D L8 targets on the final slice."""
        lid = resolve_loss_id(loss_id)
        _validate_loss_shapes(lid, tuple(logits.shape), tuple(targets.shape), multilabel=True)
        if lid == "L8" and targets.ndim == 4:
            sparse = torch.full(
                logits.shape, kwargs.get("ignore_index", IGNORE_INDEX), device=targets.device,
                dtype=torch.promote_types(targets.dtype, torch.int64),
            )
            sparse[:, :, -1] = targets
            targets = sparse
        losses = [
            loss for k in range(logits.shape[1])
            if (loss := compute_loss_torch(lid, logits[:, k:k + 1], targets[:, k], **kwargs)) is not None
        ]
        return torch.stack(losses).mean() if losses else None

    class BioLoss(nn.Module):
        """Binary segmentation loss with ignore_index=255.

        C=2 represents mutually exclusive [bg, fg]. Use MultiLabelBioLoss for
        overlapping labels such as TileBac's IM subset of OM.
        """

        def __init__(self, loss_id: str, **kwargs: Any) -> None:
            super().__init__()
            self.loss_id = resolve_loss_id(loss_id)
            self.kwargs = kwargs

        def forward(
            self,
            logits: torch.Tensor,
            targets: torch.Tensor,
            image: torch.Tensor | None = None,
        ) -> torch.Tensor | None:
            return compute_loss_torch(self.loss_id, logits, targets, image=image, **self.kwargs)


    class MultiLabelBioLoss(BioLoss):
        """Apply a sigmoid binary loss independently to each overlapping label."""

        def forward(
            self,
            logits: torch.Tensor,
            targets: torch.Tensor,
            image: torch.Tensor | None = None,
        ) -> torch.Tensor | None:
            return compute_multilabel_loss_torch(self.loss_id, logits, targets, image=image, **self.kwargs)


# ============================================================================
# 5. CONTROLLED SYNTHETIC BIOPHYSICAL EM PHANTOM GENERATOR & BENCHMARK
# ============================================================================
def generate_em_bm_phantom(
    seed: int,
    *,
    size: int = 128,
    pixel_size_nm: float = 5.0,
    label_mode: str = "rough_brush",
) -> dict[str, Any]:
    """Generate one synthetic 2D EM basement-membrane phantom injecting ALL 4 real pathologies:
      (a) rough over-wide hand-painted brush training mask (+jitter & +dilation),
      (b) partial 255 unlabelled background + collar uncertainty + secondary unannotated branch,
      (c) true physical gaps vs low-SNR contrast fades along the primary membrane,
      (d) synthetic 67-nm striated collagen fibril bundles & dark organelle distractors in confirmed bg.
    """
    if size < 64:
        raise ValueError("size must be at least 64")
    if not math.isfinite(pixel_size_nm) or pixel_size_nm <= 0:
        raise ValueError("pixel_size_nm must be finite and positive")
    if label_mode not in ("rough_brush", "eroded_rim_255_with_bg0_anchor"):
        raise ValueError(f"Unknown label_mode {label_mode!r}")
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)

    # Smooth base tissue background + slow illumination shading
    bg_tex = gaussian_filter(rng.standard_normal((size, size)), sigma=4.0) * 0.08
    illum = 0.55 + 0.07 * np.sin(2.0 * np.pi * xx / size + rng.uniform(0, 6.28)) * np.cos(
        np.pi * yy / size
    )
    img = illum + bg_tex

    # Primary curved membrane centerline (horizontal or vertical orientation randomly)
    transpose_flag = bool(rng.integers(0, 2))
    s_grid = np.arange(8, size - 8, dtype=np.float64)
    n_pts = len(s_grid)
    amp1 = rng.uniform(8.0, 18.0)
    freq1 = rng.uniform(0.8, 1.8) * 2.0 * np.pi / size
    ph1 = rng.uniform(0.0, 2.0 * np.pi)
    y_center = size * rng.uniform(0.32, 0.68) + amp1 * np.sin(freq1 * s_grid + ph1)
    y_center = np.clip(y_center, 18.0, size - 19.0)
    route = np.column_stack([y_center, s_grid])  # [row, col]

    # True half-width in pixels (~3.5-5.5 px => 35-55 nm full width at 5 nm/px, thin & realistic)
    base_hw = rng.uniform(3.2, 5.2)
    hw_profile = base_hw + 0.8 * np.sin(2.0 * np.pi * s_grid / 50.0 + rng.uniform(0, 6.28))

    # Reserve separated slots for clean gaps and an intact low-contrast segment.
    gap_mask_1d = np.zeros(n_pts, dtype=bool)
    fade_mask_1d = np.zeros(n_pts, dtype=bool)
    two_gaps = n_pts >= 86 and rng.random() < 0.7
    gap_slots = [(7, n_pts // 2 + 6)]
    if two_gaps:
        gap_slots = [(10, n_pts // 3 + 8), (2 * n_pts // 3, n_pts - 6)]
    true_gap_intervals = []
    for lo, hi in gap_slots:
        length = int(rng.integers(16, 23))
        start = int(rng.integers(lo, hi - length + 1))
        true_gap_intervals.append((start, length))
        gap_mask_1d[start:start + length] = True

    fade_lo = true_gap_intervals[0][0] + true_gap_intervals[0][1] + 3
    fade_hi = true_gap_intervals[1][0] - 3 if two_gaps else n_pts - 3
    fade_len = int(rng.integers(12, min(17, fade_hi - fade_lo) + 1))
    fade_start = int(rng.integers(fade_lo, fade_hi - fade_len + 1))
    fade_intervals = [(fade_start, fade_len)]
    fade_mask_1d[fade_start:fade_start + fade_len] = True

    # Render physical EM band (pale lamina core flanked by dark electron-dense rails, matching TEM Os80_IIb)
    gt_true = np.zeros((size, size), dtype=bool)
    signed_dist = np.full((size, size), 999.0, dtype=np.float64)
    nearest_idx = np.zeros((size, size), dtype=np.int32)
    for idx in range(n_pts):
        dy = yy - route[idx, 0]
        dx = xx - route[idx, 1]
        d = np.hypot(dy, dx)
        better = d < np.abs(signed_dist)
        signed_dist = np.where(better, np.where(dy >= 0, d, -d), signed_dist)
        nearest_idx = np.where(better, idx, nearest_idx)

    abs_d = np.abs(signed_dist)
    hw_map = hw_profile[nearest_idx]
    in_gap = gap_mask_1d[nearest_idx]
    in_fade = fade_mask_1d[nearest_idx]
    in_x_span = (xx >= s_grid[0]) & (xx <= s_grid[-1])
    gt_true = (abs_d <= hw_map) & (~in_gap) & in_x_span

    # Contrast profile: dark rails at |d| ~ hw_map, slightly pale core inside |d| < 0.75 * hw_map
    contrast_scale = np.where(in_fade, 0.45, 1.0)
    contrast_scale = np.where(in_gap | (~in_x_span), 0.0, contrast_scale)
    rail_sigma = 1.35
    rails = np.exp(-0.5 * ((abs_d - hw_map) / rail_sigma) ** 2)
    core = np.exp(-0.5 * (abs_d / np.maximum(0.6 * hw_map, 1.0)) ** 2)
    # Dark outer rails + pale lamina core (dual-rail TEM signature)
    img = img - 0.24 * contrast_scale * rails + 0.14 * contrast_scale * core

    # Pathology (b-extra): secondary unannotated BM branch (physically present, masked as 255 in train)
    sec_mask = np.zeros((size, size), dtype=bool)
    sec_y = 14.0 if route[:, 0].mean() > size * 0.5 else float(size - 15)
    sec_x0, sec_x1 = int(rng.integers(12, 36)), int(rng.integers(max(37, size // 2), size - 12))
    sec_d = np.abs(yy - (sec_y + 3.0 * np.sin(0.08 * xx)))
    sec_span = (xx >= sec_x0) & (xx <= sec_x1)
    sec_mask = (sec_d <= 3.5) & sec_span
    sec_rails = np.exp(-0.5 * ((sec_d - 3.5) / 1.3) ** 2) * sec_span
    sec_core = np.exp(-0.5 * (sec_d / 2.2) ** 2) * sec_span
    img = img - 0.22 * sec_rails + 0.13 * sec_core

    # Pathology (d): Synthetic 67 nm (=13.4 px) striated collagen bundle + dense dark organelle distractors
    distractor_mask = np.zeros((size, size), dtype=bool)
    far_from_bm = (abs_d > hw_map + 14.0) & (~binary_dilation(sec_mask, iterations=5))
    # Collagen bundle (parallel periodic dark stripes at 67 nm / pixel_size_nm)
    col_r = int(rng.integers(16, size - 16))
    col_c = int(rng.integers(16, size - 16))
    for _ in range(12):
        cand_r, cand_c = int(rng.integers(18, size - 18)), int(rng.integers(18, size - 18))
        if far_from_bm[cand_r, cand_c]:
            col_r, col_c = cand_r, cand_c
            break
    theta = rng.uniform(0.0, np.pi)
    u = (yy - col_r) * np.cos(theta) + (xx - col_c) * np.sin(theta)
    v = -(yy - col_r) * np.sin(theta) + (xx - col_c) * np.cos(theta)
    col_env = (np.abs(u) <= 22.0) & (np.abs(v) <= 6.5) & far_from_bm
    period_px = 67.0 / pixel_size_nm
    col_stripes = 0.5 * (1.0 + np.cos(2.0 * np.pi * u / period_px))
    img = np.where(col_env, img - 0.20 * col_stripes, img)
    distractor_mask |= col_env

    # 2 dense dark organelle blobs in background
    for _ in range(2):
        for _try in range(15):
            cr, cc = int(rng.integers(14, size - 14)), int(rng.integers(14, size - 14))
            if far_from_bm[cr, cc]:
                rad = rng.uniform(4.5, 8.5)
                blob = ((yy - cr) ** 2 + (xx - cc) ** 2) <= rad * rad
                blob &= far_from_bm
                img = np.where(blob, img - 0.26 * np.exp(-0.5 * (((yy - cr) ** 2 + (xx - cc) ** 2) / (rad * rad))), img)
                distractor_mask |= blob
                break

    # Realistic EM shot + readout noise
    img = img + rng.normal(0.0, 0.075, size=(size, size))
    img = np.clip(img, 0.0, 1.0).astype(np.float32)

    # Systematic lateral offset and smooth hand-painting jitter.
    jitter = gaussian_filter1d(rng.normal(0.0, 2.2, size=n_pts), sigma=6.0)
    brush_offset = rng.uniform(-2.0, 2.0)
    brush_hw = hw_profile + rng.uniform(3.2, 5.5)
    brush_mask = np.zeros((size, size), dtype=bool)
    sample_idx = np.arange(n_pts)
    paint = np.ones(n_pts, dtype=bool)
    margin = np.ceil(brush_hw).astype(int) + 1
    for start, length in true_gap_intervals:
        if rng.random() >= 0.5:
            paint &= (sample_idx <= start - margin) | (sample_idx >= start + length - 1 + margin)
    for idx in np.flatnonzero(paint):
        ry = route[idx, 0] + jitter[idx] + brush_offset
        rx = route[idx, 1]
        brush_mask |= (yy - ry) ** 2 + (xx - rx) ** 2 <= brush_hw[idx] ** 2

    # Trinary training labels. The eroded mode anchors confirmed background
    # immediately outside the one-pixel outer collar.
    if label_mode == "rough_brush":
        core = brush_mask
        uncertain = binary_dilation(brush_mask, iterations=4)
    else:
        core = binary_erosion(brush_mask, iterations=3) | skeletonize(brush_mask)
        uncertain = binary_dilation(brush_mask, iterations=1)
    train_target = np.zeros((size, size), dtype=np.uint8)
    train_target[uncertain & ~core] = IGNORE_INDEX
    train_target[core] = 1
    train_target[binary_dilation(sec_mask, iterations=3)] = IGNORE_INDEX
    # Random unreviewed tissue rectangle (away from confirmed distractors)
    ur0 = int(rng.integers(0, size - 28))
    uc0 = int(rng.integers(0, size - 28))
    unrev = np.zeros((size, size), dtype=bool)
    unrev[ur0 : ur0 + 24, uc0 : uc0 + 24] = True
    train_target[unrev & (~brush_mask) & (~distractor_mask)] = IGNORE_INDEX

    # Confirmed background mask for evaluation (everything >= 14 px away from true BM and secondary branch)
    confirmed_bg = far_from_bm.copy()

    # Optional transpose so phantoms span both horizontal and vertical orientations
    if transpose_flag:
        img = img.T.copy()
        gt_true = gt_true.T.copy()
        train_target = train_target.T.copy()
        confirmed_bg = confirmed_bg.T.copy()
        distractor_mask = distractor_mask.T.copy()
        sec_mask = sec_mask.T.copy()
        route = route[:, ::-1].copy()

    # Evaluation ignore mask: ignore only the secondary unannotated branch so scoring is strictly on the primary BM
    eval_ignore = binary_dilation(sec_mask, iterations=2)

    return {
        "image": img,
        "gt_true": gt_true.astype(np.uint8),
        "train_target": train_target,
        "confirmed_bg": confirmed_bg,
        "distractor_mask": distractor_mask,
        "eval_ignore": eval_ignore,
        "route_pts": route,
        "true_gap_intervals": true_gap_intervals,
        "fade_intervals": fade_intervals,
        "pixel_size_nm": pixel_size_nm,
    }


def generate_3d_sbfsem_phantom(
    seed: int,
    *,
    depth: int = 7,
    size: int = 64,
) -> dict[str, np.ndarray]:
    """Generate a synthetic anisotropic 3D SBF-SEM stack mimicking 0025..0031 (only z=depth-1 labelled)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    vol_img = np.zeros((depth, size, size), dtype=np.float32)
    vol_gt = np.zeros((depth, size, size), dtype=np.uint8)
    base_r = size * rng.uniform(0.35, 0.65)
    amp = rng.uniform(5.0, 10.0)
    ph = rng.uniform(0.0, 2.0 * np.pi)
    z_slope = rng.uniform(-1.1, 1.1)
    hw = rng.uniform(2.6, 3.8)
    for z in range(depth):
        yc = base_r + z_slope * (z - depth / 2.0) + amp * np.sin(2.0 * np.pi * xx / size + ph)
        d = np.abs(yy - yc)
        gt = (d <= hw) & (xx >= 5) & (xx <= size - 6)
        vol_gt[z] = gt.astype(np.uint8)
        bg = 0.58 + gaussian_filter(rng.standard_normal((size, size)), sigma=3.0) * 0.07
        # SBF-SEM dark-centre polarity (matching slice 0031)
        band = np.exp(-0.5 * (d / max(0.8 * hw, 1.0)) ** 2) * ((xx >= 5) & (xx <= size - 6))
        noise_sd = 0.095
        vol_img[z] = np.clip(bg - 0.25 * band + rng.normal(0.0, noise_sd, (size, size)), 0.0, 1.0).astype(
            np.float32
        )
    # Sparse supervision: ONLY the last slice (z = depth - 1, like SBF-SEM 0031) is labelled; others 255
    sparse_target = np.full((depth, size, size), IGNORE_INDEX, dtype=np.uint8)
    sparse_target[-1] = vol_gt[-1]
    return {"image": vol_img, "gt_true": vol_gt, "sparse_target": sparse_target}


if HAS_TORCH:

    class _ConvBlock2D(nn.Module):
        def __init__(self, c_in: int, c_out: int) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
                nn.GroupNorm(min(8, c_out), c_out),
                nn.GELU(),
                nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
                nn.GroupNorm(min(8, c_out), c_out),
                nn.GELU(),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

    class MiniUNet2D(nn.Module):
        """Compact ~110K-param 2D U-Net for controlled synthetic loss benchmarking."""

        def __init__(self, base: int = 16) -> None:
            super().__init__()
            self.e1 = _ConvBlock2D(1, base)
            self.e2 = _ConvBlock2D(base, base * 2)
            self.e3 = _ConvBlock2D(base * 2, base * 4)
            self.pool = nn.MaxPool2d(2)
            self.u2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
            self.d2 = _ConvBlock2D(base * 4, base * 2)
            self.u1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
            self.d1 = _ConvBlock2D(base * 2, base)
            self.head = nn.Conv2d(base, 2, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x1 = self.e1(x)
            x2 = self.e2(self.pool(x1))
            x3 = self.e3(self.pool(x2))
            y2 = self.d2(torch.cat([self.u2(x3), x2], dim=1))
            y1 = self.d1(torch.cat([self.u1(y2), x1], dim=1))
            return self.head(y1)

    class MiniUNet3D(nn.Module):
        """Compact anisotropic 3D U-Net (xy pooling only, preserves Z depth) for L8 vs L1 check."""

        def __init__(self, base: int = 12) -> None:
            super().__init__()
            self.e1 = nn.Sequential(
                nn.Conv3d(1, base, (3, 3, 3), padding=1, bias=False),
                nn.GroupNorm(4, base),
                nn.GELU(),
            )
            self.e2 = nn.Sequential(
                nn.Conv3d(base, base * 2, (3, 3, 3), padding=1, bias=False),
                nn.GroupNorm(4, base * 2),
                nn.GELU(),
            )
            self.pool = nn.MaxPool3d((1, 2, 2))
            self.u1 = nn.ConvTranspose3d(base * 2, base, (1, 2, 2), stride=(1, 2, 2))
            self.d1 = nn.Sequential(
                nn.Conv3d(base * 2, base, (3, 3, 3), padding=1, bias=False),
                nn.GroupNorm(4, base),
                nn.GELU(),
            )
            self.head = nn.Conv3d(base, 2, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x1 = self.e1(x)
            x2 = self.e2(self.pool(x1))
            y1 = self.d1(torch.cat([self.u1(x2), x1], dim=1))
            return self.head(y1)


def _git_commit() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def _git_dirty() -> bool | None:
    try:
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_ROOT, capture_output=True,
            text=True, check=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return bool(status.stdout.strip())


_BENCHMARK_METRICS_2D = (
    "fg_dice", "ms_dice", "cldice", "centerline_f1_50nm", "centerline_f1_25nm",
    "assd_nm", "hd95_nm", "width_bias_px", "width_bias_nm", "gap_f1", "gap_recall",
    "false_bridge_rate", "gap_free_specificity", "null_fp_area_rate", "distractor_fp_rate",
)
_BENCHMARK_METRICS_3D = (
    "labelled_slice_fg_dice", "unlabelled_slices_fg_dice", "unlabelled_slices_soft_dice",
    "unlabelled_slices_roc_auc", "mean_z_prob_jump",
)


def _metric_statistics(
    rows: Sequence[dict[str, Any]], keys: Sequence[str]
) -> dict[str, dict[str, float | None]]:
    stats = {name: {} for name in ("mean", "median", "std", "sample_std")}
    for key in keys:
        values = [row[key] for row in rows if row.get(key) is not None and math.isfinite(row[key])]
        stats["mean"][key] = float(np.mean(values)) if values else None
        stats["median"][key] = float(np.median(values)) if values else None
        stats["std"][key] = float(np.std(values, ddof=0)) if values else None
        stats["sample_std"][key] = float(np.std(values, ddof=1)) if len(values) >= 2 else None
    return stats


def _score_phantom(pred: np.ndarray, item: dict[str, Any]) -> dict[str, Any]:
    return evaluate_segmentation_mask(
        pred, item["gt_true"], item["pixel_size_nm"], ignore_mask=item["eval_ignore"],
        confirmed_bg_mask=item["confirmed_bg"], distractor_mask=item["distractor_mask"],
        route_pts=item["route_pts"], true_gap_intervals=item["true_gap_intervals"],
    )


def _classical_sato_dark_ridge(image: np.ndarray, pixel_size_nm: float) -> np.ndarray:
    """Threshold multiscale dark ridges by a robust response z-score of 2.2."""
    sigmas = [max(0.8, nm / pixel_size_nm) for nm in (10, 15, 20, 30)]
    response = sato(image, sigmas=sigmas, black_ridges=True, mode="reflect")
    baseline = np.median(response)
    scale = max(float(1.4826 * np.median(np.abs(response - baseline))), 1e-6)
    return response > baseline + 2.2 * scale


def _score_sparse_z(prob: np.ndarray, gt: np.ndarray) -> dict[str, float | None]:
    gt = gt == 1
    pred = prob >= 0.5
    hard = [fg_dice(pred_z, gt_z) for pred_z, gt_z in zip(pred[:-1], gt[:-1])]
    soft, auc_vals = [], []
    for prob_z, gt_z in zip(prob[:-1], gt[:-1]):
        denom = float(prob_z.sum() + gt_z.sum())
        soft.append(float(2 * prob_z[gt_z].sum() / denom) if denom > 0.0 else 1.0)
        n_pos = int(gt_z.sum())
        n_neg = gt_z.size - n_pos
        if n_pos > 0 and n_neg > 0:
            ranks = rankdata(prob_z.ravel(), method="average")
            auc_vals.append(float((ranks[gt_z.ravel()].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)))
    return {
        "labelled_slice_fg_dice": fg_dice(pred[-1], gt[-1]),
        "unlabelled_slices_fg_dice": float(np.mean(hard)),
        "unlabelled_slices_soft_dice": float(np.mean(soft)),
        "unlabelled_slices_roc_auc": float(np.mean(auc_vals)) if auc_vals else None,
        "mean_z_prob_jump": float(np.abs(prob[1:] - prob[:-1]).mean()),
    }


def run_synthetic_phantom_benchmark(
    *,
    seeds: Sequence[int] = (42, 137, 2026),
    n_train: int = 72,
    n_test: int = 32,
    steps: int = 200,
    batch_size: int = 16,
    lr: float = 3e-3,
    losses_2d: Sequence[str] = ("L0", "L1", "L2", "L3", "L4", "L5", "L6", "L7"),
    run_3d_check: bool = True,
    steps_3d: int = 120,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Compare losses on a fixed synthetic test set with paired optimization seeds."""
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required (use ~/.venvs/mic_toolcards/bin/python)")
    if not len(seeds) or min(n_train, n_test, steps, batch_size) < 1 or (run_3d_check and steps_3d < 1):
        raise ValueError("Benchmark counts and steps must be positive, with at least one 2D seed")
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"

    test_data = [generate_em_bm_phantom(200_000 + i) for i in range(n_test)]
    x_test = torch.as_tensor(np.stack([item["image"] for item in test_data])[:, None], device=device)
    label_studies = {
        "rough_brush": tuple(resolve_loss_id(lid) for lid in losses_2d),
        "eroded_rim_255_with_bg0_anchor": ("L1", "L4", "L6", "L7"),
    }
    label_results: dict[str, Any] = {}
    for label_mode, losses in label_studies.items():
        train_data = [generate_em_bm_phantom(100_000 + i, label_mode=label_mode) for i in range(n_train)]
        x_train = torch.as_tensor(np.stack([item["image"] for item in train_data])[:, None], device=device)
        y_train = torch.as_tensor(np.stack([item["train_target"] for item in train_data]), device=device)
        summary: dict[str, Any] = {}
        for lid in losses:
            rows: list[dict[str, Any]] = []
            for seed in seeds:
                torch.manual_seed(int(seed))
                rng = np.random.default_rng(seed)
                model = MiniUNet2D(base=16).to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
                model.train()
                t0 = time.time()
                skipped = 0
                final_loss = None
                for _ in range(steps):
                    idx = rng.integers(0, n_train, size=batch_size)
                    xb, yb = x_train[idx], y_train[idx]
                    opt.zero_grad(set_to_none=True)
                    loss = compute_loss_torch(
                        lid, model(xb), yb, image=xb if lid == "L7" else None, crf_sigma_i=0.10,
                    )
                    if loss is None:
                        skipped += 1
                        continue
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                    sched.step()
                    final_loss = float(loss.item())
                train_sec = time.time() - t0

                model.eval()
                with torch.no_grad():
                    probs = torch.softmax(model(x_test), dim=1)[:, 1].cpu().numpy()
                metrics = [_score_phantom(prob >= 0.5, item) for prob, item in zip(probs, test_data)]
                rows.append({
                    "seed": int(seed), "train_sec": round(train_sec, 2), "final_loss": final_loss,
                    "skipped_steps": skipped, **_metric_statistics(metrics, _BENCHMARK_METRICS_2D)["mean"],
                })
            spec = SPEC_BY_ID[lid]
            summary[lid] = {
                "loss_id": lid, "name": spec.name, "formula": spec.formula, "per_seed": rows,
                **_metric_statistics(rows, _BENCHMARK_METRICS_2D),
            }
        label_results[label_mode] = summary

    comparators = {
        "rough_training_brush_vs_true_gt_anchor": [item["train_target"] == 1 for item in test_data],
        "all_foreground_negative_control": [np.ones_like(item["gt_true"], dtype=bool) for item in test_data],
        "classical_sato_dark_ridge": [
            _classical_sato_dark_ridge(item["image"], item["pixel_size_nm"]) for item in test_data
        ],
    }
    comparator_rows = {}
    for name, preds in comparators.items():
        rows = [_score_phantom(pred, item) for pred, item in zip(preds, test_data)]
        comparator_rows[name] = {"name": name, "mean": _metric_statistics(rows, _BENCHMARK_METRICS_2D)["mean"]}

    seeds_3d = (42, 137, 2026, 7, 99)
    summary_3d: dict[str, Any] = {}
    if run_3d_check:
        train_3d = [generate_3d_sbfsem_phantom(300_000 + i) for i in range(24)]
        test_3d = [generate_3d_sbfsem_phantom(400_000 + i) for i in range(12)]
        xt = torch.as_tensor(np.stack([item["image"] for item in train_3d])[:, None], device=device)
        yt = torch.as_tensor(np.stack([item["sparse_target"] for item in train_3d]), device=device)
        xe = torch.as_tensor(np.stack([item["image"] for item in test_3d])[:, None], device=device)
        for method in ("L1", "L8", "L8_warmup"):
            lid = "L1" if method == "L1" else "L8"
            seed_rows = []
            for seed in seeds_3d:
                torch.manual_seed(seed)
                rng = np.random.default_rng(seed)
                model = MiniUNet3D(base=12).to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_3d, eta_min=2e-4)
                model.train()
                for step in range(steps_3d):
                    idx = rng.integers(0, len(train_3d), size=8)
                    opt.zero_grad(set_to_none=True)
                    logits = model(xt[idx])
                    targets = yt[idx]
                    if lid == "L1":
                        loss = compute_loss_torch(lid, logits[:, :, -1], targets[:, -1])
                    else:
                        beta = 0.3 * min(1.0, step / (0.4 * steps_3d)) if method == "L8_warmup" else 0.3
                        loss = compute_loss_torch(lid, logits, targets, z_beta=beta)
                    if loss is not None:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        opt.step()
                        sched.step()
                model.eval()
                with torch.no_grad():
                    probs = torch.softmax(model(xe), dim=1)[:, 1].cpu().numpy()
                metrics = [_score_sparse_z(prob, item["gt_true"]) for prob, item in zip(probs, test_3d)]
                seed_rows.append({"seed": seed, **_metric_statistics(metrics, _BENCHMARK_METRICS_3D)["mean"]})
            summary_3d[method] = {
                "loss_id": lid, "name": SPEC_BY_ID[lid].name, "per_seed": seed_rows,
                **_metric_statistics(seed_rows, _BENCHMARK_METRICS_3D),
            }

    payload = {
        "schema_version": "bio_loss_phantom_benchmark/v2",
        "disclosure": "Synthetic controlled benchmark (AGENTS.md B-7, B-8).",
        "git_base_commit": _git_commit(),
        "git_dirty": _git_dirty(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "versions": {
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "skimage": skimage.__version__, "torch": torch.__version__,
        },
        "device": dev_name,
        "wall_time_sec": round(time.time() - t_start, 2),
        "std_ddof": {"std": 0, "sample_std": 1},
        "config_2d": {
            "seeds": list(seeds), "n_train": n_train, "n_test": n_test,
            "train_seed_start": 100_000, "test_seed_start": 200_000,
            "image_size": 128, "pixel_size_nm": 5.0, "model": "MiniUNet2D(base=16)",
            "steps": steps, "batch_size": batch_size, "lr": lr,
            "label_modes": {mode: list(losses) for mode, losses in label_studies.items()},
        },
        "rough_training_brush_vs_true_gt_anchor": comparator_rows["rough_training_brush_vs_true_gt_anchor"]["mean"],
        "results_2d_L0_to_L7": label_results["rough_brush"],
        "results_2d": {**label_results["rough_brush"], **comparator_rows},
        "results_2d_label_by_loss": label_results,
        "config_3d_sparse_z": {
            "enabled": run_3d_check, "depth": 7, "size": 64, "steps": steps_3d,
            "seeds": list(seeds_3d), "train_seed_start": 300_000, "test_seed_start": 400_000,
            "n_train": 24, "n_test": 12, "noise_sd": 0.095,
            "supervision": "only z=6 labelled, z=0..5 set to ignore=255",
            "warmup_fraction": 0.4, "z_beta": 0.3,
        },
        "results_3d_L1_vs_L8": summary_3d,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return payload


def _format_metric(value: float | None, spec: str) -> str:
    return "   -  " if value is None else format(value, spec)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="Print loss registry L0-L8 and exit")
    parser.add_argument("--run-phantom-benchmark", action="store_true", help="Run synthetic phantom benchmark")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--steps-3d", type=int, default=120)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 137, 2026])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if args.list or not args.run_phantom_benchmark:
        for s in LOSS_SPECS:
            print(f"{s.loss_id}  {s.name:28s}  {s.formula}")
        if not args.run_phantom_benchmark:
            return

    res = run_synthetic_phantom_benchmark(
        seeds=args.seeds,
        steps=args.steps,
        steps_3d=args.steps_3d,
        out_path=args.out,
    )
    print(f"Completed synthetic phantom benchmark in {res['wall_time_sec']}s on {res['device']}")
    print("2D Results (optimization-seed means for trained losses)")
    columns = (
        ("fgDice", "fg_dice", "6.3f"), ("msDice", "ms_dice", "6.3f"),
        ("clDice", "cldice", "6.3f"), ("F1@50", "centerline_f1_50nm", "6.3f"),
        ("ASSD", "assd_nm", "6.1f"), ("wBias", "width_bias_px", "+6.2f"),
        ("GapRec", "gap_recall", "6.3f"), ("Bridge", "false_bridge_rate", "6.3f"),
        ("NullFP", "null_fp_area_rate", "6.4f"), ("DistFP", "distractor_fp_rate", "6.4f"),
    )
    print(f"{'Loss':4s} {'Name':43s} " + " ".join(f"{label:>6s}" for label, _, _ in columns))
    for entry in res["results_2d"].values():
        metrics = " ".join(_format_metric(entry["mean"][key], fmt) for _, key, fmt in columns)
        print(f"{entry.get('loss_id', '-'):4s} {entry['name']:43s} {metrics}")
    eroded = res["results_2d_label_by_loss"]["eroded_rim_255_with_bg0_anchor"]
    print("\nEroded-rim label ablation")
    for lid, entry in eroded.items():
        metrics = " ".join(_format_metric(entry["mean"][key], fmt) for _, key, fmt in columns)
        print(f"{lid:4s} {entry['name']:43s} {metrics}")
    if res["results_3d_L1_vs_L8"]:
        print("\n3D Sparse-Z Results (optimization-seed means)")
        for method, entry in res["results_3d_L1_vs_L8"].items():
            metrics = ", ".join(
                f"{key}={_format_metric(entry['mean'][key], '.4f')}" for key in _BENCHMARK_METRICS_3D
            )
            print(f"  {method} ({entry['name']}): {metrics}")


if __name__ == "__main__":
    main()
