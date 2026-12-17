# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""DEC-41e v1.1 Phase C (``E3.0 -> E3.1 -> E3.2``): clean-room post-processing, scale degradation and fold-safe teacher
helpers for Challenge 1.11.

Original MIT code written for this repository (``G-3`` / ``L-2``): nothing here is copied from another branch or from an
unlicensed code base. Top-level imports are ``numpy``, ``scipy.ndimage`` and ``skimage.morphology.skeletonize`` only;
``PIL`` is imported inside ``scale_degrade_patch_lanczos_bicubic`` and nowhere else. No ``torch``.

* ``fable_hysteresis_component``: component-only hysteresis for low-magnification frames (``> 10 nm/px``). A connected
  component of ``prob >= t_lo`` is kept when it holds a pixel with ``prob >= t_hi`` and its skeleton is at least
  ``min_skeleton_len_nm`` long. No closing, no dilation, no gap bridging: the output is a subset of ``prob >= t_lo``.
* ``pitch_routed_ens3_mask``: seed-mean probability; plain cutoff at ``<= 10 nm/px``, component hysteresis above.
* ``scale_degrade_patch_lanczos_bicubic``: LANCZOS downsample to a coarser pitch, BICUBIC back to the same shape.
* ``ScaleDegradeSampler`` / ``MixedSampler``: duck-typed wrappers around a patch sampler (``sample`` / ``null_patch``).
* ``fold_teacher_keys`` / ``load_fold_teacher`` / ``build_fold_safe_pseudo_target``: fold ``k``'s own 3-seed teacher
  statistics of a legal pool frame and the trinary pseudo target built from them (Anti-Leakage Fix #3).
* ``read_frozen_c2_baseline`` / ``evaluate_promotion_gate``: the frozen baseline is read from the committed summary
  JSON at run time (no constants in code) and compared with the pre-registered ``DEC-41e`` promotion gate.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

from . import targets

EIGHT = np.ones((3, 3), dtype=int)
PITCH_ROUTE_NM = 10.0                       # hysteresis applies strictly above this pixel size
T_LO = 0.50
T_HI = 0.85
MIN_SKELETON_LEN_NM = 150.0
LOWMAG_PITCHES_NM = (7.35, 12.13, 15.61, 19.98)
LOWMAG_PROB = 0.5
PATCH_CLIP = 8.0                            # MAD-normalised grey is clipped to [-8, 8] everywhere in bm_1_11

PSEUDO_P_MIN = 0.90
PSEUDO_STD_MAX = 0.08
PSEUDO_BG_P_MAX = 0.10
PSEUDO_BG_MIN_DIST_NM = targets.BG_MIN_DIST_NM          # 450 nm
POOL_FRACTION = 0.35

RESERVED_FRAMES = tuple(f'Os80_IIb_{i:02d}' for i in (3, 4, 9, 25, 27, 30, 34, 36))
FOLD_LOCKED_FRAMES = tuple(f'Os80_IIb_{i:02d}' for i in (19, 20, 37))
FOLDS = ('F0', 'F1', 'F2', 'F3')
BASELINE_ARM = 'C2_dinov2b_lora_nnPU'
DECISION_MODES = ('fold_cal', 'fixed_p05')
GATE = {'cv_f1_50nm_min': 0.825, 'distractor_fp_pct_max': 0.50, 'fbr_max': 0.05, 'n_gaps_evaluable_min': 20,
        'n_gaps_inserted': 32, 'det05_f1_gain_min': 0.05, 'cv_f1_gain_min': 0.015}
STATUS_PROMOTED = 'PROMOTION_GATE_PASSED'
STATUS_NOT_PROMOTED = 'CONTROLLED_ABLATION_NOT_PROMOTED'


# ================================================================================================ hysteresis ==
def skeleton_length_px(labels: np.ndarray, n_labels: int) -> np.ndarray:
    """Skeleton arc length in pixels of every labelled component (index ``i`` -> label ``i + 1``).

    The whole mask is skeletonised once: thinning only reads 3 x 3 neighbourhoods and two different 8-connected
    components never share one, so this equals skeletonising each component alone. The arc length of a skeleton is
    ``1`` (pixel footprint) plus ``1`` per orthogonal neighbour pair plus ``sqrt(2)`` per diagonal pair that is not
    already joined by an orthogonal corner pixel; an empty skeleton has length ``0``.
    """
    lab = np.asarray(labels)
    out = np.zeros(int(n_labels), dtype=np.float64)
    if n_labels <= 0:
        return out
    sk = skeletonize(lab > 0)
    if not sk.any():
        return out
    ids = np.where(sk, lab, 0)

    def add(pair: np.ndarray, first: np.ndarray, weight: float) -> None:
        out[:] += weight * np.bincount(first[pair], minlength=n_labels + 1)[1:n_labels + 1]

    add(sk[:, :-1] & sk[:, 1:], ids[:, :-1], 1.0)
    add(sk[:-1, :] & sk[1:, :], ids[:-1, :], 1.0)
    add(sk[:-1, :-1] & sk[1:, 1:] & ~(sk[:-1, 1:] | sk[1:, :-1]), ids[:-1, :-1], math.sqrt(2.0))
    add(sk[:-1, 1:] & sk[1:, :-1] & ~(sk[:-1, :-1] | sk[1:, 1:]), ids[:-1, 1:], math.sqrt(2.0))
    out += np.bincount(ids.ravel(), minlength=n_labels + 1)[1:n_labels + 1] > 0
    return out


def fable_hysteresis_component(prob: np.ndarray, px_nm: float, *, t_lo: float = T_LO, t_hi: float = T_HI,
                               min_skeleton_len_nm: float = MIN_SKELETON_LEN_NM) -> np.ndarray:
    """Component-only hysteresis mask of a low-magnification probability map (``px_nm > 10`` only).

    Keeps every 8-connected component of ``prob >= t_lo`` that (a) contains at least one pixel with ``prob >= t_hi``
    and (b) has a skeleton of at least ``min_skeleton_len_nm``. Whole components are kept or dropped: there is no
    morphological closing, no dilation and no gap bridging, so the result is always a subset of ``prob >= t_lo`` and
    two components are never joined (``no_silent_bridge``). Calling it at ``px_nm <= 10`` is an error: at high
    magnification ``pitch_routed_ens3_mask`` uses the plain cutoff and never prunes short segments.
    """
    p = np.asarray(prob)
    if p.ndim != 2:
        raise ValueError('prob must be a 2D map')
    px = float(px_nm)
    if not math.isfinite(px) or px <= PITCH_ROUTE_NM:
        raise ValueError(f'fable_hysteresis_component applies only above {PITCH_ROUTE_NM} nm/px (got {px_nm}); '
                         'use pitch_routed_ens3_mask for the high-magnification route')
    if not (0.0 < t_lo <= t_hi <= 1.0):
        raise ValueError('need 0 < t_lo <= t_hi <= 1')
    if min_skeleton_len_nm < 0:
        raise ValueError('min_skeleton_len_nm must be >= 0')
    lo = p >= t_lo
    lab, n = ndi.label(lo, structure=EIGHT)
    if n == 0:
        return np.zeros(p.shape, dtype=bool)
    idx = np.arange(1, n + 1)
    has_seed = np.asarray(ndi.maximum(p, labels=lab, index=idx)) >= t_hi
    long_enough = skeleton_length_px(lab, n) * px >= float(min_skeleton_len_nm)
    keep = np.zeros(n + 1, dtype=bool)
    keep[1:] = has_seed & long_enough
    out = keep[lab]
    if (out & ~lo).any():                                    # no_silent_bridge invariant
        raise RuntimeError('hysteresis output left the t_lo support')
    return out


def pitch_routed_ens3_mask(prob_members: np.ndarray, px_nm: float, threshold_prob: float, *, t_lo: float = T_LO,
                           t_hi: float = T_HI, min_skeleton_len_nm: float = MIN_SKELETON_LEN_NM) -> np.ndarray:
    """Decision mask of a seed ensemble: ``(N, H, W)`` member probabilities (``N = 3`` for ``ens3``) -> ``(H, W)`` bool.

    ``px_nm <= 10``: ``mean >= threshold_prob`` (no length pruning, short true segments stay).
    ``px_nm > 10``: ``fable_hysteresis_component(mean, ...)`` (``threshold_prob`` is not used on this route).
    """
    m = np.asarray(prob_members)
    if m.ndim != 3 or m.shape[0] < 1:
        raise ValueError('prob_members must have shape (N, H, W) with N >= 1')
    prob_mean = np.mean(m, axis=0, dtype=np.float32)
    if float(px_nm) <= PITCH_ROUTE_NM:
        return prob_mean >= threshold_prob
    return fable_hysteresis_component(prob_mean, px_nm, t_lo=t_lo, t_hi=t_hi,
                                      min_skeleton_len_nm=min_skeleton_len_nm)


def decision_probability(prob_mean: np.ndarray, mask: np.ndarray, threshold_prob: float) -> np.ndarray:
    """Score map whose ``>= 0.5`` set is exactly ``mask`` (float64), for evaluators that threshold a map at 0.5.

    Inside the logit domain the map is ``sigmoid(logit(prob_mean) - logit(threshold_prob))`` (a monotone shift, so
    rank statistics are those of ``prob_mean``); it is then clamped to ``>= 0.5`` on ``mask`` and to just below 0.5
    elsewhere, which only moves values of pixels a component rule removed or of rounding ties.
    """
    p = np.clip(np.asarray(prob_mean, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    t = min(max(float(threshold_prob), 1e-12), 1.0 - 1e-12)
    z = np.log(p) - np.log1p(-p) - (math.log(t) - math.log1p(-t))
    d = 1.0 / (1.0 + np.exp(-z))
    below = np.nextafter(0.5, 0.0)
    return np.where(np.asarray(mask, bool), np.maximum(d, 0.5), np.minimum(d, below))


# ================================================================================================ scale degradation ==
def scale_degrade_patch_lanczos_bicubic(patch_ch0: np.ndarray, native_px_nm: float, target_px_nm: float,
                                        rng: np.random.Generator) -> np.ndarray:
    """Low-magnification degradation of one ``(H, W)`` normalised float32 patch sampled at ``native_px_nm``.

    The patch is downsampled with ``LANCZOS`` by ``native_px_nm / target_px_nm`` (the grid a ``target_px_nm`` frame
    would have) and upsampled back to exactly ``(H, W)`` with ``BICUBIC``. Label masks are never passed through this
    function: they stay unchanged. ``target_px_nm <= native_px_nm`` returns a copy. The resampling is deterministic;
    ``rng`` is accepted so every augmentation helper shares one call signature, and it is not consumed here (the
    caller draws the target pitch).
    """
    from PIL import Image

    a = np.ascontiguousarray(np.asarray(patch_ch0, dtype=np.float32))
    if a.ndim != 2:
        raise ValueError('patch_ch0 must be a 2D patch')
    native, target = float(native_px_nm), float(target_px_nm)
    if not (native > 0 and target > 0):
        raise ValueError('pixel sizes must be positive')
    if not isinstance(rng, np.random.Generator):
        raise TypeError('rng must be a numpy Generator')
    h, w = a.shape
    f = native / target
    if f >= 1.0:
        return a.copy()
    small = (max(1, int(round(w * f))), max(1, int(round(h * f))))
    im = Image.fromarray(a)
    if im.mode != 'F':
        raise RuntimeError(f'expected a 32-bit float image (mode F), got mode {im.mode}')
    down = im.resize(small, resample=Image.Resampling.LANCZOS)
    back = down.resize((w, h), resample=Image.Resampling.BICUBIC)
    out = np.asarray(back, dtype=np.float32)
    if out.shape != (h, w):
        raise RuntimeError('scale degradation changed the patch shape')
    return np.ascontiguousarray(out)


class ScaleDegradeSampler:
    """Wraps a patch sampler: each real patch is scale-degraded with probability ``lowmag_prob`` to a pitch drawn from
    ``pitches_nm``; channel 0 only, clipped back to ``[-8, 8]``; every label array of the batch is left untouched.

    The wrapper draws from its **own** generator, so the wrapped sampler's patch stream is exactly the stream it would
    produce without the wrapper. ``null_patch`` is delegated unchanged (the contrast null keeps the frozen protocol).
    """

    def __init__(self, base: Any, native_px_nm: float, rng: np.random.Generator, *, lowmag_prob: float = LOWMAG_PROB,
                 pitches_nm: Sequence[float] = LOWMAG_PITCHES_NM):
        if not (0.0 <= lowmag_prob <= 1.0):
            raise ValueError('lowmag_prob must lie in [0, 1]')
        self.base, self.native, self.rng = base, float(native_px_nm), rng
        self.lowmag_prob, self.pitches = float(lowmag_prob), tuple(float(p) for p in pitches_nm)
        self.n_patches = 0
        self.n_degraded = 0
        self.by_pitch = {p: 0 for p in self.pitches}

    def sample(self, n: int) -> dict:
        b = self.base.sample(n)
        x = b['x']
        for i in range(len(x)):
            self.n_patches += 1
            if self.rng.random() >= self.lowmag_prob:
                continue
            pitch = self.pitches[int(self.rng.integers(len(self.pitches)))]
            y = scale_degrade_patch_lanczos_bicubic(x[i, 0], self.native, pitch, self.rng)
            x[i, 0] = np.clip(y, -PATCH_CLIP, PATCH_CLIP)
            self.n_degraded += 1
            self.by_pitch[pitch] += 1
        return b

    def null_patch(self) -> np.ndarray:
        return self.base.null_patch()

    def stats(self) -> dict:
        return {'n_real_patches': self.n_patches, 'n_scale_degraded': self.n_degraded,
                'by_pitch_nm': {f'{k:g}': v for k, v in self.by_pitch.items()}}


class MixedSampler:
    """Per patch: the pool (pseudo-labelled) sampler with probability ``pool_fraction``, else the real sampler.
    Contrast nulls always come from the real (reviewed) frames."""

    def __init__(self, real: Any, pool: Any, rng: np.random.Generator, pool_fraction: float = POOL_FRACTION):
        if not (0.0 <= pool_fraction < 1.0):
            raise ValueError('pool_fraction must lie in [0, 1)')
        self.real, self.pool, self.rng, self.pool_fraction = real, pool, rng, float(pool_fraction)
        self.n_real = 0
        self.n_pool = 0

    def sample(self, n: int) -> dict:
        parts = []
        for _ in range(n):
            from_pool = bool(self.rng.random() < self.pool_fraction)
            parts.append((self.pool if from_pool else self.real).sample(1))
            self.n_pool += int(from_pool)
            self.n_real += int(not from_pool)
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

    def null_patch(self) -> np.ndarray:
        return self.real.null_patch()

    def stats(self) -> dict:
        tot = max(1, self.n_real + self.n_pool)
        return {'n_real_labelled_patches': self.n_real, 'n_pool_pseudo_patches': self.n_pool,
                'observed_pool_fraction': round(self.n_pool / tot, 4)}


# ================================================================================================ fold-safe teacher ==
def fold_teacher_keys(fold: str) -> tuple[str, str]:
    """``(mean key, std key)`` of fold ``fold``'s own 3-seed teacher in an E2 pool cache; any other fold id is refused."""
    if fold not in FOLDS:
        raise ValueError(f'unknown outer fold {fold!r}; expected one of {FOLDS}')
    return f'fold_{fold}_mean_p', f'fold_{fold}_std_p'


def assert_legal_pool_frame(frame_id: str, pool_frames: Sequence[str] | None = None) -> None:
    """Refuse a reserved prospective frame, a fold-locked neighbour, or (with ``pool_frames``) any non-pool frame."""
    fid = str(frame_id)
    if fid in RESERVED_FRAMES:
        raise PermissionError(f'{fid} is a sealed reserved prospective frame (never read)')
    if fid in FOLD_LOCKED_FRAMES:
        raise PermissionError(f'{fid} is a fold-locked unlabelled frame (never read)')
    if pool_frames is not None and fid not in set(pool_frames):
        raise PermissionError(f'{fid} is not in rd_m2_unlabelled_pool')


def load_fold_teacher(archive: Any, fold: str, frame_id: str, pool_frames: Sequence[str] | None = None
                      ) -> tuple[np.ndarray, np.ndarray]:
    """Fold ``fold``'s own teacher mean / std probability of one legal pool frame, as float32.

    ``archive`` is a path to an E2 ``pool26_logits/<frame>.npz`` or an open mapping with the same keys. Exactly two
    keys are read (``fold_<fold>_mean_p``, ``fold_<fold>_std_p``): the 12-checkpoint ``logit_mean`` /
    ``cross_fold_12ckpt_std`` and every other fold's statistics are never touched. A path whose file name is not
    ``<frame_id>.npz`` is refused.
    """
    assert_legal_pool_frame(frame_id, pool_frames)
    k_mean, k_std = fold_teacher_keys(fold)

    def take(z: Any) -> tuple[np.ndarray, np.ndarray]:
        names = set(getattr(z, 'files', None) or z.keys())
        if k_mean not in names or k_std not in names:
            raise KeyError(f'{frame_id}: teacher keys {k_mean} / {k_std} are missing')
        mean_p, std_p = np.asarray(z[k_mean], dtype=np.float32), np.asarray(z[k_std], dtype=np.float32)
        if mean_p.ndim != 2 or mean_p.shape != std_p.shape:
            raise ValueError(f'{frame_id}: teacher mean / std must share one 2D shape')
        return mean_p, std_p

    if isinstance(archive, (str, Path)):
        path = Path(archive)
        if path.name != f'{frame_id}.npz':
            raise PermissionError(f'teacher cache {path.name} does not belong to {frame_id}')
        with np.load(path, allow_pickle=False) as z:
            return take(z)
    return take(archive)


def build_fold_safe_pseudo_target(mean_p: np.ndarray, std_p: np.ndarray, img: np.ndarray, px_nm: float, *,
                                  p_min: float = PSEUDO_P_MIN, std_max: float = PSEUDO_STD_MAX,
                                  bg_p_max: float = PSEUDO_BG_P_MAX, t_lo: float = T_LO, t_hi: float = T_HI,
                                  min_skeleton_len_nm: float = MIN_SKELETON_LEN_NM
                                  ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Trinary pseudo target of one unlabelled pool frame from one fold's own teacher. Returns
    ``(target uint8, pseudo_fg bool, record)``.

    * ``P_pseudo = (mean_p >= p_min) & (std_p <= std_max)``; at ``px_nm > 10`` it is first restricted to the
      components kept by ``fable_hysteresis_component(mean_p)`` (hysteresis **before** the consensus cut).
    * positives (``1``): the eroded core of ``P_pseudo`` (``targets.erode_brush_core``, the same erosion the reviewed
      brush gets); the rest of ``P_pseudo`` is the rim (``255``, in no loss set).
    * confident negatives (``0``): audited bright empty lumen (``targets.audit_empty_lumen_bg``) that is
      ``>= 450 nm`` from ``P_pseudo`` **and** from the teacher's ``mean_p >= t_lo`` support, and where
      ``mean_p <= bg_p_max``.
    * everything else stays unknown (``255``): tissue outside the core is the nnPU unlabelled set, never a negative.
    """
    mp_, sp_ = np.asarray(mean_p, dtype=np.float32), np.asarray(std_p, dtype=np.float32)
    im = np.asarray(img)
    if mp_.ndim != 2 or mp_.shape != sp_.shape or im.shape != mp_.shape:
        raise ValueError('mean_p, std_p and img must share one 2D shape')
    px = float(px_nm)
    consensus = (mp_ >= p_min) & (sp_ <= std_max)
    low_mag = px > PITCH_ROUTE_NM
    kept = fable_hysteresis_component(mp_, px, t_lo=t_lo, t_hi=t_hi,
                                      min_skeleton_len_nm=min_skeleton_len_nm) if low_mag else None
    fg = consensus & kept if low_mag else consensus
    support = mp_ >= t_lo
    lumen, lrec = targets.audit_empty_lumen_bg(im, fg, px, 'TEM')
    far = targets.brush_distance_nm(support, px) >= PSEUDO_BG_MIN_DIST_NM if support.any() else np.ones(fg.shape, bool)
    confirmed = lumen & far & (mp_ <= bg_p_max)
    tgt = targets.build_trinary_target(fg, px, confirmed, mode='eroded_rim_255',
                                       bg_min_dist_nm=PSEUDO_BG_MIN_DIST_NM)
    core, bg0 = tgt == 1, tgt == 0
    if (core & ~fg).any() or (bg0 & (fg | support)).any() or (bg0 & (mp_ > bg_p_max)).any():
        raise RuntimeError('pseudo target violates the fold-safe contract')
    n = fg.size
    rec = {'px_nm': px, 'route': 'low_mag_hysteresis_then_consensus' if low_mag else 'consensus_only',
           'n_px': int(n), 'consensus_px': int(consensus.sum()), 'pseudo_fg_px': int(fg.sum()),
           'pseudo_fg_frac': round(float(fg.mean()), 6), 'core_px': int(core.sum()),
           'hysteresis_kept_px': int(kept.sum()) if low_mag else None,
           'consensus_px_removed_by_hysteresis': int((consensus & ~fg).sum()) if low_mag else 0,
           'teacher_support_px_p_ge_t_lo': int(support.sum()), 'audited_lumen_px': int(lumen.sum()),
           'bg0_px': int(bg0.sum()), 'bg0_frac': round(float(bg0.mean()), 6),
           'unknown_frac': round(float((tgt == targets.IGNORE).mean()), 6),
           'lumen_audit_fail_closed': lrec['criteria'].get('fail_closed'),
           'target_sha256': targets.mask_sha256(tgt == 1)[:16] + targets.mask_sha256(tgt == 0)[:16]}
    return tgt, fg, rec


# ================================================================================================ baseline + gate ==
def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read_frozen_c2_baseline(summary_path: str | Path, arm: str = BASELINE_ARM) -> dict[str, Any]:
    """Frozen ``C2`` baseline numbers and ``fold_cal`` rules, read from the committed ``summary_m2b.json`` at call time.

    Nothing is hard-coded: a different file gives different numbers. Returns, per decision mode, the 8-frame CV
    record (per-seed mean) and the ``Os80_IIb_05`` detection-stress record, plus the per-(seed, fold) calibration
    rules and the file digest.
    """
    path = Path(summary_path)
    doc = json.loads(path.read_text(encoding='utf-8'))
    rec = doc['dec41a_arms'][arm]
    out: dict[str, Any] = {'arm': arm, 'source': path.as_posix(), 'sha256': _sha256_file(path),
                           'seeds': list(rec.get('seeds') or []), 'pi_u': rec.get('pi_u'), 'modes': {}}
    for mode in DECISION_MODES:
        m = rec[mode]
        cohort, det, dist = m['cohort_tem8'], m['detection_stress_05'], m['distractor_fp']
        out['modes'][mode] = {
            'cv_f1_50nm': float(cohort['mean_centerline_f1_50nm']), 'cv_cldice': float(cohort['mean_cldice']),
            'false_bridge_rate': cohort.get('false_bridge_rate'), 'n_gaps_evaluable': cohort.get('n_gaps_evaluable'),
            'n_gaps_inserted': cohort.get('n_gaps_inserted'),
            'distractor_fp_pct': dist.get('distractor_fp_pct'), 'collagen_fp_pct': dist.get('collagen_fp_pct'),
            'pred_fg_frac': (m.get('gate_metrics') or {}).get('pred_fg_frac'),
            'per_seed': {s: {'cv_f1_50nm': c.get('mean_centerline_f1_50nm'), 'cv_cldice': c.get('mean_cldice'),
                             'false_bridge_rate': c.get('false_bridge_rate'),
                             'n_gaps_evaluable': c.get('n_gaps_evaluable')}
                         for s, c in sorted((m.get('per_replicate_cohort') or {}).items())},
            'det05_f1_50nm': float(det['headline']['centerline_f1_50nm']),
            'det05_cldice': det['headline'].get('cldice'), 'det05_auc': det['headline'].get('window_roc_auc_all'),
            'det05_pred_fg_frac': det.get('pred_fg_frac')}
    cal = (rec.get('calibration') or {}).get('per_seed') or {}
    out['fold_cal_rules'] = {s: {k: dict(v['rule']) for k, v in folds.items()} for s, folds in cal.items()}
    return out


def evaluate_promotion_gate(*, per_seed: Mapping[str, Any], ens3: Mapping[str, Any], det05_f1_candidate: float | None,
                            baseline_cv_f1: float, baseline_det05_f1: float, gate: Mapping[str, Any] = GATE,
                            per_seed_fbr: Mapping[str, float | None] | None = None,
                            baseline_per_seed_fbr: Mapping[str, float | None] | None = None) -> dict[str, Any]:
    """Pre-registered ``DEC-41e`` promotion gate. ``per_seed`` / ``ens3`` hold ``cv_f1_50nm``, ``distractor_fp_pct``,
    ``false_bridge_rate`` and ``n_gaps_evaluable`` at the ``fold_cal`` rule (``per_seed``: the frozen evaluator's mean
    over seeds). Both must clear the absolute bars; the improvement clause compares the candidate (``ens3`` with the
    pitch-routed decision rule) with the frozen baseline read from the committed summary. A missing value fails.

    ``per_seed_fbr`` / ``baseline_per_seed_fbr`` map each seed to its own ``fold_cal`` false-bridge rate for the
    candidate arm and for the frozen comparator. The pre-registered "0 single-seed bridging regression" condition
    (plan v1.1, E3 promotion gate) is the tenth term, ``per_seed_zero_bridging_regression``: it holds only when both
    mappings are non-empty, name exactly the same seeds, every value is finite, and no seed's rate is above the same
    seed's baseline rate (differences rounded to 6 decimals). Anything else fails closed. (Round 2 of the blind
    review, MF-1; the nine earlier terms are unchanged.)
    """
    def ge(v: Any, bar: float) -> bool:
        return v is not None and math.isfinite(float(v)) and float(v) >= bar

    def le(v: Any, bar: float) -> bool:
        return v is not None and math.isfinite(float(v)) and float(v) <= bar

    def finite(v: Any) -> bool:
        return v is not None and not isinstance(v, bool) and math.isfinite(float(v))

    terms: dict[str, bool] = {}
    for name, m in (('per_seed', per_seed), ('ens3', ens3)):
        terms[f'{name}_cv_f1_50nm_ge_{gate["cv_f1_50nm_min"]}'] = ge(m.get('cv_f1_50nm'), gate['cv_f1_50nm_min'])
        terms[f'{name}_distractor_fp_pct_le_{gate["distractor_fp_pct_max"]}'] = le(m.get('distractor_fp_pct'),
                                                                                   gate['distractor_fp_pct_max'])
        terms[f'{name}_fbr_le_{gate["fbr_max"]}'] = le(m.get('false_bridge_rate'), gate['fbr_max'])
        terms[f'{name}_gaps_evaluable_ge_{gate["n_gaps_evaluable_min"]}_of_{gate["n_gaps_inserted"]}'] = ge(
            m.get('n_gaps_evaluable'), gate['n_gaps_evaluable_min'])
    cand = {str(k): v for k, v in (per_seed_fbr or {}).items()}
    base = {str(k): v for k, v in (baseline_per_seed_fbr or {}).items()}
    comparisons: dict[str, dict[str, Any]] = {}
    for seed in sorted(set(cand) | set(base)):
        c, b = cand.get(seed), base.get(seed)
        both = seed in cand and seed in base and finite(c) and finite(b)
        delta = round(float(c) - float(b), 6) if both else None
        comparisons[seed] = {'candidate_fbr': float(c) if finite(c) else None,
                             'baseline_fbr': float(b) if finite(b) else None, 'delta_fbr': delta,
                             'no_regression': bool(both and delta <= 0.0)}
    zero_reg_ok = bool(cand and base and set(cand) == set(base)
                       and all(v['no_regression'] for v in comparisons.values()))
    terms['per_seed_zero_bridging_regression'] = bool(zero_reg_ok)
    # gains are rounded to 6 decimals (the evaluator reports 4), so binary float noise cannot flip a clause
    det_gain = (None if det05_f1_candidate is None
                else round(float(det05_f1_candidate) - float(baseline_det05_f1), 6))
    cv_gain = None if ens3.get('cv_f1_50nm') is None else round(float(ens3['cv_f1_50nm']) - float(baseline_cv_f1), 6)
    det_ok = ge(det_gain, gate['det05_f1_gain_min'])
    cv_ok = ge(cv_gain, gate['cv_f1_gain_min'])
    terms['improvement_det05_f1_gain_ge_0.05_or_cv_f1_gain_ge_0.015'] = bool(det_ok or cv_ok)
    passed = all(terms.values())
    return {'promotion_gate_passed': bool(passed), 'status': STATUS_PROMOTED if passed else STATUS_NOT_PROMOTED,
            'terms': terms, 'failed_terms': [k for k, v in terms.items() if not v],
            'det05_f1_candidate': det05_f1_candidate, 'det05_f1_gain_vs_baseline': det_gain,
            'cv_f1_gain_vs_baseline': cv_gain, 'det05_clause_passed': bool(det_ok), 'cv_clause_passed': bool(cv_ok),
            'baseline_cv_f1_50nm': float(baseline_cv_f1), 'baseline_det05_f1_50nm': float(baseline_det05_f1),
            'single_seed_bridging_regression_passed': bool(zero_reg_ok),
            'single_seed_bridging_comparisons': comparisons, 'gate': dict(gate)}
