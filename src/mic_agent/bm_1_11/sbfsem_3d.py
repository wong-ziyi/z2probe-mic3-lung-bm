"""SPEC-1.11-RD-05 (RD-M3, DEC-41b / Addendum #7): sparse-Z 3D SBF-SEM helpers for Challenge 1.11.

Original NumPy / SciPy / pure-PyTorch code (MIT). No ``timm`` / ``peft`` / ``ultralytics`` / ``bm3d`` / ``sam2``
dependency (L-2). Importing this module makes zero ``import torch`` attempts: the optional PyTorch 3D classes and volume
inference (``ResBlock3D``, ``MiniResUNet3D``, ``predict_volume_logits``, plus the ``torch`` / ``nn`` / ``F`` bindings)
are loaded lazily on first attribute access through the module ``__getattr__`` (PEP 562), and raise
``AttributeError`` when PyTorch is not installed. ``l8_continuity_loss`` only uses tensor methods and needs no import.

Stack: the 7 SBF-SEM slices ``03_Image_sequence_sorted_Hackathon0025..0031`` (``z = 0..6``, 7.0 nm/px,
``4068 x 4638``) of the single specimen ``Os80_IIb``. Only ``0031`` (``z = 6``) carries a painted brush; its RD-02
trinary target is strictly ``{1, 255}`` (zero audited ``bg = 0`` pixels).

* **Part A** (``spatial_dev_validation``): train on ``0031`` columns ``[0, 2247)``, score on ``[2391, 4638)``; the
  ``[2247, 2391)`` guard band (144 px = 1008 nm >= 1000 nm) is never part of any Part A array.
  ``crop_sbfsem_train_half`` is the hard guard every Part A training / normalisation / alignment / null-synthesis input
  passes through. Part A registration shifts are estimated by ``estimate_pairwise_shifts_train_half`` from the
  ``[0, 2247)`` crops only (runner default ``--part-a-shifts train-half``). Disclosure (B-2 / B-3, R1 MUST_FIX #1): the
  committed 0.5885 GPU-h RD-M3 run aligned Part A with the upstream ``sbfsem_alignment.json`` shifts, which were
  estimated on the full ``4068 x 4638`` slices; that run's metrics are preserved verbatim and the dependency is recorded
  in ``summary_m3.json['data']['alignment']``. This is a spatial dev-validation on one slice of one specimen, not an
  independent generalisation claim.
* **Part B** (``qualitative_propagation_qc``): full-``0031`` models propagated to the unlabelled ``0025..0030``;
  Z-continuity, shifted-null Z-persistence, a shuffled-Z negative control and the paired ``{50, 70}`` nm Z-pitch
  apparent 3D-normal width. Nothing on ``0025..0030`` is scored against labels (there are none).

Alignment convention (``sbfsem_alignment.json``): the cumulative shift ``(dy, dx)`` of a slice moves it onto the anchor
``0025``; a tissue point at ``p`` in slice ``s`` sits at ``p + shift_s`` on the anchor (``sbfsem_band.map_points``).
``align_stack(..., ref=fid)`` expresses every slice on the pixel grid of ``ref`` (``ndi.shift`` by
``shift_s - shift_ref``); with ``ref = 0025`` this is literally the anchor frame, with ``ref = 0031`` it is the same
anchor alignment followed by one global translation, so the labelled slice and its labels are never resampled.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from scipy import ndimage as ndi

# Optional PyTorch symbols, resolved by ``__getattr__`` (bottom of this module) on first access, never at import time.
_LAZY_TORCH_ATTRS = frozenset({'torch', 'nn', 'F', '_gn', 'ResBlock3D', 'MiniResUNet3D', 'predict_volume_logits'})
_TORCH_SYMBOLS: dict[str, Any] = {}

# ================================================================================================ constants ==
SBF_FRAMES = tuple(f'03_Image_sequence_sorted_Hackathon{i:04d}' for i in range(25, 32))
SBF_ANCHOR = SBF_FRAMES[0]
SBF_LABELLED = SBF_FRAMES[-1]
PX_NM = 7.0
SHAPE_HW = (4068, 4638)
TRAIN_COLS = (0, 2247)
GUARD_COLS = (2247, 2391)
VAL_COLS = (2391, 4638)
GUARD_BAND_NM = 1008.0
GUARD_MIN_NM = 1000.0
Z_PITCHES_NM = (50.0, 70.0)
ZPITCH_KEYS = ('50_nm', '70_nm')
ZPITCH_ENTRY_KEYS = ('z_pitch_nm', 'median_nm', 'iqr_nm', 'mad_nm', 'n_sites')
Z_MATCH_NM = 50.0
NULL_SHIFTS_NM = (450.0, 600.0, 750.0)
NULL_CLEAR_NM = 210.0
NORM_CLIP = 6.0
NULL_BLOCK_PX = 16
SHUFFLE_SEED = 4111
PART_A_LABEL = 'spatial_dev_validation'
PART_B_LABEL = 'qualitative_propagation_qc'
FORBIDDEN_PART_A_TERMS = ('held-out', 'held_out', 'held out', 'heldout', 'independent_test')
FORBIDDEN_PART_B_TERMS = ('ground_truth_accuracy', 'ground-truth accuracy', 'ground truth accuracy')
DEC39_DISCLOSURE = ('DEC-39: apparent 3D-normal width on single specimen stack, diagnostic only, NOT physical truth; '
                    'emitted for both candidate Z pitches (50 nm .nxs, 70 nm README), never one chosen silently')
CONTRAST_NULL_DISCLOSURE = ('R-5 contrast_null: y = 0 is imposed ONLY on synthetic contrast-null patches (Hermitian '
                            'phase-randomised pu_loss.phase_randomize_patch + 16x16 block-scrambled patches) synthesised '
                            'solely from the permitted training region (Part A: 0031 cols [0, 2247); Part B: full '
                            '4068 x 4638); w_null = 0.10 applied exactly once per optimiser update; no real pixel is '
                            'ever labelled 0')
B5_SAM2_RECORD = {'status': 'SKIPPED_OPTIONAL', 'reason': 'sam2 excluded per DEC-41 MVP scope & timebox'}
GUARD_RULE = {'auc_all_gt': 0.52, 'fg_min': 0.005, 'fg_max': 0.15, 'recall_50nm_min': 0.20}
GUARD_RULE_TEXT = ('two_sided_guard = window_roc_auc_all > 0.52 AND 0.005 <= pred_fg_frac <= 0.15 AND '
                   'centerline_recall_50nm >= 0.20 (seed-mean metrics on 0031 cols [2391, 4638))')
REQUIRED_PART_A_ARMS = ('sbfsem_frangi_dark', '2D_slice_indep', '3D_L1', '3D_L8_warmup', 'VFM_nnPU_L8',
                        'VFM_TEM_zeroshot')
REQUIRED_PART_B_ARMS = ('Registered-Copy', '2D_slice_indep', '3D_L1', '3D_L8_warmup', 'VFM_nnPU_L8')
SHUFFLED_Z_ARMS = ('3D_L1', '3D_L8_warmup', 'VFM_nnPU_L8')
DATASET_ATTRIBUTION = 'Os80_IIb (CC-BY-4.0, Charite & HU Berlin, NOMAD NE1mfyAZTMGXYMzBg_bhCQ)'
PROHIBITED_POOLS = ('tem', 'reviewed_tem', 'rd_m2_pool', 'fold_locked', 'reserved')
PART_A_SHIFT_MAX_PX = 64
TRAIN_HALF_SHIFT_PROVENANCE = 'crop_sbfsem_train_half -> scipy.fft unnormalized xcorr'
ALLOWED_C2_CKPT_KEYS = frozenset({'arm', 'family', 'fold', 'input', 'note', 'pi_u', 'seed', 'state_dict',
                                  'train_frames', 'vfm'})
C2_CKPT_MAX_TENSOR_DIM = 1024
MAD_SCALE = 1.4826


def _r(v: Any, n: int = 4) -> Any:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v
    return round(f, n) if math.isfinite(f) else None


# ================================================================================================ guard band ==
def crop_sbfsem_train_half(arr: np.ndarray, train_cols: tuple[int, int] = TRAIN_COLS,
                           guard_cols: tuple[int, int] = GUARD_COLS, *, col_offset: int = 0) -> np.ndarray:
    """Hard Part A guard: return ``arr`` unchanged iff its columns lie inside ``train_cols``; raise ``ValueError``
    otherwise.

    ``arr`` is a 2D ``(H, W)``, 3D ``(Z|C, H, W)`` or 4D ``(B, Z|C, H, W)`` native-grid array whose last axis holds
    columns; ``col_offset`` is the native column of ``arr[..., 0]``. Rejected: width ``> train_cols[1]`` (2247), any
    column span that intersects ``guard_cols`` ``[2247, 2391)``, or any span leaving ``train_cols``. Every Part A
    training, normalisation, alignment and contrast-null input passes through this function (on the native grid,
    before any resampling)."""
    a = np.asarray(arr)
    if a.ndim not in (2, 3, 4):
        raise ValueError(f'Part A spatial input must be 2D/3D/4D, got shape {a.shape}')
    t0, t1 = int(train_cols[0]), int(train_cols[1])
    g0, g1 = int(guard_cols[0]), int(guard_cols[1])
    w = int(a.shape[-1])
    c0 = int(col_offset)
    c1 = c0 + w
    if w > t1:
        raise ValueError(f'Part A input width {w} > train_cols[1] = {t1} (guard band / validation columns would leak)')
    if w < 1:
        raise ValueError('Part A input has zero width')
    if c0 < g1 and c1 > g0:
        raise ValueError(f'Part A input columns [{c0}, {c1}) intersect the guard band [{g0}, {g1})')
    if c0 < t0 or c1 > t1:
        raise ValueError(f'Part A input columns [{c0}, {c1}) leave train_cols [{t0}, {t1})')
    return a


def train_half_from_native(frame: np.ndarray, train_cols: tuple[int, int] = TRAIN_COLS) -> np.ndarray:
    """Columns ``[0, 2247)`` of a full-width native frame (copy), passed through ``crop_sbfsem_train_half``."""
    a = np.asarray(frame)
    if a.shape[-1] < train_cols[1]:
        raise ValueError(f'expected a native frame at least {train_cols[1]} columns wide, got {a.shape}')
    return crop_sbfsem_train_half(np.ascontiguousarray(a[..., train_cols[0]:train_cols[1]]).copy(), train_cols,
                                  col_offset=train_cols[0])


def val_half_from_native(frame: np.ndarray, val_cols: tuple[int, int] = VAL_COLS,
                         guard_cols: tuple[int, int] = GUARD_COLS) -> np.ndarray:
    """Columns ``[2391, 4638)`` (copy); they never overlap the guard band and never enter training."""
    a = np.asarray(frame)
    if a.shape[-1] < val_cols[1]:
        raise ValueError(f'expected a native frame at least {val_cols[1]} columns wide, got {a.shape}')
    if val_cols[0] < guard_cols[1] and val_cols[1] > guard_cols[0]:
        raise ValueError('val_cols intersect the guard band')
    return np.ascontiguousarray(a[..., val_cols[0]:val_cols[1]]).copy()


def densest_box(mask: np.ndarray, size: int, stride: int = 32) -> tuple[int, int, int, int]:
    """``(r0, c0, r1, c1)`` of the ``size x size`` window holding the most ``mask`` pixels (smoke ROI / figures)."""
    m = np.asarray(mask, bool)
    h, w = m.shape
    sh, sw = min(size, h), min(size, w)
    ii = np.pad(np.cumsum(np.cumsum(m.astype(np.int64), 0), 1), ((1, 0), (1, 0)))
    best, arg = -1, (0, 0)
    for r in list(range(0, h - sh + 1, stride)) + [h - sh]:
        for c in list(range(0, w - sw + 1, stride)) + [w - sw]:
            v = int(ii[r + sh, c + sw] - ii[r, c + sw] - ii[r + sh, c] + ii[r, c])
            if v > best:
                best, arg = v, (r, c)
    return arg[0], arg[1], arg[0] + sh, arg[1] + sw


# ================================================================================================ normalisation ==
def mad_stats(img: np.ndarray) -> tuple[float, float]:
    """``(median, max(1.4826 * MAD, 1e-6))`` (identical to ``features_l1.mad_stats``)."""
    x = np.asarray(img, dtype=np.float64)
    med = float(np.median(x))
    return med, float(max(1.4826 * np.median(np.abs(x - med)), 1e-6))


def normalize(img: np.ndarray, stats: tuple[float, float], clip: float = NORM_CLIP) -> np.ndarray:
    """Polarity-preserving clipped MAD z-score ``clip((img - med) / scale, -6, 6)`` (``features_l1.mad_normalize``
    with ``clip = 6``); the dark band core stays negative. ``vfm_lora`` divides by 6 internally."""
    x = np.asarray(img, dtype=np.float32)
    return np.clip((x - float(stats[0])) / float(stats[1]), -clip, clip).astype(np.float32)


def polarity_check(raw_permitted: np.ndarray, core_mask: np.ndarray, stats: tuple[float, float]) -> dict[str, Any]:
    """Dark-core polarity: the median core intensity must lie below the permitted-region median (``mad_core < 0``)."""
    raw = np.asarray(raw_permitted, dtype=np.float64)
    core = np.asarray(core_mask, bool)
    if core.shape != raw.shape or not core.any():
        raise ValueError('polarity check needs a non-empty core mask of the image shape')
    core_med = float(np.median(raw[core]))
    mad_core = (core_med - float(stats[0])) / float(stats[1])
    if not mad_core < 0:
        raise ValueError(f'SBF-SEM polarity check failed: core median {core_med} is not darker than the region median '
                         f'{stats[0]} (mad_core = {mad_core:.3f})')
    return {'polarity': 'dark', 'region_median': _r(stats[0], 4), 'region_mad_scale': _r(stats[1], 4),
            'core_median': _r(core_med, 4), 'mad_core': _r(mad_core, 4), 'n_core_px': int(core.sum()),
            'assert': 'mad_core < 0 (dark band core negative after normalisation)'}


def raw_tiff_polarity_stats(raw: np.ndarray, png: np.ndarray, core_mask: np.ndarray) -> dict[str, Any]:
    """Programmatic raw-TIFF vs preprocessed-PNG identity and dark-core polarity of one SBF-SEM frame (R1 #4).
    ``raw_mad`` is the plain ``median(|x - median|)``; ``scaled_mad_1p4826`` is ``1.4826 * raw_mad`` (the
    ``mad_stats`` / ``region_mad_scale`` convention)."""
    r = np.asarray(raw)
    p = np.asarray(png)
    core = np.asarray(core_mask, bool)
    if r.shape != p.shape or core.shape != r.shape or not core.any():
        raise ValueError(f'raw {r.shape} / png {p.shape} / core {core.shape} mismatch or empty core')
    rf = r.astype(np.float64)
    med = float(np.median(rf))
    core_med = float(np.median(rf[core]))
    mad = float(np.median(np.abs(rf - med)))
    diff = int(np.abs(rf - p.astype(np.float64)).max())
    return {'shape_hw': [int(r.shape[0]), int(r.shape[1])], 'raw_dtype': str(r.dtype), 'max_abs_diff': diff,
            'pixel_identical_to_png': diff == 0, 'raw_median': _r(med, 4), 'raw_core_median': _r(core_med, 4),
            'delta': _r(core_med - med, 4), 'raw_mad': _r(mad, 4), 'scaled_mad_1p4826': _r(MAD_SCALE * mad, 4),
            'mad_core_full_frame': _r((core_med - med) / max(MAD_SCALE * mad, 1e-6), 4),
            'n_core_px': int(core.sum()), 'polarity': 'dark' if core_med < med else 'not_dark',
            'core_definition': 'eroded brush core (RD-02 trinary target == 1) of the full 0031 frame'}


# ================================================================================================ alignment ==
def load_alignment(path: Path) -> dict[str, Any]:
    with open(path, encoding='utf-8') as fh:
        raw = json.load(fh)
    shifts = {k: (float(v['dy_px']), float(v['dx_px'])) for k, v in raw['cumulative_shifts_px'].items()}
    if tuple(sorted(shifts)) != SBF_FRAMES:
        raise ValueError(f'alignment frames {sorted(shifts)} != the 7 SBF-SEM frames')
    if raw.get('anchor_frame') != SBF_ANCHOR or shifts[SBF_ANCHOR] != (0.0, 0.0):
        raise ValueError('alignment anchor must be 0025 with a zero shift')
    return {'anchor': raw['anchor_frame'], 'shifts': shifts, 'px_nm': float(raw['native_pixel_size_nm']),
            'z_step_discrepancy': raw.get('z_step_discrepancy'), 'n_slices': int(raw['n_slices'])}


def relative_shift(shifts: Mapping[str, Sequence[float]], fid: str, ref: str) -> tuple[float, float]:
    """``ndi.shift`` vector that puts slice ``fid`` on the pixel grid of slice ``ref``."""
    a, b = shifts[fid], shifts[ref]
    return float(a[0]) - float(b[0]), float(a[1]) - float(b[1])


def _parabolic_offset(m: float, z: float, p: float) -> float:
    """Sub-sample vertex offset of the parabola through ``(-1, m), (0, z), (1, p)`` (0 unless ``z`` is a strict max)."""
    d = m - 2.0 * z + p
    if not d < 0:
        return 0.0
    return float(np.clip(0.5 * (m - p) / d, -0.5, 0.5))


def xcorr_shift_px(prev: np.ndarray, cur: np.ndarray, max_shift: int = PART_A_SHIFT_MAX_PX,
                   upsample: int = 10) -> tuple[float, float]:
    """``(dy, dx)`` such that ``ndi.shift(cur, (dy, dx)) ~ prev``: zero-mean, zero-padded (linear, no wrap-around)
    **unnormalised** cross-correlation via ``scipy.fft.rfft2`` / ``irfft2``, integer peak searched only inside
    ``|dy|, |dx| <= max_shift``, parabolic sub-pixel refinement per axis, rounded to ``1 / upsample`` px. Pure
    NumPy / SciPy (no Torch, no skimage), so it is identical in both venvs."""
    from scipy import fft as sfft
    a = np.asarray(prev, dtype=np.float64)
    b = np.asarray(cur, dtype=np.float64)
    if a.ndim != 2 or a.shape != b.shape:
        raise ValueError(f'xcorr needs two 2D arrays of one shape, got {a.shape} / {b.shape}')
    h, w = a.shape
    ms = int(min(int(max_shift), h // 2 - 1, w // 2 - 1))
    if ms < 1:
        raise ValueError(f'arrays {a.shape} too small for a shift search')
    a = a - a.mean()
    b = b - b.mean()
    shp = (h + ms, w + ms)
    c = sfft.irfft2(sfft.rfft2(a, shp) * np.conj(sfft.rfft2(b, shp)), shp)
    hh, ww = c.shape
    ys = np.r_[0:ms + 1, hh - ms:hh]
    xs = np.r_[0:ms + 1, ww - ms:ww]
    sub = c[np.ix_(ys, xs)]
    i, j = np.unravel_index(int(np.argmax(sub)), sub.shape)
    py, px = int(ys[i]), int(xs[j])
    oy = _parabolic_offset(c[(py - 1) % hh, px], c[py, px], c[(py + 1) % hh, px])
    ox = _parabolic_offset(c[py, (px - 1) % ww], c[py, px], c[py, (px + 1) % ww])
    iy = py if py <= hh // 2 else py - hh
    ix = px if px <= ww // 2 else px - ww
    q = float(max(int(upsample), 1))
    dy = float(np.clip(round((iy + oy) * q) / q, -ms, ms))
    dx = float(np.clip(round((ix + ox) * q) / q, -ms, ms))
    return dy + 0.0, dx + 0.0


def estimate_pairwise_shifts_train_half(slices: Sequence[np.ndarray], fids: Sequence[str], *,
                                        upsample: int = 10) -> dict[str, Any]:
    """Part A registration from training columns only (R1 MUST_FIX #1).

    Every slice is first passed through ``crop_sbfsem_train_half(col_offset=0)`` (width ``<= 2247``; a full-width
    frame raises), then pairwise ``(fids[i-1] -> fids[i])`` shifts are estimated with ``xcorr_shift_px`` (zero-mean,
    unnormalised ``scipy.fft`` cross-correlation, ``|dy|, |dx| <= 64`` px) and accumulated, ``fids[0]`` at ``(0, 0)``,
    in the ``sbfsem_alignment.json`` convention (``ndi.shift(slice_s, shift_s)`` lands on ``fids[0]``)."""
    if len(slices) != len(fids) or len(fids) < 2:
        raise ValueError('need >= 2 slices and one frame id per slice')
    tr = [crop_sbfsem_train_half(np.asarray(s), col_offset=0) for s in slices]
    if any(t.ndim != 2 or t.shape != tr[0].shape for t in tr):
        raise ValueError('train-half slices must be 2D arrays of one shape')
    pair: dict[str, list[float]] = {}
    cum: dict[str, tuple[float, float]] = {fids[0]: (0.0, 0.0)}
    for k in range(1, len(fids)):
        dy, dx = xcorr_shift_px(tr[k - 1], tr[k], PART_A_SHIFT_MAX_PX, upsample)
        pair[f'{fids[k - 1]}->{fids[k]}'] = [dy, dx]
        py, px = cum[fids[k - 1]]
        cum[fids[k]] = (round(py + dy, 6) + 0.0, round(px + dx, 6) + 0.0)
    return {'cumulative_shifts_px': cum, 'pairwise_shifts_px': pair, 'anchor_frame': fids[0],
            'cols_used': [0, int(tr[0].shape[-1])], 'shape_hw_used': list(tr[0].shape),
            'max_abs_shift_px': PART_A_SHIFT_MAX_PX, 'upsample': int(upsample),
            'provenance': TRAIN_HALF_SHIFT_PROVENANCE,
            'method': 'zero-mean, zero-padded (linear) unnormalised cross-correlation rfft2(a) * conj(rfft2(b)) -> '
                      'irfft2; integer peak within |dy|, |dx| <= 64 px; parabolic sub-pixel per axis rounded to '
                      '1/upsample px; NumPy / SciPy only (no Torch, no skimage)'}


def align_slice(img: np.ndarray, shift: Sequence[float], order: int = 1) -> np.ndarray:
    x = np.asarray(img, dtype=np.float32)
    if abs(float(shift[0])) < 1e-12 and abs(float(shift[1])) < 1e-12:
        return x.copy()
    return ndi.shift(x, (float(shift[0]), float(shift[1])), order=order, mode='nearest').astype(np.float32)


def align_stack(slices: Sequence[np.ndarray], fids: Sequence[str], shifts: Mapping[str, Sequence[float]],
                ref: str = SBF_LABELLED, order: int = 1) -> np.ndarray:
    """``(Z, H, W)`` float32 stack of ``slices`` on the grid of ``ref`` (bilinear ``ndi.shift``, ``mode='nearest'``).
    Only the given arrays are read: a Part A train-half crop is shifted inside its own columns."""
    if len(slices) != len(fids):
        raise ValueError('one frame id per slice')
    return np.stack([align_slice(s, relative_shift(shifts, f, ref), order) for s, f in zip(slices, fids)])


# ================================================================================================ contrast nulls ==
def block_scramble_patch(patch: np.ndarray, rng: np.random.Generator, block: int = NULL_BLOCK_PX) -> np.ndarray:
    """Randomly permute the ``block x block`` tiles of a 2D ``(P, P)`` or stacked ``(Z, P, P)`` patch (one shared
    permutation for every leading slice): local grey statistics kept, membrane continuity destroyed."""
    x = np.asarray(patch, dtype=np.float32)
    if x.ndim not in (2, 3):
        raise ValueError('patch must be 2D or (Z, P, P)')
    h, w = x.shape[-2:]
    if h % block or w % block:
        raise ValueError(f'patch {h}x{w} is not divisible by the block size {block}')
    nb_r, nb_c = h // block, w // block
    lead = x.shape[:-2]
    t = x.reshape(*lead, nb_r, block, nb_c, block)
    t = np.moveaxis(t, -3, -2).reshape(*lead, nb_r * nb_c, block, block)
    perm = rng.permutation(nb_r * nb_c)
    t = t[..., perm, :, :].reshape(*lead, nb_r, nb_c, block, block)
    return np.ascontiguousarray(np.moveaxis(t, -3, -2).reshape(x.shape)).astype(np.float32)


def phase_null_patch(patch: np.ndarray, rng: np.random.Generator, clip: float = NORM_CLIP) -> np.ndarray:
    """``pu_loss.phase_randomize_patch`` on a 2D patch, or independently on every slice of ``(Z, P, P)``, then clipped
    to the normalised range."""
    from mic_agent.bm_1_11.pu_loss import phase_randomize_patch
    x = np.asarray(patch, dtype=np.float32)
    if x.ndim == 2:
        return np.clip(phase_randomize_patch(x, rng), -clip, clip).astype(np.float32)
    if x.ndim == 3:
        return np.stack([np.clip(phase_randomize_patch(s, rng), -clip, clip) for s in x]).astype(np.float32)
    raise ValueError('patch must be 2D or (Z, P, P)')


def synth_contrast_null(src: np.ndarray, rng: np.random.Generator, size: int, kind: str) -> np.ndarray:
    """One contrast-null patch of ``size`` from a uniformly placed window of ``src`` (2D ``(H, W)`` or ``(Z, H, W)``;
    the caller passes only the permitted region). ``kind`` in ``{'phase', 'block16'}``."""
    x = np.asarray(src, dtype=np.float32)
    h, w = x.shape[-2:]
    if h < size or w < size:
        raise ValueError(f'null source {h}x{w} smaller than the patch size {size}')
    r0, c0 = int(rng.integers(h - size + 1)), int(rng.integers(w - size + 1))
    p = x[..., r0:r0 + size, c0:c0 + size]
    if kind == 'phase':
        return phase_null_patch(p, rng)
    if kind == 'block16':
        return block_scramble_patch(p, rng, NULL_BLOCK_PX)
    raise ValueError(f'unknown contrast-null kind {kind!r}')


# ================================================================================================ shuffled Z ==
def permute_z_order(vol: np.ndarray, seed: int = SHUFFLE_SEED, n_fixed_tail: int = 1) -> tuple[np.ndarray, list[int]]:
    """Shuffled-Z negative control: ``(vol[perm], perm)`` with the last ``n_fixed_tail`` slices (``0031``) kept in
    place and the others (``0025..0030``) permuted by a seeded **derangement** (no slice keeps its index, so the
    permutation is never the identity). ``new[i] = old[perm[i]]``."""
    v = np.asarray(vol)
    z = int(v.shape[0])
    n = z - int(n_fixed_tail)
    if n < 2:
        raise ValueError('need at least 2 permutable slices')
    rng = np.random.default_rng(seed)
    for _ in range(10000):
        p = rng.permutation(n)
        if np.all(p != np.arange(n)):
            break
    else:                                                      # pragma: no cover - probability ~0
        raise RuntimeError('no derangement found')
    perm = [int(i) for i in p] + list(range(n, z))
    if perm[:n] == list(range(n)):
        raise RuntimeError('identity permutation')
    return v[perm], perm


# ================================================================================================ continuity ==
def skeleton_sites(mask: np.ndarray, max_sites: int = 20000) -> np.ndarray:
    """Centre-line pixels ``(N, 2)`` (row, col) of a binary mask, deterministically subsampled to ``<= max_sites``."""
    from skimage.morphology import skeletonize
    m = np.asarray(mask, bool)
    if not m.any():
        return np.zeros((0, 2), int)
    pts = np.argwhere(skeletonize(m))
    if len(pts) > max_sites:
        pts = pts[::int(math.ceil(len(pts) / max_sites))]
    return pts.astype(int)


def site_normals(mask: np.ndarray, sites: np.ndarray, sigma_px: float = 2.0) -> np.ndarray:
    """Unit in-plane normals ``(N, 2)`` (row, col) at ``sites``: dominant eigenvector of the structure tensor of the
    Gaussian-smoothed mask (gradients point across the band)."""
    if len(sites) == 0:
        return np.zeros((0, 2), float)
    m = ndi.gaussian_filter(np.asarray(mask, np.float32), sigma_px)
    gr, gc = np.gradient(m)
    jrr = ndi.gaussian_filter(gr * gr, 2.0 * sigma_px)
    jcc = ndi.gaussian_filter(gc * gc, 2.0 * sigma_px)
    jrc = ndi.gaussian_filter(gr * gc, 2.0 * sigma_px)
    r, c = sites[:, 0], sites[:, 1]
    alpha = 0.5 * np.arctan2(2.0 * jrc[r, c], jrr[r, c] - jcc[r, c])
    return np.stack([np.cos(alpha), np.sin(alpha)], 1)


def distance_maps_px(masks: np.ndarray) -> list[np.ndarray]:
    """Per-slice Euclidean distance (px) to the nearest mask pixel (``inf``-like 1e9 for an empty slice)."""
    out = []
    for m in np.asarray(masks, bool):
        out.append(ndi.distance_transform_edt(~m).astype(np.float32) if m.any()
                   else np.full(m.shape, 1e9, np.float32))
    return out


def _lookup(d: np.ndarray, pts: np.ndarray) -> np.ndarray:
    rc = np.clip(np.rint(pts).astype(int), 0, np.array(d.shape) - 1)
    return d[rc[:, 0], rc[:, 1]]


def z_runs(dists_in_order: Sequence[np.ndarray], pts: np.ndarray, tol_px: float) -> np.ndarray:
    """Consecutive slices (counted away from the reference) whose mask lies within ``tol_px`` of each point."""
    run = np.zeros(len(pts), int)
    alive = np.ones(len(pts), bool)
    for d in dists_in_order:
        keep = alive & (_lookup(d, pts) <= tol_px)
        run[keep] += 1
        alive = keep
    return run


def _share_ge(run: np.ndarray, n_other: int) -> dict[str, Any]:
    return {str(k): (_r(float((run >= k).mean())) if len(run) else None) for k in range(1, n_other + 1)}


def z_persistence_summary(masks: np.ndarray, px_nm: float = PX_NM, ref_index: int | None = None,
                          tol_nm: float = Z_MATCH_NM, null_shifts_nm: Sequence[float] = NULL_SHIFTS_NM,
                          null_clear_nm: float = NULL_CLEAR_NM, max_sites: int = 20000,
                          dists: Sequence[np.ndarray] | None = None) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Z-persistence of the reference-slice centre line through the (aligned) stack, against shifted nulls.

    Sites = skeleton of ``masks[ref]`` (``ref`` = last slice, ``0031``). A site's run = consecutive slices
    ``ref - 1, ref - 2, ...`` whose mask lies within ``tol_nm`` (50 nm). ``persist_ge3_slices`` = share of sites seen
    on ``>= 3`` slices (the reference + ``>= 2`` more). Shifted nulls: every site moved by ``+-450 / 600 / 750 nm``
    along its in-plane normal, kept only inside the frame and ``> 210 nm`` from the reference mask; the same run rule
    is applied. Returns ``(summary, arrays)`` with ``arrays = {'sites', 'normals', 'runs'}``."""
    m = np.asarray(masks, bool)
    z = m.shape[0]
    ref = z - 1 if ref_index is None else int(ref_index)
    order = [k for k in range(ref - 1, -1, -1)]
    d_all = list(dists) if dists is not None else distance_maps_px(m)
    d_order = [d_all[k] for k in order]
    sites = skeleton_sites(m[ref], max_sites)
    normals = site_normals(m[ref], sites)
    tol_px = float(tol_nm) / float(px_nm)
    runs = z_runs(d_order, sites, tol_px)
    null_runs, n_null_by = [], {}
    h, w = m.shape[1:]
    for dnm in null_shifts_nm:
        for sgn in (1.0, -1.0):
            q = sites + sgn * float(dnm) / float(px_nm) * normals
            ok = (q[:, 0] >= 0) & (q[:, 0] <= h - 1) & (q[:, 1] >= 0) & (q[:, 1] <= w - 1)
            q = q[ok]
            if len(q):
                q = q[_lookup(d_all[ref], q) * px_nm > null_clear_nm]
            nr = z_runs(d_order, q, tol_px) if len(q) else np.zeros(0, int)
            n_null_by[f'{"+" if sgn > 0 else "-"}{int(dnm)}nm'] = int(len(nr))
            null_runs.append(nr)
    nr = np.concatenate(null_runs) if null_runs else np.zeros(0, int)
    n_other = len(order)
    hist = {str(k): int((runs == k).sum()) for k in range(0, n_other + 1)}
    summ = {'ref_slice_index': ref, 'order': order, 'tol_nm': float(tol_nm), 'n_sites': int(len(runs)),
            'share_run_ge': _share_ge(runs, n_other), 'run_histogram_other_slices': hist,
            'persist_ge3_slices': _r(float((runs >= 2).mean())) if len(runs) else None,
            'mean_run_length_slices': _r(float((runs + 1).mean())) if len(runs) else None,
            'shifted_null': {'shifts_nm': [float(v) for v in null_shifts_nm], 'clear_of_ref_mask_nm': null_clear_nm,
                             'n_null_sites': int(len(nr)), 'n_null_sites_by_shift': n_null_by,
                             'share_run_ge': _share_ge(nr, n_other),
                             'persist_ge3_slices': _r(float((nr >= 2).mean())) if len(nr) else None,
                             'mean_run_length_slices': _r(float((nr + 1).mean())) if len(nr) else None}}
    p, q = summ['persist_ge3_slices'], summ['shifted_null']['persist_ge3_slices']
    summ['persist_ge3_minus_null'] = _r(p - q) if p is not None and q is not None else None
    return summ, {'sites': sites, 'normals': normals, 'runs': runs}


def inter_slice_iou(masks: np.ndarray) -> dict[str, Any]:
    m = np.asarray(masks, bool)
    vals = []
    for a, b in zip(m[:-1], m[1:]):
        u = int((a | b).sum())
        vals.append(float((a & b).sum()) / u if u else None)
    ok = [v for v in vals if v is not None]
    return {'pairs': [_r(v) for v in vals], 'mean': _r(float(np.mean(ok))) if ok else None}


def inter_slice_cl_f1(masks: np.ndarray, px_nm: float = PX_NM, tol_nm: float = Z_MATCH_NM,
                      dists: Sequence[np.ndarray] | None = None, max_sites: int = 200000) -> dict[str, Any]:
    """Tolerant centre-line agreement of adjacent slices: ``F1`` of (share of slice-``z`` skeleton within ``tol_nm``
    of slice ``z + 1``'s mask, and vice versa)."""
    m = np.asarray(masks, bool)
    d = list(dists) if dists is not None else distance_maps_px(m)
    sk = [skeleton_sites(s, max_sites) for s in m]
    tol = float(tol_nm) / float(px_nm)
    vals = []
    for z in range(len(m) - 1):
        if not len(sk[z]) or not len(sk[z + 1]):
            vals.append(None)
            continue
        a = float((_lookup(d[z + 1], sk[z]) <= tol).mean())
        b = float((_lookup(d[z], sk[z + 1]) <= tol).mean())
        vals.append(2 * a * b / (a + b) if a + b > 0 else 0.0)
    ok = [v for v in vals if v is not None]
    return {'pairs': [_r(v) for v in vals], 'mean': _r(float(np.mean(ok))) if ok else None, 'tol_nm': float(tol_nm)}


def continuity_panel(masks: np.ndarray, px_nm: float = PX_NM) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """``inter_slice_iou`` + tolerant centre-line agreement + Z-persistence vs shifted nulls (one set of EDTs)."""
    m = np.asarray(masks, bool)
    d = distance_maps_px(m)
    zp, arrays = z_persistence_summary(m, px_nm, dists=d)
    return {'inter_slice_iou': inter_slice_iou(m), 'inter_slice_cl_f1_50nm': inter_slice_cl_f1(m, px_nm, dists=d),
            'z_persistence': zp, 'mean_run_length_slices': zp['mean_run_length_slices'],
            'pred_fg_frac_per_slice': [_r(float(s.mean()), 6) for s in m]}, arrays


def shuffled_z_drop(natural: Mapping[str, Any], shuffled: Mapping[str, Any]) -> dict[str, Any]:
    """Natural minus shuffled continuity (positive = continuity drops under the shuffled-Z control)."""
    def g(p, k):
        v = p
        for kk in k:
            v = v.get(kk) if isinstance(v, Mapping) else None
        return v
    keys = {'inter_slice_iou': ('inter_slice_iou', 'mean'), 'inter_slice_cl_f1_50nm': ('inter_slice_cl_f1_50nm', 'mean'),
            'persist_ge3_slices': ('z_persistence', 'persist_ge3_slices'),
            'mean_run_length_slices': ('mean_run_length_slices',)}
    out: dict[str, Any] = {}
    for name, path in keys.items():
        a, b = g(natural, path), g(shuffled, path)
        out[name] = {'natural': a, 'shuffled': b, 'drop': _r(a - b) if a is not None and b is not None else None}
    drops = [v['drop'] for v in out.values()]
    out['continuity_drops_cleanly'] = bool(drops and all(d is not None and d > 0 for d in drops))
    return out


# ================================================================================================ Z-pitch width ==
def robust_stats(x: Sequence[float]) -> dict[str, Any]:
    v = np.asarray([float(t) for t in x if t is not None and math.isfinite(float(t))], float)
    if not len(v):
        return {'median_nm': None, 'iqr_nm': None, 'mad_nm': None, 'n_sites': 0}
    med = float(np.median(v))
    q25, q75 = np.percentile(v, (25, 75))
    return {'median_nm': _r(med, 3), 'iqr_nm': _r(float(q75 - q25), 3),
            'mad_nm': _r(float(np.median(np.abs(v - med))), 3), 'n_sites': int(len(v))}


def dark_band_fwhm_nm(img_norm: np.ndarray, sites: np.ndarray, normals: np.ndarray, px_nm: float = PX_NM,
                      half_window_nm: float = 150.0, centre_search_nm: float = 35.0, baseline_nm: float = 100.0,
                      min_depth: float = 0.5, smooth_px: float = 1.0) -> np.ndarray:
    """In-plane apparent width (nm) of the dark band at each site: FWHM of the intensity dip along the in-plane normal
    of the (normalised, Gaussian-smoothed) image. ``nan`` where the dip is shallower than ``min_depth`` (MAD units) or
    the half level is not reached inside the window."""
    n = len(sites)
    if n == 0:
        return np.zeros(0, float)
    im = ndi.gaussian_filter(np.asarray(img_norm, np.float32), smooth_px) if smooth_px > 0 else np.asarray(img_norm)
    step = 0.5
    t = np.arange(-half_window_nm / px_nm, half_window_nm / px_nm + 1e-9, step)
    rr = sites[:, 0:1] + t[None] * normals[:, 0:1]
    cc = sites[:, 1:2] + t[None] * normals[:, 1:2]
    prof = ndi.map_coordinates(im, [rr.ravel(), cc.ravel()], order=1, mode='nearest').reshape(n, len(t))
    t_nm = t * px_nm
    far = np.abs(t_nm) >= baseline_nm
    base = np.median(prof[:, far], axis=1) if far.any() else np.full(n, np.nan)
    search = np.abs(t_nm) <= centre_search_nm
    pm = np.where(search[None], prof, np.inf)
    imin = np.argmin(pm, axis=1)
    vmin = prof[np.arange(n), imin]
    depth = base - vmin
    half = vmin + 0.5 * depth
    k = np.arange(len(t))[None]
    above = prof >= half[:, None]
    left = np.where(above & (k < imin[:, None]), k, -1).max(1)
    right = np.where(above & (k > imin[:, None]), k, len(t)).min(1)
    ok = (depth >= min_depth) & (left >= 0) & (right < len(t))
    out = np.full(n, np.nan)
    idx = np.flatnonzero(ok)
    if len(idx):
        li, ri = left[idx], right[idx]
        # linear interpolation of the two half-level crossings
        pl0, pl1 = prof[idx, li], prof[idx, li + 1]
        xl = li + (pl0 - half[idx]) / np.where(np.abs(pl0 - pl1) > 1e-9, pl0 - pl1, 1.0)
        pr0, pr1 = prof[idx, ri - 1], prof[idx, ri]
        xr = (ri - 1) + (half[idx] - pr0) / np.where(np.abs(pr1 - pr0) > 1e-9, pr1 - pr0, 1.0)
        out[idx] = (xr - xl) * step * px_nm
    return out


def track_offsets_nm(masks: np.ndarray, sites: np.ndarray, normals: np.ndarray, slices: Sequence[int],
                     px_nm: float = PX_NM, tol_nm: float = Z_MATCH_NM) -> np.ndarray:
    """``(N, len(slices))`` signed lateral position (nm, along the reference normal) of each slice's mask near each
    site (``nan`` if none): mean-shift centre of the mask samples in a ``+-tol_nm`` window along the normal, started
    at the site and re-centred 4 times (so a band drifting towards the window edge is not truncated)."""
    m = np.asarray(masks, bool)
    t_rel = np.arange(-tol_nm / px_nm, tol_nm / px_nm + 1e-9, 0.5)
    n = len(sites)
    out = np.full((n, len(slices)), np.nan)
    if n == 0:
        return out
    for j, z in enumerate(slices):
        mz = m[z].astype(np.float32)
        ctr = np.zeros(n)
        found = np.zeros(n, bool)
        for it in range(5):
            t = ctr[:, None] + t_rel[None]
            rr = sites[:, 0:1] + t * normals[:, 0:1]
            cc = sites[:, 1:2] + t * normals[:, 1:2]
            s = ndi.map_coordinates(mz, [rr.ravel(), cc.ravel()], order=0, mode='constant',
                                    cval=0.0).reshape(n, len(t_rel)) > 0.5
            cnt = s.sum(1)
            if it == 0:
                found = cnt > 0
            ctr = np.where(cnt > 0, (s * t).sum(1) / np.maximum(cnt, 1), ctr)
        out[:, j] = np.where(found, ctr * px_nm, np.nan)
    return out


def paired_zpitch_thickness(img_ref_norm: np.ndarray, masks: np.ndarray, sites: np.ndarray, normals: np.ndarray,
                            runs: np.ndarray, px_nm: float = PX_NM, ref_index: int | None = None,
                            min_run: int = 2, z_pitches_nm: Sequence[float] = Z_PITCHES_NM) -> dict[str, Any]:
    """Apparent 3D-normal width at persisting sites, emitted for BOTH Z pitches (50 nm and 70 nm).

    At every site whose run is ``>= min_run`` (seen on ``>= 3`` slices), the in-plane width ``w_xy`` is the dark-band
    FWHM on the reference slice and the lateral drift ``s`` (nm per slice, along the in-plane normal) is the
    least-squares slope of the mask position over the persisting slices. For each pitch ``dz`` the local 3D surface
    tangent across slices is ``(s * n_r, s * n_c, dz)`` and the sheet tilts out of the section plane by
    ``phi = atan(|s| / dz)``; the width normal to the surface is ``w_xy * cos(phi) = w_xy / sqrt(1 + (s / dz)^2)``
    (the section through a tilted sheet is ``1 / cos(phi)`` wider). Both ``'50_nm'`` and ``'70_nm'`` keys are always
    present (``n_sites = 0`` and ``None`` statistics when nothing persists)."""
    m = np.asarray(masks, bool)
    ref = m.shape[0] - 1 if ref_index is None else int(ref_index)
    runs = np.asarray(runs)
    sel = np.flatnonzero(runs >= min_run)
    w_xy = dark_band_fwhm_nm(img_ref_norm, sites[sel], normals[sel], px_nm) if len(sel) else np.zeros(0)
    slopes = np.full(len(sel), np.nan)
    if len(sel):
        order = [ref] + [k for k in range(ref - 1, -1, -1)]
        off = track_offsets_nm(m, sites[sel], normals[sel], order, px_nm)
        rsel = runs[sel]
        kk = np.arange(len(order), dtype=float)
        for i in range(len(sel)):
            n_use = int(rsel[i]) + 1
            y, x = off[i, :n_use], kk[:n_use]
            ok = np.isfinite(y)
            if ok.sum() >= 3:
                xm, ym = x[ok].mean(), y[ok].mean()
                den = float(((x[ok] - xm) ** 2).sum())
                slopes[i] = float(((x[ok] - xm) * (y[ok] - ym)).sum() / den) if den > 0 else np.nan
    good = np.isfinite(w_xy) & np.isfinite(slopes)
    pair: dict[str, Any] = {}
    for dz in z_pitches_nm:
        key = f'{int(round(dz))}_nm'
        tan_phi = np.abs(slopes[good]) / float(dz)
        w3 = w_xy[good] / np.sqrt(1.0 + tan_phi ** 2)
        pair[key] = {'z_pitch_nm': float(dz), **robust_stats(w3),
                     'median_tilt_deg': _r(float(np.degrees(np.median(np.arctan(tan_phi)))), 2)
                     if len(tan_phi) else None}
    out = {'z_pitch_pair_nm': pair, 'in_plane_apparent_width_nm': robust_stats(w_xy[good]),
           'lateral_drift_nm_per_slice_abs': robust_stats(np.abs(slopes[good])),
           'n_persisting_sites': int(len(sel)), 'n_sites_valid': int(good.sum()), 'min_slices': int(min_run) + 1,
           'width_source': 'dark-band FWHM along the in-plane normal of the normalised reference slice (0031)',
           'tangent': '(s * n_r, s * n_c, z_pitch_nm) per slice step; width = w_xy / sqrt(1 + (s / z_pitch_nm)^2)',
           'mad_definition': 'unscaled median absolute deviation', 'disclosure': DEC39_DISCLOSURE}
    validate_zpitch_pair(out)
    return out


def validate_zpitch_pair(obj: Any, _path: str = '') -> int:
    """Raise ``ValueError`` unless every 3D thickness record carries BOTH pitches. Returns the number of validated
    pairs. A record is any mapping holding ``z_pitch_pair_nm``, any ``thickness_3d*`` entry (which must hold one), or
    any mapping holding a ``'50_nm'`` / ``'70_nm'`` key (it must hold both, with ``z_pitch_nm`` 50.0 / 70.0)."""
    n = 0
    if isinstance(obj, Mapping):
        present = [k for k in ZPITCH_KEYS if k in obj]
        if present:
            if len(present) != len(ZPITCH_KEYS):
                raise ValueError(f'{_path or "<root>"}: single-pitch thickness record (has {present}, needs both '
                                 f'{list(ZPITCH_KEYS)})')
            for k, dz in zip(ZPITCH_KEYS, Z_PITCHES_NM):
                e = obj[k]
                if not isinstance(e, Mapping) or any(f not in e for f in ZPITCH_ENTRY_KEYS):
                    raise ValueError(f'{_path}.{k}: entry must hold {list(ZPITCH_ENTRY_KEYS)}')
                if float(e['z_pitch_nm']) != dz:
                    raise ValueError(f'{_path}.{k}: z_pitch_nm {e["z_pitch_nm"]} != {dz}')
            n += 1
        for k, v in obj.items():
            p = f'{_path}.{k}' if _path else str(k)
            if (k == 'z_pitch_pair_nm' or str(k).startswith('thickness_3d')) and not isinstance(v, Mapping):
                raise ValueError(f'{p}: thickness record must be a mapping')
            if str(k).startswith('thickness_3d') and 'z_pitch_pair_nm' not in v:
                raise ValueError(f'{p}: 3D thickness record lacks z_pitch_pair_nm')
            if k == 'z_pitch_pair_nm' and not all(z in v for z in ZPITCH_KEYS):
                raise ValueError(f'{p}: z_pitch_pair_nm lacks one of {list(ZPITCH_KEYS)}')
            n += validate_zpitch_pair(v, p)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            n += validate_zpitch_pair(v, f'{_path}[{i}]')
    return n


# ================================================================================================ guard / labels ==
def two_sided_guard(m: Mapping[str, Any]) -> dict[str, Any]:
    auc_v, fg, rec = m.get('window_roc_auc_all'), m.get('pred_fg_frac'), m.get('centerline_recall_50nm')
    checks = {'auc_all_gt_0p52': auc_v is not None and float(auc_v) > GUARD_RULE['auc_all_gt'],
              'fg_in_0p005_0p15': fg is not None and GUARD_RULE['fg_min'] <= float(fg) <= GUARD_RULE['fg_max'],
              'recall_50nm_ge_0p20': rec is not None and float(rec) >= GUARD_RULE['recall_50nm_min']}
    return {'pass': bool(all(checks.values())), **checks, 'window_roc_auc_all': auc_v, 'pred_fg_frac': fg,
            'centerline_recall_50nm': rec}


def _walk_text(obj: Any, path: str = ''):
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            p = f'{path}.{k}' if path else str(k)
            yield p, str(k)
            yield from _walk_text(v, p)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from _walk_text(v, f'{path}[{i}]')
    elif isinstance(obj, str):
        yield path, obj


def find_forbidden_terms(obj: Any, terms: Sequence[str]) -> list[str]:
    """``path: term`` for every key or string value containing a forbidden term (case-insensitive)."""
    bad = []
    for p, s in _walk_text(obj):
        low = s.lower()
        bad += [f'{p}: {t!r}' for t in terms if t.lower() in low]
    return bad


def check_text_terms(text: str) -> list[str]:
    low = text.lower()
    return [t for t in (*FORBIDDEN_PART_A_TERMS, *FORBIDDEN_PART_B_TERMS) if t.lower() in low]


def validate_summary_m3(s: Mapping[str, Any]) -> dict[str, Any]:
    """Raise ``ValueError`` listing every RD-05 contract violation of a ``summary_m3.json``; return a check record."""
    errs: list[str] = []
    a, b = s.get('part_a'), s.get('part_b')
    if not isinstance(a, Mapping) or not isinstance(b, Mapping):
        raise ValueError('summary lacks part_a / part_b')
    errs += [f'Part A wording {x}' for x in find_forbidden_terms(s, FORBIDDEN_PART_A_TERMS)]
    errs += [f'Part B wording {x}' for x in find_forbidden_terms(s, FORBIDDEN_PART_B_TERMS)]
    if a.get('label') != PART_A_LABEL:
        errs.append(f'part_a.label {a.get("label")!r} != {PART_A_LABEL!r}')
    if b.get('label') != PART_B_LABEL:
        errs.append(f'part_b.label {b.get("label")!r} != {PART_B_LABEL!r}')
    g = a.get('guard_band_nm')
    if g is None or float(g) != GUARD_BAND_NM or float(g) < GUARD_MIN_NM:
        errs.append(f'guard_band_nm {g} != {GUARD_BAND_NM}')
    for k, v in (('train_cols', TRAIN_COLS), ('val_cols', VAL_COLS), ('guard_cols', GUARD_COLS)):
        if list(a.get(k) or []) != list(v):
            errs.append(f'part_a.{k} {a.get(k)} != {list(v)}')
    arms_a = a.get('arms') or {}
    for arm in REQUIRED_PART_A_ARMS:
        rec = arms_a.get(arm)
        if not isinstance(rec, Mapping):
            errs.append(f'Part A arm {arm} missing')
            continue
        gd = (rec.get('fixed_p05') or {}).get('two_sided_guard')
        if not isinstance(gd, Mapping) or 'pass' not in gd:
            errs.append(f'Part A arm {arm}: fixed_p05 two_sided_guard missing')
        else:
            errs += [f'Part A arm {arm}: guard check {key} missing'
                     for key in ('fg_in_0p005_0p15', 'recall_50nm_ge_0p20', 'auc_all_gt_0p52') if key not in gd]
        if 'train_half_cal' not in rec:
            errs.append(f'Part A arm {arm}: train_half_cal record missing')
    arms_b = b.get('arms') or {}
    for arm in REQUIRED_PART_B_ARMS:
        rec = arms_b.get(arm)
        if not isinstance(rec, Mapping):
            errs.append(f'Part B arm {arm} missing')
            continue
        th = rec.get('thickness_3d')
        pair = th.get('z_pitch_pair_nm') if isinstance(th, Mapping) else None
        if not isinstance(pair, Mapping) or any(k not in pair for k in ZPITCH_KEYS):
            errs.append(f'Part B arm {arm}: thickness_3d.z_pitch_pair_nm missing (both {list(ZPITCH_KEYS)} required)')
    if dict(b.get('B5_SAM2') or {}).get('status') != 'SKIPPED_OPTIONAL':
        errs.append('B5_SAM2 must be recorded as SKIPPED_OPTIONAL')
    sz = b.get('shuffled_z') or {}
    perm = list(sz.get('perm') or [])
    n = len(SBF_FRAMES)
    if len(perm) != n or perm[-1] != n - 1 or sorted(perm) != list(range(n)) \
            or not all(perm[i] != i for i in range(n - 1)):
        errs.append(f'shuffled_z perm {perm} is not a full derangement of the {n - 1} slices 0025..0030 with 0031 '
                    f'fixed at index {n - 1}')
    errs += [f'shuffled_z arm {arm} missing' for arm in SHUFFLED_Z_ARMS
             if not isinstance((sz.get('arms') or {}).get(arm), Mapping)]
    try:
        n_pairs = validate_zpitch_pair(b)
        if n_pairs == 0:
            errs.append('Part B holds no z_pitch_pair_nm thickness record')
    except ValueError as e:
        n_pairs = 0
        errs.append(str(e))
    iso = s.get('modality_isolation') or {}
    for k in ('tem_frames_read', 'reviewed_tem_frames_read', 'rd_m2_pool_frames_read', 'fold_locked_frames_read',
              'reserved_frames_read'):
        if k not in iso or list(iso[k]):
            errs.append(f'modality_isolation.{k} must be present and empty (got {iso.get(k)})')
    if not set(iso.get('frames_read', [])) <= set(SBF_FRAMES):
        errs.append('modality_isolation.frames_read holds a non-SBF-SEM frame')
    if errs:
        raise ValueError('summary_m3 contract violations:\n  ' + '\n  '.join(errs))
    return {'ok': True, 'n_zpitch_pairs': n_pairs}


# ================================================================================================ read ledger ==
def check_checkpoint_proof(proof: Mapping[str, Any] | None) -> None:
    """Raise ``ValueError`` unless ``proof`` explicitly proves a weights-only, schema-verified, exact state-dict
    checkpoint whose largest tensor dimension is ``<= 1024`` (R1 MUST_FIX #2)."""
    if not isinstance(proof, Mapping):
        raise ValueError('checkpoint read without a verification proof (weights_only / schema / state_dict)')
    for k in ('weights_only', 'schema_verified', 'state_dict_exact_match'):
        if proof.get(k) is not True:
            raise ValueError(f'checkpoint proof: {k} is {proof.get(k)!r}, must be True')
    try:
        md = int(proof.get('max_tensor_dim') or 999999)
    except (TypeError, ValueError):
        md = 999999
    if md > C2_CKPT_MAX_TENSOR_DIM:
        raise ValueError(f'checkpoint proof: max_tensor_dim {proof.get("max_tensor_dim")!r} > '
                         f'{C2_CKPT_MAX_TENSOR_DIM} (or missing)')


class SbfReadLedger:
    """Every frame-derived file opened by RD-M3 goes through ``read_png``: only the 7 SBF-SEM frame ids are permitted,
    the payload SHA-256 is verified before decoding when known, and ``report`` hard-fails on any TEM / prohibited
    frame. Checkpoints are listed separately and only with a verification proof (``check_checkpoint_proof``)."""

    def __init__(self, permitted: Iterable[str] = SBF_FRAMES, repo: Path | None = None) -> None:
        self.permitted = set(permitted)
        if not self.permitted <= set(SBF_FRAMES):
            raise ValueError(f'only SBF-SEM frames may be permitted, got {sorted(self.permitted - set(SBF_FRAMES))}')
        self.repo = repo
        self.opened: dict[str, list[str]] = {}
        self.verified: set[str] = set()
        self.checkpoints: list[dict[str, Any]] = []

    def _rel(self, path: Path) -> str:
        p = Path(path)
        if self.repo is not None:
            try:
                return p.resolve().relative_to(Path(self.repo).resolve()).as_posix()
            except ValueError:
                pass
        return p.name

    def read_png(self, fid: str, path: Path, expected_sha256: str | None = None) -> np.ndarray:
        from PIL import Image
        if fid not in self.permitted:
            raise PermissionError(f'RD-M3 modal isolation: refusing to read non-SBF-SEM frame {fid}')
        self.opened.setdefault(fid, []).append(self._rel(path))
        data = Path(path).read_bytes()
        if expected_sha256 is not None:
            got = hashlib.sha256(data).hexdigest()
            if got != expected_sha256:
                raise ValueError(f'{fid}: payload sha256 {got} != manifest {expected_sha256}')
            self.verified.add(fid)
        with Image.open(io.BytesIO(data)) as im:
            return np.asarray(im)

    def note_checkpoint(self, path: Path, meta: Mapping[str, Any] | None = None, *,
                        proof: Mapping[str, Any] | None = None) -> None:
        """Record a checkpoint read. ``contains_pixels = False`` is only ever derived from an explicit verification
        ``proof`` (``weights_only`` load, exact schema, exact state-dict key / shape match, every tensor dim
        ``<= 1024``); anything else raises ``ValueError``."""
        check_checkpoint_proof(proof)
        data = Path(path).read_bytes()
        m = {k: v for k, v in dict(meta or {}).items() if k not in ('contains_pixels', 'verification_proof')}
        self.checkpoints.append({'path': self._rel(path), 'sha256': hashlib.sha256(data).hexdigest(), **m,
                                 'contains_pixels': False, 'verification_proof': dict(proof)})

    def report(self, pools: Mapping[str, Iterable[str]]) -> dict[str, Any]:
        opened = set(self.opened)
        pools = {k: set(v) for k, v in pools.items()}
        for k in PROHIBITED_POOLS:
            pools.setdefault(k, set())
        rep = {'frames_read': sorted(opened), 'frames_payload_sha256_verified': sorted(self.verified),
               'tem_frames_read': sorted(opened & pools['tem']),
               'reviewed_tem_frames_read': sorted(opened & pools['reviewed_tem']),
               'rd_m2_pool_frames_read': sorted(opened & pools['rd_m2_pool']),
               'fold_locked_frames_read': sorted(opened & pools['fold_locked']),
               'reserved_frames_read': sorted(opened & pools['reserved']),
               'unpermitted_frames_read': sorted(opened - self.permitted),
               'n_tem_frames_read': len(opened & pools['tem']),
               'frame_read_ledger': {f: sorted(set(p)) for f, p in sorted(self.opened.items())},
               'checkpoints_read': list(self.checkpoints),
               'audit': 'observed read ledger: only the 7 SBF-SEM frames (0025..0031 grey PNGs), the 0031 brush '
                        'annotation and the 0031 bg_confirmation_manifest (empty) lumen mask may be opened; '
                        'checkpoints are admitted only with a verification proof (torch.load weights_only=True, '
                        'exact top-level schema, exact state-dict key / shape match, every tensor dim <= 1024)'}
        bad = {k: rep[k] for k in ('tem_frames_read', 'reviewed_tem_frames_read', 'rd_m2_pool_frames_read',
                                   'fold_locked_frames_read', 'reserved_frames_read', 'unpermitted_frames_read')
               if rep[k]}
        if bad:
            raise PermissionError(f'RD-M3 modal isolation violated: {bad}')
        return rep


# ================================================================================================ PNG export ==
def png_chunk_types(data: bytes) -> list[bytes]:
    if data[:8] != b'\x89PNG\r\n\x1a\n':
        raise ValueError('not a PNG')
    out, i = [], 8
    while i < len(data):
        n = int.from_bytes(data[i:i + 4], 'big')
        out.append(data[i + 4:i + 8])
        i += 12 + n
    return out


def write_png_stripped(path: Path, rgb: np.ndarray) -> dict[str, Any]:
    """8-bit RGB PNG with no metadata (no pnginfo / icc / exif / dpi): asserts ``img.info == {}`` on readback and the
    chunk set ``{IHDR, IDAT, IEND}``."""
    from PIL import Image
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f'expected HxWx3 RGB, got {arr.shape}')
    arr = np.ascontiguousarray(arr.astype(np.uint8))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode='RGB').save(path, format='PNG')
    with Image.open(path) as img:
        img.load()
        if img.info != {}:
            raise RuntimeError(f'{path.name}: PNG carries metadata {sorted(img.info)}')
        if img.mode != 'RGB' or img.size != (arr.shape[1], arr.shape[0]):
            raise RuntimeError(f'{path.name}: unexpected PNG {img.mode} {img.size}')
    data = path.read_bytes()
    chunks = set(png_chunk_types(data))
    if chunks != {b'IHDR', b'IDAT', b'IEND'}:
        raise RuntimeError(f'{path.name}: unexpected PNG chunks {sorted(chunks)}')
    return {'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data), 'height': int(arr.shape[0]),
            'width': int(arr.shape[1]), 'metadata_stripped': True}


def gray_u8(img: np.ndarray, lo_hi: tuple[float, float] | None = None) -> np.ndarray:
    x = np.asarray(img, np.float64)
    lo, hi = np.percentile(x, (0.5, 99.5)) if lo_hi is None else lo_hi
    g = np.clip((x - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)
    return np.repeat((g * 255.0 + 0.5).astype(np.uint8)[..., None], 3, axis=2)


def tint(rgb: np.ndarray, mask: np.ndarray, color: Sequence[int], alpha: float) -> np.ndarray:
    out = rgb.astype(np.float32)
    m = np.asarray(mask, bool)
    out[m] = (1.0 - alpha) * out[m] + alpha * np.asarray(color, np.float32)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def contour(mask: np.ndarray, width: int = 1) -> np.ndarray:
    m = np.asarray(mask, bool)
    edge = m & ~ndi.binary_erosion(m, iterations=1, border_value=0)
    return ndi.binary_dilation(edge, iterations=width - 1) if width > 1 and edge.any() else edge


def upscale(a: np.ndarray, k: int) -> np.ndarray:
    return np.repeat(np.repeat(a, k, axis=0), k, axis=1) if k > 1 else a


def stretch_z(zw: np.ndarray, pitch_nm: float, px_nm: float = PX_NM, k: int = 1) -> np.ndarray:
    """``(Z, W, ...)`` reslice -> isotropic display rows: each slice spans ``pitch_nm / px_nm * k`` rows, each column
    ``k`` pixels (nearest)."""
    a = np.asarray(zw)
    z = a.shape[0]
    rows = int(round(z * pitch_nm / px_nm * k))
    idx = np.minimum((np.arange(rows) * px_nm / (pitch_nm * k)).astype(int), z - 1)
    out = a[idx]
    return np.repeat(out, k, axis=1) if k > 1 else out


def _font(size: int = 14):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                                         # pragma: no cover - old Pillow
        return ImageFont.load_default()


def draw_scale_bar(rgb: np.ndarray, nm_per_px: float, bar_nm: float, label: str | None = None,
                   vertical: bool = False, margin: int = 10, thickness: int = 5, corner: str = 'br') -> np.ndarray:
    """Draw a white bar with a black outline (horizontal: ``bar_nm`` along x; vertical: along y) and an optional
    short label; returns a new RGB array."""
    from PIL import Image, ImageDraw
    im = Image.fromarray(np.ascontiguousarray(np.asarray(rgb, np.uint8)), mode='RGB')
    d = ImageDraw.Draw(im)
    w, h = im.size
    length = max(2, int(round(bar_nm / nm_per_px)))
    if vertical:
        length = min(length, h - 2 * margin)
        x0 = margin if corner.endswith('l') else w - margin - thickness
        y1 = h - margin
        box = [x0, y1 - length, x0 + thickness, y1]
    else:
        length = min(length, w - 2 * margin)
        x1 = w - margin if corner.endswith('r') else margin + length
        y1 = h - margin
        box = [x1 - length, y1 - thickness, x1, y1]
    d.rectangle([box[0] - 2, box[1] - 2, box[2] + 2, box[3] + 2], fill=(0, 0, 0))
    d.rectangle(box, fill=(255, 255, 255))
    if label:
        f = _font(14)
        tb = d.textbbox((0, 0), label, font=f)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        if vertical:
            tx = box[2] + 6 if corner.endswith('l') else box[0] - tw - 6
            ty = max(0, box[1])
        else:
            tx = max(0, min(w - tw - 1, (box[0] + box[2]) // 2 - tw // 2))
            ty = max(0, box[1] - th - 8)
        # textbbox offsets: place the glyph box (not the text origin) at (tx, ty)
        d.text((tx - tb[0], ty - tb[1]), label, fill=(255, 255, 255), font=f, stroke_width=2,
               stroke_fill=(0, 0, 0))
    return np.asarray(im).copy()


def draw_label(rgb: np.ndarray, text: str, xy: tuple[int, int] = (6, 4), size: int = 14) -> np.ndarray:
    from PIL import Image, ImageDraw
    im = Image.fromarray(np.ascontiguousarray(np.asarray(rgb, np.uint8)), mode='RGB')
    ImageDraw.Draw(im).text(xy, text, fill=(255, 255, 255), font=_font(size), stroke_width=2, stroke_fill=(0, 0, 0))
    return np.asarray(im).copy()


# ================================================================================================ JSON ==
def json_safe(obj: Any) -> Any:
    """NaN / inf -> ``None``; NumPy scalars / arrays -> Python; tuples -> lists; Paths -> POSIX str."""
    if isinstance(obj, Mapping):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [json_safe(v) for v in obj.tolist()]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, Path):
        return obj.as_posix()
    return obj


# ================================================================================================ L8 / 3D model ==
def l8_beta(step: int, steps: int, beta_max: float = 0.3, warm_frac: float = 0.4) -> float:
    """``beta(step) = beta_max * min(1, step / (warm_frac * steps))`` (linear warmup of the inter-slice continuity)."""
    if steps <= 0:
        return float(beta_max)
    return float(beta_max) * min(1.0, float(step) / max(warm_frac * steps, 1e-9))


def l8_continuity_loss(prob):
    """``mean((p[:, 1:] - p[:, :-1]) ** 2)`` over adjacent aligned Z slices; ``prob`` is ``(B, Z, H, W)``."""
    if prob.dim() != 4 or prob.shape[1] < 2:
        raise ValueError('prob must be (B, Z, H, W) with Z >= 2')
    return (prob[:, 1:] - prob[:, :-1]).pow(2).mean()


def hann2d(tile: int, floor: float = 1e-3) -> np.ndarray:
    w = np.hanning(tile + 2)[1:-1]
    return (np.outer(w, w) + floor).astype(np.float32)


def tile_starts(n: int, tile: int, stride: int) -> list[int]:
    if n <= tile:
        return [0]
    out = list(range(0, n - tile + 1, stride))
    if out[-1] != n - tile:
        out.append(n - tile)
    return out


def _load_torch_symbols() -> dict[str, Any]:
    """Import PyTorch once and build the optional 3D symbols. Without PyTorch only ``torch`` / ``nn`` / ``F`` are bound
    (to None); ``_gn`` / ``ResBlock3D`` / ``MiniResUNet3D`` / ``predict_volume_logits`` then stay undefined, so
    accessing them raises AttributeError (the behaviour of the former ``if torch is not None:`` block)."""
    if _TORCH_SYMBOLS:
        return _TORCH_SYMBOLS
    try:                                # optional: the project venv has no Torch
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError:                 # pragma: no cover - exercised in the Torch-free venv
        syms: dict[str, Any] = {'torch': None, 'nn': None, 'F': None}
        _TORCH_SYMBOLS.update(syms)
        globals().update(syms)
        return _TORCH_SYMBOLS

    def _gn(c: int):
        for g in (8, 4, 2, 1):
            if c % g == 0:
                return nn.GroupNorm(g, c)
        return nn.GroupNorm(1, c)                             # pragma: no cover

    class ResBlock3D(nn.Module):
        """Anisotropic, Z-preserving residual block: two ``(kz, 3, 3)`` convs (``Z`` padded, never strided) +
        GroupNorm + SiLU, ``1x1x1`` skip."""

        def __init__(self, cin: int, cout: int, z_kernel: int = 3) -> None:
            super().__init__()
            pad = (z_kernel // 2, 1, 1)
            self.conv1 = nn.Conv3d(cin, cout, (z_kernel, 3, 3), padding=pad, bias=False)
            self.gn1 = _gn(cout)
            self.conv2 = nn.Conv3d(cout, cout, (z_kernel, 3, 3), padding=pad, bias=False)
            self.gn2 = _gn(cout)
            self.skip = nn.Identity() if cin == cout else nn.Conv3d(cin, cout, 1, bias=False)
            self.act = nn.SiLU()

        def forward(self, x):
            y = self.act(self.gn1(self.conv1(x)))
            y = self.gn2(self.conv2(y))
            return self.act(y + self.skip(x))

    class MiniResUNet3D(nn.Module):
        """Original MIT 3D residual U-Net for sparse-Z stacks: ``MaxPool3d((1, 2, 2))`` (Z never pooled), trilinear
        up-sampling to the skip size, ``1x1x1`` fusion. Input ``(B, 1, Z, H, W)`` or ``(B, Z, H, W)``; output float32
        per-slice logits ``(B, Z, H, W)``."""

        def __init__(self, in_channels: int = 1, base_channels: int = 16, depth: int = 3, z_kernel: int = 3) -> None:
            super().__init__()
            ch = [base_channels * 2 ** i for i in range(depth + 1)]
            self.depth = depth
            self.enc = nn.ModuleList([ResBlock3D(in_channels if i == 0 else ch[i - 1], ch[i], z_kernel)
                                      for i in range(depth)])
            self.pool = nn.MaxPool3d((1, 2, 2))
            self.bottleneck = ResBlock3D(ch[depth - 1], ch[depth], z_kernel)
            self.fuse = nn.ModuleList([nn.Conv3d(ch[i + 1] + ch[i], ch[i], 1, bias=False)
                                       for i in reversed(range(depth))])
            self.dec = nn.ModuleList([ResBlock3D(ch[i], ch[i], z_kernel) for i in reversed(range(depth))])
            self.head = nn.Conv3d(ch[0], 1, 1)

        def forward(self, x):
            if x.dim() == 4:
                x = x[:, None]
            if x.dim() != 5:
                raise ValueError(f'expected (B, 1, Z, H, W) or (B, Z, H, W), got {tuple(x.shape)}')
            skips = []
            for i, blk in enumerate(self.enc):
                x = blk(x if i == 0 else self.pool(x))
                skips.append(x)
            x = self.bottleneck(self.pool(x))
            for fuse, blk, s in zip(self.fuse, self.dec, reversed(skips)):
                x = F.interpolate(x, size=s.shape[-3:], mode='trilinear', align_corners=False)
                x = blk(fuse(torch.cat([x, s], 1)))
            with torch.autocast(device_type=x.device.type, enabled=False):
                return self.head(x.float()).float()[:, 0]

    @torch.no_grad()
    def predict_volume_logits(model, vol: np.ndarray, device, tile: int = 256, stride: int = 128, batch: int = 4,
                              amp: bool = True, zflip_tta: bool = True) -> np.ndarray:
        """Hann-blended float32 per-slice logits ``(Z, H, W)`` of a ``(Z, H, W)`` volume on its native grid. With
        ``zflip_tta`` the logits are the mean of the forward and the Z-reversed forward (symmetric in Z)."""
        x = np.asarray(vol, dtype=np.float32)
        if x.ndim != 3:
            raise ValueError('vol must be (Z, H, W)')
        z, h0, w0 = x.shape
        ph, pw = max(0, tile - h0), max(0, tile - w0)
        if ph or pw:
            x = np.pad(x, ((0, 0), (0, ph), (0, pw)), mode='reflect')
        _, h, w = x.shape
        win = hann2d(tile)
        acc = np.zeros((z, h, w), np.float64)
        wsum = np.zeros((h, w), np.float64)
        coords = [(r, q) for r in tile_starts(h, tile, stride) for q in tile_starts(w, tile, stride)]
        was = model.training
        model.eval()
        dev = torch.device(device)
        for i in range(0, len(coords), batch):
            cc = coords[i:i + batch]
            xb = torch.from_numpy(np.stack([x[:, r:r + tile, q:q + tile] for r, q in cc])).to(dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == 'cuda'):
                out = model(xb).float()
                if zflip_tta:
                    out = 0.5 * (out + torch.flip(model(torch.flip(xb, dims=[1])).float(), dims=[1]))
            o = out.cpu().numpy()
            for j, (r, q) in enumerate(cc):
                acc[:, r:r + tile, q:q + tile] += o[j] * win
                wsum[r:r + tile, q:q + tile] += win
        if was:
            model.train()
        return (acc / wsum[None])[:, :h0, :w0].astype(np.float32)

    for obj in (_gn, ResBlock3D, MiniResUNet3D, predict_volume_logits):
        obj.__qualname__ = obj.__name__             # module-level names, so pickle / repr resolve through __getattr__
    syms = {'torch': torch, 'nn': nn, 'F': F, '_gn': _gn, 'ResBlock3D': ResBlock3D, 'MiniResUNet3D': MiniResUNet3D,
            'predict_volume_logits': predict_volume_logits}
    _TORCH_SYMBOLS.update(syms)
    globals().update(syms)
    return _TORCH_SYMBOLS


def __getattr__(name: str) -> Any:
    """PEP 562: build the optional PyTorch symbols on first access; importing this module never imports torch."""
    if name in _LAZY_TORCH_ATTRS:
        syms = _load_torch_symbols()
        if name in syms:
            return syms[name]
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
