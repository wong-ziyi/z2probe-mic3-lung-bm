#!/usr/bin/env python3
"""RD-M2b for Challenge 1.11: DEC-41a supervision & Apache-2.0 dinov2-base LoRA unblock (dev CV only), DEC-41b fixes.

Authorisation: ``LLM-Wiki/decisions.md`` DEC-41a (Wheel-Controller Option A + Addenda #1-#4, frozen 2026-12-16) with its
dated Plan section 3.2 exception, the unified ``pi_U`` rule and the dated RD-02 override for ``C3_dense0_ablation``;
DEC-41b (annotator ``"unknown"``-tissue rule, ``C1 -> C2 -> C3`` priority, Addendum #5 pre-GPU fixes #1-#6).
Briefs: ``runs/1_11_rd/briefs/rd_m2b_dec41a_author.md``, ``runs/1_11_rd/briefs/rd_m2b_dec41b_patch_and_run.md``.
Licensing: ``submission/LICENSING.md`` (``facebook/dinov2-base`` Apache-2.0 at the pinned revision; every other
neural component is original MIT code in ``mic_agent.bm_1_11``).

All numbers are **dev** (grouped 4-fold CV ``F0..F3`` over the 8 reviewed TEM frames of one specimen, ``Os80_IIb``;
``Os80_IIb_05`` is scored separately as detection stress only and never enters any selection). Only the 9 reviewed
TEM frames are opened (read ledger + opened-PNG verification); no reserved, unlabelled, fold-locked or SBF-SEM frame.

Order (DEC-41b: the annotator treats unannotated tissue as ``"unknown"``, so the RD-02-preserving nnPU ``C2`` is the
annotator-aligned flagship and gets GPU priority), each arm ``F0..F3 x {42, 137, 2026}``:

0. ``B1_L1geom_cal``: float32 re-inference (``eval()`` only) of the frozen RD-M1 ``B1_L1geom`` checkpoints, scored
   with the same zero-leakage ``fold_cal`` rule (matched calibrated comparator).
1. ``C1_gray_nnPU_pi005`` / ``C1_gray_nnPU_pi025`` (``NativeResUNet2D(1, 24)``, A1 budget, DEC-41a composite loss),
   deterministic ``selected_pi_u``; then ``C1_L1_nnPU`` (13-ch L1 + 0.15 orientation loss) with ``selected_pi_u``.
2. ``C2_dinov2b_lora_nnPU`` (dinov2-base + MIT LoRA + 3-scale stem + 4-stage decoder, DEC-41a composite loss).
3. ``C3_dense0_ablation`` (same segmenter, ``dense0_bce_dice_loss``; empirical dense-0 comparator) and the
   ``"unknown"``-region ``C2`` vs ``C3`` diagnostic.
4. Conditional arms only if the DEC-41a GPU time is ``<= 1.75 h`` after step 3.

Every model saves float32 native-grid logits of its 2 validation frames, ``Os80_IIb_05``, the pre / post gap crops and
its **own 6 training frames**; it is scored at the fixed rule ``p >= 0.5`` and at the zero-leakage per-fold calibrated
rule ``fold_cal`` (``pu_loss.calibrate_from_fold_train_logits``: fold ``k``'s rule is chosen on fold ``k``'s own
model's training-frame logits). The pre-registered two-sided gates (``evaluate_dec41a_gates``) decide
``selected_dec41a_arm`` / ``unlock_rd_m3``.

Usage::

    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ~/.venvs/mic_toolcards/bin/python scripts/bm_1_11_m2b_dec41a.py
    ... --smoke       # 3 optimiser steps, seed 42, every arm on F0..F3; runs/1_11_rd/m2b_smoke only (no ledger/bench)
    ... --eval-only   # no GPU: re-score the saved float32 logits of runs/1_11_rd/m2b and rewrite the summary
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import multiprocessing as mp
import re
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from scipy.special import expit

REPO = Path(__file__).resolve().parents[1]
if str(REPO / 'src') not in sys.path:
    sys.path.insert(0, str(REPO / 'src'))

import os  # noqa: E402
os.environ['USE_HUB_KERNELS'] = '0'      # pure PyTorch ops only (no Hub compute kernels, L-2)
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')

from mic_agent.bm_1_11 import load_script_module, splits  # noqa: E402
from mic_agent.bm_1_11 import eval_metrics as EM  # noqa: E402
from mic_agent.bm_1_11 import features_l1 as FL  # noqa: E402
from mic_agent.bm_1_11 import pu_loss as PU  # noqa: E402
from mic_agent.bm_1_11 import vfm_lora as VL  # noqa: E402

M1 = load_script_module('bm_1_11_m1_train', REPO)
M2 = load_script_module('bm_1_11_m2_semisup', REPO)
G = M1._G

DATE_JST = '2026-12-16'
DEFAULT_OUT = 'bench/results/2026-12-16-1-11-rd-m2b-dec41a'
DEFAULT_RUNS = 'runs/1_11_rd/m2b'
SMOKE_RUNS = 'runs/1_11_rd/m2b_smoke'
M1_SUMMARY = 'bench/results/2026-12-15-1-11-rd-m1/summary_m1.json'
M2_SUMMARY = 'bench/results/2026-12-15-1-11-rd-m2/summary_m2.json'
LEDGER = M1.LEDGER
LEDGER_KEY = 'RD-M2b-DEC41a'
DET05 = M1.DET05
SEEDS = M1.SEEDS
DEC41A_GPU_CAP_H = 2.50
CONDITIONAL_MAX_GPU_H = 1.75
TOTAL_GPU_CAP_H = 24.0
PROTECTED_PATHS = (*M1.FROZEN_PATHS, 'bench/results/2026-12-15-1-11-rd-m0', 'bench/results/2026-12-15-1-11-rd-m1',
                   'bench/results/2026-12-15-1-11-rd-m2', 'LLM-Wiki/decisions.md', 'submission/LICENSING.md',
                   M1.SPLIT_SHA)
DECISION_MODES = ('fixed_p05', 'fold_cal')
CAL_MODE = 'fold_cal'
B1_CKPT_DIR = f'{M1.DEFAULT_RUNS}/ckpt/B1_L1geom'
B1_CAL = 'B1_L1geom_cal'
L1_NULL_BANK_PER_FRAME = 128
L1_NULL_BANK_SEED = 4141
PI_U_DISCLOSURE = 'pi_U selected descriptively on 8-frame dev CV (C1_gray pair); never held-out or fresh'
UNKNOWN_GRAD_SIGMA_NM = 10.0

# ------------------------------------------------------------------------------------- frozen protocol (B-2) --
LOSS = {'pi_b': 0.5, 'beta': 0.0, 'gamma': 1.0, 'pi_max': 0.06, 'w_n': 0.5, 'w_a': 1.0, 'w_null': 0.1,
        'w_dice': 0.0, 'surrogate': 'bce'}
COMPOSITE_KEYS = ('pi_b', 'pi_max', 'w_n', 'w_a', 'w_null', 'w_dice', 'surrogate')   # beta / gamma: nnPU defaults
PI_U_PAIR = (0.005, 0.025)
PI_U_DEFAULT = 0.025
PI_U_BAND = (0.005, 0.12)
C1_TRAIN = {**{k: M1.TRAIN[k] for k in ('patch_size', 'batch_size', 'steps', 'lr', 'weight_decay', 'optimizer',
                                         'schedule', 'amp', 'sampling', 'base_channels')},
            'real_patches_per_batch': M1.TRAIN['batch_size'], 'null_patches_per_batch': 1,
            'batch_composition': '8 real + 1 contrast null (9 patches forward); exact w_null = 0.10 per update',
            'l1_null_bank': f'off-clock deterministic bank of {L1_NULL_BANK_PER_FRAME} phase-randomised L1 patches per '
                            'frame (C1_L1_nnPU), random D4 at sampling time',
            'grad_clip': None, 'ori_loss_weight_l1': 0.15,
            'augmentation': 'full D4 (features_l1.transform_dihedral_sample)',
            'inference': {'tile_size': 512, 'stride': 256, 'blend': 'Hann, float32 logit bm_logits[:,1]-bm_logits[:,0]',
                          'precision': 'float32 (no autocast)', 'grid': 'native (never resampled)'}}
VFM_TRAIN = {'patch_size': VL.PATCH_PX, 'micro_batch': 4, 'grad_accum': 2, 'effective_batch': 8, 'updates': 400,
             'lr': 1e-4, 'weight_decay': 0.05, 'lr_min': 1e-6, 'optimizer': 'AdamW (LoRA + stem + decoder only)',
             'schedule': 'CosineAnnealingLR(T_max=updates, eta_min=1e-6)', 'amp': 'bfloat16', 'grad_clip': 1.0,
             'sampling': {'fg_centered': 0.75, 'bg0_centered': 0.10, 'uniform': 0.15, 'centre_jitter_px': 112},
             'null_patches_per_update_nnpu': 1,
             'update_composition': 'microbatch 0 (4 real) -> (loss_0 / 2).backward(); microbatch 1 (4 real) -> '
                                   '(loss_1 / 2).backward(); nnPU arms: dedicated 1-patch contrast-null forward -> '
                                   '(w_null * L_null).backward() (not divided by grad_accum: exact w_null = 0.10 per '
                                   'update; BN running statistics frozen during the null forward)',
             'target_px_nm': VL.TARGET_PX_NM,
             'augmentation': 'full D4 (features_l1.transform_dihedral_sample)',
             'input_resampling': 'MAD-normalised grey (frame statistics) bilinearly resampled to 5.510343 nm/px '
                                 '(exact no-op on the 5.51 nm/px tier); labels nearest-exact',
             'inference': {'tile_size': VL.PATCH_PX, 'stride': VL.PATCH_PX // 2, 'batch': 4,
                           'blend': 'Hann, float32 logit space', 'grid': 'resampled to 5.510343 nm/px, logits '
                           'bilinearly resampled back to the exact native grid before any metric'}}
ARMS: dict[str, dict[str, Any]] = {
    'C1_gray_nnPU_pi005': {'family': 'unet', 'input': 'gray', 'loss': 'dec41a_nnpu', 'pi_u': 0.005,
                           'role': 'C1 supervision isolation (A1 architecture/budget, nnPU, pi_U = 0.005)'},
    'C1_gray_nnPU_pi025': {'family': 'unet', 'input': 'gray', 'loss': 'dec41a_nnpu', 'pi_u': 0.025,
                           'role': 'C1 supervision isolation (A1 architecture/budget, nnPU, pi_U = 0.025)'},
    'C1_L1_nnPU': {'family': 'unet', 'input': 'l1', 'loss': 'dec41a_nnpu', 'pi_u': 'selected',
                   'role': 'C1 L1-geometry isolation under nnPU (13-ch L1 + 0.15 orientation loss)'},
    'C2_dinov2b_lora_nnPU': {'family': 'vfm', 'input': 'gray', 'loss': 'dec41a_nnpu', 'pi_u': 'selected',
                             'role': 'C2 annotator-aligned primary flagship (DEC-41b "unknown" rule): dinov2-base + '
                                     'MIT LoRA + 3-scale stem, RD-02-preserving nnPU'},
    'C3_dense0_ablation': {'family': 'vfm', 'input': 'gray', 'loss': 'dense0_bce_dice', 'pi_u': None,
                           'role': 'dense0_ablation_comparator (DEC-41a item 4, dated RD-02 override; R-5 caveats; '
                                   'empirical dense-0 comparator under DEC-41b)'},
    'C2_L1_dinov2b_lora_nnPU': {'family': 'vfm', 'input': 'l1', 'loss': 'dec41a_nnpu', 'pi_u': 'selected',
                                'role': 'conditional: C2 with 13-ch L1 stem input'},
}
REFERENCE_ARMS: dict[str, dict[str, Any]] = {
    B1_CAL: {'family': 'unet', 'input': 'l1', 'loss': None, 'pi_u': None,
             'role': 'matched calibrated comparator: frozen RD-M1 B1_L1geom checkpoints (dense eroded_rim_255 + bg0, '
                     'L1), float32 re-inference only (eval(), no training), zero-leakage fold_cal rule'}}
MAIN_ORDER = ('C1_gray_nnPU_pi005', 'C1_gray_nnPU_pi025', 'C1_L1_nnPU', 'C2_dinov2b_lora_nnPU', 'C3_dense0_ablation')
C2_ARMS = ('C2_dinov2b_lora_nnPU', 'C2_L1_dinov2b_lora_nnPU')
NNPU_ARMS = ('C1_gray_nnPU_pi005', 'C1_gray_nnPU_pi025', 'C1_L1_nnPU', *C2_ARMS)
EST_MODEL_S = {'unet': 75.0, 'vfm': 150.0}          # initial per-model GPU estimates; replaced by the running max
GATES = {
    'C2_winning_bar': {'fg_min': 0.005, 'fg_max': 0.10, 'f1_50_min': 0.50, 'cldice_min': 0.55,
                       'distractor_fp_pct_max': 15.0, 'fbr_max': 0.10, 'n_gaps_min': 20},
    'C3_dense0_promotion_bar': {'fg_min': 0.005, 'fg_max': 0.10, 'f1_50_min': 0.55, 'cldice_min': 0.60,
                                'distractor_fp_pct_max': 15.0, 'fbr_max': 0.10, 'n_gaps_min': 20},
    'minimum_floor': {'fg_min': 0.005, 'fg_max': 0.12, 'f1_50_min': 0.35, 'cldice_min': 0.35,
                      'distractor_fp_pct_max': None, 'fbr_max': 0.15, 'n_gaps_min': 16},
}
GATE_DECISION_RULE = ('gates are evaluated on each arm\'s zero-leakage fold_cal calibrated decision rule (fold k\'s rule '
                      'chosen on fold k\'s own model\'s 6 training-frame logits; the fixed global@0.5 rule is one of '
                      'its candidates); fixed p >= 0.5 gate results are reported as a '
                      'diagnostic only. Every bar also needs centerline_f1_50nm > 0 and an evaluable false_bridge_rate. '
                      'Precedence: best C2 (nnPU) arm clearing C2_winning_bar -> C3_dense0_ablation clearing '
                      'C3_dense0_promotion_bar (beside C2, R-5 caveats) -> best arm (highest F1@50) clearing '
                      'minimum_floor -> BELOW_FLOOR_HOLD_FOR_USER_BG (unlock_rd_m3 = False)')
PI_U_RULE = ('for pi_U in {0.005, 0.025}: eligible ONLY if its calibrated (fold_cal) gate metrics satisfy '
             '0.005 <= pred_fg_frac <= 0.12 and centerline_f1_50nm > 0 (fixed p >= 0.5 never nominates a prior); '
             'select the eligible pi_U with the highest fold_cal centerline_f1_50nm (ties -> 0.025); none eligible '
             '-> 0.025')
DENSE0_CAVEATS = [
    'R-5: C3_dense0_ablation is a dense0_ablation_comparator under the dated DEC-41a RD-02 override; it treats every '
    'unpainted pixel outside the brush as background (0), so unpainted tissue and unpainted basement membrane are '
    'learned as negatives (false-negative bias)',
    'R-5: dense-0 supervision rewards reproducing where the reviewer chose to paint (brush-style alignment), so its '
    'agreement with the rough brush can overstate physical BM detection relative to the RD-02-preserving nnPU arms',
    'R-5 / B-2 / B-3 historical loss deviation: the reported C3_dense0_ablation (1f587f8 / this run) was trained while '
    'pu_loss.dense0_bce_dice_loss returned 1.0 * BCE instead of 0.5 * BCE + 0.5 * (1 - soft Dice) on microbatches '
    'with zero positive (core) pixels; fixed in pu_loss.py after the R1 blind review WITHOUT retraining the historical '
    'C3 (B-2 / B-3 freeze); C2_dinov2b_lora_nnPU (nnPU loss) is unaffected',
]
C3_HISTORICAL_LOSS_DISCLOSURE = {
    'arm': 'C3_dense0_ablation', 'producing_commit': '1f587f8', 'found_by': 'runs/1_11_rd/reviews/rd_m2b_r1_gpt63.md '
    '[MUST_FIX] 1', 'specified_loss': '0.5 * BCE + 0.5 * (1 - soft Dice) on every valid microbatch (DEC-41a item 4)',
    'historical_behaviour': 'returned 1.0 * BCE (no Dice term, double BCE weight) on microbatches with zero positive '
                            'pixels; frequency of that branch during training was not logged',
    'fix': 'src/mic_agent/bm_1_11/pu_loss.py dense0_bce_dice_loss now always computes 0.5 * BCE + 0.5 * (1 - soft '
           'Dice) (all-negative regression test in tests/test_1_11_rd.py)',
    'retrained': False, 'retraining_policy': 'B-2 / B-3: no retraining and no threshold change; the historical C3 '
                                             'numbers are kept verbatim and disclosed as trained with the deviating loss',
    'affects': ['C3_dense0_ablation'], 'unaffected': ['C2_dinov2b_lora_nnPU (nnPU loss)', 'C1_* (nnPU loss)',
                                                      'B1_L1geom_cal (frozen RD-M1 checkpoints)'],
    'status_or_unlock_changed': False}

_STATE: dict[str, Any] = {}


def log(*a) -> None:
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def command_string(argv) -> str:
    return M1.command_string(argv).replace('scripts/bm_1_11_m1_train.py', 'scripts/bm_1_11_m2b_dec41a.py')


def r6(v):
    return None if v is None else round(float(v), 6)


# ================================================================================================ GPU clock ==
class GpuClock:
    """``torch.cuda.synchronize()``-bracketed wall time; arms are admitted only if their projection fits the cap."""

    def __init__(self, cap_h: float, start_s: float = 0.0, parts: dict | None = None):
        self.cap_s, self.s, self.parts = cap_h * 3600.0, float(start_s), dict(parts or {})
        self.est = dict(EST_MODEL_S)

    def section(self, name: str):
        clock = self

        class _C:
            def __enter__(self):
                import torch
                torch.cuda.synchronize()
                self.t = time.perf_counter()
                return self

            def __exit__(self, *exc):
                import torch
                torch.cuda.synchronize()
                dt = time.perf_counter() - self.t
                clock.s += dt
                clock.parts[name] = clock.parts.get(name, 0.0) + dt
                self.dt = dt
        return _C()

    def fits(self, family: str, n_models: int) -> bool:
        return self.s + n_models * self.est[family] <= self.cap_s

    @property
    def hours(self) -> float:
        return self.s / 3600.0


# ================================================================================================ data ==
def dense0_target(eroded: np.ndarray, brush: np.ndarray) -> np.ndarray:
    """``core = 1``, brush rim (brush outside the eroded core) ``= 255``, everything outside the brush ``= 0``."""
    core = eroded == 1
    return np.where(core, 1, np.where(brush, 255, 0)).astype(np.uint8)


def _l1_frame_worker(fid):
    f = G['frames'][fid]
    return fid, FL.compute_l1_channels(f['img'], f['px'], norm_stats=f['norm_stats'])


def arm_spec(arm: str) -> dict[str, Any]:
    """Protocol entry of a trained arm (``ARMS``) or of a frozen re-inferred reference arm (``REFERENCE_ARMS``)."""
    return ARMS[arm] if arm in ARMS else REFERENCE_ARMS[arm]


# ------------------------------------------------------------------------- off-clock L1 contrast-null bank (fix #5) --
def _l1_null_bank_worker(job):
    """``job = (frame_index, fid, i)`` -> one deterministic phase-randomised L1 null patch of the native frame."""
    fi, fid, i = job
    src = G['bank_src'][fid]
    P = G['bank_P']
    rng = np.random.default_rng([L1_NULL_BANK_SEED, fi, i])
    h, w = src['raw'].shape
    r0, c0 = int(rng.integers(h - P + 1)), int(rng.integers(w - P + 1))
    raw = PU.phase_randomize_patch(src['raw'][r0:r0 + P, c0:c0 + P], rng)
    if src['family'] == 'unet':
        x = FL.compute_l1_channels(raw, src['px'], norm_stats=src['stats'])
    else:
        x = FL.compute_l1_channels(np.clip(raw, -8.0, 8.0), VL.TARGET_PX_NM, norm_stats=(0.0, 1.0))
    return fid, i, x.astype(np.float32)


def build_l1_null_bank(family: str, ids, workers: int, n_per_frame: int = L1_NULL_BANK_PER_FRAME) -> dict:
    """Deterministic bank ``{fid: (n, 13, P, P) float32}`` of phase-randomised L1 contrast-null patches, built on the CPU
    (``mp.Pool``) **before / outside** every ``GpuClock.section``: no ``compute_l1_channels`` call ever runs inside the
    GPU timer. ``unet``: raw native grey patches (``C1_TRAIN`` patch size, frame px / MAD statistics); ``vfm``: the
    MAD-normalised grey resampled to 5.510343 nm/px (``VFM_TRAIN`` patch size). Random D4 is applied at sampling time."""
    ids = list(ids)
    P = C1_TRAIN['patch_size'] if family == 'unet' else VFM_TRAIN['patch_size']
    src = {}
    for fid in ids:
        f = G['frames'][fid]
        if family == 'unet':
            src[fid] = {'raw': f['img'], 'px': f['px'], 'stats': f['norm_stats'], 'family': family}
        else:
            src[fid] = {'raw': VL.resample_image(G['feats_gray'][fid], f['px'])[0], 'px': VL.TARGET_PX_NM,
                        'stats': (0.0, 1.0), 'family': family}
    G['bank_src'], G['bank_P'] = src, P
    order = sorted(G['frames'])
    jobs = [(order.index(fid), fid, i) for fid in ids for i in range(n_per_frame)]
    try:
        with mp.get_context('fork').Pool(max(1, min(workers, len(jobs)))) as pool:
            res = pool.map(_l1_null_bank_worker, jobs, chunksize=4)
    finally:
        G.pop('bank_src', None)
        G.pop('bank_P', None)
    bank = {fid: [None] * n_per_frame for fid in ids}
    for fid, i, x in res:
        bank[fid][i] = x
    return {fid: np.stack(v) for fid, v in bank.items()}


def native_input(kind: str, fid: str) -> np.ndarray:
    return G['feats_l1'][fid] if kind == 'l1' else G['feats_gray'][fid]


def build_train_data(family: str, kind: str, ids) -> dict[str, dict]:
    """Per training frame: input ``x (C, H, W)``, eroded trinary target, brush, dense0 target, optional orientation
    target, null-source image and its normalisation; VFM data live on the 5.510343 nm/px grid."""
    out = {}
    for fid in ids:
        f = G['frames'][fid]
        x = native_input(kind, fid)
        tg, br, d0 = f['eroded'], f['brush'], dense0_target(f['eroded'], f['brush'])
        if family == 'vfm':
            x = VL.resample_image(x, f['px'])
            tg = VL.resample_labels(tg, f['px'])
            br = VL.resample_labels(br.astype(np.uint8), f['px']).astype(bool)
            d0 = VL.resample_labels(d0, f['px'])
        out[fid] = {'x': x, 'tgt': tg, 'brush': br, 'dense0': d0, 'px': f['px'], 'stats': f['norm_stats'],
                    'raw': f['img'] if family == 'unet' else None,
                    'ori': G['ori'][fid] if (kind == 'l1' and family == 'unet') else None}
    return out


class Sampler:
    """fg-core / bg0 / uniform centred patches with exact D4; ``is_uniform`` marks only uniformly sampled patches.

    L1 contrast nulls come exclusively from the off-clock ``null_bank`` (fix #5): an L1 sampler without a bank raises
    instead of computing ``compute_l1_channels`` inside the GPU timer."""

    def __init__(self, data: dict, ids: list[str], P: int, sampling: dict, rng: np.random.Generator, kind: str,
                 family: str, null_bank: Mapping[str, np.ndarray] | None = None):
        self.d, self.ids, self.P, self.s, self.rng, self.kind, self.family = data, ids, P, sampling, rng, kind, family
        self.pairs = FL.orientation_channel_pairs() if kind == 'l1' else ()
        self.fg = {f: np.flatnonzero(data[f]['tgt'].ravel() == 1) for f in ids}
        self.bg = {f: np.flatnonzero(data[f]['tgt'].ravel() == 0) for f in ids}
        self.null_bank = null_bank
        if kind == 'l1':
            if null_bank is None or any(f not in null_bank for f in ids):
                raise ValueError('L1 contrast nulls need the off-clock null bank for every training frame')
            if any(null_bank[f].shape[-2:] != (P, P) for f in ids):
                raise ValueError('null bank patch size differs from the sampler patch size')

    def _corner(self, f, mode):
        h, w = self.d[f]['tgt'].shape
        P, rng, s = self.P, self.rng, self.s
        if mode == 'fg':
            k = self.fg[f][rng.integers(len(self.fg[f]))]
            cr, cc = divmod(int(k), w)
            j = s['centre_jitter_px']
            cr += int(rng.integers(-j, j + 1))
            cc += int(rng.integers(-j, j + 1))
        elif mode == 'bg':
            cr, cc = divmod(int(self.bg[f][rng.integers(len(self.bg[f]))]), w)
        else:
            cr, cc = int(rng.integers(h)), int(rng.integers(w))
        return int(np.clip(cr - P // 2, 0, h - P)), int(np.clip(cc - P // 2, 0, w - P))

    def sample(self, n: int):
        P, rng, s = self.P, self.rng, self.s
        xs, ts, uvs, ws, uni = [], [], [], [], []
        for _ in range(n):
            f = self.ids[rng.integers(len(self.ids))]
            u = rng.random()
            if u < s['fg_centered'] and len(self.fg[f]):
                mode = 'fg'
            elif u < s['fg_centered'] + s['bg0_centered'] and len(self.bg[f]):
                mode = 'bg'
            else:
                mode = 'uniform'
            r0, c0 = self._corner(f, mode)
            d = self.d[f]
            x = d['x'][:, r0:r0 + P, c0:c0 + P]
            t = np.stack([d['tgt'][r0:r0 + P, c0:c0 + P], d['brush'][r0:r0 + P, c0:c0 + P].astype(np.uint8),
                          d['dense0'][r0:r0 + P, c0:c0 + P]])
            if d['ori'] is not None:
                uv, wt = d['ori'][0][:, r0:r0 + P, c0:c0 + P], d['ori'][1][r0:r0 + P, c0:c0 + P]
            else:
                uv, wt = np.zeros((2, P, P), np.float32), np.zeros((P, P), np.float32)
            x, t, uv, wt = FL.transform_dihedral_sample(x, t, uv, wt, int(rng.integers(8)), self.pairs)
            xs.append(x)
            ts.append(t)
            uvs.append(uv)
            ws.append(wt)
            uni.append(mode == 'uniform')
        t = np.stack(ts)
        return {'x': np.stack(xs).astype(np.float32), 'tgt': t[:, 0], 'brush': t[:, 1].astype(bool),
                'dense0': t[:, 2], 'uv': np.stack(uvs), 'w': np.stack(ws), 'is_uniform': np.asarray(uni, bool)}

    def null_patch(self) -> np.ndarray:
        """Hermitian phase-randomised contrast null (power spectrum, mean, SD kept). Grey: from a uniformly placed patch
        (one rfft2 pair, negligible cost); L1: a random off-clock bank patch of a training frame. Random exact D4."""
        P, rng = self.P, self.rng
        f = self.ids[rng.integers(len(self.ids))]
        if self.kind == 'l1':
            bank = self.null_bank[f]
            x = bank[int(rng.integers(len(bank)))]
        else:
            r0, c0 = self._corner(f, 'uniform')
            d = self.d[f]
            if self.family == 'unet':
                raw = PU.phase_randomize_patch(d['raw'][r0:r0 + P, c0:c0 + P], rng)
                x = FL.mad_normalize(raw, stats=d['stats'])[None]
            else:
                x = np.clip(PU.phase_randomize_patch(d['x'][0, r0:r0 + P, c0:c0 + P], rng), -8.0, 8.0)[None]
        z = np.zeros((P, P), np.float32)
        x, _, _, _ = FL.transform_dihedral_sample(x, z, np.zeros((2, P, P), np.float32), z, int(rng.integers(8)),
                                                  self.pairs)
        return np.ascontiguousarray(x, dtype=np.float32)


# ================================================================================================ training ==
def resolve_pi_u(arm: str) -> float | None:
    p = ARMS[arm]['pi_u']
    if p == 'selected':
        if _STATE.get('selected_pi_u') is None:
            raise RuntimeError(f'{arm} needs selected_pi_u (C1 pair not evaluated)')
        return float(_STATE['selected_pi_u'])
    return p


def _loss_on(z, batch, arm, pi_u, null_z, device):
    import torch
    tgt = torch.from_numpy(batch['tgt']).to(device)
    if ARMS[arm]['loss'] == 'dense0_bce_dice':
        return PU.dense0_bce_dice_loss(z, torch.from_numpy(batch['dense0']).to(device)), {}
    return PU.dec41a_composite_loss(z, tgt, torch.from_numpy(batch['brush']).to(device),
                                    torch.from_numpy(batch['is_uniform']).to(device), null_logits=null_z,
                                    pi_u=pi_u, **{k: LOSS[k] for k in COMPOSITE_KEYS})


def _track(stats: dict, loss, comps: dict, n_defit_micro: int = 0, n_micro: int = 0) -> None:
    stats.setdefault('loss', []).append(float(loss.detach()) if hasattr(loss, 'detach') else float(loss))
    for k in ('L_PU', 'L_N', 'L_A', 'L_null'):
        if k in comps:
            stats.setdefault(k, []).append(comps[k])
    if 'defit' in comps:
        stats['n_defit'] = stats.get('n_defit', 0) + int(bool(comps['defit']) or n_defit_micro > 0)
        stats['n_defit_micro'] = stats.get('n_defit_micro', 0) + (n_defit_micro if n_micro else int(comps['defit']))
        stats['n_micro'] = stats.get('n_micro', 0) + (n_micro or 1)


def _train_info(stats: dict, steps: int) -> dict:
    loss = stats.get('loss', [])
    info = {'steps': steps, 'loss_first10': r6(np.mean(loss[:10])) if loss else None,
            'loss_last10': r6(np.mean(loss[-10:])) if loss else None, 'nonfinite_losses': int(stats.get('nonfinite', 0))}
    for k in ('L_PU', 'L_N', 'L_A', 'L_null'):
        if stats.get(k):
            info[f'{k}_last10'] = r6(np.mean(stats[k][-10:]))
    if 'n_defit' in stats:
        info['n_defit_steps'] = int(stats['n_defit'])
        info['n_defit_nnpu_evaluations'] = int(stats.get('n_defit_micro', 0))
        info['n_nnpu_evaluations'] = int(stats.get('n_micro', 0))
    return info


def _autocast(device):
    import torch
    dev = torch.device(device)
    return torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == 'cuda')


class _FrozenBNStats:
    """BatchNorm running statistics untouched by a forward (``momentum = 0``; batch statistics still normalise)."""

    def __init__(self, model):
        import torch.nn as nn
        self.bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]

    def __enter__(self):
        self.mom = [m.momentum for m in self.bns]
        for m in self.bns:
            m.momentum = 0.0
        return self

    def __exit__(self, *exc):
        for m, v in zip(self.bns, self.mom):
            m.momentum = v


def train_unet(arm: str, fold_idx: int, seed: int, data: dict, train_ids: list[str], device, steps: int,
               null_bank: Mapping[str, np.ndarray] | None = None):
    """A1-budget ``NativeResUNet2D``: every step forwards exactly ``batch_size`` (8) real patches + 1 separate contrast
    null (9 patches); ``_loss_on`` uses all 8 real patches and ``z[8:]`` for ``L_null`` with exact ``w_null = 0.10``."""
    import torch
    from mic_agent.bm_1_11.models import NativeResUNet2D
    kind, pi_u = ARMS[arm]['input'], resolve_pi_u(arm)
    torch.manual_seed(seed)
    model = NativeResUNet2D(in_channels=data[train_ids[0]]['x'].shape[0], base_channels=C1_TRAIN['base_channels'])
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=C1_TRAIN['lr'], weight_decay=C1_TRAIN['weight_decay'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    sampler = Sampler(data, train_ids, C1_TRAIN['patch_size'], C1_TRAIN['sampling'],
                      np.random.default_rng([seed, fold_idx]), kind, 'unet', null_bank=null_bank)
    n_real = C1_TRAIN['real_patches_per_batch']
    stats: dict = {}
    model.train()
    for _ in range(steps):
        b = sampler.sample(n_real)
        xb = torch.from_numpy(np.concatenate([b['x'], sampler.null_patch()[None]])).to(device)
        with _autocast(device):
            out = model(xb)
        with torch.autocast(torch.device(device).type, enabled=False):
            lg = out['bm_logits'].float()
            z = lg[:, 1] - lg[:, 0]
            loss, comps = _loss_on(z[:n_real], b, arm, pi_u, z[n_real:], device)
            if kind == 'l1':
                loss = loss + C1_TRAIN['ori_loss_weight_l1'] * FL.orientation_cosine_loss_torch(
                    out['ori_vec'][:n_real].float(), torch.from_numpy(b['uv']).to(device),
                    torch.from_numpy(b['w']).to(device))
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            stats['nonfinite'] = stats.get('nonfinite', 0) + 1
            sched.step()
            continue
        loss.backward()
        opt.step()
        sched.step()
        _track(stats, loss, comps)
    return model, _train_info(stats, steps)


def vfm_accumulate_update(model, sampler, arm: str, pi_u, device, mb: int, acc: int, nnpu: bool) -> dict:
    """One optimiser update's gradients (caller zeroes / steps): ``acc`` symmetric real microbatches of ``mb`` patches,
    each ``(loss_m / acc).backward()``; for nnPU arms a dedicated 1-patch contrast-null forward with
    ``(w_null * L_null).backward()`` -- **not** divided by ``acc``, so the effective null weight per update is exactly
    ``LOSS['w_null']`` (0.10) and both real nnPU batches keep ``mb`` (4) patches. BN running statistics are frozen
    during the null forward. Returns ``{'ok', 'loss', 'comps', 'n_defit_micro', 'n_micro', 'sizes'}``."""
    import torch
    tot, comps_all, n_defit, sizes = 0.0, {}, 0, []
    for _ in range(acc):
        b = sampler.sample(mb)
        sizes.append(len(b['tgt']))
        with _autocast(device):
            z = model(torch.from_numpy(b['x']).to(device))[:, 0]
        loss, comps = _loss_on(z, b, arm, pi_u, None, device)
        if not torch.isfinite(loss):
            return {'ok': False}
        (loss / acc).backward()
        tot = tot + float(loss.detach()) / acc
        n_defit += int(bool(comps.get('defit', False)))
        for k, v in comps.items():
            if isinstance(v, float):
                comps_all[k] = comps_all.get(k, 0.0) + v / acc
        if 'defit' in comps:
            comps_all['defit'] = bool(comps_all.get('defit', False) or comps['defit'])
    if nnpu and LOSS['w_null']:
        xn = sampler.null_patch()[None]
        sizes.append(-len(xn))
        with _FrozenBNStats(model), _autocast(device):
            zn = model(torch.from_numpy(xn).to(device))[:, 0]
        l_null = PU.contrast_null_loss(zn.float(), LOSS['surrogate'])
        if not torch.isfinite(l_null):
            return {'ok': False}
        (LOSS['w_null'] * l_null).backward()
        tot = tot + LOSS['w_null'] * float(l_null.detach())
        comps_all['L_null'] = float(l_null.detach())
    return {'ok': True, 'loss': tot, 'comps': comps_all, 'n_defit_micro': n_defit, 'n_micro': acc if nnpu else 0,
            'sizes': sizes}


def train_vfm(arm: str, fold_idx: int, seed: int, data: dict, train_ids: list[str], device, updates: int,
              null_bank: Mapping[str, np.ndarray] | None = None):
    import torch
    kind, pi_u = ARMS[arm]['input'], resolve_pi_u(arm)
    nnpu = ARMS[arm]['loss'] == 'dec41a_nnpu'
    torch.manual_seed(seed)
    model = VL.Dinov2LoRASegmenter(stem_in_channels=data[train_ids[0]]['x'].shape[0],
                                   backbone=copy.deepcopy(G['dinov2_pristine'])).to(device)
    params = model.trainable_parameters()
    opt = torch.optim.AdamW(params, lr=VFM_TRAIN['lr'], weight_decay=VFM_TRAIN['weight_decay'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=updates, eta_min=VFM_TRAIN['lr_min'])
    sampler = Sampler(data, train_ids, VFM_TRAIN['patch_size'], VFM_TRAIN['sampling'],
                      np.random.default_rng([seed, fold_idx, 41]), kind, 'vfm', null_bank=null_bank)
    mb, acc = VFM_TRAIN['micro_batch'], VFM_TRAIN['grad_accum']
    stats: dict = {}
    model.train()
    for _ in range(updates):
        opt.zero_grad(set_to_none=True)
        r = vfm_accumulate_update(model, sampler, arm, pi_u, device, mb, acc, nnpu)
        if not r['ok']:
            stats['nonfinite'] = stats.get('nonfinite', 0) + 1
            opt.zero_grad(set_to_none=True)
            sched.step()
            continue
        torch.nn.utils.clip_grad_norm_(params, VFM_TRAIN['grad_clip'])
        opt.step()
        sched.step()
        _track(stats, r['loss'], r['comps'], r['n_defit_micro'], r['n_micro'])
    return model, _train_info(stats, updates)


def fold_train_ids(fold: str) -> list[str]:
    folds = G['split']['tem_cv_folds']
    val = list(folds[fold]['val'])
    train_ids = sorted(f for k, v in folds.items() if k != fold for f in v['val'])
    assert not set(train_ids) & set(val) and DET05 not in train_ids
    return train_ids


def infer_model(arm: str, model, fold: str, device) -> tuple[dict, dict, dict]:
    """Float32 native-grid logits of the fold's 2 validation frames + 05, of every pre / post gap crop, and of the
    fold's own 6 training frames (``train_logits``: the only input of the zero-leakage ``fold_cal`` calibration).
    Batches: 4 tiles for the VFM, 8 for the U-Net."""
    spec = arm_spec(arm)
    fam, kind = spec['family'], spec['input']

    def run(x, px):
        if fam == 'unet':
            return VL.predict_native_logits_for_unet(model, x, device, 512, 256, batch=8, amp=False)
        return VL.predict_logits_sliding_window_native(model, x, px, device, batch=VFM_TRAIN['inference']['batch'])
    val = list(G['split']['tem_cv_folds'][fold]['val'])
    logits = {fid: run(native_input(kind, fid), G['frames'][fid]['px']) for fid in val + [DET05]}
    crops = {}
    for fid in val:
        f = G['frames'][fid]
        pre, post = [], []
        for p in G['plans'][fid]:
            r0, c0, r1, c1 = p.crop_box
            pre.append(run(M1.arm_input(kind, f['img'][r0:r1, c0:c1], f['px'], f['norm_stats']), f['px']))
            post.append(run(M1.arm_input(kind, p.edited_crop, f['px'], f['norm_stats']), f['px']))
        crops[fid] = (pre, post)
    train_logits = {fid: run(native_input(kind, fid), G['frames'][fid]['px']) for fid in fold_train_ids(fold)}
    return logits, crops, train_logits


def trainable_state(model) -> dict:
    sd = model.state_dict()
    if hasattr(model, 'backbone'):
        return {k: v for k, v in sd.items() if not k.startswith('backbone.') or '.lora_' in k}
    return sd


def _keep_model(arm, fold, seed, logits, cr, tl, store, crops, train_store, runs_dir: Path) -> None:
    for fid, z in logits.items():
        store[(fold, seed, fid)] = z.astype(np.float32)
    for fid, (pre, post) in cr.items():
        crops[(fold, seed, fid)] = ([a.astype(np.float32) for a in pre], [a.astype(np.float32) for a in post])
    for fid, z in tl.items():
        train_store[(fold, seed, fid)] = z.astype(np.float32)
    save_train_logits(arm, fold, seed, {fid: train_store[(fold, seed, fid)] for fid in tl}, runs_dir)


def run_arm(arm: str, seeds, steps: int, runs_dir: Path, device, clock: GpuClock, folds_run=None,
            on_model=None, null_bank: Mapping[str, np.ndarray] | None = None) -> dict:
    """Train every (fold, seed) model of ``arm`` inside the GPU clock; save float32 logits + crops + own-training-frame
    logits; return the store. Completed ``(fold, seed)`` models are flushed to disk in a ``finally`` block, so a
    mid-arm budget stop (``ABORTED_BUDGET``) or an exception never discards finished models (fix #4)."""
    import torch
    fam, kind = ARMS[arm]['family'], ARMS[arm]['input']
    folds = G['split']['tem_cv_folds']
    fold_list = sorted(folds) if folds_run is None else folds_run
    n_models = len(fold_list) * len(seeds)
    if not clock.fits(fam, n_models):
        return {'status': 'SKIPPED_BUDGET', 'reason': f'projected {clock.s / 3600 + n_models * clock.est[fam] / 3600:.3f}'
                f' GPU-h > cap {clock.cap_s / 3600:.2f}'}
    store, crops, train_store, info = {}, {}, {}, {}
    gpu_s = 0.0
    try:
        for fi, fold in enumerate(sorted(folds)):
            if fold not in fold_list:
                continue
            train_ids = fold_train_ids(fold)
            data = build_train_data(fam, kind, train_ids)
            for seed in seeds:
                if not clock.fits(fam, 1):
                    return {'status': 'ABORTED_BUDGET', 'reason': f'next model would exceed {clock.cap_s / 3600:.2f} '
                            f'GPU-h', 'models_done': sorted(info), 'store': store, 'crops': crops,
                            'train_store': train_store, 'train_info': info, 'gpu_s': gpu_s}
                with clock.section(f'train_infer_{arm}') as sec:
                    if fam == 'unet':
                        model, tinfo = train_unet(arm, fi, seed, data, train_ids, device, steps, null_bank=null_bank)
                    else:
                        model, tinfo = train_vfm(arm, fi, seed, data, train_ids, device, steps, null_bank=null_bank)
                    logits, cr, tl = infer_model(arm, model, fold, device)
                gpu_s += sec.dt
                clock.est[fam] = max(clock.est[fam] if len(info) else 0.0, sec.dt)
                ck = runs_dir / 'ckpt' / arm / f'{fold}_s{seed}.pt'
                ck.parent.mkdir(parents=True, exist_ok=True)
                torch.save({'state_dict': trainable_state(model), 'arm': arm, 'fold': fold, 'seed': seed,
                            'train_frames': train_ids, 'family': fam, 'input': kind, 'pi_u': resolve_pi_u(arm),
                            'vfm': VL.vfm_provenance() if fam == 'vfm' else None,
                            'note': 'vfm checkpoints hold LoRA + stem + decoder (+ BN buffers) only; the frozen '
                                    'dinov2-base weights come from the pinned local cache'}, ck)
                _keep_model(arm, fold, seed, logits, cr, tl, store, crops, train_store, runs_dir)
                info[f'{fold}_s{seed}'] = {**tinfo, 'gpu_wall_s': round(sec.dt, 2), 'train_frames': train_ids}
                log(f'  {arm} {fold} s{seed}: {sec.dt:.1f}s loss {tinfo["loss_first10"]} -> {tinfo["loss_last10"]} '
                    f'defit {tinfo.get("n_defit_steps")} | DEC-41a GPU {clock.hours:.3f} h')
                if on_model is not None:
                    on_model()
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    finally:
        if store:
            save_logits(arm, store, crops, runs_dir)
    return {'status': 'COMPLETED', 'store': store, 'crops': crops, 'train_store': train_store, 'train_info': info,
            'gpu_s': gpu_s, 'pi_u': resolve_pi_u(arm), 'steps': steps, 'seeds': list(seeds)}


def infer_frozen_b1(seeds, runs_dir: Path, device, clock: GpuClock) -> dict:
    """Matched calibrated comparator (fix #6.2): float32 re-inference (``eval()`` only, no training) of the frozen RD-M1
    ``B1_L1geom`` checkpoints on each fold's 6 training frames, 2 validation frames, 05 and gap crops; GPU time is
    tracked in the DEC-41a clock (section ``reinfer_B1_L1geom_frozen``)."""
    import torch
    from mic_agent.bm_1_11.models import NativeResUNet2D
    folds = G['split']['tem_cv_folds']
    store, crops, train_store, info = {}, {}, {}, {}
    gpu_s = 0.0
    try:
        for fold in sorted(folds):
            train_ids = fold_train_ids(fold)
            for seed in seeds:
                ck = REPO / B1_CKPT_DIR / f'{fold}_s{seed}.pt'
                blob = torch.load(ck, map_location='cpu', weights_only=False)
                if (blob.get('arm'), blob.get('fold'), int(blob.get('seed')), sorted(blob.get('train_frames'))) != \
                        ('B1_L1geom', fold, int(seed), train_ids):
                    raise SystemExit(f'HARD STOP: {ck} does not match B1_L1geom {fold} s{seed} {train_ids}')
                model = NativeResUNet2D(in_channels=int(blob['in_channels']), base_channels=M1.TRAIN['base_channels'])
                model.load_state_dict(blob['state_dict'])
                model.eval()
                with clock.section('reinfer_B1_L1geom_frozen') as sec:
                    model = model.to(device)
                    logits, cr, tl = infer_model(B1_CAL, model, fold, device)
                gpu_s += sec.dt
                _keep_model(B1_CAL, fold, seed, logits, cr, tl, store, crops, train_store, runs_dir)
                info[f'{fold}_s{seed}'] = {'gpu_wall_s': round(sec.dt, 2), 'train_frames': train_ids,
                                           'checkpoint': splits.rel(ck, REPO),
                                           'checkpoint_sha256': hashlib.sha256(ck.read_bytes()).hexdigest()}
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    finally:
        if store:
            save_logits(B1_CAL, store, crops, runs_dir)
    log(f'  {B1_CAL}: re-inferred {len(info)} frozen checkpoints in {gpu_s:.1f}s | DEC-41a GPU {clock.hours:.3f} h')
    return {'status': 'COMPLETED', 'store': store, 'crops': crops, 'train_store': train_store, 'train_info': info,
            'gpu_s': gpu_s, 'pi_u': None, 'steps': 0, 'seeds': list(seeds)}


def save_train_logits(arm: str, fold: str, seed: int, arrs: Mapping[str, np.ndarray], runs_dir: Path) -> None:
    """``runs_dir/train_oof/<arm>/<fold>_s<seed>.npz``: fold's own model on its 6 training frames (float32)."""
    od = runs_dir / 'train_oof' / arm
    od.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(od / f'{fold}_s{seed}.npz', **{fid: np.asarray(z, np.float32) for fid, z in arrs.items()})


def save_logits(arm: str, store: dict, crops: dict, runs_dir: Path) -> None:
    by_fid: dict[str, dict] = {}
    for (fold, seed, fid), z in store.items():
        by_fid.setdefault(fid, {})[f'logit_{fold}_s{seed}' if fid == DET05 else f'logit_s{seed}'] = z
    od = runs_dir / 'oof' / arm
    od.mkdir(parents=True, exist_ok=True)
    for fid, arrs in by_fid.items():
        np.savez_compressed(od / f'{fid}.npz', **arrs)
    cd = runs_dir / 'crops' / arm
    cd.mkdir(parents=True, exist_ok=True)
    by_c: dict[str, dict] = {}
    for (fold, seed, fid), (pre, post) in crops.items():
        for i, (a, b) in enumerate(zip(pre, post)):
            by_c.setdefault(fid, {})[f'pre_{fold}_s{seed}_g{i}'] = a
            by_c[fid][f'post_{fold}_s{seed}_g{i}'] = b
    for fid, arrs in by_c.items():
        np.savez_compressed(cd / f'{fid}.npz', **arrs)


def load_logits(arm: str, runs_dir: Path, seeds) -> tuple[dict, dict, dict]:
    folds = G['split']['tem_cv_folds']
    fold_of = {f: k for k, v in folds.items() for f in v['val']}
    store, crops, train_store = {}, {}, {}
    for fid in G['cv_frames']:
        z = np.load(runs_dir / 'oof' / arm / f'{fid}.npz')
        for s in seeds:
            store[(fold_of[fid], s, fid)] = z[f'logit_s{s}'].astype(np.float32)
        c = np.load(runs_dir / 'crops' / arm / f'{fid}.npz')
        n = len(G['plans'][fid])
        for s in seeds:
            k = fold_of[fid]
            crops[(k, s, fid)] = ([c[f'pre_{k}_s{s}_g{i}'] for i in range(n)], [c[f'post_{k}_s{s}_g{i}'] for i in range(n)])
    z = np.load(runs_dir / 'oof' / arm / f'{DET05}.npz')
    for k in sorted(folds):
        for s in seeds:
            store[(k, s, DET05)] = z[f'logit_{k}_s{s}'].astype(np.float32)
            t = np.load(runs_dir / 'train_oof' / arm / f'{k}_s{s}.npz')
            for fid in fold_train_ids(k):
                train_store[(k, s, fid)] = t[fid].astype(np.float32)
    return store, crops, train_store


# ================================================================================================ evaluation ==
def _rule_score_worker(key):
    seed, fold, fid, name = key
    z = G['ev_tl'][seed][fold][fid]
    rule = G['ev_rules'][name]
    return key, _eval_at_mask(fid, z >= PU.rule_logit_threshold(rule, z))


def _eval_at_mask(fid: str, mask: np.ndarray) -> dict:
    f = G['frames'][fid]
    cf = EM.REG.centerline_f1_nm(np.asarray(mask, bool), f['brush'], f['px'], tol_nm=50.0)
    return {'centerline_f1_50nm': float(cf['f1'] or 0.0), 'pred_fg_frac': float(np.mean(mask))}


def _full_eval_worker(key):
    mode, fold, seed = key
    ev, th = G['ev'], G['ev_thr'][key]
    val = list(G['split']['tem_cv_folds'][fold]['val'])
    rows, dist, fg, gaps = {}, {}, {}, []
    for fid in val + [DET05]:
        z = ev['logits'][(fold, seed, fid)]
        p = expit(z.astype(np.float64) - th[fid])
        rows[fid] = M1._eval_frame(p, fid)
        fg[fid] = float(np.mean(z >= th[fid]))
        if fid != DET05:
            dist[fid] = M2.distractor_counts(p, fid)
    for fid in val:
        pre, post = ev['crops'][(fold, seed, fid)]
        t = th[fid]
        gaps += [{**r, 'frame_id': fid, 'fold': fold, 'seed': seed} for r in M1._gap_records_from_crops(
            fid, [expit(a.astype(np.float64) - t) for a in pre], [expit(a.astype(np.float64) - t) for a in post])]
    return key, rows, gaps, dist, fg


def _f1(row) -> float:
    v = row['headline'].get('centerline_f1_50nm')
    return float(v) if v is not None else 0.0


def gate_metrics_of(rec: dict, rows_by_seed: dict, fg_by_seed: dict) -> dict:
    cv = G['cv_frames']
    seeds = sorted(rows_by_seed)
    mf = lambda key: float(np.mean([np.mean([float(rows_by_seed[s][f]['headline'].get(key) or 0.0) for f in cv])
                                    for s in seeds]))
    c = rec['cohort_tem8']
    return {'pred_fg_frac': float(np.mean([np.mean([fg_by_seed[s][f] for f in cv]) for s in seeds])),
            'centerline_f1_50nm': mf('centerline_f1_50nm'), 'cldice': mf('cldice'),
            'distractor_fp_pct': rec['distractor_fp']['distractor_fp_pct'],
            'false_bridge_rate': rec['headline'].get('false_bridge_rate'),
            'n_gaps_evaluable': c.get('n_gaps_evaluable'), 'n_gaps_inserted': c.get('n_gaps_inserted')}


def fold_cal_thresholds(cal: Mapping[str, Any], store: Mapping[tuple, np.ndarray], fold: str, seed) -> dict:
    """Exact (unrounded) logit thresholds of the ``fold_cal`` rule of ``(fold, seed)`` on the fold's validation frames
    and 05 (frame-level; also used for that frame's gap crops)."""
    rule = cal['per_seed'][str(seed)][fold]['rule']
    fids = list(G['split']['tem_cv_folds'][fold]['val']) + [DET05]
    return {fid: PU.rule_logit_threshold(rule, store[(fold, seed, fid)]) for fid in fids}


def evaluate_store(arm: str, store: dict, crops: dict, train_store: dict, workers: int) -> dict:
    """Fixed p >= 0.5 and zero-leakage ``fold_cal`` scoring of one arm's float32 logits (CPU only).

    ``fold_cal``: for each (seed, outer fold k) the rule is chosen on fold k's **own** model's logits of its 6 training
    frames (``train_store[(k, seed, fid)]``) and applied to fold k's 2 validation frames, Os80_IIb_05 and their gap
    crops; no fold-k validation label touches the model or the threshold (fix #1)."""
    folds = G['split']['tem_cv_folds']
    seeds = sorted({s for (_, s, _) in store})
    cv = G['cv_frames']
    tl = {s: {k: {fid: train_store[(k, s, fid)] for fid in fold_train_ids(k)} for k in sorted(folds)} for s in seeds}
    rules = PU.candidate_rules()
    G['ev_tl'], G['ev_rules'] = tl, {r['name']: r for r in rules}
    keys = [(s, k, fid, r['name']) for s in seeds for k in sorted(folds) for fid in fold_train_ids(k) for r in rules]
    ctx = mp.get_context('fork')
    with ctx.Pool(min(workers, len(keys))) as pool:
        pre = dict(pool.map(_rule_score_worker, keys, chunksize=2))
    cal = PU.calibrate_from_fold_train_logits(tl, _eval_at_mask, {k: list(v['val']) for k, v in folds.items()},
                                              precomputed=pre)
    thr = {}
    for k in sorted(folds):
        for s in seeds:
            fids = list(folds[k]['val']) + [DET05]
            thr[(CAL_MODE, k, s)] = fold_cal_thresholds(cal, store, k, s)
            thr[('fixed_p05', k, s)] = {fid: 0.0 for fid in fids}
            cal['per_seed'][str(s)][k]['val_logit_thresholds'] = {fid: r6(thr[(CAL_MODE, k, s)][fid]) for fid in fids}
    G['ev'], G['ev_thr'] = {'logits': store, 'crops': crops}, thr
    jobs = list(thr)
    with ctx.Pool(min(workers, len(jobs))) as pool:
        res = pool.map(_full_eval_worker, jobs)
    out = {}
    for mode in DECISION_MODES:
        rows_by_seed, gaps_by_seed, det05, dist, fg, fg05 = {}, {}, [], {}, {}, []
        for (m, fold, seed), rows, gaps, dd, ff in res:
            if m != mode:
                continue
            for fid, r in rows.items():
                if fid == DET05:
                    det05.append(r)
                    fg05.append(ff[fid])
                else:
                    rows_by_seed.setdefault(seed, {})[fid] = r
                    fg.setdefault(seed, {})[fid] = ff[fid]
            gaps_by_seed.setdefault(seed, []).extend(gaps)
            for fid, c in dd.items():
                dist.setdefault(f's{seed}', {})[fid] = c
        rec = M1.method_record(rows_by_seed, gaps_by_seed, arm_spec(arm)['role'])
        rec['detection_stress_05'] = {'note': 'Os80_IIb_05 scored by every (fold, seed) model (mean); detection stress '
                                              'only, never in any selection', **M1.frame_table({DET05: det05})[DET05],
                                      'pred_fg_frac': r6(np.mean(fg05))}
        rec['distractor_fp'] = M2.summarize_distractors(dist)
        rec['pred_fg_frac'] = {'macro_mean': r6(np.mean([np.mean([fg[s][f] for f in cv]) for s in fg])),
                               'per_frame': {f: r6(np.mean([fg[s][f] for s in fg])) for f in cv},
                               'per_seed': {str(s): r6(np.mean([fg[s][f] for f in cv])) for s in fg}}
        rec['gate_metrics'] = gate_metrics_of(rec, rows_by_seed, fg)
        rec['decision_rule'] = ('fixed p >= 0.5 (logit >= 0)' if mode == 'fixed_p05' else
                                'zero-leakage fold_cal rule per (seed, outer fold k): chosen on fold k\'s own model\'s '
                                'logits of its 6 training frames; applied to fold k\'s 2 validation frames, '
                                'Os80_IIb_05 and their gap crops (frame-level threshold)')
        out[mode] = rec
    cal_s = {'mode': CAL_MODE, 'leakage': cal['leakage'], 'n_infeasible_folds': cal['n_infeasible_folds'],
             'min_fg_frac': cal['min_fg_frac'], 'max_fg_frac': cal['max_fg_frac'],
             'target_fg_tiebreak': cal['target_fg_tiebreak'], 'n_candidate_rules': len(cal['rules']),
             'per_seed': cal['per_seed']}
    return {'fixed_p05': out['fixed_p05'], CAL_MODE: out[CAL_MODE], 'calibration': cal_s}


def drop_eval_state() -> None:
    for k in ('ev', 'ev_thr', 'ev_tl', 'ev_rules'):
        G.pop(k, None)


# ================================================================================================ decisions ==
def check_bar(m: Mapping[str, Any] | None, bar: Mapping[str, Any]) -> dict:
    """Two-sided density + recall + quality checks of one arm's gate metrics against one pre-registered bar."""
    if not m:
        return {'passes': False, 'checks': {'evaluated': False}}
    fg, f1, cl = m.get('pred_fg_frac'), m.get('centerline_f1_50nm'), m.get('cldice')
    fbr, ng, dfp = m.get('false_bridge_rate'), m.get('n_gaps_evaluable'), m.get('distractor_fp_pct')
    ck = {'fg_two_sided': fg is not None and bar['fg_min'] <= fg <= bar['fg_max'],
          'nonzero_recall_f1_gt_0': f1 is not None and f1 > 0,
          'f1_50': f1 is not None and f1 >= bar['f1_50_min'],
          'cldice': cl is not None and cl >= bar['cldice_min'],
          'fbr_evaluable_and_ok': fbr is not None and fbr <= bar['fbr_max'],
          'n_gaps_evaluable': ng is not None and ng >= bar['n_gaps_min']}
    if bar.get('distractor_fp_pct_max') is not None:
        ck['distractor_fp_pct'] = dfp is not None and dfp <= bar['distractor_fp_pct_max']
    ck = {k: bool(v) for k, v in ck.items()}
    return {'passes': all(ck.values()), 'checks': ck, 'failed': [k for k, v in ck.items() if not v]}


def evaluate_dec41a_gates(arm_metrics: Mapping[str, Mapping[str, Any] | None]) -> dict:
    """Pre-registered DEC-41a precedence over ``{arm: gate_metrics}`` (calibrated rule; ``None`` = not run)."""
    ran = {a: m for a, m in arm_metrics.items() if m}
    c2 = {a: check_bar(ran.get(a), GATES['C2_winning_bar']) for a in C2_ARMS if a in ran}
    c3 = check_bar(ran.get('C3_dense0_ablation'), GATES['C3_dense0_promotion_bar'])
    floor = {a: check_bar(m, GATES['minimum_floor']) for a, m in ran.items()}
    f1 = lambda a: ran[a].get('centerline_f1_50nm') or 0.0
    c2_pass = sorted([a for a, r in c2.items() if r['passes']], key=lambda a: (-f1(a), a))
    floor_pass = sorted([a for a, r in floor.items() if r['passes']], key=lambda a: (-f1(a), a))
    if c2_pass:
        sel, status, unlock = c2_pass[0], 'C2_WINNING_BAR', True
    elif c3['passes']:
        sel, status, unlock = 'C3_dense0_ablation', 'C3_DENSE0_PROMOTED_WITH_R5_CAVEATS', True
    elif floor_pass:
        sel, status, unlock = floor_pass[0], 'MINIMUM_FLOOR_ONLY', True
    else:
        sel, status, unlock = None, 'BELOW_FLOOR_HOLD_FOR_USER_BG', False
    return {'selected_dec41a_arm': sel, 'status': status, 'unlock_rd_m3': unlock,
            'c2_winning_bar': c2, 'c3_dense0_promotion_bar': c3, 'minimum_floor': floor,
            'c2_preferred_over_c3': True, 'bars': GATES, 'rule': GATE_DECISION_RULE,
            'r5_dense0_caveats': DENSE0_CAVEATS if sel == 'C3_dense0_ablation' else None}


def select_pi_u(cands: Mapping[float, Mapping[str, Mapping[str, Any]]]) -> dict:
    """``cands[pi] = {'fold_cal': gate_metrics, 'fixed_p05': gate_metrics}`` -> deterministic ``selected_pi_u``.

    Fix #3: a candidate is eligible ONLY if its calibrated (``fold_cal``) metrics satisfy the two-sided band
    ``0.005 <= pred_fg_frac <= 0.12`` and ``centerline_f1_50nm > 0``; ``fixed_p05`` metrics are reported as a
    diagnostic and can never nominate an out-of-band calibrated prior. Eligible candidates are ranked by ``fold_cal``
    F1@50 (ties -> ``PI_U_DEFAULT``); none eligible -> ``PI_U_DEFAULT``. Descriptive dev selection (disclosed)."""
    lo, hi = PI_U_BAND
    cal = {pi: (cands[pi].get(CAL_MODE) or {}) for pi in cands}
    fixed = {pi: (cands[pi].get('fixed_p05') or {}) for pi in cands}

    def ok(g):
        return g.get('pred_fg_frac') is not None and lo <= g['pred_fg_frac'] <= hi and (g.get('centerline_f1_50nm') or 0) > 0
    feas = sorted(pi for pi in cands if ok(cal[pi]))
    f1 = {pi: cal[pi].get('centerline_f1_50nm') or 0.0 for pi in cands}
    if not feas:
        sel, why = PI_U_DEFAULT, 'FALLBACK_DEFAULT_NONE_FEASIBLE'
    else:
        top = max(f1[pi] for pi in feas)
        best = [pi for pi in feas if abs(f1[pi] - top) <= 1e-12]
        sel = PI_U_DEFAULT if PI_U_DEFAULT in best else min(best)
        why = 'HIGHEST_CALIBRATED_F1_FEASIBLE' if len(best) == 1 else 'TIE_BREAK_DEFAULT'
    return {'selected_pi_u': sel, 'reason': why, 'eligibility_mode': CAL_MODE,
            'feasible': {str(k): CAL_MODE for k in feas},
            'calibrated_f1_50nm': {str(k): r6(v) for k, v in f1.items()},
            'calibrated_pred_fg_frac': {str(k): r6(cal[k].get('pred_fg_frac')) for k in cands},
            'fixed_p05_diagnostic': {str(k): {'pred_fg_frac': r6(fixed[k].get('pred_fg_frac')),
                                              'centerline_f1_50nm': r6(fixed[k].get('centerline_f1_50nm')),
                                              'would_pass_band': bool(ok(fixed[k])), 'used_for_eligibility': False}
                                     for k in cands},
            'rule': PI_U_RULE, 'band': list(PI_U_BAND), 'dev_selection_disclosure': PI_U_DISCLOSURE}


def defit_summary(arms_eval: Mapping[str, Mapping[str, Any]]) -> dict:
    """Per-arm and total ``n_defit_steps`` (optimiser updates in which the Kiryo defitting branch fired at least once)
    plus the per-nnPU-evaluation count (one per U-Net step, one per VFM microbatch)."""
    per = {}
    for arm, ev in arms_eval.items():
        ti = ev.get('train_info') or {}
        vals = {m: v.get('n_defit_steps') for m, v in ti.items() if v.get('n_defit_steps') is not None}
        if not vals:
            continue
        per[arm] = {'n_defit_steps': int(sum(vals.values())),
                    'n_defit_nnpu_evaluations': int(sum(v.get('n_defit_nnpu_evaluations', 0) for v in ti.values())),
                    'n_nnpu_evaluations': int(sum(v.get('n_nnpu_evaluations', 0) for v in ti.values())),
                    'n_updates': int(sum(v.get('steps', 0) for v in ti.values())), 'per_model': vals}
    return {'per_arm': per, 'total_n_defit_steps': int(sum(v['n_defit_steps'] for v in per.values())),
            'definition': 'optimiser updates whose nnPU risk took the Kiryo defitting branch (R_U^- - pi_u R_P^- < '
                          '-beta) in at least one nnPU evaluation; dense-0 / reference arms have none'}


def seed_majority_masks(arm: str, runs_dir: Path, seeds, cal: Mapping[str, Any] | None, mode: str,
                        fids=None) -> dict[str, np.ndarray]:
    """Per CV frame: majority (>= 0.5 of seeds) of the per-seed masks of ``mode`` read straight from the saved float32
    frame logits ``runs_dir/oof/<arm>/<fid>.npz`` (no crops / training-frame logits needed). ``fixed_p05``: logit >= 0;
    ``fold_cal``: the arm's stored rule of (seed, outer fold), exact threshold recomputed from the logits and checked
    against the stored (6-dp) ``val_logit_thresholds`` (integrity of the cache vs the logits; no threshold changes)."""
    fold_of = {f: k for k, v in G['split']['tem_cv_folds'].items() for f in v['val']}
    out = {}
    for fid in (G['cv_frames'] if fids is None else fids):
        k = fold_of[fid]
        with np.load(runs_dir / 'oof' / arm / f'{fid}.npz') as z:
            ms = []
            for s in seeds:
                lg = z[f'logit_s{s}'].astype(np.float32)
                if mode == 'fixed_p05':
                    t = 0.0
                elif mode == CAL_MODE:
                    c = cal['per_seed'][str(s)][k]
                    t = PU.rule_logit_threshold(c['rule'], lg)
                    stored = (c.get('val_logit_thresholds') or {}).get(fid)
                    if stored is not None and abs(float(t) - float(stored)) > 2e-6:
                        raise SystemExit(f'HARD STOP: {arm} {k} s{s} {fid}: recomputed fold_cal threshold {t} != '
                                         f'stored {stored}')
                else:
                    raise ValueError(mode)
                ms.append(lg >= t)
        out[fid] = np.mean(ms, axis=0) >= 0.5
    return out


def _consensus_masks(arm: str, runs_dir: Path, seeds, cal: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Per CV frame: majority (>= 0.5 of seeds) of the per-seed ``fold_cal`` masks (rules from the arm's stored
    ``calibration``; exact thresholds recomputed from the saved float32 logits)."""
    return seed_majority_masks(arm, runs_dir, seeds, cal, CAL_MODE)


UNKNOWN_REGIONS = ('C2_only', 'C3_only', 'both', 'bg_U')


def _unknown_frame_worker(fid):
    """Both decision rules of one CV frame (``G['u_masks'][mode][C2|C3][fid]``); the gradient is computed once."""
    from scipy import ndimage as ndi
    f = G['frames'][fid]
    u = (f['eroded'] == 255) & ~f['brush']
    mad = G['feats_gray'][fid][0].astype(np.float64)
    grad = ndi.gaussian_gradient_magnitude(mad, sigma=UNKNOWN_GRAD_SIGMA_NM / f['px'])
    n_u = int(u.sum())
    out = {}
    for mode, masks in G['u_masks'].items():
        c2, c3 = masks['C2'][fid], masks['C3'][fid]
        regions = {'C2_only': u & c2 & ~c3, 'C3_only': u & ~c2 & c3, 'both': u & c2 & c3, 'bg_U': u & ~c2 & ~c3}
        row = {'n_U_px': n_u}
        for name, m in regions.items():
            n = int(m.sum())
            row[name] = {'n_px': n, 'frac_of_U': (n / n_u) if n_u else None,
                         'mean_mad_intensity': float(mad[m].mean()) if n else None,
                         'mean_grad_mag_10nm': float(grad[m].mean()) if n else None}
        out[mode] = row
    return fid, out


def pool_unknown_rows(rows: Mapping[str, Mapping[str, Any]]) -> dict:
    """Pool per-frame U-region rows: pixel-weighted fractions / means, macro fractions, C2_only - bg_U deltas, and the
    total painted share of U per arm (``C2 = C2_only + both``, ``C3 = C3_only + both``; fraction and % of U)."""
    n_u = sum(r['n_U_px'] for r in rows.values())
    pooled = {}
    for name in UNKNOWN_REGIONS:
        n = sum(r[name]['n_px'] for r in rows.values())
        wmean = lambda key: (sum(r[name][key] * r[name]['n_px'] for r in rows.values() if r[name]['n_px']) / n
                             if n else None)
        pooled[name] = {'n_px': n, 'frac_of_U': r6(n / n_u) if n_u else None,
                        'pct_of_U': r6(100.0 * n / n_u) if n_u else None,
                        'macro_frac_of_U': r6(np.mean([r[name]['frac_of_U'] or 0.0 for r in rows.values()])),
                        'mean_mad_intensity': r6(wmean('mean_mad_intensity')),
                        'mean_grad_mag_10nm': r6(wmean('mean_grad_mag_10nm'))}
    c2o, bgu = pooled['C2_only'], pooled['bg_U']
    delta = lambda key: (r6(c2o[key] - bgu[key]) if c2o[key] is not None and bgu[key] is not None else None)
    share = {}
    for arm_c, own in (('C2', 'C2_only'), ('C3', 'C3_only')):
        n = pooled[own]['n_px'] + pooled['both']['n_px']
        share[arm_c] = {'n_px': n, 'frac_of_U': r6(n / n_u) if n_u else None,
                        'pct_of_U': r6(100.0 * n / n_u) if n_u else None}
    return {'n_U_px': n_u, 'pooled': pooled,
            'c2_only_minus_bg_U': {'mean_mad_intensity': delta('mean_mad_intensity'),
                                   'mean_grad_mag_10nm': delta('mean_grad_mag_10nm')},
            'painted_share_of_U': share,
            'per_frame': {fid: {'n_U_px': r['n_U_px'], **{k: {kk: r6(vv) if isinstance(vv, float) else vv
                                                              for kk, vv in r[k].items()}
                                                          for k in UNKNOWN_REGIONS}}
                          for fid, r in rows.items()}}


def unknown_region_diagnostic(runs_dir: Path, arms_eval: Mapping[str, Any], workers: int) -> dict:
    """Fix #6.3 (+ Addendum #6 dual rule): on unannotated tissue ``U = (target == 255) & ~brush`` of the 8 CV frames,
    compare the C2 (nnPU) and C3 (dense-0) seed-majority masks: fraction of U predicted foreground by C2 only / C3 only
    / both, each arm's total painted share of U, and mean MAD intensity + mean 10 nm Gaussian gradient magnitude in
    C2_only vs bg_U (does nnPU pick up darker, membrane-like structure that dense-0 suppresses?). Top-level keys use
    the ``fold_cal`` masks (unchanged contract); ``fixed_p05`` holds the same diagnostic for the p >= 0.5 masks.
    Descriptive dev diagnostic; no labels exist inside U."""
    pairs = (('C2', 'C2_dinov2b_lora_nnPU'), ('C3', 'C3_dense0_ablation'))
    G['u_masks'] = {mode: {c: seed_majority_masks(a, runs_dir, arms_eval[a]['seeds'], arms_eval[a]['calibration'],
                                                  mode) for c, a in pairs}
                    for mode in (CAL_MODE, 'fixed_p05')}
    try:
        with mp.get_context('fork').Pool(min(workers, len(G['cv_frames']))) as pool:
            res = dict(pool.map(_unknown_frame_worker, G['cv_frames']))
    finally:
        G.pop('u_masks', None)
    cal = pool_unknown_rows({fid: r[CAL_MODE] for fid, r in res.items()})
    fix = pool_unknown_rows({fid: r['fixed_p05'] for fid, r in res.items()})
    return {'definition': 'U = (eroded target == 255) & ~brush (unannotated tissue, the annotator\'s "unknown"); masks '
                          '= per-frame majority over seeds of each arm\'s fold_cal mask (top level) or p >= 0.5 mask '
                          '(fixed_p05 sub-dict); C2 = C2_dinov2b_lora_nnPU, C3 = C3_dense0_ablation; intensity = '
                          'frame-MAD-normalised grey (lower = darker); gradient = Gaussian gradient magnitude at sigma = '
                          f'{UNKNOWN_GRAD_SIGMA_NM:g} nm; painted share = (Cx_only + both) / U',
            'decision_rule': CAL_MODE, **cal,
            'fixed_p05': {'decision_rule': 'fixed_p05', **fix},
            'caveat': 'descriptive dev diagnostic: U carries no labels, so C2_only pixels are neither confirmed BM nor '
                      'confirmed false positives; darker / higher-gradient C2_only tissue is consistent with, not proof '
                      'of, faint membrane that dense-0 learns as background'}


def conditional_decisions(gm: Mapping[str, Mapping[str, Any] | None], dec41a_gpu_h: float) -> dict:
    budget_ok = dec41a_gpu_h <= CONDITIONAL_MAX_GPU_H
    l1 = gm.get('C1_L1_nnPU')
    grays = {a: gm.get(a) for a in ('C1_gray_nnPU_pi005', 'C1_gray_nnPU_pi025') if gm.get(a)}
    inband = lambda m: m is not None and 0.005 <= m['pred_fg_frac'] <= 0.12
    best_gray = max(grays, key=lambda a: grays[a]['centerline_f1_50nm']) if grays else None
    gain = (l1['centerline_f1_50nm'] - grays[best_gray]['centerline_f1_50nm']) if (l1 and best_gray) else None
    c2l1_ok = bool(gain is not None and gain >= 0.02 and inband(l1) and inband(grays[best_gray]))
    nnpu_ran = {a: gm[a] for a in NNPU_ARMS if gm.get(a)}
    teacher = max(nnpu_ran, key=lambda a: nnpu_ran[a]['centerline_f1_50nm']) if nnpu_ran else None
    t_fg = nnpu_ran[teacher]['pred_fg_frac'] if teacher else None
    teacher_ok = bool(t_fg is not None and 0.005 <= t_fg <= 0.10)
    out = {'dec41a_gpu_h_after_c1_c2_c3': r6(dec41a_gpu_h), 'conditional_budget_max_gpu_h': CONDITIONAL_MAX_GPU_H,
           'budget_ok': budget_ok,
           'C2_L1_dinov2b_lora_nnPU': {'l1_gain_vs_best_c1_gray_f1_50nm': r6(gain), 'best_c1_gray': best_gray,
                                       'condition_met': bool(budget_ok and c2l1_ok),
                                       'status': 'TRIGGERED' if (budget_ok and c2l1_ok) else 'SKIPPED_CONDITIONAL',
                                       'reason': None if (budget_ok and c2l1_ok) else
                                       ('DEC-41a GPU time > 1.75 h after C1 -> C2 -> C3' if not budget_ok else
                                        'C1_L1_nnPU did not beat the best C1_gray_nnPU by >= +0.02 F1@50 inside '
                                        '[0.005, 0.12] fg')},
           'B4b_semisup': {'teacher': teacher, 'teacher_pred_fg_frac': r6(t_fg), 'teacher_fg_ok': teacher_ok}}
    if not budget_ok:
        out['B4b_semisup'].update({'status': 'SKIPPED_CONDITIONAL', 'reason': 'DEC-41a GPU time > 1.75 h after '
                                   'C1 -> C2 -> C3 (no rd_m2_unlabelled_pool frame opened)'})
    elif not teacher_ok:
        out['B4b_semisup'].update({'status': 'SKIPPED_CONDITIONAL', 'reason': 'winning nnPU teacher outside '
                                   '0.005 <= pred_fg_frac <= 0.10 (no rd_m2_unlabelled_pool frame opened)'})
    else:
        out['B4b_semisup'].update({'status': 'DEFERRED_TRIGGER_MET_NOT_RUN', 'reason': 'budget and teacher density '
                                   'conditions met; the 0/78 saturation check and the student need the 26 pool frames '
                                   'and are deferred to RD-M3 planning (not run here, no pool frame opened)'})
    return out


# ================================================================================================ baselines ==
def frozen_baselines(workers: int) -> dict:
    """RD-M1 / RD-M2 reference rows (verbatim headline + distractor FP) and their pred_fg_frac at p >= 0.5."""
    s2 = json.loads((REPO / M2_SUMMARY).read_text(encoding='utf-8'))
    out = {}
    for name, sec in (('A1_eroded_L1', 'supervised_and_vfm_arms'), ('B1_L1geom', 'supervised_and_vfm_arms'),
                      ('frangi_dark_ridge', 'autonomous_b5_baselines'), ('rfs_4fold', 'autonomous_b5_baselines')):
        rec = s2[sec][name]
        dist = rec.get('distractor_fp') or rec.get('rd_m2_distractor_fp') or \
            (s2.get('controls', {}).get('distractor_fp', {}).get('methods', {}).get(name))
        out[name] = {'source': f'{M2_SUMMARY} {sec}.{name} (verbatim)', 'headline': rec['headline'],
                     'n_gaps_evaluable': rec.get('cohort_tem8', {}).get('n_gaps_evaluable'),
                     'distractor_fp_pct': (dist or {}).get('distractor_fp_pct'),
                     'collagen_fp_pct': (dist or {}).get('collagen_fp_pct'),
                     'membrane_fp_pct': (dist or {}).get('membrane_fp_pct')}
    fg = {}
    for name, keys in (('A1_eroded_L1', [f'prob_s{s}' for s in SEEDS]), ('B1_L1geom', [f'prob_s{s}' for s in SEEDS]),
                       ('rfs_4fold', ['prob'])):
        vals = []
        for k in keys:
            vals.append(np.mean([float(np.mean(np.load(REPO / M1.DEFAULT_RUNS / 'oof' / name / f'{f}.npz')[k]
                                               .astype(np.float32) >= 0.5)) for f in G['cv_frames']]))
        fg[name] = (float(np.mean(vals)), f'{M1.DEFAULT_RUNS}/oof/{name}/<frame>.npz (float16 prob >= 0.5)')
    with mp.get_context('fork').Pool(min(workers, 8)) as pool:
        fr = pool.map(_frangi_fg_worker, G['cv_frames'])
    fg['frangi_dark_ridge'] = (float(np.mean(fr)), 'recomputed: frozen nonai frangi_dark_ridge binary mask')
    for name, (v, src) in fg.items():
        out[name]['pred_fg_frac'] = r6(v)
        out[name]['pred_fg_frac_source'] = src
    return out


def _frangi_fg_worker(fid):
    f = G['frames'][fid]
    return float(np.mean(M1.classical_predict('frangi_dark_ridge', f['img'], f['px']) >= 0.5))


def _eval_row(method: str, supervision: str, rule: str, rec: dict, source: str, label: str | None = None) -> dict:
    g, h = rec['gate_metrics'], rec['headline']
    return {'method': method, 'label': label or f'{method} [{rule}]', 'supervision': supervision, 'decision_rule': rule,
            'split': 'dev (4-fold CV)', 'pred_fg_frac': r6(g['pred_fg_frac']),
            'centerline_f1_50nm': r6(g['centerline_f1_50nm']), 'centerline_f1_25nm': h['centerline_f1_25nm'],
            'cldice': r6(g['cldice']), 'ms_dice_10nm': h['ms_dice_10nm'], 'assd_nm': h['assd_nm'],
            'window_roc_auc_all': h['window_roc_auc_all'], 'window_roc_auc_nonblank': h['window_roc_auc_nonblank'],
            'shifted_null_fp_pct': h['shifted_null_fp_pct'], 'confirmed_bg_fp_rate': h['confirmed_bg_fp_rate'],
            'distractor_fp_pct': g['distractor_fp_pct'], 'collagen_fp_pct': rec['distractor_fp']['collagen_fp_pct'],
            'membrane_fp_pct': rec['distractor_fp']['membrane_fp_pct'], 'false_bridge_rate': g['false_bridge_rate'],
            'gap_recall': h['gap_recall'], 'n_gaps_evaluable': g['n_gaps_evaluable'], 'source': source}


B1_CAL_SUPERVISION = 'dense eroded_rim_255 + bg0, L1 (RD-M1 frozen ckpt, float32 re-inferred)'


def comparison_table(arms_eval: dict, baselines: dict, b1_cal: dict | None = None) -> list[dict]:
    rows = []
    sup = {'C1_gray_nnPU_pi005': 'nnPU (RD-02 preserving)', 'C1_gray_nnPU_pi025': 'nnPU (RD-02 preserving)',
           'C1_L1_nnPU': 'nnPU (RD-02 preserving)', 'C2_dinov2b_lora_nnPU': 'nnPU (RD-02 preserving)',
           'C2_L1_dinov2b_lora_nnPU': 'nnPU (RD-02 preserving)', 'C3_dense0_ablation': 'dense-0 (R-5 override)'}
    for arm, ev in arms_eval.items():
        if CAL_MODE not in ev:
            continue
        for mode in DECISION_MODES:
            rows.append(_eval_row(arm, sup[arm], mode, ev[mode], f'this run ({arm}, {mode})'))
    if b1_cal and CAL_MODE in b1_cal:
        for mode in DECISION_MODES:
            rows.append(_eval_row('B1_L1geom', B1_CAL_SUPERVISION, f'{mode}_float32', b1_cal[mode],
                                  f'this run ({B1_CAL}: frozen {B1_CKPT_DIR}/<fold>_s<seed>.pt, {mode})'))
    sup_b = {'A1_eroded_L1': 'dense eroded_rim_255 + bg0 (RD-M1)', 'B1_L1geom': 'dense eroded_rim_255 + bg0, L1 (RD-M1)',
             'frangi_dark_ridge': 'none (classical)', 'rfs_4fold': 'dense RFS (RD-M1)'}
    for name, b in baselines.items():
        h = b['headline']
        rows.append({'method': name, 'label': f'{name} [fixed_p05, frozen verbatim]', 'supervision': sup_b[name],
                     'decision_rule': 'fixed_p05', 'split': 'dev (4-fold CV)',
                     'pred_fg_frac': b['pred_fg_frac'], 'centerline_f1_50nm': h['centerline_f1_50nm'],
                     'centerline_f1_25nm': h['centerline_f1_25nm'], 'cldice': h['cldice'],
                     'ms_dice_10nm': h['ms_dice_10nm'], 'assd_nm': h['assd_nm'],
                     'window_roc_auc_all': h['window_roc_auc_all'], 'window_roc_auc_nonblank': h['window_roc_auc_nonblank'],
                     'shifted_null_fp_pct': h['shifted_null_fp_pct'], 'confirmed_bg_fp_rate': h['confirmed_bg_fp_rate'],
                     'distractor_fp_pct': b['distractor_fp_pct'], 'collagen_fp_pct': b['collagen_fp_pct'],
                     'membrane_fp_pct': b['membrane_fp_pct'], 'false_bridge_rate': h['false_bridge_rate'],
                     'gap_recall': h['gap_recall'], 'n_gaps_evaluable': b['n_gaps_evaluable'], 'source': b['source']})
    return rows


# ================================================================================================ guards ==
def protected_status() -> str | None:
    return M1.git('status', '--porcelain', '--', *PROTECTED_PATHS)


def read_ledger() -> dict:
    p = REPO / LEDGER
    return json.loads(p.read_text(encoding='utf-8')) if p.is_file() else {
        'schema_version': '1_11_rd_gpu_budget_ledger/v1', 'cap_gpu_hours': TOTAL_GPU_CAP_H, 'milestones': {}}


def prior_dec41a_record(led: Mapping[str, Any]) -> tuple[float, dict]:
    """GPU seconds and parts already recorded under ``RD-M2b-DEC41a`` (e.g. the aborted pre-patch attempt, 38.7 s)."""
    m = led.get('milestones', {}).get(LEDGER_KEY) or {}
    return float(m.get('gpu_wall_s') or 0.0), dict(m.get('parts_s') or {})


def fresh_clock(led: Mapping[str, Any], accumulate: bool) -> tuple[GpuClock, float, dict]:
    """Fix #5: a fresh full run starts the DEC-41a clock at the previously recorded DEC-41a seconds (cumulative hours
    never reset to zero; the cap applies to the cumulative total). Smoke runs start at zero and never touch the ledger."""
    prior_s, prior_parts = prior_dec41a_record(led) if accumulate else (0.0, {})
    parts = {'prior_dec41a_attempts': prior_s} if prior_s > 0 else {}
    return GpuClock(DEC41A_GPU_CAP_H, prior_s, parts), prior_s, prior_parts


def reconcile_resume_clock(prev: Mapping[str, Any], led: Mapping[str, Any],
                           cap_h: float = DEC41A_GPU_CAP_H) -> tuple[GpuClock, float, Any]:
    """R1 MUST_FIX 2: ``--resume`` clock reconciled monotonically against the authoritative ledger. A stale
    ``run_state.json`` whose ``gpu_s`` trails the recorded ``RD-M2b-DEC41a`` seconds (or whose parts drop recorded
    seconds) is rejected; cumulative GPU accounting can never roll back."""
    ledger_s, _ledger_parts = prior_dec41a_record(led)
    prev_s = float(prev.get('gpu_s') or 0.0)
    prev_parts = {k: float(v) for k, v in dict(prev.get('gpu_parts') or {}).items()}
    if prev_s + 0.1 < ledger_s:
        raise SystemExit(f'HARD STOP: --resume state gpu_s ({prev_s:.1f} s) trails gpu_budget_ledger.json {LEDGER_KEY} '
                         f'({ledger_s:.1f} s); monotonic accounting forbids rollback')
    if prev_parts:
        parts_s = sum(prev_parts.values())
        if abs(parts_s - prev_s) > 0.1 * len(prev_parts) or parts_s + 0.1 < ledger_s:
            raise SystemExit(f'HARD STOP: --resume state gpu_parts sum ({parts_s:.1f} s) is inconsistent with gpu_s '
                             f'({prev_s:.1f} s) / gpu_budget_ledger.json {LEDGER_KEY} ({ledger_s:.1f} s); monotonic '
                             'accounting forbids dropping recorded seconds')
    return (GpuClock(cap_h, max(prev_s, ledger_s), prev_parts), float(prev.get('prior_dec41a_s', 0.0)),
            prev.get('prior_dec41a_record'))


def write_ledger(clock: GpuClock, note: str, device_name: str, prior: Mapping[str, Any] | None = None) -> dict:
    led = read_ledger()
    old = led['milestones'].get(LEDGER_KEY) or {}
    existing_s = float(old.get('gpu_wall_s') or 0.0)
    existing_h = float(old.get('gpu_hours') or 0.0)
    if existing_s > clock.s + 0.1:
        raise SystemExit('HARD STOP: write_ledger would decrease recorded cumulative GPU seconds for RD-M2b-DEC41a')
    # within rounding tolerance: monotonic clamp so neither persisted field can ever decrease
    persisted_s = max(round(clock.s, 1), existing_s)
    persisted_h = max(round(clock.hours, 4), existing_h)
    before = {k: copy.deepcopy(v) for k, v in led['milestones'].items() if k != LEDGER_KEY}
    entry = {
        'gpu_hours': persisted_h, 'gpu_wall_s': persisted_s, 'cap_gpu_hours': DEC41A_GPU_CAP_H,
        'device': device_name, 'parts_s': {k: round(v, 1) for k, v in sorted(clock.parts.items())},
        'measure': 'torch.cuda.synchronize()-bracketed wall time of every (fold, seed) model: training + float32 '
                   'OOF / 05 / gap-crop / own-training-frame inference, plus the frozen B1_L1geom float32 '
                   're-inference (CPU evaluation and the off-clock L1 null bank excluded); cumulative over every '
                   'DEC-41a attempt', 'note': note}
    if prior:
        entry['prior_dec41a_attempts'] = dict(prior)
    led['milestones'][LEDGER_KEY] = entry
    led['total_gpu_hours'] = round(sum(m['gpu_hours'] for m in led['milestones'].values()), 4)
    if {k: v for k, v in led['milestones'].items() if k != LEDGER_KEY} != before:
        raise SystemExit('HARD STOP: ledger update would alter prior milestones')
    M1.write_json(REPO / LEDGER, led)
    return led


def save_state(runs_dir: Path, state: dict) -> None:
    M1.write_json(runs_dir / 'run_state.json', state)


# ======================================================================================== Addendum #6 (DEC-41b) ==
DATASET_ATTRIBUTION = 'Os80_IIb (CC-BY-4.0, Charite & HU Berlin, NOMAD NE1mfyAZTMGXYMzBg_bhCQ)'
ANNOTATOR_CLARIFICATION = 'official Challenge 1.11 annotator clarification, 2026-12-16'
REPORT_CACHE_SCHEMA = 'bm_1_11_rd_m2b_report_frame_cache/v1'
REPORT_CACHE_NAME = 'report_frame_cache.json'
C2_ARM, C3_ARM = 'C2_dinov2b_lora_nnPU', 'C3_dense0_ablation'
_PY = '~/.venvs/mic_toolcards/bin/python scripts/bm_1_11_m2b_dec41a.py'
REPLAY = {
    'full_run': f'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True {_PY} --workers 24',
    'eval_only': f'{_PY} --eval-only --workers 24',
    'refresh_report': f'{_PY} --refresh-report --workers 24',
    'export_figures': f'{_PY} --refresh-report --export-figures --workers 24',
    'export_figures_standalone': f'{_PY} --export-figures --workers 24',
    'notes': 'full_run trains on GPU (cumulative DEC-41a ledger); --eval-only re-scores the saved float32 logits on CPU '
             '(no training, no threshold change); --refresh-report rebuilds summary_m2b.json + NOTES.md from '
             'run_state.json + eval/<arm>.json (+ the fingerprinted eval/report_frame_cache.json) on CPU; '
             '--export-figures writes metadata-stripped PNGs from saved OOF / crop .npz logits only (no checkpoint '
             'is loaded). None of the CPU modes touches the GPU ledger.'}
MODEL_BILLING_ATTRIBUTION = {
    'scope': 'non-secret agent / model routing provenance for DEC-41a / DEC-41b; no API keys, tokens, e-mail '
             'addresses or personal names are recorded',
    'author_and_patch_routing': {
        'dec41b_patch_completion_pre_reset': {'model': 'claude-opus-5-5', 'route': 'ClaudeAPI01',
                                              'authorization': 'U-3 authorized API fallback'},
        'post_run_enrichment': {'models': ['claude-fable-5-2', 'claude-opus-5-5'],
                                'router': 'runs/shared_claude_router/claude_router.py',
                                'route_order': 'tier1_oauth checked first'}},
    'secrets_recorded': {'api_keys': 0, 'tokens': 0, 'emails': 0},
    'gpu_attribution': f'all DEC-41a GPU time is under ledger key {LEDGER_KEY}; report refresh and figure export are '
                       'CPU-only and add 0 GPU-h'}
REVIEW_DIR = 'runs/1_11_rd/reviews'
REVIEW_GLOB = 'rd_m2b_r[0-9]_*.md'
REVIEW_ROUTING_POLICY = ('read-only blind review via `codex exec -m gpt-6.3-astra -s read-only` (RT-3 / RT-4), or the '
                         'disclosed `claude-opus-5-5` fallback (DEC-34); the policy is not evidence of which reviewer ran')
_MODEL_ID_RE = re.compile(r'\b(gpt-\d+(?:\.\d+)?-[a-z0-9]+|claude-[a-z]+-\d+-\d+)\b')
_VERDICT_RE = re.compile(r'VERDICT\s*:\s*\**\s*([A-Z_]+)')
_REVIEWER_DECL_RE = re.compile(r'^\W*(reviewer(\s+model)?|review\s+model|model)\W*:', re.IGNORECASE)
# Addendum #8: an ``R-4`` / ``R-2 / R-4`` attribution header line (at line start) may declare the review harness
_HARNESS_ATTR_RE = re.compile(r'^\W*(?:R-\d+\s*/\s*)?R-4(?:\s+attribution)?\b')
_CODEX_HARNESS_RE = re.compile(r'Codex session|Direct Codex review|OpenAI Codex')
DECLARED_MODEL_NOTE = ('reviewer_model_declared_in_file remains null unless the markdown file itself declares a model ID '
                       'on an attribution header (codex exec -o saves final markdown without CLI header banners); CLI '
                       'runs invoked codex exec -m gpt-6.3-astra.')


def scan_blind_reviews(review_dir: Path | None = None) -> dict:
    """R1 SHOULD_FIX 4: blind-review provenance from the round files actually on disk (never a hard-coded identity).
    Records per round the file, its sha256, the filename reviewer tag, any model id the file itself declares, the
    verdict line and the in-file R-4 attribution sentence; identity is never marked independently verified."""
    rd = Path(review_dir) if review_dir is not None else REPO / REVIEW_DIR
    rounds = []
    for p in sorted(rd.glob(REVIEW_GLOB)) if rd.is_dir() else []:
        m = re.fullmatch(r'rd_m2b_r(\d)_(.+)\.md', p.name)
        if not m:
            continue
        text = p.read_text(encoding='utf-8', errors='replace')
        # a model id counts only when the file declares it on an attribution / reviewer header line (a model id quoted
        # inside a finding body is not a declaration of who reviewed)
        decl = [ln for ln in text.splitlines() if 'R-4 attribution' in ln or _REVIEWER_DECL_RE.match(ln)]
        mid = next((mm for mm in (_MODEL_ID_RE.search(ln) for ln in decl) if mm), None)
        ver = _VERDICT_RE.findall(text)
        attr = next((ln for ln in text.splitlines() if 'R-4 attribution' in ln), None)
        if attr:
            attr = re.sub(r'[*`]', '', attr).split(':', 1)[-1].strip().replace('@', '(at)')[:240]
        # harness (not model) declared on an R-4 / R-2 / R-4 attribution header inside the file itself
        harness_lines = [ln for ln in text.splitlines() if 'R-4 attribution' in ln or _HARNESS_ATTR_RE.match(ln)]
        harness = 'Codex' if any(_CODEX_HARNESS_RE.search(ln) for ln in harness_lines) else None
        rounds.append({'round': int(m.group(1)), 'file': f'{REVIEW_DIR}/{p.name}' if review_dir is None else p.name,
                       'sha256': _sha256_file(p), 'reviewer_tag_from_filename': m.group(2),
                       'reviewer_model_declared_in_file': mid.group(1) if mid else None,
                       'reviewer_harness_declared_in_file': harness, 'declared_model_note': DECLARED_MODEL_NOTE,
                       'verdict': ver[-1] if ver else None, 'self_attribution': attr,
                       'identity_independently_verified': False})
    rounds.sort(key=lambda r: (r['round'], r['file']))
    return {'routing_policy': REVIEW_ROUTING_POLICY, 'review_glob': f'{REVIEW_DIR}/{REVIEW_GLOB}',
            'provenance_mode': 'artifact_scanned', 'rounds_observed_at_report_time': rounds,
            'status': 'rounds_recorded_on_disk' if rounds else 'pending_or_unrecorded_at_run_time'}


def model_billing_attribution(review_dir: Path | None = None) -> dict:
    """Author / patch routing (fixed, non-secret) separated from the artifact-scanned blind-review provenance."""
    return {**copy.deepcopy(MODEL_BILLING_ATTRIBUTION), 'blind_review_provenance': scan_blind_reviews(review_dir)}


def forbidden_dependencies_record(persisted: Mapping[str, Any] | None) -> dict:
    """R1 SHOULD_FIX 3: the producing run's persisted ``forbidden_dependencies_absent`` (verbatim, so a recorded
    ``False`` stays ``False``), or an explicit not-persisted marker; never the current process's ``sys.modules``."""
    if isinstance(persisted, Mapping) and persisted:
        return {str(k): bool(v) for k, v in persisted.items()}
    return {'observed_at_producing_run': False, 'status': 'not_persisted_in_prior_run_state'}
SHARED_GAP_NOTE = ('gaps keyed by (seed, frame_id, gap_index) in fixed_p05 and fold_cal gap_insertion_records; fbr = '
                   'bridged / evaluable pooled over records (the headline false_bridge_rate is a per-seed mean, so it '
                   'can differ slightly); shared_evaluable = evaluable under both rules (same gaps, same models); '
                   'dropped_by_fold_cal = evaluable only under fixed_p05; gained_by_fold_cal = evaluable only under '
                   'fold_cal. A lower fold_cal FBR on shared_evaluable means the drop is not just attrition of harder '
                   'gaps')


def json_safe(obj):
    """JSON-serialisable copy for ``splits.canonical_json_bytes`` (``allow_nan=False``): numpy scalars / arrays to Python,
    non-finite floats to ``None``, tuples to lists, keys to str."""
    if isinstance(obj, Mapping):
        return {k if isinstance(k, str) else str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    return obj


def _rate(b: int, n: int):
    return r6(b / n) if n else None


def _gap_key(r: Mapping[str, Any]) -> tuple[int, str, int]:
    return int(r['seed']), str(r['frame_id']), int(r['gap_index'])


def shared_gap_fbr_analysis(fixed_recs, cal_recs) -> dict:
    """Separate a ``fold_cal`` false-bridge-rate change into the change on gaps evaluable under BOTH rules and the
    attrition (gaps evaluable only under ``fixed_p05``) / gain (only under ``fold_cal``)."""
    fx = {_gap_key(r): r for r in fixed_recs}
    ca = {_gap_key(r): r for r in cal_recs}
    if len(fx) != len(fixed_recs) or len(ca) != len(cal_recs):
        raise ValueError('duplicate (seed, frame_id, gap_index) gap record')
    ev_f = {k for k, r in fx.items() if r['evaluable']}
    ev_c = {k for k, r in ca.items() if r['evaluable']}
    shared, dropped, gained = ev_f & ev_c, ev_f - ev_c, ev_c - ev_f
    nb = lambda d, keys: sum(bool(d[k]['bridged']) for k in keys)

    def mode_block(d):
        ev = [k for k, r in d.items() if r['evaluable']]
        b = nb(d, ev)
        return {'bridged': b, 'evaluable': len(ev), 'total': len(d), 'fbr': _rate(b, len(ev)),
                'bridged_all_inserted': sum(bool(r['bridged']) for r in d.values())}

    def shared_block(keys):
        n, bf, bc = len(keys), nb(fx, keys), nb(ca, keys)
        ff, fc = _rate(bf, n), _rate(bc, n)
        return {'count': n, 'fixed_p05_bridged': bf, 'fixed_p05_fbr': ff, 'fold_cal_bridged': bc, 'fold_cal_fbr': fc,
                'delta_fbr': r6(fc - ff) if ff is not None and fc is not None else None}

    seeds = sorted({k[0] for k in set(fx) | set(ca)})
    sh = shared_block(shared)
    sh['per_seed'] = {str(s): shared_block({k for k in shared if k[0] == s}) for s in seeds}
    sh['bridged_keys'] = {'fixed_p05': [list(k) for k in sorted(k for k in shared if fx[k]['bridged'])],
                          CAL_MODE: [list(k) for k in sorted(k for k in shared if ca[k]['bridged'])]}
    return {'fixed_p05': mode_block(fx), CAL_MODE: mode_block(ca), 'shared_evaluable': sh,
            'dropped_by_fold_cal': {'count': len(dropped), 'fixed_p05_bridged': nb(fx, dropped),
                                    'fixed_p05_fbr': _rate(nb(fx, dropped), len(dropped))},
            'gained_by_fold_cal': {'count': len(gained), 'fold_cal_bridged': nb(ca, gained),
                                   'fold_cal_fbr': _rate(nb(ca, gained), len(gained))},
            'n_keys_in_one_mode_only': len(set(fx) ^ set(ca)),
            'fbr_drop_holds_on_shared_subset': (sh['delta_fbr'] < 0) if sh['delta_fbr'] is not None else None}


def completed_arms(arms_eval: Mapping[str, Any], b1_eval: Mapping[str, Any] | None) -> dict:
    """``B1_L1geom_cal`` first, then every completed DEC-41a arm (both decision modes present)."""
    out = {B1_CAL: b1_eval} if b1_eval and CAL_MODE in b1_eval else {}
    out.update({a: ev for a, ev in arms_eval.items() if CAL_MODE in ev and 'fixed_p05' in ev})
    return out


def shared_gap_fbr_check(arms: Mapping[str, Any]) -> dict:
    return {a: shared_gap_fbr_analysis(ev['fixed_p05']['gap_insertion_records'], ev[CAL_MODE]['gap_insertion_records'])
            for a, ev in arms.items()}


def calibration_rule_summary(cal: Mapping[str, Any], mode: str = CAL_MODE) -> dict:
    """Rule usage over the (seed, outer fold) pairs of an arm's stored calibration; ``fixed_p05`` is global@0.5
    everywhere by definition."""
    pairs = [v for per in cal['per_seed'].values() for v in per.values()]
    if mode == 'fixed_p05':
        return {'n_infeasible_folds': 0, 'n_folds_total': len(pairs), 'n_global_rules': len(pairs),
                'n_quantile_rules': 0, 'rules_used': {'global@0.5': len(pairs)}, 'note': 'fixed p >= 0.5, no rule search'}
    names: dict[str, int] = {}
    for v in pairs:
        names[v['rule']['name']] = names.get(v['rule']['name'], 0) + 1
    return {'n_infeasible_folds': int(cal.get('n_infeasible_folds') or 0), 'n_folds_total': len(pairs),
            'n_global_rules': sum(v['rule']['kind'] == 'global' for v in pairs),
            'n_quantile_rules': sum(v['rule']['kind'] == 'q_full' for v in pairs),
            'n_infeasible_recounted': sum(v.get('status') == 'INFEASIBLE' for v in pairs),
            'rules_used': dict(sorted(names.items()))}


def arm_spread_block(rec: Mapping[str, Any], cal: Mapping[str, Any], mode: str, seeds) -> dict:
    prc = rec['per_replicate_cohort']
    f1 = {str(s): prc[str(s)]['mean_centerline_f1_50nm'] for s in seeds}
    vals = [float(v) for v in f1.values() if v is not None]
    gaps = rec['gap_insertion_records']
    per_seed_gaps = {}
    for s in seeds:
        rs = [g for g in gaps if int(g['seed']) == int(s)]
        ev = [g for g in rs if g['evaluable']]
        b = sum(bool(g['bridged']) for g in ev)
        per_seed_gaps[str(s)] = {'evaluable': len(ev), 'inserted': len(rs), 'bridged': b, 'fbr': _rate(b, len(ev))}
    ev = [g for g in gaps if g['evaluable']]
    pf = {fid: float(r['headline'].get('centerline_f1_50nm') or 0.0) for fid, r in rec['per_frame'].items()}
    lo = min(pf, key=pf.get) if pf else None
    d05 = rec['detection_stress_05']
    return {'per_seed_f1_50nm': f1, 'seed_f1_50nm_sd': r6(np.std(vals, ddof=1)) if len(vals) >= 2 else None,
            'per_seed_f1_source': 'per_replicate_cohort[seed].mean_centerline_f1_50nm (8 CV frames)',
            'per_seed_gaps': per_seed_gaps,
            'raw_bridged_evaluable_total': {'bridged_eval': sum(bool(g['bridged']) for g in ev), 'evaluable': len(ev),
                                            'bridged_all': sum(bool(g['bridged']) for g in gaps),
                                            'total_inserted': len(gaps)},
            'per_frame_min_f1_50nm': r6(pf[lo]) if lo else None, 'per_frame_min_id': lo,
            'per_frame_max_f1_50nm': r6(max(pf.values())) if pf else None,
            'detection_stress_05': {'centerline_f1_50nm': d05['headline'].get('centerline_f1_50nm'),
                                    'cldice': d05['headline'].get('cldice'), 'pred_fg_frac': d05.get('pred_fg_frac')},
            'calibration_rule_summary': calibration_rule_summary(cal, mode)}


def arm_spread_diagnostics(arms: Mapping[str, Any]) -> dict:
    return {a: {mode: arm_spread_block(ev[mode], ev['calibration'], mode, ev.get('seeds') or SEEDS)
                for mode in DECISION_MODES} for a, ev in arms.items()}


# ---- frame-derived report inputs (cached so --refresh-report never re-opens the 9 frames) ----
def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def report_cache_fingerprint(split_sha: str, arms_eval: Mapping[str, Any]) -> str:
    """Everything the frame-derived report inputs depend on besides the frozen frames / logits themselves: split, the
    RD-M1 / RD-M2 summaries, the gradient sigma and the C2 / C3 calibrations (their masks feed the U diagnostic)."""
    payload = {'schema': REPORT_CACHE_SCHEMA, 'split_sha256': split_sha, 'grad_sigma_nm': UNKNOWN_GRAD_SIGMA_NM,
               'm1_summary_sha256': _sha256_file(REPO / M1_SUMMARY), 'm2_summary_sha256': _sha256_file(REPO / M2_SUMMARY),
               'unknown_arms': {a: {'seeds': arms_eval[a]['seeds'], 'calibration': arms_eval[a]['calibration']}
                                for a in (C2_ARM, C3_ARM) if a in arms_eval}}
    return hashlib.sha256(splits.canonical_json_bytes(json_safe(payload))).hexdigest()


def build_report_frame_inputs(runs_dir: Path, arms_eval: Mapping[str, Any], workers: int, split: dict,
                              bg_manifest: dict, gap_plan_info: dict, fingerprint: str, command: str,
                              gap_plan_source: str) -> dict:
    """Frame-derived report inputs (needs ``G['frames']``, ``G['feats_gray']``, ``G['nonai']``): the unknown-region
    diagnostic, the frozen-baseline rows and the observed frame-read ledger."""
    if C2_ARM in arms_eval and C3_ARM in arms_eval:
        unknown = unknown_region_diagnostic(runs_dir, arms_eval, workers)
        unknown['status'] = 'COMPUTED'
    else:
        unknown = {'status': 'NOT_COMPUTED', 'reason': 'needs both C2_dinov2b_lora_nnPU and C3_dense0_ablation completed'}
    baselines = frozen_baselines(workers)
    ver = M2.ledger_report(split, [], bg_manifest)
    return json_safe({'schema': REPORT_CACHE_SCHEMA, 'fingerprint': fingerprint, 'built_by_command': command,
                      'gap_plan_info': gap_plan_info, 'gap_plan_info_source': gap_plan_source, 'ledger_report': ver,
                      'frozen_baselines': baselines, 'unknown_region_c2_vs_c3_diagnostic': unknown})


def write_report_cache(runs_dir: Path, fi: Mapping[str, Any]) -> None:
    M1.write_json(runs_dir / 'eval' / REPORT_CACHE_NAME, json_safe(fi))


def load_or_build_report_frame_inputs(runs_dir: Path, sp: dict, arms_eval: Mapping[str, Any], workers: int,
                                      command: str) -> tuple[dict, dict]:
    """Fast path: the fingerprinted cache. Slow path (absent / stale cache, one-off): open the 9 reviewed frames through
    the audited ledger, rebuild the inputs and write the cache. Never re-scores, retrains or re-thresholds."""
    p = runs_dir / 'eval' / REPORT_CACHE_NAME
    fp = report_cache_fingerprint(sp['sha256'], arms_eval)
    reason = 'absent'
    if p.is_file():
        c = json.loads(p.read_text(encoding='utf-8'))
        if c.get('schema') == REPORT_CACHE_SCHEMA and c.get('fingerprint') == fp:
            return c, {'used_cache': True, 'path': splits.rel(p, REPO), 'fingerprint': fp,
                       'built_by_command': c.get('built_by_command'),
                       'note': 'frames_read / opened_paths_verified / frozen_baselines / unknown-region diagnostic come '
                               'from the invocation that built this cache (no frame re-opened by the refresh)'}
        reason = 'stale fingerprint'
    log(f'report frame cache {reason}: one-off rebuild (opens the 9 reviewed frames through the audited ledger)')
    bg_manifest = json.loads((REPO / M1.BG_MANIFEST).read_text(encoding='utf-8'))
    frames = M1.load_frames(sp['split'], bg_manifest)
    G['frames'] = frames
    G['nonai'] = load_script_module('mic_1_11_nonai_benchmark')
    G['feats_gray'] = {f: FL.mad_normalize(frames[f]['img'], stats=frames[f]['norm_stats'])[None] for f in frames}
    m1s = json.loads((REPO / M1_SUMMARY).read_text(encoding='utf-8'))
    fi = build_report_frame_inputs(runs_dir, arms_eval, workers, sp['split'], bg_manifest, m1s['gap_plan_info'], fp,
                                   command, f'{M1_SUMMARY} gap_plan_info (shared plans; identity checked by every '
                                   'full / --eval-only run)')
    write_report_cache(runs_dir, fi)
    return fi, {'used_cache': False, 'rebuilt_reason': reason, 'path': splits.rel(p, REPO), 'fingerprint': fp,
                'built_by_command': command}


# ---- Addendum #8: descriptive dev C2 vs C3 at matched foreground (0 GPU-h; saved float32 logits only) ----
MATCHED_FG_SCHEMA = 'bm_1_11_rd_m2b_matched_fg_c2_c3/v1'
MATCHED_FG_NAME = 'matched_fg_c2_c3.json'
MATCHED_FG_TOL = 1e-4
MATCHED_FG_FIXED_TARGETS = (('matched_2p0pct', 0.020),)
MATCHED_FG_DISCLOSURE = (
    'B-2 / B-3: post-hoc descriptive dev comparison of C2_dinov2b_lora_nnPU vs C3_dense0_ablation at matched '
    'foreground to isolate nnPU vs dense-0 quality independent of the operating threshold; targets pre-specified before '
    'computing (c2_fold_cal_fg = C2 fold_cal gate pred_fg_frac, matched_2p0pct = 0.020); does NOT alter fold_cal, '
    'fixed_p05, dec41a_gates, selected_dec41a_arm or unlock_rd_m3; dev CV only, never held-out or fresh')
MATCHED_FG_METHOD = (
    'per (arm, seed, target): ONE global logit threshold = the k-th largest value (np.partition, all pixels, '
    'k = round(target * N)) of the stacked float32 OOF logits of the 8 CV frames (each from its own outer-fold model), '
    'applied unchanged to those 8 frames and their gap crops (no per-frame quantile); Os80_IIb_05 excluded; metrics '
    'via M1._eval_frame / M2.distractor_counts / M1._gap_records_from_crops and gate_metrics_of (seed mean of the '
    '8-frame macro mean); |pooled fg - target| <= 1e-4 is checked per (arm, seed)')
MATCHED_FG_KEYS = ('pred_fg_frac', 'centerline_f1_50nm', 'centerline_recall_50nm', 'centerline_precision_50nm',
                   'cldice', 'ms_dice_10nm', 'assd_nm', 'shifted_null_fp_pct', 'distractor_fp_pct',
                   'false_bridge_rate', 'gap_recall', 'n_gaps_evaluable', 'n_gaps_inserted')


def matched_fg_global_threshold(arrays, target_fg: float, tol: float = MATCHED_FG_TOL) -> dict:
    """ONE scalar logit threshold over the pooled pixels of ``arrays`` (exact, NumPy only): the k-th largest pooled
    value with ``k = round(target_fg * N)``, so ``z >= threshold`` selects exactly ``k`` of ``N`` pooled pixels barring
    ties; the realised pooled / per-array foreground and ``|pooled - target| <= tol`` are reported."""
    arrs = [np.asarray(a, np.float32) for a in arrays]
    pooled = np.concatenate([a.ravel() for a in arrs])
    n = int(pooled.size)
    k = min(n, max(1, int(round(float(target_fg) * n))))
    thr = np.float32(np.partition(pooled, n - k)[n - k])
    n_fg = int(np.count_nonzero(pooled >= thr))
    del pooled
    per = [float(np.count_nonzero(a >= thr) / a.size) for a in arrs]
    actual = n_fg / n
    err = abs(actual - float(target_fg))
    return {'threshold': float(thr), 'target_fg': float(target_fg), 'pooled_fg': actual, 'macro_fg': float(np.mean(per)),
            'per_array_fg': per, 'n_px': n, 'k': k, 'n_fg_px': n_fg, 'abs_err': err, 'fg_match_ok': bool(err <= tol)}


def _matched_fg_worker(key):
    arm, seed, tname = key
    mf = G['mfg']
    thr = mf['thr'][key]
    th32 = np.float32(thr)
    rows, dist, fg, gaps = {}, {}, {}, []
    for fid in G['cv_frames']:
        z = mf['logits'][(arm, seed, fid)]
        p = expit(z.astype(np.float64) - thr)
        rows[fid] = M1._eval_frame(p, fid)
        fg[fid] = float(np.mean(z >= th32))
        dist[fid] = M2.distractor_counts(p, fid)
        pre, post = mf['crops'][(arm, seed, fid)]
        gaps += [{**r, 'frame_id': fid, 'seed': seed} for r in M1._gap_records_from_crops(
            fid, [expit(a.astype(np.float64) - thr) for a in pre], [expit(a.astype(np.float64) - thr) for a in post])]
    return key, rows, gaps, dist, fg


def _diag_mean(rows_by_seed: Mapping[Any, Mapping[str, Any]], key: str):
    vals = [np.nanmean([np.nan if r['diagnostics'].get(key) is None else float(r['diagnostics'][key])
                        for r in rows.values()]) for rows in rows_by_seed.values()]
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else None


def matched_fg_targets(arms_eval: Mapping[str, Any]) -> dict[str, float]:
    return {'c2_fold_cal_fg': float(arms_eval[C2_ARM][CAL_MODE]['gate_metrics']['pred_fg_frac']),
            **{k: float(v) for k, v in MATCHED_FG_FIXED_TARGETS}}


def matched_fg_seeds(arms_eval: Mapping[str, Any]) -> list[int]:
    return sorted(set(arms_eval[C2_ARM].get('seeds') or SEEDS) & set(arms_eval[C3_ARM].get('seeds') or SEEDS))


def matched_fg_fingerprint(split_sha: str, arms_eval: Mapping[str, Any], runs_dir: Path) -> tuple[str, dict]:
    """split + C2 / C3 OOF and gap-crop .npz (size, mtime_ns) + the pre-specified targets + seeds (no file is read)."""
    files = {}
    for arm in (C2_ARM, C3_ARM):
        for sub in ('oof', 'crops'):
            for fid in G['cv_frames']:
                st = (runs_dir / sub / arm / f'{fid}.npz').stat()
                files[f'{sub}/{arm}/{fid}.npz'] = [int(st.st_size), int(st.st_mtime_ns)]
    payload = {'schema': MATCHED_FG_SCHEMA, 'split_sha256': split_sha, 'targets': matched_fg_targets(arms_eval),
               'seeds': matched_fg_seeds(arms_eval), 'cv_frames': list(G['cv_frames']), 'tol': MATCHED_FG_TOL,
               'files_size_mtime_ns': files}
    return hashlib.sha256(splits.canonical_json_bytes(json_safe(payload))).hexdigest(), payload


def _ensure_metric_frame_state(sp: dict, workers: int) -> None:
    """Frames / geometry / gap plans / distractor sites for the metric helpers, built only when absent (slow path)."""
    split = sp['split']
    ctx = mp.get_context('fork')
    if 'frames' not in G:
        bg_manifest = json.loads((REPO / M1.BG_MANIFEST).read_text(encoding='utf-8'))
        G['frames'] = M1.load_frames(split, bg_manifest)
    G.setdefault('nonai', load_script_module('mic_1_11_nonai_benchmark'))
    if 'geom' not in G or 'plans' not in G:
        with ctx.Pool(min(workers, len(G['frames']))) as pool:
            res = pool.map(M1._geom_worker, list(G['frames']))
        G['geom'] = {fid: g for fid, g, _, _ in res}
        G['plans'] = {fid: p for fid, _, p, _ in res if fid != DET05}
        m1s = json.loads((REPO / M1_SUMMARY).read_text(encoding='utf-8'))
        if json.loads(json.dumps({fid: i for fid, _, _, i in res if i is not None})) != m1s['gap_plan_info']:
            raise SystemExit('HARD STOP: gap-insertion plans differ from RD-M1 (shared plans required)')
    if 'distractors' not in G:
        with ctx.Pool(min(workers, len(G['cv_frames']))) as pool:
            G['distractors'] = dict(pool.map(M2._distractor_worker, G['cv_frames']))


def build_matched_fg(runs_dir: Path, arms_eval: Mapping[str, Any], workers: int) -> dict:
    """C2 vs C3 at matched pooled foreground from the saved float32 CV OOF + gap-crop logits (CPU only)."""
    folds = G['split']['tem_cv_folds']
    fold_of = {f: k for k, v in folds.items() for f in v['val']}
    seeds, targets, cv = matched_fg_seeds(arms_eval), matched_fg_targets(arms_eval), G['cv_frames']
    logits, crops, thr, thr_info = {}, {}, {}, {}
    for arm in (C2_ARM, C3_ARM):
        for fid in cv:
            z = np.load(runs_dir / 'oof' / arm / f'{fid}.npz')
            c = np.load(runs_dir / 'crops' / arm / f'{fid}.npz')
            k, n = fold_of[fid], len(G['plans'][fid])
            for s in seeds:
                logits[(arm, s, fid)] = z[f'logit_s{s}'].astype(np.float32)
                crops[(arm, s, fid)] = ([c[f'pre_{k}_s{s}_g{i}'] for i in range(n)],
                                        [c[f'post_{k}_s{s}_g{i}'] for i in range(n)])
        for s in seeds:
            for tname, tfg in targets.items():
                info = matched_fg_global_threshold([logits[(arm, s, fid)] for fid in cv], tfg)
                thr[(arm, s, tname)] = info['threshold']
                thr_info[(arm, s, tname)] = info
    G['mfg'] = {'logits': logits, 'crops': crops, 'thr': thr}
    try:
        jobs = list(thr)
        with mp.get_context('fork').Pool(min(workers, len(jobs))) as pool:
            res = {key: (rows, gaps, dist, fg) for key, rows, gaps, dist, fg in pool.map(_matched_fg_worker, jobs)}
    finally:
        G.pop('mfg', None)
    per_target = {}
    for tname, tfg in targets.items():
        arms_out = {}
        for arm in (C2_ARM, C3_ARM):
            rows_by_seed = {s: res[(arm, s, tname)][0] for s in seeds}
            gaps_by_seed = {s: res[(arm, s, tname)][1] for s in seeds}
            fg_by_seed = {s: res[(arm, s, tname)][3] for s in seeds}
            rec = M1.method_record(rows_by_seed, gaps_by_seed, arm_spec(arm)['role'])
            rec['distractor_fp'] = M2.summarize_distractors({f's{s}': res[(arm, s, tname)][2] for s in seeds})
            c = rec['cohort_tem8']
            m = {**gate_metrics_of(rec, rows_by_seed, fg_by_seed),
                 'centerline_recall_50nm': _diag_mean(rows_by_seed, 'centerline_rec_50nm'),
                 'centerline_precision_50nm': _diag_mean(rows_by_seed, 'centerline_prec_50nm'),
                 'ms_dice_10nm': c.get('mean_ms_dice_10nm'), 'assd_nm': c.get('mean_assd_nm'),
                 'shifted_null_fp_pct': c.get('mean_shifted_null_fp_pct'), 'gap_recall': rec['headline'].get('gap_recall')}
            per_seed = {}
            for s in seeds:
                ti, pc = thr_info[(arm, s, tname)], rec['per_replicate_cohort'][str(s)]
                per_seed[str(s)] = {
                    'logit_threshold': ti['threshold'], 'pooled_fg': ti['pooled_fg'], 'macro_fg': ti['macro_fg'],
                    'abs_err': ti['abs_err'], 'fg_match_ok': ti['fg_match_ok'], 'n_px': ti['n_px'], 'k': ti['k'],
                    'centerline_f1_50nm': float(np.mean([_f1(rows_by_seed[s][f]) for f in cv])),
                    'false_bridge_rate': pc.get('false_bridge_rate'), 'n_gaps_evaluable': pc.get('n_gaps_evaluable')}
            arms_out[arm] = {'metrics': {k: m.get(k) for k in MATCHED_FG_KEYS}, 'per_seed': per_seed,
                             'distractor_fp': {k: rec['distractor_fp'][k] for k in
                                               ('collagen_fp_pct', 'membrane_fp_pct', 'distractor_fp_pct', 'n_sites')}}
        a2, a3 = arms_out[C2_ARM]['metrics'], arms_out[C3_ARM]['metrics']
        delta = {k: (None if a2.get(k) is None or a3.get(k) is None else float(a2[k]) - float(a3[k]))
                 for k in MATCHED_FG_KEYS if k not in ('n_gaps_inserted',)}
        per_target[tname] = {'target_fg': tfg, 'arms': arms_out, 'delta_c2_minus_c3': delta,
                             'all_fg_match_ok': all(v['fg_match_ok'] for a in arms_out.values()
                                                    for v in a['per_seed'].values())}
    return {'status': 'COMPUTED', 'arms': [C2_ARM, C3_ARM], 'seeds': seeds, 'cv_frames': list(cv),
            'excluded_frames': [DET05], 'targets': targets, 'tolerance': MATCHED_FG_TOL,
            'per_target': per_target, 'all_fg_match_ok': all(v['all_fg_match_ok'] for v in per_target.values())}


def load_or_build_matched_fg(runs_dir: Path, sp: dict, arms_eval: Mapping[str, Any], workers: int,
                             command: str) -> dict:
    """Fast path: the fingerprinted ``eval/matched_fg_c2_c3.json`` (no frame or logit opened). Slow path (absent /
    stale): open the 9 reviewed frames (only if not already in memory), score and write the cache. 0 GPU-h."""
    if C2_ARM not in arms_eval or C3_ARM not in arms_eval:
        return {'status': 'NOT_COMPUTED', 'reason': 'needs both C2_dinov2b_lora_nnPU and C3_dense0_ablation completed',
                'disclosure': MATCHED_FG_DISCLOSURE}
    p = runs_dir / 'eval' / MATCHED_FG_NAME
    fp, fp_inputs = matched_fg_fingerprint(sp['sha256'], arms_eval, runs_dir)
    reason = 'absent'
    if p.is_file():
        c = json.loads(p.read_text(encoding='utf-8'))
        if c.get('schema') == MATCHED_FG_SCHEMA and c.get('fingerprint') == fp:
            return {**c, 'cache': {'used_cache': True, 'path': splits.rel(p, REPO)}}
        reason = 'stale fingerprint'
    log(f'matched-fg C2 vs C3 cache {reason}: one-off CPU build from saved float32 logits (0 GPU-h)')
    t0 = time.time()
    _ensure_metric_frame_state(sp, workers)
    res = build_matched_fg(runs_dir, arms_eval, workers)
    out = json_safe({'schema': MATCHED_FG_SCHEMA, 'fingerprint': fp, 'fingerprint_inputs': fp_inputs,
                     'built_by_command': command, 'gpu_hours': 0.0, 'disclosure': MATCHED_FG_DISCLOSURE,
                     'method': MATCHED_FG_METHOD, **res})
    M1.write_json(p, out)
    log(f'matched-fg C2 vs C3 built in {time.time() - t0:.1f} s (all_fg_match_ok {res["all_fg_match_ok"]})')
    return {**out, 'cache': {'used_cache': False, 'rebuilt_reason': reason, 'path': splits.rel(p, REPO)}}


def load_eval_caches(runs_dir: Path, state: Mapping[str, Any]) -> tuple[dict, dict | None]:
    """Saved evaluation of every COMPLETED arm (``runs_dir/eval/<arm>.json``), in ARMS order; B1 separately."""
    keep = ('train_info', 'pi_u', 'steps', 'seeds')
    st_all = state['arm_status']
    arms_eval, b1_eval = {}, None
    for arm in [B1_CAL, *ARMS, *[a for a in st_all if a != B1_CAL and a not in ARMS]]:
        st = st_all.get(arm)
        if not st or st['status'] != 'COMPLETED':
            continue
        p = runs_dir / 'eval' / f'{arm}.json'
        if not p.is_file():
            raise SystemExit(f'HARD STOP: {splits.rel(p, REPO)} missing; run --eval-only (CPU re-score) instead')
        ev = json.loads(p.read_text(encoding='utf-8'))
        for k in ('pi_u', 'steps', 'seeds'):
            if ev.get(k) != st.get(k):
                raise SystemExit(f'HARD STOP: {arm} eval cache {k}={ev.get(k)!r} != run_state {st.get(k)!r}')
        ev.update({k: st[k] for k in keep if k in st})
        if arm == B1_CAL:
            b1_eval = ev
        else:
            arms_eval[arm] = ev
    return arms_eval, b1_eval


def producing_run_of(out_dir: Path) -> dict | None:
    """Carry the provenance of the run that produced the logits / eval forward through report refreshes."""
    p = out_dir / 'summary_m2b.json'
    if not p.is_file():
        return None
    prev = json.loads(p.read_text(encoding='utf-8'))
    if prev.get('producing_run'):
        return prev['producing_run']
    if prev.get('eval_only') or prev.get('refresh_report') or prev.get('smoke'):
        return None
    return {'command': prev.get('command'), 'wall_time_s': prev.get('wall_time_s'),
            'git_base_commit': prev.get('git_base_commit')}


def existing_figures_record(runs_dir: Path) -> dict:
    p = runs_dir / 'figures' / 'manifest.json'
    if not p.is_file():
        return {'status': 'NOT_EXPORTED', 'replay': REPLAY['export_figures']}
    m = json.loads(p.read_text(encoding='utf-8'))
    return {'status': 'EXPORTED (earlier invocation)', 'manifest': splits.rel(p, REPO),
            'manifest_sha256': _sha256_file(p), 'n_png': m.get('n_png'), 'metadata_stripped': m.get('metadata_stripped'),
            'attribution': m.get('attribution')}


def build_summary(*, argv, smoke: bool, eval_only: bool, refresh_report: bool, sp: dict, seeds, runs_dir: Path,
                  arms_eval: dict, b1_eval: dict | None, arm_status: dict, pi_sel, clock: GpuClock, prior_s: float,
                  prior_rec, prior_h: float, device_name, bank_info: dict, led: dict, frame_inputs: Mapping[str, Any],
                  t_start: float, report_cache: dict | None = None, figures: dict | None = None,
                  producing_run: dict | None = None, producing_forbidden: Mapping[str, Any] | None = None,
                  review_dir: Path | None = None, matched_fg: Mapping[str, Any] | None = None) -> dict:
    """Pure report builder shared by the full run, ``--eval-only`` and ``--refresh-report`` (decisions, tables and
    every diagnostic come from the evaluated arms + the frame-derived inputs; nothing is re-thresholded).

    ``producing_forbidden`` is the ``forbidden_dependencies_absent`` dict persisted in ``run_state.json`` by the GPU
    producing run; under ``--eval-only`` / ``--refresh-report`` it is reported verbatim (or as not persisted) and the
    refresh process's own ``sys.modules`` check is recorded separately (R1 SHOULD_FIX 3)."""
    split = sp['split']
    if eval_only or refresh_report:
        forbidden = forbidden_dependencies_record(producing_forbidden)
        forbidden_extra = {'forbidden_dependencies_source': 'run_state.json (producing GPU run)'
                           if forbidden.get('observed_at_producing_run') is not False else
                           'not persisted by the producing run',
                           'refresh_process_forbidden_dependencies_absent': forbidden_modules_absent()}
    else:
        forbidden = forbidden_modules_absent()
        forbidden_extra = {'forbidden_dependencies_source': 'this (producing GPU) run process'}
    gm = {a: arms_eval[a][CAL_MODE]['gate_metrics'] for a in arms_eval}
    gm_fixed = {a: arms_eval[a]['fixed_p05']['gate_metrics'] for a in arms_eval}
    gates = evaluate_dec41a_gates({a: gm.get(a) for a in ARMS})
    gates_fixed = evaluate_dec41a_gates({a: gm_fixed.get(a) for a in ARMS})
    main_h = sum(v for k, v in clock.parts.items() if not k.endswith('C2_L1_dinov2b_lora_nnPU')) / 3600.0
    cond = conditional_decisions(gm, main_h)
    if 'C2_L1_dinov2b_lora_nnPU' in arms_eval:
        cond['C2_L1_dinov2b_lora_nnPU']['status'] = 'RUN'
    for a in ARMS:
        if a not in arm_status:
            arm_status[a] = ({'status': cond['C2_L1_dinov2b_lora_nnPU']['status']} if a == 'C2_L1_dinov2b_lora_nnPU'
                             else {'status': 'NOT_RUN'})
    unknown = copy.deepcopy(frame_inputs['unknown_region_c2_vs_c3_diagnostic'])
    defit = defit_summary(arms_eval)
    baselines = frame_inputs['frozen_baselines']
    table = comparison_table(arms_eval, baselines, b1_eval)
    ver = frame_inputs['ledger_report']
    if ver['unlabelled_pool_frames_read']:
        raise SystemExit('HARD STOP: an rd_m2_unlabelled_pool frame was opened')
    for a, ev in arms_eval.items():
        for mode in DECISION_MODES:
            ev[mode].pop('_null_scores', None)
    arms_all = completed_arms(arms_eval, b1_eval)
    summary = {
        'schema_version': 'bm_1_11_rd_m2b_dec41a/v2', 'spec': 'RD-M2b (DEC-41a + DEC-41b)', 'date_jst': DATE_JST,
        'challenge': '1.11', 'authorization': 'DEC-41a (LLM-Wiki/decisions.md; Wheel-Controller Option A + Addenda '
        '#1-#4; dated Plan section 3.2 exception; dated RD-02 override for C3_dense0_ablation) + DEC-41b (annotator '
        '"unknown"-tissue rule, C1 -> C2 -> C3 priority, Addendum #5 pre-GPU fixes #1-#6; Addendum #6 post-run '
        'enrichment, zero retraining)',
        'brief': ['runs/1_11_rd/briefs/rd_m2b_dec41a_author.md', 'runs/1_11_rd/briefs/rd_m2b_dec41b_patch_and_run.md'],
        'command': command_string(argv if argv is not None else sys.argv[1:]),
        'git_base_commit': M1.git('rev-parse', 'HEAD'), 'smoke': bool(smoke), 'eval_only': bool(eval_only),
        'refresh_report': bool(refresh_report), 'report_frame_cache': report_cache,
        'dataset_attribution': DATASET_ATTRIBUTION, 'annotator_clarification': ANNOTATOR_CLARIFICATION,
        'split': {'path': M1.SPLIT_JSON, 'sha256': sp['sha256'], 'verified_before_training': True},
        'split_label': 'dev only: grouped 4-fold CV (F0..F3) over the 8 reviewed TEM frames of one specimen '
                       '(Os80_IIb); Os80_IIb_05 detection stress only; nothing here is held-out or fresh',
        **ver, 'cv_frames': G['cv_frames'], 'detection_only_frame': DET05,
        'vfm': {**VL.vfm_provenance(), 'licence_file': 'submission/LICENSING.md',
                'env': {k: os.environ.get(k) for k in ('USE_HUB_KERNELS', 'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE')},
                'forbidden_dependencies_absent': forbidden, **forbidden_extra},
        'protocol': {'loss': LOSS, 'pi_u_pair': list(PI_U_PAIR), 'c1_train': C1_TRAIN, 'vfm_train': VFM_TRAIN,
                     'arms': ARMS, 'reference_arms': REFERENCE_ARMS, 'seeds': list(seeds), 'order': list(MAIN_ORDER),
                     'order_rationale': 'DEC-41b: the annotator marked BM where clearly visible and recommends '
                                        'treating unannotated tissue as "unknown" (' + ANNOTATOR_CLARIFICATION + '), '
                                        'so the RD-02-preserving nnPU C2 is the annotator-aligned flagship and runs '
                                        'before the dense-0 C3 comparator',
                     'decision_modes': list(DECISION_MODES),
                     'calibration': {'mode': CAL_MODE, 'reference': 'global@0.5', 'global_p': list(PU.CAL_GLOBAL_P),
                                     'q_full_pi': list(PU.CAL_QUANTILE_PI), 'min_fg_frac': PU.CAL_MIN_FG,
                                     'max_fg_frac': PU.CAL_MAX_FG, 'tiebreak_fg': PU.CAL_TIEBREAK_FG,
                                     'selection': 'per (seed, outer fold k): highest macro F1@50 among two-sided '
                                                  'feasible rules, scored on fold k\'s OWN model\'s float32 logits of '
                                                  'its 6 training frames (pu_loss.calibrate_from_fold_train_logits); '
                                                  'applied to fold k\'s 2 validation frames, Os80_IIb_05 and gap '
                                                  'crops; zero outer-fold OOF leakage; Os80_IIb_05 never participates'},
                     'gates': GATES, 'gate_decision_rule': GATE_DECISION_RULE, 'pi_u_rule': PI_U_RULE,
                     'conditional_max_gpu_h': CONDITIONAL_MAX_GPU_H, 'gpu_cap_h': DEC41A_GPU_CAP_H,
                     'l1_null_bank': {'n_per_frame': L1_NULL_BANK_PER_FRAME, 'seed': L1_NULL_BANK_SEED,
                                      'built': bank_info},
                     'frozen_before_run': 'every parameter above is fixed in scripts/bm_1_11_m2b_dec41a.py and '
                                          'src/mic_agent/bm_1_11/{pu_loss,vfm_lora}.py before the first full run '
                                          '(B-2)'},
        'gap_plan_info': frame_inputs['gap_plan_info'],
        'arm_status': {a: {k: v for k, v in s.items() if k != 'train_info'} for a, s in arm_status.items()},
        'pi_u_selection': pi_sel, 'selected_pi_u': _STATE.get('selected_pi_u'),
        'dec41a_arms': arms_eval,
        'b1_l1geom_calibrated_comparator': ({**b1_eval, 'arm': B1_CAL, 'checkpoints': f'{B1_CKPT_DIR}/<fold>_s<seed>.pt',
                                             'role': REFERENCE_ARMS[B1_CAL]['role']} if b1_eval else
                                            {'status': arm_status.get(B1_CAL, {}).get('status', 'NOT_RUN')}),
        'n_defit_steps': defit,
        'unknown_region_c2_vs_c3_diagnostic': unknown,
        'matched_foreground_c2_vs_c3_descriptive': (
            {**copy.deepcopy(dict(matched_fg)), 'disclosure': MATCHED_FG_DISCLOSURE,
             'decision_impact': 'none (fold_cal, fixed_p05, dec41a_gates, selected_dec41a_arm, unlock_rd_m3 unchanged)'}
            if matched_fg else None),
        'shared_gap_fbr_check': shared_gap_fbr_check(arms_all),
        'shared_gap_fbr_check_note': SHARED_GAP_NOTE,
        'arm_spread_diagnostics': arm_spread_diagnostics(arms_all),
        'frozen_baselines': baselines,
        'supervision_comparison_3way': {'note': 'nnPU (C1/C2, RD-02 preserving) vs dense-0 (C3, R-5 override) vs dense '
                                                'eroded_rim_255 + bg0 (frozen RD-M1/RD-M2 rows verbatim, plus the matched '
                                                'B1_L1geom [fold_cal_float32] / [fixed_p05_float32] re-inference); dev '
                                                'CV only', 'rows': table},
        'dec41a_gates': gates, 'dec41a_gates_fixed_p05_diagnostic': gates_fixed,
        'selected_dec41a_arm': gates['selected_dec41a_arm'], 'unlock_rd_m3': gates['unlock_rd_m3'],
        'status': gates['status'], 'conditional_arms': cond,
        'dense0_r5_caveats': DENSE0_CAVEATS,
        'c3_historical_loss_disclosure': C3_HISTORICAL_LOSS_DISCLOSURE,
        'gpu': {'dec41a_gpu_hours': round(clock.hours, 4), 'dec41a_gpu_wall_s': round(clock.s, 1),
                'cumulative_over_attempts': True, 'prior_dec41a_gpu_wall_s': round(prior_s, 1),
                'prior_dec41a_gpu_hours': round(prior_s / 3600.0, 4), 'prior_dec41a_record': prior_rec,
                'this_run_gpu_wall_s': round(clock.s - prior_s, 1),
                'cap_dec41a_gpu_hours': DEC41A_GPU_CAP_H, 'within_cap': bool(clock.hours <= DEC41A_GPU_CAP_H),
                'parts_s': {k: round(v, 1) for k, v in sorted(clock.parts.items())},
                'ledger_key': LEDGER_KEY, 'ledger_updated': bool(not smoke and not eval_only and not refresh_report) or
                bool((eval_only or refresh_report) and LEDGER_KEY in led['milestones']),
                'cumulative_gpu_hours': led.get('total_gpu_hours'), 'device': device_name,
                'prior_milestones_gpu_hours': round(prior_h, 4)},
        'replay': REPLAY, 'model_billing_attribution': model_billing_attribution(review_dir),
        'qualitative_figures': figures if figures is not None else existing_figures_record(runs_dir),
        'artifacts_local_only': {'logits': f'{splits.rel(runs_dir, REPO)}/oof/<arm>/<frame>.npz (float32; '
                                           'logit_s<seed>, 05: logit_<fold>_s<seed>)',
                                 'train_frame_logits': f'{splits.rel(runs_dir, REPO)}/train_oof/<arm>/<fold>_s<seed>.npz '
                                                       '(float32; fold\'s own model on its 6 training frames)',
                                 'gap_crops': f'{splits.rel(runs_dir, REPO)}/crops/<arm>/<frame>.npz (float32)',
                                 'checkpoints': f'{splits.rel(runs_dir, REPO)}/ckpt/<arm>/<fold>_s<seed>.pt',
                                 'eval_cache': f'{splits.rel(runs_dir, REPO)}/eval/<arm>.json + {REPORT_CACHE_NAME}',
                                 'figures': f'{splits.rel(runs_dir, REPO)}/figures/ (metadata-stripped PNG + '
                                            'manifest.json)',
                                 'ledger': LEDGER},
        'caveats': [
            'single specimen (Os80_IIb); all numbers are dev (grouped CV) and descriptive',
            'overlap metrics are agreement with a rough hand-painted brush, never physical truth',
            'fold_cal calibration has zero outer-fold leakage (fold k\'s rule is chosen on fold k\'s own model\'s '
            'training-frame logits), but those are in-sample logits of the model that was fit to them, so the chosen '
            'rule can be optimistic about that model\'s training-frame fit (it never sees fold k\'s labels)',
            PI_U_DISCLOSURE,
            'q_full@pi rules threshold every frame at its own upper quantile, so pred_fg_frac is fixed by design '
            'under them; recall and quality decide',
            'bg=0 labels are the DEC-41 audited empty-lumen fallback (automated)',
            'artificial-gap insertion splices lumen texture: it tests an abrupt, high-contrast break',
            'fold_cal changes which inserted gaps are evaluable (both flanks must be detected), so its FBR is compared '
            'with fixed_p05 on the shared evaluable subset in shared_gap_fbr_check',
            'dinov2-base sees 5.510343 nm/px resampled input; metrics are computed on the native grid after '
            'bilinear float32 logit resampling',
            'B1_L1geom [fold_cal_float32] / [fixed_p05_float32] are float32 (no autocast) re-inferences of the frozen '
            'RD-M1 checkpoints; the verbatim RD-M1/RD-M2 B1_L1geom row used bf16 inference and float16 storage, so '
            'small differences between the two B1 rows are numerical, not retraining',
            'the annotator treats unannotated tissue as "unknown": C3 dense-0 learns it as background by construction, '
            'and the unknown_region_c2_vs_c3_diagnostic is descriptive (no labels exist inside U)', *DENSE0_CAVEATS],
    }
    summary['wall_time_s'] = round(time.time() - t_start, 1)
    summary['producing_run'] = producing_run or {'command': summary['command'], 'wall_time_s': summary['wall_time_s'],
                                                 'git_base_commit': summary['git_base_commit']}
    return summary


def write_report(summary: dict, out_dir: Path) -> dict:
    prot_after = protected_status()
    summary['protected_paths_clean_after_run'] = prot_after is not None and not prot_after.strip()
    summary['protected_paths_checked'] = list(PROTECTED_PATHS)
    summary = json_safe(summary)
    out_dir.mkdir(parents=True, exist_ok=True)
    M1.write_json(out_dir / 'summary_m2b.json', summary)
    (out_dir / 'NOTES.md').write_text(render_notes(summary), encoding='utf-8')
    return summary


# ---- [P0] metadata-stripped CC-BY-4.0 qualitative figures (zero retraining, no checkpoint loaded) ----
FIG_FRAMES = ('Os80_IIb_26', 'Os80_IIb_39')
FIG_GAP_INDEX = 0
FIG_LAYERS = ('raw', 'brush', 'unknown', 'A1', 'frangi', 'C2_p05', 'C2_fold_cal', 'C3_p05', 'C3_fold_cal')
FIG_GAP_LAYERS = ('pre_img', 'post_img', 'C2_pre', 'C2_post', 'C3_pre', 'C3_post')
FIG_COLORS = {'brush': (0, 230, 0), 'unknown_U': (255, 190, 0), 'bg0_lumen': (0, 110, 255), 'prediction': (255, 0, 200),
              'gap_contour': (255, 40, 40), 'gap_route': (0, 230, 255)}
A1_OOF = 'runs/1_11_rd/m1/oof/A1_eroded_L1'


def write_png_stripped(path: Path, rgb) -> dict:
    """PUBLIC_REPO_SOP section 8: write an 8-bit RGB PNG with no metadata (no pnginfo / icc_profile / exif / dpi kwargs),
    re-open it and refuse any ancillary info (EXIF, iCCP, tEXt / iTXt / zTXt, pHYs, gAMA ...)."""
    from PIL import Image
    arr = np.asarray(rgb, np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f'expected HxWx3 RGB, got {arr.shape}')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(rgb, np.uint8), mode='RGB').save(path, format='PNG')
    with Image.open(path) as img:
        img.load()
        if img.info:
            raise RuntimeError(f'{path}: PNG carries metadata chunks {sorted(img.info)}')
        if img.mode != 'RGB' or img.size != (arr.shape[1], arr.shape[0]):
            raise RuntimeError(f'{path}: unexpected PNG {img.mode} {img.size}')
        assert not img.info
    data = path.read_bytes()
    return {'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data), 'height': int(arr.shape[0]),
            'width': int(arr.shape[1]), 'metadata_stripped': True}


def _gray_u8(img: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(img, (0.5, 99.5))
    g = np.clip((np.asarray(img, np.float64) - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)
    return np.repeat((g * 255.0 + 0.5).astype(np.uint8)[..., None], 3, axis=2)


def _tint(rgb: np.ndarray, mask: np.ndarray, color, alpha: float) -> np.ndarray:
    out = rgb.astype(np.float32)
    m = np.asarray(mask, bool)
    out[m] = (1.0 - alpha) * out[m] + alpha * np.asarray(color, np.float32)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def _contour(mask: np.ndarray, width: int = 1) -> np.ndarray:
    from scipy import ndimage as ndi
    m = np.asarray(mask, bool)
    edge = m & ~ndi.binary_erosion(m, iterations=1, border_value=0)
    return ndi.binary_dilation(edge, iterations=width - 1) if width > 1 and edge.any() else edge


def _pred_layer(raw_rgb: np.ndarray, pred: np.ndarray, brush: np.ndarray) -> np.ndarray:
    out = _tint(raw_rgb, pred, FIG_COLORS['prediction'], 0.55)
    return _tint(out, _contour(brush, 2), FIG_COLORS['brush'], 1.0)


def _upscale(rgb: np.ndarray, min_side: int = 512) -> tuple[np.ndarray, int]:
    k = max(1, int(math.ceil(min_side / max(rgb.shape[:2]))))
    return (np.repeat(np.repeat(rgb, k, axis=0), k, axis=1) if k > 1 else rgb), k


def _load_figure_frames(split: dict, bg_manifest: dict, fids) -> dict:
    """The figure frames through the same audited ``read_frame_png`` ledger and target contract as ``M1.load_frames``
    (payload SHA-256 verified before decode; lumen / bg=0 masks checked against the bg manifest)."""
    from mic_agent.bm_1_11 import targets
    if not M1._PERMITTED:
        M1._PERMITTED.update(M1.permitted_frames(split))
    rows, bg_by = M1.manifest_rows(), {f['frame_id']: f for f in bg_manifest['frames']}
    gray = REPO / M1.DATA_REL / 'preprocessed' / 'images_gray'
    strokes = REPO / M1.DATA_REL / 'annotations' / 'masks_trinary'
    masks = REPO / 'runs' / '1_11_rd' / 'm0' / 'bg_masks'
    out = {}
    for fid in fids:
        if fid in G.get('frames', {}):
            out[fid] = G['frames'][fid]
            continue
        r = rows[fid]
        if r['label_status'] != 'reviewed' or r['modality'] != 'TEM':
            raise SystemExit(f'{fid}: not a reviewed TEM frame')
        px = float(r['pixel_size_nm'])
        img = M1.read_frame_png(fid, gray / f'{fid}.png', r['image_sha256']).astype(np.float32)
        raw = M1.read_frame_png(fid, strokes / f'{fid}_mask.png')
        if not set(np.unique(raw).tolist()) <= {0, 1, 255}:
            raise SystemExit(f'{fid}: stroke mask not trinary')
        brush = raw == 1
        lumen = M1.read_frame_png(fid, masks / f'{fid}_lumen.png') > 0
        if targets.mask_sha256(lumen) != bg_by[fid]['confirmed_lumen_mask_sha256']:
            raise SystemExit(f'{fid}: lumen mask sha256 differs from bg_confirmation_manifest.json')
        eroded = targets.build_trinary_target(brush, px, lumen, mode='eroded_rim_255')
        targets.validate_trinary_target_contract(eroded, brush, lumen, px)
        bg0 = eroded == 0
        if targets.mask_sha256(bg0) != bg_by[fid]['mask_sha256']:
            raise SystemExit(f'{fid}: rebuilt bg=0 mask sha256 differs from bg_confirmation_manifest.json')
        out[fid] = {'px': px, 'img': img, 'brush': brush, 'bg0': bg0, 'eroded': eroded,
                    'image_sha256': r['image_sha256']}
    return out


def _figure_cpu_worker(job):
    kind, fid = job
    f = G['frames'][fid]
    if kind == 'frangi':
        return job, M1.classical_predict('frangi_dark_ridge', f['img'], f['px']) >= 0.5
    _, _, plans, info = M1._geom_worker(fid)
    return job, (plans, info)


def _label_tile(rgb: np.ndarray, label: str, w: int, h: int, font, band: int = 30):
    from PIL import Image, ImageDraw
    tile = Image.new('RGB', (w, h + band), (255, 255, 255))
    im = Image.fromarray(np.asarray(rgb, np.uint8), mode='RGB')
    im.thumbnail((w, h), Image.Resampling.LANCZOS)
    tile.paste(im, ((w - im.width) // 2, band + (h - im.height) // 2))
    ImageDraw.Draw(tile).text((6, 4), label, fill=(0, 0, 0), font=font)
    return tile


def _contact_sheet(fid: str, layers: dict, labels: dict, gap_layers: dict, gap_labels: dict, title: list[str]):
    from PIL import Image, ImageDraw, ImageFont
    try:
        font, tfont = ImageFont.load_default(size=17), ImageFont.load_default(size=21)
    except TypeError:                                        # Pillow < 10.1: bitmap font only
        font = tfont = ImageFont.load_default()
    cols, tw = 5, 480
    head = 34 * len(title) + 10
    gw = cols * tw // len(FIG_GAP_LAYERS)
    rows = [list(FIG_LAYERS[:5]), list(FIG_LAYERS[5:])]
    H = head + 2 * (tw + 30) + (gw + 30)
    sheet = Image.new('RGB', (cols * tw, H), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    for i, line in enumerate(title):
        d.text((8, 6 + 34 * i), line, fill=(0, 0, 0), font=tfont)
    y = head
    for r in rows:
        for j, name in enumerate(r):
            sheet.paste(_label_tile(layers[name], labels[name], tw, tw, font), (j * tw, y))
        y += tw + 30
    legend = ['legend:', 'green = brush (annotator, contour on predictions)', 'amber = unknown U = eroded 255 & ~brush',
              'blue = bg0 audited empty lumen', 'magenta = predicted BM mask', 'gap crops: red = fixed_p05 contour,',
              '  cyan = inserted-gap route']
    for i, line in enumerate(legend):
        d.text((4 * tw + 10, head + tw + 30 + 40 + 26 * i), line, fill=(0, 0, 0), font=font)
    for j, name in enumerate(FIG_GAP_LAYERS):
        sheet.paste(_label_tile(gap_layers[name], gap_labels[name], gw, gw, font), (j * gw, y))
    return np.asarray(sheet, np.uint8)


def export_figures(runs_dir: Path, split: dict, arms_eval: Mapping[str, Any], workers: int, command: str) -> dict:
    """[P0] Qualitative figures of Os80_IIb_26 / Os80_IIb_39 from saved float32 OOF + crop logits (C2 / C3, fixed_p05 and
    stored fold_cal rules), RD-M1 A1 OOF probabilities and the classical frangi_dark_ridge mask; every PNG is written
    metadata-free and re-verified; ``figures/manifest.json`` carries attribution, SHA-256, pixel sizes and metrics."""
    for a in (C2_ARM, C3_ARM):
        if a not in arms_eval:
            raise SystemExit(f'HARD STOP: --export-figures needs completed {a}')
    fig_dir = runs_dir / 'figures'
    bg_manifest = json.loads((REPO / M1.BG_MANIFEST).read_text(encoding='utf-8'))
    m1s = json.loads((REPO / M1_SUMMARY).read_text(encoding='utf-8'))
    fr = _load_figure_frames(split, bg_manifest, FIG_FRAMES)
    G.setdefault('frames', {}).update(fr)
    if G.get('nonai') is None:
        G['nonai'] = load_script_module('mic_1_11_nonai_benchmark')
    jobs = [(k, fid) for fid in FIG_FRAMES for k in ('frangi', 'geom')]
    with mp.get_context('fork').Pool(min(workers, len(jobs))) as pool:
        cpu = dict(pool.map(_figure_cpu_worker, jobs))
    fold_of = {f: k for k, v in split['tem_cv_folds'].items() for f in v['val']}
    arms = {'C2': C2_ARM, 'C3': C3_ARM}
    files, frames_meta = {}, {}
    for fid in FIG_FRAMES:
        f, k = fr[fid], fold_of[fid]
        plans, info = cpu[('geom', fid)]
        if json.loads(json.dumps(json_safe(info))) != m1s['gap_plan_info'][fid]:
            raise SystemExit(f'HARD STOP: {fid} gap plan differs from RD-M1 (shared plans required)')
        raw = _gray_u8(f['img'])
        u = (f['eroded'] == 255) & ~f['brush']
        with np.load(REPO / A1_OOF / f'{fid}.npz') as z:
            a1 = np.mean([z[f'prob_s{s}'].astype(np.float32) >= 0.5 for s in SEEDS], axis=0) >= 0.5
        masks = {'A1': a1, 'frangi': cpu[('frangi', fid)]}
        for c, a in arms.items():
            ev = arms_eval[a]
            masks[f'{c}_p05'] = seed_majority_masks(a, runs_dir, ev['seeds'], ev['calibration'], 'fixed_p05', [fid])[fid]
            masks[f'{c}_fold_cal'] = seed_majority_masks(a, runs_dir, ev['seeds'], ev['calibration'], CAL_MODE,
                                                         [fid])[fid]
        unk = _tint(_tint(raw, u, FIG_COLORS['unknown_U'], 0.45), f['bg0'], FIG_COLORS['bg0_lumen'], 0.40)
        layers = {'raw': raw, 'brush': _tint(raw, f['brush'], FIG_COLORS['brush'], 0.6),
                  'unknown': _tint(unk, _contour(f['brush'], 2), FIG_COLORS['brush'], 1.0)}
        layers.update({n: _pred_layer(raw, masks[n], f['brush']) for n in FIG_LAYERS[3:]})
        metrics = {}
        for c, a in arms.items():
            for mode, tag in (('fixed_p05', 'p05'), (CAL_MODE, 'fold_cal')):
                h = arms_eval[a][mode]['per_frame'][fid]['headline']
                metrics[f'{c}_{tag}'] = {'arm': a, 'decision_rule': mode, 'centerline_f1_50nm': h['centerline_f1_50nm'],
                                         'cldice': h['cldice'], 'pred_fg_frac_seed_majority': r6(masks[f'{c}_{tag}'].mean())}
        metrics['A1'] = {'source': f'{A1_OOF}/{fid}.npz seed-majority prob >= 0.5', 'pred_fg_frac': r6(a1.mean())}
        metrics['frangi'] = {'source': 'M1.classical_predict(frangi_dark_ridge) >= 0.5',
                             'pred_fg_frac': r6(masks['frangi'].mean())}
        # ---- gap crop (gap 0): pre / post image, C2 / C3 fixed_p05 contours ----
        plan = plans[FIG_GAP_INDEX]
        r0, c0, r1, c1 = plan.crop_box
        pre_img, post_img = f['img'][r0:r1, c0:c1], np.asarray(plan.edited_crop, np.float32)
        pre_u8, post_u8 = _gray_u8(pre_img), _gray_u8(post_img)
        route = np.zeros(pre_img.shape, bool)
        s0, n0 = plan.true_interval
        pts = np.round(np.asarray(plan.route_pts)[s0:s0 + n0]).astype(int)
        pts = pts[(pts[:, 0] >= 0) & (pts[:, 0] < route.shape[0]) & (pts[:, 1] >= 0) & (pts[:, 1] < route.shape[1])]
        route[pts[:, 0], pts[:, 1]] = True
        gl = {'pre_img': pre_u8, 'post_img': _tint(post_u8, route, FIG_COLORS['gap_route'], 1.0)}
        gap_meta = {'gap_index': FIG_GAP_INDEX, 'crop_box_r0_c0_r1_c1': [int(v) for v in plan.crop_box],
                    'plan_meta': json_safe({kk: vv for kk, vv in plan.meta.items()
                                            if isinstance(vv, (int, float, str, bool, list, tuple))}),
                    'records': {}}
        for c, a in arms.items():
            with np.load(runs_dir / 'crops' / a / f'{fid}.npz') as z:
                for side, base in (('pre', pre_u8), ('post', post_u8)):
                    m = np.mean([z[f'{side}_{k}_s{s}_g{FIG_GAP_INDEX}'] >= 0.0 for s in arms_eval[a]['seeds']],
                                 axis=0) >= 0.5
                    lay = _tint(base, _contour(m, 1), FIG_COLORS['gap_contour'], 1.0)
                    gl[f'{c}_{side}'] = _tint(lay, route, FIG_COLORS['gap_route'], 1.0) if side == 'post' else lay
            for mode in DECISION_MODES:
                recs = [r for r in arms_eval[a][mode]['gap_insertion_records']
                        if r['frame_id'] == fid and int(r['gap_index']) == FIG_GAP_INDEX]
                gap_meta['records'][f'{c}_{mode}'] = {
                    str(r['seed']): {kk: r.get(kk) for kk in ('evaluable', 'bridged', 'gap_detected', 'gap_nm',
                                                              'centre_rc', 'source', 'chord_dev_nm')}
                    for r in sorted(recs, key=lambda r: int(r['seed']))}
        gap_nm = next(iter(gap_meta['records']['C2_fixed_p05'].values()), {}).get('gap_nm')
        gap_meta['gap_nm'] = gap_nm
        # ---- write individual layers + contact sheet ----
        ffiles = {}
        for name, rgb in layers.items():
            p = fig_dir / fid / f'{fid}_{name}.png'
            ffiles[name] = {'path': splits.rel(p, REPO), **write_png_stripped(p, rgb), 'upscale': 1}
        gl_up = {}
        for name in FIG_GAP_LAYERS:
            up, kx = _upscale(gl[name])
            gl_up[name] = up
            p = fig_dir / fid / f'{fid}_gap{FIG_GAP_INDEX}_{name}.png'
            ffiles[f'gap{FIG_GAP_INDEX}_{name}'] = {'path': splits.rel(p, REPO), **write_png_stripped(p, up),
                                                    'upscale': kx, 'nearest_neighbour': kx > 1}
        f1 = lambda key: _f(metrics[key]['centerline_f1_50nm'])
        labels = {'raw': 'raw (MAD grey)', 'brush': 'brush (annotator)', 'unknown': 'unknown U (amber) + bg0 lumen (blue)',
                  'A1': 'A1_eroded_L1 (RD-M1, p>=0.5)', 'frangi': 'frangi_dark_ridge (classical)',
                  'C2_p05': f'C2 nnPU p>=0.5  F1@50 {f1("C2_p05")}', 'C2_fold_cal': f'C2 nnPU fold_cal  F1@50 {f1("C2_fold_cal")}',
                  'C3_p05': f'C3 dense-0 p>=0.5  F1@50 {f1("C3_p05")}',
                  'C3_fold_cal': f'C3 dense-0 fold_cal  F1@50 {f1("C3_fold_cal")}'}
        bstr = lambda c: '/'.join('B' if v['bridged'] else ('-' if v['evaluable'] else 'x')
                                  for v in gap_meta['records'][f'{c}_fixed_p05'].values())
        gap_labels = {'pre_img': f'gap{FIG_GAP_INDEX} pre (original)', 'post_img': f'gap{FIG_GAP_INDEX} post ({_f(gap_nm, 1)} nm)',
                      'C2_pre': 'C2 pre (p>=0.5)', 'C2_post': f'C2 post seeds {bstr("C2")}',
                      'C3_pre': 'C3 pre (p>=0.5)', 'C3_post': f'C3 post seeds {bstr("C3")}'}
        title = [f'{fid}  |  {f["px"]:.4f} nm/px  |  dev CV OOF (fold {k}), seed-majority of 3 seeds  |  zero retraining',
                 f'Data: {DATASET_ATTRIBUTION}']
        sheet = _contact_sheet(fid, layers, labels, gl_up, gap_labels, title)
        p = fig_dir / f'{fid}_contact_sheet.png'
        ffiles['contact_sheet'] = {'path': splits.rel(p, REPO), **write_png_stripped(p, sheet)}
        files[fid] = ffiles
        frames_meta[fid] = {'px_nm': f['px'], 'fold': k, 'shape': list(f['img'].shape), 'image_sha256': f['image_sha256'],
                            'frame_metrics': metrics, 'gap': gap_meta,
                            'gap_post_label_key': 'per seed (42/137/2026 order): B = bridged, - = evaluable not bridged, '
                                                  'x = not evaluable'}
    n_png = sum(len(v) for v in files.values())
    manifest = json_safe({
        'schema_version': 'bm_1_11_rd_m2b_figures/v1', 'date_jst': DATE_JST, 'attribution': DATASET_ATTRIBUTION,
        'licence': 'CC-BY-4.0', 'annotator_clarification': ANNOTATOR_CLARIFICATION, 'metadata_stripped': True,
        'png_writer': 'PIL.Image.fromarray(np.asarray(rgb, np.uint8), mode="RGB").save(path, format="PNG") with no '
                      'pnginfo / icc_profile / exif / dpi; every PNG re-opened and Image.info verified empty (zero EXIF, '
                      'iCCP, tEXt / iTXt / zTXt, pHYs) per PUBLIC_REPO_SOP section 8',
        'zero_retraining': True, 'gpu_checkpoints_loaded': 0, 'command': command,
        'split_label': 'dev only (grouped 4-fold CV OOF of one specimen); qualitative, not held-out',
        'sources': {'C2': f'{splits.rel(runs_dir, REPO)}/oof|crops/{C2_ARM}/<frame>.npz (float32 logits)',
                    'C3': f'{splits.rel(runs_dir, REPO)}/oof|crops/{C3_ARM}/<frame>.npz (float32 logits)',
                    'fold_cal_rules': f'{splits.rel(runs_dir, REPO)}/eval/<arm>.json calibration.per_seed (stored, '
                                      'unchanged)',
                    'A1': f'{A1_OOF}/<frame>.npz (float16 prob, seed-majority >= 0.5)',
                    'frangi': 'M1.classical_predict("frangi_dark_ridge") >= 0.5'},
        'layers': {'raw': 'frame grey, 0.5-99.5 percentile stretch', 'brush': 'annotator brush (green)',
                   'unknown': 'U = (eroded == 255) & ~brush (amber), bg0 audited empty lumen (blue), brush contour',
                   'A1 / frangi / C2_* / C3_*': 'mask (magenta, alpha 0.55) on raw + brush contour (green)',
                   'gap0_*': 'gap 0 crop: pre = original, post = inserted gap (cyan route); C2 / C3 = seed-majority '
                             'fixed_p05 contour (red); nearest-neighbour upscaled for legibility'},
        'colors_rgb': FIG_COLORS, 'frames': frames_meta, 'files': files, 'n_png': n_png})
    M1.write_json(fig_dir / 'manifest.json', manifest)
    mp_ = fig_dir / 'manifest.json'
    log(f'figures: {n_png} metadata-stripped PNGs -> {splits.rel(fig_dir, REPO)}')
    return {'status': 'EXPORTED', 'manifest': splits.rel(mp_, REPO), 'manifest_sha256': _sha256_file(mp_),
            'n_png': n_png, 'metadata_stripped': True, 'attribution': DATASET_ATTRIBUTION, 'frames': list(FIG_FRAMES),
            'contact_sheets': [files[fid]['contact_sheet']['path'] for fid in FIG_FRAMES]}


def run_from_cache(args, argv, t_start: float) -> int:
    """``--refresh-report`` and/or standalone ``--export-figures``: CPU only, no training, no re-scoring, no threshold
    change; reads run_state.json + eval/<arm>.json (+ the frame-derived report cache)."""
    runs_dir, out_dir = REPO / args.runs, REPO / args.out
    sp = M1.verify_split()
    split = sp['split']
    G['split'] = split
    folds = split['tem_cv_folds']
    G['cv_frames'] = [f for k in sorted(folds) for f in folds[k]['val']]
    prot_before = protected_status()
    if prot_before is None or prot_before.strip():
        raise SystemExit(f'HARD STOP: frozen 1.11 / RD-M0..M2 / DEC-41a paths are not clean: {prot_before!r}')
    led_before = _sha256_file(REPO / LEDGER) if (REPO / LEDGER).is_file() else None
    state = json.loads((runs_dir / 'run_state.json').read_text(encoding='utf-8'))
    if state.get('smoke'):
        raise SystemExit('HARD STOP: run_state.json is a smoke state')
    arms_eval, b1_eval = load_eval_caches(runs_dir, state)
    cmd = command_string(argv if argv is not None else sys.argv[1:])
    figures = export_figures(runs_dir, split, arms_eval, args.workers, cmd) if args.export_figures else None
    if args.refresh_report:
        producing = producing_run_of(out_dir)
        _STATE['selected_pi_u'] = state.get('selected_pi_u')
        clock = GpuClock(DEC41A_GPU_CAP_H, state.get('gpu_s', 0.0), state.get('gpu_parts', {}))
        ledger_pre = read_ledger()
        prior_h = sum(m['gpu_hours'] for k, m in ledger_pre['milestones'].items() if k != LEDGER_KEY)
        fi, cache_info = load_or_build_report_frame_inputs(runs_dir, sp, arms_eval, args.workers, cmd)
        mfg = load_or_build_matched_fg(runs_dir, sp, arms_eval, args.workers, cmd)
        summary = build_summary(argv=argv, smoke=False, eval_only=False, refresh_report=True, sp=sp, seeds=SEEDS,
                                runs_dir=runs_dir, arms_eval=arms_eval, b1_eval=b1_eval,
                                arm_status=copy.deepcopy(state['arm_status']), pi_sel=state.get('pi_u_selection'),
                                clock=clock, prior_s=float(state.get('prior_dec41a_s', 0.0)),
                                prior_rec=state.get('prior_dec41a_record'), prior_h=prior_h,
                                device_name=state.get('device'), bank_info=state.get('l1_null_bank', {}),
                                led=ledger_pre, frame_inputs=fi, t_start=t_start, report_cache=cache_info,
                                figures=figures, producing_run=producing,
                                producing_forbidden=state.get('forbidden_dependencies_absent'), matched_fg=mfg)
        summary = write_report(summary, out_dir)
        log(f'refresh-report: status {summary["status"]} selected {summary["selected_dec41a_arm"]} unlock_rd_m3 '
            f'{summary["unlock_rd_m3"]}; protected clean {summary["protected_paths_clean_after_run"]} -> '
            f'{splits.rel(out_dir, REPO)}')
    led_after = _sha256_file(REPO / LEDGER) if (REPO / LEDGER).is_file() else None
    if led_after != led_before:
        raise SystemExit('HARD STOP: the GPU ledger changed during a CPU-only report / figure run')
    log(f'done (CPU only, ledger unchanged) in {time.time() - t_start:.1f} s')
    return 0


# ================================================================================================ main ==
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', default=DEFAULT_OUT)
    ap.add_argument('--runs', default=DEFAULT_RUNS)
    ap.add_argument('--workers', type=int, default=32)
    ap.add_argument('--smoke', action='store_true', help='3 optimiser steps, seed 42; runs/1_11_rd/m2b_smoke only')
    ap.add_argument('--eval-only', action='store_true', help='no GPU: re-score saved float32 logits')
    ap.add_argument('--resume', action='store_true', help='reuse COMPLETED arms of runs_dir/run_state.json (their saved '
                    'float32 logits are re-scored, not retrained) and the recorded DEC-41a GPU clock')
    ap.add_argument('--stop-after', default=None, choices=list(ARMS), help='save state and exit after this arm')
    ap.add_argument('--refresh-report', action='store_true',
                    help='CPU only, deterministic: rebuild summary_m2b.json + NOTES.md from runs_dir/run_state.json + '
                         'runs_dir/eval/<arm>.json (no training, no re-scoring, no threshold change)')
    ap.add_argument('--export-figures', action='store_true',
                    help='write metadata-stripped qualitative PNGs + manifest to runs_dir/figures from saved OOF / crop '
                         'logits (no checkpoint loaded); standalone or with --refresh-report / --eval-only')
    args = ap.parse_args(argv)
    if args.smoke and args.eval_only:
        raise SystemExit('--smoke and --eval-only are exclusive')
    if args.refresh_report and (args.smoke or args.eval_only):
        raise SystemExit('--refresh-report is exclusive with --smoke and --eval-only')
    if args.export_figures and args.smoke:
        raise SystemExit('--export-figures is exclusive with --smoke (needs the full 3-seed run)')
    cache_only = args.refresh_report or (args.export_figures and not args.eval_only)
    if cache_only and (args.resume or args.stop_after):
        raise SystemExit('--refresh-report / standalone --export-figures never train: drop --resume / --stop-after')
    t_start = time.time()
    if cache_only:
        return run_from_cache(args, argv, t_start)
    seeds = (42,) if args.smoke else SEEDS
    runs_dir = REPO / (SMOKE_RUNS if args.smoke else args.runs)
    out_dir = runs_dir / 'smoke_report' if args.smoke else REPO / args.out
    runs_dir.mkdir(parents=True, exist_ok=True)
    workers = args.workers
    ctx = mp.get_context('fork')

    # ---- step 0: split, protected paths, ledger ----
    sp = M1.verify_split()
    split = sp['split']
    log(f'split verified sha256={sp["sha256"]}')
    prot_before = protected_status()
    if prot_before is None or prot_before.strip():
        raise SystemExit(f'HARD STOP: frozen 1.11 / RD-M0..M2 / DEC-41a paths are not clean: {prot_before!r}')
    ledger_pre = read_ledger()
    prior_h = sum(m['gpu_hours'] for k, m in ledger_pre['milestones'].items() if k != LEDGER_KEY)
    if prior_h + DEC41A_GPU_CAP_H > TOTAL_GPU_CAP_H:
        raise SystemExit('HARD STOP: the DEC-41a cap would push the cumulative ledger past 24 GPU-h')
    m1s = json.loads((REPO / M1_SUMMARY).read_text(encoding='utf-8'))
    if m1s['split']['sha256'] != sp['sha256']:
        raise SystemExit('HARD STOP: RD-M1 summary built on another split')
    G['split'] = split
    folds = split['tem_cv_folds']
    G['cv_frames'] = [f for k in sorted(folds) for f in folds[k]['val']]

    # ---- step 1: reviewed frames, geometry, gap plans, distractor sites ----
    bg_manifest = json.loads((REPO / M1.BG_MANIFEST).read_text(encoding='utf-8'))
    frames = M1.load_frames(split, bg_manifest)
    G['frames'] = frames
    G['nonai'] = load_script_module('mic_1_11_nonai_benchmark')
    with ctx.Pool(min(workers, 9)) as pool:
        res = pool.map(M1._geom_worker, list(frames))
    G['geom'] = {fid: g for fid, g, _, _ in res}
    G['plans'] = {fid: p for fid, _, p, _ in res if fid != DET05}
    gap_plan_info = {fid: i for fid, _, _, i in res if i is not None}
    if json.loads(json.dumps(gap_plan_info)) != m1s['gap_plan_info']:
        raise SystemExit('HARD STOP: gap-insertion plans differ from RD-M1 (shared plans required)')
    with ctx.Pool(min(workers, 8)) as pool:
        G['distractors'] = dict(pool.map(M2._distractor_worker, G['cv_frames']))
    G['feats_gray'] = {f: FL.mad_normalize(frames[f]['img'], stats=frames[f]['norm_stats'])[None] for f in frames}
    with ctx.Pool(9) as pool:
        G['feats_l1'] = dict(pool.map(_l1_frame_worker, list(frames)))
        G['ori'] = {f: (u, w) for f, u, w in pool.map(M1._ori_worker, list(frames))}
    log('frames, geometry, gap plans, distractor sites, L1 channels ready')

    state_path = runs_dir / 'run_state.json'
    arms_eval: dict[str, dict] = {}
    arm_status: dict[str, dict] = {}
    b1_eval: dict | None = None
    bank_info: dict = {}
    keep = ('train_info', 'pi_u', 'steps', 'seeds')
    if args.eval_only:
        state = json.loads(state_path.read_text(encoding='utf-8'))
        _STATE['selected_pi_u'] = state.get('selected_pi_u')
        clock = GpuClock(DEC41A_GPU_CAP_H, state.get('gpu_s', 0.0), state.get('gpu_parts', {}))
        prior_s, prior_rec = float(state.get('prior_dec41a_s', 0.0)), state.get('prior_dec41a_record')
        device_name = state.get('device')
        arm_status = state['arm_status']
        bank_info = state.get('l1_null_bank', {})
        for arm, st in arm_status.items():
            if st['status'] != 'COMPLETED':
                continue
            store, crops, tstore = load_logits(arm, runs_dir, st['seeds'])
            ev = {**evaluate_store(arm, store, crops, tstore, workers), **{k: st[k] for k in keep}}
            drop_eval_state()
            if arm == B1_CAL:
                b1_eval = ev
            else:
                arms_eval[arm] = ev
            log(f'  re-scored {arm}')
        pi_sel = state.get('pi_u_selection')
    else:
        import torch
        device = torch.device('cuda')
        device_name = torch.cuda.get_device_name(0)
        G['dinov2_pristine'] = VL.load_dinov2_base()
        clock, prior_s, prior_parts = fresh_clock(ledger_pre, accumulate=not args.smoke)
        prior_rec = ({'gpu_wall_s': round(prior_s, 1), 'gpu_hours': round(prior_s / 3600.0, 4), 'parts_s': prior_parts,
                      'note': 'GPU time already recorded under RD-M2b-DEC41a before this run (aborted pre-patch '
                              'attempt(s)); accumulated into this run\'s clock, never reset (fix #5)'}
                     if prior_s > 0 else None)
        state = {'arm_status': arm_status, 'device': device_name, 'smoke': bool(args.smoke),
                 'prior_dec41a_s': prior_s, 'prior_dec41a_record': prior_rec}
        pi_sel = None
        if args.resume and state_path.is_file():
            prev = json.loads(state_path.read_text(encoding='utf-8'))
            if bool(prev.get('smoke')) != bool(args.smoke):
                raise SystemExit('HARD STOP: --resume state is from a different smoke mode')
            arm_status.update({a: v for a, v in prev['arm_status'].items() if v['status'] == 'COMPLETED'})
            if args.smoke:      # smoke runs never touch the ledger: no ledger reconciliation
                clock = GpuClock(DEC41A_GPU_CAP_H, prev.get('gpu_s', 0.0), prev.get('gpu_parts', {}))
                prior_s, prior_rec = float(prev.get('prior_dec41a_s', 0.0)), prev.get('prior_dec41a_record')
            else:
                clock, prior_s, prior_rec = reconcile_resume_clock(prev, ledger_pre)
            state.update({'prior_dec41a_s': prior_s, 'prior_dec41a_record': prior_rec,
                          'resumed': int(prev.get('resumed', 0)) + 1})
            log(f'resuming: completed arms {sorted(arm_status)}; DEC-41a GPU so far {clock.hours:.3f} h')
        log(f'DEC-41a clock starts at {clock.s:.1f} s ({clock.hours:.4f} GPU-h; prior recorded DEC-41a {prior_s:.1f} s)')

        # ---- off-clock L1 contrast-null bank (fix #5): built before any GpuClock section ----
        G['null_banks'] = {}
        if arm_status.get('C1_L1_nnPU', {}).get('status') != 'COMPLETED':
            t0 = time.time()
            G['null_banks']['unet'] = build_l1_null_bank('unet', G['cv_frames'], workers)
            bank_info['unet'] = {'frames': list(G['null_banks']['unet']), 'n_per_frame': L1_NULL_BANK_PER_FRAME,
                                 'patch_px': C1_TRAIN['patch_size'], 'seed': L1_NULL_BANK_SEED,
                                 'cpu_wall_s': round(time.time() - t0, 1), 'gpu_clock_s_during_build': 0.0,
                                 'clock_s_before_build': round(clock.s, 1)}
            log(f'off-clock L1 null bank (unet): {len(G["null_banks"]["unet"])} frames x {L1_NULL_BANK_PER_FRAME} '
                f'in {time.time() - t0:.1f}s CPU (GPU clock unchanged at {clock.s:.1f}s)')
        state['l1_null_bank'] = bank_info

        def persist():
            state.update({'gpu_s': clock.s, 'gpu_parts': clock.parts, 'selected_pi_u': _STATE.get('selected_pi_u'),
                          'pi_u_selection': _STATE.get('pi_u_selection'),
                          'forbidden_dependencies_absent': forbidden_modules_absent()})
            save_state(runs_dir, state)
            if not args.smoke:
                write_ledger(clock, 'DEC-41a/DEC-41b C1 -> C2 -> C3 (in progress)', device_name, prior_rec)

        def null_bank_for(arm):
            fam, kind = ARMS[arm]['family'], ARMS[arm]['input']
            if kind != 'l1':
                return None
            if fam not in G['null_banks']:
                t0 = time.time()
                G['null_banks'][fam] = build_l1_null_bank(fam, G['cv_frames'], workers)
                bank_info[fam] = {'frames': list(G['null_banks'][fam]), 'n_per_frame': L1_NULL_BANK_PER_FRAME,
                                  'patch_px': VFM_TRAIN['patch_size'], 'seed': L1_NULL_BANK_SEED,
                                  'cpu_wall_s': round(time.time() - t0, 1), 'gpu_clock_s_during_build': 0.0}
            return G['null_banks'][fam]

        def rescore(arm, st):
            cache = runs_dir / 'eval' / f'{arm}.json'
            if cache.is_file():
                log(f'reusing completed {arm}: cached evaluation of its saved float32 logits (no retraining)')
                return json.loads(cache.read_text(encoding='utf-8'))
            log(f're-scoring completed {arm} from saved float32 logits (no retraining)')
            store, crops, tstore = load_logits(arm, runs_dir, st['seeds'])
            ev = {**evaluate_store(arm, store, crops, tstore, workers), **{k: st[k] for k in keep}}
            drop_eval_state()
            M1.write_json(cache, ev)
            return ev

        def finish(arm, r):
            if r['status'] != 'COMPLETED':
                arm_status[arm] = {'status': r['status'], 'reason': r['reason']}
                if r.get('models_done'):
                    arm_status[arm].update({'models_done': r['models_done'], 'gpu_s': round(r['gpu_s'], 1),
                                            'train_info': r['train_info'],
                                            'partial_logits_flushed': f'{splits.rel(runs_dir, REPO)}/oof/{arm}'})
                log(f'  {arm}: {r["status"]} ({r["reason"]})')
                return None
            arm_status[arm] = {'status': 'COMPLETED', **{k: r[k] for k in keep}, 'gpu_s': round(r['gpu_s'], 1)}
            ev = {**evaluate_store(arm, r['store'], r['crops'], r['train_store'], workers), **{k: r[k] for k in keep}}
            drop_eval_state()
            M1.write_json(runs_dir / 'eval' / f'{arm}.json', ev)
            for mode in DECISION_MODES:
                g = ev[mode]['gate_metrics']
                log(f'  {arm} [{mode}]: fg {g["pred_fg_frac"]:.4f} F1@50 {g["centerline_f1_50nm"]:.4f} '
                    f'clDice {g["cldice"]:.4f} distFP {g["distractor_fp_pct"]} FBR {g["false_bridge_rate"]} '
                    f'gaps {g["n_gaps_evaluable"]}')
            return ev

        def do_arm(arm):
            fam = ARMS[arm]['family']
            if arm_status.get(arm, {}).get('status') == 'COMPLETED':
                st = arm_status[arm]
                if st.get('pi_u') != resolve_pi_u(arm):
                    raise SystemExit(f'HARD STOP: resumed {arm} pi_u {st.get("pi_u")} != {resolve_pi_u(arm)}')
                arms_eval[arm] = rescore(arm, st)
                return
            steps = 3 if args.smoke else (C1_TRAIN['steps'] if fam == 'unet' else VFM_TRAIN['updates'])
            log(f'training {arm} ({fam}, pi_u={ARMS[arm]["pi_u"]} -> {resolve_pi_u(arm)}) steps {steps}')
            bank = null_bank_for(arm)                         # off-clock (outside every GpuClock section)
            ev = finish(arm, run_arm(arm, seeds, steps, runs_dir, device, clock, on_model=persist, null_bank=bank))
            if ev is not None:
                arms_eval[arm] = ev
            persist()
            if args.stop_after == arm:
                log(f'--stop-after {arm}: state saved; resume with --resume')
                raise SystemExit(0)

        # ---- step 2: matched calibrated B1_L1geom comparator (frozen RD-M1 checkpoints, eval() only) ----
        if arm_status.get(B1_CAL, {}).get('status') == 'COMPLETED':
            b1_eval = rescore(B1_CAL, arm_status[B1_CAL])
        else:
            log(f'{B1_CAL}: float32 re-inference of the frozen RD-M1 B1_L1geom checkpoints (eval only)')
            b1_eval = finish(B1_CAL, infer_frozen_b1(seeds, runs_dir, device, clock))
            persist()

        # ---- step 3: C1 -> C2 -> C3 (DEC-41b order) ----
        for arm in ('C1_gray_nnPU_pi005', 'C1_gray_nnPU_pi025'):
            do_arm(arm)
        pi_sel = select_pi_u({ARMS[a]['pi_u']: {m: arms_eval[a][m]['gate_metrics'] for m in DECISION_MODES}
                              for a in ('C1_gray_nnPU_pi005', 'C1_gray_nnPU_pi025') if a in arms_eval})
        _STATE['selected_pi_u'] = pi_sel['selected_pi_u']
        _STATE['pi_u_selection'] = pi_sel
        log(f'selected_pi_u = {pi_sel["selected_pi_u"]} ({pi_sel["reason"]}; {PI_U_DISCLOSURE})')
        for arm in MAIN_ORDER[2:]:
            do_arm(arm)
        gm_now = {a: arms_eval[a][CAL_MODE]['gate_metrics'] for a in arms_eval}
        cond_now = conditional_decisions(gm_now, clock.hours)
        if cond_now['C2_L1_dinov2b_lora_nnPU']['status'] == 'TRIGGERED':
            do_arm('C2_L1_dinov2b_lora_nnPU')
        state.update({'gpu_s': clock.s, 'gpu_parts': clock.parts, 'pi_u_selection': pi_sel,
                      'selected_pi_u': _STATE.get('selected_pi_u'),
                      'forbidden_dependencies_absent': forbidden_modules_absent()})
        save_state(runs_dir, state)
        del G['dinov2_pristine']
        G.pop('null_banks', None)

    # ---- frame-derived report inputs (U diagnostic, frozen baselines, read ledger) + cache for --refresh-report ----
    cmd = command_string(argv if argv is not None else sys.argv[1:])
    frame_inputs = build_report_frame_inputs(runs_dir, arms_eval, workers, split, bg_manifest, gap_plan_info,
                                             report_cache_fingerprint(sp['sha256'], arms_eval), cmd,
                                             'this run (geometry workers; verified identical to RD-M1)')
    write_report_cache(runs_dir, frame_inputs)
    mfg = None if args.smoke else load_or_build_matched_fg(runs_dir, sp, arms_eval, workers, cmd)

    # ---- ledger ----
    if not args.smoke and not args.eval_only:
        led = write_ledger(clock, 'DEC-41a/DEC-41b C1 -> C2 -> C3 complete (B1_L1geom_cal re-inference + C1 pair + '
                                  'C1_L1 + C2 + C3, F0..F3 x 3 seeds); conditional arms per conditional_arms; '
                                  'cumulative over every DEC-41a attempt', device_name, prior_rec)
    else:
        led = read_ledger()
    figures = export_figures(runs_dir, split, arms_eval, workers, cmd) if args.export_figures else None
    summary = build_summary(argv=argv, smoke=args.smoke, eval_only=args.eval_only, refresh_report=False, sp=sp,
                            seeds=seeds, runs_dir=runs_dir, arms_eval=arms_eval, b1_eval=b1_eval, arm_status=arm_status,
                            pi_sel=pi_sel, clock=clock, prior_s=prior_s, prior_rec=prior_rec, prior_h=prior_h,
                            device_name=device_name, bank_info=bank_info, led=led, frame_inputs=frame_inputs,
                            t_start=t_start, report_cache={'used_cache': False, 'built_by_command': cmd,
                                                           'path': splits.rel(runs_dir / 'eval' / REPORT_CACHE_NAME,
                                                                              REPO)},
                            figures=figures, producing_run=producing_run_of(out_dir) if args.eval_only else None,
                            producing_forbidden=state.get('forbidden_dependencies_absent'), matched_fg=mfg)
    write_report(summary, out_dir)
    log(f'done: status {summary["status"]} selected {summary["selected_dec41a_arm"]} unlock_rd_m3 '
        f'{summary["unlock_rd_m3"]}; DEC-41a GPU {clock.hours:.3f} h; wall {time.time() - t_start:.0f} s -> '
        f'{splits.rel(out_dir, REPO)}')
    return 0


def forbidden_modules_absent() -> dict:
    bad = ('timm', 'peft', 'ultralytics', 'bm3d')
    return {m: m not in sys.modules for m in bad}


# ================================================================================================ notes ==
def _f(v, n=3):
    if v is None:
        return 'n/a'
    if isinstance(v, (int, float)):
        return f'{v:.{n}f}' if isinstance(v, float) else str(v)
    return str(v)


def render_notes(s: dict) -> str:
    ps = s['pi_u_selection'] or {}
    L = [f'# RD-M2b (DEC-41a + DEC-41b) — Challenge 1.11 supervision & dinov2-base LoRA unblock ({s["date_jst"]})', '',
         f'**Split: dev only** — {s["split_label"]}. Split sha256 `{s["split"]["sha256"]}` verified before training. '
         f'Source: `{DEFAULT_OUT}/summary_m2b.json`.', '',
         f'- Command: `{s["command"]}`', f'- Base commit: `{s["git_base_commit"]}`; smoke={s["smoke"]}; '
         f'eval_only={s["eval_only"]}',
         f'- VFM: `{s["vfm"]["model_id"]}@{s["vfm"]["revision"]}` ({s["vfm"]["licence"]}), offline, LoRA r=16/alpha=16 '
         'on q/k/v of all 12 blocks, MIT 3-scale stem + 4-stage decoder',
         f'- Forbidden dependencies absent (producing run): {s["vfm"]["forbidden_dependencies_absent"]} (source: '
         f'{s["vfm"].get("forbidden_dependencies_source", "n/a")}); refresh process (separate, not a producing-run '
         f'observation): {s["vfm"].get("refresh_process_forbidden_dependencies_absent", "n/a")}',
         f'- Frames opened: {len(s["frames_read"])} reviewed TEM; prohibited {s["prohibited_frames_opened"]}; pool '
         f'{s["unlabelled_pool_frames_read"]}; reserved {s["reserved_frames_read"]}; SBF-SEM {s["sbfsem_frames_read"]}; '
         f'{len(s.get("opened_paths_verified", {}))} opened PNG paths verified',
         f'- Order (DEC-41b): `{" -> ".join(s["protocol"]["order"])}` — {s["protocol"]["order_rationale"]}',
         f'- Calibration `{CAL_MODE}`: {s["protocol"]["calibration"]["selection"]}', '',
         '## Decision', '',
         f'- **status: `{s["status"]}`**, selected_dec41a_arm: `{s["selected_dec41a_arm"]}`, '
         f'**unlock_rd_m3: {s["unlock_rd_m3"]}**',
         f'- Gate rule: {s["dec41a_gates"]["rule"]}',
         f'- selected_pi_u: `{s["selected_pi_u"]}` ({ps.get("reason")}); eligible ({ps.get("eligibility_mode")} only) '
         f'{ps.get("feasible")}; calibrated F1@50 {ps.get("calibrated_f1_50nm")}; calibrated fg '
         f'{ps.get("calibrated_pred_fg_frac")}',
         f'- pi_U disclosure: {ps.get("dev_selection_disclosure", PI_U_DISCLOSURE)}', '']
    hd = s.get('c3_historical_loss_disclosure')
    if hd:
        L += ['### Historical C3 loss deviation (B-2 / B-3 / R-5 disclosure)', '',
              f'- {hd["arm"]} (`{hd["producing_commit"]}` / this run) was trained while `dense0_bce_dice_loss` '
              f'{hd["historical_behaviour"]}; specified: {hd["specified_loss"]}.',
              f'- Fix: {hd["fix"]}. Retrained: {hd["retrained"]} ({hd["retraining_policy"]}).',
              f'- Affects {", ".join(hd["affects"])} only; unaffected: {"; ".join(hd["unaffected"])}; status / '
              f'unlock_rd_m3 changed: {hd["status_or_unlock_changed"]}. Found by: {hd["found_by"]}.', '']
    g = s['dec41a_gates']
    L += ['| bar | arm | passes | failed checks |', '|---|---|---|---|']
    for a, r in g['c2_winning_bar'].items():
        L.append(f'| C2 winning | {a} | {r["passes"]} | {", ".join(r.get("failed", [])) or "-"} |')
    r = g['c3_dense0_promotion_bar']
    L.append(f'| C3 promotion | C3_dense0_ablation | {r["passes"]} | {", ".join(r.get("failed", [])) or "-"} |')
    for a, r in g['minimum_floor'].items():
        L.append(f'| floor | {a} | {r["passes"]} | {", ".join(r.get("failed", [])) or "-"} |')
    L += ['', f'Fixed p >= 0.5 diagnostic gates: status `{s["dec41a_gates_fixed_p05_diagnostic"]["status"]}`, '
          f'selected `{s["dec41a_gates_fixed_p05_diagnostic"]["selected_dec41a_arm"]}` (diagnostic only).', '',
          '## Arms (dev CV, 8 frames x seeds; F1/clDice/fg/distFP unrounded gate metrics)', '',
          '| arm | rule | pred_fg_frac | F1@50 | F1@25 | clDice | msDice10 | ASSD nm | AUC all | AUC nonblank | null FP % '
          '| bg FP | distractor FP % | collagen FP % | membrane FP % | FBR | gap recall | gaps eval/32 | source |',
          '|' + '---|' * 19]
    for row in s['supervision_comparison_3way']['rows']:
        L.append('| ' + ' | '.join([row['method'], row['decision_rule'], _f(row['pred_fg_frac'], 4),
                                    _f(row['centerline_f1_50nm'], 4), _f(row['centerline_f1_25nm'], 4),
                                    _f(row['cldice'], 4), _f(row['ms_dice_10nm'], 4), _f(row['assd_nm'], 1),
                                    _f(row['window_roc_auc_all']), _f(row['window_roc_auc_nonblank']),
                                    _f(row['shifted_null_fp_pct'], 2), _f(row['confirmed_bg_fp_rate'], 4),
                                    _f(row['distractor_fp_pct'], 2), _f(row['collagen_fp_pct'], 2),
                                    _f(row['membrane_fp_pct'], 2), _f(row['false_bridge_rate']),
                                    _f(row['gap_recall']), _f(row['n_gaps_evaluable'], 1),
                                    row['source'].split(' (')[0] if row['source'].startswith('bench') else 'this run'])
                 + ' |')
    L += ['', '## Arm status, calibration and detection stress', '']
    for a, st in s['arm_status'].items():
        ev = s['dec41a_arms'].get(a) or (s['b1_l1geom_calibrated_comparator'] if a == B1_CAL else None)
        extra = ''
        if ev and CAL_MODE in ev:
            c = ev['calibration']
            rules = sorted({v['rule']['name'] for ps_ in c['per_seed'].values() for v in ps_.values()})
            d05 = ev[CAL_MODE]['detection_stress_05']
            extra = (f'; pi_u {ev.get("pi_u")}; {CAL_MODE} rules used {rules}; infeasible folds '
                     f'{c["n_infeasible_folds"]}; 05 (calibrated) F1@50 {_f(d05["headline"]["centerline_f1_50nm"])} '
                     f'fg {_f(d05.get("pred_fg_frac"), 4)}')
        if st.get('models_done'):
            extra += f'; models done before stop {st["models_done"]} (logits flushed)'
        L.append(f'- `{a}`: {st["status"]}{(" — " + st["reason"]) if st.get("reason") else ""}{extra}')
    d = s['n_defit_steps']
    L += ['', '## nnPU defitting (n_defit_steps)', '', f'- Definition: {d["definition"]}',
          f'- Total n_defit_steps: **{d["total_n_defit_steps"]}**']
    for a, v in d['per_arm'].items():
        L.append(f'- `{a}`: n_defit_steps {v["n_defit_steps"]} / {v["n_updates"]} updates; defit nnPU evaluations '
                 f'{v["n_defit_nnpu_evaluations"]} / {v["n_nnpu_evaluations"]}')
    u = s['unknown_region_c2_vs_c3_diagnostic']
    L += ['', '## "Unknown"-region diagnostic (C2 nnPU vs C3 dense-0 on unannotated tissue U)', '']
    if u.get('status') == 'COMPUTED':
        L += [f'- {u["definition"]}', f'- U pixels (8 CV frames): {u["n_U_px"]}']
        for mode, blk in ((CAL_MODE, u), ('fixed_p05', u.get('fixed_p05'))):
            if not blk:
                continue
            L += ['', f'**{mode} seed-majority masks**', '',
                  '| region | % of U (pooled) | frac of U (macro) | mean MAD intensity | mean grad mag (10 nm) |',
                  '|---|---|---|---|---|']
            for k in UNKNOWN_REGIONS:
                v = blk['pooled'][k]
                pct = v.get('pct_of_U', None if v['frac_of_U'] is None else 100.0 * v['frac_of_U'])
                L.append(f'| {k} | {_f(pct, 2)} | {_f(v["macro_frac_of_U"], 4)} | '
                         f'{_f(v["mean_mad_intensity"], 4)} | {_f(v["mean_grad_mag_10nm"], 4)} |')
            sh = blk.get('painted_share_of_U') or {}
            L += ['', f'- {mode}: total painted share of U — C2 (C2_only + both) '
                  f'{_f((sh.get("C2") or {}).get("pct_of_U"), 2)} %, C3 (C3_only + both) '
                  f'{_f((sh.get("C3") or {}).get("pct_of_U"), 2)} %; C2_only minus bg_U: MAD intensity '
                  f'{_f(blk["c2_only_minus_bg_U"]["mean_mad_intensity"], 4)}, gradient magnitude '
                  f'{_f(blk["c2_only_minus_bg_U"]["mean_grad_mag_10nm"], 4)}']
        L += [f'- Caveat: {u["caveat"]}']
    else:
        L.append(f'- {u.get("status")}: {u.get("reason")}')
    mf = s.get('matched_foreground_c2_vs_c3_descriptive')
    if mf:
        L += ['', '## Matched-foreground C2 vs C3 (descriptive dev, 0 GPU-h, Addendum #8)', '',
              f'- {mf.get("disclosure", MATCHED_FG_DISCLOSURE)}']
        if mf.get('status') == 'COMPUTED':
            L += [f'- Method: {mf.get("method", MATCHED_FG_METHOD)}',
                  f'- All |pooled fg - target| <= {mf["tolerance"]}: {mf["all_fg_match_ok"]}; cache '
                  f'`{(mf.get("cache") or {}).get("path")}` (used {(mf.get("cache") or {}).get("used_cache")})', '',
                  '| target | arm | fg | logit thr s42 / s137 / s2026 | F1@50 | rec@50 | prec@50 | clDice | msDice10 | '
                  'ASSD nm | null FP % | distractor FP % | FBR | gaps eval/ins |', '|' + '---|' * 14]
            for tname, blk in mf['per_target'].items():
                for a in (C2_ARM, C3_ARM):
                    v, ps_ = blk['arms'][a]['metrics'], blk['arms'][a]['per_seed']
                    thr_ = ' / '.join(_f((ps_.get(sd) or {}).get('logit_threshold'), 3) for sd in ('42', '137', '2026'))
                    L.append(f'| {tname} ({_f(100.0 * blk["target_fg"], 2)} %) | {a} | {_f(v["pred_fg_frac"], 5)} | '
                             f'{thr_} | {_f(v["centerline_f1_50nm"], 4)} | {_f(v["centerline_recall_50nm"], 4)} | '
                             f'{_f(v["centerline_precision_50nm"], 4)} | {_f(v["cldice"], 4)} | '
                             f'{_f(v["ms_dice_10nm"], 4)} | {_f(v["assd_nm"], 1)} | {_f(v["shifted_null_fp_pct"], 2)} '
                             f'| {_f(v["distractor_fp_pct"], 2)} | {_f(v["false_bridge_rate"], 4)} | '
                             f'{_f(v["n_gaps_evaluable"], 1)}/{_f(v["n_gaps_inserted"], 0)} |')
            for tname, blk in mf['per_target'].items():
                d = blk['delta_c2_minus_c3']
                L.append(f'- {tname}: C2 - C3 F1@50 {_f(d.get("centerline_f1_50nm"), 4)}, clDice '
                         f'{_f(d.get("cldice"), 4)}, distractor FP {_f(d.get("distractor_fp_pct"), 2)} pp, FBR '
                         f'{_f(d.get("false_bridge_rate"), 4)}')
        else:
            L.append(f'- {mf.get("status")}: {mf.get("reason")}')
    sg = s.get('shared_gap_fbr_check') or {}
    if sg:
        L += ['', '## Shared-gap FBR check (fixed_p05 vs fold_cal on the same (seed, frame, gap))', '',
              f'- {s.get("shared_gap_fbr_check_note", SHARED_GAP_NOTE)}', '',
              '| arm | fixed_p05 bridged/eval (FBR) | fold_cal bridged/eval (FBR) | shared n | shared fixed_p05 | '
              'shared fold_cal | delta FBR (shared) | dropped by fold_cal: n, fixed_p05 bridged (FBR) | '
              'gained: n, bridged | drop holds on shared |', '|' + '---|' * 10]
        for a, v in sg.items():
            fx, ca, sh, dr, ga = v['fixed_p05'], v[CAL_MODE], v['shared_evaluable'], v['dropped_by_fold_cal'], \
                v['gained_by_fold_cal']
            name = f'**{a}**' if a in (C2_ARM, C3_ARM) else a
            L.append(f'| {name} | {fx["bridged"]}/{fx["evaluable"]} ({_f(fx["fbr"], 4)}) | {ca["bridged"]}/'
                     f'{ca["evaluable"]} ({_f(ca["fbr"], 4)}) | {sh["count"]} | {sh["fixed_p05_bridged"]}/{sh["count"]} '
                     f'({_f(sh["fixed_p05_fbr"], 4)}) | {sh["fold_cal_bridged"]}/{sh["count"]} ({_f(sh["fold_cal_fbr"], 4)})'
                     f' | {_f(sh["delta_fbr"], 4)} | {dr["count"]}, {dr["fixed_p05_bridged"]} ({_f(dr["fixed_p05_fbr"], 4)})'
                     f' | {ga["count"]}, {ga["fold_cal_bridged"]} | {v["fbr_drop_holds_on_shared_subset"]} |')
        for a in (C2_ARM, C3_ARM):
            if a in sg:
                sh, dr = sg[a]['shared_evaluable'], sg[a]['dropped_by_fold_cal']
                verdict = ('the fold_cal FBR drop holds on the shared subset (same gaps), so it is not only attrition '
                           'of harder gaps' if sg[a]['fbr_drop_holds_on_shared_subset'] else
                           'no FBR drop on the shared subset: the headline change is attrition / composition')
                per = '; '.join(f's{sd}: {p["fixed_p05_bridged"]}/{p["count"]} -> {p["fold_cal_bridged"]}/{p["count"]}'
                                for sd, p in sh['per_seed'].items())
                L.append(f'- **{a}**: shared evaluable {sh["fixed_p05_bridged"]}/{sh["count"]} -> '
                         f'{sh["fold_cal_bridged"]}/{sh["count"]} (delta {_f(sh["delta_fbr"], 4)}; {per}); the '
                         f'{dr["count"]} gaps dropped by fold_cal had fixed_p05 FBR {dr["fixed_p05_bridged"]}/'
                         f'{dr["count"]} — {verdict}.')
    sp_ = s.get('arm_spread_diagnostics') or {}
    if sp_:
        L += ['', '## Arm spread diagnostics (per seed, per frame, detection stress, calibration rules)', '',
              '| arm | rule | F1@50 s42 / s137 / s2026 | seed SD | gaps per seed eval/ins/bridged | bridged/eval '
              '(bridged all/inserted) | per-frame F1@50 min (frame) / max | 05 F1@50 / clDice / fg | rules (infeasible '
              '/ folds; global / q_full) |', '|' + '---|' * 9]
        for a, modes in sp_.items():
            for mode, v in modes.items():
                f1s = ' / '.join(_f(v['per_seed_f1_50nm'].get(sd), 4) for sd in ('42', '137', '2026'))
                gps = ' '.join(f'{g["evaluable"]}/{g["inserted"]}/{g["bridged"]}' for g in v['per_seed_gaps'].values())
                rb, d5, cr = v['raw_bridged_evaluable_total'], v['detection_stress_05'], v['calibration_rule_summary']
                L.append(f'| {a} | {mode} | {f1s} | {_f(v["seed_f1_50nm_sd"], 4)} | {gps} | {rb["bridged_eval"]}/'
                         f'{rb["evaluable"]} ({rb["bridged_all"]}/{rb["total_inserted"]}) | '
                         f'{_f(v["per_frame_min_f1_50nm"], 4)} ({v["per_frame_min_id"]}) / '
                         f'{_f(v["per_frame_max_f1_50nm"], 4)} | {_f(d5["centerline_f1_50nm"], 4)} / '
                         f'{_f(d5["cldice"], 4)} / {_f(d5["pred_fg_frac"], 4)} | {cr["n_infeasible_folds"]}/'
                         f'{cr["n_folds_total"]}; {cr["n_global_rules"]}/{cr["n_quantile_rules"]} '
                         f'{cr["rules_used"]} |')
    fg_ = s.get('qualitative_figures') or {}
    L += ['', '## Qualitative figures (metadata-stripped PNG, CC-BY-4.0 source)', '',
          f'- Status: {fg_.get("status")}; manifest `{fg_.get("manifest")}`; PNGs {fg_.get("n_png")}; metadata stripped '
          f'{fg_.get("metadata_stripped")}; contact sheets {fg_.get("contact_sheets", "see manifest")}',
          f'- Data attribution: {s.get("dataset_attribution", DATASET_ATTRIBUTION)}; annotator rule: '
          f'{s.get("annotator_clarification", ANNOTATOR_CLARIFICATION)}']
    rp = s.get('replay') or {}
    L += ['', '## Replay', ''] + [f'- {k}: `{v}`' for k, v in rp.items() if k != 'notes'] + \
        ([f'- {rp["notes"]}'] if rp.get('notes') else [])
    if s.get('refresh_report') or s.get('producing_run'):
        pr = s.get('producing_run') or {}
        rc = s.get('report_frame_cache') or {}
        L += [f'- Producing run: `{pr.get("command")}` (wall {pr.get("wall_time_s")} s); this report: refresh_report='
              f'{s.get("refresh_report")}, frame cache used {rc.get("used_cache")} (`{rc.get("path")}`)']
    mb = s.get('model_billing_attribution') or {}
    if mb:
        ar, br = mb['author_and_patch_routing'], mb['blind_review_provenance']
        pre, post = ar['dec41b_patch_completion_pre_reset'], ar['post_run_enrichment']
        L += ['', '## Model / billing attribution (non-secret)', '', f'- {mb["scope"]}',
              f'- Author / patch routing — DEC-41b patch completion (pre-reset): `{pre["model"]}` via {pre["route"]} '
              f'({pre["authorization"]}); post-run enrichment: '
              f'{", ".join("`" + m + "`" for m in post["models"])} via `{post["router"]}` ({post["route_order"]})',
              f'- Blind-review provenance ({br["provenance_mode"]}, status `{br["status"]}`): policy — '
              f'{br["routing_policy"]}; reviewer identity is recorded only from on-disk round files '
              f'(`{br["review_glob"]}`), never assumed']
        if br['rounds_observed_at_report_time']:
            for r in br['rounds_observed_at_report_time']:
                L.append(f'  - R{r["round"]}: `{r["file"]}` (sha256 `{r["sha256"][:12]}…`); filename reviewer tag '
                         f'`{r["reviewer_tag_from_filename"]}`; harness declared in file: '
                         f'`{r.get("reviewer_harness_declared_in_file")}`; model id declared in file: '
                         f'`{r["reviewer_model_declared_in_file"]}`; verdict `{r["verdict"]}`; in-file attribution: '
                         f'{r["self_attribution"] or "n/a"}; identity independently verified: '
                         f'{r["identity_independently_verified"]}')
            note = next((r.get('declared_model_note') for r in br['rounds_observed_at_report_time']
                         if r.get('declared_model_note')), None)
            if note:
                L.append(f'  - Note: {note}')
        else:
            L.append('  - no review round files on disk at report time')
        L.append(f'- Secrets recorded: {mb["secrets_recorded"]}; {mb["gpu_attribution"]}')
    c = s['conditional_arms']
    gp = s['gpu']
    L += ['', '## Conditional arms', '',
          f'- DEC-41a GPU after C1 -> C2 -> C3: {_f(c["dec41a_gpu_h_after_c1_c2_c3"])} h (limit {CONDITIONAL_MAX_GPU_H})',
          f'- C2_L1_dinov2b_lora_nnPU: {c["C2_L1_dinov2b_lora_nnPU"]["status"]} '
          f'({c["C2_L1_dinov2b_lora_nnPU"].get("reason")}); L1 gain {c["C2_L1_dinov2b_lora_nnPU"]["l1_gain_vs_best_c1_gray_f1_50nm"]}',
          f'- B4b_semisup: {c["B4b_semisup"]["status"]} ({c["B4b_semisup"].get("reason")})', '',
          '## GPU', '',
          f'- DEC-41a (cumulative over attempts): {gp["dec41a_gpu_hours"]} GPU-h = {gp["dec41a_gpu_wall_s"]} s (prior '
          f'recorded DEC-41a {gp["prior_dec41a_gpu_wall_s"]} s + this run {gp["this_run_gpu_wall_s"]} s; cap '
          f'{gp["cap_dec41a_gpu_hours"]}, within cap {gp["within_cap"]}); ledger `{LEDGER}` key `{LEDGER_KEY}` updated '
          f'{gp["ledger_updated"]}; cumulative all milestones {gp["cumulative_gpu_hours"]} GPU-h; parts {gp["parts_s"]}',
          f'- Off-clock L1 null bank: {s["protocol"]["l1_null_bank"]["built"]}', '',
          '## Caveats', ''] + [f'- {x}' for x in s['caveats']] + [
          '', f'Protected paths clean after run: {s["protected_paths_clean_after_run"]} '
          f'(checked: {", ".join(s["protected_paths_checked"])}).', '']
    return '\n'.join(L)


if __name__ == '__main__':
    raise SystemExit(main())
