#!/usr/bin/env python3
"""RD-M3 for Challenge 1.11: sparse-Z 3D SBF-SEM (SPEC-1.11-RD-05, DEC-41b / Addendum #7).

Modal isolation: this script opens ONLY the 7 SBF-SEM grey frames ``03_Image_sequence_sorted_Hackathon0025..0031``,
the ``0031`` brush annotation and the ``0031`` (empty) ``bg_confirmation_manifest`` lumen mask, every one through the
audited ``sbfsem_3d.SbfReadLedger`` (payload SHA-256 verified before decoding; zero TEM frames). ``VFM_TEM_zeroshot``
loads only the committed RD-M2b ``C2_dinov2b_lora_nnPU`` checkpoint weights (no pixels) and runs them on ``0031``
cols ``[2391, 4638)``.

* **Part A -- ``spatial_dev_validation``** on ``0031``: train on cols ``[0, 2247)``, score on cols ``[2391, 4638)``
  (guard band ``[2247, 2391)`` = 1008 nm). Arms: ``sbfsem_frangi_dark`` (B-5), ``2D_slice_indep``
  (``NativeResUNet2D``), ``3D_L1`` / ``3D_L8_warmup`` (``sbfsem_3d.MiniResUNet3D`` on aligned 7-slice sub-volumes),
  ``VFM_nnPU_L8`` (Addendum #7 flagship: Apache-2.0 ``facebook/dinov2-base`` + MIT LoRA, nnPU + adjacent-slice L8
  consistency) and the eval-only ``VFM_TEM_zeroshot``. Every arm is scored at the fixed ``p >= 0.5`` rule and at a
  train-half-calibrated rule (chosen on cols ``[0, 2247)`` only), with the two-sided collapse guard.
* **Part B -- ``qualitative_propagation_qc``**: full-``0031`` models propagated through the aligned stack, plus
  ``Registered-Copy`` (A4), ``B5_SAM2 = SKIPPED_OPTIONAL``, Z-persistence vs shifted nulls and
  ``sbfsem_band.z_persistence``, the shuffled-Z negative control, the paired ``{50, 70}`` nm Z-pitch apparent
  3D-normal width (DEC-39 diagnostic) and metadata-stripped XY / XZ / YZ reslice PNGs.

Supervision (RD-02 preserving, ``pu_loss``): ``P`` = eroded core, ``U`` = 255 outside the brush, brush rim ignored;
imbalanced nnPU (``pi_U = 0.025``, ``beta = 0``, ``gamma = 1``) + uniform-patch area prior (``pi_max = 0.06``) +
contrast-null negatives (phase-randomised + 16x16 block-scrambled synthetic patches only, ``w_null = 0.10`` once per
update). Real SBF-SEM targets hold only ``{1, 255}``.

Usage::

    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
        ~/.venvs/mic_toolcards/bin/python scripts/bm_1_11_m3_sbfsem.py --workers 16
    ... --smoke            # small ROIs, seed 42, 2-3 updates per model: runs/1_11_rd/m3_smoke only (no ledger, no bench)
    ... --export-figures   # re-export the XY / XZ / YZ PNGs from the saved Part B logits of a finished run
    ... --refresh-audit    # 0 GPU-h R1 remediation audit of the finished run (metrics verbatim, ledger untouched)
    ... --part-a-shifts {train-half,upstream-json}   # Part A registration source (default train-half)
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO / 'src') not in sys.path:
    sys.path.insert(0, str(REPO / 'src'))
os.environ['USE_HUB_KERNELS'] = '0'      # pure PyTorch ops only (no Hub compute kernels, L-2)
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')

from mic_agent.bm_1_11 import DATA_REL, load_script_module, splits, targets  # noqa: E402
from mic_agent.bm_1_11 import eval_metrics as EM  # noqa: E402
from mic_agent.bm_1_11 import sbfsem_3d as S3  # noqa: E402
from mic_agent.pilot_1_11 import sbfsem_band as SB  # noqa: E402

DATE_JST = '2026-12-16'
DEFAULT_OUT = 'bench/results/2026-12-16-1-11-rd-m3-sbfsem'
DEFAULT_RUNS = 'runs/1_11_rd/m3'
SMOKE_RUNS = 'runs/1_11_rd/m3_smoke'
M0 = 'bench/results/2026-12-15-1-11-rd-m0'
SPLIT_JSON = f'{M0}/split_1_11_v1.json'
SPLIT_SHA = f'{M0}/split_1_11_v1.sha256'
BG_MANIFEST = f'{M0}/bg_confirmation_manifest.json'
ALIGN_JSON = f'{DATA_REL}/index/sbfsem_alignment.json'
LEDGER = 'runs/1_11_rd/gpu_budget_ledger.json'
LEDGER_KEY = 'RD-M3'
M3_GPU_CAP_H = 4.0
TOTAL_GPU_CAP_H = 24.0
SEEDS = (42, 137, 2026)
C2_CKPT_DIR = 'runs/1_11_rd/m2b/ckpt/C2_dinov2b_lora_nnPU'
PROTECTED_PATHS = ('scripts/mic_1_11_eval.py', 'scripts/mic_bio_loss_registry.py', 'scripts/mic_1_11_nonai_benchmark.py',
                   'scripts/pilot_1_11_cli.py', 'src/mic_agent/pilot_1_11/', M0, 'bench/results/2026-12-15-1-11-rd-m1',
                   'bench/results/2026-12-15-1-11-rd-m2', 'bench/results/2026-12-16-1-11-rd-m2b-dec41a',
                   'LLM-Wiki/decisions.md', 'submission/LICENSING.md', ALIGN_JSON)
FORBIDDEN_MODULES = ('timm', 'peft', 'ultralytics', 'bm3d', 'sam2')
PX = S3.PX_NM
PART_A_SHIFTS_CHOICES = ('train-half', 'upstream-json')
PART_A_SHIFTS_DEFAULT = 'train-half'
SOURCE_FILES = ('src/mic_agent/bm_1_11/sbfsem_3d.py', 'scripts/bm_1_11_m3_sbfsem.py')
C2_ARM = 'C2_dinov2b_lora_nnPU'
C2_FOLDS = ('F0', 'F1', 'F2', 'F3')
C2_IMAGE_PLANE_MIN_PX = 32           # any tensor whose two trailing dims are both >= 32 is treated as an image plane
RAW_0031_TIF = 'data/challenges_2026/1.11/raw/SBFSEM_TIF_files/03_Image sequence sorted_Hackathon0031.tif'
PNG_0031 = 'preprocessed/images_gray/03_Image_sequence_sorted_Hackathon0031.png'
COMMITTED_RUN_GPU_H = 0.5885
PLAN_POLARITY_CITATION = (
    'knowledge/handoff/plan_1_11_redesigned_roadmap.md: section 0 evidence row [B] (literature_reference, '
    'knowledge/evidence/brief_1_11_lung_bm.md) describes TEM contrast as a paler lamina rara with dark lamina densa '
    'flanks vs the SBF-SEM 0031 dark centre and requires separate models; section 3.1 keeps a signed Hessian to '
    'preserve modality polarity. This is a general TEM / SBF-SEM contrast-variation note, not a per-frame measurement')

# ------------------------------------------------------------------------------------- frozen protocol (B-2) --
LOSS = {'pi_b': 0.5, 'pi_u': 0.025, 'beta': 0.0, 'gamma': 1.0, 'pi_max': 0.06, 'w_a': 1.0, 'w_null': 0.10,
        'surrogate': 'bce'}
CAL = {'min_fg': 0.005, 'max_fg': 0.15, 'target_fg': 0.025, 'metric': 'centerline_f1_50nm',
       'source': 'Part A: the arm\'s own logits on 0031 cols [0, 2247) (its training columns) vs the train-half brush; '
                 'zero cols [2391, 4638) label access. Part B: full-0031 in-sample logits (qualitative QC only)'}
TRAIN_2D = {'model': 'NativeResUNet2D(1, 24)', 'patch_size': 384, 'batch': 8, 'steps': 320, 'lr': 2e-3,
            'weight_decay': 1e-4, 'sampling': {'fg_centered': 0.65, 'uniform': 0.35, 'centre_jitter_px': 96},
            'nulls_per_step': 'one phase-randomised + one 16x16 block-scrambled patch (w_null = 0.10 per update)',
            'augmentation': 'D4', 'amp': 'bfloat16 training, float32 inference', 'infer_tile': 512, 'infer_stride': 256}
TRAIN_3D = {'model': 'sbfsem_3d.MiniResUNet3D(1, 16, depth 3, z_kernel 3)', 'crop': 256, 'batch': 4, 'steps': 320,
            'lr': 2e-3, 'weight_decay': 1e-4, 'sampling': {'fg_centered': 0.65, 'uniform': 0.35, 'centre_jitter_px': 64},
            'supervised_slice': 'z = 6 (0031); Z-reversal augmentation (p = 0.5) puts it at z = 0',
            'nulls_per_step': 'one contrast-null sub-volume per step, alternating phase-randomised (per slice) / 16x16 '
                              'block-scrambled (shared permutation over Z)',
            'l8': {'beta_max': 0.3, 'warm_frac': 0.4, 'loss': 'beta(step) * mean((p[:, 1:] - p[:, :-1]) ** 2)'},
            'augmentation': 'D4 in XY + Z reversal', 'infer_tile': 256, 'infer_stride': 128,
            'inference': 'Hann-blended float32 logits, mean of forward and Z-reversed forward (symmetric in Z)'}
TRAIN_VFM = {'model': 'vfm_lora.Dinov2LoRASegmenter (facebook/dinov2-base @ pinned revision, MIT LoRA r16)',
             'patch_size': 448, 'sup_batch': 4, 'pairs': 2, 'updates': 225, 'lr': 1e-4, 'weight_decay': 0.05,
             'lr_min': 1e-6, 'grad_clip': 1.0, 'sampling': {'fg_centered': 0.75, 'uniform': 0.25, 'centre_jitter_px': 112},
             'l8': {'beta_max': 0.3, 'warm_frac': 0.4,
                    'loss': 'beta(step) * mean((sigmoid(z(slice_z)) - stopgrad(sigmoid(z(slice_z+1)))) ** 2) on '
                            'randomly placed aligned (z, z + 1) pairs from 0025..0031 (unlabelled consistency)'},
             'update': 'supervised 0031 nnPU + area prior microbatch -> backward; L8 pair microbatch -> backward; one '
                       'contrast-null patch (alternating phase / block16) -> (w_null * L_null).backward(); BN running '
                       'statistics frozen during the stop-grad and null forwards',
             'input_resampling': '7.0 -> 5.510343 nm/px (vfm_lora.TARGET_PX_NM) for training; inference via '
                                 'predict_logits_sliding_window_native (logits back on the native 7.0 nm grid)'}
SMOKE = {'roi_a': 448, 'roi_b': 512, '2D': {'patch_size': 128, 'batch': 2, 'steps': 3},
         '3D': {'crop': 64, 'batch': 2, 'steps': 3, 'infer_tile': 64, 'infer_stride': 32},
         'VFM': {'sup_batch': 2, 'pairs': 1, 'updates': 2}, 'n_zeroshot_ckpts': 1}
ARMS = {
    'sbfsem_frangi_dark': 'B-5 simple baseline: classical dark-ridge Frangi (frozen nonai benchmark), deterministic',
    '2D_slice_indep': 'NativeResUNet2D on the 0031 slice only (nnPU + area prior + contrast null)',
    '3D_L1': 'MiniResUNet3D on aligned 7-slice sub-volumes, supervised on 0031 (nnPU + area prior + contrast null)',
    '3D_L8_warmup': '3D_L1 + L8 inter-slice probability continuity with linear beta warmup',
    'VFM_nnPU_L8': 'Addendum #7 flagship: dinov2-base LoRA segmenter, 0031 nnPU + contrast null + adjacent-slice L8 '
                   'consistency on unlabelled 0025..0030',
    'VFM_TEM_zeroshot': 'eval-only TEM-to-SBF-SEM transfer: committed RD-M2b C2_dinov2b_lora_nnPU checkpoints (weights '
                        'only, zero TEM pixels read), per-seed 4-fold logit ensemble on 0031 cols [2391, 4638) only',
    'Registered-Copy': 'A4: the 0031 brush (and the flagship 0031 prediction) copied through 0030..0025 with the '
                       'sbfsem_alignment.json cumulative shifts (identity on the aligned 0031 grid)'}
METRIC_KEYS = ('centerline_f1_50nm', 'centerline_f1_25nm', 'cldice', 'ms_dice_10nm', 'assd_nm', 'window_roc_auc_all',
               'window_roc_auc_nonblank', 'shifted_null_fp_pct', 'pred_fg_frac', 'centerline_recall_50nm',
               'centerline_precision_50nm')
FIG_COLORS = {'prediction': (255, 0, 200), 'brush': (0, 230, 0), 'registered_copy': (0, 230, 255),
              'secondary': (255, 170, 0)}

_G: dict[str, Any] = {}


def log(*a) -> None:
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def git(*args: str) -> str | None:
    try:
        r = subprocess.run(['git', '-C', str(REPO), *args], capture_output=True, text=True, timeout=60)
    except Exception:
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def command_string(argv) -> str:
    exe = Path(sys.executable)
    interp = f'~/.venvs/{exe.parents[1].name}/bin/python' if '.venvs' in exe.parts else 'python'
    return ' '.join(['HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=0',
                     'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True', interp, 'scripts/bm_1_11_m3_sbfsem.py', *argv])


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(splits.canonical_json_bytes(S3.json_safe(obj)))


def sha_file(p: Path) -> str | None:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def rel(p: Path) -> str:
    return splits.rel(Path(p), REPO)


def forbidden_modules_absent() -> dict:
    return {m: m not in sys.modules for m in FORBIDDEN_MODULES}


# ================================================================================================ GPU clock ==
class GpuClock:
    """``torch.cuda.synchronize()``-bracketed wall time (plain wall time on CPU, smoke only)."""

    def __init__(self, cap_h: float) -> None:
        self.cap_s, self.s, self.parts = cap_h * 3600.0, 0.0, {}

    def section(self, name: str):
        clock = self

        class _C:
            def _sync(self):
                import torch
                if torch.cuda.is_available():
                    torch.cuda.synchronize()

            def __enter__(self):
                self._sync()
                self.t = time.perf_counter()
                return self

            def __exit__(self, *exc):
                self._sync()
                self.dt = time.perf_counter() - self.t
                clock.s += self.dt
                clock.parts[name] = clock.parts.get(name, 0.0) + self.dt
        return _C()

    @property
    def hours(self) -> float:
        return self.s / 3600.0

    @property
    def exhausted(self) -> bool:
        return self.s >= self.cap_s


# ================================================================================================ data ==
def verify_split() -> dict:
    raw = (REPO / SPLIT_JSON).read_bytes()
    want = (REPO / SPLIT_SHA).read_text(encoding='utf-8').split()[0]
    got = hashlib.sha256(raw).hexdigest()
    if got != want:
        raise SystemExit(f'HARD STOP (B-2): split_1_11_v1.json sha256 {got} != frozen {want}')
    split = json.loads(raw)
    sp = split['sbfsem_0031_spatial_split']
    if (tuple(sp['train_cols']), tuple(sp['val_cols']), tuple(sp['guard_band_px'])) != (S3.TRAIN_COLS, S3.VAL_COLS,
                                                                                        S3.GUARD_COLS):
        raise SystemExit('HARD STOP: frozen 0031 spatial split differs from sbfsem_3d constants')
    if float(sp['guard_band_nm']) != S3.GUARD_BAND_NM or sp['label'] != S3.PART_A_LABEL:
        raise SystemExit('HARD STOP: frozen guard band / label differs')
    if tuple(split['z_pitch']['candidates_nm']) != S3.Z_PITCHES_NM:
        raise SystemExit('HARD STOP: frozen Z-pitch candidates differ')
    return {'split': split, 'sha256': got}


def manifest_rows() -> dict[str, dict]:
    with (REPO / DATA_REL / 'index' / 'manifest_mic_1_11.csv').open(newline='', encoding='utf-8') as fh:
        return {r['frame_id']: r for r in csv.DictReader(fh)}


def prohibited_pools(split: dict, rows: Mapping[str, dict]) -> dict[str, set[str]]:
    return {'tem': {f for f, r in rows.items() if r['modality'] == 'TEM'},
            'reviewed_tem': set(splits.REVIEWED_TEM),
            'rd_m2_pool': set(split['rd_m2_unlabelled_pool']['frames']),
            'fold_locked': set(split['fold_locked_unlabelled']),
            'reserved': set(split['reserved_prospective_pool']['frames'])}


def load_sbf_data(ledger: S3.SbfReadLedger, rows: Mapping[str, dict], bg_manifest: dict) -> dict[str, Any]:
    """The 7 SBF-SEM grey frames + the 0031 brush + the 0031 (empty) lumen mask, all through the read ledger."""
    data = REPO / DATA_REL
    imgs = {}
    for fid in S3.SBF_FRAMES:
        r = rows[fid]
        if r['modality'] != 'SBFSEM' or abs(float(r['pixel_size_nm']) - PX) > 1e-6 or r['polarity'] != 'dark':
            raise SystemExit(f'{fid}: manifest row is not a 7.0 nm/px dark-polarity SBF-SEM frame')
        img = ledger.read_png(fid, data / 'preprocessed' / 'images_gray' / f'{fid}.png', r['image_sha256'])
        if img.ndim != 2 or img.shape != S3.SHAPE_HW:
            raise SystemExit(f'{fid}: unexpected grey frame shape {img.shape}')
        imgs[fid] = img.astype(np.float32)
    fid = S3.SBF_LABELLED
    raw = ledger.read_png(fid, data / 'annotations' / 'masks_trinary' / f'{fid}_mask.png')
    if not set(np.unique(raw).tolist()) <= {0, 1, 255}:
        raise SystemExit(f'{fid}: stroke mask not trinary')
    brush = raw == 1
    rec = {f['frame_id']: f for f in bg_manifest['frames']}[fid]
    lumen = ledger.read_png(fid, REPO / rec['lumen_mask_path']) > 0
    if targets.mask_sha256(lumen) != rec['confirmed_lumen_mask_sha256']:
        raise SystemExit(f'{fid}: lumen mask sha256 differs from bg_confirmation_manifest.json')
    if lumen.any() or rec['final_bg0_px'] != 0:
        raise SystemExit(f'{fid}: expected an empty audited lumen mask (final_bg0_px = 0)')
    tgt = targets.build_trinary_target(brush, PX, lumen, mode='eroded_rim_255')
    counts = targets.validate_trinary_target_contract(tgt, brush, None, PX)
    if counts['n_bg0'] != 0 or not set(np.unique(tgt).tolist()) <= {1, 255}:
        raise SystemExit(f'{fid}: real SBF-SEM target holds a 0 pixel')
    want = rec['eroded_rim_255_target_counts']
    if {k: counts[k] for k in ('n_fg', 'n_bg0', 'n_ignore', 'n_brush')} != want:
        raise SystemExit(f'{fid}: rebuilt target counts {counts} != bg manifest {want}')
    return {'img': imgs, 'brush': brush, 'tgt': tgt, 'target_counts': counts}


def _box_slice(box):
    r0, c0, r1, c1 = box
    return slice(r0, r1), slice(c0, c1)


def train_half_shift_check(est: Mapping[str, Any], upstream: Mapping[str, Any]) -> dict[str, Any]:
    """``estimate_pairwise_shifts_train_half`` record + per-frame / max ``|train_half - upstream|`` (px)."""
    cum = {f: [float(v[0]), float(v[1])] for f, v in est['cumulative_shifts_px'].items()}
    per = {f: S3._r(max(abs(cum[f][0] - float(upstream[f][0])), abs(cum[f][1] - float(upstream[f][1]))), 4)
           for f in cum}
    return {'cumulative_shifts_px': cum, 'pairwise_shifts_px': dict(est['pairwise_shifts_px']),
            'max_abs_diff_vs_upstream_px': max(per.values()), 'abs_diff_vs_upstream_px_per_frame': per,
            'upstream_source': ALIGN_JSON, 'frames': [f[-4:] for f in cum], 'cols_used': est['cols_used'],
            'shape_hw_used': est['shape_hw_used'], 'max_abs_shift_px': est['max_abs_shift_px'],
            'upsample': est['upsample'], 'provenance': est['provenance'], 'method': est['method'],
            'note': 'inter-slice shifts are weakly determined on this stack (adjacent sections 50-70 nm apart; flat '
                    'correlation surface at the +-2 px level), so a few-px difference vs upstream is expected'}


def prepare_part_a(D: dict, shifts: dict, smoke: bool, *, part_a_shifts: str = PART_A_SHIFTS_DEFAULT) -> dict[str, Any]:
    """Part A arrays: train half (cols [0, 2247), through ``crop_sbfsem_train_half``) and val half
    (cols [2391, 4638)); per-slice ``(median, MAD)`` from each slice's train half only, computed before alignment.
    ``part_a_shifts = 'train-half'`` (default): registration shifts estimated from the ``[0, 2247)`` crops only
    (``estimate_pairwise_shifts_train_half``); ``'upstream-json'``: the full-frame ``sbfsem_alignment.json`` shifts
    (``shifts``; reproduces the committed run, see ``part_a_registration_disclosure``)."""
    if part_a_shifts not in PART_A_SHIFTS_CHOICES:
        raise ValueError(f'part_a_shifts {part_a_shifts!r} not in {PART_A_SHIFTS_CHOICES}')
    fids = S3.SBF_FRAMES
    raw_tr = [S3.train_half_from_native(D['img'][f]) for f in fids]
    est = S3.estimate_pairwise_shifts_train_half(raw_tr, fids)
    sh_a = est['cumulative_shifts_px'] if part_a_shifts == 'train-half' else dict(shifts)
    stats = {f: S3.mad_stats(S3.crop_sbfsem_train_half(t)) for f, t in zip(fids, raw_tr)}
    norm_tr = [S3.crop_sbfsem_train_half(S3.normalize(t, stats[f])) for f, t in zip(fids, raw_tr)]
    norm_val = [S3.normalize(S3.val_half_from_native(D['img'][f]), stats[f]) for f in fids]
    brush_tr = S3.train_half_from_native(D['brush'])
    tgt_tr = targets.build_trinary_target(brush_tr, PX, None, mode='eroded_rim_255')     # train-half brush only
    counts_tr = targets.validate_trinary_target_contract(tgt_tr, brush_tr, None, PX)
    pol = S3.polarity_check(raw_tr[-1], tgt_tr == 1, stats[S3.SBF_LABELLED])
    vol_tr = S3.crop_sbfsem_train_half(S3.align_stack(norm_tr, fids, sh_a, ref=S3.SBF_LABELLED))
    vol_val = S3.align_stack(norm_val, fids, sh_a, ref=S3.SBF_LABELLED)
    brush_val = S3.val_half_from_native(D['brush'])
    raw_val = S3.val_half_from_native(D['img'][S3.SBF_LABELLED])
    h = S3.SHAPE_HW[0]
    if smoke:
        tr_box = S3.densest_box(brush_tr, SMOKE['roi_a'])
        val_box = S3.densest_box(brush_val, SMOKE['roi_a'])
    else:
        tr_box = (0, 0, h, S3.TRAIN_COLS[1] - S3.TRAIN_COLS[0])
        val_box = (0, 0, h, S3.VAL_COLS[1] - S3.VAL_COLS[0])
    ts, vs = _box_slice(tr_box), _box_slice(val_box)
    out = {'vol_tr': S3.crop_sbfsem_train_half(np.ascontiguousarray(vol_tr[:, ts[0], ts[1]]),
                                               col_offset=S3.TRAIN_COLS[0] + tr_box[1]),
           'tgt_tr': np.ascontiguousarray(tgt_tr[ts]), 'brush_tr': np.ascontiguousarray(brush_tr[ts]),
           'raw_tr': np.ascontiguousarray(raw_tr[-1][ts]),
           'vol_val': np.ascontiguousarray(vol_val[:, vs[0], vs[1]]), 'brush_val': np.ascontiguousarray(brush_val[vs]),
           'raw_val': np.ascontiguousarray(raw_val[vs]), 'stats': stats, 'polarity': pol, 'counts_tr': counts_tr,
           'tr_box_native': [tr_box[0], S3.TRAIN_COLS[0] + tr_box[1], tr_box[2], S3.TRAIN_COLS[0] + tr_box[3]],
           'val_box_native': [val_box[0], S3.VAL_COLS[0] + val_box[1], val_box[2], S3.VAL_COLS[0] + val_box[3]]}
    c0, c1 = out['tr_box_native'][1], out['tr_box_native'][3]
    v0, v1 = out['val_box_native'][1], out['val_box_native'][3]
    if c1 > S3.GUARD_COLS[0] or v0 < S3.GUARD_COLS[1]:
        raise SystemExit('HARD STOP: a Part A box touches the guard band')
    out['read_bounds'] = {'train_cols_used': [c0, c1], 'val_cols_used': [v0, v1], 'rows_train': [tr_box[0], tr_box[2]],
                          'rows_val': [val_box[0], val_box[2]], 'guard_cols_in_any_part_a_array': False}
    out['part_a_shifts'] = {'mode': part_a_shifts, 'shifts_px': {f: [float(v[0]), float(v[1])] for f, v in sh_a.items()},
                            'train_half_estimate': est}
    return out


def prepare_part_b(D: dict, shifts: dict, smoke: bool) -> dict[str, Any]:
    """Part B arrays on the full frames: per-slice full-frame ``(median, MAD)``, aligned on the 0031 grid."""
    fids = S3.SBF_FRAMES
    stats = {f: S3.mad_stats(D['img'][f]) for f in fids}
    vol = S3.align_stack([S3.normalize(D['img'][f], stats[f]) for f in fids], fids, shifts, ref=S3.SBF_LABELLED)
    box = S3.densest_box(D['brush'], SMOKE['roi_b']) if smoke else (0, 0, *S3.SHAPE_HW)
    bs = _box_slice(box)
    return {'vol': np.ascontiguousarray(vol[:, bs[0], bs[1]]), 'tgt': np.ascontiguousarray(D['tgt'][bs]),
            'brush': np.ascontiguousarray(D['brush'][bs]),
            'raw_native': {f: np.ascontiguousarray(D['img'][f][bs]) for f in fids}, 'stats': stats,
            'box': list(box)}


# ================================================================================================ samplers ==
def _d4(a: np.ndarray, op: int) -> np.ndarray:
    if op >= 4:
        a = np.flip(a, axis=-1)
    return np.ascontiguousarray(np.rot90(a, k=op % 4, axes=(-2, -1)))


class PatchSampler:
    """fg-core-centred / uniform patches of a 2D image or an aligned ``(Z, H, W)`` stack (target on ``tgt_index``),
    exact D4 on every array; ``is_uniform`` flags only uniformly placed patches (area prior domain)."""

    def __init__(self, x: np.ndarray, tgt: np.ndarray, brush: np.ndarray, size: int, sampling: dict,
                 rng: np.random.Generator, zflip: float = 0.0) -> None:
        self.x, self.tgt, self.brush, self.P, self.s, self.rng, self.zflip = x, tgt, brush, size, sampling, rng, zflip
        self.h, self.w = tgt.shape
        if self.h < size or self.w < size:
            raise ValueError(f'region {self.h}x{self.w} smaller than patch {size}')
        self.fg = np.flatnonzero(tgt.ravel() == 1)

    def corner(self, mode: str) -> tuple[int, int]:
        P, rng = self.P, self.rng
        if mode == 'fg':
            cr, cc = divmod(int(self.fg[rng.integers(len(self.fg))]), self.w)
            j = self.s['centre_jitter_px']
            cr += int(rng.integers(-j, j + 1))
            cc += int(rng.integers(-j, j + 1))
        else:
            cr, cc = int(rng.integers(self.h)), int(rng.integers(self.w))
        return int(np.clip(cr - P // 2, 0, self.h - P)), int(np.clip(cc - P // 2, 0, self.w - P))

    def sample(self, n: int) -> dict[str, np.ndarray]:
        P, rng = self.P, self.rng
        xs, ts, bs, uni, tix = [], [], [], [], []
        for _ in range(n):
            mode = 'fg' if (rng.random() < self.s['fg_centered'] and len(self.fg)) else 'uniform'
            r0, c0 = self.corner(mode)
            op = int(rng.integers(8))
            x = _d4(self.x[..., r0:r0 + P, c0:c0 + P], op)
            ti = x.shape[0] - 1 if x.ndim == 3 else 0
            if x.ndim == 3 and self.zflip and rng.random() < self.zflip:
                x = np.ascontiguousarray(x[::-1])
                ti = 0
            xs.append(x)
            ts.append(_d4(self.tgt[r0:r0 + P, c0:c0 + P], op))
            bs.append(_d4(self.brush[r0:r0 + P, c0:c0 + P], op))
            uni.append(mode == 'uniform')
            tix.append(ti)
        x = np.stack(xs).astype(np.float32)
        if x.ndim == 3:
            x = x[:, None]
        return {'x': x, 'tgt': np.stack(ts), 'brush': np.stack(bs).astype(bool), 'is_uniform': np.asarray(uni, bool),
                'tidx': np.asarray(tix, np.int64)}

    def null(self, kind: str, src: np.ndarray | None = None) -> np.ndarray:
        """One contrast-null patch (``(1, P, P)`` for 2D sources, ``(Z, P, P)`` for stacks) synthesised from the
        permitted region only, random exact D4."""
        x = S3.synth_contrast_null(self.x if src is None else src, self.rng, self.P, kind)
        x = _d4(x, int(self.rng.integers(8)))
        return np.ascontiguousarray(x[None] if x.ndim == 2 else x, dtype=np.float32)

    def pair(self, n: int, stack: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``n`` aligned ``(slice_z, slice_{z+1})`` patch pairs, ``z`` uniform in ``0..Z-2``, same window + D4."""
        P, rng = self.P, self.rng
        a, b, zs = [], [], []
        for _ in range(n):
            z = int(rng.integers(stack.shape[0] - 1))
            mode = 'fg' if (rng.random() < 0.5 and len(self.fg)) else 'uniform'
            r0, c0 = self.corner(mode)
            op = int(rng.integers(8))
            a.append(_d4(stack[z, r0:r0 + P, c0:c0 + P], op)[None])
            b.append(_d4(stack[z + 1, r0:r0 + P, c0:c0 + P], op)[None])
            zs.append(z)
        return np.stack(a).astype(np.float32), np.stack(b).astype(np.float32), np.asarray(zs)


# ================================================================================================ training ==
def _autocast(device):
    import torch
    dev = torch.device(device)
    return torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == 'cuda')


class _FrozenBNStats:
    """BatchNorm running statistics untouched by a forward (``momentum = 0``)."""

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


def sup_loss(z, tgt, brush, uni, device):
    """RD-02-preserving nnPU on the real patches + uniform-patch area prior (no real pixel is ever labelled 0)."""
    import torch
    from mic_agent.bm_1_11 import pu_loss as PU
    t = torch.from_numpy(np.ascontiguousarray(tgt)).to(device)
    b = torch.from_numpy(np.ascontiguousarray(brush)).to(device)
    m = PU.partition_dec41a_masks(t, b)
    if bool(m['n_mask'].any()):
        raise RuntimeError('a real SBF-SEM training pixel is labelled 0')
    l_pu, meta = PU.imbalanced_nnpu_loss(z, m['p_mask'], m['u_mask'], pi_b=LOSS['pi_b'], pi_u=LOSS['pi_u'],
                                         beta=LOSS['beta'], gamma=LOSS['gamma'], surrogate=LOSS['surrogate'])
    l_a = PU.area_prior_loss(z, m['non_lumen_mask'], torch.from_numpy(uni).to(device), pi_max=LOSS['pi_max'])
    return l_pu + LOSS['w_a'] * l_a, {'L_PU': float(l_pu.detach()), 'L_A': float(l_a.detach()),
                                      'defit': bool(meta['defit'])}


def _track(st: dict, loss: float, comps: dict) -> None:
    st.setdefault('loss', []).append(float(loss))
    for k in ('L_PU', 'L_A', 'L_null', 'L8', 'beta'):
        if k in comps:
            st.setdefault(k, []).append(float(comps[k]))
    st['n_defit'] = st.get('n_defit', 0) + int(bool(comps.get('defit', False)))


def _info(st: dict, steps: int) -> dict:
    loss = st.get('loss', [])
    out = {'steps': steps, 'loss_first10': S3._r(np.mean(loss[:10]), 6) if loss else None,
           'loss_last10': S3._r(np.mean(loss[-10:]), 6) if loss else None,
           'nonfinite_losses': int(st.get('nonfinite', 0)), 'n_defit_steps': int(st.get('n_defit', 0))}
    for k in ('L_PU', 'L_A', 'L_null', 'L8', 'beta'):
        if st.get(k):
            out[f'{k}_last10'] = S3._r(np.mean(st[k][-10:]), 6)
    return out


def _step(opt, sched, loss, st, comps, params=None, clip=None) -> None:
    import torch
    if not torch.isfinite(loss):
        st['nonfinite'] = st.get('nonfinite', 0) + 1
        opt.zero_grad(set_to_none=True)
        sched.step()
        return
    loss.backward()
    if clip:
        torch.nn.utils.clip_grad_norm_(params, clip)
    opt.step()
    sched.step()
    _track(st, float(loss.detach()), comps)


def train_2d(seed: int, x2d: np.ndarray, tgt: np.ndarray, brush: np.ndarray, cfg: dict, device):
    import torch
    from mic_agent.bm_1_11 import pu_loss as PU
    from mic_agent.bm_1_11.models import NativeResUNet2D
    torch.manual_seed(seed)
    model = NativeResUNet2D(in_channels=1, base_channels=24).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg['steps'])
    smp = PatchSampler(x2d, tgt, brush, cfg['patch_size'], cfg['sampling'], np.random.default_rng([seed, 2]))
    n, st = cfg['batch'], {}
    model.train()
    for _ in range(cfg['steps']):
        b = smp.sample(n)
        xb = torch.from_numpy(np.concatenate([b['x'], smp.null('phase')[None], smp.null('block16')[None]])).to(device)
        with _autocast(device):
            out = model(xb)
        with torch.autocast(torch.device(device).type, enabled=False):
            lg = out['bm_logits'].float()
            z = lg[:, 1] - lg[:, 0]
            loss, comps = sup_loss(z[:n], b['tgt'], b['brush'], b['is_uniform'], device)
            l_null = PU.contrast_null_loss(z[n:], LOSS['surrogate'])
            loss = loss + LOSS['w_null'] * l_null
            comps['L_null'] = float(l_null.detach())
        opt.zero_grad(set_to_none=True)
        _step(opt, sched, loss, st, comps)
    return model, _info(st, cfg['steps'])


def train_3d(seed: int, vol: np.ndarray, tgt: np.ndarray, brush: np.ndarray, cfg: dict, device, l8: bool):
    import torch
    from mic_agent.bm_1_11 import pu_loss as PU
    torch.manual_seed(seed)
    model = S3.MiniResUNet3D(1, 16, depth=3, z_kernel=3).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg['steps'])
    smp = PatchSampler(vol, tgt, brush, cfg['crop'], cfg['sampling'], np.random.default_rng([seed, 3, int(l8)]),
                       zflip=0.5)
    n, st, steps = cfg['batch'], {}, cfg['steps']
    model.train()
    for step in range(steps):
        b = smp.sample(n)
        xn = smp.null('phase' if step % 2 == 0 else 'block16')[None]
        xb = torch.from_numpy(np.concatenate([b['x'], xn])).to(device)         # (n + 1, Z, P, P)
        with _autocast(device):
            out = model(xb)
        with torch.autocast(torch.device(device).type, enabled=False):
            out = out.float()
            zt = out[torch.arange(n, device=out.device), torch.from_numpy(b['tidx']).to(out.device)]
            loss, comps = sup_loss(zt, b['tgt'], b['brush'], b['is_uniform'], device)
            l_null = PU.contrast_null_loss(out[n:].reshape(-1, *out.shape[-2:]), LOSS['surrogate'])
            loss = loss + LOSS['w_null'] * l_null
            comps['L_null'] = float(l_null.detach())
            if l8:
                beta = S3.l8_beta(step, steps, cfg['l8']['beta_max'], cfg['l8']['warm_frac'])
                l_l8 = S3.l8_continuity_loss(torch.sigmoid(out[:n]))
                loss = loss + beta * l_l8
                comps.update({'L8': float(l_l8.detach()), 'beta': beta})
        opt.zero_grad(set_to_none=True)
        _step(opt, sched, loss, st, comps)
    return model, _info(st, steps)


def train_vfm(seed: int, stack_r: np.ndarray, tgt_r: np.ndarray, brush_r: np.ndarray, cfg: dict, device, pristine):
    """``VFM_nnPU_L8`` on the 5.510343 nm/px resampled aligned stack (supervision on 0031 = last slice)."""
    import torch
    from mic_agent.bm_1_11 import pu_loss as PU
    from mic_agent.bm_1_11 import vfm_lora as VL
    torch.manual_seed(seed)
    model = VL.Dinov2LoRASegmenter(backbone=copy.deepcopy(pristine)).to(device)
    params = model.trainable_parameters()
    opt = torch.optim.AdamW(params, lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg['updates'], eta_min=cfg['lr_min'])
    smp = PatchSampler(stack_r[-1], tgt_r, brush_r, cfg['patch_size'], cfg['sampling'],
                       np.random.default_rng([seed, 41, 8]))
    st, ups = {}, cfg['updates']
    model.train()
    for step in range(ups):
        opt.zero_grad(set_to_none=True)
        b = smp.sample(cfg['sup_batch'])
        with _autocast(device):
            z = model(torch.from_numpy(b['x']).to(device))[:, 0]
        loss, comps = sup_loss(z.float(), b['tgt'], b['brush'], b['is_uniform'], device)
        ok = bool(torch.isfinite(loss))
        tot = float(loss.detach()) if ok else float('nan')
        if ok:
            loss.backward()
            beta = S3.l8_beta(step, ups, cfg['l8']['beta_max'], cfg['l8']['warm_frac'])
            xa, xb, _ = smp.pair(cfg['pairs'], stack_r)
            with _autocast(device):
                za = model(torch.from_numpy(xa).to(device))[:, 0]
            with torch.no_grad(), _FrozenBNStats(model), _autocast(device):
                zb = model(torch.from_numpy(xb).to(device))[:, 0]
            l_l8 = (torch.sigmoid(za.float()) - torch.sigmoid(zb.float()).detach()).pow(2).mean()
            if beta > 0 and bool(torch.isfinite(l_l8)):
                (beta * l_l8).backward()
            tot += beta * float(l_l8.detach())
            xn = smp.null('phase' if step % 2 == 0 else 'block16', src=stack_r[-1])[None]
            with _FrozenBNStats(model), _autocast(device):
                zn = model(torch.from_numpy(xn).to(device))[:, 0]
            l_null = PU.contrast_null_loss(zn.float(), LOSS['surrogate'])
            ok = bool(torch.isfinite(l_null))
            if ok:
                (LOSS['w_null'] * l_null).backward()
                tot += LOSS['w_null'] * float(l_null.detach())
                comps.update({'L8': float(l_l8.detach()), 'beta': beta, 'L_null': float(l_null.detach())})
        if not ok:
            st['nonfinite'] = st.get('nonfinite', 0) + 1
            opt.zero_grad(set_to_none=True)
            sched.step()
            continue
        torch.nn.utils.clip_grad_norm_(params, cfg['grad_clip'])
        opt.step()
        sched.step()
        _track(st, tot, comps)
    return model, _info(st, ups)


def trainable_state(model) -> dict:
    sd = model.state_dict()
    if hasattr(model, 'backbone'):
        return {k: v for k, v in sd.items() if not k.startswith('backbone.') or '.lora_' in k}
    return sd


# ================================================================================================ inference ==
def infer_2d(model, x2d: np.ndarray, device) -> np.ndarray:
    from mic_agent.bm_1_11 import vfm_lora as VL
    return VL.predict_native_logits_for_unet(model, x2d[None], device, TRAIN_2D['infer_tile'], TRAIN_2D['infer_stride'],
                                             batch=8, amp=False)


def infer_3d(model, vol: np.ndarray, device, cfg3: dict) -> np.ndarray:
    return S3.predict_volume_logits(model, vol, device, tile=cfg3['infer_tile'], stride=cfg3['infer_stride'],
                                    batch=4, amp=False, zflip_tta=True)


def infer_vfm(model, x2d: np.ndarray, device) -> np.ndarray:
    from mic_agent.bm_1_11 import vfm_lora as VL
    return VL.predict_logits_sliding_window_native(model, x2d[None], PX, device, batch=8)


def resample_stack(vol: np.ndarray, tgt: np.ndarray, brush: np.ndarray):
    from mic_agent.bm_1_11 import vfm_lora as VL
    return (VL.resample_image(vol, PX), VL.resample_labels(tgt, PX),
            VL.resample_labels(brush.astype(np.uint8), PX).astype(bool))


def _save(path: Path, arr: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asarray(arr, np.float32))
    return rel(path)


def _ckpt(runs_dir: Path, part: str, arm: str, seed: int, model, meta: dict) -> None:
    import torch
    p = runs_dir / 'ckpt' / part / arm / f's{seed}.pt'
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'state_dict': trainable_state(model), 'arm': arm, 'part': part, 'seed': seed, **meta}, p)


def cfgs(smoke: bool) -> dict[str, dict]:
    c2, c3, cv = dict(TRAIN_2D), dict(TRAIN_3D), dict(TRAIN_VFM)
    if smoke:
        c2.update(SMOKE['2D'])
        c3.update(SMOKE['3D'])
        cv.update(SMOKE['VFM'])
    return {'2D': c2, '3D': c3, 'VFM': cv}


def run_part_a(seeds, C: dict, PA: dict, device, clock: GpuClock, runs_dir: Path, pristine) -> dict:
    """Train every Part A neural arm on the train half (cols [0, 2247)); save float32 native-grid logits of 0031 on
    cols [2391, 4638) (``val``) and on its own training columns (``train``, calibration input only)."""
    out: dict[str, Any] = {}
    stack_r = None
    for arm in ('2D_slice_indep', '3D_L1', '3D_L8_warmup', 'VFM_nnPU_L8'):
        rec = {'status': 'COMPLETED', 'per_seed': {}}
        for seed in seeds:
            if clock.exhausted:
                rec['status'] = 'ABORTED_BUDGET'
                break
            with clock.section(f'partA_train_infer_{arm}') as sec:
                if arm == '2D_slice_indep':
                    model, info = train_2d(seed, PA['vol_tr'][-1], PA['tgt_tr'], PA['brush_tr'], C['2D'], device)
                    lv, lt = infer_2d(model, PA['vol_val'][-1], device), infer_2d(model, PA['vol_tr'][-1], device)
                elif arm.startswith('3D'):
                    model, info = train_3d(seed, PA['vol_tr'], PA['tgt_tr'], PA['brush_tr'], C['3D'], device,
                                           l8=arm == '3D_L8_warmup')
                    lv = infer_3d(model, PA['vol_val'], device, C['3D'])[-1]
                    lt = infer_3d(model, PA['vol_tr'], device, C['3D'])[-1]
                else:
                    if stack_r is None:
                        # guard on the native grid BEFORE resampling (the resampled grid is wider than 2247 px)
                        S3.crop_sbfsem_train_half(PA['vol_tr'], col_offset=PA['tr_box_native'][1])
                        stack_r = resample_stack(PA['vol_tr'], PA['tgt_tr'], PA['brush_tr'])
                    model, info = train_vfm(seed, *stack_r, C['VFM'], device, pristine)
                    lv, lt = infer_vfm(model, PA['vol_val'][-1], device), infer_vfm(model, PA['vol_tr'][-1], device)
            d = runs_dir / 'part_a' / 'logits' / arm
            rec['per_seed'][str(seed)] = {**info, 'gpu_wall_s': round(sec.dt, 2),
                                          'val_logits': _save(d / f's{seed}_val.npy', lv),
                                          'train_logits': _save(d / f's{seed}_train.npy', lt)}
            _ckpt(runs_dir, 'part_a', arm, seed, model, {'train_cols': list(S3.TRAIN_COLS)})
            log(f'  Part A {arm} s{seed}: {sec.dt:.1f}s loss {info["loss_first10"]} -> {info["loss_last10"]} | '
                f'RD-M3 GPU {clock.hours:.3f} h')
            del model
            _empty_cache()
        out[arm] = rec
    return out


def _empty_cache() -> None:
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def c2_expected_schema(pristine) -> dict[str, tuple[int, ...]]:
    """Expected trainable state-dict ``{key: shape}`` of a ``Dinov2LoRASegmenter`` template (identical filter to
    ``bm_1_11_m2b_dec41a.trainable_state``: LoRA + stem + decoder + BN buffers, no frozen backbone weights)."""
    from mic_agent.bm_1_11 import vfm_lora as VL
    model = VL.Dinov2LoRASegmenter(backbone=copy.deepcopy(pristine))
    sd = {k: tuple(int(d) for d in v.shape) for k, v in trainable_state(model).items()}
    del model
    return sd


C2_ALLOWED_VFM_KEYS = frozenset({'model_id', 'revision', 'licence', 'local_files_only', 'downloads',
                                 'hub_kernels_disabled', 'hidden_size', 'patch_size', 'num_hidden_layers',
                                 'num_register_tokens', 'lora', 'target_px_nm', 'patch_px', 'token_grid'})
_C2_META_SCALAR_TYPES = (str, int, float, bool, type(None))
_C2_META_MAPPING_TYPES = (dict,)   # exact builtin dict only (post-R3: OrderedDict carries an instance __dict__)


def _assert_primitive_metadata(obj: Any, path: str, name: str) -> None:
    """Recursively require checkpoint metadata (everything outside ``state_dict``) to be plain JSON-like primitives
    (R2 MUST_FIX R1 #2; post-R3 RT-12 exit fix): exact builtin ``dict`` only (no ``OrderedDict`` / subclasses, which
    can carry hidden instance attributes) with ``str`` keys, ``list`` / ``tuple``, ``str`` /
    ``int`` / ``float`` / ``bool`` / ``None``. Tensors, arrays, bytes and any subclass / other object raise
    ``ValueError`` so no pixel payload can hide in ``vfm`` / ``train_frames`` / ``note`` etc."""
    t = type(obj)
    if t in _C2_META_SCALAR_TYPES:
        return
    if t in _C2_META_MAPPING_TYPES:
        for k, v in obj.items():
            if type(k) is not str:
                raise ValueError(f'{name}: {path} has a non-string key {k!r} ({type(k).__name__})')
            _assert_primitive_metadata(v, f'{path}[{k!r}]', name)
        return
    if t in (list, tuple):
        for i, v in enumerate(obj):
            _assert_primitive_metadata(v, f'{path}[{i}]', name)
        return
    raise ValueError(f'{name}: {path} is {t.__module__}.{t.__name__}; only primitive metadata is allowed outside '
                     'state_dict (no tensors / arrays / bytes / objects)')


def verify_and_load_c2_checkpoint(path: Path, expected_sd_keys_shapes: Mapping[str, Any], allowed_seeds,
                                  expected_revision: str, *, tem_frame_ids=None) -> tuple[dict, dict]:
    """Restricted, schema-verified load of one RD-M2b ``C2_dinov2b_lora_nnPU`` checkpoint (R1 MUST_FIX #2).

    1. ``torch.load(path, map_location='cpu', weights_only=True)`` (no arbitrary unpickling);
    2. top-level keys == ``S3.ALLOWED_C2_CKPT_KEYS`` exactly;
    3. arm / pinned VFM revision / seed / fold provenance; ``train_frames`` a list / tuple of TEM frame-id strings
       only (zero SBF-SEM ids, zero tensors / arrays; members of ``tem_frame_ids`` when given);
    4. ``state_dict`` keys == the template keys exactly, every value a ``torch.Tensor`` of the exact template shape,
       every dimension ``<= 1024`` and zero image-like ``H x W`` planes (two trailing dims both ``>= 32``).

    Returns ``(ck, proof)``; raises ``ValueError`` on any violation."""
    import torch
    name = Path(path).name
    ck = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(ck, Mapping):
        raise ValueError(f'{name}: checkpoint is not a mapping')
    keys = set(ck.keys())
    if keys != set(S3.ALLOWED_C2_CKPT_KEYS):
        raise ValueError(f'{name}: top-level keys {sorted(keys)} != allowed {sorted(S3.ALLOWED_C2_CKPT_KEYS)}')
    for k in sorted(keys - {'state_dict'}):          # R2 MUST_FIX: primitive-only metadata outside state_dict
        _assert_primitive_metadata(ck[k], k, name)
    if type(ck['vfm']) not in _C2_META_MAPPING_TYPES:
        raise ValueError(f'{name}: vfm must be a mapping')
    extra_vfm = set(ck['vfm']) - C2_ALLOWED_VFM_KEYS
    if extra_vfm:
        raise ValueError(f'{name}: unexpected vfm keys {sorted(extra_vfm)}')
    if ck['arm'] != C2_ARM:
        raise ValueError(f'{name}: arm {ck["arm"]!r} != {C2_ARM!r}')
    vfm = ck['vfm'] if isinstance(ck['vfm'], Mapping) else {}
    if vfm.get('revision') != expected_revision:
        raise ValueError(f'{name}: vfm revision {vfm.get("revision")!r} != pinned {expected_revision!r}')
    if isinstance(ck['seed'], bool) or not isinstance(ck['seed'], int) or int(ck['seed']) not in set(allowed_seeds):
        raise ValueError(f'{name}: seed {ck["seed"]!r} not in {sorted(allowed_seeds)}')
    if ck['fold'] not in C2_FOLDS:
        raise ValueError(f'{name}: fold {ck["fold"]!r} not in {C2_FOLDS}')
    tf = ck['train_frames']
    if not isinstance(tf, (list, tuple)) or not tf or not all(isinstance(x, str) for x in tf):
        raise ValueError(f'{name}: train_frames must be a non-empty list / tuple of frame-id strings')
    if set(tf) & set(S3.SBF_FRAMES) or any('Hackathon' in x for x in tf):
        raise ValueError(f'{name}: train_frames hold SBF-SEM ids')
    if tem_frame_ids is not None and not set(tf) <= set(tem_frame_ids):
        raise ValueError(f'{name}: train_frames {sorted(set(tf) - set(tem_frame_ids))} are not TEM frame ids')
    for k in ('family', 'input', 'note'):
        if not isinstance(ck[k], str):
            raise ValueError(f'{name}: {k} must be a string')
    if isinstance(ck['pi_u'], bool) or not isinstance(ck['pi_u'], (int, float)):
        raise ValueError(f'{name}: pi_u must be a number')
    sd = ck['state_dict']
    if not isinstance(sd, Mapping):
        raise ValueError(f'{name}: state_dict is not a mapping')
    want = {k: tuple(int(d) for d in v) for k, v in expected_sd_keys_shapes.items()}
    if set(sd.keys()) != set(want):
        extra, miss = sorted(set(sd) - set(want)), sorted(set(want) - set(sd))
        raise ValueError(f'{name}: state_dict keys differ from the template (extra {extra[:3]}, missing {miss[:3]})')
    max_dim = 0
    for k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            raise ValueError(f'{name}: state_dict[{k!r}] is {type(v).__name__}, not a tensor')
        shp = tuple(int(d) for d in v.shape)
        if shp != want[k]:
            raise ValueError(f'{name}: state_dict[{k!r}] shape {shp} != template {want[k]}')
        md = max(shp, default=1)
        if md > S3.C2_CKPT_MAX_TENSOR_DIM:
            raise ValueError(f'{name}: state_dict[{k!r}] dim {md} > {S3.C2_CKPT_MAX_TENSOR_DIM}')
        if len(shp) >= 2 and min(shp[-2:]) >= C2_IMAGE_PLANE_MIN_PX:
            raise ValueError(f'{name}: state_dict[{k!r}] {shp} looks like an H x W image plane')
        max_dim = max(max_dim, md)
    proof = {'weights_only': True, 'schema_verified': True, 'state_dict_exact_match': True, 'n_tensors': len(sd),
             'max_tensor_dim': int(max_dim), 'image_like_planes': 0, 'train_frames_tem_only': True,
             'n_train_frames': len(tf), 'metadata_tensors_rejected': True, 'loader':"torch.load(map_location='cpu', weights_only=True)"}
    return dict(ck), proof


def tem_frame_ids(rows: Mapping[str, dict]) -> set[str]:
    return {f for f, r in rows.items() if r['modality'] == 'TEM'}


def run_zeroshot(seeds, PA: dict, device, clock: GpuClock, runs_dir: Path, ledger: S3.SbfReadLedger, pristine,
                 smoke: bool, tem_ids=None) -> dict:
    """Eval-only ``VFM_TEM_zeroshot``: committed RD-M2b C2 checkpoints (restricted ``weights_only=True`` load +
    exact schema verification before any use), per-seed 4-fold ensemble."""
    from mic_agent.bm_1_11 import vfm_lora as VL
    files = sorted((REPO / C2_CKPT_DIR).glob('*.pt'))
    if smoke:
        files = [f for f in files if f.name == 'F0_s42.pt'][:SMOKE['n_zeroshot_ckpts']]
    if not files:
        return {'status': 'SKIPPED_MISSING_CHECKPOINTS', 'per_seed': {}}
    schema = c2_expected_schema(pristine)
    by_seed: dict[int, list] = {}
    for f in files:
        try:
            ck, proof = verify_and_load_c2_checkpoint(f, schema, SEEDS, VL.VFM_BASE_REVISION, tem_frame_ids=tem_ids)
        except ValueError as e:
            raise SystemExit(f'HARD STOP (modal isolation): {e}')
        if int(ck['seed']) not in seeds and not smoke:
            continue
        ledger.note_checkpoint(f, {'arm': ck['arm'], 'fold': ck['fold'], 'seed': int(ck['seed']),
                                   'trained_on': 'RD-M2b TEM dev CV (weights only)'}, proof=proof)
        with clock.section('partA_infer_VFM_TEM_zeroshot'):
            model = VL.Dinov2LoRASegmenter(backbone=copy.deepcopy(pristine))
            missing, unexpected = model.load_state_dict(ck['state_dict'], strict=False)
            if unexpected or any(not k.startswith('backbone.') or '.lora_' in k for k in missing):
                raise SystemExit(f'{f.name}: checkpoint keys do not match the segmenter ({unexpected[:3]}, '
                                 f'{[k for k in missing if ".lora_" in k][:3]})')
            model = model.to(device)
            lv = infer_vfm(model, PA['vol_val'][-1], device)
        by_seed.setdefault(int(ck['seed']), []).append(lv)
        del model
        _empty_cache()
    rec = {'status': 'COMPLETED', 'per_seed': {}, 'n_checkpoints': len(files),
           'ensemble': 'mean float32 logit over the seed\'s fold checkpoints', 'input_polarity':
           'SBF-SEM dark core kept negative (same normalisation as the SBF-SEM arms; no inversion)'}
    for s, arrs in sorted(by_seed.items()):
        p = _save(runs_dir / 'part_a' / 'logits' / 'VFM_TEM_zeroshot' / f's{s}_val.npy', np.mean(arrs, 0))
        rec['per_seed'][str(s)] = {'val_logits': p, 'n_folds': len(arrs)}
    return rec


def run_part_b(seeds, C: dict, PB: dict, device, clock: GpuClock, runs_dir: Path, pristine, perm: list[int]) -> dict:
    """Full-0031 models; seed-mean float32 logits of all 7 aligned slices (natural order) and, for the 3D arms, of a
    re-inference on the shuffled-Z volume (per-slice 2D / VFM arms: shuffled logits = permuted natural logits)."""
    out: dict[str, Any] = {}
    vol = PB['vol']
    vol_shuf = vol[perm]
    stack_r = None
    d = runs_dir / 'part_b' / 'logits'
    for arm in ('2D_slice_indep', '3D_L1', '3D_L8_warmup', 'VFM_nnPU_L8'):
        acc, acc_s, rec = None, None, {'status': 'COMPLETED', 'per_seed': {}}
        for seed in seeds:
            if clock.exhausted:
                rec['status'] = 'ABORTED_BUDGET'
                break
            with clock.section(f'partB_train_infer_{arm}') as sec:
                if arm == '2D_slice_indep':
                    model, info = train_2d(seed, vol[-1], PB['tgt'], PB['brush'], C['2D'], device)
                    lg = np.stack([infer_2d(model, s, device) for s in vol])
                elif arm.startswith('3D'):
                    model, info = train_3d(seed, vol, PB['tgt'], PB['brush'], C['3D'], device, l8=arm == '3D_L8_warmup')
                    lg = infer_3d(model, vol, device, C['3D'])
                else:
                    if stack_r is None:
                        stack_r = resample_stack(vol, PB['tgt'], PB['brush'])
                    model, info = train_vfm(seed, *stack_r, C['VFM'], device, pristine)
                    lg = np.stack([infer_vfm(model, s, device) for s in vol])
            dt = sec.dt
            acc = lg.astype(np.float64) if acc is None else acc + lg
            if arm.startswith('3D'):
                with clock.section(f'partB_shuffled_z_{arm}') as sec2:
                    ls = infer_3d(model, vol_shuf, device, C['3D'])
                acc_s = ls.astype(np.float64) if acc_s is None else acc_s + ls
                dt += sec2.dt
            rec['per_seed'][str(seed)] = {**info, 'gpu_wall_s': round(dt, 2)}
            _ckpt(runs_dir, 'part_b', arm, seed, model, {'train_region': 'full 0031'})
            log(f'  Part B {arm} s{seed}: {dt:.1f}s loss {info["loss_first10"]} -> {info["loss_last10"]} | '
                f'RD-M3 GPU {clock.hours:.3f} h')
            del model
            _empty_cache()
        n = len(rec['per_seed'])
        if n:
            rec['natural_logits'] = _save(d / f'{arm}_natural_seedmean.npy', acc / n)
            if acc_s is not None:
                rec['shuffled_logits'] = _save(d / f'{arm}_shufz_seedmean.npy', acc_s / n)
                rec['shuffled_method'] = 're-inference of every seed on the shuffled-Z volume'
            else:
                rec['shuffled_method'] = 'per-slice 2D inference: shuffled-Z logits = natural logits permuted (exact)'
            rec['n_seeds'] = n
        out[arm] = rec
    return out


# ================================================================================================ CPU workers ==
def rule_threshold(rule: Mapping[str, Any], arr: np.ndarray) -> float:
    """Same rule semantics as ``pu_loss.rule_logit_threshold``; for a non-logit response only ``q_full`` is used."""
    if rule['kind'] == 'global':
        p = float(rule['p'])
        return float(math.log(p / (1.0 - p)))
    return float(np.quantile(np.asarray(arr, np.float32), 1.0 - float(rule['pi'])))


def _load(path: str, z: int | None = None) -> np.ndarray:
    a = np.load(REPO / path, mmap_mode='r')
    return np.asarray(a[z] if z is not None else a)


def _cal_job(job):
    part, arm, seed, path, z, ri = job
    lg = _load(path, z)
    rule = _G['rules'][ri]
    mask = lg >= rule_threshold(rule, lg)
    brush = _G['pa_brush_tr'] if part == 'A' else _G['pb_brush']
    f1 = EM.REG.centerline_f1_nm(mask, brush, PX, tol_nm=50.0)['f1']
    return part, arm, seed, ri, {'f1': float(f1 or 0.0), 'fg': float(mask.mean())}


def _metrics_from_row(row: dict, n_px: int) -> dict:
    h, d = row['headline'], row['diagnostics']
    m = {k: h[k] for k in ('centerline_f1_50nm', 'centerline_f1_25nm', 'cldice', 'ms_dice_10nm', 'assd_nm',
                           'window_roc_auc_all', 'window_roc_auc_nonblank', 'shifted_null_fp_pct')}
    m.update({'centerline_recall_50nm': d.get('centerline_rec_50nm'),
              'centerline_precision_50nm': d.get('centerline_prec_50nm'),
              'pred_fg_frac': S3._r(d['pred_fg_px'] / n_px, 6), 'n_pos_windows': d.get('n_pos_windows'),
              'n_null_windows': d.get('n_null_windows')})
    return m


def _eval_job(job):
    """Score one map on 0031 cols [2391, 4638): ``rule`` None -> binary map at 0.5; else the rule's threshold applied
    to the map in its own (logit / response) units (monotone, so AUCs equal those of the probability)."""
    arm, seed, mode, path, rule = job
    arr = _load(path).astype(np.float64)
    thr = 0.5 if rule is None else rule_threshold(rule, arr)
    row = EM.evaluate_frame(arr, _G['pa_brush_val'], np.zeros(arr.shape, bool), _G['pa_geom'], threshold=thr)
    return arm, seed, mode, {**_metrics_from_row(row, arr.size), 'threshold': S3._r(thr, 6),
                             'rule': None if rule is None else rule['name']}


def _frangi_job(runs_dir: str):
    nb = load_script_module('mic_1_11_nonai_benchmark', REPO)
    mv, rv = nb.run_frangi_ridge(_G['pa_raw_val'], PX, black_ridges=True)
    _, rt = nb.run_frangi_ridge(_G['pa_raw_tr'], PX, black_ridges=True)
    d = Path(runs_dir) / 'part_a' / 'logits' / 'sbfsem_frangi_dark'
    return {'val_mask': _save(d / 'val_mask.npy', mv.astype(np.float32)), 'val_resp': _save(d / 'val_resp.npy', rv),
            'train_resp': _save(d / 'train_resp.npy', rt)}


def _qc_job(job):
    """Part B continuity / Z-persistence / paired Z-pitch width of one (aligned) stack of masks."""
    name, src, path, thr, perm = job
    if src == 'brush_copy':
        masks = np.repeat(_G['pb_brush'][None], len(S3.SBF_FRAMES), 0)
    elif src == 'mask_copy':
        masks = np.repeat((_load(path, len(S3.SBF_FRAMES) - 1) >= thr)[None], len(S3.SBF_FRAMES), 0)
    else:
        vol = _load(path)
        if perm is not None:
            vol = vol[perm]
        masks = vol >= thr
    panel, arr = S3.continuity_panel(masks, PX)
    thick = S3.paired_zpitch_thickness(_G['pb_vol6'], masks, arr['sites'], arr['normals'], arr['runs'], PX)
    d = S3.distance_maps_px(masks[-1:])[0]
    tol = S3.Z_MATCH_NM / PX
    agree = []
    for z in range(len(masks) - 1):
        sk = S3.skeleton_sites(masks[z], 200000)
        agree.append(S3._r(float((S3._lookup(d, sk) <= tol).mean())) if len(sk) else None)
    return name, {**panel, 'thickness_3d': thick,
                  'share_of_slice_centreline_within_50nm_of_registered_copy': agree,
                  'mask_source': src, 'threshold_logit': S3._r(thr, 6) if thr is not None else None}


def _pilot_job(_=None):
    """``sbfsem_band.z_persistence`` (frozen pilot: one-sided image-evidence persistence of the 0031 brush strokes vs
    shifted-null strokes through the native, unaligned slices 0030..0025), recomputed on the RD-M3 arrays."""
    from mic_agent.pilot_1_11 import pipeline as PP
    from mic_agent.pilot_1_11.dual_rail_dp import DUAL_RAIL, frame_noise
    cfg = SB.check_sbf_config(SB.SBF_CONFIG)
    fid = S3.SBF_LABELLED
    raw, brush, sh = _G['pb_raw_native'], _G['pb_brush'], _G['shifts']
    img = raw[fid]
    noise = frame_noise(img, PX, cfg, PP.P['seed'])
    snaps, stats = PP.snap_strokes(img, brush, PX, noise, cfg)
    nulls = PP.null_strokes(img, snaps, brush, PX, noise, cfg)
    order = list(S3.SBF_FRAMES[:-1])[::-1]
    slices = [raw[f] for f in order]
    ns = [frame_noise(s, PX, cfg, PP.P['seed']) for s in slices]
    for s in snaps + nulls:
        dual = s['ok'] & (s['snap']['state'] == DUAL_RAIL)
        s['z_run'] = SB.z_persistence(slices, [sh[f] for f in order], sh[fid], s['chain'], s['snap']['left_nm'],
                                      s['snap']['right_nm'], dual, PX, ns, cfg)
        s['dual_ok'] = dual
    cat = lambda ss: np.concatenate([s['z_run'][s['dual_ok']] for s in ss]) if ss else np.zeros(0)
    a, b = cat(snaps), cat(nulls)
    frac = lambda v, k: S3._r(float((v >= k).mean())) if len(v) else None
    return {'source': 'mic_agent.pilot_1_11.sbfsem_band.z_persistence (frozen, read-only import)',
            'slices': [f[-4:] for f in order], 'one_sided': True, 'n_sites': int(len(a)), 'n_null_sites': int(len(b)),
            'median_run': float(np.median(a)) if len(a) else None,
            'null_median_run': float(np.median(b)) if len(b) else None,
            'share_run_ge': {str(k): {'stroke': frac(a, k), 'null': frac(b, k)} for k in range(1, 7)},
            'note': 'image evidence for the painted 0031 strokes (model independent); +-50 nm common move'}


# ================================================================================================ aggregation ==
def select_rule(scores: Mapping[int, Mapping[str, float]], rule_idx: list[int]) -> dict:
    from mic_agent.bm_1_11 import pu_loss as PU
    rules = [_G['rules'][i] for i in rule_idx]
    ts = {_G['rules'][i]['name']: scores[i] for i in rule_idx}
    name, status = PU._select_rule(ts, rules, CAL['min_fg'], CAL['max_fg'], CAL['target_fg'])
    ri = next(i for i in rule_idx if _G['rules'][i]['name'] == name)
    return {'rule_index': ri, 'rule': dict(_G['rules'][ri]), 'status': status,
            'train_half_f1_50nm': S3._r(ts[name]['f1']), 'train_half_pred_fg_frac': S3._r(ts[name]['fg'], 6),
            'n_feasible_rules': sum(1 for v in ts.values() if CAL['min_fg'] <= v['fg'] <= CAL['max_fg'] and v['f1'] > 0)}


def seed_mean(rows: Mapping[str, Mapping[str, Any]]) -> dict:
    out = {}
    for k in METRIC_KEYS:
        vals = [float(r[k]) for r in rows.values() if r.get(k) is not None]
        out[k] = S3._r(float(np.mean(vals)), 6 if k == 'pred_fg_frac' else 4) if vals else None
        if len(vals) > 1:
            out[f'{k}_sd'] = S3._r(float(np.std(vals, ddof=1)), 4)
    out['n_seeds'] = len(rows)
    return out


def mode_block(rows: Mapping[str, Mapping[str, Any]], extra: dict | None = None) -> dict:
    m = seed_mean(rows)
    return {'seed_mean': m, 'two_sided_guard': S3.two_sided_guard(m), 'per_seed': dict(rows), **(extra or {})}


def best_arm(arms: Mapping[str, Any], mode: str) -> dict:
    cand = []
    for a, rec in arms.items():
        blk = rec.get(mode) or {}
        g = blk.get('two_sided_guard') or {}
        if g.get('pass'):
            cand.append((-(blk['seed_mean'].get('centerline_f1_50nm') or 0.0), a))
    if not cand:
        return {'arm': None, 'status': 'NONE_PASSES_TWO_SIDED_GUARD'}
    cand.sort()
    return {'arm': cand[0][1], 'status': 'PASSES_TWO_SIDED_GUARD',
            'centerline_f1_50nm': S3._r(-cand[0][0]), 'rank_rule': 'highest seed-mean centerline_f1_50nm among arms '
                                                                    'passing the two-sided guard'}


# ================================================================================================ figures ==
def export_figures(fig_dir: Path, PB: dict, masks: Mapping[str, np.ndarray], smoke: bool) -> dict:
    """Clean XY / XZ / YZ PNGs (no metadata, no banners) + ``manifest.json``. ``masks[arm]`` are aligned boolean
    ``(7, H, W)`` stacks on the Part B grid; the Registered-Copy contour is the 0031 brush at every slice."""
    vol, brush = PB['vol'], PB['brush']
    flag = masks['VFM_nnPU_L8']
    second = masks['3D_L8_warmup']
    h, w = brush.shape
    size = min(512, h, w)
    sub = brush.copy()
    c_lo = max(0, S3.VAL_COLS[0] - PB['box'][1])
    if c_lo < w - size:
        sub[:, :c_lo] = False                                  # prefer the 0031 validation columns
    box = S3.densest_box(sub, size, stride=32)
    rs, cs = _box_slice(box)
    lo, hi = np.percentile(vol[:, rs, cs], (0.5, 99.5))
    k = 2
    files: dict[str, Any] = {}

    def gray(a):
        return S3.gray_u8(a, (lo, hi))

    def xy(z: int, pred: np.ndarray, ref: np.ndarray, ref_color) -> np.ndarray:
        rgb = gray(vol[z][rs, cs])
        rgb = S3.tint(rgb, S3.contour(ref[rs, cs], 1), ref_color, 1.0)
        rgb = S3.tint(rgb, S3.contour(pred[z][rs, cs], 1), FIG_COLORS['prediction'], 1.0)
        rgb = S3.upscale(rgb, k)
        return S3.draw_scale_bar(rgb, PX / k, 1000.0, '1000 nm')

    files['sbfsem_xy_0031_overlay.png'] = xy(6, flag, brush, FIG_COLORS['brush'])
    files['sbfsem_xy_0028_pred.png'] = xy(3, flag, brush, FIG_COLORS['registered_copy'])
    files['sbfsem_xy_0025_pred.png'] = xy(0, flag, brush, FIG_COLORS['registered_copy'])
    row = box[0] + int(np.argmax(brush[rs, cs].sum(1)))
    col = box[1] + int(np.argmax(brush[rs, cs].sum(0)))

    pad_w, head_h = 84, 20

    def strip(zw_img: np.ndarray, zw_pred: np.ndarray, zw_ref: np.ndarray, pitch: float, label: str) -> np.ndarray:
        """One reslice strip: Z (0025 top -> 0031 bottom) stretched to the pitch (isotropic display), Registered-Copy
        contour (0031 brush, constant in Z) and the arm's prediction contour; a left pad holds a 200 nm Z bar."""
        g = S3.stretch_z(gray(zw_img), pitch, PX, k)
        ref = S3.stretch_z(np.repeat(zw_ref[None], zw_img.shape[0], 0), pitch, PX, k)
        pr = S3.stretch_z(zw_pred, pitch, PX, k)
        g = S3.tint(g, S3.contour(ref, 1), FIG_COLORS['registered_copy'], 1.0)
        g = S3.tint(g, S3.contour(pr, 1), FIG_COLORS['prediction'], 1.0)
        g = np.concatenate([np.zeros((g.shape[0], pad_w, 3), np.uint8), g], axis=1)
        g = S3.draw_scale_bar(g, PX / k, 200.0, 'Z 200 nm', vertical=True, corner='bl', margin=6)
        head = S3.draw_label(np.zeros((head_h, g.shape[1], 3), np.uint8), label, (pad_w + 4, 2), 13)
        return np.concatenate([head, g])

    def reslice(axis: str, pitch: float) -> np.ndarray:
        if axis == 'xz':
            img, p1, p2, ref = vol[:, row, cs], flag[:, row, cs], second[:, row, cs], brush[row, cs]
        else:
            img, p1, p2, ref = vol[:, rs, col], flag[:, rs, col], second[:, rs, col], brush[rs, col]
        s1 = strip(img, p1, ref, pitch, f'VFM_nnPU_L8 vs Registered-Copy, {int(pitch)} nm/slice')
        s2 = strip(img, p2, ref, pitch, f'3D_L8_warmup vs Registered-Copy, {int(pitch)} nm/slice')
        foot = np.zeros((40, s1.shape[1], 3), np.uint8)
        out = np.concatenate([s1, s2, foot])
        return S3.draw_scale_bar(out, PX / k, 500.0, '500 nm', margin=8)

    for pitch in S3.Z_PITCHES_NM:
        files[f'sbfsem_xz_reslice_{int(pitch)}nm.png'] = reslice('xz', pitch)
        files[f'sbfsem_yz_reslice_{int(pitch)}nm.png'] = reslice('yz', pitch)
    man = {'metadata_stripped': True, 'attribution': S3.DATASET_ATTRIBUTION, 'files': {},
           'crop_box_part_b_grid_rc': list(box), 'part_b_box_native_rc': PB['box'], 'xz_row': int(row),
           'yz_col': int(col), 'px_nm': PX, 'display_upscale': k, 'z_pitches_nm': list(S3.Z_PITCHES_NM),
           'colours': {'prediction_contour_VFM_nnPU_L8_or_3D_L8_warmup': FIG_COLORS['prediction'],
                       'brush_contour_0031': FIG_COLORS['brush'],
                       'registered_copy_contour_0031_brush': FIG_COLORS['registered_copy']},
           'content': 'aligned 0025..0031 stack (z = 0..6, 0031 grid); Part B qualitative propagation QC visuals; '
                      'no labels exist on 0025..0030', 'banners': 'none', 'personal_data': 'none',
           'smoke': bool(smoke)}
    for name, rgb in files.items():
        r = S3.write_png_stripped(fig_dir / name, rgb)
        man['files'][name] = {'path': rel(fig_dir / name), **r}
    write_json(fig_dir / 'manifest.json', man)
    return man


def threshold_masks(path: str, thr: float, box=None) -> np.ndarray:
    a = np.load(REPO / path, mmap_mode='r')
    return np.asarray(a) >= thr


# ================================================================================================ ledger ==
def read_ledger() -> dict:
    return json.loads((REPO / LEDGER).read_text(encoding='utf-8'))


def write_ledger(clock: GpuClock, device_name: str, note: str) -> dict:
    led = read_ledger()
    old = led['milestones'].get(LEDGER_KEY) or {}
    before = {k: copy.deepcopy(v) for k, v in led['milestones'].items() if k != LEDGER_KEY}
    s = float(old.get('gpu_wall_s') or 0.0) + clock.s
    parts = dict(old.get('parts_s') or {})
    for k, v in clock.parts.items():
        parts[k] = round(parts.get(k, 0.0) + v, 1)
    entry = {'gpu_hours': round(s / 3600.0, 4), 'gpu_wall_s': round(s, 1), 'cap_gpu_hours': M3_GPU_CAP_H,
             'device': device_name, 'parts_s': dict(sorted(parts.items())),
             'measure': 'torch.cuda.synchronize()-bracketed wall time of every RD-M3 model: training + float32 '
                        'inference (Part A val / train-half, Part B 7-slice natural + shuffled-Z), plus the eval-only '
                        'C2 zero-shot inference (CPU evaluation, Frangi, QC and figures excluded); cumulative over '
                        'every RD-M3 attempt', 'note': note}
    led['milestones'][LEDGER_KEY] = entry
    led['total_gpu_hours'] = round(sum(m['gpu_hours'] for m in led['milestones'].values()), 4)
    if {k: v for k, v in led['milestones'].items() if k != LEDGER_KEY} != before:
        raise SystemExit('HARD STOP: ledger update would alter prior milestones')
    if led['total_gpu_hours'] > TOTAL_GPU_CAP_H:
        raise SystemExit(f'HARD STOP: cumulative GPU {led["total_gpu_hours"]} h > {TOTAL_GPU_CAP_H} h')
    write_json(REPO / LEDGER, led)
    return led


def protected_status() -> str | None:
    return git('status', '--porcelain', '--', *PROTECTED_PATHS)


# ================================================================================================ notes ==
def _f(v, n=3):
    if v is None:
        return '-'
    if isinstance(v, bool):
        return 'PASS' if v else 'fail'
    try:
        return f'{float(v):.{n}f}'
    except (TypeError, ValueError):
        return str(v)


FIGURE_ORDER = ('sbfsem_xy_0031_overlay.png', 'sbfsem_xy_0028_pred.png', 'sbfsem_xy_0025_pred.png',
                'sbfsem_xz_reslice_50nm.png', 'sbfsem_xz_reslice_70nm.png', 'sbfsem_yz_reslice_50nm.png',
                'sbfsem_yz_reslice_70nm.png')


def _polarity_lines(s: dict) -> list:
    """Data & polarity lines read strictly from ``s['data']`` (``polarity`` + optional ``raw_tiff_polarity_check``)."""
    data = s.get('data') or {}
    pol = data.get('polarity') or {}
    if not pol:
        return []
    L = ['## Data & Polarity', '']
    rt = data.get('raw_tiff_polarity_check') or {}
    if rt:
        ident = ('pixel-identical to' if rt.get('pixel_identical_to_png') else 'NOT pixel-identical to')
        L.append(f'- raw SBF-SEM `{rt.get("raw_path")}` (mode {rt.get("raw_mode")}, {rt.get("shape_hw")}, measured by '
                 f'{rt.get("measured_by")}): median = {_f(rt.get("raw_median"), 1)}, brush-core median = '
                 f'{_f(rt.get("raw_core_median"), 1)}, delta = {_f(rt.get("delta"), 1)}, raw MAD = '
                 f'{_f(rt.get("raw_mad"), 1)} (scaled 1.4826 x MAD = {_f(rt.get("scaled_mad_1p4826"), 4)}); polarity '
                 f'`{rt.get("polarity")}`; {ident} `{rt.get("png_path")}` (max_abs_diff = {rt.get("max_abs_diff")}).')
        mp_ = rt.get('manifest_polarity_by_modality') or {}
        if mp_:
            L.append(f'- manifest `polarity` column (metadata only; zero TEM pixels read by RD-M3): '
                     f'{json.dumps(mp_, sort_keys=True)}. No TEM pixel polarity was measured by RD-M3.')
        if rt.get('plan_citation'):
            L.append(f'- plan context: {rt["plan_citation"]}.')
    L.append(f'- Part A train-half [0, 2247) normalisation: median = {_f(pol.get("region_median"), 1)}, scaled MAD '
             f'(1.4826 x MAD) = {pol.get("region_mad_scale")}, brush-core median = {_f(pol.get("core_median"), 1)}, '
             f'mad_core = {pol.get("mad_core")} (polarity `{pol.get("polarity")}`; assert {pol.get("assert")}).')
    return L + ['']


def _boundary_shortcut_lines(b: dict) -> list:
    arms = b.get('arms') or {}
    fr = {k: arms[k]['pred_fg_frac_per_slice'] for k in ('3D_L1', '3D_L8_warmup', '2D_slice_indep', 'VFM_nnPU_L8')
          if isinstance(arms.get(k), Mapping) and arms[k].get('pred_fg_frac_per_slice') is not None}
    if not fr:
        return []
    fmt = lambda v: '[' + ', '.join(('0' if x == 0 else f'{x:.4f}') for x in v) + ']'
    L = ['', 'Per-slice predicted foreground fraction (R-5), pred_fg_frac per slice z = 0..6 (0025..0031):', '']
    L += [f'- {k}: {fmt(v)}' for k, v in fr.items()]
    if any(len(v) > 2 and all(x == 0 for x in v[1:-1]) for v in fr.values()):
        collapsed = [k for k, v in fr.items() if len(v) > 2 and all(x == 0 for x in v[1:-1])]
        n = len(fr[collapsed[0]])
        L.append(f'- {", ".join(collapsed)}: the interior slices z = 1..{n - 2} predict exactly 0.0 foreground while '
                 'the stack-boundary slices do not. This observed pattern is consistent with single-boundary '
                 'supervision (only z = 6 / 0031 is labelled; z = 0 under Z-flip augmentation) combined with '
                 'zero-padded z_kernel = 3 convolutions (a stack-boundary shortcut); it is not proven causal without '
                 'a padding / supervision ablation.')
    if 'VFM_nnPU_L8' in fr:
        v = fr['VFM_nnPU_L8']
        L.append(f'- VFM_nnPU_L8 (per-slice 2D inference) density on all {len(v)} slices: {min(v):.4f}..{max(v):.4f}; '
                 '2D_slice_indep is per-slice by construction.')
    return L


def _registration_lines(s: dict) -> list:
    al = (s.get('data') or {}).get('alignment') or {}
    chk = al.get('train_half_only_shift_check') or {}
    disc = al.get('part_a_registration_disclosure')
    if not chk and not disc:
        return []
    L = ['## Part A registration provenance', '']
    if al.get('part_a_shifts_used_by_committed_run'):
        L.append(f'- Part A shifts used by the run whose metrics are reported: '
                 f'`{al["part_a_shifts_used_by_committed_run"]}`.')
    if disc:
        L.append(f'- {disc}')
    if chk:
        cum = {k[-4:]: v for k, v in chk['cumulative_shifts_px'].items()}
        L.append(f'- train-half-only check (`{chk.get("provenance")}`, cols {chk.get("cols_used")}): cumulative '
                 f'(dy, dx) px {json.dumps(cum)}; max |diff| vs upstream = {chk.get("max_abs_diff_vs_upstream_px")} px.')
    return L + ['']


def _calibration_lines(a: dict) -> list:
    cd = a.get('calibration_disclosure') or {}
    if not cd:
        return []
    return [f'- calibration disclosure: {cd.get("summary")}',
            f'- train_half_cal rule kinds selected per arm (over seeds): '
            f'{json.dumps(cd.get("selected_rule_kinds_by_arm", {}), sort_keys=True)}']


def _isolation_lines(s: dict) -> list:
    iso = s['modality_isolation']
    cks = iso.get('checkpoints_read') or []
    n_ver = sum(1 for c in cks if isinstance(c, Mapping)
                and (c.get('verification_proof') or {}).get('weights_only') is True
                and (c.get('verification_proof') or {}).get('schema_verified') is True)
    L = ['## Modal isolation', '',
         f'- frames read: {len(iso["frames_read"])} SBF-SEM (0025..0031); TEM frames read: {iso["n_tem_frames_read"]}; '
         f'checkpoints read: {len(cks)} ({n_ver} carry a weights_only=True + exact-schema verification proof)']
    cv = (s.get('remediation_audit') or {}).get('checkpoint_verification') or {}
    if cv:
        L.append(f'- checkpoint verification ({cv.get("when")}): {cv.get("n_verified")}/{cv.get("n_expected")} '
                 f'verified; sha256 match with the committed ledger entries: {cv.get("sha256_match_committed_ledger")}; '
                 f'max tensor dim {cv.get("max_tensor_dim")}; {cv.get("note")}')
    return L + ['']


def _provenance_lines(s: dict) -> list:
    ra = s.get('remediation_audit') or {}
    src = s.get('source_sha256') or {}
    if not ra and not src:
        return []
    L = ['## Provenance', '']
    if ra.get('producing_run_git_head'):
        L.append(f'- producing run git HEAD `{ra["producing_run_git_head"]}`'
                 + (f': {ra["producing_run_git_head_note"]}' if ra.get('producing_run_git_head_note') else '.'))
    ec = ra.get('evidence_commit') or {}
    if ec.get('commit'):
        L.append(f'- evidence commit `{ec["commit"]}` (first commit tracking the RD-M3 sources); blob sha256 '
                 f'{json.dumps(ec.get("source_sha256", {}), sort_keys=True)}')
    if src:
        L.append(f'- source sha256 ({s.get("source_sha256_timing", "-")}): {json.dumps(src, sort_keys=True)}')
    if ra.get('r1_remediation_note'):
        L.append(f'- {ra["r1_remediation_note"]}')
    return L + ['']


def _visuals_lines(s: dict) -> list:
    fig = s.get('figures') or {}
    if not fig.get('manifest'):
        return []
    files = fig.get('files') or {}
    names = [n for n in FIGURE_ORDER if n in files] + sorted(n for n in files if n not in FIGURE_ORDER)
    return ['## Visuals', '',
            f'- manifest `{fig["manifest"]}` (metadata_stripped: {fig.get("metadata_stripped")}, zero banners, '
            f'PNG chunks verified {{IHDR, IDAT, IEND}}); {len(names)} exported PNGs in `{fig.get("dir")}`:',
            *[f'  - `{n}`' for n in names], '']


def render_notes(s: dict) -> str:
    a, b = s['part_a'], s['part_b']
    L = [f'# RD-M3 sparse-Z 3D SBF-SEM ({s["mode"]}) -- Challenge 1.11, {s["date_jst"]}', '',
         f'Spec `{s["spec"]}`; authorisation {s["authorization"]}. Specimen `Os80_IIb` (single specimen; all frames dev).',
         f'Command: `{s["command"]}`', '',
         *_isolation_lines(s),
         *_polarity_lines(s),
         *_registration_lines(s),
         f'## Part A -- `{a["label"]}` (0031 cols {a["train_cols"]} -> {a["val_cols"]}, guard {a["guard_cols"]} = '
         f'{a["guard_band_nm"]} nm)', '',
         'Single-slice spatial dev-validation on one specimen; no independent generalisation claim.', '',
         '| arm | mode | F1@50 | F1@25 | clDice | msDice10 | ASSD nm | AUC all | AUC nonblank | null FP % | fg frac | '
         'recall@50 | two-sided guard |', '|' + '---|' * 13]
    for arm, rec in a['arms'].items():
        for mode in ('fixed_p05', 'train_half_cal'):
            blk = rec.get(mode) or {}
            m = blk.get('seed_mean')
            if not m:
                L.append(f'| {arm} | {mode} | {blk.get("status", "-")} |' + ' |' * 11)
                continue
            L.append(f'| {arm} | {mode} | {_f(m["centerline_f1_50nm"])} | {_f(m["centerline_f1_25nm"])} | '
                     f'{_f(m["cldice"])} | {_f(m["ms_dice_10nm"])} | {_f(m["assd_nm"], 1)} | '
                     f'{_f(m["window_roc_auc_all"])} | {_f(m["window_roc_auc_nonblank"])} | '
                     f'{_f(m["shifted_null_fp_pct"], 2)} | {_f(m["pred_fg_frac"], 4)} | '
                     f'{_f(m["centerline_recall_50nm"])} | {_f(blk["two_sided_guard"]["pass"])} |')
    L += ['', f'- guard rule: {a["two_sided_guard_rule"]}',
          f'- best arm (train_half_cal): {a["selected_part_a_arm"]["train_half_cal"]}',
          f'- best arm (fixed_p05): {a["selected_part_a_arm"]["fixed_p05"]}',
          *_calibration_lines(a),
          f'- {a["contrast_null_disclosure"]}', '',
          f'## Part B -- `{b["label"]}` (0031 -> 0025, unlabelled slices; qualitative only)', '',
          '| stack | inter-slice IoU | inter-slice clF1@50 | persist >= 3 slices | shifted-null persist >= 3 | '
          'mean run (slices) | width 50 nm pitch (median) | width 70 nm pitch (median) |', '|' + '---|' * 8]
    for arm, rec in b['arms'].items():
        if not isinstance(rec, Mapping) or 'z_persistence' not in rec:
            continue
        zp, th = rec['z_persistence'], rec['thickness_3d']['z_pitch_pair_nm']
        L.append(f'| {arm} | {_f(rec["inter_slice_iou"]["mean"])} | {_f(rec["inter_slice_cl_f1_50nm"]["mean"])} | '
                 f'{_f(zp["persist_ge3_slices"])} | {_f(zp["shifted_null"]["persist_ge3_slices"])} | '
                 f'{_f(rec["mean_run_length_slices"], 2)} | {_f(th["50_nm"]["median_nm"], 1)} | '
                 f'{_f(th["70_nm"]["median_nm"], 1)} |')
    sz = b['shuffled_z']
    L += ['', f'Shuffled-Z negative control (seed {sz["seed"]}, perm {sz["perm"]}; 0031 fixed at z = 6):', '',
          '| arm | IoU nat / shuf | clF1 nat / shuf | persist>=3 nat / shuf | drops cleanly |', '|---|---|---|---|---|']
    for arm, rec in sz['arms'].items():
        dr = rec['drop']
        L.append(f'| {arm} | {_f(dr["inter_slice_iou"]["natural"])} / {_f(dr["inter_slice_iou"]["shuffled"])} | '
                 f'{_f(dr["inter_slice_cl_f1_50nm"]["natural"])} / {_f(dr["inter_slice_cl_f1_50nm"]["shuffled"])} | '
                 f'{_f(dr["persist_ge3_slices"]["natural"])} / {_f(dr["persist_ge3_slices"]["shuffled"])} | '
                 f'{_f(dr["continuity_drops_cleanly"])} |')
    L += _boundary_shortcut_lines(b)
    L += ['', f'- B5_SAM2: {b["B5_SAM2"]["status"]} ({b["B5_SAM2"]["reason"]})',
          f'- {b["dec39_disclosure"]}', f'- pilot image-evidence Z-persistence (sbfsem_band.z_persistence): '
          f'{json.dumps(b["pilot_image_z_persistence"].get("share_run_ge", {}).get("3"))} (share run >= 3; stroke / null)',
          '', *_visuals_lines(s), '## GPU', '', f'- RD-M3 GPU this run: {_f(s["gpu"]["rd_m3_gpu_hours_this_run"], 4)} h (cap '
          f'{s["gpu"]["cap_gpu_hours"]} h); ledger written: {s["gpu"]["ledger_written"]}', '',
          *_provenance_lines(s),
          '## Licensing', '', f'- {s["licensing"]["vfm"]}', f'- {s["licensing"]["other"]}',
          f'- dataset: {S3.DATASET_ATTRIBUTION}', '']
    text = '\n'.join(L)
    bad = S3.check_text_terms(text)
    if bad:
        raise RuntimeError(f'NOTES.md would contain forbidden wording {bad}')
    return text


# ================================================================================================ R1 audit helpers ==
PRODUCING_RUN_GIT_HEAD = '757ac40c33faea69de247e404f08c82209329374'
EVIDENCE_COMMIT = '026e95c'
PART_B_ALIAS_NOTE = ('R1 #8: Part B calibration reads the full-0031 in-sample logits; the shared select_rule field '
                     'names train_half_f1_50nm / train_half_pred_fg_frac are kept verbatim for compatibility and '
                     'mirrored as in_sample_full_0031_f1_50nm / in_sample_full_0031_fg_frac (identical values)')


def source_hashes() -> dict:
    """SHA-256 of every ``SOURCE_FILES`` path (R1 #7: execution-source provenance)."""
    return {p: sha_file(REPO / p) for p in SOURCE_FILES}


def build_calibration_disclosure(arms_a: Mapping[str, Any]) -> dict:
    """Rule kinds chosen by each Part A arm's ``train_half_cal`` over seeds + the R1 #3 adaptive-threshold note."""
    by_arm: dict[str, Any] = {}
    for arm, rec in arms_a.items():
        rbs = (rec.get('train_half_cal') or {}).get('rules_by_seed') or {}
        if not rbs:
            continue
        per = {str(sd): {'kind': r['rule']['kind'], 'name': r['rule']['name']} for sd, r in sorted(rbs.items())}
        kinds = sorted({v['kind'] for v in per.values()})
        by_arm[arm] = {'by_seed': per, 'kinds': kinds,
                       'n_global_p': sum(v['kind'] == 'global' for v in per.values()),
                       'n_q_full_pi': sum(v['kind'] == 'q_full' for v in per.values())}
    return {'selected_rule_kinds_by_arm': by_arm,
            'rule_kinds': {'global@p': 'fixed logit threshold log(p / (1 - p)), frozen at selection',
                           'q_full@pi': 'quantile rule: threshold = the (1 - pi) quantile of the scored map itself'},
            'summary': ('train_half_cal selects one rule per arm and seed using only the arm\'s own logits on 0031 '
                        'cols [0, 2247) and the train-half brush (zero cols [2391, 4638) label access). A selected '
                        'global@p rule is a numerically frozen logit threshold. A selected q_full@pi rule freezes only '
                        'the quantile pi: its numerical threshold is recomputed on each validation map\'s own logit '
                        'distribution (an adaptive density threshold, pu_loss semantics), so the validation predicted '
                        'foreground fraction is ~pi by construction and the guard\'s foreground-density check is '
                        'partly set by the selected pi. fixed_p05 uses the fixed logit 0.0 (p >= 0.5) on every arm '
                        '(R1 #3 disclosure; scores unchanged)')}


def measure_raw_tiff_polarity(rows: Mapping[str, dict]) -> dict:
    """Programmatic raw-TIFF vs PNG identity and dark-core polarity of SBF-SEM ``0031`` (R1 #4). Reads only the 0031
    raw TIFF, the 0031 grey PNG (SHA-256 verified against the manifest) and the 0031 brush mask; zero TEM pixels.
    ``manifest_polarity_by_modality`` is computed from manifest metadata only."""
    from PIL import Image
    fid = S3.SBF_LABELLED
    data = REPO / DATA_REL
    png_rel = f'{DATA_REL}/{PNG_0031}'
    png_bytes = (REPO / png_rel).read_bytes()
    if hashlib.sha256(png_bytes).hexdigest() != rows[fid]['image_sha256']:
        raise SystemExit(f'{png_rel}: sha256 differs from the manifest')
    with Image.open(REPO / RAW_0031_TIF) as im:
        mode = im.mode
        raw_arr = np.asarray(im)
    with Image.open(REPO / png_rel) as im:
        png_arr = np.asarray(im)
    with Image.open(data / 'annotations' / 'masks_trinary' / f'{fid}_mask.png') as im:
        brush = np.asarray(im) == 1
    core = targets.build_trinary_target(brush, PX, None, mode='eroded_rim_255') == 1
    rec = S3.raw_tiff_polarity_stats(raw_arr, png_arr, core)
    by_mod: dict[str, dict[str, int]] = {}
    for r in rows.values():
        d = by_mod.setdefault(r['modality'], {})
        d[r['polarity']] = d.get(r['polarity'], 0) + 1
    return {**rec, 'raw_path': RAW_0031_TIF, 'raw_mode': mode, 'png_path': png_rel,
            'measured_by': 'bm_1_11_m3_sbfsem.measure_raw_tiff_polarity',
            'manifest_polarity_by_modality': {k: dict(sorted(v.items())) for k, v in sorted(by_mod.items())},
            'plan_citation': PLAN_POLARITY_CITATION}


def audit_part_a_alignment_fields(part_a_shifts_mode: str, train_half_est: Mapping, upstream_shifts: Mapping,
                                  is_committed_remediation: bool) -> dict:
    """Part A registration provenance fields for ``data['alignment']`` (R1 MUST_FIX #1, B-2 / B-3 / R-5)."""
    chk = train_half_shift_check(train_half_est, upstream_shifts)
    used = 'upstream_sbfsem_alignment_json' if is_committed_remediation else part_a_shifts_mode
    if is_committed_remediation:
        disc = (f'The committed {COMMITTED_RUN_GPU_H} GPU-h RD-M3 run first cropped each Part A slice 0025..0031 with '
                'crop_sbfsem_train_half (cols [0, 2247)) and normalised it before alignment, and then applied the '
                f'upstream full-frame `{ALIGN_JSON}` displacements to the cropped slices (ndi.shift using offsets '
                'estimated across the full 4068 x 4638 slices, i.e. including guard / validation columns). No '
                'validation pixel entered any training array, but the registration displacement is an indirect '
                'dependency for the stack-using arms 3D_L1, 3D_L8_warmup and the L8 term of VFM_nnPU_L8. The '
                'single-slice 0031 arms 2D_slice_indep, sbfsem_frangi_dark and VFM_TEM_zeroshot use shift = '
                '[0.0, 0.0] (0031 is the reference grid) and are unaffected. The committed metrics are preserved '
                'verbatim (B-2 / B-3); the train-half-only re-estimate above is recorded for comparison only. New '
                'runs default to --part-a-shifts train-half.')
    elif part_a_shifts_mode == 'upstream-json':
        disc = ('This run (--part-a-shifts upstream-json) cropped each Part A slice with crop_sbfsem_train_half '
                '(cols [0, 2247)) and normalised it before alignment, and then applied the upstream full-frame '
                f'`{ALIGN_JSON}` displacements (estimated across the full 4068 x 4638 slices, i.e. including guard / '
                'validation columns): an indirect registration dependency for the stack-using arms; the '
                'train-half-only re-estimate above is recorded for comparison only.')
    else:
        disc = ('Part A registration shifts of this run were estimated from the 0031..0025 cols [0, 2247) crops only '
                '(estimate_pairwise_shifts_train_half, --part-a-shifts train-half); the upstream full-frame '
                f'`{ALIGN_JSON}` shifts are used by Part B only.')
    return {'train_half_only_shift_check': chk, 'part_a_shifts_used_by_committed_run': used,
            'part_a_registration_disclosure': disc}


def reverify_c2_checkpoints_for_audit(existing_cks: list[dict], rows: Mapping[str, dict]) -> tuple[list[dict], dict]:
    """Re-verify all 12 RD-M2b C2 checkpoints (restricted ``weights_only=True`` load + exact schema) and require an
    exact SHA-256 / path match with the committed ledger entries (R1 MUST_FIX #2). Offline; CPU only."""
    from mic_agent.bm_1_11 import vfm_lora as VL
    files = sorted((REPO / C2_CKPT_DIR).glob('*.pt'))
    if len(files) != 12 or len(existing_cks) != 12:
        raise SystemExit(f'HARD STOP: expected 12 C2 checkpoints (found {len(files)} files, '
                         f'{len(existing_cks)} committed ledger entries)')
    pristine = VL.load_dinov2_base()
    schema = c2_expected_schema(pristine)
    del pristine
    tem = tem_frame_ids(rows)
    by_path = {rel(f): f for f in files}
    out, max_dim = [], 0
    for old in existing_cks:
        f = by_path.get(old['path'])
        if f is None:
            raise SystemExit(f'HARD STOP: committed checkpoint {old["path"]} not found')
        if sha_file(f) != old['sha256']:
            raise SystemExit(f'HARD STOP: {old["path"]} sha256 differs from the committed ledger entry')
        try:
            ck, proof = verify_and_load_c2_checkpoint(f, schema, SEEDS, VL.VFM_BASE_REVISION, tem_frame_ids=tem)
        except ValueError as e:
            raise SystemExit(f'HARD STOP (modal isolation): {e}')
        if (ck['arm'], ck['fold'], int(ck['seed'])) != (old.get('arm'), old.get('fold'), old.get('seed')):
            raise SystemExit(f'HARD STOP: {old["path"]} arm / fold / seed differ from the committed ledger entry')
        S3.check_checkpoint_proof(proof)
        out.append({**{k: v for k, v in old.items() if k not in ('contains_pixels', 'verification_proof')},
                    'contains_pixels': False, 'verification_proof': proof})
        max_dim = max(max_dim, int(proof['max_tensor_dim']))
        del ck
    cv = {'when': 'R1_remediation_audit_2026-12-16', 'n_verified': len(out), 'n_expected': 12,
          'sha256_match_committed_ledger': True, 'max_tensor_dim': max_dim,
          'note': ('the committed run deserialised these files with weights_only=False; this audit re-loads the '
                   'byte-identical files (sha256 equal to the committed ledger) with weights_only=True, exact '
                   'top-level keys, exact state-dict key / shape match, every dim <= 1024 and zero H x W image '
                   'planes, so contains_pixels = False is now derived from the verification proof')}
    return out, cv


def _part_b_aliases(dr: Mapping[str, Any]) -> dict:
    return {'in_sample_full_0031_f1_50nm': dr.get('train_half_f1_50nm'),
            'in_sample_full_0031_fg_frac': dr.get('train_half_pred_fg_frac'), 'field_name_note': PART_B_ALIAS_NOTE}


_PART_B_ALIAS_KEYS = ('in_sample_full_0031_f1_50nm', 'in_sample_full_0031_fg_frac', 'field_name_note')


def _strip_part_b_aliases(part_b: Mapping[str, Any]) -> dict:
    b = copy.deepcopy(dict(part_b))
    for rec in (b.get('arms') or {}).values():
        if isinstance(rec, dict) and isinstance(rec.get('decision_rule'), dict):
            for k in _PART_B_ALIAS_KEYS:
                rec['decision_rule'].pop(k, None)
    return b


def _metric_snapshot(s: Mapping[str, Any]) -> dict:
    """Everything the audit must leave verbatim: Part A (minus the added disclosure), Part B (minus the added
    aliases: metrics, thresholds, thickness, shuffled-Z), GPU block, seeds, split."""
    a = copy.deepcopy({k: v for k, v in s['part_a'].items() if k != 'calibration_disclosure'})
    return {'part_a': a, 'part_b': _strip_part_b_aliases(s['part_b']), 'gpu': copy.deepcopy(s['gpu']),
            'seeds': list(s['seeds']), 'split_sha256': s['split_sha256'],
            'alignment_shifts_px': copy.deepcopy(s['data']['alignment']['shifts_px']),
            'polarity': copy.deepcopy(s['data']['polarity'])}


def refresh_audit(out_dir: Path) -> int:
    """Zero-GPU R1 remediation audit of a finished RD-M3 run (no training, no inference, no ledger write)."""
    p = out_dir / 'summary_m3.json'
    if not p.is_file():
        raise SystemExit(f'HARD STOP: {rel(p)} is missing (--refresh-audit needs a finished run)')
    ledger_sha_before = sha_file(REPO / LEDGER)
    summary = json.loads(p.read_text(encoding='utf-8'))
    before = _metric_snapshot(summary)
    sp = verify_split()
    if sp['sha256'] != summary['split_sha256']:
        raise SystemExit('HARD STOP: split sha256 differs from the committed summary')
    rows = manifest_rows()
    align = S3.load_alignment(REPO / ALIGN_JSON)
    if S3.json_safe(align['shifts']) != summary['data']['alignment']['shifts_px']:
        raise SystemExit('HARD STOP: sbfsem_alignment.json shifts differ from the committed summary')
    ledger = S3.SbfReadLedger(S3.SBF_FRAMES, REPO)
    tr = []
    for fid in S3.SBF_FRAMES:       # the 7 permitted grey PNGs, sha256-verified; only cols [0, 2247) are used
        img = ledger.read_png(fid, REPO / DATA_REL / 'preprocessed' / 'images_gray' / f'{fid}.png',
                              rows[fid]['image_sha256'])
        tr.append(S3.train_half_from_native(img.astype(np.float32)))
        del img
    est = S3.estimate_pairwise_shifts_train_half(tr, S3.SBF_FRAMES)
    del tr
    log(f'  train-half shifts {est["cumulative_shifts_px"]}')
    # R2 SHOULD_FIX: only the historical 757ac40 upstream-json run receives the historical attribution; any other
    # finished run keeps its own registration mode ('train-half' verbatim) and its own producing HEAD.
    al0 = (summary.get('data') or {}).get('alignment') or {}
    existing_mode = al0.get('part_a_shifts_used_by_committed_run') or al0.get('part_a_shifts_mode')
    orig_head = summary.get('git_head')
    is_historical = (existing_mode != 'train-half') and (orig_head == PRODUCING_RUN_GIT_HEAD)
    summary['data']['alignment'].update(audit_part_a_alignment_fields(
        'train-half' if existing_mode == 'train-half' else 'upstream-json', est, align['shifts'], is_historical))
    summary['data']['raw_tiff_polarity_check'] = measure_raw_tiff_polarity(rows)
    summary['part_a']['calibration_disclosure'] = build_calibration_disclosure(summary['part_a']['arms'])
    for rec in summary['part_b']['arms'].values():
        if isinstance(rec, dict) and isinstance(rec.get('decision_rule'), dict):
            rec['decision_rule'].update(_part_b_aliases(rec['decision_rule']))
    iso = summary['modality_isolation']
    cks, cv = reverify_c2_checkpoints_for_audit(list(iso['checkpoints_read']), rows)
    iso['checkpoints_read'] = cks
    audit_add = ('; R1 remediation audit: checkpoint entries re-verified with a weights_only=True + exact-schema '
                 'proof (remediation_audit.checkpoint_verification)')
    if audit_add not in iso.get('audit', ''):
        iso['audit'] = iso.get('audit', '') + audit_add
    src = source_hashes()
    summary['source_sha256'] = src
    summary['source_sha256_timing'] = 'post_r1_remediation'
    if is_historical:
        prov = {'producing_run_git_head': PRODUCING_RUN_GIT_HEAD,
                'producing_run_git_head_note': (f'{PRODUCING_RUN_GIT_HEAD[:7]} was HEAD when the committed run '
                                                'executed; it preceded the initial commit of the RD-M3 runner and '
                                                f'sbfsem_3d.py (first tracked in {EVIDENCE_COMMIT}), so it cannot '
                                                'reconstruct the executable; the uncommitted working-tree sources of '
                                                'that run were not hashed (R1 #7)'),
                'evidence_commit': {'commit': EVIDENCE_COMMIT,
                                    'source_sha256': {f: hashlib.sha256(git_show_bytes(EVIDENCE_COMMIT, f)).hexdigest()
                                                      for f in SOURCE_FILES},
                                    'note': ('first commit tracking the RD-M3 sources and this summary (blob sha256 '
                                             'above)')}}
    else:
        prov = {'producing_run_git_head': orig_head}
    summary['remediation_audit'] = {
        'command': command_string(['--refresh-audit']), 'gpu_hours': 0.0, 'ledger_written': False,
        **prov,
        'checkpoint_verification': cv,
        'r1_remediation_note': ('R1 remediation (0 GPU-h): every committed Part A / Part B metric, guard, threshold '
                                'and thickness record is preserved verbatim (asserted before writing); added Part A '
                                'registration provenance + train-half-only shift check (#1), weights_only checkpoint '
                                're-verification (#2), calibration disclosure (#3), measured raw-TIFF polarity (#4), '
                                'source hashes and run / evidence commit distinction (#7) and Part B in-sample field '
                                'aliases (#8); runs/1_11_rd/gpu_budget_ledger.json untouched (R3 gpt-6.3-astra returned '
                                'VERDICT: REVISE on 1 MUST_FIX: OrderedDict instance attributes; closed post-R3 under '
                                'RT-12 exit by restricting metadata mappings strictly to exact builtin dict without '
                                'launching a Round 4 review)'),
        'read_ledger': {'frames_read': ledger.report(prohibited_pools(sp['split'], rows))['frames_read'],
                        'cols_used': est['cols_used'],
                        'extra_reads': [RAW_0031_TIF, f'{DATA_REL}/{PNG_0031}',
                                        f'{DATA_REL}/annotations/masks_trinary/{S3.SBF_LABELLED}_mask.png'],
                        'tem_frames_read': []}}
    summary = S3.json_safe(summary)
    after = _metric_snapshot(summary)
    assert after == before, 'R1 audit would alter committed metrics'
    summary['contract_check'] = S3.validate_summary_m3(summary)
    if sha_file(REPO / LEDGER) != ledger_sha_before:
        raise SystemExit('HARD STOP: gpu_budget_ledger.json changed during --refresh-audit')
    write_json(p, summary)
    (out_dir / 'NOTES.md').write_text(render_notes(summary), encoding='utf-8')
    if sha_file(REPO / LEDGER) != ledger_sha_before:
        raise SystemExit('HARD STOP: gpu_budget_ledger.json changed during --refresh-audit')
    log(f'R1 audit: wrote {rel(p)} and NOTES.md (0 GPU-h; ledger untouched)')
    return 0


def git_show_bytes(commit: str, path: str) -> bytes:
    r = subprocess.run(['git', '-C', str(REPO), 'show', f'{commit}:{path}'], capture_output=True, timeout=60)
    if r.returncode != 0:
        raise SystemExit(f'git show {commit}:{path} failed')
    return r.stdout


# ================================================================================================ main ==
def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--seeds', type=str, default=None, help='comma list (default 42,137,2026; smoke 42)')
    ap.add_argument('--device', type=str, default=None)
    ap.add_argument('--runs-dir', type=str, default=None)
    ap.add_argument('--out', type=str, default=None)
    ap.add_argument('--allow-cpu', action='store_true', help='permit a full run without CUDA (very slow)')
    ap.add_argument('--refresh-notes', action='store_true',
                    help='only re-render NOTES.md from an existing summary_m3.json (no training, no ledger write)')
    ap.add_argument('--export-figures', action='store_true', help='only re-export figures from a finished run')
    ap.add_argument('--part-a-shifts', choices=PART_A_SHIFTS_CHOICES, default=PART_A_SHIFTS_DEFAULT,
                    help='Part A registration: train-half (default; shifts from cols [0, 2247) only) or upstream-json '
                         '(full-frame sbfsem_alignment.json, reproduces the committed run)')
    ap.add_argument('--refresh-audit', action='store_true',
                    help='zero-GPU R1 remediation audit of the finished run in --out: preserves every Part A / Part B '
                         'metric, guard, threshold and thickness record verbatim (B-2 / B-3), adds provenance fields, '
                         're-renders NOTES.md; never alters runs/1_11_rd/gpu_budget_ledger.json')
    return ap.parse_args(argv)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    if args.refresh_notes:
        d = (REPO / (args.runs_dir or SMOKE_RUNS) / 'smoke_report') if args.smoke else REPO / (args.out or DEFAULT_OUT)
        summ = json.loads((d / 'summary_m3.json').read_text(encoding='utf-8'))
        (d / 'NOTES.md').write_text(render_notes(summ), encoding='utf-8')
        log(f'refreshed {rel(d / "NOTES.md")}')
        return 0
    if args.refresh_audit:
        return refresh_audit(REPO / (args.out or DEFAULT_OUT))
    t_start = time.time()
    src_sha = source_hashes()
    smoke = bool(args.smoke)
    runs_dir = REPO / (args.runs_dir or (SMOKE_RUNS if smoke else DEFAULT_RUNS))
    out_dir = (runs_dir / 'smoke_report') if smoke else REPO / (args.out or DEFAULT_OUT)
    seeds = tuple(int(s) for s in args.seeds.split(',')) if args.seeds else ((42,) if smoke else SEEDS)
    ledger_sha_before = sha_file(REPO / LEDGER)
    prot = protected_status()
    if prot and not smoke:
        raise SystemExit(f'HARD STOP: protected paths modified:\n{prot}')
    log(f'RD-M3 {"SMOKE" if smoke else "FULL"} run; seeds {seeds}; runs {rel(runs_dir)}')
    sp = verify_split()
    split = sp['split']
    rows = manifest_rows()
    bg = json.loads((REPO / BG_MANIFEST).read_text(encoding='utf-8'))
    align = S3.load_alignment(REPO / ALIGN_JSON)
    pilot_shifts = SB.load_shifts(REPO / DATA_REL)
    if pilot_shifts != align['shifts'] or align['px_nm'] != PX:
        raise SystemExit('HARD STOP: sbfsem_alignment.json shifts differ from sbfsem_band.load_shifts')
    ledger = S3.SbfReadLedger(S3.SBF_FRAMES, REPO)
    D = load_sbf_data(ledger, rows, bg)
    log(f'  loaded 7 SBF-SEM frames; 0031 target counts {D["target_counts"]}')
    PA = prepare_part_a(D, align['shifts'], smoke, part_a_shifts=args.part_a_shifts)
    al_fields = audit_part_a_alignment_fields(args.part_a_shifts, PA['part_a_shifts']['train_half_estimate'],
                                              align['shifts'], False)
    raw_pol = measure_raw_tiff_polarity(rows)
    PB = prepare_part_b(D, align['shifts'], smoke)
    log(f'  Part A train box {PA["tr_box_native"]} val box {PA["val_box_native"]}; Part B box {PB["box"]}; '
        f'polarity mad_core {PA["polarity"]["mad_core"]}')
    vol_full_shape = PB['vol'].shape
    _, perm = S3.permute_z_order(np.arange(len(S3.SBF_FRAMES)), seed=S3.SHUFFLE_SEED)
    if args.export_figures:
        return export_only(runs_dir, PB)

    from mic_agent.bm_1_11 import pu_loss as PU
    geom = EM.build_frame_geometry('0031_cols_2391_4638', PA['raw_val'], PA['brush_val'], PX)
    _G.update({'rules': PU.candidate_rules(), 'pa_brush_tr': PA['brush_tr'], 'pa_brush_val': PA['brush_val'],
               'pa_geom': geom, 'pa_raw_val': PA['raw_val'], 'pa_raw_tr': PA['raw_tr'], 'pb_brush': PB['brush'],
               'pb_vol6': PB['vol'][-1], 'pb_raw_native': PB['raw_native'], 'shifts': align['shifts']})
    all_rules = list(range(len(_G['rules'])))
    q_rules = [i for i, r in enumerate(_G['rules']) if r['kind'] == 'q_full']
    log(f'  val geometry: {geom.n_pos_windows} positive / {geom.n_null_windows} null windows')
    del D
    pool = mp.get_context('fork').Pool(max(1, int(args.workers)))      # forked before any CUDA initialisation
    frangi_async = pool.apply_async(_frangi_job, (str(runs_dir),))
    pilot_async = pool.apply_async(_pilot_job)

    import torch
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    if device.startswith('cpu') and not smoke and not args.allow_cpu:
        raise SystemExit('HARD STOP: the full RD-M3 run needs CUDA (use --allow-cpu to override)')
    device_name = torch.cuda.get_device_name(0) if device.startswith('cuda') else 'cpu'
    log(f'  device {device} ({device_name})')
    from mic_agent.bm_1_11 import vfm_lora as VL
    pristine = VL.load_dinov2_base()
    C = cfgs(smoke)
    clock = GpuClock(M3_GPU_CAP_H)

    # ---------------------------------------------------------------------------------------- Part A ----------
    pa_runs = run_part_a(seeds, C, PA, device, clock, runs_dir, pristine)
    pa_runs['VFM_TEM_zeroshot'] = run_zeroshot(seeds, PA, device, clock, runs_dir, ledger, pristine, smoke)
    fr = frangi_async.get()
    cal_jobs = [('A', arm, seed, rec['train_logits'], None, ri) for arm in ('2D_slice_indep', '3D_L1', '3D_L8_warmup',
                                                                             'VFM_nnPU_L8')
                for seed, rec in pa_runs[arm]['per_seed'].items() for ri in all_rules]
    cal_jobs += [('A', 'sbfsem_frangi_dark', '0', fr['train_resp'], None, ri) for ri in q_rules]
    cal_async = pool.map_async(_cal_job, cal_jobs, chunksize=1)
    fixed_jobs = [(arm, seed, 'fixed_p05', rec['val_logits'], _G['rules'][0]) for arm in pa_runs
                  for seed, rec in pa_runs[arm]['per_seed'].items()]
    fixed_jobs.append(('sbfsem_frangi_dark', '0', 'fixed_p05', fr['val_mask'], None))
    fixed_async = pool.map_async(_eval_job, fixed_jobs, chunksize=1)

    # ---------------------------------------------------------------------------------------- Part B ----------
    pb_runs = run_part_b(seeds, C, PB, device, clock, runs_dir, pristine, perm)
    del pristine
    _empty_cache()
    gpu_h = clock.hours
    log(f'  GPU work done: {gpu_h:.4f} h')

    # ---------------------------------------------------------------------------------------- Part A eval -----
    cal_scores: dict[tuple, dict] = {}
    for part, arm, seed, ri, sc in cal_async.get():
        cal_scores.setdefault((arm, seed), {})[ri] = sc
    cal_sel = {k: select_rule(v, q_rules if k[0] == 'sbfsem_frangi_dark' else all_rules)
               for k, v in cal_scores.items()}
    cal_jobs2 = [(arm, seed, 'train_half_cal', fr['val_resp'] if arm == 'sbfsem_frangi_dark'
                  else pa_runs[arm]['per_seed'][seed]['val_logits'], sel['rule'])
                 for (arm, seed), sel in cal_sel.items()]
    pb_cal_jobs = [('B', arm, '-', rec['natural_logits'], len(S3.SBF_FRAMES) - 1, ri)
                   for arm, rec in pb_runs.items() if rec.get('natural_logits') for ri in all_rules]
    eval_async = pool.map_async(_eval_job, cal_jobs2, chunksize=1)
    pb_cal_async = pool.map_async(_cal_job, pb_cal_jobs, chunksize=1)
    ev: dict[str, dict[str, dict]] = {}
    for arm, seed, mode, m in fixed_async.get() + eval_async.get():
        ev.setdefault(arm, {}).setdefault(mode, {})[seed] = m
    arms_a: dict[str, Any] = {}
    for arm in S3.REQUIRED_PART_A_ARMS:
        e = ev.get(arm, {})
        rec: dict[str, Any] = {'role': ARMS[arm]}
        rec['fixed_p05'] = mode_block(e.get('fixed_p05', {}), {'rule': 'global@0.5 (p >= 0.5)' if arm !=
                                                               'sbfsem_frangi_dark' else 'frozen adaptive Frangi mask'})
        if arm == 'VFM_TEM_zeroshot':
            rec['train_half_cal'] = {'status': 'NOT_APPLICABLE', 'reason': 'eval-only transfer: the committed C2 '
                                     'checkpoints are run on 0031 cols [2391, 4638) only (no SBF-SEM training and no '
                                     'train-half inference)'}
            rec['run'] = {k: v for k, v in pa_runs[arm].items() if k != 'per_seed'}
            rec['run']['per_seed'] = pa_runs[arm]['per_seed']
        else:
            sels = {seed: cal_sel[(arm, seed)] for (a2, seed) in cal_sel if a2 == arm}
            rec['train_half_cal'] = mode_block(e.get('train_half_cal', {}), {'rules_by_seed': sels})
            if arm == 'sbfsem_frangi_dark':
                rec['run'] = {'status': 'COMPLETED', 'deterministic': True, 'files': fr,
                              'calibration_note': 'q_full rules only (Frangi response is not a logit)'}
            else:
                rec['run'] = pa_runs[arm]
        arms_a[arm] = rec

    # ---------------------------------------------------------------------------------------- Part B QC -------
    pb_scores: dict[str, dict] = {}
    for part, arm, seed, ri, sc in pb_cal_async.get():
        pb_scores.setdefault(arm, {})[ri] = sc
    pb_sel = {arm: select_rule(v, all_rules) for arm, v in pb_scores.items()}
    thr = {}
    for arm, sel in pb_sel.items():
        lg6 = _load(pb_runs[arm]['natural_logits'], len(S3.SBF_FRAMES) - 1)
        thr[arm] = rule_threshold(sel['rule'], lg6)
    flagship = 'VFM_nnPU_L8'
    qc_jobs = [(arm, 'logits', pb_runs[arm]['natural_logits'], thr[arm], None) for arm in thr]
    qc_jobs.append(('Registered-Copy', 'brush_copy', None, None, None))
    if flagship in thr:
        qc_jobs.append(('Registered-Copy_pred', 'mask_copy', pb_runs[flagship]['natural_logits'], thr[flagship], None))
    for arm in S3.SHUFFLED_Z_ARMS:
        if arm not in thr:
            continue
        if pb_runs[arm].get('shuffled_logits'):
            qc_jobs.append((f'shufz::{arm}', 'logits', pb_runs[arm]['shuffled_logits'], thr[arm], None))
        else:
            qc_jobs.append((f'shufz::{arm}', 'logits', pb_runs[arm]['natural_logits'], thr[arm], perm))
    qc = dict(pool.map(_qc_job, qc_jobs, chunksize=1))
    pilot = pilot_async.get()
    pool.close()
    pool.join()
    arms_b: dict[str, Any] = {}
    for arm in ('Registered-Copy', 'Registered-Copy_pred', '2D_slice_indep', '3D_L1', '3D_L8_warmup', 'VFM_nnPU_L8'):
        if arm not in qc:
            continue
        rec = {'role': ARMS.get(arm, ARMS['Registered-Copy'] if arm.startswith('Registered') else ''), **qc[arm]}
        if arm in pb_runs:
            rec['run'] = pb_runs[arm]
            rec['decision_rule'] = {**pb_sel[arm], 'source': 'full-0031 in-sample logits (qualitative)'}
            rec['decision_rule'].update(_part_b_aliases(rec['decision_rule']))
        if arm == 'Registered-Copy':
            rec['note'] = 'brush copied through the aligned stack: Z-persistence is 1.0 by construction (reference)'
        if arm == 'Registered-Copy_pred':
            rec['note'] = f'{flagship} 0031 mask copied through the aligned stack (static reference)'
        arms_b[arm] = rec
    shuf = {'seed': S3.SHUFFLE_SEED, 'perm': perm, 'perm_frames': [S3.SBF_FRAMES[i][-4:] for i in perm],
            'definition': 'shuffled[i] = natural[perm[i]]; 0025..0030 deranged, 0031 kept at z = 6; continuity '
                          'measured in the shuffled stack order with the natural-order decision threshold',
            'arms': {}}
    for arm in S3.SHUFFLED_Z_ARMS:
        if f'shufz::{arm}' in qc and arm in qc:
            shuf['arms'][arm] = {'method': pb_runs[arm]['shuffled_method'],
                                 'drop': S3.shuffled_z_drop(qc[arm], qc[f'shufz::{arm}']),
                                 'shuffled': {k: v for k, v in qc[f'shufz::{arm}'].items() if k != 'thickness_3d'}}

    # ---------------------------------------------------------------------------------------- figures ---------
    fig_dir = runs_dir / 'figures'
    masks = {}
    for arm in ('VFM_nnPU_L8', '3D_L8_warmup'):
        masks[arm] = threshold_masks(pb_runs[arm]['natural_logits'], thr[arm])
    fig_man = export_figures(fig_dir, PB, masks, smoke)
    state = {'thresholds_logit': thr, 'natural_logits': {a: r.get('natural_logits') for a, r in pb_runs.items()},
             'perm': perm, 'smoke': smoke}
    write_json(runs_dir / 'run_state.json', state)

    # ---------------------------------------------------------------------------------------- summary ---------
    iso = ledger.report(prohibited_pools(split, rows))
    ledger_written = False
    note = (f'RD-M3 Part A (5 arms + C2 zero-shot) + Part B (4 arms + shuffled-Z) x {len(seeds)} seeds')
    summary = {
        'schema_version': 'bm_1_11_rd_m3_summary/v1', 'spec': 'SPEC-1.11-RD-05',
        'authorization': 'DEC-41b / Addendum #7 (LLM-Wiki/decisions.md)', 'date_jst': DATE_JST,
        'mode': 'smoke' if smoke else 'full', 'command': command_string(argv), 'git_head': git('rev-parse', 'HEAD'),
        'source_sha256': src_sha, 'source_sha256_timing': 'pre_execution (hashed at start of this run)',
        'seeds': list(seeds), 'split_sha256': sp['sha256'], 'protected_paths_status': prot or 'clean',
        'modality_isolation': {**iso, 'part_a_read_bounds': PA['read_bounds']},
        'data': {'frames': list(S3.SBF_FRAMES), 'px_nm': PX, 'shape_hw': list(S3.SHAPE_HW),
                 'alignment': {'source': ALIGN_JSON, 'anchor_frame': align['anchor'],
                               'output_grid': f'{S3.SBF_LABELLED} native pixel grid (anchor alignment + one global '
                                              'translation; 0031 and its labels never resampled)',
                               'verified_against': 'sbfsem_band.load_shifts', 'shifts_px': align['shifts'],
                               'interpolation': 'ndi.shift order=1 mode=nearest (Part A: inside each half only)',
                               'part_a_shifts_mode': args.part_a_shifts,
                               'part_a_shifts_px': PA['part_a_shifts']['shifts_px'], **al_fields},
                 'raw_tiff_polarity_check': raw_pol,
                 'z_pitch_candidates_nm': list(S3.Z_PITCHES_NM), 'polarity': PA['polarity'],
                 'target_contract_0031_full': D_counts(PA, PB),
                 'normalisation': {'rule': 'clip((img - median) / max(1.4826 MAD, 1e-6), -6, 6) per slice '
                                           '(sbfsem_3d.normalize; vfm_lora divides by 6 internally)',
                                   'part_a_stats_source': 'each slice\'s cols [0, 2247) only, before alignment',
                                   'part_b_stats_source': 'each full slice',
                                   'part_a_stats': PA['stats'], 'part_b_stats': PB['stats']}},
        'loss': {**LOSS, 'partition': 'pu_loss.partition_dec41a_masks: P = core, U = 255 & ~brush, brush rim ignored, '
                                      'N empty (zero bg = 0 on SBF-SEM)', 'calibration': CAL},
        'train_config': {'2D': C['2D'], '3D': C['3D'], 'VFM': C['VFM']},
        'part_a': {'label': S3.PART_A_LABEL, 'slice': S3.SBF_LABELLED, 'train_cols': list(S3.TRAIN_COLS),
                   'val_cols': list(S3.VAL_COLS), 'guard_cols': list(S3.GUARD_COLS), 'guard_band_nm': S3.GUARD_BAND_NM,
                   'guard_min_nm': S3.GUARD_MIN_NM, 'read_bounds': PA['read_bounds'],
                   'train_half_target_counts': PA['counts_tr'],
                   'scope': 'spatial dev-validation of one slice of one specimen; no independent generalisation claim',
                   'two_sided_guard_rule': S3.GUARD_RULE_TEXT, 'arms': arms_a,
                   'selected_part_a_arm': {'train_half_cal': best_arm(arms_a, 'train_half_cal'),
                                           'fixed_p05': best_arm(arms_a, 'fixed_p05')},
                   'contrast_null_disclosure': S3.CONTRAST_NULL_DISCLOSURE,
                   'calibration_disclosure': build_calibration_disclosure(arms_a),
                   'val_geometry': {'n_pos_windows': geom.n_pos_windows, 'n_null_windows': geom.n_null_windows}},
        'part_b': {'label': S3.PART_B_LABEL, 'slices': [f[-4:] for f in S3.SBF_FRAMES], 'box_native_rc': PB['box'],
                   'volume_shape': list(vol_full_shape),
                   'scope': 'qualitative propagation QC on unlabelled 0025..0030; no labels exist there',
                   'arms': arms_b, 'B5_SAM2': dict(S3.B5_SAM2_RECORD), 'shuffled_z': shuf,
                   'pilot_image_z_persistence': pilot, 'dec39_disclosure': S3.DEC39_DISCLOSURE,
                   'z_persistence_rule': 'sites = skeleton of the 0031 mask; run = consecutive aligned slices '
                                         '0030, 0029, ... with mask within 50 nm; shifted nulls +-450/600/750 nm along '
                                         'the in-plane normal, > 210 nm from the 0031 mask'},
        'figures': {'dir': rel(fig_dir), 'manifest': rel(fig_dir / 'manifest.json'),
                    'files': {k: v['sha256'] for k, v in fig_man['files'].items()}, 'metadata_stripped': True},
        'gpu': {'device': device_name, 'rd_m3_gpu_hours_this_run': round(gpu_h, 4), 'cap_gpu_hours': M3_GPU_CAP_H,
                'parts_s': {k: round(v, 1) for k, v in sorted(clock.parts.items())}, 'ledger_written': False,
                'ledger_key': LEDGER_KEY},
        'licensing': {'vfm': 'facebook/dinov2-base @ f9e44c814b77203eaa57a6bdbbd535f21ede1415 (Apache-2.0), local '
                             'cache only (HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1, USE_HUB_KERNELS=0)',
                      'other': 'NativeResUNet2D, MiniResUNet3D, LoRA, pu_loss: original MIT code',
                      'forbidden_dependencies_absent': forbidden_modules_absent(),
                      'B5_SAM2': 'SKIPPED_OPTIONAL (sam2 not imported)'},
        'wall_s': None,
    }
    if not smoke:
        led = write_ledger(clock, device_name, note)
        ledger_written = True
        summary['gpu'].update({'ledger_written': True, 'cumulative_total_gpu_hours': led['total_gpu_hours'],
                               'rd_m3_cumulative_gpu_hours': led['milestones'][LEDGER_KEY]['gpu_hours']})
    ledger_sha_after = sha_file(REPO / LEDGER)
    summary['gpu']['ledger_unchanged'] = ledger_sha_after == ledger_sha_before
    if smoke and not summary['gpu']['ledger_unchanged']:
        raise SystemExit('HARD STOP: the smoke run changed gpu_budget_ledger.json')
    summary['wall_s'] = round(time.time() - t_start, 1)
    summary = S3.json_safe(summary)
    summary['contract_check'] = S3.validate_summary_m3(summary)
    write_json(out_dir / 'summary_m3.json', summary)
    (out_dir / 'NOTES.md').write_text(render_notes(summary), encoding='utf-8')
    log(f'wrote {rel(out_dir / "summary_m3.json")} (ledger written: {ledger_written}); wall {summary["wall_s"]} s')
    return 0


def D_counts(PA: dict, PB: dict) -> dict:
    t = PB['tgt']
    return {'values': sorted(int(v) for v in np.unique(t)), 'n_fg': int((t == 1).sum()), 'n_bg0': int((t == 0).sum()),
            'n_ignore': int((t == 255).sum()), 'n_brush': int(PB['brush'].sum()),
            'scope': 'Part B region (full 0031 frame in the full run)', 'rule': 'targets.build_trinary_target '
            'eroded_rim_255 with the empty audited lumen mask; validate_trinary_target_contract(confirmed_bg_mask=None)'}


def export_only(runs_dir: Path, PB: dict) -> int:
    st = json.loads((runs_dir / 'run_state.json').read_text(encoding='utf-8'))
    masks = {arm: threshold_masks(st['natural_logits'][arm], st['thresholds_logit'][arm])
             for arm in ('VFM_nnPU_L8', '3D_L8_warmup')}
    man = export_figures(runs_dir / 'figures', PB, masks, bool(st.get('smoke')))
    log(f'exported {len(man["files"])} figures to {rel(runs_dir / "figures")}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
