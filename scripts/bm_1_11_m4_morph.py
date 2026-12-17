#!/usr/bin/env python3
# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""RD-M4 for Challenge 1.11: decoupled apparent 2D width morphometry + one-shot H1-2b (SPEC-1.11-RD-06, DEC-41c.1).

Authorisation: ``LLM-Wiki/decisions.md`` DEC-41c (pre-RD-M4 freeze, dated addendum to DEC-41 / DEC-41b) and its dated
amendment DEC-41c.1 (exact ``ptp`` shift statistic paired to the 90 nm reference width, explicit UNRESOLVED
(INCONCLUSIVE) rule, C2 model locked before reserved access, mandatory manipulation check and per-width M_dual
retention / abstention logs, human blind lock scoped to the human review packet only). Every
threshold is the frozen RD-M0 / DEC-41c value (``m0_frozen_thresholds.json``; ``correspondence_audit`` constants) and
is never tuned here (B-2 / B-3). Claim ceiling (DEC-39, unconditional): brush-invariant apparent 2D width; never
physical thickness accuracy without independent width ground truth.

* ``--freeze-only`` (0 GPU-h, zero reserved frames): verifies the split / RD-M0 thresholds / the 12 committed RD-M2b
  ``C2_dinov2b_lora_nnPU`` checkpoints (restricted ``torch.load(..., weights_only=True)`` + exact schema) and writes
  ``h1_2b_freeze_manifest_dec41c1.json`` + ``.sha256``. The GPU ledger is never touched.
* **Part 1 -- dev CV (0 GPU-h)**: saved float32 C2 OOF logits of the 8 CV frames at each ``(fold, seed)``'s committed
  ``fold_cal`` global cutoff (``fixed_p05`` = logit 0 as the diagnostic bridge layer / continuity sensitivity):
  7-class site taxonomy, tier stratification, stroke concordance, shifted-null abstention, 6-class gaps +
  ``[C_lo, C_hi]``, synthetic known-gap recall, raw-brush and constant-median comparators (B-5). ``Os80_IIb_05``
  (15.61 nm/px) is an ``X_tier`` sanity check only.
* **Part 2 -- one-shot H1-2b (full run only)**: A. the frozen 12-checkpoint C2 ensemble (mean float32 logit, frozen
  cutoff ``4.32604325``; sensitivity ``4.59512`` / ``0.0``) on the 8 sealed reserved frames; B. five fresh ``F0``
  seed-42 retrains under synthetic brushes ``w in (44, 65, 90, 120, 144) nm``, each calibrated on its own 6 training
  frames (``global@p`` only, zero ``q_full``), inferred once on the reserved frames, audited with
  ``audit_brush_correspondence`` and scored UNROUNDED (``evaluate_h1_2b_unrounded``, ``k_min = 8``).
* **Part 3**: metadata-stripped PNGs (3 spatial overlays + the 5 judge-facing Figure 2b panels ``fig2b_a`` ..
  ``fig2b_e``, rendered from the finished summary dict by the shared ``export_figures``), ``validate_summary_m4``,
  GPU ledger (``RD-M4``, full run only), NOTES.md.
* ``--export-figures-only`` (0 GPU-h): re-renders every figure from an existing ``summary_m4.json`` + the saved morph
  JSONs / logits; never writes ``summary_m4.json`` or the GPU ledger (``--smoke``: reviewed dev frames only; full:
  reserved frames only after the freeze manifest verifies).

Isolation: every frame-derived file goes through ``M4ReadLedger`` (manifest ``image_sha256`` verified before decoding;
``bg_confirmation_manifest.json`` SHA-256 re-verified on every decode). Permitted: the 9 reviewed TEM frames, plus the
8 reserved frames ONLY in a non-smoke run whose freeze manifest is on disk and verified. Never: the RD-M2 unlabelled
pool, the fold-locked unlabelled frames or any SBF-SEM frame.

Workers: the CPU ``fork`` pool is created before any CUDA initialisation and before the dinov2 / transformers load
(``torch`` itself is already imported, CUDA-free, by ``sbfsem_3d`` / ``vfm_lora``; the device check is NVML-based), so
dev morphometry runs in parallel with the GPU work and the same workers serve the reserved phase.

Usage::

    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=0 ~/.venvs/mic_toolcards/bin/python \\
        scripts/bm_1_11_m4_morph.py --freeze-only
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=0 ~/.venvs/mic_toolcards/bin/python \\
        scripts/bm_1_11_m4_morph.py --smoke --workers 8      # dev 17 / 39 + 2-update F0_w (44, 144); runs/ only
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
        ~/.venvs/mic_toolcards/bin/python scripts/bm_1_11_m4_morph.py --workers 32   # full one-shot run
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=0 ~/.venvs/mic_toolcards/bin/python \\
        scripts/bm_1_11_m4_morph.py [--smoke] --export-figures-only   # re-render figures, 0 GPU-h
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import multiprocessing as mp
import os
import statistics
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO / 'src') not in sys.path:
    sys.path.insert(0, str(REPO / 'src'))
os.environ['USE_HUB_KERNELS'] = '0'      # pure PyTorch ops only (no Hub compute kernels, L-2)
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('PYTORCH_NVML_BASED_CUDA_CHECK', '1')   # torch.cuda.is_available() without a CUDA context

from mic_agent.bm_1_11 import DATA_REL, load_script_module, splits, targets  # noqa: E402
from mic_agent.bm_1_11 import correspondence_audit as CA  # noqa: E402
from mic_agent.bm_1_11 import eval_metrics as EM  # noqa: E402
from mic_agent.bm_1_11 import features_l1 as FL  # noqa: E402
from mic_agent.bm_1_11 import pu_loss as PU  # noqa: E402
from mic_agent.bm_1_11 import sbfsem_3d as S3  # noqa: E402
from mic_agent.bm_1_11 import vfm_lora as VL  # noqa: E402
from mic_agent.pilot_1_11 import strokes as ST  # noqa: E402

M1 = load_script_module('bm_1_11_m1_train', REPO)
M2B = load_script_module('bm_1_11_m2b_dec41a', REPO)
M3 = load_script_module('bm_1_11_m3_sbfsem', REPO)
NB = load_script_module('mic_1_11_nonai_benchmark', REPO)

# ------------------------------------------------------------------------------------------------ paths / budget --
DATE_JST = '2026-12-16'
OUT_DIR = 'bench/results/2026-12-16-1-11-rd-m4-morph'
RUNS_DIR = 'runs/1_11_rd/m4'
# F-04: canonical one-shot lock, written immediately BEFORE the first reserved frame is opened (an interrupted run
# therefore still consumes the reserved pool); checked together with the canonical summary irrespective of --out.
CONSUMED_MARKER = f'{RUNS_DIR}/.h1_2b_reserved_consumed.json'
SMOKE_RUNS = 'runs/1_11_rd/m4_smoke'
LEDGER = 'runs/1_11_rd/gpu_budget_ledger.json'
LEDGER_KEY = 'RD-M4'
M4_GPU_CAP_H = 5.0
TOTAL_GPU_CAP_H = 24.0
M0 = 'bench/results/2026-12-15-1-11-rd-m0'
SPLIT_JSON = f'{M0}/split_1_11_v1.json'
SPLIT_SHA = f'{M0}/split_1_11_v1.sha256'
BG_MANIFEST = f'{M0}/bg_confirmation_manifest.json'
M0_THRESHOLDS = f'{M0}/m0_frozen_thresholds.json'
M2B_RUNS = 'runs/1_11_rd/m2b'
C2_ARM = 'C2_dinov2b_lora_nnPU'
C2_CKPT_DIR = f'{M2B_RUNS}/ckpt/{C2_ARM}'
C2_OOF_DIR = f'{M2B_RUNS}/oof/{C2_ARM}'
C2_EVAL_JSON = f'{M2B_RUNS}/eval/{C2_ARM}.json'
# DEC-41c.1 freeze (supersedes the never-used DEC-41c manifest ``h1_2b_freeze_manifest.json``, written at zero reserved
# access and left on disk untouched as provenance; a new file name keeps the DEC-41c freeze immutable).
FREEZE_JSON = 'h1_2b_freeze_manifest_dec41c1.json'
FREEZE_SHA = 'h1_2b_freeze_manifest_dec41c1.sha256'
PROTECTED_PATHS = (M0, 'bench/results/2026-12-15-1-11-rd-m1', 'bench/results/2026-12-15-1-11-rd-m2',
                   'bench/results/2026-12-16-1-11-rd-m2b-dec41a', 'bench/results/2026-12-16-1-11-rd-m3-sbfsem',
                   'scripts/mic_*.py', 'src/mic_agent/pilot_1_11/')
FORBIDDEN_MODULES = ('timm', 'peft', 'ultralytics', 'bm3d', 'sam2')

# ---------------------------------------------------------------------------------- DEC-41c frozen operating points --
FROZEN_ENSEMBLE_LOGIT_THR = 4.32604325     # mean of the 12 C2 fold_cal global cutoffs (p ~ 0.98695)
MEDIAN_ENSEMBLE_LOGIT_THR = 4.59512        # median of the 12 cutoffs (global@0.99), sensitivity
FIXED_P05_LOGIT_THR = 0.0                  # fixed_p05, [C_lo, C_hi] continuity sensitivity bracket
# ------------------------------------------------------------------------------------- DEC-41c.1 (Addendum #11) --
DECISION = 'DEC-41c.1'
DECISIONS = ('DEC-41c', 'DEC-41c.1')
MODEL_LOCKED_BEFORE_RESERVED = 'C2_dinov2b_lora_nnPU (12-ckpt ensemble @ 4.32604325)'
HUMAN_BLIND_LOCK_SCOPE = ('AWAITING_HUMAN_LOCK governs only the renewed human blind review packet (human gate); the '
                          'automated one-shot H1-2b on the 8 reserved frames proceeds under DEC-41 + Option A once '
                          'DEC-41c.1 and this freeze manifest are committed')
SEEDS = (42, 137, 2026)
FOLDS = ('F0', 'F1', 'F2', 'F3')
DET05 = 'Os80_IIb_05'
RESERVED_EXPECTED = ('Os80_IIb_03', 'Os80_IIb_04', 'Os80_IIb_09', 'Os80_IIb_25', 'Os80_IIb_27', 'Os80_IIb_30',
                     'Os80_IIb_34', 'Os80_IIb_36')
H1_2B_TRAIN_FOLD = 'F0'
H1_2B_SEED = 42
H1_2B_TRAIN_FRAMES = ('Os80_IIb_11', 'Os80_IIb_26', 'Os80_IIb_28', 'Os80_IIb_38', 'Os80_IIb_44', 'Os80_IIb_46')
H1_2B_PI_U = 0.025
H1_2B_BASE_WIDTH = 90
BRUSH_RNG_ROOT = 111
BRUSH_JITTER_FRACTION = 0.10
BRUSH_JITTER_CORR_NM = 150.0
KNOWN_GAP = {'gap_nm': 75.0, 'n_gaps': 10, 'seed': 41}
SMOKE = {'dev_frames': ('Os80_IIb_17', 'Os80_IIb_39'), 'seeds': (42,), 'folds': ('F0',), 'widths': (44, 144),
         'updates': 2, 'ensemble_ckpts': ('F0_s42.pt',)}
EST_WIDTH_S = 900.0                        # initial per-width GPU estimate; replaced by the running max
DATASET_ATTRIBUTION = 'Os80_IIb (CC-BY-4.0, Charite & HU Berlin, NOMAD NE1mfyAZTMGXYMzBg_bhCQ)'
SITE_COLORS = {'X_tier': (150, 150, 150), 'X_fov': (90, 90, 255), 'X_collagen': (255, 170, 0),
               'M_grazing': (255, 50, 50), 'M_low_contrast_or_unmeasurable': (255, 255, 255),
               'M_single': (0, 230, 255), 'M_dual': (0, 230, 0)}
GAP_COLORS = {'G_fov': (90, 90, 255), 'G_artifact': (150, 150, 150), 'G_grazing': (255, 50, 50),
              'G_fade': (255, 170, 0), 'G_candidate': (0, 230, 0), 'G_unresolved_other': (255, 255, 255)}
PRED_COLOR = (255, 0, 200)

_G: dict[str, Any] = {}


# ================================================================================================ utilities ==
def log(*a) -> None:
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def rel(p: Path) -> str:
    return splits.rel(Path(p), REPO)


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(p: Path) -> str | None:
    return sha_bytes(Path(p).read_bytes()) if Path(p).is_file() else None


def json_bytes(obj) -> bytes:
    return splits.canonical_json_bytes(S3.json_safe(obj))


def write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json_bytes(obj))


def command_string(argv) -> str:
    exe = Path(sys.executable)
    interp = f'~/.venvs/{exe.parents[1].name}/bin/python' if '.venvs' in exe.parts else 'python'
    return ' '.join(['HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=0', interp, 'scripts/bm_1_11_m4_morph.py',
                     *argv])


def forbidden_modules_absent() -> dict:
    return {m: m not in sys.modules for m in FORBIDDEN_MODULES}


def protected_status() -> str | None:
    return M1.git('status', '--porcelain', '--', *PROTECTED_PATHS)


def logit_of_rule(rule: Mapping[str, Any]) -> float:
    if rule.get('kind') != 'global':
        raise SystemExit(f'HARD STOP (DEC-41c): non-global rule {rule!r} (q_full is forbidden)')
    return PU.rule_logit_threshold(rule, None)


def fold_train_ids(split: Mapping[str, Any], fold: str) -> list[str]:
    folds = split['tem_cv_folds']
    return sorted(f for k, v in folds.items() if k != fold for f in v['val'])


def cv_frames(split: Mapping[str, Any]) -> list[str]:
    folds = split['tem_cv_folds']
    return [f for k in sorted(folds) for f in folds[k]['val']]


def fold_of(split: Mapping[str, Any]) -> dict[str, str]:
    return {f: k for k, v in split['tem_cv_folds'].items() for f in v['val']}


def global_rules() -> list[dict[str, Any]]:
    """``global@p`` candidates only, in the frozen ``candidate_rules`` order (``global@0.5`` first); zero ``q_full``."""
    rules = [dict(r) for r in PU.candidate_rules() if r['kind'] == 'global']
    if len(rules) != len(PU.CAL_GLOBAL_P) or any(r['kind'] != 'global' for r in rules):
        raise SystemExit('HARD STOP: global@p rule set differs from pu_loss.CAL_GLOBAL_P')
    return rules


# ================================================================================================ read ledger ==
class M4ReadLedger:
    """Audited frame access for RD-M4.

    Permitted: the reviewed TEM frames (split CV val + detection-only 05; equal to ``splits.REVIEWED_TEM``) and, ONLY
    when ``reserved_unlocked`` (a verified freeze manifest on disk) and not ``smoke``, the 8 reserved prospective
    frames. Never: ``rd_m2_unlabelled_pool``, ``fold_locked_unlabelled`` or SBF-SEM frames. Every decode verifies the
    payload SHA-256 (mandatory manifest ``image_sha256`` for grey images) and re-verifies the pinned SHA-256 of
    ``bg_confirmation_manifest.json``."""

    def __init__(self, split: Mapping[str, Any], rows: Mapping[str, dict], *, reserved_unlocked: bool, smoke: bool):
        reviewed = sorted({f for v in split['tem_cv_folds'].values() for f in v['val']}
                          | set(split['detection_only_reviewed_tem']))
        if reviewed != sorted(splits.REVIEWED_TEM):
            raise SystemExit(f'HARD STOP: split reviewed frames {reviewed} != splits.REVIEWED_TEM')
        self.reviewed = set(reviewed)
        self.reserved = set(split['reserved_prospective_pool']['frames'])
        if tuple(sorted(self.reserved)) != RESERVED_EXPECTED:
            raise SystemExit(f'HARD STOP: reserved pool {sorted(self.reserved)} != DEC-41c {RESERVED_EXPECTED}')
        self.pools = {'rd_m2_unlabelled': set(split['rd_m2_unlabelled_pool']['frames']),
                      'fold_locked_unlabelled': set(split['fold_locked_unlabelled']),
                      'sbfsem': {f for f, r in rows.items() if r['modality'] != 'TEM'}}
        for name, pool in {**self.pools, 'reserved': self.reserved}.items():
            if pool & self.reviewed:
                raise SystemExit(f'HARD STOP: reviewed frames overlap the {name} pool: {sorted(pool & self.reviewed)}')
        for name, pool in self.pools.items():
            if pool & self.reserved:
                raise SystemExit(f'HARD STOP: reserved frames overlap the {name} pool')
        self.smoke = bool(smoke)
        self.reserved_unlocked = bool(reserved_unlocked) and not self.smoke
        self.permitted = set(self.reviewed) | (self.reserved if self.reserved_unlocked else set())
        self.bg_path = REPO / BG_MANIFEST
        self.bg_sha256 = sha_file(self.bg_path)
        self.opened: dict[str, list[str]] = {}
        self.verified: set[str] = set()
        self.n_bg_manifest_checks = 0

    def read_png(self, fid: str, path: Path, expected_sha256: str | None = None, *, kind: str = 'image') -> np.ndarray:
        from PIL import Image
        import io
        for name, pool in self.pools.items():
            if fid in pool:
                raise PermissionError(f'RD-M4 isolation: refusing to read {fid} ({name} pool)')
        if fid not in self.permitted:
            raise PermissionError(f'RD-M4 isolation: refusing to read non-permitted frame {fid}'
                                  + (' (reserved pool locked: smoke or no verified freeze manifest)'
                                     if fid in self.reserved else ''))
        if kind == 'image' and expected_sha256 is None:
            raise PermissionError(f'{fid}: grey image decode needs the manifest image_sha256')
        got_bg = sha_file(self.bg_path)
        self.n_bg_manifest_checks += 1
        if got_bg != self.bg_sha256:
            raise SystemExit(f'HARD STOP: bg_confirmation_manifest.json sha256 changed during the run ({got_bg})')
        self.opened.setdefault(fid, []).append(rel(path))
        data = Path(path).read_bytes()
        if expected_sha256 is not None:
            got = sha_bytes(data)
            if got != expected_sha256:
                raise SystemExit(f'HARD STOP: {fid} payload sha256 {got} != manifest {expected_sha256}')
            self.verified.add(fid)
        with Image.open(io.BytesIO(data)) as im:
            return np.asarray(im)

    def report(self) -> dict[str, Any]:
        opened = set(self.opened)
        rep = {'frames_read': sorted(opened), 'frames_payload_sha256_verified': sorted(self.verified),
               'reviewed_frames_read': sorted(opened & self.reviewed),
               'reserved_frames_read': sorted(opened & self.reserved),
               'rd_m2_unlabelled_frames_read': sorted(opened & self.pools['rd_m2_unlabelled']),
               'fold_locked_unlabelled_frames_read': sorted(opened & self.pools['fold_locked_unlabelled']),
               'sbfsem_frames_read': sorted(opened & self.pools['sbfsem']),
               'unpermitted_frames_read': sorted(opened - self.permitted),
               'reserved_unlocked': self.reserved_unlocked, 'smoke': self.smoke,
               'bg_confirmation_manifest_sha256': self.bg_sha256,
               'bg_confirmation_manifest_checks': self.n_bg_manifest_checks,
               'frame_read_ledger': {f: sorted(set(p)) for f, p in sorted(self.opened.items())},
               'audit': 'observed M4ReadLedger: reviewed TEM frames (+ the 8 reserved frames only in a non-smoke run '
                        'with a verified h1_2b_freeze_manifest); never rd_m2_unlabelled / fold_locked / SBF-SEM; '
                        'manifest image_sha256 verified before every grey decode and the bg_confirmation_manifest.json '
                        'sha256 re-verified on every decode'}
        bad = {k: rep[k] for k in ('rd_m2_unlabelled_frames_read', 'fold_locked_unlabelled_frames_read',
                                   'sbfsem_frames_read', 'unpermitted_frames_read') if rep[k]}
        if self.smoke and rep['reserved_frames_read']:
            bad['reserved_frames_read'] = rep['reserved_frames_read']
        if bad:
            raise SystemExit(f'HARD STOP: RD-M4 isolation violated: {bad}')
        return rep


# ================================================================================================ frames ==
def load_dev_frames(ledger: M4ReadLedger, rows: Mapping[str, dict], bg_manifest: dict, fids) -> dict[str, dict]:
    """Reviewed TEM frames (grey + brush + audited lumen) with the RD-M1 bg=0 integrity checks."""
    bg_by = {f['frame_id']: f for f in bg_manifest['frames']}
    gray = REPO / DATA_REL / 'preprocessed' / 'images_gray'
    strokes = REPO / DATA_REL / 'annotations' / 'masks_trinary'
    masks = REPO / 'runs' / '1_11_rd' / 'm0' / 'bg_masks'
    frames = {}
    for fid in sorted(fids):
        r = rows[fid]
        if r['label_status'] != 'reviewed' or r['modality'] != 'TEM':
            raise SystemExit(f'{fid}: not a reviewed TEM frame')
        px = float(r['pixel_size_nm'])
        img = ledger.read_png(fid, gray / f'{fid}.png', r['image_sha256']).astype(np.float32)
        raw = ledger.read_png(fid, strokes / f'{fid}_mask.png', kind='annotation')
        if not set(np.unique(raw).tolist()) <= {0, 1, 255}:
            raise SystemExit(f'{fid}: stroke mask not trinary')
        brush = raw == 1
        lumen = ledger.read_png(fid, masks / f'{fid}_lumen.png', kind='bg_mask') > 0
        rec = bg_by[fid]
        if targets.mask_sha256(lumen) != rec['confirmed_lumen_mask_sha256']:
            raise SystemExit(f'{fid}: lumen mask sha256 differs from bg_confirmation_manifest.json')
        eroded = targets.build_trinary_target(brush, px, lumen, mode='eroded_rim_255')
        if targets.mask_sha256(eroded == 0) != rec['mask_sha256']:
            raise SystemExit(f'{fid}: rebuilt bg=0 mask sha256 differs from bg_confirmation_manifest.json')
        frames[fid] = {'px': px, 'img': img, 'brush': brush, 'lumen': lumen, 'norm_stats': FL.mad_stats(img),
                       'image_sha256': r['image_sha256'], 'shape': tuple(img.shape)}
        log(f'  dev frame {fid} px={px} brush={int(brush.sum())} core={int((eroded == 1).sum())}')
    return frames


def load_reserved_frames(ledger: M4ReadLedger, rows: Mapping[str, dict], fids) -> dict[str, dict]:
    """The 8 sealed reserved frames: grey image only (manifest sha256 verified before decoding); no labels exist."""
    gray = REPO / DATA_REL / 'preprocessed' / 'images_gray'
    frames = {}
    for fid in sorted(fids):
        r = rows[fid]
        if r['modality'] != 'TEM' or r['label_status'] == 'reviewed':
            raise SystemExit(f'{fid}: reserved frames must be unlabelled TEM')
        px = float(r['pixel_size_nm'])
        img = ledger.read_png(fid, gray / f'{fid}.png', r['image_sha256']).astype(np.float32)
        frames[fid] = {'px': px, 'img': img, 'norm_stats': FL.mad_stats(img), 'image_sha256': r['image_sha256'],
                       'shape': tuple(img.shape)}
        log(f'  reserved frame {fid} px={px}')
    return frames


def vfm_input(f: Mapping[str, Any]) -> np.ndarray:
    """MAD-normalised grey ``(1, H, W)`` with whole-frame statistics (identical to RD-M2b ``feats_gray``)."""
    return FL.mad_normalize(f['img'], stats=f['norm_stats'])[None]


# ================================================================================ frozen parameters & C2 inputs ==
def dec41c_frozen_params() -> dict[str, Any]:
    return {
        'decision': DECISION, 'decisions': list(DECISIONS), 'spec': 'SPEC-1.11-RD-06',
        'shift_statistic': CA.H1_2B_SHIFT_STATISTIC,
        'shift_statistic_logged_beside': 'max_abs_shift_vs_base_nm = max_w |median(w) - median(90)| (<= ptp; '
                                         'descriptive, never the decision statistic)',
        'inconclusive_rule': CA.H1_2B_INCONCLUSIVE_RULE,
        'model_locked_before_reserved': MODEL_LOCKED_BEFORE_RESERVED,
        'human_blind_lock_scope': HUMAN_BLIND_LOCK_SCOPE,
        'manipulation_check': 'F0 training-target pixel sets (syn_brush, core_P, excluded_rim, unlabelled_U, lumen_N) '
                              'vs base / extreme width on native + training grids, plus reserved pred_fg_frac and '
                              'binary-mask disagreement / IoU vs base (descriptive only)',
        'frozen_ensemble_logit_thr': FROZEN_ENSEMBLE_LOGIT_THR,
        'frozen_ensemble_p': round(1.0 / (1.0 + math.exp(-FROZEN_ENSEMBLE_LOGIT_THR)), 6),
        'median_ensemble_logit_thr': MEDIAN_ENSEMBLE_LOGIT_THR, 'fixed_p05_logit_thr': FIXED_P05_LOGIT_THR,
        'ensemble': 'mean float32 logit of the 12 committed C2_dinov2b_lora_nnPU checkpoints (F0..F3 x 42/137/2026)',
        'reserved_frames': list(RESERVED_EXPECTED),
        'dev_cv_rule': "each (fold, seed)'s committed fold_cal global cutoff (12/12 global@0.97..0.99, 0/12 q_full); "
                       'fixed_p05 (logit >= 0) diagnostic bridge layer / continuity sensitivity',
        'H1_2B_WIDTHS_NM': list(CA.H1_2B_WIDTHS_NM), 'k_min': CA.H1_2B_K_MIN, 'max_shift_nm': CA.H1_2B_MAX_SHIFT_NM,
        'match_nm': CA.H1_2B_MATCH_NM, 'min_common_m_dual_sites': CA.MIN_SITES_FOR_AGG, 'comparison': 'unrounded',
        'base_width_nm': H1_2B_BASE_WIDTH, 'train_fold': H1_2B_TRAIN_FOLD, 'train_seed': H1_2B_SEED,
        'train_frames': list(H1_2B_TRAIN_FRAMES), 'pi_u': H1_2B_PI_U,
        'brush': {'rasteriser': 'pilot_1_11.strokes.rasterise_brush on trace_mask(reviewed brush) chains',
                  'jitter_fraction': BRUSH_JITTER_FRACTION, 'jitter_corr_nm': BRUSH_JITTER_CORR_NM,
                  'rng': f'np.random.default_rng([{BRUSH_RNG_ROOT}, _pilot_frame_key(fid), w])',
                  'target': 'targets.build_trinary_target(..., mode=eroded_rim_255) with the audited lumen; core_px > 0'},
        'vfm_train': M2B.VFM_TRAIN, 'loss': {**M2B.LOSS, 'pi_u': H1_2B_PI_U},
        'sampler_rng': f'np.random.default_rng([{H1_2B_SEED}, 0, 41]) (identical patch stream at every width)',
        'global_p_only': True, 'calibration_rules': [r['name'] for r in global_rules()], 'q_full_rules': 0,
        'calibration': {'frames': 'the model\'s own 6 F0 training frames vs its own synthetic brush',
                        'min_fg': PU.CAL_MIN_FG, 'max_fg': PU.CAL_MAX_FG, 'target_fg_tiebreak': PU.CAL_TIEBREAK_FG,
                        'metric': 'centerline_f1_50nm'},
        'site_taxonomy_7class': {'order': list(CA.SITE_CLASSES), 'w_sharp_rule': 'max(2.0 * pixel_size_nm, 10.0)',
                                 'z_min_mad': CA.Z_MIN_MAD, 'c_min_coherency': CA.C_MIN_COHERENCY,
                                 'x_fov_edge_nm': CA.X_FOV_EDGE_NM, 'x_tier_min_nm_per_px': CA.X_TIER_MIN_NM_PER_PX,
                                 'min_sites_for_agg': CA.MIN_SITES_FOR_AGG,
                                 'profile': {'width_nm': CA.PROFILE_WIDTH_NM, 'half_nm': CA.PROFILE_HALF_NM,
                                             'step_nm': CA.PROFILE_STEP_NM, 'arc_step_nm': CA.ARC_STEP_NM}},
        'gap_taxonomy_6class': {'order': list(CA.GAP_CLASSES), 'min_gap_nm_primary': CA.MIN_GAP_NM_PRIMARY,
                                'min_gap_nm_secondary': CA.MIN_GAP_NM_SECONDARY, 'L_fade_nm': CA.L_FADE_NM,
                                'max_gap_pair_nm': CA.MAX_GAP_PAIR_NM, 'length_keys': list(CA.GAP_LENGTH_KEYS),
                                'class_to_length': dict(CA.GAP_CLASS_TO_LENGTH)},
        'known_gap_recall': {**KNOWN_GAP, 'target': CA.GAP_RECALL_TARGET},
        'false_bridge_max': CA.FALSE_BRIDGE_MAX, 'null_shifts_nm': list(CA.NULL_SHIFTS_NM),
        'null_min_clear_nm': CA.NULL_MIN_CLEAR_NM, 'claim_ceiling': CA.DEC39_CLAIM_CEILING,
        'human_blind_lock_status': CA.AWAITING_HUMAN_LOCK,
        'model_selection': 'ALL MODEL SELECTION FROZEN AT END OF RD-M4; RD-M5 dropped from the critical path'}


def check_m0_thresholds() -> dict[str, Any]:
    p = REPO / M0_THRESHOLDS
    fz = json.loads(p.read_text(encoding='utf-8'))
    h = fz['h1_2b']
    want = [(h['widths_nm'], list(CA.H1_2B_WIDTHS_NM)), (h['k_min_frames'], CA.H1_2B_K_MIN),
            (h['max_median_shift_nm'], CA.H1_2B_MAX_SHIFT_NM), (h['match_nm'], CA.H1_2B_MATCH_NM),
            (h['min_common_m_dual_sites_per_frame'], CA.MIN_SITES_FOR_AGG), (h['train_fold'], H1_2B_TRAIN_FOLD),
            (h['jitter_fraction'], BRUSH_JITTER_FRACTION), (h['jitter_corr_nm'], BRUSH_JITTER_CORR_NM),
            (h['comparison'], 'unrounded'), (fz['profile_width_nm'], CA.PROFILE_WIDTH_NM),
            (fz['min_gap_nm_primary'], CA.MIN_GAP_NM_PRIMARY), (fz['min_gap_nm_secondary'], CA.MIN_GAP_NM_SECONDARY),
            (fz['min_sites_for_agg'], CA.MIN_SITES_FOR_AGG)]
    for got, exp in want:
        if got != exp:
            raise SystemExit(f'HARD STOP (B-2): m0_frozen_thresholds.json {got!r} != DEC-41c constant {exp!r}')
    for tier, ws in fz['operational_w_sharp_nm_by_tier'].items():
        if abs(CA.w_sharp_nm(float(tier)) - float(ws)) > 1e-9:
            raise SystemExit(f'HARD STOP: w_sharp for tier {tier} differs from m0_frozen_thresholds.json')
    return {'path': M0_THRESHOLDS, 'sha256': sha_file(p)}


def _npz_member_header(path: Path, key: str) -> tuple[tuple[int, ...], str]:
    """Shape and dtype of one ``.npz`` member from its ``.npy`` header only (no decompression of the payload)."""
    with zipfile.ZipFile(path) as zf:
        with zf.open(f'{key}.npy') as fh:
            ver = np.lib.format.read_magic(fh)
            hdr = np.lib.format.read_array_header_1_0(fh) if ver == (1, 0) else np.lib.format.read_array_header_2_0(fh)
    return tuple(int(d) for d in hdr[0]), str(hdr[2])


def verify_c2_dev_inputs(split: Mapping[str, Any], rows: Mapping[str, dict]) -> dict[str, Any]:
    """Committed C2 eval JSON: exact fold_cal global cutoffs (0 q_full) whose mean / median are the DEC-41c frozen
    reserved thresholds; OOF archives of the 8 CV frames (``logit_s{seed}``) + 05 (``logit_{fold}_s{seed}``) present,
    float32 and native-shaped; checkpoint <-> OOF correspondence by (fold, seed) and training frames."""
    ev_path = REPO / C2_EVAL_JSON
    ev = json.loads(ev_path.read_text(encoding='utf-8'))
    if sorted(int(s) for s in ev['seeds']) != sorted(SEEDS) or float(ev['pi_u']) != H1_2B_PI_U:
        raise SystemExit('HARD STOP: C2 eval JSON seeds / pi_u differ from the committed RD-M2b run')
    cal = ev['calibration']['per_seed']
    cut: dict[tuple[str, int], float] = {}
    rules: dict[str, str] = {}
    for s in SEEDS:
        for k in FOLDS:
            c = cal[str(s)][k]
            t = logit_of_rule(c['rule'])
            if sorted(c['train_frames']) != fold_train_ids(split, k):
                raise SystemExit(f'HARD STOP: C2 {k} s{s} calibration frames differ from the split')
            for fid, v in c['val_logit_thresholds'].items():
                if abs(float(v) - t) > 5e-6:
                    raise SystemExit(f'HARD STOP: C2 {k} s{s} {fid} committed cutoff {v} != logit(rule) {t}')
            cut[(k, s)] = t
            rules[f'{k}_s{s}'] = c['rule']['name']
    vals = list(cut.values())
    mean, med = math.fsum(vals) / len(vals), statistics.median(vals)
    if abs(mean - FROZEN_ENSEMBLE_LOGIT_THR) > 1e-6 or abs(med - MEDIAN_ENSEMBLE_LOGIT_THR) > 1e-5:
        raise SystemExit(f'HARD STOP (DEC-41c): fold_cal mean {mean} / median {med} != frozen '
                         f'{FROZEN_ENSEMBLE_LOGIT_THR} / {MEDIAN_ENSEMBLE_LOGIT_THR}')
    fo = fold_of(split)
    oof: dict[str, Any] = {}
    for fid in cv_frames(split) + [DET05]:
        p = REPO / C2_OOF_DIR / f'{fid}.npz'
        keys = [f'logit_{k}_s{s}' for k in FOLDS for s in SEEDS] if fid == DET05 else [f'logit_s{s}' for s in SEEDS]
        with zipfile.ZipFile(p) as zf:
            have = {n[:-4] for n in zf.namelist()}
        if set(keys) - have:
            raise SystemExit(f'HARD STOP: {rel(p)} lacks {sorted(set(keys) - have)}')
        want_shape = (2048, 2048)
        for key in keys:
            shp, dt = _npz_member_header(p, key)
            if shp != want_shape or dt != '<f4' and dt != 'float32':
                raise SystemExit(f'HARD STOP: {rel(p)}[{key}] {shp} {dt} is not float32 {want_shape}')
        oof[fid] = {'path': rel(p), 'sha256': sha_file(p), 'keys': keys,
                    'fold': fo.get(fid, 'all (detection-only, every fold model)')}
    ck_dir = REPO / C2_CKPT_DIR
    corr = {}
    for k in FOLDS:
        for s in SEEDS:
            ck = ck_dir / f'{k}_s{s}.pt'
            if not ck.is_file():
                raise SystemExit(f'HARD STOP: missing C2 checkpoint {rel(ck)}')
            corr[f'{k}_s{s}'] = {'checkpoint': rel(ck), 'oof_val_frames': list(split['tem_cv_folds'][k]['val']),
                                 'oof_det05_key': f'logit_{k}_s{s}', 'train_frames': fold_train_ids(split, k)}
    fc = ev['fold_cal']['cohort_tem8']
    fx = ev['fixed_p05']['cohort_tem8']
    gap_ins = {'source': f'{C2_EVAL_JSON} fold_cal cohort_tem8 (RD-M2b real-tissue gap insertion, shared plans)',
               'false_bridge_rate': float(fc['false_bridge_rate']),
               'false_bridge_rate_all_inserted': float(fc['false_bridge_rate_all_inserted']),
               'gap_recall': float(fc['gap_recall']), 'n_gaps_evaluable': float(fc['n_gaps_evaluable']),
               'n_gaps_inserted': float(fc['n_gaps_inserted']), 'false_bridge_max': CA.FALSE_BRIDGE_MAX,
               'ok': bool(float(fc['false_bridge_rate']) <= CA.FALSE_BRIDGE_MAX),
               'fixed_p05': {'false_bridge_rate': float(fx['false_bridge_rate']), 'gap_recall': float(fx['gap_recall']),
                             'n_gaps_evaluable': float(fx['n_gaps_evaluable'])}}
    return {'eval_json': C2_EVAL_JSON, 'eval_json_sha256': sha_file(ev_path), 'fold_cal_cutoffs': cut,
            'fold_cal_rules': rules, 'n_q_full': 0, 'n_global': len(vals), 'cutoff_mean_logit': mean,
            'cutoff_median_logit': med, 'oof': oof, 'checkpoint_oof_correspondence': corr, 'gap_insertion': gap_ins}


def verify_c2_checkpoints(split: Mapping[str, Any], pristine, names: Sequence[str] | None = None,
                          expect_sha: Mapping[str, str] | None = None) -> list[dict[str, Any]]:
    """Restricted load of the committed C2 checkpoints through ``bm_1_11_m3_sbfsem.verify_and_load_c2_checkpoint``
    (``torch.load(..., weights_only=True)``, exact builtin-dict metadata, ``C2_ALLOWED_VFM_KEYS``, exact template
    state-dict shapes, ``max_tensor_dim <= 1024``) plus RD-M4 provenance checks (fold training frames, zero reserved /
    SBF-SEM frames, ``pi_u = 0.025``, grey VFM input)."""
    schema = M3.c2_expected_schema(pristine)
    cv = set(cv_frames(split))
    reserved = set(split['reserved_prospective_pool']['frames'])
    out = []
    for k in FOLDS:
        for s in SEEDS:
            name = f'{k}_s{s}.pt'
            if names is not None and name not in names:
                continue
            p = REPO / C2_CKPT_DIR / name
            try:
                ck, proof = M3.verify_and_load_c2_checkpoint(p, schema, SEEDS, VL.VFM_BASE_REVISION, tem_frame_ids=cv)
            except ValueError as e:
                raise SystemExit(f'HARD STOP (checkpoint verification): {e}')
            if (ck['fold'], int(ck['seed'])) != (k, s):
                raise SystemExit(f'HARD STOP: {name} holds fold {ck["fold"]} seed {ck["seed"]}')
            if sorted(ck['train_frames']) != fold_train_ids(split, k) or set(ck['train_frames']) & reserved:
                raise SystemExit(f'HARD STOP: {name} training frames differ from the split / touch the reserved pool')
            if float(ck['pi_u']) != H1_2B_PI_U or ck['input'] != 'gray' or ck['family'] != 'vfm':
                raise SystemExit(f'HARD STOP: {name} pi_u / input / family differ from C2')
            sha = sha_file(p)
            if expect_sha is not None and expect_sha.get(name) != sha:
                raise SystemExit(f'HARD STOP: {name} sha256 {sha} != freeze manifest {expect_sha.get(name)}')
            out.append({'name': name, 'path': rel(p), 'fold': k, 'seed': s, 'sha256': sha,
                        'train_frames': sorted(ck['train_frames']), 'proof': proof, 'ck': ck})
    return out


def one_shot_guard(out_dir: Path) -> None:
    """F-04: H1-2b is one-shot. Block a full run when the CANONICAL ``OUT_DIR/summary_m4.json``, the canonical
    reserved-consumed marker or the selected ``out_dir/summary_m4.json`` exists (``--out`` cannot bypass the lock)."""
    hits = [p for p in (REPO / OUT_DIR / 'summary_m4.json', REPO / CONSUMED_MARKER, Path(out_dir) / 'summary_m4.json')
            if p.is_file()]
    if hits:
        raise SystemExit(f'HARD STOP: H1-2b is one-shot and the reserved pool is consumed: '
                         f'{sorted({rel(p) for p in hits})} exist (--out / --runs-dir cannot bypass; B-2 / B-3)')


def acquire_one_shot_marker(marker_path: Path, payload: Mapping[str, Any]) -> None:
    """F-04-R2: atomically acquire the reserved-consumed marker via ``O_CREAT | O_EXCL``; abort on ``FileExistsError``
    and never unlink after acquisition so an interrupted run retains the lock."""
    marker_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True) + '\n'
    try:
        fd = os.open(str(marker_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        raise SystemExit(
            f'HARD STOP: H1-2b reserved pool marker already acquired atomically at {marker_path} '
            '(concurrent launch or rerun blocked; B-2 / B-3)'
        )
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())


def precheck_c2_checkpoint_files(split: Mapping[str, Any], expect_sha: Mapping[str, str]) -> list[dict[str, Any]]:
    """F-04 step 0 (CPU, before the fork pool, the dinov2 load and ANY reserved access): every one of the 12 C2
    checkpoints must match the freeze-manifest SHA-256 and deserialise through ``torch.load(..., weights_only=True)``
    into a builtin dict with the expected fold / seed / training frames. The full template-schema verification
    (``verify_c2_checkpoints``) then runs before ``load_reserved_frames`` as well."""
    import torch
    if not isinstance(expect_sha, Mapping) or len(expect_sha) != len(FOLDS) * len(SEEDS):
        raise SystemExit('HARD STOP: freeze manifest must list exactly 12 checkpoint sha256 values')
    out = []
    for k in FOLDS:
        for s in SEEDS:
            name = f'{k}_s{s}.pt'
            p = REPO / C2_CKPT_DIR / name
            if not p.is_file():
                raise SystemExit(f'HARD STOP (pre-reserved checkpoint check): missing {rel(p)}')
            sha = sha_file(p)
            if expect_sha.get(name) != sha:
                raise SystemExit(f'HARD STOP (pre-reserved checkpoint check): {name} sha256 {sha} != freeze manifest '
                                 f'{expect_sha.get(name)}')
            try:
                ck = torch.load(p, map_location='cpu', weights_only=True)
            except Exception as e:                                # noqa: BLE001 - any failure is a hard stop
                raise SystemExit(f'HARD STOP (pre-reserved checkpoint check): {name} weights_only load failed: {e}')
            if type(ck) is not dict or not isinstance(ck.get('state_dict'), Mapping):
                raise SystemExit(f'HARD STOP (pre-reserved checkpoint check): {name} is not a builtin dict checkpoint')
            tf = ck.get('train_frames')
            if ck.get('fold') != k or not isinstance(ck.get('seed'), int) or ck['seed'] != s \
                    or not isinstance(tf, (list, tuple)) or sorted(tf) != fold_train_ids(split, k):
                raise SystemExit(f'HARD STOP (pre-reserved checkpoint check): {name} fold / seed / train_frames differ')
            out.append({'name': name, 'sha256': sha, 'weights_only': True, 'builtin_dict': True})
            del ck
    return out


def _ck_public(c: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in c.items() if k != 'ck'}


# ================================================================================================ freeze ==
def build_freeze_manifest(sp: dict, m0: dict, c2in: dict, cks: list[dict]) -> dict[str, Any]:
    return {'schema_version': 'bm_1_11_rd_m4_h1_2b_freeze/v2', 'date_jst': DATE_JST, 'spec': 'SPEC-1.11-RD-06',
            'decision': DECISION, 'decisions': list(DECISIONS), 'shift_statistic': CA.H1_2B_SHIFT_STATISTIC,
            'inconclusive_rule': CA.H1_2B_INCONCLUSIVE_RULE,
            'model_locked_before_reserved': MODEL_LOCKED_BEFORE_RESERVED,
            'human_blind_lock_scope': HUMAN_BLIND_LOCK_SCOPE,
            'split_sha256': sp['sha256'], 'm0_thresholds_sha256': m0['sha256'],
            'bg_confirmation_manifest_sha256': sha_file(REPO / BG_MANIFEST),
            'c2_eval_json_sha256': c2in['eval_json_sha256'], 'dec41c_frozen_params': dec41c_frozen_params(),
            'c2_fold_cal_cutoffs_logit': {f'{k}_s{s}': v for (k, s), v in sorted(c2in['fold_cal_cutoffs'].items())},
            'c2_fold_cal_rules': c2in['fold_cal_rules'], 'c2_cutoff_mean_logit': c2in['cutoff_mean_logit'],
            'c2_cutoff_median_logit': c2in['cutoff_median_logit'], 'n_c2_checkpoints': len(cks),
            'c2_checkpoints': [_ck_public(c) for c in cks], 'vfm': VL.vfm_provenance(),
            'reserved_frames_opened_at_freeze': [], 'gpu_ledger_touched': False,
            'claim_ceiling': CA.DEC39_CLAIM_CEILING,
            'note': 'written by --freeze-only before any RD-M4 run opens the 8 reserved frames; the one-shot H1-2b run '
                    'verifies this file and its .sha256 before the reserved pool is unlocked (DEC-41c + DEC-41c.1, '
                    'B-2 / B-3); C2_dinov2b_lora_nnPU is locked before any reserved access (zero model selection '
                    'during or after RD-M4)'}


def run_freeze(args, argv) -> int:
    t0 = time.time()
    out_dir = REPO / (args.out or OUT_DIR)
    if args.smoke:
        raise SystemExit('--freeze-only and --smoke are exclusive')
    prot = protected_status()
    if prot is None or prot.strip():
        raise SystemExit(f'HARD STOP: protected paths are not clean: {prot!r}')
    led_sha = sha_file(REPO / LEDGER)
    sp = M1.verify_split()
    rows = M1.manifest_rows()
    m0 = check_m0_thresholds()
    c2in = verify_c2_dev_inputs(sp['split'], rows)
    log(f'split {sp["sha256"][:12]}; fold_cal mean {c2in["cutoff_mean_logit"]:.8f} median '
        f'{c2in["cutoff_median_logit"]:.6f} (12/12 global, 0 q_full)')
    pristine = VL.load_dinov2_base()
    cks = verify_c2_checkpoints(sp['split'], pristine)
    if len(cks) != 12:
        raise SystemExit(f'HARD STOP: {len(cks)} verified C2 checkpoints (need 12)')
    man = build_freeze_manifest(sp, m0, c2in, cks)
    data = json_bytes(man)
    jp, sp_path = out_dir / FREEZE_JSON, out_dir / FREEZE_SHA
    if jp.is_file():
        if jp.read_bytes() != data:
            raise SystemExit(f'HARD STOP: {rel(jp)} already exists with different content; the freeze is immutable '
                             '(remove it manually only if no RD-M4 run has opened the reserved pool)')
        log(f'freeze manifest already present and identical: {rel(jp)}')
    out_dir.mkdir(parents=True, exist_ok=True)
    jp.write_bytes(data)
    sp_path.write_text(f'{sha_bytes(data)}  {FREEZE_JSON}\n', encoding='utf-8')
    if sha_file(REPO / LEDGER) != led_sha:
        raise SystemExit('HARD STOP: the GPU ledger changed during --freeze-only')
    if 'cuda' in str(getattr(pristine, 'device', 'cpu')):
        raise SystemExit('HARD STOP: --freeze-only must stay on the CPU')
    log(f'wrote {rel(jp)} ({len(cks)} checkpoints, sha256 {sha_bytes(data)[:16]}); reserved frames opened: 0; '
        f'GPU ledger untouched; {time.time() - t0:.1f}s')
    return 0


def verify_freeze_manifest(out_dir: Path, sp: dict, m0: dict, c2in: dict) -> dict[str, Any]:
    jp, sp_path = out_dir / FREEZE_JSON, out_dir / FREEZE_SHA
    if not jp.is_file() or not sp_path.is_file():
        raise SystemExit(f'HARD STOP: {rel(jp)} / {FREEZE_SHA} missing: run --freeze-only first (reserved pool locked)')
    data = jp.read_bytes()
    want = sp_path.read_text(encoding='utf-8').split()[0]
    if sha_bytes(data) != want:
        raise SystemExit('HARD STOP: freeze manifest sha256 differs from its .sha256 file')
    man = json.loads(data)
    checks = {'split_sha256': sp['sha256'], 'm0_thresholds_sha256': m0['sha256'],
              'bg_confirmation_manifest_sha256': sha_file(REPO / BG_MANIFEST),
              'c2_eval_json_sha256': c2in['eval_json_sha256']}
    for k, v in checks.items():
        if man.get(k) != v:
            raise SystemExit(f'HARD STOP: freeze manifest {k} {man.get(k)} != current {v}')
    if man['dec41c_frozen_params'] != json.loads(json_bytes(dec41c_frozen_params())):
        raise SystemExit('HARD STOP: DEC-41c / DEC-41c.1 frozen parameters differ from the freeze manifest (B-3)')
    want1 = {'decision': DECISION, 'decisions': list(DECISIONS), 'shift_statistic': CA.H1_2B_SHIFT_STATISTIC,
             'inconclusive_rule': CA.H1_2B_INCONCLUSIVE_RULE,
             'model_locked_before_reserved': MODEL_LOCKED_BEFORE_RESERVED,
             'human_blind_lock_scope': HUMAN_BLIND_LOCK_SCOPE}
    for k, v in want1.items():
        if man.get(k) != v:
            raise SystemExit(f'HARD STOP: freeze manifest {k} {man.get(k)!r} != DEC-41c.1 {v!r} (B-3)')
    if man.get('n_c2_checkpoints') != 12 or man.get('reserved_frames_opened_at_freeze') != []:
        raise SystemExit('HARD STOP: freeze manifest checkpoint count / reserved access invalid')
    return {'path': rel(jp), 'sha256': want, 'verified': True, 'manifest': man,
            'checkpoint_sha256': {c['name']: c['sha256'] for c in man['c2_checkpoints']}}


# ================================================================================================ workers ==
def _oof_logits(fid: str, fold: str, seed: int) -> np.ndarray:
    with np.load(REPO / C2_OOF_DIR / f'{fid}.npz') as z:
        return np.asarray(z[f'logit_{fold}_s{seed}' if fid == DET05 else f'logit_s{seed}'], np.float32)


def _load_logit(path: str) -> np.ndarray:
    with np.load(REPO / path) as z:
        return np.asarray(z['logit'], np.float32)


def _sites_min(sites) -> list[dict[str, Any]]:
    return [{'site_class': s['site_class'], 'tau_rail_nm': s['tau_rail_nm'], 'tau_densa_nm': s['tau_densa_nm']}
            for s in sites]


def _morph_compact(m: Mapping[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in m.items() if k != 'sites'}
    out['sites_min'] = _sites_min(m['sites'])
    return out


def _gap_block(b: Mapping[str, Any]) -> dict[str, Any]:
    return {'gap_counts': {k: int(b['gap_counts'][k]) for k in CA.GAP_CLASSES}, 'n_gaps': int(b['n_gaps']),
            'lengths_nm': dict(b['lengths_nm']), 'continuity': dict(b['continuity']),
            'subthreshold': dict(b['subthreshold'])}


def _gap_compact(g: Mapping[str, Any]) -> dict[str, Any]:
    return {**_gap_block(g), 'L_res_skeleton_nm': g['L_res_skeleton_nm'], 'n_components': g['n_components'],
            'n_endpoints': g['n_endpoints'], 'no_silent_bridge': g['no_silent_bridge'],
            'secondary': _gap_block(g['secondary'])}


def _brush_biases(morph: Mapping[str, Any], brush: np.ndarray, px: float) -> dict[str, list]:
    """Per ``M_dual`` site ``automated - local perpendicular brush thickness`` (nm), same matcher as
    ``compute_stroke_concordance``; returned raw so the dev aggregate pools sites rather than medians."""
    rows = [s for s in morph['sites'] if s['site_class'] == 'M_dual']
    bw = np.array([CA._brush_thickness_along(brush, np.asarray(s['pts_rc'], float), np.asarray(s['normals'], float),
                                             px) for s in rows], float)
    out = {'brush_thickness_nm': [float(v) for v in bw if np.isfinite(v)]}
    for key, name in (('tau_rail_nm', 'tau_rail'), ('tau_densa_nm', 'tau_densa')):
        a = np.array([float(s[key]) if s.get(key) is not None else np.nan for s in rows], float)
        d = a - bw if rows else np.zeros(0)
        out[name] = [float(v) for v in d if np.isfinite(v)]
    return out


def _dev_job(job):
    """Dev CV ``(frame, fold, seed)``: fold_cal primary mask, fixed_p05 diagnostic layer / continuity sensitivity."""
    fid, fold, seed, out_path = job
    f = _G['frames'][fid]
    img, px = f['img'], f['px']
    z = _oof_logits(fid, fold, seed)
    t_cal = float(_G['cal_thr'][(fold, seed)])
    m_cal = z >= t_cal
    m_p05 = z >= FIXED_P05_LOGIT_THR
    nsb = CA.assert_no_silent_bridge(m_cal, m_p05, m_cal)
    morph = CA.measure_mask_morphometry(img, m_cal, px, fid, bridge_diag_mask=m_p05)
    if morph['profile_width_nm'] != CA.PROFILE_WIDTH_NM:
        raise RuntimeError(f'{fid}: profile width {morph["profile_width_nm"]} != 50.0')
    rec: dict[str, Any] = {'frame_id': fid, 'fold': fold, 'seed': int(seed), 'px_nm': px, 'thr_logit': t_cal,
                           'pred_fg_frac': float(m_cal.mean()), 'pred_fg_frac_fixed_p05': float(m_p05.mean()),
                           'no_silent_bridge': nsb, 'morph': _morph_compact(morph)}
    full: dict[str, Any] = {**rec, 'morph': morph}
    if fid != DET05:
        lvl = morph['level_mad']
        g = CA.extract_gaps_and_continuity(img, m_cal, px, bridge_diag_mask=m_p05, level_mad=lvl)
        if abs(g['L_res_skeleton_nm'] - morph['L_res_skeleton_nm']) > 1e-6:
            raise RuntimeError(f'{fid}: L_res differs between morphometry and gap extraction')
        g05 = CA.extract_gaps_and_continuity(img, m_p05, px)
        conc = CA.compute_stroke_concordance(morph, f['brush'], px)
        nul = CA.shifted_null_width_abstention(img, m_cal, px, level_mad=lvl)
        kg = CA.synthetic_known_gap_recall(img, m_cal, px, **KNOWN_GAP)
        rec.update(gaps=_gap_compact(g), gaps_fixed_p05=_gap_compact(g05), concordance=conc,
                   biases=_brush_biases(morph, f['brush'], px), shifted_null=nul,
                   known_gap={k: v for k, v in kg.items() if k != 'per_gap'},
                   no_silent_bridge_L_res={'L_res_fold_cal_nm': g['lengths_nm']['L_res'],
                                           'L_res_skeleton_fold_cal_nm': g['L_res_skeleton_nm'],
                                           'L_res_if_fixed_p05_layer_were_merged_nm': g05['lengths_nm']['L_res'],
                                           'bridge_px_added_to_L_res': g['no_silent_bridge']['bridge_px_added_to_L_res'],
                                           'bridge_diag_px': g['no_silent_bridge']['bridge_diag_px']})
        full.update(gaps=g, gaps_fixed_p05=g05, concordance=conc, shifted_null=nul, known_gap=kg)
    write_json(REPO / out_path, full)
    return rec


def _raw_brush_job(job):
    """B-5 comparator: the identical morphometry run along the RAW reviewed brush (no model)."""
    fid, out_path = job
    f = _G['frames'][fid]
    m = CA.measure_mask_morphometry(f['img'], f['brush'], f['px'], fid)
    write_json(REPO / out_path, m)
    return fid, _morph_compact(m)


def _syn_target_job(job):
    """Deterministic synthetic brush of width ``w`` on one F0 training frame + its eroded_rim_255 target."""
    w, fid = job
    f = _G['frames'][fid]
    px, shape = f['px'], f['img'].shape
    chains, _ = ST.trace_mask(f['brush'], px)
    rng = np.random.default_rng([BRUSH_RNG_ROOT, NB._pilot_frame_key(fid), w])
    syn = ST.rasterise_brush(chains, shape, px, w, BRUSH_JITTER_FRACTION * w, BRUSH_JITTER_CORR_NM, rng)
    tgt = targets.build_trinary_target(syn, px, f['lumen'], mode='eroded_rim_255')
    cnt = targets.validate_trinary_target_contract(tgt, syn, f['lumen'], px)
    core_px = int((tgt == 1).sum())
    if core_px <= 0:
        raise RuntimeError(f'{fid} w={w}: synthetic eroded core is empty')
    info = {'n_chains': len(chains), 'syn_brush_px': int(syn.sum()), 'core_px': core_px, 'bg0_px': int((tgt == 0).sum()),
            'syn_brush_sha256': targets.mask_sha256(syn), 'contract': cnt}
    return int(w), fid, syn, tgt, info


def _cal_score_job(job):
    """``global@p`` scores of one H1-2b model on one of its own training frames vs its own synthetic brush."""
    w, fid, zpath, syn, px, rules = job
    z = _load_logit(zpath)
    out = {}
    for r in rules:
        m = z >= r['thr']
        cf = EM.REG.centerline_f1_nm(m, syn, px, tol_nm=50.0)
        out[r['name']] = {'centerline_f1_50nm': float(cf['f1'] or 0.0), 'pred_fg_frac': float(m.mean())}
    return int(w), fid, out


def _eval_morph_job(job):
    """Reserved (smoke: dev stand-in) frame at one threshold. ``mode``: ``full`` (morph + null + gaps), ``sens``
    (morph + gaps), ``gaps`` (gaps only) or ``morph`` (morph only; returns the M_dual sites for the SF-09 audit)."""
    fid, label, zpath, thr, mode, diag_thr, out_path = job
    f = _G['eval_frames'][fid]
    img, px = f['img'], f['px']
    z = _load_logit(zpath)
    m = z >= float(thr)
    diag = (z >= float(diag_thr)) if diag_thr is not None else None
    rec: dict[str, Any] = {'frame_id': fid, 'label': label, 'thr_logit': float(thr), 'mode': mode, 'px_nm': px,
                           'pred_fg_frac': float(m.mean()),
                           'no_silent_bridge': CA.assert_no_silent_bridge(m, diag, m)}
    full = dict(rec)
    lvl = None
    if mode in ('full', 'sens', 'morph'):
        morph = CA.measure_mask_morphometry(img, m, px, fid, bridge_diag_mask=diag)
        if morph['profile_width_nm'] != CA.PROFILE_WIDTH_NM:
            raise RuntimeError('profile width != 50.0')
        lvl = morph['level_mad']
        rec['morph'] = _morph_compact(morph)
        full['morph'] = morph
        if mode == 'morph':
            rec['m_dual_sites'] = [s for s in morph['sites'] if s['site_class'] == 'M_dual']
    if mode == 'full':
        rec['shifted_null'] = full['shifted_null'] = CA.shifted_null_width_abstention(img, m, px, level_mad=lvl)
    if mode in ('full', 'sens', 'gaps'):
        g = CA.extract_gaps_and_continuity(img, m, px, bridge_diag_mask=diag, level_mad=lvl)
        rec['gaps'] = _gap_compact(g)
        full['gaps'] = g
    write_json(REPO / out_path, full)
    return rec


# ================================================================================================ aggregation ==
def pool_sites(recs: Sequence[Mapping[str, Any]], scope: str) -> dict[str, Any]:
    counts = {k: 0 for k in CA.SITE_CLASSES}
    rails, dens = [], []
    rails_u, dens_u = [], []          # F-06: unfiltered M_dual + M_grazing comparator (post-hoc descriptive, B-3)
    per_frame: dict[str, dict[str, int]] = {}
    for r in recs:
        m = r['morph']
        pf = per_frame.setdefault(r['frame_id'], {k: 0 for k in CA.SITE_CLASSES})
        for k in CA.SITE_CLASSES:
            counts[k] += int(m['site_counts'][k])
            pf[k] += int(m['site_counts'][k])
        sites = m['sites_min'] if 'sites_min' in m else _sites_min(m['sites'])
        for s in sites:
            if s['site_class'] in ('M_dual', 'M_grazing'):
                if s['tau_rail_nm'] is not None:
                    rails_u.append(float(s['tau_rail_nm']))
                if s['tau_densa_nm'] is not None:
                    dens_u.append(float(s['tau_densa_nm']))
            if s['site_class'] == 'M_dual':
                if s['tau_rail_nm'] is not None:
                    rails.append(float(s['tau_rail_nm']))
                if s['tau_densa_nm'] is not None:
                    dens.append(float(s['tau_densa_nm']))
    n = int(sum(counts.values()))
    fr = {k: (counts[k] / n if n else 0.0) for k in CA.SITE_CLASSES}
    pfo = {}
    for fid, c in sorted(per_frame.items()):
        nn = sum(c.values())
        pfo[fid] = {'site_counts': c, 'n_total_sites': nn,
                    'site_fractions': {k: (c[k] / nn if nn else 0.0) for k in CA.SITE_CLASSES}}
    return {'classes': list(CA.SITE_CLASSES), 'site_counts': counts, 'n_total_sites': n, 'site_fractions': fr,
            'm_grazing_excluded_frac': fr['M_grazing'],
            'unfiltered_m_dual_plus_m_grazing_sites': counts['M_dual'] + counts['M_grazing'],
            'pooled_tau_rail_m_dual': CA.robust_summary(rails), 'pooled_tau_densa_m_dual': CA.robust_summary(dens),
            'pooled_tau_rail_dual_plus_grazing_unfiltered': CA.robust_summary(rails_u),
            'pooled_tau_densa_dual_plus_grazing_unfiltered': CA.robust_summary(dens_u),
            'unfiltered_comparator_role': ('F-06 post-hoc descriptive M_dual + M_grazing comparator (non-binding B-3 '
                                           'tag; DEC-39 apparent 2D width ceiling); never a primary aggregate'),
            'per_frame': pfo, 'n_masks': len(recs), 'scope': scope}


def pool_gaps(gs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out = {}
    for tag in ('primary', 'secondary'):
        counts = {k: 0 for k in CA.GAP_CLASSES}
        L = {k: 0.0 for k in CA.GAP_LENGTH_KEYS}
        sub_n, sub_nm = 0, 0.0
        for g in gs:
            b = g if tag == 'primary' else g['secondary']
            for k in CA.GAP_CLASSES:
                counts[k] += int(b['gap_counts'][k])
            for k in CA.GAP_LENGTH_KEYS:
                L[k] += float(b['lengths_nm'][k])
            sub_n += int(b['subthreshold']['count'])
            sub_nm += float(b['subthreshold']['total_nm'])
        out[tag] = {'min_gap_nm': CA.MIN_GAP_NM_PRIMARY if tag == 'primary' else CA.MIN_GAP_NM_SECONDARY,
                    'gap_counts': counts, 'n_gaps': int(sum(counts.values())), 'lengths_nm': L,
                    'continuity': CA.compute_continuity_interval(*(L[k] for k in CA.GAP_LENGTH_KEYS)),
                    'subthreshold': {'count': sub_n, 'total_nm': sub_nm, 'kept_in_L_res': True}}
    return out


def pool_null(nulls: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    counts = {k: 0 for k in CA.SITE_CLASSES}
    for nl in nulls:
        for k in CA.SITE_CLASSES:
            counts[k] += int(nl['site_counts'][k])
    n = sum(counts.values())
    abst = sum(counts[k] for k in CA.ABSTAIN_CLASSES)
    return {'shifts_nm': list(CA.NULL_SHIFTS_NM), 'min_clear_nm': CA.NULL_MIN_CLEAR_NM, 'n_null_sites': n,
            'site_counts': counts, 'null_m_dual_frac': counts['M_dual'] / n if n else None,
            'null_m_single_frac': counts['M_single'] / n if n else None,
            'null_abstained_frac': abst / n if n else None, 'n_masks': len(nulls),
            'abstain_classes': list(CA.ABSTAIN_CLASSES)}


def pool_no_silent_bridge(recs: Sequence[Mapping[str, Any]], layer: str) -> dict[str, Any]:
    nsbs = [r['no_silent_bridge'] for r in recs] + [r['gaps']['no_silent_bridge'] for r in recs if 'gaps' in r]
    if not all(n['no_silent_bridge'] is True and n['bridge_px_added_to_L_res'] == 0 for n in nsbs):
        raise SystemExit('HARD STOP: a silent bridge was detected')
    lres = [r['no_silent_bridge_L_res'] for r in recs if 'no_silent_bridge_L_res' in r]
    return {'no_silent_bridge': True, 'evaluated_equals_base': True, 'bridge_px_added_to_L_res': 0,
            'bridge_nm_added_to_L_res': 0.0, 'n_checks': len(nsbs),
            'bridge_diag_px_total': int(sum(int(n['bridge_diag_px']) for n in nsbs)), 'diagnostic_layer': layer,
            'L_res_primary_nm_total': math.fsum(x['L_res_fold_cal_nm'] for x in lres),
            'L_res_if_diagnostic_layer_merged_nm_total': math.fsum(x['L_res_if_fixed_p05_layer_were_merged_nm']
                                                                   for x in lres),
            'evidence': 'measure_mask_morphometry / extract_gaps_and_continuity receive the fixed_p05 mask only as '
                        'bridge_diag_mask; assert_no_silent_bridge proves the evaluated mask equals the base fold_cal '
                        'mask, so the diagnostic layer adds 0 px / 0 nm to L_res (the merged-layer L_res is reported '
                        'separately, never used)'}


def stroke_concordance_block(recs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {'definition': 'per M_dual site: automated apparent width - local perpendicular brush '
                                         'thickness (nm); median signed bias + MAD + IQR (DEC-41b, descriptive)',
                           'claim_ceiling': CA.DEC39_CLAIM_CEILING}
    for name in ('tau_rail', 'tau_densa'):
        pooled = np.array([v for r in recs for v in r['biases'][name]], float)
        out[name] = CA._bias_summary(pooled)
    out['brush_thickness'] = CA.robust_summary([v for r in recs for v in r['biases']['brush_thickness_nm']], min_n=0)
    out['per_frame_seed'] = {f'{r["frame_id"]}_{r["fold"]}_s{r["seed"]}': {
        'tau_rail': r['concordance']['tau_rail'], 'tau_densa': r['concordance']['tau_densa'],
        'n_m_dual_sites': r['concordance']['n_m_dual_sites'], 'n_brush_matched': r['concordance']['n_brush_matched']}
        for r in recs}
    return out


def known_gap_block(recs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    ks = [r['known_gap'] for r in recs]
    n = sum(int(k['n_inserted']) for k in ks)
    det = sum(int(k['n_detected']) for k in ks)
    nonc = sum(round(float(k['noncontinuous_frac'] or 0.0) * int(k['n_inserted'])) for k in ks)
    return {'gap_nm': KNOWN_GAP['gap_nm'], 'n_requested_per_mask': KNOWN_GAP['n_gaps'], 'seed': KNOWN_GAP['seed'],
            'n_masks': len(ks), 'n_inserted': n, 'n_detected': det, 'recall': det / n if n else None,
            'noncontinuous_frac': nonc / n if n else None, 'false_bridge_rate': (n - nonc) / n if n else None,
            'recall_target': CA.GAP_RECALL_TARGET, 'recall_ok': bool(n and det / n >= CA.GAP_RECALL_TARGET),
            'false_bridge_max': CA.FALSE_BRIDGE_MAX,
            'per_frame_seed': {f'{r["frame_id"]}_{r["fold"]}_s{r["seed"]}': {
                k: r['known_gap'][k] for k in ('n_inserted', 'n_detected', 'recall', 'false_bridge_rate')}
                for r in recs},
            'note': 'mask-only splices (erase_image=False) into high-confidence M_dual runs of the fold_cal masks; '
                    'reported as measured (no threshold tuned)'}


def strat_records(recs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [{'px_nm': r['px_nm'], 'frame_id': r['frame_id'], 'site_counts': r['morph']['site_counts'],
             'sites': r['morph']['sites_min']} for r in recs]


def constant_median_comparator(recs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """B-5: one constant apparent width (pooled dev M_dual median) for every site; brush-invariant by construction."""
    out: dict[str, Any] = {'definition': 'constant comparator = pooled dev-CV M_dual median assigned to every site; '
                                         'per-frame median |tau_site - constant| shows the per-site structure a '
                                         'constant cannot represent; its H1-2b width shift is 0 nm by construction, '
                                         'so brush invariance alone never implies a meaningful width measurement',
                           'h1_2b_width_shift_nm_by_construction': 0.0}
    for key, name in (('tau_rail_nm', 'tau_rail'), ('tau_densa_nm', 'tau_densa')):
        allv = [float(s[key]) for r in recs for s in r['morph']['sites_min']
                if s['site_class'] == 'M_dual' and s[key] is not None]
        c = float(np.median(allv)) if allv else None
        pf = {}
        for fid in sorted({r['frame_id'] for r in recs}):
            v = np.array([float(s[key]) for r in recs if r['frame_id'] == fid for s in r['morph']['sites_min']
                          if s['site_class'] == 'M_dual' and s[key] is not None], float)
            pf[fid] = {'n_sites': int(v.size),
                       'frame_median_minus_constant_nm': float(np.median(v) - c) if v.size and c is not None else None,
                       'median_abs_dev_from_constant_nm': float(np.median(np.abs(v - c))) if v.size and c is not None
                       else None}
        out[name] = {'constant_nm': c, 'n_sites': len(allv), 'per_frame': pf}
    return out


def raw_brush_block(raw: Mapping[str, Mapping[str, Any]], recs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    per = {}
    for fid, m in sorted(raw.items()):
        preds = [r for r in recs if r['frame_id'] == fid]
        pm = {}
        for name in ('tau_rail', 'tau_densa'):
            meds = [r['morph'][name]['descriptive_median_nm'] for r in preds
                    if r['morph'][name]['descriptive_median_nm'] is not None]
            b = m[name]['descriptive_median_nm']
            pm[name] = {'raw_brush_median_nm': b, 'fold_cal_seed_mean_median_nm': float(np.mean(meds)) if meds else None,
                        'fold_cal_minus_raw_brush_nm': (float(np.mean(meds)) - b) if meds and b is not None else None}
        per[fid] = {'site_counts': m['site_counts'], 'n_total_sites': m['n_total_sites'],
                    'tau_rail': m['tau_rail'], 'tau_densa': m['tau_densa'], 'vs_fold_cal': pm}
    return {'definition': 'B-5 separate comparator: identical 50 nm-profile morphometry along the RAW reviewed brush '
                          '(no model); never mixed into the automated aggregates',
            'site_taxonomy': pool_sites([{'frame_id': f, 'morph': m} for f, m in raw.items()], 'raw reviewed brush'),
            'tier_stratification': CA.stratify_sites_by_tier(
                [{'px_nm': m['px_nm'], 'frame_id': f, 'site_counts': m['site_counts'], 'sites': m['sites_min']}
                 for f, m in raw.items()]),
            'per_frame': per}


# ================================================================================================ GPU work ==
def load_c2_model(ck: Mapping[str, Any], pristine, device):
    model = VL.Dinov2LoRASegmenter(backbone=copy.deepcopy(pristine))
    missing, unexpected = model.load_state_dict(ck['state_dict'], strict=False)
    if unexpected or any(not k.startswith('backbone.') or '.lora_' in k for k in missing):
        raise SystemExit(f'HARD STOP: checkpoint keys do not match the segmenter ({unexpected[:3]})')
    model.eval()
    return model.to(device)


def run_c2_ensemble(cks: Sequence[Mapping[str, Any]], eval_frames: Mapping[str, dict], pristine, device, clock,
                    out_dir: Path) -> dict[str, Any]:
    acc: dict[str, np.ndarray] = {}
    for c in cks:
        with clock.section('reserved_infer_C2_ensemble'):
            model = load_c2_model(c['ck'], pristine, device)
            for fid, f in eval_frames.items():
                z = VL.predict_logits_sliding_window_native(model, vfm_input(f), f['px'], device,
                                                            batch=M2B.VFM_TRAIN['inference']['batch'])
                acc[fid] = acc.get(fid, 0.0) + z.astype(np.float64)
        del model
        M3._empty_cache()
        log(f'  C2 ensemble member {c["name"]} done | RD-M4 GPU {clock.hours:.4f} h')
    paths = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    for fid, a in acc.items():
        p = out_dir / f'{fid}.npz'
        np.savez_compressed(p, logit=(a / len(cks)).astype(np.float32))
        paths[fid] = rel(p)
    return {'n_checkpoints': len(cks), 'checkpoints': [c['name'] for c in cks], 'logits': paths,
            'ensemble': 'mean float32 logit over the checkpoints (Hann sliding window, batch 4, native grid)'}


def build_h1_2b_data(syn: Mapping[tuple, tuple], frames: Mapping[str, dict], w: int) -> dict[str, dict]:
    data = {}
    for fid in H1_2B_TRAIN_FRAMES:
        f = frames[fid]
        sbr, tgt = syn[(w, fid)]
        px = f['px']
        d = {'x': VL.resample_image(vfm_input(f), px), 'tgt': VL.resample_labels(tgt, px),
             'brush': VL.resample_labels(sbr.astype(np.uint8), px).astype(bool),
             'dense0': VL.resample_labels(M2B.dense0_target(tgt, sbr), px), 'px': px, 'stats': f['norm_stats'],
             'raw': None, 'ori': None}
        if not (d['tgt'] == 1).any():
            raise SystemExit(f'HARD STOP: {fid} w={w}: resampled eroded core is empty')
        data[fid] = d
    return data


def train_f0_w(w: int, data: dict, pristine, device, updates: int):
    """Fresh ``Dinov2LoRASegmenter`` on F0's 6 training frames under the width-``w`` synthetic brush: frozen
    ``VFM_TRAIN`` hyperparameters, nnPU ``pi_u = 0.025`` and the symmetric ``vfm_accumulate_update`` of RD-M2b."""
    import torch
    vt = M2B.VFM_TRAIN
    torch.manual_seed(H1_2B_SEED)
    model = VL.Dinov2LoRASegmenter(stem_in_channels=1, backbone=copy.deepcopy(pristine)).to(device)
    params = model.trainable_parameters()
    opt = torch.optim.AdamW(params, lr=vt['lr'], weight_decay=vt['weight_decay'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=updates, eta_min=vt['lr_min'])
    sampler = M2B.Sampler(data, list(H1_2B_TRAIN_FRAMES), vt['patch_size'], vt['sampling'],
                          np.random.default_rng([H1_2B_SEED, 0, 41]), 'gray', 'vfm', null_bank=None)
    stats: dict = {}
    model.train()
    for _ in range(updates):
        opt.zero_grad(set_to_none=True)
        r = M2B.vfm_accumulate_update(model, sampler, C2_ARM, H1_2B_PI_U, device, vt['micro_batch'], vt['grad_accum'],
                                      True)
        if not r['ok']:
            stats['nonfinite'] = stats.get('nonfinite', 0) + 1
            opt.zero_grad(set_to_none=True)
            sched.step()
            continue
        torch.nn.utils.clip_grad_norm_(params, vt['grad_clip'])
        opt.step()
        sched.step()
        M2B._track(stats, r['loss'], r['comps'], r['n_defit_micro'], r['n_micro'])
    model.eval()
    return model, M2B._train_info(stats, updates)


def run_h1_2b_models(widths, syn, frames, eval_frames, pristine, device, clock, runs_dir: Path, eval_sub: str,
                     updates: int) -> dict[str, Any]:
    import torch
    models: dict[int, dict[str, Any]] = {}
    est = EST_WIDTH_S
    stop = None
    for w in widths:
        if clock.s + est > clock.cap_s:
            stop = f'w={w}: projected {(clock.s + est) / 3600:.3f} GPU-h > RD-M4 cap {M4_GPU_CAP_H} h'
            log(f'  H1-2b budget stop: {stop}')
            break
        data = build_h1_2b_data(syn, frames, w)
        with clock.section(f'h1_2b_train_infer_w{w}') as sec:
            model, tinfo = train_f0_w(w, data, pristine, device, updates)
            tl = {fid: VL.predict_logits_sliding_window_native(model, vfm_input(frames[fid]), frames[fid]['px'], device,
                                                               batch=M2B.VFM_TRAIN['inference']['batch'])
                  for fid in H1_2B_TRAIN_FRAMES}
            el = {fid: VL.predict_logits_sliding_window_native(model, vfm_input(f), f['px'], device,
                                                               batch=M2B.VFM_TRAIN['inference']['batch'])
                  for fid, f in eval_frames.items()}
        est = max(est if models else 0.0, sec.dt)
        tdir = runs_dir / 'h1_2b_train_logits' / f'w{w}'
        edir = runs_dir / eval_sub / f'h1_2b_w{w}'
        tdir.mkdir(parents=True, exist_ok=True)
        edir.mkdir(parents=True, exist_ok=True)
        tp, ep = {}, {}
        for fid, z in tl.items():
            np.savez_compressed(tdir / f'{fid}.npz', logit=z.astype(np.float32))
            tp[fid] = rel(tdir / f'{fid}.npz')
        for fid, z in el.items():
            np.savez_compressed(edir / f'{fid}.npz', logit=z.astype(np.float32))
            ep[fid] = rel(edir / f'{fid}.npz')
        ck = runs_dir / 'ckpt' / f'F0_w{w}_s{H1_2B_SEED}.pt'
        ck.parent.mkdir(parents=True, exist_ok=True)
        torch.save({'state_dict': M2B.trainable_state(model), 'arm': f'{C2_ARM}_h1_2b', 'fold': H1_2B_TRAIN_FOLD,
                    'seed': H1_2B_SEED, 'width_nm': int(w), 'train_frames': list(H1_2B_TRAIN_FRAMES), 'family': 'vfm',
                    'input': 'gray', 'pi_u': H1_2B_PI_U, 'updates': int(updates), 'vfm': VL.vfm_provenance(),
                    'note': 'RD-M4 H1-2b F0 retrain under a synthetic brush of width_nm; LoRA + stem + decoder (+ BN '
                            'buffers) only; the frozen dinov2-base weights come from the pinned local cache'}, ck)
        models[int(w)] = {'train_info': tinfo, 'gpu_wall_s': round(sec.dt, 2), 'checkpoint': rel(ck),
                          'checkpoint_sha256': sha_file(ck), 'train_logits': tp, 'eval_logits': ep}
        log(f'  H1-2b F0_w{w}: {sec.dt:.1f}s loss {tinfo["loss_first10"]} -> {tinfo["loss_last10"]} | RD-M4 GPU '
            f'{clock.hours:.4f} h')
        del model
        M3._empty_cache()
    return {'models': models, 'budget_stop': stop}


def calibrate_h1_2b(pool, models: Mapping[int, dict], syn: Mapping[tuple, tuple], frames) -> dict[int, dict]:
    rules = [{**r, 'thr': logit_of_rule(r)} for r in global_rules()]
    jobs = [(w, fid, m['train_logits'][fid], syn[(w, fid)][0], frames[fid]['px'], rules)
            for w, m in models.items() for fid in H1_2B_TRAIN_FRAMES]
    scores: dict[int, dict[str, dict]] = {}
    for w, fid, sc in pool.map(_cal_score_job, jobs, chunksize=1):
        scores.setdefault(w, {})[fid] = sc
    out = {}
    for w in models:
        ts = {r['name']: {'f1': float(np.mean([scores[w][f][r['name']]['centerline_f1_50nm'] for f in H1_2B_TRAIN_FRAMES])),
                          'fg': float(np.mean([scores[w][f][r['name']]['pred_fg_frac'] for f in H1_2B_TRAIN_FRAMES]))}
              for r in rules}
        name, status = PU._select_rule(ts, rules, PU.CAL_MIN_FG, PU.CAL_MAX_FG, PU.CAL_TIEBREAK_FG)
        rule = next(r for r in rules if r['name'] == name)
        out[w] = {'rule': {k: rule[k] for k in ('name', 'kind', 'p')}, 'logit_thr': logit_of_rule(rule),
                  'status': status, 'train_macro_f1_50nm': ts[name]['f1'], 'train_macro_pred_fg_frac': ts[name]['fg'],
                  'n_feasible_rules': sum(1 for v in ts.values() if PU.CAL_MIN_FG <= v['fg'] <= PU.CAL_MAX_FG
                                          and v['f1'] > 0), 'n_q_full_candidates': 0,
                  'frames': list(H1_2B_TRAIN_FRAMES), 'reference': 'own width-w synthetic brush'}
    return out


# ================================================================================ DEC-41c.1 transparency logs ==
def training_manipulation_check(syn: Mapping[tuple, tuple], frames: Mapping[str, dict], widths) -> dict[str, Any]:
    """DEC-41c.1 manipulation check of the F0 training targets (0 GPU-h, computed before any H1-2b training): exact
    pooled pixel counts + symmetric-diff fractions of the 5 pixel sets vs the base / extreme width, on the native grid
    and on the ``VL.TARGET_PX_NM`` training grid (``VL.resample_labels`` exactly as ``build_h1_2b_data``)."""
    ws = sorted(int(w) for w in widths)
    native = {fid: {w: syn[(w, fid)] for w in ws} for fid in H1_2B_TRAIN_FRAMES}
    train = {}
    for fid in H1_2B_TRAIN_FRAMES:
        px = frames[fid]['px']
        train[fid] = {w: (VL.resample_labels(sbr.astype(np.uint8), px).astype(bool), VL.resample_labels(tgt, px))
                      for w, (sbr, tgt) in native[fid].items()}
    return {'native_grid': CA.compute_brush_manipulation_stats(native, base_width=H1_2B_BASE_WIDTH),
            'training_grid': {**CA.compute_brush_manipulation_stats(train, base_width=H1_2B_BASE_WIDTH),
                              'px_nm': VL.TARGET_PX_NM},
            'scope': f'{len(H1_2B_TRAIN_FRAMES)} F0 training frames, pooled; synthetic brush + eroded_rim_255 target',
            'mechanism_note': 'erode_brush_core keeps core_P near the midline while brush width mainly moves the '
                              'excluded rim, the unlabelled U boundary, bg0 (>= 450 nm from the brush) and the '
                              '0.10*w jitter; descriptive only, never a decision input'}


def reserved_mask_check(models: Mapping[int, dict], cal: Mapping[int, dict], eval_fids: Sequence[str]) -> dict:
    """DEC-41c.1: per-width ``pred_fg_frac`` + binary-mask disagreement / IoU vs the base width on the evaluation
    frames, from the saved H1-2b float32 eval logits at each width's own ``cal[w]['logit_thr']`` (0 GPU-h)."""
    ws = sorted(models)
    if not ws:
        return {'status': 'NOT_RUN', 'reason': 'no H1-2b width model finished'}
    per = {}
    for fid in sorted(eval_fids):
        masks = {w: _load_logit(models[w]['eval_logits'][fid]) >= float(cal[w]['logit_thr']) for w in ws}
        per[fid] = CA.compute_mask_disagreement(masks, base_width=H1_2B_BASE_WIDTH)
    return {'status': 'COMPLETED', **CA.summarize_mask_disagreement(per),
            'logit_thr_by_width': {f'{w:g}': float(cal[w]['logit_thr']) for w in ws}}


# ================================================================================================ figures ==
def _square(rgb: np.ndarray, r: float, c: float, color, half: int = 1) -> None:
    h, w = rgb.shape[:2]
    ri, ci = int(round(r)), int(round(c))
    rgb[max(0, ri - half):min(h, ri + half + 1), max(0, ci - half):min(w, ci + half + 1)] = color


def _line(rgb: np.ndarray, a, b, color) -> None:
    n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1]))) + 2
    for t in np.linspace(0.0, 1.0, n):
        _square(rgb, a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), color, 0)


def _scale_bar(rgb: np.ndarray, nm_per_pix: float, bar_nm: float) -> int:
    """Burn a white ``bar_nm`` scale bar (black outline) into the lower-left corner; returns its length in pixels."""
    h, w = rgb.shape[:2]
    n = int(max(2, min(round(bar_nm / nm_per_pix), w - 24)))
    th = max(3, h // 90)
    r1, c0 = h - 12, 12
    r0 = r1 - th
    rgb[r0 - 2:r1 + 2, c0 - 2:c0 + n + 2] = (0, 0, 0)
    rgb[r0:r1, c0:c0 + n] = (255, 255, 255)
    return n


def _site_overlay_rgb(img: np.ndarray, sites, px: float, step: int = 2, mask: np.ndarray | None = None) -> np.ndarray:
    rgb = S3.gray_u8(img[::step, ::step])
    if mask is not None:
        rgb[S3.contour(mask[::step, ::step], 1)] = PRED_COLOR
    for s in sites:
        _square(rgb, s['pts_rc'][0] / step, s['pts_rc'][1] / step, SITE_COLORS[s['site_class']], 1)
    _scale_bar(rgb, px * step, OVERVIEW_BAR_NM)
    return rgb


def fig_site_map(path: Path, img: np.ndarray, sites, px: float, step: int = 2) -> dict:
    return CA.write_png_stripped(path, _site_overlay_rgb(img, sites, px, step))


def _gap_crop_rgb(img: np.ndarray, mask: np.ndarray, gaps, px: float, half: int = 192, up: int = 2,
                  prefer: Sequence[str] = ('G_candidate',)) -> tuple[np.ndarray, dict]:
    if gaps:
        g = max(gaps, key=lambda q: (*(q['gap_class'] == p for p in prefer), q['sep_nm']))
        cr, cc = (int(round(v)) for v in g['mid_rc'])
    else:
        g = None
        rr, cc_ = np.nonzero(mask) if mask.any() else (np.array([img.shape[0] // 2]), np.array([img.shape[1] // 2]))
        cr, cc = int(np.median(rr)), int(np.median(cc_))
    h, w = img.shape
    r0, c0 = int(np.clip(cr - half, 0, h - 2 * half)), int(np.clip(cc - half, 0, w - 2 * half))
    sl = (slice(r0, r0 + 2 * half), slice(c0, c0 + 2 * half))
    rgb = S3.tint(S3.gray_u8(img[sl]), mask[sl], PRED_COLOR, 0.35)
    shown: dict[str, int] = {}
    for q in gaps:
        a = (q['a_rc'][0] - r0, q['a_rc'][1] - c0)
        b = (q['b_rc'][0] - r0, q['b_rc'][1] - c0)
        if all(0 <= v < 2 * half for v in (*a, *b)):
            col = GAP_COLORS[q['gap_class']]
            _line(rgb, a, b, col)
            _square(rgb, *a, col, 2)
            _square(rgb, *b, col, 2)
            shown[q['gap_class']] = shown.get(q['gap_class'], 0) + 1
    rgb = np.repeat(np.repeat(rgb, up, 0), up, 1)
    _scale_bar(rgb, px / up, CROP_BAR_NM)
    return rgb, {'crop_rc': [r0, c0, r0 + 2 * half, c0 + 2 * half], 'gap_class': g['gap_class'] if g else None,
                 'gap_sep_nm': g['sep_nm'] if g else None, 'gap_classes_in_crop': dict(sorted(shown.items())),
                 'scale_bar_nm': CROP_BAR_NM}


def fig_gap_crop(path: Path, img: np.ndarray, mask: np.ndarray, gaps, px: float) -> tuple[dict, dict]:
    rgb, meta = _gap_crop_rgb(img, mask, gaps, px)
    return CA.write_png_stripped(path, rgb), meta


def fig_c2_morph(path: Path, img: np.ndarray, mask: np.ndarray, sites, px: float, step: int = 2) -> dict:
    return CA.write_png_stripped(path, _site_overlay_rgb(img, sites, px, step, mask))


# ---- judge-facing Figure 2b panels (matplotlib Agg -> RGB array -> write_png_stripped; no dev-milestone strings) --
OVERVIEW_BAR_NM = 1000.0
CROP_BAR_NM = 200.0
FIG_DPI = 150
FIG_CREDIT = 'Os80_IIb (CC-BY-4.0)'
TAU_STYLE = {'tau_rail': ('#1f5fa8', 'o'), 'tau_densa': ('#c0392b', 's')}
ABSTAIN_EXAMPLE_CLASSES = ('M_dual', 'M_grazing', 'X_collagen', 'M_low_contrast_or_unmeasurable')
_BANNED_FIG_TEXT = ('RD-M',)


def _plt():
    import matplotlib
    matplotlib.use('Agg', force=True)
    import matplotlib.pyplot as plt
    return plt


def _fig_rgb(fig) -> np.ndarray:
    """Agg render to an RGB array; refuses any figure text carrying a dev-milestone string."""
    from matplotlib.text import Text
    plt = _plt()
    texts = [t.get_text() for t in fig.findobj(Text)]
    bad = [t for t in texts if any(b in t for b in _BANNED_FIG_TEXT)]
    if bad:
        plt.close(fig)
        raise RuntimeError(f'judge-facing figure text carries dev-milestone strings: {bad}')
    fig.canvas.draw()
    rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return rgb


def _credit(fig, extra: str = '') -> None:
    fig.text(0.995, 0.005, f'Data: {FIG_CREDIT}' + (f'  |  {extra}' if extra else ''), ha='right', va='bottom',
             fontsize=7, color='#555555')


def _q(v: Sequence[float]) -> dict[str, Any] | None:
    a = np.asarray([float(x) for x in v if x is not None and math.isfinite(float(x))], float)
    if not a.size:
        return None
    q1, med, q3 = np.percentile(a, [25, 50, 75])
    return {'q1': float(q1), 'median': float(med), 'q3': float(q3), 'n': int(a.size),
            'aggregate_ok': bool(a.size >= CA.MIN_SITES_FOR_AGG)}


def _tier_groups(recs: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for r in recs:
        key = CA.format_tier_key(float(r['px_nm']))
        g = out.setdefault(key, {'px_nm': float(r['px_nm']), 'frames': set(), 'tau_rail': [], 'tau_densa': [],
                                 'n_sites': 0, 'x_tier_sites': 0})
        g['frames'].add(r['frame_id'])
        for s in r['sites']:
            g['n_sites'] += 1
            g['x_tier_sites'] += int(s['site_class'] == 'X_tier')
            if s['site_class'] == 'M_dual':
                for k in ('tau_rail', 'tau_densa'):
                    if s.get(f'{k}_nm') is not None:
                        g[k].append(float(s[f'{k}_nm']))
    return dict(sorted(out.items(), key=lambda kv: kv[1]['px_nm']))


def _eval_label(smoke: bool, short: bool = False) -> str:
    if smoke:
        return 'Smoke stand-in' if short else 'Smoke stand-in (dev frames)'
    return 'Reserved Pool'


def _legend(ax, **kw) -> None:
    if ax.get_legend_handles_labels()[0]:
        ax.legend(**kw)


def panel_width_by_tier(summary: Mapping[str, Any], site_recs: Mapping[str, list], smoke: bool) -> tuple[np.ndarray, dict]:
    plt = _plt()
    ev = _eval_label(smoke, short=True)
    cats: list[tuple[str, dict | None, str]] = []      # (label, {'tau_rail': q, 'tau_densa': q} | None, note)

    def add_group(prefix: str, recs: Sequence[Mapping[str, Any]]) -> None:
        tg = _tier_groups(recs)
        live = {k: g for k, g in tg.items() if float(k) < CA.X_TIER_MIN_NM_PER_PX}
        cats.append((f'{prefix}\npooled', {k: _q([v for g in live.values() for v in g[k]])
                                           for k in ('tau_rail', 'tau_densa')}, ''))
        for k, g in live.items():
            cats.append((f'{prefix}\n{float(k):.2f} nm/px', {t: _q(g[t]) for t in ('tau_rail', 'tau_densa')},
                         f'{len(g["frames"])} frame(s)'))
        for k, g in tg.items():
            if float(k) >= CA.X_TIER_MIN_NM_PER_PX:
                cats.append((f'{prefix}\n{float(k):.2f} nm/px', None, f'{g["x_tier_sites"]}/{g["n_sites"]} X_tier'))

    add_group('Dev CV', site_recs['dev'])
    add_group(ev, site_recs['reserved'])
    if not any(c[1] is None and '15.61' in c[0] for c in cats):
        cats.append(('Dev\n15.61 nm/px', None, 'detection-only frame' + (' (not loaded in smoke)' if smoke else '')))
    fig, ax = plt.subplots(figsize=(max(9.0, 1.25 * len(cats) + 2), 5.6), dpi=FIG_DPI)
    plotted = {}
    for i, (lab, qs, note) in enumerate(cats):
        if qs is None:
            ax.axvspan(i - 0.45, i + 0.45, color='#e6e6e6', zorder=0)
            ax.text(i, 0.5, f'X_tier excluded\n(< 2 px w_sharp)\n{note}', transform=ax.get_xaxis_transform(),
                    ha='center', va='center', rotation=90, fontsize=8, color='#444444')
            continue
        if all(qs[t] is None for t in ('tau_rail', 'tau_densa')):
            ax.text(i, 0.5, 'no M_dual sites\n(no width reported)', transform=ax.get_xaxis_transform(),
                    ha='center', va='center', fontsize=8, color='#444444')
        for j, t in enumerate(('tau_rail', 'tau_densa')):
            q = qs[t]
            if q is None:
                continue
            col, mk = TAU_STYLE[t]
            x = i + (-0.14 if j == 0 else 0.14)
            ax.errorbar([x], [q['median']], yerr=[[q['median'] - q['q1']], [q['q3'] - q['median']]], fmt=mk,
                        color=col, mfc=col if q['aggregate_ok'] else 'white', ms=7, capsize=4, lw=1.6,
                        label=t if t not in plotted else None)
            plotted[t] = True
            ax.text(x, q['q3'], f' n={q["n"]}', fontsize=7, color=col, rotation=90, va='bottom', ha='center')
        if note:
            ax.text(i, 0.02, note, transform=ax.get_xaxis_transform(), ha='center', fontsize=7, color='#555555')
    n_dev = sum(1 for c in cats if c[0].startswith('Dev CV'))
    ax.axvline(n_dev - 0.5, color='#999999', lw=0.8, ls=':')
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels([c[0] for c in cats], fontsize=8)
    ax.set_xlim(-0.6, len(cats) - 0.4)
    ax.set_ylabel('M_dual apparent 2D width (nm)')
    ax.set_title('Apparent 2D Width by Pixel-Size Tier (median, IQR whiskers; hollow = n < 30 sites, descriptive)',
                 fontsize=10)
    ax.grid(axis='y', alpha=0.3)
    _legend(ax, loc='upper right', fontsize=8, frameon=False)
    _credit(fig, 'apparent 2D width, never physical thickness')
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    meta = {'categories': [{'label': c[0].replace('\n', ' '), 'excluded': c[1] is None, 'note': c[2],
                            **({k: c[1][k] for k in ('tau_rail', 'tau_densa')} if c[1] else {})} for c in cats]}
    return _fig_rgb(fig), meta


def _pick_site(sites, cls: str, shape, margin: int):
    h, w = shape
    c = [s for s in sites if s['site_class'] == cls and margin <= s['pts_rc'][0] < h - margin
         and margin <= s['pts_rc'][1] < w - margin]
    return c[len(c) // 2] if c else None


def _site_crop(img: np.ndarray, s: Mapping[str, Any] | None, px: float, half: int = 96, up: int = 2) -> np.ndarray:
    if s is None:
        rgb = np.full((2 * half * up, 2 * half * up, 3), 235, np.uint8)
        return rgb
    r, c = (int(round(v)) for v in s['pts_rc'])
    sl = (slice(r - half, r + half), slice(c - half, c + half))
    rgb = S3.gray_u8(img[sl])
    col = SITE_COLORS[s['site_class']]
    nrm = np.asarray(s['normals'], float)
    L = CA.PROFILE_HALF_NM / px
    a = (half - L * nrm[0], half - L * nrm[1])
    b = (half + L * nrm[0], half + L * nrm[1])
    rgb = np.repeat(np.repeat(rgb, up, 0), up, 1)
    a, b = (a[0] * up, a[1] * up), (b[0] * up, b[1] * up)
    _line(rgb, (a[0] + 1, a[1] + 1), (b[0] + 1, b[1] + 1), (0, 0, 0))
    _line(rgb, a, b, col)
    _square(rgb, half * up, half * up, (0, 0, 0), 4)
    _square(rgb, half * up, half * up, col, 3)
    _scale_bar(rgb, px / up, CROP_BAR_NM)
    return rgb


def panel_abstained_examples(summary: Mapping[str, Any], fid: str, img: np.ndarray, px: float, sites,
                             source: str, smoke: bool) -> tuple[np.ndarray, dict]:
    plt = _plt()
    half = 96
    margin = int(math.ceil(max(half, CA.PROFILE_HALF_NM / px))) + 2
    picks = {c: _pick_site(sites, c, img.shape, margin) for c in ABSTAIN_EXAMPLE_CLASSES}
    fig = plt.figure(figsize=(15.5, 7.2), dpi=FIG_DPI)
    outer = fig.add_gridspec(1, 2, width_ratios=(2.0, 1.9), wspace=0.42, left=0.02, right=0.97)
    gs = outer[0, 0].subgridspec(2, 2, wspace=0.08, hspace=0.18)
    for k, cls in enumerate(ABSTAIN_EXAMPLE_CLASSES):
        ax = fig.add_subplot(gs[k // 2, k % 2])
        crop = _site_crop(img, picks[cls], px, half)
        ax.imshow(crop, interpolation='nearest')
        ax.set_xticks([])
        ax.set_yticks([])
        n_cls = sum(1 for s in sites if s['site_class'] == cls)
        role = 'measured' if cls == 'M_dual' else 'abstained'
        ax.set_title(f'{cls}\n({role}; {n_cls} sites)', fontsize=9, color='black')
        for sp_ in ax.spines.values():
            sp_.set_edgecolor(np.asarray(SITE_COLORS[cls]) / 255.0 if cls != 'M_low_contrast_or_unmeasurable'
                              else '#888888')
            sp_.set_linewidth(3)
        if picks[cls] is None:
            ax.text(0.5, 0.5, 'no site of this class\nin this frame', transform=ax.transAxes, ha='center',
                    va='center', fontsize=9, color='#444444')
        else:
            ax.text(12, crop.shape[0] - 22, f'{CROP_BAR_NM:.0f} nm', color='white', fontsize=8, va='bottom',
                    fontweight='bold')
    fig.text(0.02, 0.965, f'{fid} native crops ({px:.2f} nm/px, 2x nearest), 50 nm-wide profile line along the '
                          f'site normal; {source}', fontsize=8, color='#333333')
    ax = fig.add_subplot(outer[0, 1])
    classes = list(CA.SITE_CLASSES)
    dev = summary['site_taxonomy']
    res = summary['reserved_c2_ensemble']['site_taxonomy']
    y = np.arange(len(classes))
    hgt = 0.38
    for off, blk, lab, col in ((-hgt / 2, dev, f'Dev CV (n = {dev["n_total_sites"]} sites)', '#4c72b0'),
                               (hgt / 2, res, f'{_eval_label(smoke)} C2 ensemble (n = {res["n_total_sites"]} sites)',
                                '#dd8452')):
        v = [float(blk['site_fractions'][c]) for c in classes]
        ax.barh(y + off, v, height=hgt, color=col, label=lab)
        for yy, vv in zip(y + off, v):
            ax.text(vv + 0.005, yy, f'{100 * vv:.1f}%', va='center', fontsize=7)
    ax.set_yticks(y)
    ax.set_yticklabels(classes, fontsize=8)
    for tl, c in zip(ax.get_yticklabels(), classes):
        if c == 'M_dual':
            tl.set_fontweight('bold')
    ax.invert_yaxis()
    ax.set_xlabel('fraction of morphometry sites')
    ax.set_xlim(0, max(0.05, max(float(dev['site_fractions'][c]) for c in classes),
                       max(float(res['site_fractions'][c]) for c in classes)) * 1.18)
    ax.set_title('7-Class Site Taxonomy (only M_dual sites carry a width)', fontsize=10)
    ax.legend(loc='lower right', fontsize=8, frameon=False)
    ax.grid(axis='x', alpha=0.3)
    _credit(fig)
    meta = {'frame_id': fid, 'examples': {c: (None if s is None else {'pts_rc': [float(v) for v in s['pts_rc']],
                                                                      'tau_rail_nm': s.get('tau_rail_nm'),
                                                                      'tau_densa_nm': s.get('tau_densa_nm')})
                                          for c, s in picks.items()},
            'scale_bar_nm': CROP_BAR_NM}
    return _fig_rgb(fig), meta


def panel_stroke_concordance(summary: Mapping[str, Any]) -> tuple[np.ndarray, dict]:
    plt = _plt()
    sc = summary['stroke_concordance']
    per = sc.get('per_frame_seed') or {}
    frames = sorted({k.rsplit('_', 2)[0] for k in per})
    cmap = plt.get_cmap('tab10')
    fig, ax = plt.subplots(figsize=(8.6, 5.6), dpi=FIG_DPI)
    ax.axhline(0.0, color='#777777', lw=0.9, ls='--')
    for i, t in enumerate(('tau_rail', 'tau_densa')):
        col, mk = TAU_STYLE[t]
        for k, v in sorted(per.items()):
            b = (v.get(t) or {}).get('median_signed_bias_nm')
            if b is None:
                continue
            fid = k.rsplit('_', 2)[0]
            fi = frames.index(fid)
            x = i - 0.28 + 0.56 * (fi + 0.5) / max(len(frames), 1)
            ax.plot([x], [b], marker='.', ls='none', color=cmap(fi % 10), ms=7, alpha=0.8,
                    label=fid if i == 0 and k == min(kk for kk in per if kk.startswith(fid + '_')) else None)
        p = sc[t]
        if p.get('median_signed_bias_nm') is None:
            ax.text(i, 0.5, 'no matched M_dual sites', transform=ax.get_xaxis_transform(), ha='center')
            continue
        med, mad, iqr = float(p['median_signed_bias_nm']), float(p['mad_nm']), float(p['iqr_nm'])
        ax.errorbar([i + 0.36], [med], yerr=[[mad], [mad]], fmt=mk, color=col, ms=9, capsize=6, lw=2.2,
                    label=f'{t} pooled median +/- MAD')
        ax.text(i + 0.44, med, f'median {med:+.1f} nm\nMAD {mad:.1f} nm\nIQR {iqr:.1f} nm\nn = {p["n_matched"]}',
                va='center', fontsize=8, color=col)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['tau_rail', 'tau_densa'])
    ax.set_xlim(-0.45, 1.95)
    ax.set_ylabel('automated - raw brush apparent 2D width (nm)')
    ax.set_title('Manual-vs-Automated Stroke Concordance (Dev CV, M_dual sites)\n'
                 'dots: per frame x seed median signed bias', fontsize=10)
    ax.grid(axis='y', alpha=0.3)
    _legend(ax, loc='upper left', fontsize=7, frameon=False, ncol=2)
    _credit(fig, 'descriptive; manual brush edges jitter')
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    return _fig_rgb(fig), {t: sc[t] for t in ('tau_rail', 'tau_densa')}


def panel_gaps_and_continuity(summary: Mapping[str, Any], fid: str, crop: np.ndarray, crop_meta: Mapping[str, Any],
                              px: float, smoke: bool) -> tuple[np.ndarray, dict]:
    plt = _plt()
    from matplotlib.patches import Patch
    ev = _eval_label(smoke, short=True)
    rc = summary['reserved_c2_ensemble']
    rows = [('Dev CV fold_cal', summary['continuity']), ('Dev CV fixed_p05', summary['continuity_fixed_p05']),
            (f'{ev} frozen', rc['continuity']), (f'{ev} median', rc['sensitivity_median']['continuity']),
            (f'{ev} fixed_p05', summary['reserved_fixed_p05_bracket']['pooled'])]
    fig = plt.figure(figsize=(15.0, 6.4), dpi=FIG_DPI)
    gs = fig.add_gridspec(1, 2, width_ratios=(1.25, 1), wspace=0.12)
    ax = fig.add_subplot(gs[0, 0])
    cols = ['#4c72b0', '#8fa9d6', '#dd8452', '#e8a87c', '#f2cfb0']
    for i, ((lab, c), col) in enumerate(zip(rows, cols)):
        lo, hi = c.get('C_lo'), c.get('C_hi')
        if lo is None or hi is None:
            ax.text(0.5, i, 'NA (L_eval = 0)', ha='center', va='center', fontsize=8)
            continue
        ax.plot([lo, hi], [i, i], color=col, lw=6, solid_capstyle='butt')
        ax.plot([lo, lo], [i - 0.22, i + 0.22], color='black', lw=1.2)
        ax.plot([hi, hi], [i - 0.22, i + 0.22], color='black', lw=1.2)
        ax.text(hi + 0.01, i, f'[{lo:.3f}, {hi:.3f}]', va='center', fontsize=8)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.15)
    ax.set_xlabel('continuity fraction  [C_lo, C_hi] = [L_res, L_res + L_grazing + L_fade + L_other] / L_eval')
    ax.set_title('Membrane Continuity Interval', fontsize=10)
    ax.grid(axis='x', alpha=0.3)
    nb_dev = int(summary['no_silent_bridge']['bridge_px_added_to_L_res'])
    nb_res = int(rc['no_silent_bridge']['bridge_px_added_to_L_res'])
    ax.text(0.02, 0.02, f'no_silent_bridge: {nb_dev + nb_res} bridge px in L_res\n'
                        '(fixed_p05 layer is diagnostic only, never merged)', transform=ax.transAxes, fontsize=8,
            va='bottom', bbox={'boxstyle': 'round', 'fc': '#f4f4f4', 'ec': '#999999'})
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(crop, interpolation='nearest')
    ax2.set_xticks([])
    ax2.set_yticks([])
    ax2.text(12, crop.shape[0] - 24, f'{CROP_BAR_NM:.0f} nm', color='white', fontsize=8, fontweight='bold',
             va='bottom')
    ax2.set_title(f'{fid} gap crop ({px:.2f} nm/px, 2x nearest): >= 25 nm gap chords by class', fontsize=9)
    handles = [Patch(color=np.asarray(PRED_COLOR) / 255.0, alpha=0.5, label='predicted membrane (tint)')]
    handles += [Patch(facecolor=np.asarray(GAP_COLORS[k]) / 255.0, edgecolor='#555555',
                      label=f'{k} ({(crop_meta.get("gap_classes_in_crop") or {}).get(k, 0)} in crop)')
                for k in CA.GAP_CLASSES]
    ax2.legend(handles=handles, loc='upper left', bbox_to_anchor=(1.01, 1.0), fontsize=7, frameon=False)
    _credit(fig)
    fig.subplots_adjust(left=0.15, right=0.86, bottom=0.11, top=0.92)
    meta = {'intervals': {r[0]: [r[1].get('C_lo'), r[1].get('C_hi')] for r in rows},
            'bridge_px_in_L_res': nb_dev + nb_res, 'crop': dict(crop_meta), 'frame_id': fid}
    return _fig_rgb(fig), meta


def panel_h1_2b(summary: Mapping[str, Any], smoke: bool) -> tuple[np.ndarray, dict]:
    plt = _plt()
    h = summary['h1_2b']
    audits = h.get('audits') or {}
    widths = [float(w) for w in (h.get('widths_trained') or [])]
    cmap = plt.get_cmap('tab10')
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.4), dpi=FIG_DPI, sharey=True)
    base = None
    meta: dict[str, Any] = {'per_frame': {}}
    for ax, t in zip(axes, ('tau_rail', 'tau_densa')):
        ax.axhspan(-CA.H1_2B_MAX_SHIFT_NM, CA.H1_2B_MAX_SHIFT_NM, color='#eaf4ea', zorder=0)
        for yv in (-CA.H1_2B_MAX_SHIFT_NM, CA.H1_2B_MAX_SHIFT_NM):
            ax.axhline(yv, color='#2e7d32', ls='--', lw=1.2)
        ax.axhline(0.0, color='#999999', lw=0.8)
        for i, (fid, a) in enumerate(sorted(audits.items())):
            base = float(a['base_width_nm'])
            pw = (a.get(t) or {}).get('per_width_median_nm')
            if not pw:
                meta['per_frame'].setdefault(fid, {})[t] = None
                continue
            ws = sorted(pw, key=float)
            b0 = float(pw[f'{base:g}'])
            ys = [float(pw[w]) - b0 for w in ws]
            rng = float(a[t]['width_shift_nm'])
            ax.plot([float(w) for w in ws], ys, marker='o', color=cmap(i % 10), lw=1.4, ms=5,
                    label=f'{fid} (range {rng:.2f} nm, n = {a["n_common"]})')
            meta['per_frame'].setdefault(fid, {})[t] = {'shift_vs_base_nm': dict(zip(ws, ys)), 'range_nm': rng,
                                                        'n_common': a['n_common']}
        if not any(meta['per_frame'].get(f, {}).get(t) for f in audits):
            ax.text(0.5, 0.5, 'no common M_dual sites matched at every width', transform=ax.transAxes,
                    ha='center', va='center', fontsize=9, color='#444444')
        st = (h.get(t) or {}).get('status')
        ax.set_title(f'{t}: status {st}', fontsize=10)
        ax.set_xlabel('synthetic brush width (nm)')
        if widths:
            ax.set_xticks(widths)
        ax.grid(alpha=0.3)
        _legend(ax, loc='lower left', fontsize=7, frameon=False)
    axes[0].set_ylabel(f'per-frame median apparent-width shift vs {base:g} nm brush (nm)' if base is not None
                       else 'per-frame median apparent-width shift (nm)')
    lim = max([CA.H1_2B_MAX_SHIFT_NM * 1.6] + [abs(v) for d in meta['per_frame'].values() for b in d.values() if b
                                               for v in b['shift_vs_base_nm'].values()])
    axes[0].set_ylim(-lim * 1.1, lim * 1.1)
    wtxt = ', '.join(f'{w:g}' for w in widths) or 'none'
    fig.suptitle(f'H1-2b {"Width Sweep (smoke: tested widths " + wtxt + " nm)" if smoke else "5-Width Sweep (" + wtxt + " nm)"}'
                 f' - overall {h.get("status")}; bar: unrounded +/-{CA.H1_2B_MAX_SHIFT_NM:.1f} nm (dashed); '
                 f'human blind lock {h.get("human_blind_lock_status")}', fontsize=10)
    _credit(fig, f'{_eval_label(smoke)}; pass rule: per-frame max-min median <= {CA.H1_2B_MAX_SHIFT_NM:.1f} nm, '
                 f'k_min {h.get("k_min")}')
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    meta.update(status=h.get('status'), widths_nm=widths, base_width_nm=base,
                human_blind_lock_status=h.get('human_blind_lock_status'))
    return _fig_rgb(fig), meta


def _figure_frames(dev_fids: Sequence[str], eval_fids: Sequence[str]) -> dict[str, str | None]:
    dev = sorted(f for f in dev_fids if f != DET05)
    ev = sorted(eval_fids)
    return {'site': 'Os80_IIb_26' if 'Os80_IIb_26' in dev else dev[0],
            'abstain': next((f for f in ('Os80_IIb_26', 'Os80_IIb_39') if f in dev), dev[0]),
            'gap': 'Os80_IIb_39' if 'Os80_IIb_39' in dev else dev[-1],
            'eval': ('Os80_IIb_25' if 'Os80_IIb_25' in ev else ev[-1]) if ev else None}


def export_figures(fig_dir: Path, runs_dir: Path, summary: Mapping[str, Any], dev_recs, site_recs: Mapping[str, list],
                   eval_frozen: Mapping[str, Mapping[str, Any]], smoke: bool) -> dict:
    """Shared renderer for ``main()`` and ``--export-figures-only``: 3 spatial overlays + the 5 Figure 2b panels, all
    driven by the summary dict, the saved morph JSONs and the saved logits (no GPU); every PNG goes through
    ``write_png_stripped`` (IHDR / IDAT / IEND only, ``img.info == {}``)."""
    figs: dict[str, Any] = {}
    pick = _figure_frames([r['frame_id'] for r in dev_recs], list(eval_frozen))
    fig_dir.mkdir(parents=True, exist_ok=True)

    def dev_full(fid):
        r = sorted((x for x in dev_recs if x['frame_id'] == fid), key=lambda x: (x['seed'] != 42, x['seed']))[0]
        p = runs_dir / 'morph' / 'dev' / f'{fid}_{r["fold"]}_s{r["seed"]}.json'
        return r, json.loads(p.read_text(encoding='utf-8'))

    legend_sites = {k: list(v) for k, v in SITE_COLORS.items()}
    site_fid = pick['site']
    r, full = dev_full(site_fid)
    f = _G['frames'][site_fid]
    name = f'dev_{site_fid[-2:]}_7class_site_map.png'
    figs[name] = {**fig_site_map(fig_dir / name, f['img'], full['morph']['sites'], f['px']), 'frame_id': site_fid,
                  'source': f'C2 OOF {r["fold"]} s{r["seed"]} at fold_cal (logit >= {r["thr_logit"]:.6f})',
                  'content': '2x-downsampled grey + one square per morphometry site coloured by its 7-class label',
                  'scale_bar_nm': OVERVIEW_BAR_NM, 'legend': legend_sites}
    gap_fid = pick['gap']
    rg, gfull = dev_full(gap_fid)
    gf = _G['frames'][gap_fid]
    gmask = _oof_logits(gap_fid, rg['fold'], rg['seed']) >= rg['thr_logit']
    name = f'dev_{gap_fid[-2:]}_gap_continuity_crop.png'
    rec, meta = fig_gap_crop(fig_dir / name, gf['img'], gmask, gfull['gaps']['gaps'], gf['px'])
    figs[name] = {**rec, **meta, 'frame_id': gap_fid,
                  'source': f'C2 OOF {rg["fold"]} s{rg["seed"]} at fold_cal', 'content': 'native crop (2x nearest '
                  'upscale): fold_cal mask tint + >= 25 nm gap chords / endpoints coloured by their 6-class label',
                  'legend': {'prediction': list(PRED_COLOR), **{k: list(v) for k, v in GAP_COLORS.items()}}}
    rfid = pick['eval']
    if rfid is not None:
        e = eval_frozen[rfid]
        efull = json.loads((REPO / e['morph_path']).read_text(encoding='utf-8'))
        ef = _G['eval_frames'][rfid]
        m = _load_logit(e['zpath']) >= e['thr_logit']
        name = f'{"smoke" if smoke else "reserved"}_{rfid[-2:]}_c2_morphometry.png'
        figs[name] = {**fig_c2_morph(fig_dir / name, ef['img'], m, efull['morph']['sites'], ef['px']),
                      'frame_id': rfid,
                      'source': ('smoke stand-in (F0 validation frame), C2 F0_s42' if smoke else
                                 f'frozen 12-checkpoint C2 ensemble at logit >= {FROZEN_ENSEMBLE_LOGIT_THR}'),
                      'content': '2x-downsampled grey + mask contour + 7-class site squares',
                      'scale_bar_nm': OVERVIEW_BAR_NM,
                      'legend': {'prediction_contour': list(PRED_COLOR), **legend_sites}}

    # ---- Figure 2b panels ----
    rgb, meta = panel_width_by_tier(summary, site_recs, smoke)
    figs['fig2b_a_width_by_tier.png'] = {**CA.write_png_stripped(fig_dir / 'fig2b_a_width_by_tier.png', rgb),
                                         'frame_id': None, 'panel': '2b-a', 'meta': meta,
                                         'content': 'pooled and per-tier M_dual apparent 2D width (tau_rail, '
                                                    'tau_densa): median + IQR whiskers; X_tier tiers annotated'}
    af = pick['abstain']
    ra, afull = (r, full) if af == site_fid else dev_full(af)
    fa = _G['frames'][af]
    rgb, meta = panel_abstained_examples(summary, af, fa['img'], fa['px'], afull['morph']['sites'],
                                         f'dev CV fold {ra["fold"]} seed {ra["seed"]} at fold_cal', smoke)
    figs['fig2b_b_abstained_examples.png'] = {**CA.write_png_stripped(fig_dir / 'fig2b_b_abstained_examples.png', rgb),
                                              'frame_id': af, 'panel': '2b-b', 'meta': meta,
                                              'content': 'native site crops (M_dual vs abstained classes) + 7-class '
                                                         'site fractions, dev CV vs evaluation C2 ensemble'}
    rgb, meta = panel_stroke_concordance(summary)
    figs['fig2b_c_stroke_concordance.png'] = {**CA.write_png_stripped(fig_dir / 'fig2b_c_stroke_concordance.png', rgb),
                                              'frame_id': None, 'panel': '2b-c', 'meta': meta,
                                              'content': 'automated - raw brush apparent width: pooled median signed '
                                                         'bias +/- MAD, IQR, per frame x seed markers'}
    crop, cmeta = _gap_crop_rgb(gf['img'], gmask, gfull['gaps']['gaps'], gf['px'], prefer=('G_candidate', 'G_fade'))
    rgb, meta = panel_gaps_and_continuity(summary, gap_fid, crop, cmeta, gf['px'], smoke)
    figs['fig2b_d_gaps_and_continuity.png'] = {
        **CA.write_png_stripped(fig_dir / 'fig2b_d_gaps_and_continuity.png', rgb), 'frame_id': gap_fid,
        'panel': '2b-d', 'meta': meta, 'content': '[C_lo, C_hi] brackets (dev fold_cal / fixed_p05, evaluation '
                                                  'frozen / median / fixed_p05) + candidate / fade gap crop'}
    rgb, meta = panel_h1_2b(summary, smoke)
    figs['fig2b_e_h1_2b_5width_shift.png'] = {
        **CA.write_png_stripped(fig_dir / 'fig2b_e_h1_2b_5width_shift.png', rgb), 'frame_id': None, 'panel': '2b-e',
        'meta': meta, 'content': 'per-frame median tau_rail / tau_densa apparent-width shift vs the base brush width '
                                 'against the unrounded +/-5.0 nm bar'}
    # Addendum #12 / F-06 (dev only, post-hoc descriptive): archived dev_grazing_diagnostic.json or the saved dev sites
    diag = load_or_compute_dev_grazing_diagnostic(runs_dir, summary, smoke)
    if diag is not None:
        figs[DIAG_FIG] = diag_figure_record(fig_dir, diag)
    man = {'figures': figs, 'credit': DATASET_ATTRIBUTION, 'credit_short': FIG_CREDIT, 'metadata_stripped': True,
           'banners': 0, 'png_chunks': ['IHDR', 'IDAT', 'IEND'], 'writer': 'correspondence_audit.write_png_stripped',
           'renderer': 'matplotlib Agg -> RGB array -> write_png_stripped (panels); numpy pixel composition '
                       '(overlays)', 'dev_milestone_strings_in_figure_text': 0, 'smoke': bool(smoke),
           'claim_ceiling': CA.DEC39_CLAIM_CEILING}
    write_json(fig_dir / 'manifest.json', man)
    return {'dir': rel(fig_dir), 'manifest': rel(fig_dir / 'manifest.json'),
            'files': {k: {'sha256': v['sha256'], 'frame_id': v['frame_id']} for k, v in figs.items()}}


def site_records(recs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """``{frame_id, px_nm, sites}`` per mask from compact (``sites_min``) or full (``sites``) morph records."""
    out = []
    for r in recs:
        m = r['morph']
        sites = m['sites_min'] if 'sites_min' in m else _sites_min(m['sites'])
        out.append({'frame_id': r['frame_id'], 'px_nm': float(r['px_nm']), 'sites': sites})
    return out


def run_export_figures_only(args, argv) -> int:
    """Re-render every figure from an existing ``summary_m4.json`` + saved morph JSONs / logits. 0 GPU-h; never
    writes ``summary_m4.json`` or the GPU ledger; reserved frames only after a verified freeze manifest (non-smoke)."""
    t0 = time.time()
    smoke = bool(args.smoke)
    if smoke and args.out:
        raise SystemExit('--smoke never writes bench/results: drop --out')
    runs_dir = REPO / (args.runs_dir or (SMOKE_RUNS if smoke else RUNS_DIR))
    out_dir = (runs_dir / 'smoke_report') if smoke else REPO / (args.out or OUT_DIR)
    sp_json = out_dir / 'summary_m4.json'
    if not sp_json.is_file():
        raise SystemExit(f'HARD STOP: {rel(sp_json)} missing: run the {"smoke" if smoke else "full"} pass first')
    sum_sha, led_sha = sha_file(sp_json), sha_file(REPO / LEDGER)
    summary = json.loads(sp_json.read_bytes())
    if bool(summary.get('smoke')) != smoke:
        raise SystemExit(f'HARD STOP: {rel(sp_json)} smoke={summary.get("smoke")} but --smoke={smoke}')
    CA.validate_summary_m4(summary)
    sp = M1.verify_split()
    split = sp['split']
    rows = M1.manifest_rows()
    fm = None
    if not smoke:
        m0 = check_m0_thresholds()
        c2in = verify_c2_dev_inputs(split, rows)
        fm = verify_freeze_manifest(REPO / (args.out or OUT_DIR), sp, m0, c2in)
        if (summary.get('freeze_manifest') or {}).get('sha256') != fm['sha256']:
            raise SystemExit('HARD STOP: summary_m4.json was not produced under the current freeze manifest')
    ledger = M4ReadLedger(split, rows, reserved_unlocked=fm is not None, smoke=smoke)
    keep = set(summary['continuity_per_frame_seed'])
    dev_recs = []
    for p in sorted((runs_dir / 'morph' / 'dev').glob('*.json')):
        r = json.loads(p.read_text(encoding='utf-8'))
        if f'{r["frame_id"]}_{r["fold"]}_s{r["seed"]}' in keep or (r['frame_id'] == DET05 and not smoke):
            dev_recs.append(r)
    n_cv = sum(1 for r in dev_recs if r['frame_id'] != DET05)
    if n_cv != len(keep):
        raise SystemExit(f'HARD STOP: {n_cv} saved dev CV morph JSONs != {len(keep)} summary (frame, seed) masks')
    rc = summary['reserved_c2_ensemble']
    eval_frozen = {fid: {'zpath': rc['logits'][fid], 'thr_logit': FROZEN_ENSEMBLE_LOGIT_THR,
                         'morph_path': rel(runs_dir / 'morph' / 'c2_ensemble' / f'{fid}_frozen.json')}
                   for fid in rc['frames']}
    if smoke and set(eval_frozen) & set(RESERVED_EXPECTED):
        raise SystemExit('HARD STOP: smoke summary lists reserved frames')
    eval_recs = [json.loads((REPO / e['morph_path']).read_text(encoding='utf-8')) for e in eval_frozen.values()]
    site_recs = {'dev': site_records(dev_recs), 'reserved': site_records(eval_recs)}
    pick = _figure_frames([r['frame_id'] for r in dev_recs], list(eval_frozen))
    bg_manifest = json.loads((REPO / BG_MANIFEST).read_text(encoding='utf-8'))
    need_dev = {pick['site'], pick['abstain'], pick['gap']} | ({pick['eval']} if smoke and pick['eval'] else set())
    frames = load_dev_frames(ledger, rows, bg_manifest, sorted(need_dev))
    if pick['eval'] is None:
        eval_frames = {}
    elif smoke:
        eval_frames = {pick['eval']: frames[pick['eval']]}
    else:
        eval_frames = load_reserved_frames(ledger, rows, [pick['eval']])
    _G.update(frames=frames, eval_frames=eval_frames)
    fig = export_figures(runs_dir / 'figures', runs_dir, summary, dev_recs, site_recs, eval_frozen, smoke)
    rl = ledger.report()
    if smoke and rl['reserved_frames_read']:
        raise SystemExit('HARD STOP: smoke export opened reserved frames')
    if sha_file(sp_json) != sum_sha or sha_file(REPO / LEDGER) != led_sha:
        raise SystemExit('HARD STOP: --export-figures-only modified summary_m4.json or the GPU ledger')
    old = (summary.get('figures') or {}).get('files') or {}
    same = sorted(k for k, v in fig['files'].items() if (old.get(k) or {}).get('sha256') == v['sha256'])
    log(f'exported {len(fig["files"])} PNGs to {fig["dir"]} (byte-identical to summary record: {len(same)}/'
        f'{len(fig["files"])}); frames read {rl["frames_read"]}; reserved_frames_read {rl["reserved_frames_read"]}; '
        f'summary_m4.json + GPU ledger unchanged; 0 GPU-h; {time.time() - t0:.1f}s')
    return 0


# ============================================== Addendum #12 / F-06: dev-only M_grazing ramp-vs-coherency diagnostic ==
# Post-hoc DESCRIPTIVE only (non-binding B-3 tag, DEC-39 apparent-2D-width ceiling). Inputs are the saved dev CV morph
# JSONs, the saved raw-brush morph JSONs and summary_m4.json (read-only): zero image files, zero reserved frames,
# 0 GPU-h. Never changes summary_m4.json, the freeze manifests, the GPU ledger or the H1-2b verdict.
DIAG_JSON = 'dev_grazing_diagnostic.json'
DIAG_FIG = 'fig2b_f_grazing_ramp_coherency_diag.png'
DIAG_QS = (10, 25, 50, 75, 90)
GRAZING_REASONS = ('broad_ramp_only', 'coherency_only', 'both', 'other')
DIAG_M_CLASSES = ('M_grazing', 'M_low_contrast_or_unmeasurable', 'M_single', 'M_dual')
DIAG_ROLE = ('Addendum #12 / F-06: post-hoc descriptive dev-only diagnostic (non-binding B-3 tag; DEC-39 apparent 2D '
             'width ceiling); 0 GPU-h; zero reserved frames; never changes summary_m4.json, the H1-2b verdict '
             '(UNRESOLVED (INCONCLUSIVE)) or any frozen operating point')
X_TIER_EXPLANATION = ('Pooled dev CV (site_taxonomy) covers only the 8 CV frames x 3 seeds (24 fold_cal masks) at '
                      '3.37705 / 5.510343 nm/px (both < 12.13 nm/px), hence X_tier = 0 there; the tier stratification '
                      'additionally includes the 12 detection-only Os80_IIb_05 masks (4 folds x 3 seeds x 1500 sites) '
                      'at 15.610034 nm/px >= 12.13, every one of whose 18,000 sites is X_tier (cross-magnification '
                      'detection-only frame, never a thickness input)')


def _finite(v) -> list[float]:
    return [float(x) for x in (v or ()) if x is not None and math.isfinite(float(x))]


def _quantiles(v: Sequence[float]) -> dict[str, Any]:
    a = np.asarray(_finite(v), float)
    out: dict[str, Any] = {'n': int(a.size)}
    for q in DIAG_QS:
        out[f'q{q}'] = float(np.percentile(a, q)) if a.size else None
    return out


def grazing_reason(site: Mapping[str, Any], w_sharp: float) -> str:
    """Which frozen ``classify_site_7class`` M_grazing clause fired: ``broad_ramp_only`` (a finite flank ramp >
    ``w_sharp``, coherency >= 0.25), ``coherency_only`` (all finite ramps <= ``w_sharp`` but coherency < 0.25 / non-finite),
    ``both`` or ``other`` (neither clause reproduces: should stay 0)."""
    ramps = _finite(site.get('edge_ramps_nm'))
    broad = any(r > float(w_sharp) for r in ramps)
    coh = site.get('coherency')
    coh_ok = coh is not None and math.isfinite(float(coh)) and float(coh) >= CA.C_MIN_COHERENCY
    coh_fail = bool(ramps) and not coh_ok
    return 'both' if broad and coh_fail else 'broad_ramp_only' if broad else 'coherency_only' if coh_fail else 'other'


def _diag_group() -> dict[str, Any]:
    return {'frames': set(), 'px_nm': set(), 'w_sharp_nm': set(), 'n_masks': 0, 'n_sites': 0,
            'site_counts': {k: 0 for k in CA.SITE_CLASSES}, 'flanks': [], 'max_flank': [], 'flanks_gr': [],
            'max_flank_gr': [], 'n_flanks_gt_ws': 0, 'n_max_gt_ws': 0, 'reasons': {k: 0 for k in GRAZING_REASONS},
            'tau_rail_u': [], 'tau_densa_u': []}


def _diag_add(g: dict[str, Any], fid: str, px: float, sites: Sequence[Mapping[str, Any]]) -> None:
    ws = CA.w_sharp_nm(px)
    g['frames'].add(fid)
    g['px_nm'].add(float(px))
    g['w_sharp_nm'].add(round(ws, 6))
    g['n_masks'] += 1
    for s in sites:
        cls = s['site_class']
        g['n_sites'] += 1
        g['site_counts'][cls] += 1
        if cls not in DIAG_M_CLASSES:
            continue                        # X_* sites never reach the ramp / coherency test
        ramps = _finite(s.get('edge_ramps_nm'))
        g['flanks'] += ramps
        g['n_flanks_gt_ws'] += sum(r > ws for r in ramps)
        if ramps:
            g['max_flank'].append(max(ramps))
            g['n_max_gt_ws'] += int(max(ramps) > ws)
        if cls == 'M_grazing':
            g['flanks_gr'] += ramps
            if ramps:
                g['max_flank_gr'].append(max(ramps))
            g['reasons'][grazing_reason(s, ws)] += 1
        if cls in ('M_dual', 'M_grazing'):
            for k in ('tau_rail', 'tau_densa'):
                if s.get(f'{k}_nm') is not None and math.isfinite(float(s[f'{k}_nm'])):
                    g[f'{k}_u'].append(float(s[f'{k}_nm']))


def _tau_brief(v: Sequence[float]) -> dict[str, Any]:
    rs = CA.robust_summary(v)
    a = np.asarray(v, float)
    q = np.percentile(a, [25, 75]) if a.size else (None, None)
    return {'n_sites': rs['n_sites'], 'median_nm': rs['median_nm'], 'iqr_nm': rs['iqr_nm'], 'mad_nm': rs['mad_nm'],
            'aggregate_ok': rs['aggregate_ok'], 'min_sites_for_agg': rs['min_sites_for_agg'],
            'q25_nm': None if q[0] is None else float(q[0]), 'q75_nm': None if q[1] is None else float(q[1])}


def _diag_final(g: Mapping[str, Any]) -> dict[str, Any]:
    nm = sum(g['site_counts'][k] for k in DIAG_M_CLASSES)
    ng = int(g['site_counts']['M_grazing'])
    nf, nx = len(g['flanks']), len(g['max_flank'])
    return {'frames': sorted(g['frames']), 'px_nm': sorted(g['px_nm']), 'w_sharp_nm': sorted(g['w_sharp_nm']),
            'n_masks': g['n_masks'], 'n_sites': g['n_sites'], 'site_counts': dict(g['site_counts']),
            'n_m_class_sites': nm,
            'edge_ramps_nm': {
                'population': 'M_* sites (past X_tier / X_fov / X_collagen: the ramp / coherency test population)',
                'all_flanks': _quantiles(g['flanks']), 'max_flank_ramp': _quantiles(g['max_flank']),
                'all_flanks_frac_gt_w_sharp': g['n_flanks_gt_ws'] / nf if nf else None,
                'max_flank_ramp_frac_gt_w_sharp': g['n_max_gt_ws'] / nx if nx else None,
                'm_grazing_all_flanks': _quantiles(g['flanks_gr']),
                'm_grazing_max_flank_ramp': _quantiles(g['max_flank_gr'])},
            'm_grazing_failure_counts': {**g['reasons'], 'n_m_grazing': ng,
                                         'fractions': {k: (g['reasons'][k] / ng if ng else None)
                                                       for k in GRAZING_REASONS},
                                         'reasons_sum_equals_m_grazing': sum(g['reasons'].values()) == ng},
            'unfiltered_dual_plus_grazing': {'tau_rail': _tau_brief(g['tau_rail_u']),
                                             'tau_densa': _tau_brief(g['tau_densa_u'])}}


def compute_dev_grazing_diagnostic(runs_dir: Path, summary: Mapping[str, Any]) -> dict[str, Any]:
    """Addendum #12 / F-06 from the saved dev morph JSONs (``morph/dev``: the 24 CV masks named in
    ``summary['continuity_per_frame_seed']`` for the CV metrics; ``Os80_IIb_05`` checked separately) and the saved
    raw-brush morph JSONs (``morph/raw_brush``). Opens no image file. Cross-checks against ``summary`` are returned
    as booleans in ``consistency`` (the CLI hard-stops on any ``False``)."""
    keep = set(summary['continuity_per_frame_seed'])
    tiers: dict[str, dict] = {}
    pooled = _diag_group()
    raw_tiers: dict[str, dict] = {}
    raw_pooled = _diag_group()
    det = {'frame_id': DET05, 'n_masks': 0, 'n_total_sites': 0, 'site_counts': {k: 0 for k in CA.SITE_CLASSES},
           'tier_key': None}
    files: dict[str, str] = {}
    seen, cmp_ok = set(), True
    for p in sorted((runs_dir / 'morph' / 'dev').glob('*.json')):
        b = p.read_bytes()
        r = json.loads(b)
        key = f'{r["frame_id"]}_{r["fold"]}_s{r["seed"]}'
        m = r['morph']
        if r['frame_id'] == DET05:
            det['n_masks'] += 1
            det['tier_key'] = m['tier_key']
            det['n_total_sites'] += len(m['sites'])
            for s in m['sites']:
                det['site_counts'][s['site_class']] += 1
            files[rel(p)] = sha_bytes(b)
            continue
        if key not in keep:
            continue
        seen.add(key)
        files[rel(p)] = sha_bytes(b)
        px = float(m['px_nm'])
        _diag_add(tiers.setdefault(m['tier_key'], _diag_group()), r['frame_id'], px, m['sites'])
        _diag_add(pooled, r['frame_id'], px, m['sites'])
        for k in ('tau_rail', 'tau_densa'):          # the saved per-mask unfiltered comparator must reproduce
            n = sum(1 for s in m['sites'] if s['site_class'] in ('M_dual', 'M_grazing')
                    and s.get(f'{k}_nm') is not None and math.isfinite(float(s[f'{k}_nm'])))
            cmp_ok &= n == m[f'{k}_dual_plus_grazing_unfiltered']['n_sites']
    cv_fids = sorted(pooled['frames'])
    raw_files: dict[str, str] = {}
    for p in sorted((runs_dir / 'morph' / 'raw_brush').glob('*.json')):
        b = p.read_bytes()
        m = json.loads(b)
        if m['frame_id'] not in cv_fids:
            continue
        raw_files[rel(p)] = sha_bytes(b)
        _diag_add(raw_tiers.setdefault(m['tier_key'], _diag_group()), m['frame_id'], float(m['px_nm']), m['sites'])
        _diag_add(raw_pooled, m['frame_id'], float(m['px_nm']), m['sites'])
    tiers_f = {k: _diag_final(v) for k, v in sorted(tiers.items(), key=lambda kv: float(kv[0]))}
    pooled_f = _diag_final(pooled)
    st = summary['site_taxonomy']
    ts = (summary.get('tier_stratification') or {}).get('tiers') or {}
    det_ok = det['n_masks'] == 0 or det['site_counts']['X_tier'] == det['n_total_sites']
    consistency = {
        'cv_masks_loaded_equals_summary': seen == keep,
        'pooled_site_counts_equal_summary_site_taxonomy': pooled_f['site_counts'] == dict(st['site_counts']),
        'tier_site_counts_equal_summary_tier_stratification': all(
            v['site_counts'] == {k: int(c) for k, c in (ts.get(tk) or {}).get('site_counts', {}).items()}
            for tk, v in tiers_f.items()) if ts else None,
        'per_mask_unfiltered_comparator_reproduced': bool(cmp_ok),
        'm_grazing_reasons_partition_exact': all(
            v['m_grazing_failure_counts']['reasons_sum_equals_m_grazing'] for v in [*tiers_f.values(), pooled_f]),
        'm_grazing_other_is_zero': all(v['m_grazing_failure_counts']['other'] == 0
                                       for v in [*tiers_f.values(), pooled_f]),
        'det05_all_x_tier': det_ok}
    return {
        'schema_version': 'bm_1_11_rd_m4_dev_grazing_diagnostic/v1', 'addendum': 'Addendum #12', 'finding': 'F-06',
        'role': DIAG_ROLE, 'b3_tag': 'B-3 non-binding (post-hoc descriptive)', 'claim_ceiling': CA.DEC39_CLAIM_CEILING,
        'h1_2b_status_unchanged': (summary.get('h1_2b') or {}).get('status'),
        'rule': {'M_grazing': 'any finite flank edge ramp > w_sharp OR (a finite ramp exists AND coherency < 0.25)',
                 'w_sharp_nm': 'max(2 * px_nm, 10.0)', 'c_min_coherency': CA.C_MIN_COHERENCY,
                 'w_sharp_by_tier_nm': {k: v['w_sharp_nm'] for k, v in tiers_f.items()}},
        'reason_definitions': {
            'broad_ramp_only': 'some finite flank ramp > w_sharp; coherency >= 0.25',
            'coherency_only': 'every finite flank ramp <= w_sharp; coherency < 0.25 (or non-finite)',
            'both': 'some finite flank ramp > w_sharp AND coherency < 0.25',
            'other': 'neither clause reproduces from the saved site record (expected 0)'},
        'scope': {'cv': f'dev CV fold_cal: {len(cv_fids)} frames x seeds, {pooled["n_masks"]} masks (Os80_IIb_05 '
                        'excluded from every CV metric)',
                  'raw_brush_comparator': f'identical morphometry along the RAW reviewed brush, {len(raw_files)} CV '
                                          'frames (no model; B-5 comparator, never mixed into the CV aggregates)',
                  'edge_ramp_population': 'all M_* sites; all_flanks = every finite flank ramp, max_flank_ramp = '
                                          'per-site max finite flank ramp; m_grazing_* = the M_grazing subset',
                  'unfiltered': 'M_dual + M_grazing tau_rail / tau_densa (robust_summary, min 30 sites); post-hoc '
                                'descriptive comparator only, never a primary aggregate'},
        'tiers': tiers_f, 'pooled_cv': pooled_f,
        'raw_brush_comparator': {'tiers': {k: _diag_final(v) for k, v in
                                           sorted(raw_tiers.items(), key=lambda kv: float(kv[0]))},
                                 'pooled': _diag_final(raw_pooled)},
        'det05_check': {**det, 'status': 'PASS' if det_ok else 'FAIL', 'used_for_cv_metrics': False,
                        'rule': 'every Os80_IIb_05 site (15.61 nm/px >= 12.13) is X_tier: detection-only, never a '
                                'width / ramp / grazing input'},
        'x_tier_explanation': X_TIER_EXPLANATION, 'consistency': consistency,
        'inputs': {'summary_m4': rel(REPO / OUT_DIR / 'summary_m4.json'), 'dev_morph_sha256': files,
                   'raw_brush_morph_sha256': raw_files},
        'isolation': {'image_files_opened': 0, 'reserved_frames_read': [], 'gpu_hours': 0.0,
                      'note': 'inputs are saved morph JSONs + summary_m4.json only'}}


def panel_grazing_diagnostic(diag: Mapping[str, Any]) -> tuple[np.ndarray, dict]:
    """Figure 2b-f (dev only): max-flank edge-ramp quantiles vs w_sharp, M_grazing clause counts and the unfiltered
    M_dual + M_grazing apparent-width comparator, per tier, pooled CV and the raw-brush comparator."""
    plt = _plt()
    groups = [(f'CV {k} nm/px', v) for k, v in diag['tiers'].items()] + [('CV pooled', diag['pooled_cv'])]
    groups += [(f'raw brush {k} nm/px', v) for k, v in diag['raw_brush_comparator']['tiers'].items()]
    groups += [('raw brush pooled', diag['raw_brush_comparator']['pooled'])]
    labels = [g[0] for g in groups]
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.8), dpi=FIG_DPI)
    ax = axes[0]
    stats = []
    for lab, g in groups:
        q = g['edge_ramps_nm']['max_flank_ramp']
        if not q['n']:
            stats.append({'label': lab, 'med': np.nan, 'q1': np.nan, 'q3': np.nan, 'whislo': np.nan,
                          'whishi': np.nan, 'fliers': []})
            continue
        stats.append({'label': lab, 'med': q['q50'], 'q1': q['q25'], 'q3': q['q75'], 'whislo': q['q10'],
                      'whishi': q['q90'], 'fliers': []})
    ax.bxp(stats, orientation='horizontal', showfliers=False, widths=0.55)
    ws_drawn = set()
    for i, (lab, g) in enumerate(groups, start=1):
        for ws in g['w_sharp_nm']:
            ax.plot([ws, ws], [i - 0.35, i + 0.35], color='#c0392b', lw=1.8,
                    label='w_sharp' if not ws_drawn else None)
            ws_drawn.add(ws)
        fr = g['edge_ramps_nm']['max_flank_ramp_frac_gt_w_sharp']
        ax.text(0.99, i - 0.40,f'n={g["edge_ramps_nm"]["max_flank_ramp"]["n"]}, >w_sharp {_f(fr, 3)}',
                transform=ax.get_yaxis_transform(), ha='right', va='center', fontsize=6.5, color='#333333')
    ax.set_xscale('log')
    ax.set_xlabel('per-site max flank 10-90 % edge ramp (nm, log); box q25-q75, whiskers q10-q90')
    ax.set_title('Edge ramp vs w_sharp (M_* sites)', fontsize=10)
    ax.grid(alpha=0.3, axis='x')
    _legend(ax, loc='lower left', fontsize=7, frameon=False)
    ax = axes[1]
    colors = {'broad_ramp_only': '#d35400', 'coherency_only': '#2471a3', 'both': '#7d3c98', 'other': '#999999'}
    left = np.zeros(len(groups))
    ypos = np.arange(1, len(groups) + 1)
    for k in GRAZING_REASONS:
        vals = np.array([float(g['m_grazing_failure_counts']['fractions'][k] or 0.0) for _, g in groups])
        ax.barh(ypos, vals, left=left, color=colors[k], label=k, height=0.55)
        left += vals
    for i, (_, g) in enumerate(groups, start=1):
        c = g['m_grazing_failure_counts']
        ax.text(1.01, i, f'n={c["n_m_grazing"]}', va='center', fontsize=7, transform=ax.get_yaxis_transform())
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel('fraction of M_grazing sites')
    ax.set_title('M_grazing clause: broad ramp vs low coherency (< 0.25)', fontsize=10)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=4, fontsize=7, frameon=False)
    ax = axes[2]
    meta_tau: dict[str, Any] = {}
    for j, (t, off) in enumerate((('tau_rail', -0.15), ('tau_densa', 0.15))):
        col, mk = TAU_STYLE[t]
        for i, (lab, g) in enumerate(groups, start=1):
            b = g['unfiltered_dual_plus_grazing'][t]
            meta_tau.setdefault(lab, {})[t] = {k: b[k] for k in ('n_sites', 'median_nm', 'iqr_nm', 'mad_nm')}
            if b['median_nm'] is None:
                continue
            ax.errorbar([b['median_nm']], [i + off], xerr=[[b['median_nm'] - b['q25_nm']], [b['q75_nm'] - b['median_nm']]],
                        fmt=mk, color=col, ms=5, capsize=3, label=t if i == 1 else None)
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels)
    ax.set_xlabel('apparent 2D width (nm): median, IQR')
    ax.set_title('Unfiltered comparator (post-hoc, descriptive)', fontsize=10)
    ax.grid(alpha=0.3, axis='x')
    _legend(ax, loc='lower right', fontsize=7, frameon=False)
    for a in axes:
        a.set_ylim(0.4, len(groups) + 0.6)
        a.invert_yaxis()
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels(labels, fontsize=8)
    for a in axes[1:]:
        a.tick_params(axis='y', labelsize=8)
    fig.suptitle('Dev-only M_grazing diagnostic (Addendum #12): edge ramp vs coherency, unfiltered apparent width '
                 '(post-hoc descriptive; Os80_IIb_05 excluded; apparent 2D width, never physical thickness)',
                 fontsize=10)
    _credit(fig, 'dev CV masks + raw reviewed brush only; no evaluation-pool frame; 0 GPU-h')
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    meta = {'groups': labels, 'unfiltered': meta_tau,
            'm_grazing_failure_counts': {lab: {k: g['m_grazing_failure_counts'][k] for k in GRAZING_REASONS}
                                         for lab, g in groups},
            'w_sharp_nm': {lab: g['w_sharp_nm'] for lab, g in groups}}
    return _fig_rgb(fig), meta


def diag_figure_record(fig_dir: Path, diag: Mapping[str, Any]) -> dict[str, Any]:
    rgb, meta = panel_grazing_diagnostic(diag)
    rec = CA.write_png_stripped(fig_dir / DIAG_FIG, rgb)
    return {**rec, 'frame_id': None, 'panel': '2b-f', 'meta': meta, 'role': DIAG_ROLE,
            'content': 'dev-only M_grazing diagnostic: per-site max flank edge-ramp quantiles vs w_sharp, M_grazing '
                       'clause counts (broad ramp / coherency / both / other) and the unfiltered M_dual + M_grazing '
                       'apparent-width comparator, per tier, pooled CV and raw-brush comparator'}


def load_or_compute_dev_grazing_diagnostic(runs_dir: Path, summary: Mapping[str, Any],
                                           smoke: bool) -> dict[str, Any] | None:
    """``export_figures`` hook: the archived ``dev_grazing_diagnostic.json`` (canonical, non-smoke) if present, else
    recomputed from the saved dev / raw-brush morph JSONs; ``None`` (figure skipped) if neither is available."""
    p = REPO / OUT_DIR / DIAG_JSON
    if not smoke and p.is_file():
        return json.loads(p.read_bytes())
    try:
        return compute_dev_grazing_diagnostic(runs_dir, summary)
    except (OSError, KeyError, ValueError, TypeError) as e:
        log(f'  dev grazing diagnostic skipped: {type(e).__name__}: {e}')
        return None


def run_dev_grazing_diagnostic(args, argv) -> int:
    """``--dev-grazing-diagnostic``: writes ``OUT_DIR/dev_grazing_diagnostic.json`` + ``fig2b_f`` (added to the figure
    manifest, existing entries kept). Reads ONLY saved dev / raw-brush morph JSONs and ``summary_m4.json``; never
    writes ``summary_m4.json``, the freeze manifests or the GPU ledger; opens no image and no reserved frame."""
    t0 = time.time()
    if args.smoke or args.out or args.runs_dir or args.freeze_only or args.export_figures_only:
        raise SystemExit('--dev-grazing-diagnostic runs alone on the canonical paths (no --smoke / --out / --runs-dir)')
    runs_dir, out_dir = REPO / RUNS_DIR, REPO / OUT_DIR
    sp_json = out_dir / 'summary_m4.json'
    if not sp_json.is_file():
        raise SystemExit(f'HARD STOP: {rel(sp_json)} missing')
    guarded = [sp_json, *sorted(out_dir.glob('h1_2b_freeze_manifest*.json')), REPO / LEDGER]
    before = {rel(p): sha_file(p) for p in guarded}
    summary = json.loads(sp_json.read_bytes())
    CA.validate_summary_m4(summary)
    diag = compute_dev_grazing_diagnostic(runs_dir, summary)
    bad = [k for k, v in diag['consistency'].items() if v is False]
    if bad:
        raise SystemExit(f'HARD STOP: dev grazing diagnostic consistency checks failed: {bad}')
    fig_dir = runs_dir / 'figures'
    rec = diag_figure_record(fig_dir, diag)
    png = (fig_dir / DIAG_FIG).read_bytes()
    if set(CA.png_chunk_types(png)) != {b'IHDR', b'IDAT', b'IEND'}:
        raise SystemExit('HARD STOP: diagnostic PNG carries extra chunks')
    man_p = fig_dir / 'manifest.json'
    man = json.loads(man_p.read_bytes()) if man_p.is_file() else {
        'figures': {}, 'credit': DATASET_ATTRIBUTION, 'credit_short': FIG_CREDIT, 'metadata_stripped': True,
        'banners': 0, 'png_chunks': ['IHDR', 'IDAT', 'IEND'], 'claim_ceiling': CA.DEC39_CLAIM_CEILING}
    prev = set(man.get('figures') or {})
    man.setdefault('figures', {})[DIAG_FIG] = rec
    if not prev <= set(man['figures']):
        raise SystemExit('HARD STOP: manifest update would drop existing figure entries')
    write_json(man_p, man)
    diag['figure'] = {'path': rel(fig_dir / DIAG_FIG), 'sha256': rec['sha256'], 'manifest': rel(man_p),
                      'manifest_entries_before': len(prev), 'manifest_entries_after': len(man['figures']),
                      'png_chunks': ['IHDR', 'IDAT', 'IEND'], 'metadata_stripped': True, 'banners': 0,
                      'credit_short': FIG_CREDIT}
    after = {rel(p): sha_file(p) for p in guarded}
    if after != before:
        raise SystemExit(f'HARD STOP: protected artefacts changed: {sorted(k for k in before if before[k] != after[k])}')
    diag['isolation'].update(protected_sha256_unchanged=True, protected_sha256=before)
    diag['command'] = command_string(argv)
    write_json(out_dir / DIAG_JSON, diag)
    p = diag['pooled_cv']
    log(f'wrote {rel(out_dir / DIAG_JSON)} + {rel(fig_dir / DIAG_FIG)} (manifest {len(prev)} -> {len(man["figures"])} '
        f'entries); pooled CV M_grazing {p["m_grazing_failure_counts"]["n_m_grazing"]} '
        f'{ {k: p["m_grazing_failure_counts"][k] for k in GRAZING_REASONS} }; summary_m4.json, freeze manifests and '
        f'GPU ledger unchanged; 0 image / reserved frames opened; 0 GPU-h; {time.time() - t0:.1f}s')
    return 0


# ================================================================================================ ledger ==
def read_gpu_ledger() -> dict:
    return json.loads((REPO / LEDGER).read_text(encoding='utf-8'))


def write_gpu_ledger(clock, device_name: str, note: str) -> dict:
    led = read_gpu_ledger()
    old = led['milestones'].get(LEDGER_KEY) or {}
    before = {k: copy.deepcopy(v) for k, v in led['milestones'].items() if k != LEDGER_KEY}
    s = float(old.get('gpu_wall_s') or 0.0) + clock.s
    parts = dict(old.get('parts_s') or {})
    for k, v in clock.parts.items():
        parts[k] = round(parts.get(k, 0.0) + v, 1)
    led['milestones'][LEDGER_KEY] = {
        'gpu_hours': round(s / 3600.0, 4), 'gpu_wall_s': round(s, 1), 'cap_gpu_hours': M4_GPU_CAP_H,
        'device': device_name, 'parts_s': dict(sorted(parts.items())),
        'measure': 'torch.cuda.synchronize()-bracketed wall time of the frozen 12-checkpoint C2 ensemble inference on '
                   'the reserved frames and of every H1-2b F0_w retrain + its float32 inference (CPU morphometry, '
                   'calibration scoring and figures excluded); cumulative over every RD-M4 attempt', 'note': note}
    led['total_gpu_hours'] = round(sum(m['gpu_hours'] for m in led['milestones'].values()), 4)
    if {k: v for k, v in led['milestones'].items() if k != LEDGER_KEY} != before:
        raise SystemExit('HARD STOP: ledger update would alter prior milestones')
    if led['total_gpu_hours'] > TOTAL_GPU_CAP_H:
        raise SystemExit(f'HARD STOP: cumulative GPU {led["total_gpu_hours"]} h > {TOTAL_GPU_CAP_H} h')
    (REPO / LEDGER).write_bytes(splits.canonical_json_bytes(led))
    return led


# ================================================================================================ notes ==
def _f(v, n=3):
    if v is None:
        return '-'
    if isinstance(v, bool):
        return 'yes' if v else 'no'
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    try:
        return f'{float(v):.{n}f}'
    except (TypeError, ValueError):
        return str(v)


def render_manipulation_and_retention(h: Mapping[str, Any]) -> list[str]:
    """DEC-41c.1 NOTES tables: training-target pixel changes vs base, reserved masks vs base, per-width retention."""
    L: list[str] = []
    mc = h.get('manipulation_check') or {}
    tt = mc.get('training_targets') or {}
    if tt:
        L += ['', '## Manipulation check (DEC-41c.1, descriptive)', '', tt.get('mechanism_note', ''), '']
        for grid in ('native_grid', 'training_grid'):
            g = tt.get(grid)
            if not g:
                continue
            ws = [f'{w:g}' for w in g['widths_nm']]
            L += [f'Training targets, {grid.replace("_", " ")} ({tt.get("scope", "")}; '
                  f'base {g["base_width_nm"]:g} nm; pooled px counts, then |A ^ B| / |A | B| and |A ^ B| / '
                  '|pair_second| where pair = A_vs_B and pair_second = B, e.g. 44_vs_144 divides by the 144 nm set):',
                  '', '| pixel set | ' + ' | '.join(f'{w} nm px' for w in ws) + ' | pair | sym diff px | '
                  '/ union | / pair_second |', '|---|' + '---:|' * len(ws) + '---|---:|---:|---:|']
            for k in g['pixel_sets']:
                cnt = ' | '.join(str(g['counts_px'][k][w]) for w in ws)
                for i, (pk, v) in enumerate(g['pairwise'][k].items()):
                    head = f'| {k} | {cnt} |' if i == 0 else '| |' + ' |' * len(ws)
                    L.append(f'{head} {pk} | {v["n_sym_diff"]} | {_f(v["sym_diff_frac_of_union"], 4)} | '
                             f'{_f(v["sym_diff_frac_of_base"], 4)} |')
            L.append('')
    rm = mc.get('reserved_masks') or {}
    if rm.get('status') == 'COMPLETED':
        mean = rm['mean']
        ws = sorted(mean['pred_fg_frac'], key=float)
        L += ['Evaluation masks per brush width (own calibrated cutoff; mean over '
              f'{rm["n_frames"]} frames; vs base width):', '',
              '| width nm | logit cutoff | pred_fg_frac | disagreement vs base (/ H*W) | IoU vs base |',
              '|---:|---:|---:|---:|---:|']
        for w in ws:
            L.append(f'| {w} | {_f(rm["logit_thr_by_width"].get(w), 4)} | {_f(mean["pred_fg_frac"][w], 5)} | '
                     f'{_f(mean["disagreement_frac_vs_base"][w], 5)} | {_f(mean["iou_vs_base"][w], 4)} |')
        L.append('')
    elif rm:
        L += [f'Evaluation-mask check: {rm.get("status")} ({rm.get("reason", "")}).', '']
    rt = (h.get('per_width_retention_and_abstention') or {}).get('per_width') or {}
    if rt:
        L += ['## Per-width M_dual retention & abstention (evaluation frames, pooled)', '',
              '| width nm | sites | M_dual | M_dual retention | abstained | M_grazing | n_common | common / M_dual | '
              'attrition |', '|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for w, r in rt.items():
            L.append(f'| {w} | {r["n_total_sites"]} | {r["n_m_dual"]} | {_f(r["m_dual_retention_frac"], 4)} | '
                     f'{_f(r["abstained_frac"], 4)} | {_f(r["m_grazing_frac"], 4)} | {_f(r.get("n_common"))} | '
                     f'{_f(r.get("common_of_m_dual_frac"), 4)} | {_f(r.get("attrition"), 4)} |')
        L += ['', 'Abstained = X_collagen + M_grazing + M_low_contrast_or_unmeasurable over all sites; n_common = '
              'base-width M_dual sites matched at every width (per-frame values in summary_m4.json).']
    return L


def render_notes(s: dict) -> str:
    st, gt, cont = s['site_taxonomy'], s['gap_taxonomy'], s['continuity']
    h = s['h1_2b']
    L = [f'# RD-M4 (SPEC-1.11-RD-06, {s.get("decision", "DEC-41c")}) -- {"SMOKE" if s["smoke"] else "one-shot"} '
         'morphometry + H1-2b',
         '', f'Date (JST): {s["date_jst"]}. Command: `{s["command"]}`.', '',
         f'**Claim ceiling:** {s["claim_ceiling"]}.', '',
         'All dev numbers are dev CV on one specimen (Os80_IIb, 8 CV frames; 05 is detection-only). The reserved pool '
         'is dev-prospective (unlabelled, non-strictly-fresh); nothing here is held-out generalisation evidence.', '',
         '## Frozen operating points (DEC-41c + DEC-41c.1)', '',
         f'- model locked before any reserved access (DEC-41c.1): {MODEL_LOCKED_BEFORE_RESERVED}; zero model '
         'selection during or after RD-M4',
         f'- dev CV: committed per-(fold, seed) `fold_cal` global cutoffs (12/12 global, 0 q_full; mean '
         f'{_f(s["c2_dev_inputs"]["cutoff_mean_logit"], 8)}, median {_f(s["c2_dev_inputs"]["cutoff_median_logit"], 5)})',
         f'- reserved: 12-checkpoint C2 ensemble at logit >= {FROZEN_ENSEMBLE_LOGIT_THR} (sensitivity '
         f'{MEDIAN_ENSEMBLE_LOGIT_THR} and {FIXED_P05_LOGIT_THR})',
         f'- profile width {s["profile_width_nm"]} nm (explicit), min gap 25 nm (secondary 50 nm)',
         f'- freeze manifest: `{s["freeze_manifest"].get("path")}` (sha256 {s["freeze_manifest"].get("sha256")})', '',
         f'## Dev CV 7-class site taxonomy ({st["scope"]})', '', '| class | sites | fraction |', '|---|---:|---:|']
    for k in CA.SITE_CLASSES:
        L.append(f'| {k} | {st["site_counts"][k]} | {_f(st["site_fractions"][k], 4)} |')
    L += ['', f'n_total_sites {st["n_total_sites"]}; M_grazing excluded fraction {_f(st["m_grazing_excluded_frac"], 4)}; '
          f'pooled M_dual tau_rail median {_f(st["pooled_tau_rail_m_dual"]["median_nm"], 1)} nm, tau_densa median '
          f'{_f(st["pooled_tau_densa_m_dual"]["median_nm"], 1)} nm (apparent 2D widths).', '',
          '## Tier stratification (dev)', '', '| tier nm/px | frames x seeds | sites | M_dual share | M_grazing share | '
          'tau_rail med | tau_densa med |', '|---|---:|---:|---:|---:|---:|---:|']
    for k, t in s['tier_stratification']['tiers'].items():
        L.append(f'| {k} | {t["n_frames"]} | {t["n_total_sites"]} | {_f(t["m_dual_share"], 4)} | '
                 f'{_f(t["m_grazing_share"], 4)} | {_f(t["tau_rail"]["median_nm"], 1)} | '
                 f'{_f(t["tau_densa"]["median_nm"], 1)} |')
    L += ['', f'X_tier sanity (05): {s["x_tier_sanity_05"].get("status")}.', '',
          '## Gaps and continuity (dev, fold_cal)', '', '| class | primary (>= 25 nm) | secondary (>= 50 nm) |',
          '|---|---:|---:|']
    for k in CA.GAP_CLASSES:
        L.append(f'| {k} | {gt["gap_counts"][k]} | {gt["secondary"]["gap_counts"][k]} |')
    p05 = s['continuity_fixed_p05']
    L += ['', f'Sub-threshold (< 25 nm, kept in L_res): {gt["subthreshold"]["count"]}. '
          f'[C_lo, C_hi] = [{_f(cont["C_lo"], 4)}, {_f(cont["C_hi"], 4)}] (fold_cal); fixed_p05 sensitivity '
          f'[{_f(p05["C_lo"], 4)}, {_f(p05["C_hi"], 4)}].',
          f'No silent bridge: {s["no_silent_bridge"]["no_silent_bridge"]} ({s["no_silent_bridge"]["n_checks"]} checks, '
          f'0 bridge px added to L_res).', '',
          '## Controls (dev)', '']
    sc = s['stroke_concordance']
    L += [f'- stroke concordance (automated - brush, M_dual): tau_rail median bias '
          f'{_f(sc["tau_rail"]["median_signed_bias_nm"], 1)} nm (MAD {_f(sc["tau_rail"]["mad_nm"], 1)}, IQR '
          f'{_f(sc["tau_rail"]["iqr_nm"], 1)}, n {sc["tau_rail"]["n_matched"]}); tau_densa '
          f'{_f(sc["tau_densa"]["median_signed_bias_nm"], 1)} nm (MAD {_f(sc["tau_densa"]["mad_nm"], 1)}, IQR '
          f'{_f(sc["tau_densa"]["iqr_nm"], 1)}, n {sc["tau_densa"]["n_matched"]})',
          f'- shifted null: null_m_dual_frac {_f(s["shifted_null_abstention"]["null_m_dual_frac"], 4)}, '
          f'null_abstained_frac {_f(s["shifted_null_abstention"]["null_abstained_frac"], 4)} '
          f'({s["shifted_null_abstention"]["n_null_sites"]} null sites)',
          f'- synthetic known-gap recall (75 nm): {_f(s["synthetic_gap_recall"]["recall"], 3)} '
          f'(target >= 0.80, {s["synthetic_gap_recall"]["n_detected"]}/{s["synthetic_gap_recall"]["n_inserted"]}); '
          f'false_bridge_rate {_f(s["synthetic_gap_recall"]["false_bridge_rate"], 3)}',
          f'- real-tissue gap insertion (RD-M2b fold_cal): false_bridge_rate '
          f'{_f(s["gap_insertion"]["false_bridge_rate"], 4)} (<= 0.10: {_f(s["gap_insertion"]["ok"])})', '']
    rc = s['reserved_c2_ensemble']
    L += ['## Reserved C2 ensemble' + (' (SMOKE stand-in: dev frames)' if s['smoke'] else ''), '']
    if rc.get('status') == 'COMPLETED':
        rs = rc['site_taxonomy']
        L += [f'Frames {", ".join(rc["frames"])}; sites {rs["n_total_sites"]}; M_dual '
              f'{rs["site_counts"]["M_dual"]}; [C_lo, C_hi] frozen [{_f(rc["continuity"]["C_lo"], 4)}, '
              f'{_f(rc["continuity"]["C_hi"], 4)}], median-threshold [{_f(rc["sensitivity_median"]["continuity"]["C_lo"], 4)}, '
              f'{_f(rc["sensitivity_median"]["continuity"]["C_hi"], 4)}], fixed_p05 '
              f'[{_f(s["reserved_fixed_p05_bracket"]["pooled"]["C_lo"], 4)}, '
              f'{_f(s["reserved_fixed_p05_bracket"]["pooled"]["C_hi"], 4)}].', '']
    alias = f' ({h["inconclusive_alias"]})' if h.get('inconclusive_alias') else ''
    L += ['## H1-2b (unrounded, one-shot)', '',
          f'Status **{h["status"]}{alias}** (tau_rail {h["tau_rail"]["status"]}, tau_densa {h["tau_densa"]["status"]}); '
          f'eligible frames {len(h["eligible_frames"])} / {h["n_frames"]} (k_min {h["k_min"]}). Widths trained: '
          f'{h.get("widths_trained")}.', '',
          f'- shift statistic (DEC-41c.1): `{h.get("shift_statistic", CA.H1_2B_SHIFT_STATISTIC)}`, compared unrounded '
          f'against <= {_f(h["max_shift_nm"], 1)} nm separately for tau_rail and tau_densa; '
          '`max_abs_shift_vs_base_nm` = max_w |median(w) - median(base)| is logged beside it (descriptive, <= ptp)',
          f'- UNRESOLVED (INCONCLUSIVE) rule: {h.get("inconclusive_rule", CA.H1_2B_INCONCLUSIVE_RULE)} '
          f'(n_common >= {h["min_common"]}, k_min = {h["k_min"]})',
          f'- human blind lock: {h["human_blind_lock_status"]}; scope: '
          f'{h.get("human_blind_lock_scope", HUMAN_BLIND_LOCK_SCOPE)}', '',
          '| frame | n_common | tau_rail ptp nm | tau_rail max abs vs base nm | tau_densa ptp nm | '
          'tau_densa max abs vs base nm | collisions | branch switches |',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
    for fid, a in sorted((h.get('audits') or {}).items()):
        L.append(f'| {fid} | {a["n_common"]} | {_f(a["tau_rail"]["width_shift_nm"], 4)} | '
                 f'{_f(a["tau_rail"].get("max_abs_shift_vs_base_nm"), 4)} | {_f(a["tau_densa"]["width_shift_nm"], 4)} | '
                 f'{_f(a["tau_densa"].get("max_abs_shift_vs_base_nm"), 4)} | {a["collision_count"]} | '
                 f'{a["branch_switch_count"]} |')
    L += render_manipulation_and_retention(h)
    rl = s['read_ledger']
    L += ['', '## Isolation, GPU, figures, licensing', '',
          f'- frames read: {len(rl["frames_read"])}; reserved frames read: {rl["reserved_frames_read"]}; unlabelled / '
          f'fold-locked / SBF-SEM read: none; bg manifest checks {rl["bg_confirmation_manifest_checks"]}',
          f'- GPU: {_f(s["gpu"].get("rd_m4_gpu_hours"), 4)} h this run on {s["gpu"].get("device")}; ledger written: '
          f'{_f(s["gpu"].get("ledger_written"))}',
          f'- figures: `{s["figures"].get("manifest")}` (metadata-stripped PNG, IHDR/IDAT/IEND only, no banners)',
          f'- data credit: {s["licensing"]["dataset"]}; VFM {s["licensing"]["vfm"]}; code {s["licensing"]["code"]}', '']
    return '\n'.join(L) + '\n'


# ================================================================================================ main ==
def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--freeze-only', action='store_true', help='write the H1-2b freeze manifest only (CPU, no reserved)')
    ap.add_argument('--smoke', action='store_true', help='dev 17 / 39 + 2-update F0_w (44, 144); runs/ only')
    ap.add_argument('--export-figures-only', action='store_true',
                    help='re-render all figures from an existing summary_m4.json + saved morph / logits (0 GPU-h)')
    ap.add_argument('--dev-grazing-diagnostic', action='store_true',
                    help='Addendum #12 / F-06: dev-only M_grazing ramp-vs-coherency diagnostic + unfiltered comparator '
                         'from saved dev / raw-brush morph JSONs (0 GPU-h, zero reserved frames, summary untouched)')
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--device', type=str, default=None)
    ap.add_argument('--allow-cpu', action='store_true', help='permit a full run without CUDA (very slow)')
    ap.add_argument('--out', type=str, default=None)
    ap.add_argument('--runs-dir', type=str, default=None)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    if sum(map(bool, (args.freeze_only, args.export_figures_only, args.dev_grazing_diagnostic))) > 1:
        raise SystemExit('--freeze-only, --export-figures-only and --dev-grazing-diagnostic are exclusive')
    if args.dev_grazing_diagnostic:
        return run_dev_grazing_diagnostic(args, argv)
    if args.freeze_only:
        return run_freeze(args, argv)
    if args.export_figures_only:
        return run_export_figures_only(args, argv)
    t_start = time.time()
    smoke = bool(args.smoke)
    if smoke and args.out:
        raise SystemExit('--smoke never writes bench/results: drop --out')
    runs_dir = REPO / (args.runs_dir or (SMOKE_RUNS if smoke else RUNS_DIR))
    out_dir = (runs_dir / 'smoke_report') if smoke else REPO / (args.out or OUT_DIR)
    if smoke and (REPO / 'bench') in out_dir.resolve().parents:
        raise SystemExit('HARD STOP: smoke output must stay under runs/')
    eval_sub = 'smoke_eval_logits' if smoke else 'reserved_logits'
    led_sha_before = sha_file(REPO / LEDGER)
    prot = protected_status()
    if not smoke and (prot is None or prot.strip()):
        raise SystemExit(f'HARD STOP: protected paths are not clean: {prot!r}')
    if not smoke:
        one_shot_guard(out_dir)        # F-04: canonical OUT_DIR summary + CONSUMED_MARKER (--out cannot bypass)
    log(f'RD-M4 {"SMOKE" if smoke else "FULL"} run; runs {rel(runs_dir)}; out {rel(out_dir)}')

    # ---- step 0: frozen inputs, freeze manifest, device ----
    sp = M1.verify_split()
    split = sp['split']
    rows = M1.manifest_rows()
    m0 = check_m0_thresholds()
    c2in = verify_c2_dev_inputs(split, rows)
    fm = None if smoke else verify_freeze_manifest(REPO / (args.out or OUT_DIR), sp, m0, c2in)
    if fm:
        log(f'  freeze manifest verified ({fm["sha256"][:16]}): reserved pool unlocked for this one-shot run')
        # F-04 step 0: all 12 C2 checkpoints authenticated (sha256 + weights_only builtin dict + fold / seed / train
        # frames) BEFORE the fork pool, the dinov2 load and ANY frame access
        pre_cks = precheck_c2_checkpoint_files(split, fm['checkpoint_sha256'])
        log(f'  pre-reserved checkpoint check: {len(pre_cks)} C2 checkpoints match the freeze manifest')
    if not smoke:
        led = read_gpu_ledger()
        prior = sum(m['gpu_hours'] for k, m in led['milestones'].items() if k != LEDGER_KEY)
        if prior + M4_GPU_CAP_H > TOTAL_GPU_CAP_H:
            raise SystemExit('HARD STOP: the RD-M4 cap would push the cumulative ledger past 24 GPU-h')
    import torch
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')     # NVML-based: no CUDA context
    if device.startswith('cpu') and not smoke and not args.allow_cpu:
        raise SystemExit('HARD STOP: the full RD-M4 run needs CUDA (use --allow-cpu to override)')

    # ---- step 1: frames through the read ledger ----
    ledger = M4ReadLedger(split, rows, reserved_unlocked=fm is not None, smoke=smoke)
    bg_manifest = json.loads((REPO / BG_MANIFEST).read_text(encoding='utf-8'))
    dev_fids = list(SMOKE['dev_frames']) if smoke else cv_frames(split)
    seeds = SMOKE['seeds'] if smoke else SEEDS
    if smoke and set(H1_2B_TRAIN_FRAMES) & set(dev_fids):
        raise SystemExit('HARD STOP: smoke stand-in frames overlap the F0 training frames')
    load_ids = sorted(set(dev_fids) | set(H1_2B_TRAIN_FRAMES) | (set() if smoke else {DET05}))
    frames = load_dev_frames(ledger, rows, bg_manifest, load_ids)
    # F-04: reserved frames are NOT opened here; they load only after verify_c2_checkpoints (step 3) succeeds
    eval_frames: dict[str, dict] = {f: frames[f] for f in dev_fids} if smoke else {}
    fo = fold_of(split)
    _G.update(frames=frames, eval_frames=eval_frames, cal_thr=dict(c2in['fold_cal_cutoffs']))
    widths = SMOKE['widths'] if smoke else CA.H1_2B_WIDTHS_NM

    # ---- step 2: CPU fork pool BEFORE any CUDA initialisation / dinov2 load ----
    workers = max(1, int(args.workers))
    pool = mp.get_context('fork').Pool(workers)
    syn_async = pool.map_async(_syn_target_job, [(int(w), fid) for w in widths for fid in H1_2B_TRAIN_FRAMES],
                               chunksize=1)
    dev_jobs = [(fid, fo[fid], s, rel(runs_dir / 'morph' / 'dev' / f'{fid}_{fo[fid]}_s{s}.json'))
                for fid in dev_fids for s in seeds]
    if not smoke:
        dev_jobs += [(DET05, k, s, rel(runs_dir / 'morph' / 'dev' / f'{DET05}_{k}_s{s}.json'))
                     for k in FOLDS for s in SEEDS]
    dev_async = pool.map_async(_dev_job, dev_jobs, chunksize=1)
    raw_async = pool.map_async(_raw_brush_job, [(fid, rel(runs_dir / 'morph' / 'raw_brush' / f'{fid}.json'))
                                                for fid in dev_fids], chunksize=1)
    log(f'  fork pool ({workers} workers): {len(dev_jobs)} dev jobs, {len(dev_fids)} raw-brush jobs, '
        f'{len(widths) * len(H1_2B_TRAIN_FRAMES)} synthetic-brush jobs queued')

    # ---- step 3: GPU (or smoke CPU) work ----
    device_name = torch.cuda.get_device_name(0) if device.startswith('cuda') else 'cpu'
    log(f'  device {device} ({device_name})')
    pristine = VL.load_dinov2_base()
    clock = M3.GpuClock(M4_GPU_CAP_H)
    cks = verify_c2_checkpoints(split, pristine, expect_sha=fm['checkpoint_sha256'] if fm else None)
    if len(cks) != 12:
        raise SystemExit('HARD STOP: 12 verified C2 checkpoints required')
    if smoke:
        eval_pool = pool                        # smoke stand-ins were in _G before the fork
    else:
        # F-04: consume the reserved pool ONLY now (12 checkpoints authenticated twice); the marker is acquired atomically
        # (O_CREAT|O_EXCL) immediately BEFORE the first reserved frame is opened, so an interrupted run still locks the pool
        reserved_ids = sorted(split['reserved_prospective_pool']['frames'])
        acquire_one_shot_marker(REPO / CONSUMED_MARKER, {'reserved_frames': reserved_ids, 'decision': DECISION,
                                                         'freeze_manifest_sha256': fm['sha256'],
                                                         'consumed_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ',
                                                                                          time.gmtime()),
                                                         'command': command_string(argv)})
        log(f'  acquired {CONSUMED_MARKER}; opening the reserved pool (one-shot)')
        eval_frames = load_reserved_frames(ledger, rows, reserved_ids)
        if tuple(sorted(eval_frames)) != RESERVED_EXPECTED:
            raise SystemExit('HARD STOP: reserved frames loaded differ from DEC-41c')
        _G.update(eval_frames=eval_frames)
        # the dev pool forked before the reserved frames existed: fork a second CPU pool for the evaluation-frame
        # morphometry now, still before any CUDA context (run_c2_ensemble below creates it)
        if torch.cuda.is_initialized():
            raise SystemExit('HARD STOP: CUDA initialised before the evaluation fork pool')
        eval_pool = mp.get_context('fork').Pool(workers)
    ens_cks = [c for c in cks if c['name'] in SMOKE['ensemble_ckpts']] if smoke else cks
    ens = run_c2_ensemble(ens_cks, eval_frames, pristine, device, clock, runs_dir / eval_sub / 'c2_ensemble')
    ens_jobs = []
    for fid in sorted(eval_frames):
        zp = ens['logits'][fid]
        base = runs_dir / 'morph' / 'c2_ensemble'
        ens_jobs += [(fid, 'frozen', zp, FROZEN_ENSEMBLE_LOGIT_THR, 'full', FIXED_P05_LOGIT_THR,
                      rel(base / f'{fid}_frozen.json')),
                     (fid, 'median', zp, MEDIAN_ENSEMBLE_LOGIT_THR, 'sens', FIXED_P05_LOGIT_THR,
                      rel(base / f'{fid}_median.json')),
                     (fid, 'fixed_p05', zp, FIXED_P05_LOGIT_THR, 'gaps', None, rel(base / f'{fid}_fixed_p05.json'))]
    ens_async = eval_pool.map_async(_eval_morph_job, ens_jobs, chunksize=1)
    syn = {}
    syn_info = {}
    for w, fid, sbr, tgt, info in syn_async.get():
        syn[(w, fid)] = (sbr, tgt)
        syn_info[f'w{w}_{fid}'] = info
    log(f'  synthetic brushes ready ({len(syn)})')
    manip_train = training_manipulation_check(syn, frames, widths)     # DEC-41c.1, before any H1-2b training
    log('  DEC-41c.1 training-target manipulation check computed (native + training grid)')
    hm = run_h1_2b_models(widths, syn, frames, eval_frames, pristine, device, clock, runs_dir, eval_sub,
                          SMOKE['updates'] if smoke else M2B.VFM_TRAIN['updates'])
    del pristine
    M3._empty_cache()
    gpu_h = clock.hours
    log(f'  GPU work done: {gpu_h:.4f} h ({device_name})')

    # ---- step 4: H1-2b calibration (global@p only) + reserved morphometry ----
    cal = calibrate_h1_2b(pool, hm['models'], syn, frames)
    h_jobs = [(fid, f'h1_2b_w{w}', m['eval_logits'][fid], cal[w]['logit_thr'], 'morph', None,
               rel(runs_dir / 'morph' / 'h1_2b' / f'{fid}_w{w}.json'))
              for w, m in hm['models'].items() for fid in sorted(eval_frames)]
    h_res = eval_pool.map(_eval_morph_job, h_jobs, chunksize=1)
    dev_recs = dev_async.get()
    raw = dict(raw_async.get())
    ens_res = ens_async.get()
    for pl in {id(pool): pool, id(eval_pool): eval_pool}.values():
        pl.close()
        pl.join()
    log('  CPU morphometry complete')

    # ---- step 5: aggregation ----
    cv_recs = [r for r in dev_recs if r['frame_id'] != DET05]
    d05 = [r for r in dev_recs if r['frame_id'] == DET05]
    site_tax = pool_sites(cv_recs, f'dev CV fold_cal: {len(set(r["frame_id"] for r in cv_recs))} frames x '
                                   f'{len(seeds)} seed(s), pooled over (frame, seed) masks')
    gp = pool_gaps([r['gaps'] for r in cv_recs])
    gp05 = pool_gaps([r['gaps_fixed_p05'] for r in cv_recs])
    gap_tax = {'classes': list(CA.GAP_CLASSES), 'gap_counts': gp['primary']['gap_counts'],
               'n_gaps': gp['primary']['n_gaps'], 'min_gap_nm': CA.MIN_GAP_NM_PRIMARY,
               'subthreshold': gp['primary']['subthreshold'],
               'secondary': {k: gp['secondary'][k] for k in ('min_gap_nm', 'gap_counts', 'n_gaps', 'continuity',
                                                             'subthreshold')},
               'lengths_nm': gp['primary']['lengths_nm'], 'scope': site_tax['scope']}
    continuity = {**gp['primary']['continuity'], 'scope': site_tax['scope'], 'decision_rule': 'fold_cal'}
    strat = CA.stratify_sites_by_tier(strat_records(cv_recs + d05))
    x05 = {'status': 'NOT_RUN_SMOKE'}
    if d05:
        n05 = sum(r['morph']['n_total_sites'] for r in d05)
        x05n = sum(r['morph']['site_counts']['X_tier'] for r in d05)
        x05 = {'frame_id': DET05, 'tier_key': d05[0]['morph']['tier_key'], 'n_masks': len(d05), 'n_total_sites': n05,
               'x_tier_sites': x05n, 'status': 'PASS' if n05 == x05n else 'FAIL',
               'rule': 'every 05 (15.61 nm/px >= 12.13) site must be X_tier (detection-only, never thickness)'}
        if x05['status'] != 'PASS':
            raise SystemExit(f'HARD STOP: X_tier sanity failed on 05: {x05}')
    dev_tiers = sorted(k for k in strat['tiers'] if float(k) < CA.X_TIER_MIN_NM_PER_PX)

    # reserved C2 ensemble
    by_label: dict[str, dict[str, dict]] = {}
    for r in ens_res:
        by_label.setdefault(r['label'], {})[r['frame_id']] = r
    fr_recs = list(by_label['frozen'].values())
    md_recs = list(by_label['median'].values())
    p05_recs = list(by_label['fixed_p05'].values())
    rgp = pool_gaps([r['gaps'] for r in fr_recs])
    rgm = pool_gaps([r['gaps'] for r in md_recs])
    rg05 = pool_gaps([r['gaps'] for r in p05_recs])
    reserved_block = {
        'status': 'COMPLETED', 'role': ('SMOKE stand-in: F0 validation frames + C2 F0_s42 only (no reserved frame '
                                        'opened)' if smoke else 'sealed 8-frame reserved prospective pool (one-shot)'),
        'frames': sorted(eval_frames), 'ensemble': {k: v for k, v in ens.items() if k != 'logits'},
        'logits': ens['logits'], 'frozen_logit_thr': FROZEN_ENSEMBLE_LOGIT_THR,
        'site_taxonomy': pool_sites(fr_recs, 'reserved C2 ensemble at the frozen cutoff'),
        'tier_stratification': CA.stratify_sites_by_tier(strat_records(fr_recs)),
        'shifted_null_abstention': pool_null([r['shifted_null'] for r in fr_recs]),
        'gap_taxonomy': {'classes': list(CA.GAP_CLASSES), 'gap_counts': rgp['primary']['gap_counts'],
                         'secondary_gap_counts': rgp['secondary']['gap_counts'],
                         'subthreshold': rgp['primary']['subthreshold']},
        'continuity': rgp['primary']['continuity'], 'continuity_secondary': rgp['secondary']['continuity'],
        'no_silent_bridge': {'no_silent_bridge': all(r['no_silent_bridge']['no_silent_bridge'] and
                                                     r['gaps']['no_silent_bridge']['bridge_px_added_to_L_res'] == 0
                                                     for r in fr_recs), 'bridge_px_added_to_L_res': 0,
                             'diagnostic_layer': 'fixed_p05 (logit >= 0) ensemble mask'},
        'per_frame': {fid: {'px_nm': r['px_nm'], 'pred_fg_frac': r['pred_fg_frac'],
                            'site_counts': r['morph']['site_counts'], 'n_total_sites': r['morph']['n_total_sites'],
                            'tau_rail': r['morph']['tau_rail'], 'tau_densa': r['morph']['tau_densa'],
                            'm_grazing_excluded_frac': r['morph']['m_grazing_excluded_frac'],
                            'continuity': r['gaps']['continuity'], 'gap_counts': r['gaps']['gap_counts'],
                            'null_m_dual_frac': r['shifted_null']['null_m_dual_frac'],
                            'null_abstained_frac': r['shifted_null']['null_abstained_frac']}
                      for fid, r in sorted(by_label['frozen'].items())},
        'sensitivity_median': {'logit_thr': MEDIAN_ENSEMBLE_LOGIT_THR,
                               'site_taxonomy': pool_sites(md_recs, 'reserved C2 ensemble at the median cutoff'),
                               'continuity': rgm['primary']['continuity'],
                               'gap_counts': rgm['primary']['gap_counts']}}
    if not reserved_block['no_silent_bridge']['no_silent_bridge']:
        raise SystemExit('HARD STOP: silent bridge on the reserved ensemble')
    p05_bracket = {'logit_thr': FIXED_P05_LOGIT_THR, 'pooled': rg05['primary']['continuity'],
                   'pooled_secondary': rg05['secondary']['continuity'],
                   'per_frame': {fid: r['gaps']['continuity'] for fid, r in sorted(by_label['fixed_p05'].items())},
                   'bracket': {'frozen': [rgp['primary']['continuity']['C_lo'], rgp['primary']['continuity']['C_hi']],
                               'median': [rgm['primary']['continuity']['C_lo'], rgm['primary']['continuity']['C_hi']],
                               'fixed_p05': [rg05['primary']['continuity']['C_lo'],
                                             rg05['primary']['continuity']['C_hi']]},
                   'note': 'continuity sensitivity only; the frozen cutoff is the primary reserved operating point'}

    # H1-2b
    hm_by: dict[tuple[int, str], dict] = {(int(r['label'].split('_w')[1]), r['frame_id']): r for r in h_res}
    wdone = sorted(hm['models'])
    audits = {}
    for fid in sorted(eval_frames):
        if not wdone:
            break
        wm = {w: {'sites': hm_by[(w, fid)]['m_dual_sites']} for w in wdone}
        base = H1_2B_BASE_WIDTH if H1_2B_BASE_WIDTH in wm else wdone[0]
        a = CA.audit_brush_correspondence(wm, eval_frames[fid]['px'], match_nm=CA.H1_2B_MATCH_NM, base_width=base)
        for tk in ('tau_rail', 'tau_densa'):     # DEC-41c.1: logged beside (never replacing) width_shift_nm
            a[tk]['max_abs_shift_vs_base_nm'] = (CA.max_abs_shift_vs_base(a[tk], a['base_width_nm'])
                                                 if a['n_common'] > 0 else None)
        audits[fid] = a
    h1 = CA.evaluate_h1_2b_unrounded(audits, k_min=CA.H1_2B_K_MIN, max_shift_nm=CA.H1_2B_MAX_SHIFT_NM)
    retention = CA.summarize_width_retention(
        {fid: {w: hm_by[(w, fid)]['morph']['site_counts'] for w in wdone} for fid in sorted(eval_frames)} if wdone
        else {}, audits)
    manip = {'training_targets': manip_train,
             'reserved_masks': reserved_mask_check(hm['models'], cal, sorted(eval_frames)),
             'role': 'descriptive manipulation check (DEC-41c.1); never changes the H1-2b statistic or verdict'}
    h1.update(decision=DECISION, decisions=list(DECISIONS), shift_statistic=CA.H1_2B_SHIFT_STATISTIC,
              inconclusive_rule=CA.H1_2B_INCONCLUSIVE_RULE,
              inconclusive_alias=('INCONCLUSIVE' if h1['status'] == CA.UNRESOLVED else None),
              model_locked_before_reserved=MODEL_LOCKED_BEFORE_RESERVED, human_blind_lock_scope=HUMAN_BLIND_LOCK_SCOPE,
              per_width_retention_and_abstention=retention, manipulation_check=manip)
    h1.update(audits=audits, widths_trained=wdone, widths_frozen=list(CA.H1_2B_WIDTHS_NM),
              budget_stop=hm['budget_stop'], smoke=smoke,
              models={str(w): {**{k: v for k, v in m.items() if k not in ('train_logits',)}, 'calibration': cal[w]}
                      for w, m in hm['models'].items()},
              synthetic_brush_info=syn_info,
              per_width_site_counts={f'{fid}_w{w}': r['morph']['site_counts'] for (w, fid), r in sorted(hm_by.items())},
              protocol='F0 seed-42 retrain per brush width (frozen VFM_TRAIN, pi_u 0.025), global@p-only calibration '
                       'on its own 6 training frames, one inference on the evaluation frames, SF-09 audit at 50 nm, '
                       'unrounded max per-frame median shift <= 5.0 nm, k_min 8')

    gpu = {'device': device_name, 'rd_m4_gpu_hours': round(gpu_h, 4), 'gpu_wall_s': round(clock.s, 1),
           'parts_s': {k: round(v, 1) for k, v in sorted(clock.parts.items())}, 'cap_gpu_hours': M4_GPU_CAP_H,
           'ledger_written': False, 'measure': 'torch.cuda.synchronize()-bracketed (plain wall time on CPU smoke)'}
    rl = ledger.report()
    if smoke and rl['reserved_frames_read']:
        raise SystemExit('HARD STOP: smoke opened reserved frames')
    summary = {
        'schema_version': 'bm_1_11_rd_m4_summary/v2', 'spec': 'SPEC-1.11-RD-06', 'decision': DECISION,
        'decisions': list(DECISIONS), 'shift_statistic': CA.H1_2B_SHIFT_STATISTIC,
        'inconclusive_rule': CA.H1_2B_INCONCLUSIVE_RULE, 'model_locked_before_reserved': MODEL_LOCKED_BEFORE_RESERVED,
        'human_blind_lock_scope': HUMAN_BLIND_LOCK_SCOPE, 'date_jst': DATE_JST, 'smoke': smoke, 'command': command_string(argv),
        'site_taxonomy': site_tax, 'gap_taxonomy': gap_tax, 'continuity': continuity,
        'continuity_fixed_p05': {**gp05['primary']['continuity'], 'decision_rule': 'fixed_p05 (sensitivity)'},
        'continuity_per_frame_seed': {f'{r["frame_id"]}_{r["fold"]}_s{r["seed"]}': {
            'fold_cal': r['gaps']['continuity'], 'fixed_p05': r['gaps_fixed_p05']['continuity']} for r in cv_recs},
        'no_silent_bridge': pool_no_silent_bridge(cv_recs, 'fixed_p05 (logit >= 0) OOF mask'),
        'profile_width_nm': CA.PROFILE_WIDTH_NM, 'claim_ceiling': CA.DEC39_CLAIM_CEILING,
        'h1_2b': h1, 'gap_insertion': c2in['gap_insertion'],
        'tier_stratification': {**strat, 'dev_tiers': dev_tiers, 'x_tier_tiers':
                                sorted(k for k in strat['tiers'] if float(k) >= CA.X_TIER_MIN_NM_PER_PX)},
        'x_tier_sanity_05': x05, 'stroke_concordance': stroke_concordance_block(cv_recs),
        'shifted_null_abstention': pool_null([r['shifted_null'] for r in cv_recs]),
        'synthetic_gap_recall': known_gap_block(cv_recs),
        'reserved_c2_ensemble': reserved_block, 'reserved_fixed_p05_bracket': p05_bracket,
        'raw_brush_comparator': raw_brush_block(raw, cv_recs),
        'constant_median_comparator': constant_median_comparator(cv_recs),
        'read_ledger': rl, 'gpu': gpu,
        'licensing': {'dataset': DATASET_ATTRIBUTION, 'vfm': f'{VL.VFM_BASE_ID} ({VL.VFM_BASE_LICENCE}) @ '
                      f'{VL.VFM_BASE_REVISION}', 'code': 'MIT (mic_agent.bm_1_11; original)',
                      'figures_credit': DATASET_ATTRIBUTION},
        'frozen_operating_points': {'dev_cv': 'committed fold_cal global cutoff per (fold, seed)',
                                    'reserved_frozen_logit': FROZEN_ENSEMBLE_LOGIT_THR,
                                    'reserved_median_logit': MEDIAN_ENSEMBLE_LOGIT_THR,
                                    'fixed_p05_logit': FIXED_P05_LOGIT_THR},
        'c2_dev_inputs': {k: v for k, v in c2in.items() if k not in ('fold_cal_cutoffs',)} | {
            'fold_cal_cutoffs_logit': {f'{k}_s{s}': v for (k, s), v in sorted(c2in['fold_cal_cutoffs'].items())}},
        'c2_checkpoints': [_ck_public(c) for c in cks], 'inputs': {'split_sha256': sp['sha256'], 'm0_thresholds': m0},
        'freeze_manifest': ({k: v for k, v in fm.items() if k in ('path', 'sha256', 'verified')} if fm else
                            {'path': None, 'sha256': None, 'verified': False, 'note': 'smoke: not required'}),
        'forbidden_dependencies_absent': forbidden_modules_absent(),
        'wall_s': round(time.time() - t_start, 1)}
    summary = json.loads(json_bytes(summary))
    eval_frozen = {j[0]: {'zpath': j[2], 'thr_logit': FROZEN_ENSEMBLE_LOGIT_THR, 'morph_path': j[6]}
                   for j in ens_jobs if j[1] == 'frozen'}
    fig = export_figures(runs_dir / 'figures', runs_dir, summary, dev_recs,
                         {'dev': site_records(dev_recs), 'reserved': site_records(fr_recs)}, eval_frozen, smoke)
    summary['figures'] = json.loads(json_bytes(fig))
    CA.validate_summary_m4(summary)
    log('  validate_summary_m4: PASS')
    if smoke:
        if sha_file(REPO / LEDGER) != led_sha_before:
            raise SystemExit('HARD STOP: smoke changed the GPU ledger')
        summary['gpu']['ledger_sha256_unchanged'] = True
    else:
        write_gpu_ledger(clock, device_name, 'RD-M4: frozen 12-ckpt C2 ensemble on the 8 reserved frames + H1-2b '
                         f'F0_w retrains {wdone}')
        summary['gpu']['ledger_written'] = True
    write_json(out_dir / 'summary_m4.json', summary)
    (out_dir / 'NOTES.md').write_text(render_notes(summary), encoding='utf-8')
    log(f'wrote {rel(out_dir / "summary_m4.json")} + NOTES.md; H1-2b {h1["status"]}; reserved_frames_read '
        f'{rl["reserved_frames_read"]}; wall {time.time() - t_start:.1f}s')
    return 0


if __name__ == '__main__':
    sys.exit(main())
