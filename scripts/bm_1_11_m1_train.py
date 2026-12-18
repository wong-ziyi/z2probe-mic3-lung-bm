#!/usr/bin/env python3
"""RD-M1 for Challenge 1.11: autonomous B-5 baselines + Tier-1 native residual U-Net + L1 geometry (SPEC-1.11-RD-03).

Plan: ``knowledge/handoff/plan_1_11_redesigned_roadmap.md`` sections 2.2, 3.1, 5.2, 6.1-6.3; authorization DEC-41.
All numbers are **dev** (grouped 4-fold CV ``F0..F3`` over the 8 thickness-eligible reviewed TEM frames of one
specimen, ``Os80_IIb``; ``Os80_IIb_05`` is scored separately as detection stress only). Only the 9 reviewed TEM frames
are read: no reserved, unlabelled or SBF-SEM frame is opened.

Steps
1. Verify ``split_1_11_v1.sha256`` against the committed ``split_1_11_v1.json`` (B-2) - hard stop on mismatch.
2. Autonomous B-5 baselines on the identical folds: Sato dark / bright, Frangi dark (8/14/22/34 nm), ``rfs_4fold``
   (RFS1/RFS2 refitted per fold on the RD-02 ``eroded_rim_255 + confirmed_bg0`` labels, canonical 5 nm/px input only,
   probability mapped back with ``to_native``), ``all_foreground`` / ``all_background`` controls.
3. Prompted diagnostics copied from the frozen v2r2 summary into a separate table (never head-to-head).
4. ``NativeResUNet2D`` arms A0..A3 (grey) and B1 (13-ch L1 + best gated loss + 0.15 orientation loss) on
   ``F0..F3 x {42, 137, 2026}`` with an equal budget; B2 (EDT) recorded as disabled by gate.
5. Kill switches, ``selected_m1_arm``, GPU ledger, ``summary_m1.json`` and ``NOTES.md``.

Usage::

    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ~/.venvs/mic_toolcards/bin/python scripts/bm_1_11_m1_train.py
    ... --smoke     # 4 steps, 1 seed, writes only under runs/1_11_rd/m1_smoke (no ledger, no bench files)
    ... --refresh-report   # no training / no GPU: re-verify split, frame payloads and targets; recompute only
                           # report-level fields of the saved summary_m1.json (metric blocks must stay identical)

Frame access: the permitted set is derived from the frozen split (``tem_cv_folds`` val U ``Os80_IIb_05``) and checked
disjoint from the reserved / RD-M2 unlabelled / fold-locked / SBF-SEM pools; every frame file is opened through a
read ledger (``read_frame_png``) that verifies the image payload SHA-256 against the manifest before decoding.
"""
from __future__ import annotations

import argparse
import csv
import copy
import hashlib
import io
import json
import math
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
if str(REPO / 'src') not in sys.path:
    sys.path.insert(0, str(REPO / 'src'))

from mic_agent.bm_1_11 import DATA_REL, load_script_module, splits, targets  # noqa: E402
from mic_agent.bm_1_11 import eval_metrics as EM  # noqa: E402
from mic_agent.bm_1_11 import features_l1 as FL  # noqa: E402
from mic_agent.pilot_1_11 import baselines as PB  # noqa: E402
from mic_agent.pilot_1_11.dual_rail_dp import RailConfig, frame_noise  # noqa: E402

M0 = 'bench/results/2026-12-15-1-11-rd-m0'
SPLIT_JSON = f'{M0}/split_1_11_v1.json'
SPLIT_SHA = f'{M0}/split_1_11_v1.sha256'
BG_MANIFEST = f'{M0}/bg_confirmation_manifest.json'
V2R2 = 'bench/results/2026-12-15-bio-handoff-v2r2/summary_1_11_nonai.json'
DEFAULT_OUT = 'bench/results/2026-12-15-1-11-rd-m1'
DEFAULT_RUNS = 'runs/1_11_rd/m1'
LEDGER = 'runs/1_11_rd/gpu_budget_ledger.json'
DET05 = 'Os80_IIb_05'
SEEDS = (42, 137, 2026)
M1_GPU_CAP_H = 9.0
TOTAL_GPU_CAP_H = 24.0
FROZEN_PATHS = ('scripts/mic_1_11_eval.py', 'scripts/mic_bio_loss_registry.py', 'scripts/mic_1_11_nonai_benchmark.py',
                'scripts/pilot_1_11_cli.py', 'src/mic_agent/pilot_1_11/')

TRAIN = {'patch_size': 384, 'batch_size': 8, 'steps': 320, 'lr': 2e-3, 'weight_decay': 1e-4,
         'optimizer': 'AdamW', 'schedule': 'CosineAnnealingLR(T_max=steps)', 'amp': 'bfloat16',
         'sampling': {'fg_centered': 0.65, 'bg0_centered': 0.20, 'uniform': 0.15, 'centre_jitter_px': 96},
         'augmentation': 'full D4 (8 dihedral ops) via features_l1.transform_dihedral_sample, double-angle channels '
                         'and targets re-expressed in the new axes', 'base_channels': 24,
         'inference': {'tile_size': 512, 'stride': 256, 'blend': 'Hann', 'grid': 'native (never resampled)'},
         'threshold': EM.THRESHOLD, 'ori_loss_weight_b1': 0.15, 'lambda_edt': 0.0}
ARMS = {
    'A0_rough_L1': {'input': 'gray', 'loss': 'L1', 'target': 'rough_brush', 'ori_weight': 0.0,
                    'role': 'ablation comparator only (rough-brush labels)'},
    'A1_eroded_L1': {'input': 'gray', 'loss': 'L1', 'target': 'eroded_rim_255', 'ori_weight': 0.0, 'role': 'grayscale'},
    'A2_eroded_L4': {'input': 'gray', 'loss': 'L4', 'target': 'eroded_rim_255', 'ori_weight': 0.0, 'role': 'grayscale'},
    'A3_eroded_L6': {'input': 'gray', 'loss': 'L6', 'target': 'eroded_rim_255', 'ori_weight': 0.0, 'role': 'grayscale'},
    'B1_L1geom': {'input': 'l1', 'loss': None, 'target': 'eroded_rim_255', 'ori_weight': 0.15,
                  'role': 'L1 geometry ablation (13-ch input + orientation head)'},
}
GRAY_ARMS = ('A1_eroded_L1', 'A2_eroded_L4', 'A3_eroded_L6')
FBR_MAX = 0.10
PROMOTION = {'min_frame_wins': 7, 'n_frames': 8, 'bootstrap_B': 2000, 'ci': 0.95, 'seed': 2026,
             'metric': 'centerline_f1_50nm (per-frame mean over 3 seeds)',
             'note': 'descriptive dev promotion gate (plan 5.1); exact one-sided binomial tail p = 0.035 for 7/8, '
                     '0.0039 for 8/8 as reference only, not inferential population superiority'}
SELECTION_RULE = ('best grayscale = highest macro mean centerline_f1_50nm (8 TEM frames, mean over seeds) among '
                  'A1..A3 arms not dropped and with false_bridge_rate <= 0.10 (A1 first on ties); B1 replaces it only '
                  'if B1 passes the descriptive dev promotion gate (>= 7/8 paired frame wins AND frame-bootstrap 95% '
                  'CI of the mean paired difference excluding 0) AND B1 false_bridge_rate <= 0.10 AND <= the best '
                  'grayscale false_bridge_rate')

_G: dict[str, Any] = {}


# ================================================================================================ utilities ==
def log(*a) -> None:
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def git(*args: str) -> str | None:
    try:
        r = subprocess.run(['git', '-C', str(REPO), *args], capture_output=True, text=True, timeout=60)
    except Exception:
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def command_string(argv) -> str:
    exe = Path(sys.executable)
    interp = f'~/.venvs/{exe.parents[1].name}/bin/python' if '.venvs' in exe.parts else 'python'
    return ' '.join(['PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True', interp, 'scripts/bm_1_11_m1_train.py', *argv])


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(splits.canonical_json_bytes(obj))


def r4(v, n=4):
    return EM._r(v, n)


# ================================================================================================ step 0: split ==
def verify_split() -> dict:
    raw = (REPO / SPLIT_JSON).read_bytes()
    want = (REPO / SPLIT_SHA).read_text(encoding='utf-8').split()[0]
    got = sha256_bytes(raw)
    if got != want:
        raise SystemExit(f'HARD STOP (B-2): split_1_11_v1.json sha256 {got} != frozen {want}')
    committed = git('show', f'HEAD:{SPLIT_JSON}')
    if committed is None or committed.encode() != raw.strip():
        raise SystemExit('HARD STOP (B-2): split_1_11_v1.json differs from the committed version')
    split = json.loads(raw)
    splits.verify_split(split)
    return {'split': split, 'sha256': got}


# ================================================================================================ step 1: data ==
def manifest_rows() -> dict[str, dict]:
    with (REPO / DATA_REL / 'index' / 'manifest_mic_1_11.csv').open(newline='', encoding='utf-8') as fh:
        return {r['frame_id']: r for r in csv.DictReader(fh)}


def permitted_frames(split: dict) -> set[str]:
    """CV validation frames of ``split['tem_cv_folds']`` plus ``DET05``, derived from the frozen split itself.

    Hard stop unless the set is disjoint from every pool RD-M1 must not touch (reserved prospective, RD-M2
    unlabelled, fold-locked unlabelled) and equals the reviewed-TEM constant (two independent sources agree).
    """
    permitted = {f for v in split['tem_cv_folds'].values() for f in v['val']} | {DET05}
    for pool in prohibited_pools(split).values():
        if permitted & pool:
            raise SystemExit(f'HARD STOP: permitted frames overlap a prohibited pool: {sorted(permitted & pool)}')
    if permitted != set(splits.REVIEWED_TEM):
        raise SystemExit(f'HARD STOP: split CV + 05 frames {sorted(permitted)} != reviewed TEM {splits.REVIEWED_TEM}')
    return permitted


def prohibited_pools(split: dict) -> dict[str, set[str]]:
    sbf = {fid for fid, r in manifest_rows().items() if r['modality'] != 'TEM'}
    return {'reserved': set(split['reserved_prospective_pool']['frames']),
            'rd_m2_unlabelled': set(split['rd_m2_unlabelled_pool']['frames']),
            'fold_locked_unlabelled': set(split['fold_locked_unlabelled']),
            'sbfsem': sbf}


# Read ledger: every frame-derived file this process opens (frame_id -> repo-relative paths), and the frames whose
# image payload bytes were hashed against the manifest before decoding.
_OPENED_FRAMES: dict[str, list[str]] = {}
_PAYLOAD_VERIFIED: set[str] = set()
_PERMITTED: set[str] = set()


def read_frame_png(fid: str, path: Path, expected_sha256: str | None = None) -> np.ndarray:
    """Open one frame-derived PNG through the ledger: refuse non-permitted frames, read raw bytes, verify the
    payload SHA-256 (when the manifest gives one) **before** decoding, then decode from memory."""
    if fid not in _PERMITTED:
        raise SystemExit(f'HARD STOP: refusing to read non-permitted frame {fid}')
    _OPENED_FRAMES.setdefault(fid, []).append(splits.rel(path, REPO))
    data = path.read_bytes()
    if expected_sha256 is not None:
        got = sha256_bytes(data)
        if got != expected_sha256:
            raise SystemExit(f'HARD STOP: {fid} payload sha256 {got} != manifest {expected_sha256}')
        _PAYLOAD_VERIFIED.add(fid)
    with Image.open(io.BytesIO(data)) as im:
        return np.asarray(im)


def read_ledger_report(split: dict) -> dict:
    opened = set(_OPENED_FRAMES)
    pools = prohibited_pools(split)
    prohibited = set().union(*pools.values())
    rep = {'frames_read': sorted(opened),
           'frames_payload_sha256_verified': sorted(_PAYLOAD_VERIFIED),
           'prohibited_frames_opened': sorted(opened & prohibited),
           'unpermitted_frames_opened': sorted(opened - _PERMITTED),
           'reserved_frames_read': sorted(opened & pools['reserved']),
           'unlabelled_frames_read': sorted(opened & (pools['rd_m2_unlabelled'] | pools['fold_locked_unlabelled'])),
           'sbfsem_frames_read': sorted(opened & pools['sbfsem']),
           'frame_read_ledger': {f: sorted(set(p)) for f, p in sorted(_OPENED_FRAMES.items())},
           'frame_access_audit': 'observed read ledger (read_frame_png) vs permitted = split tem_cv_folds val U '
                                 '{Os80_IIb_05}; prohibited = reserved U rd_m2_unlabelled U fold_locked_unlabelled U '
                                 'SBF-SEM; image payload SHA-256 verified against manifest image_sha256 before decode'}
    if rep['prohibited_frames_opened'] or rep['unpermitted_frames_opened']:
        raise SystemExit(f'HARD STOP: prohibited / unpermitted frames opened: {rep}')
    if set(rep['frames_payload_sha256_verified']) != opened:
        raise SystemExit('HARD STOP: an opened frame image was not payload-verified')
    return rep


def load_frames(split: dict, bg_manifest: dict) -> dict[str, dict]:
    """The 9 reviewed TEM frames only (split CV val + 05); every read goes through ``read_frame_png``."""
    _PERMITTED.clear()
    _PERMITTED.update(permitted_frames(split))
    rows = manifest_rows()
    bg_by = {f['frame_id']: f for f in bg_manifest['frames']}
    gray = REPO / DATA_REL / 'preprocessed' / 'images_gray'
    strokes = REPO / DATA_REL / 'annotations' / 'masks_trinary'
    masks = REPO / 'runs' / '1_11_rd' / 'm0' / 'bg_masks'
    frames = {}
    for fid in sorted(_PERMITTED):
        r = rows[fid]
        if r['label_status'] != 'reviewed' or r['modality'] != 'TEM':
            raise SystemExit(f'{fid}: not a reviewed TEM frame')
        px = float(r['pixel_size_nm'])
        img = read_frame_png(fid, gray / f'{fid}.png', r['image_sha256']).astype(np.float32)
        raw = read_frame_png(fid, strokes / f'{fid}_mask.png')
        if not set(np.unique(raw).tolist()) <= {0, 1, 255}:
            raise SystemExit(f'{fid}: stroke mask not trinary')
        brush = raw == 1
        lumen = read_frame_png(fid, masks / f'{fid}_lumen.png') > 0
        rec = bg_by[fid]
        if targets.mask_sha256(lumen) != rec['confirmed_lumen_mask_sha256']:
            raise SystemExit(f'{fid}: lumen mask sha256 differs from bg_confirmation_manifest.json')
        eroded = targets.build_trinary_target(brush, px, lumen, mode='eroded_rim_255')
        rough = targets.build_trinary_target(brush, px, lumen, mode='rough_brush')
        targets.validate_trinary_target_contract(eroded, brush, lumen, px)
        targets.validate_trinary_target_contract(rough, brush, lumen, px)          # A0 target: same RD-02 contract
        if not np.array_equal(rough == 0, eroded == 0):
            raise SystemExit(f'{fid}: rough_brush and eroded_rim_255 targets disagree on bg=0')
        if targets.mask_sha256(rough == 0) != rec['mask_sha256']:
            raise SystemExit(f'{fid}: rough-target bg=0 mask sha256 differs from bg_confirmation_manifest.json')
        bg0 = eroded == 0
        if targets.mask_sha256(bg0) != rec['mask_sha256']:
            raise SystemExit(f'{fid}: rebuilt bg=0 mask sha256 differs from bg_confirmation_manifest.json')
        frames[fid] = {'px': px, 'img': img, 'brush': brush, 'bg0': bg0, 'eroded': eroded, 'rough': rough,
                       'norm_stats': FL.mad_stats(img), 'bg0_px': int(bg0.sum()),
                       'bg0_source': rec['method'], 'image_sha256': r['image_sha256']}
        log(f'  loaded {fid} px={px} brush={int(brush.sum())} core={int((eroded == 1).sum())} bg0={int(bg0.sum())}')
    return frames


def _geom_worker(fid: str):
    f = _G['frames'][fid]
    g = EM.build_frame_geometry(fid, f['img'], f['brush'], f['px'])
    plans, info = EM.plan_gap_insertions(fid, f['img'], f['brush'], f['bg0'], g) if fid != DET05 else ([], None)
    return fid, g, plans, info


# ================================================================================================ step 2: baselines ==
def classical_predict(name: str, img: np.ndarray, px: float) -> np.ndarray:
    nb = _G['nonai']
    if name == 'sato_dark_ridge':
        m, _ = nb.run_sato_ridge(img, px, black_ridges=True)
    elif name == 'sato_bright_ridge':
        m, _ = nb.run_sato_ridge(img, px, black_ridges=False)
    elif name == 'frangi_dark_ridge':
        m, _ = nb.run_frangi_ridge(img, px, black_ridges=True)
    elif name == 'all_foreground':
        return np.ones(img.shape, np.float32)
    elif name == 'all_background':
        return np.zeros(img.shape, np.float32)
    else:
        raise ValueError(name)
    return m.astype(np.float32)


def _eval_frame(prob, fid):
    f = _G['frames'][fid]
    return EM.evaluate_frame(prob, f['brush'], f['bg0'], _G['geom'][fid])


def _gap_records_from_crops(fid, pre: list, post: list):
    plans = _G['plans'].get(fid, [])
    it = iter([p for pair in zip(pre, post) for p in pair])
    res = EM.evaluate_artificial_gap_insertion(lambda crop, box: next(it), plans, _G['frames'][fid]['img'],
                                               _G['frames'][fid]['px'])
    return res['records']


def _classical_worker(args):
    name, fid = args
    f = _G['frames'][fid]
    prob = classical_predict(name, f['img'], f['px'])
    row = _eval_frame(prob, fid)
    gaps = []
    if fid != DET05:
        plans = _G['plans'][fid]
        pre = [classical_predict(name, f['img'][p.crop_box[0]:p.crop_box[2], p.crop_box[1]:p.crop_box[3]], f['px'])
               for p in plans]
        post = [classical_predict(name, p.edited_crop, f['px']) for p in plans]
        gaps = _gap_records_from_crops(fid, pre, post)
    return name, fid, row, gaps


# ---------------------------------------------------------------------------------------------- RFS (4-fold) --
RFS_CFG = PB.ForestConfig()


def _rfs_prepare(fid: str):
    f = _G['frames'][fid]
    noise = frame_noise(f['img'], f['px'], RailConfig(), 111)
    feats = PB.base_features(PB.canonical(f['img'], f['px'], RFS_CFG), noise['level_median'], noise['level_mad'],
                             RFS_CFG)
    labels = np.rint(PB.canonical(f['eroded'].astype(np.float32), f['px'], RFS_CFG, order=0)).astype(np.uint8)
    return fid, feats, labels, (noise['level_median'], noise['level_mad'])


def rfs_fit(feats, labels, test: str, train: list[str], cfg=RFS_CFG):
    """``pilot_1_11.baselines.forest_fold`` with the fitted models returned (identical sampling and seeds).

    The region is the whole canonical frame (autonomous: no painted-stroke proximity mask is used anywhere).
    """
    if test in train:
        raise ValueError('the validation frame is in the training set')
    rng = np.random.default_rng([cfg.seed, sum(map(ord, test))])
    pick = {}
    for f in train:
        idx = []
        for k in (0, 1):
            w = np.flatnonzero(labels[f].ravel() == k)
            idx.append(rng.choice(w, min(len(w), cfg.per_class_per_frame), replace=False))
        pick[f] = np.concatenate(idx)
    flat = lambda a: a.reshape(-1, a.shape[-1])
    halves = [sorted(train)[::2], sorted(train)[1::2]]
    stage1 = [PB._fit(np.concatenate([flat(feats[f])[pick[f]] for f in h]),
                      np.concatenate([labels[f].ravel()[pick[f]] for f in h]), cfg, cfg.seed + i)
              for i, h in enumerate(halves)]
    xs, ys = [], []
    for i, h in enumerate(halves):
        for f in h:
            region = np.ones(feats[f].shape[:2], bool)
            prob = PB._coarse_prob(stage1[1 - i], feats[f], region)
            xs.append(np.concatenate([flat(feats[f])[pick[f]], flat(PB.prob_features(prob, cfg))[pick[f]]], 1))
            ys.append(labels[f].ravel()[pick[f]])
    stage2 = PB._fit(np.concatenate(xs), np.concatenate(ys), cfg, cfg.seed + 2)
    return stage1, stage2


def rfs_predict(models, feat: np.ndarray, cfg=RFS_CFG) -> np.ndarray:
    stage1, stage2 = models
    region = np.ones(feat.shape[:2], bool)
    prob = 0.5 * (PB._coarse_prob(stage1[0], feat, region) + PB._coarse_prob(stage1[1], feat, region))
    return PB._coarse_prob(stage2, np.concatenate([feat, PB.prob_features(prob, cfg)], -1), region)


def _rfs_worker(args):
    fold, test = args
    folds = _G['split']['tem_cv_folds']
    train = sorted(f for k, v in folds.items() if k != fold for f in v['val'])
    models = rfs_fit(_G['rfs_feats'], _G['rfs_labels'], test, train)
    f = _G['frames'][test]
    prob = PB.to_native(rfs_predict(models, _G['rfs_feats'][test]), f['img'].shape, f['px'])
    row = _eval_frame(prob, test)
    gaps = []
    if test != DET05:
        med, mad = _G['rfs_level'][test]

        def crop_prob(crop):
            feat = PB.base_features(PB.canonical(crop, f['px'], RFS_CFG), med, mad, RFS_CFG)
            return PB.to_native(rfs_predict(models, feat), crop.shape, f['px'])
        plans = _G['plans'][test]
        pre = [crop_prob(f['img'][p.crop_box[0]:p.crop_box[2], p.crop_box[1]:p.crop_box[3]]) for p in plans]
        post = [crop_prob(p.edited_crop) for p in plans]
        gaps = _gap_records_from_crops(test, pre, post)
    parity = None
    if _G.get('rfs_parity_frame') == test and fold == _G.get('rfs_parity_fold'):
        ref = PB.forest_fold(_G['rfs_feats'], _G['rfs_labels'],
                             {g: np.ones(_G['rfs_feats'][g].shape[:2], bool) for g in train + [test]}, test, train,
                             RFS_CFG)
        mine = rfs_predict(models, _G['rfs_feats'][test])
        parity = {'frame': test, 'fold': fold, 'max_abs_diff_vs_pilot_forest_fold': float(np.abs(ref - mine).max())}
    return fold, test, train, row, gaps, prob.astype(np.float16), parity


# ================================================================================================ step 4: U-Net ==
def arm_input(arm_input: str, img: np.ndarray, px: float, stats) -> np.ndarray:
    if arm_input == 'gray':
        return FL.mad_normalize(img, stats=stats)[None]
    return FL.compute_l1_channels(img, px, norm_stats=stats)


def _l1_worker(fid):
    f = _G['frames'][fid]
    return fid, FL.compute_l1_channels(f['img'], f['px'], norm_stats=f['norm_stats'])


def _ori_worker(fid):
    f = _G['frames'][fid]
    u, w = FL.build_orientation_target(f['brush'], f['eroded'], f['px'])
    return fid, u, w


class PatchSampler:
    def __init__(self, frames: dict, train_ids: list[str], arm: dict, feats: dict, ori: dict, rng: np.random.Generator):
        self.frames, self.ids, self.arm, self.feats, self.ori, self.rng = frames, train_ids, arm, feats, ori, rng
        self.P = TRAIN['patch_size']
        self.pairs = FL.orientation_channel_pairs() if arm['input'] == 'l1' else ()
        self.fg = {f: np.flatnonzero(self.target(f).ravel() == 1) for f in train_ids}
        self.bg = {f: np.flatnonzero(frames[f]['bg0'].ravel()) for f in train_ids}

    def target(self, f):
        return self.frames[f]['rough' if self.arm['target'] == 'rough_brush' else 'eroded']

    def sample(self, n: int):
        P, rng = self.P, self.rng
        xs, ys, us, ws = [], [], [], []
        s = TRAIN['sampling']
        for _ in range(n):
            f = self.ids[rng.integers(len(self.ids))]
            h, w = self.frames[f]['img'].shape
            u = rng.random()
            if u < s['fg_centered'] and len(self.fg[f]):
                k = self.fg[f][rng.integers(len(self.fg[f]))]
                cr, cc = divmod(int(k), w)
                cr += int(rng.integers(-s['centre_jitter_px'], s['centre_jitter_px'] + 1))
                cc += int(rng.integers(-s['centre_jitter_px'], s['centre_jitter_px'] + 1))
            elif u < s['fg_centered'] + s['bg0_centered'] and len(self.bg[f]):
                k = self.bg[f][rng.integers(len(self.bg[f]))]
                cr, cc = divmod(int(k), w)
            else:
                cr, cc = int(rng.integers(h)), int(rng.integers(w))
            r0 = int(np.clip(cr - P // 2, 0, h - P))
            c0 = int(np.clip(cc - P // 2, 0, w - P))
            x = self.feats[f][:, r0:r0 + P, c0:c0 + P]
            y = self.target(f)[r0:r0 + P, c0:c0 + P]
            if self.ori is not None:
                uv = self.ori[f][0][:, r0:r0 + P, c0:c0 + P]
                wt = self.ori[f][1][r0:r0 + P, c0:c0 + P]
            else:
                uv, wt = np.zeros((2, P, P), np.float32), np.zeros((P, P), np.float32)
            op = int(rng.integers(8))
            x, y, uv, wt = FL.transform_dihedral_sample(x, y, uv, wt, op, self.pairs)
            xs.append(x)
            ys.append(y)
            us.append(uv)
            ws.append(wt)
        return np.stack(xs), np.stack(ys), np.stack(us), np.stack(ws)


def train_one(arm_name: str, arm: dict, loss_id: str, fold: str, fold_idx: int, seed: int, train_ids: list[str],
              feats: dict, ori: dict | None, device, steps: int):
    import torch
    from mic_agent.bm_1_11.models import NativeResUNet2D
    reg = load_script_module('mic_bio_loss_registry')
    torch.manual_seed(seed)
    model = NativeResUNet2D(in_channels=feats[train_ids[0]].shape[0], base_channels=TRAIN['base_channels']).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=TRAIN['lr'], weight_decay=TRAIN['weight_decay'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    crit = reg.BioLoss(loss_id)
    sampler = PatchSampler(_G['frames'], train_ids, arm, feats, ori, np.random.default_rng([seed, fold_idx]))
    skipped, losses = 0, []
    model.train()
    for step in range(steps):
        x, y, uv, wt = sampler.sample(TRAIN['batch_size'])
        xb = torch.from_numpy(x).to(device, non_blocking=True)
        yb = torch.from_numpy(y.astype(np.int64)).to(device, non_blocking=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = model(xb)
        with torch.autocast('cuda', enabled=False):
            loss = crit(out['bm_logits'].float(), yb)
            if loss is None:
                skipped += 1
                opt.zero_grad(set_to_none=True)
                sched.step()
                continue
            if arm['ori_weight'] > 0:
                lo = FL.orientation_cosine_loss_torch(out['ori_vec'].float(), torch.from_numpy(uv).to(device),
                                                      torch.from_numpy(wt).to(device))
                loss = loss + arm['ori_weight'] * lo
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        losses.append(float(loss.detach()))
    return model, {'skipped_steps': skipped, 'loss_first10': r4(np.mean(losses[:10]) if losses else None),
                   'loss_last10': r4(np.mean(losses[-10:]) if losses else None)}


def run_arm(arm_name: str, loss_id: str, seeds, steps: int, runs_dir: Path, device) -> dict:
    """Train every (fold, seed) model of one arm; keep OOF / 05 / gap-crop probabilities in ``_G['preds']``."""
    import torch
    from mic_agent.bm_1_11.models import predict_sliding_window
    arm = ARMS[arm_name]
    feats = _G['feats_l1'] if arm['input'] == 'l1' else _G['feats_gray']
    ori = _G['ori'] if arm['ori_weight'] > 0 else None
    folds = _G['split']['tem_cv_folds']
    gpu_s = 0.0
    train_info = {}
    oof: dict[str, dict] = {}
    for fi, fold in enumerate(sorted(folds)):
        val = list(folds[fold]['val'])
        train_ids = sorted(f for k, v in folds.items() if k != fold for f in v['val'])
        assert not set(train_ids) & set(val) and DET05 not in train_ids
        for seed in seeds:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            model, info = train_one(arm_name, arm, loss_id, fold, fi, seed, train_ids, feats, ori, device, steps)
            preds = {}
            for fid in val + [DET05]:
                prob, ov = predict_sliding_window(model, feats[fid], device, TRAIN['inference']['tile_size'],
                                                  TRAIN['inference']['stride'])
                preds[fid] = (prob.astype(np.float16), ov.astype(np.float16))
            crops = {}
            for fid in val:
                f = _G['frames'][fid]
                pre, post = [], []
                for p in _G['plans'][fid]:
                    r0, c0, r1, c1 = p.crop_box
                    xin = arm_input(arm['input'], f['img'][r0:r1, c0:c1], f['px'], f['norm_stats'])
                    pre.append(predict_sliding_window(model, xin, device, 512, 256)[0].astype(np.float16))
                    xin = arm_input(arm['input'], p.edited_crop, f['px'], f['norm_stats'])
                    post.append(predict_sliding_window(model, xin, device, 512, 256)[0].astype(np.float16))
                crops[fid] = (pre, post)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            gpu_s += dt
            ck = runs_dir / 'ckpt' / arm_name / f'{fold}_s{seed}.pt'
            ck.parent.mkdir(parents=True, exist_ok=True)
            torch.save({'state_dict': model.state_dict(), 'arm': arm_name, 'loss_id': loss_id, 'fold': fold,
                        'seed': seed, 'train_frames': train_ids, 'in_channels': model.in_channels,
                        'train_config': TRAIN}, ck)
            _G['preds'][(arm_name, fold, seed)] = {'preds': preds, 'crops': crops}
            for fid in val:
                oof.setdefault(fid, {})[f'prob_s{seed}'] = preds[fid][0]
                if arm['ori_weight'] > 0:
                    oof[fid][f'ori_s{seed}'] = preds[fid][1]
            oof.setdefault(DET05, {})[f'prob_{fold}_s{seed}'] = preds[DET05][0]
            train_info[f'{fold}_s{seed}'] = {**info, 'gpu_wall_s': round(dt, 2), 'train_frames': train_ids}
            log(f'  {arm_name} {fold} seed {seed}: {dt:.1f}s loss {info["loss_first10"]} -> {info["loss_last10"]}')
            del model
            torch.cuda.empty_cache()
    od = runs_dir / 'oof' / arm_name
    od.mkdir(parents=True, exist_ok=True)
    for fid, arrs in oof.items():
        np.savez_compressed(od / f'{fid}.npz', **arrs)
    return {'gpu_s': gpu_s, 'train_info': train_info, 'loss_id': loss_id}


def _neural_eval_worker(key):
    arm_name, fold, seed = key
    d = _G['preds'][key]
    rows, gaps = {}, []
    for fid, (prob, _) in d['preds'].items():
        rows[fid] = _eval_frame(prob.astype(np.float32), fid)
    for fid, (pre, post) in d['crops'].items():
        gaps += [{**r, 'frame_id': fid, 'fold': fold, 'seed': seed} for r in
                 _gap_records_from_crops(fid, [p.astype(np.float32) for p in pre], [p.astype(np.float32) for p in post])]
    return key, rows, gaps


# ================================================================================================ aggregation ==
def strip(row: dict) -> dict:
    return {k: v for k, v in row.items() if not k.startswith('_')}


def frame_table(rows_by_frame: dict[str, list[dict]]) -> dict[str, dict]:
    """Per frame: mean over the replicate rows (seeds or folds) of every headline / ablation metric."""
    out = {}
    for fid, rows in sorted(rows_by_frame.items()):
        out[fid] = {'n_replicates': len(rows), 'px_nm': rows[0]['px_nm'],
                    'headline': {k: EM.mean_of([r['headline'] for r in rows], k) for k in rows[0]['headline']},
                    'ablation_diagnostics': {'fg_dice_vs_rough_brush':
                                             EM.mean_of([r['ablation_diagnostics'] for r in rows],
                                                        'fg_dice_vs_rough_brush')},
                    'diagnostics': {k: EM.mean_of([r['diagnostics'] for r in rows], k) for k in rows[0]['diagnostics']}}
    return out


def method_record(rows_by_rep: dict[Any, dict[str, dict]], gaps_by_rep: dict[Any, list] | None, role: str,
                  extra: dict | None = None) -> dict:
    """``rows_by_rep[rep][fid]`` -> cohort record. A rep is one seed (neural) or the single deterministic run."""
    cv = [f for f in _G['cv_frames']]
    per_rep = {}
    for rep, rows in rows_by_rep.items():
        tem = [rows[f] for f in cv if f in rows]
        per_rep[rep] = EM.cohort_headline(tem, [r['_null_scores'] for r in tem],
                                          gaps_by_rep.get(rep) if gaps_by_rep is not None else None)
    keys = list(next(iter(per_rep.values())).keys())
    cohort = {k: EM.mean_of(list(per_rep.values()), k) for k in keys if k != 'n_frames'}
    cohort['n_frames'] = len(cv)
    cohort['n_replicates'] = len(per_rep)
    by_frame = {}
    for rep, rows in rows_by_rep.items():
        for f, r in rows.items():
            by_frame.setdefault(f, []).append(r)
    ft = frame_table({f: v for f, v in by_frame.items() if f in cv})
    det = frame_table({DET05: by_frame[DET05]}) if DET05 in by_frame else {}
    rec = {'role': role, 'prompted': False,
           'headline': {k: cohort.get(f'mean_{k}', cohort.get(k)) for k in EM.HEADLINE_METRICS},
           'cohort_tem8': cohort,
           'ablation_diagnostics': {'mean_fg_dice_vs_rough_brush':
                                    EM.mean_of([v['ablation_diagnostics'] for v in ft.values()],
                                               'fg_dice_vs_rough_brush')},
           'per_frame': ft,
           'per_replicate_cohort': {str(k): v for k, v in per_rep.items()},
           'detection_stress_05': ({'note': 'Os80_IIb_05 (15.61 nm/px): detection stress only, never thickness',
                                    **det[DET05]} if det else None)}
    if gaps_by_rep is not None:
        rec['gap_insertion_records'] = [g for rep in sorted(gaps_by_rep, key=str) for g in gaps_by_rep[rep]]
    if extra:
        rec.update(extra)
    return rec


def paired_gate(a: dict, b: dict, metric: str = 'centerline_f1_50nm') -> dict:
    """Descriptive dev promotion gate of ``b`` over ``a`` on the 8 CV frames (higher is better)."""
    fr = _G['cv_frames']
    da = np.array([a['per_frame'][f]['headline'][metric] for f in fr], float)
    db = np.array([b['per_frame'][f]['headline'][metric] for f in fr], float)
    d = db - da
    wins = int((d > 0).sum())
    rng = np.random.default_rng(PROMOTION['seed'])
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(PROMOTION['bootstrap_B'])])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    from scipy.stats import binom
    p = float(binom.sf(wins - 1, len(d), 0.5))
    return {'metric': metric, 'per_frame_delta': {f: r4(v) for f, v in zip(fr, d)}, 'frame_wins': wins,
            'n_frames': len(d), 'mean_delta': r4(d.mean()), 'bootstrap_ci95': [r4(lo), r4(hi)],
            'binomial_one_sided_p_reference': r4(p),
            'passes': bool(wins >= PROMOTION['min_frame_wins'] and lo > 0)}


# ================================================================================================ selection ==
CONTROLS = ('all_foreground', 'all_background')
NEURAL_SELECTION_RULE = ('neural_selection_passed = the selected neural arm has an evaluable false_bridge_rate <= 0.10 '
                         'AND passes the descriptive dev gate vs rfs_4fold AND its centerline_f1_50nm exceeds every '
                         'non-control autonomous baseline; otherwise selected_m1_arm is only the experimental neural '
                         'fallback')
BEST_AUTONOMOUS_RULE = ('best_autonomous_detector = argmax over every eligible autonomous candidate of (passes_fbr, '
                        'centerline_f1_50nm); eligible = every non-control autonomous_b5_baseline (controls '
                        'all_foreground / all_background excluded) plus, from tier1_neural_arms, only the selected '
                        'neural arm and only when neural_selection_passed (a failed neural fallback is never '
                        'eligible, whatever its F1); passes_fbr = false_bridge_rate <= 0.10 when evaluable, True when '
                        'no inserted gap was evaluable (dev, descriptive)')
BINARY_MASK_BASELINES = ('sato_dark_ridge', 'sato_bright_ridge', 'frangi_dark_ridge')


def _passes_fbr(rec: dict) -> bool:
    fbr = rec['headline'].get('false_bridge_rate')
    return True if fbr is None else bool(fbr <= FBR_MAX)


def autonomous_selection(auto: dict, neural: dict, selected: str, vs_rfs: dict) -> dict:
    """Separate the experimental neural fallback from the best autonomous detector (RD-M1 review rounds 1-2, B-5 / R-5).

    Eligibility does not depend on how the baselines score: a neural arm is eligible only if it is ``selected`` AND
    ``neural_selection_passed``. The ranking lists every candidate (``eligible`` flag first in the sort key) so the
    failed arms stay visible. Raises ``RuntimeError`` if a failed neural candidate would still come out on top.
    """
    cands = {**{m: r for m, r in auto.items() if m not in CONTROLS and 'headline' in r},
             **{m: r for m, r in neural.items() if 'headline' in r}}
    f1 = {m: (r['headline'].get('centerline_f1_50nm') or 0.0) for m, r in cands.items()}
    sel = neural[selected]['headline']
    sel_fbr = sel.get('false_bridge_rate')
    base_f1 = max(f1[m] for m in auto if m in cands)
    fbr_ok = bool(sel_fbr is not None and sel_fbr <= FBR_MAX)
    gate_ok = bool(vs_rfs.get('passes'))
    beat_ok = bool(f1[selected] > base_f1)
    passed = bool(fbr_ok and gate_ok and beat_ok)
    eligible = {m: (m in auto) or (m == selected and passed) for m in cands}
    rank = {m: (eligible[m], _passes_fbr(r), f1[m]) for m, r in cands.items()}
    ranking = sorted(cands, key=lambda m: rank[m], reverse=True)
    best = ranking[0]
    if not eligible[best]:
        raise RuntimeError(f'no eligible autonomous candidate; {best} is not eligible')
    if not passed and best in neural:
        raise RuntimeError(f'failed neural candidate {best} selected as best_autonomous_detector')
    auc = {m: r['headline'].get('window_roc_auc_all') for m, r in cands.items()}
    top_auc = max((m for m in cands if auc[m] is not None), key=lambda m: auc[m])
    hb, ha = cands[best]['headline'], cands[top_auc]['headline']
    cb = cands[best].get('cohort_tem8', {})
    coarse = (str(cands[best].get('score_map') or '').startswith('binary') or best in BINARY_MASK_BASELINES)
    auc_b = f'window_roc_auc_all {hb["window_roc_auc_all"]}' + (' from a binary mask, so coarse' if coarse else '')
    ha_fbr = ha.get('false_bridge_rate')
    if ha_fbr is None:
        auc_fbr = 'FBR n/a (no evaluable inserted gap)'
    elif ha_fbr > FBR_MAX:
        auc_fbr = f'but its thresholded map floods inserted gaps (false_bridge_rate {ha_fbr} > {FBR_MAX})'
    else:
        auc_fbr = f'and its thresholded map passes FBR (false_bridge_rate {ha_fbr} <= {FBR_MAX})'
    if passed:
        sel_txt = (f'selected_m1_arm {selected} (F1@50 {sel["centerline_f1_50nm"]}, false_bridge_rate {sel_fbr}) '
                   f'passed the neural selection criteria.')
    else:
        sel_txt = (f'selected_m1_neural_fallback {selected} (F1@50 {sel["centerline_f1_50nm"]}, false_bridge_rate '
                   f'{sel_fbr}) did not pass the neural selection criteria (FBR ok={fbr_ok}, paired_gate={gate_ok}, '
                   f'beat_baselines={beat_ok}).')
    note = (f'{best}: highest centerline_f1_50nm among eligible autonomous candidates under the FBR rule '
            f'(F1@50 {hb["centerline_f1_50nm"]}; shifted-null FP {hb.get("shifted_null_fp_pct")}%; false_bridge_rate '
            f'{hb.get("false_bridge_rate")} on {cb.get("n_gaps_evaluable")}/{cb.get("n_gaps_inserted")} evaluable '
            f'inserted gaps; {auc_b}). '
            f'{top_auc}: highest continuous ranking (window_roc_auc_all {ha["window_roc_auc_all"]}) {auc_fbr}. '
            f'{sel_txt} Dev only (grouped CV, one specimen); descriptive.')
    return {'selected_m1_neural_fallback': selected, 'neural_selection_passed': passed,
            'neural_selection_rule': NEURAL_SELECTION_RULE,
            'best_autonomous_detector': best, 'best_autonomous_detector_rule': BEST_AUTONOMOUS_RULE,
            'best_autonomous_detector_note': note,
            'best_continuous_ranker': top_auc,
            'best_autonomous_detector_ranking': [{'method': m, 'eligible': eligible[m], 'passes_fbr': rank[m][1],
                                                  'centerline_f1_50nm': f1[m],
                                                  'false_bridge_rate': cands[m]['headline'].get('false_bridge_rate'),
                                                  'window_roc_auc_all': auc[m]} for m in ranking]}


def rfs_compat_05(runs_dir: Path) -> dict:
    """``rfs_4fold`` F3-fold model on ``Os80_IIb_05`` (saved OOF ``prob_F3``, float16), for member1_compat_6_3."""
    z = np.load(runs_dir / 'oof' / 'rfs_4fold' / f'{DET05}.npz')
    row = _eval_frame(z['prob_F3'].astype(np.float32), DET05)
    return {k: EM.mean_of([row['headline']], k) for k in ('centerline_f1_50nm', 'cldice', 'confirmed_bg_fp_rate')} | {
        'source': f'{splits.rel(runs_dir, REPO)}/oof/rfs_4fold/{DET05}.npz key prob_F3 (float16 OOF map)'}


# ================================================================================================ main ==
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', default=DEFAULT_OUT)
    ap.add_argument('--runs', default=DEFAULT_RUNS)
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--smoke', action='store_true', help='4 steps, seed 42 only, runs/1_11_rd/m1_smoke only')
    ap.add_argument('--refresh-report', action='store_true',
                    help='no training / no GPU: re-verify split + frame payloads + targets, recompute report-level '
                         'fields (selection, frame-access audit, rfs 05 compat row) on the saved summary_m1.json')
    args = ap.parse_args(argv)
    if args.refresh_report:
        return refresh_report(args, argv)
    t_start = time.time()
    steps = 4 if args.smoke else TRAIN['steps']
    seeds = (42,) if args.smoke else SEEDS
    runs_dir = REPO / ('runs/1_11_rd/m1_smoke' if args.smoke else args.runs)
    out_dir = runs_dir / 'smoke_report' if args.smoke else REPO / args.out
    runs_dir.mkdir(parents=True, exist_ok=True)

    # ---- step 0 ----
    sp = verify_split()
    split = sp['split']
    log(f'split verified sha256={sp["sha256"]}')
    _G['split'] = split
    _G['cv_frames'] = [f for k in sorted(split['tem_cv_folds']) for f in split['tem_cv_folds'][k]['val']]
    bg_manifest = json.loads((REPO / BG_MANIFEST).read_text(encoding='utf-8'))
    frozen_before = git('status', '--porcelain', '--', *FROZEN_PATHS)
    if frozen_before is None or frozen_before.strip():
        raise SystemExit(f'HARD STOP: frozen 1.11 paths are not clean: {frozen_before!r}')

    # ---- step 1: data + geometry ----
    frames = load_frames(split, bg_manifest)
    _G['frames'] = frames
    _G['nonai'] = load_script_module('mic_1_11_nonai_benchmark')
    ctx = mp.get_context('fork')
    with ctx.Pool(min(args.workers, 9)) as pool:
        res = pool.map(_geom_worker, list(frames))
    _G['geom'] = {fid: g for fid, g, _, _ in res}
    _G['plans'] = {fid: p for fid, _, p, _ in res if fid != DET05}
    gap_plan_info = {fid: i for fid, _, _, i in res if i is not None}
    for fid, g, p, i in res:
        log(f'  geometry {fid}: pos windows {g.n_pos_windows} null windows {g.n_null_windows} '
            f'(blank {sum(g.blank)}) gaps {len(p)}')

    # ---- step 2: classical + controls ----
    t_cpu = time.time()
    classical = ('sato_dark_ridge', 'sato_bright_ridge', 'frangi_dark_ridge', 'all_foreground', 'all_background')
    jobs = [(n, f) for n in classical for f in frames]
    with ctx.Pool(args.workers) as pool:
        cres = pool.map(_classical_worker, jobs)
    auto: dict[str, Any] = {}
    for n in classical:
        rows = {f: r for nn, f, r, _ in cres if nn == n}
        gaps = [dict(g, frame_id=f) for nn, f, _, gg in cres if nn == n for g in gg]
        role = 'negative_control' if n.startswith('all_') else 'unprompted_classical_ridge'
        auto[n] = method_record({'det': rows}, {'det': gaps}, role, {
            'scales_nm': [8.0, 14.0, 22.0, 34.0] if not n.startswith('all_') else None,
            'min_sigma_px': 0.8 if not n.startswith('all_') else None,
            'implementation': ('scripts/mic_1_11_nonai_benchmark.py (frozen, read-only import)'
                               if not n.startswith('all_') else 'constant probability map'),
            'score_map': 'binary mask (0/1) for windows and FP; no continuous score' if not n.startswith('all_')
            else 'constant'})
        log(f'  {n}: F1@50 {auto[n]["headline"]["centerline_f1_50nm"]} AUC_all {auto[n]["headline"]["window_roc_auc_all"]}')

    # ---- RFS 4-fold ----
    with ctx.Pool(9) as pool:
        rp = pool.map(_rfs_prepare, list(frames))
    _G['rfs_feats'] = {f: a for f, a, _, _ in rp}
    _G['rfs_labels'] = {f: b for f, _, b, _ in rp}
    _G['rfs_level'] = {f: c for f, _, _, c in rp}
    _G['rfs_parity_frame'], _G['rfs_parity_fold'] = 'Os80_IIb_17', 'F0'
    folds = split['tem_cv_folds']
    rjobs = [(k, f) for k in sorted(folds) for f in folds[k]['val']] + [(k, DET05) for k in sorted(folds)]
    with ctx.Pool(min(args.workers, len(rjobs))) as pool:
        rres = pool.map(_rfs_worker, rjobs)
    cv_rows, rows05 = {}, []
    gaps = []
    fold_rec = {}
    parity = None
    oof_rfs = {}
    for fold, test, train, row, gg, prob, par in rres:
        if test == DET05:
            rows05.append(row)
            oof_rfs.setdefault(DET05, {})[f'prob_{fold}'] = prob
        else:
            cv_rows[test] = row
            gaps += [dict(g, frame_id=test, fold=fold) for g in gg]
            fold_rec.setdefault(fold, {'val': [], 'train': train})['val'].append(test)
            oof_rfs.setdefault(test, {})['prob'] = prob
        parity = parity or par
    rfs_rec = method_record({'det': cv_rows}, {'det': gaps}, 'unprompted_learned_baseline')
    rfs_05 = frame_table({DET05: rows05})[DET05]
    rfs_rec['detection_stress_05'] = {'note': 'Os80_IIb_05 scored by each of the 4 fold models (mean)', **rfs_05}
    rfs_rec.update({
        'folds': {k: {'val': sorted(v['val']), 'train': sorted(v['train'])} for k, v in sorted(fold_rec.items())},
        'labels': 'RD-02 eroded_rim_255 + confirmed_bg0 (DEC-41 audited empty-lumen fallback); canonical 5 nm/px '
                  'grid for RFS input only (order-0 label resampling), probability mapped back with to_native; no '
                  'width or thickness is read on the 5 nm/px grid',
        'features_config': RFS_CFG.as_dict(), 'region': 'whole frame (no painted-stroke proximity mask)',
        'implementation': 'pilot_1_11.baselines forest_fold logic (RFS1 two halves -> RFS2) returning the models; '
                          'parity vs pilot forest_fold checked on one frame',
        'parity_check': parity,
        'bg0_per_frame': {f: {'bg0_px': frames[f]['bg0_px'], 'source': frames[f]['bg0_source']} for f in frames},
        'frames_lacking_bg0': [f for f in frames if frames[f]['bg0_px'] == 0]})
    auto['rfs_4fold'] = rfs_rec
    od = runs_dir / 'oof' / 'rfs_4fold'
    od.mkdir(parents=True, exist_ok=True)
    for fid, arrs in oof_rfs.items():
        np.savez_compressed(od / f'{fid}.npz', **arrs)
    log(f'  rfs_4fold: F1@50 {rfs_rec["headline"]["centerline_f1_50nm"]} AUC_all '
        f'{rfs_rec["headline"]["window_roc_auc_all"]} parity {parity}')
    del _G['rfs_feats'], _G['rfs_labels']
    cpu_baseline_s = time.time() - t_cpu

    # ---- step 3: prompted diagnostics (frozen v2r2) ----
    v2 = json.loads((REPO / V2R2).read_text(encoding='utf-8'))
    agg = v2['aggregates']['tem_8_thickness_eligible']
    keep = ('mean_centerline_f1_50nm', 'mean_centerline_f1_25nm', 'mean_cldice_vs_brush', 'mean_ms_dice_vs_brush',
            'mean_assd_nm', 'window_roc_auc', 'mean_shifted_null_profile_fp_pct', 'pooled_shifted_null_fp_rate_pct',
            'mean_abstention_pct', 'n_on_bm_windows', 'n_null_windows', 'max_brush_width_shift_nm')
    prompted = {'source': V2R2, 'source_sha256': sha256_bytes((REPO / V2R2).read_bytes()),
                'split': v2['split'], 'role': 'prompted (seeded by the reviewer-painted strokes); separate table, never '
                'compared head-to-head with autonomous methods',
                'note': 'copied verbatim from the frozen v2r2 run; not re-run; v2r2 window_roc_auc has no non-blank '
                        'variant; rough-brush fgDice deliberately not copied',
                'methods': {m: {k: agg[m].get(k) for k in keep} for m in
                            ('dual_rail_dp', 'dual_rail_dp_zero_center', 'biophysical_combo')}}

    # ---- step 4: U-Net arms ----
    import torch
    device = torch.device('cuda')
    _G['feats_gray'] = {f: FL.mad_normalize(frames[f]['img'], stats=frames[f]['norm_stats'])[None] for f in frames}
    with ctx.Pool(9) as pool:
        _G['feats_l1'] = dict(pool.map(_l1_worker, list(frames)))
        _G['ori'] = {f: (u, w) for f, u, w in pool.map(_ori_worker, list(frames))}
    for f in frames:
        log(f'  L1 {f}: channels {_G["feats_l1"][f].shape} ori-valid px {int(_G["ori"][f][1].sum())}')
    _G['preds'] = {}
    neural: dict[str, Any] = {}
    run_meta: dict[str, Any] = {}
    gpu_s_total = 0.0

    def evaluate_arm(arm_name):
        keys = [k for k in _G['preds'] if k[0] == arm_name]
        with ctx.Pool(min(args.workers, len(keys))) as pool:
            ev = pool.map(_neural_eval_worker, keys)
        rows_by_seed: dict[int, dict] = {}
        gaps_by_seed: dict[int, list] = {}
        det05: list = []
        for (a, fold, seed), rows, gg in ev:
            for fid, r in rows.items():
                if fid == DET05:
                    det05.append(r)
                else:
                    rows_by_seed.setdefault(seed, {})[fid] = r
            gaps_by_seed.setdefault(seed, []).extend(gg)
        rec = method_record(rows_by_seed, gaps_by_seed, ARMS[arm_name]['role'])
        rec['detection_stress_05'] = {'note': 'Os80_IIb_05 scored by every (fold, seed) model (mean); detection '
                                              'stress only, never thickness', **frame_table({DET05: det05})[DET05]}
        rec.update({'input': ARMS[arm_name]['input'], 'loss_id': run_meta[arm_name]['loss_id'],
                    'target': ARMS[arm_name]['target'], 'ori_loss_weight': ARMS[arm_name]['ori_weight'],
                    'lambda_edt': 0.0, 'seeds': list(seeds), 'budget': {k: TRAIN[k] for k in
                                                                        ('patch_size', 'batch_size', 'lr')} | {'steps': steps},
                    'gpu_wall_s': round(run_meta[arm_name]['gpu_s'], 1),
                    'train_runs': run_meta[arm_name]['train_info']})
        for k in [k for k in _G['preds'] if k[0] == arm_name]:
            del _G['preds'][k]
        return rec

    for arm_name in ('A0_rough_L1',) + GRAY_ARMS:
        log(f'training {arm_name}')
        run_meta[arm_name] = run_arm(arm_name, ARMS[arm_name]['loss'], seeds, steps, runs_dir, device)
        gpu_s_total += run_meta[arm_name]['gpu_s']
        neural[arm_name] = evaluate_arm(arm_name)
        h = neural[arm_name]['headline']
        log(f'  {arm_name}: F1@50 {h["centerline_f1_50nm"]} AUC_all {h["window_roc_auc_all"]} '
            f'FBR {h["false_bridge_rate"]} (n_eval {neural[arm_name]["cohort_tem8"].get("n_gaps_evaluable")})')

    # ---- kill switches (grayscale) ----
    kills: dict[str, Any] = {}
    for a in GRAY_ARMS:
        fbr = neural[a]['headline']['false_bridge_rate']
        dropped = False
        reason = None
        if ARMS[a]['loss'] in ('L4', 'L6'):
            if fbr is None:
                dropped, reason = True, 'false_bridge_rate not evaluable (no evaluable insertions); cannot verify gate'
            elif fbr > FBR_MAX:
                dropped, reason = True, f'mean false_bridge_rate {fbr} > {FBR_MAX}'
        kills[a] = {'false_bridge_rate': fbr, 'passes_fbr_gate': fbr is not None and fbr <= FBR_MAX,
                    'dropped': dropped, 'reason': reason}
    cands = [a for a in GRAY_ARMS if not kills[a]['dropped'] and kills[a]['passes_fbr_gate']]
    if cands:
        best_gray = max(cands, key=lambda a: (neural[a]['headline']['centerline_f1_50nm'] or -1, -GRAY_ARMS.index(a)))
        best_gray_note = None
    else:
        best_gray = 'A1_eroded_L1'
        best_gray_note = 'no grayscale arm passed false_bridge_rate <= 0.10; fell back to A1 (L1, simplest) for B1'
    b1_loss = ARMS[best_gray]['loss']
    log(f'best grayscale {best_gray} (loss {b1_loss}); training B1 with it')
    run_meta['B1_L1geom'] = run_arm('B1_L1geom', b1_loss, seeds, steps, runs_dir, device)
    gpu_s_total += run_meta['B1_L1geom']['gpu_s']
    neural['B1_L1geom'] = evaluate_arm('B1_L1geom')
    neural['B2_edt'] = {'role': 'interior EDT head', 'status': 'DISABLED_BY_GATE (lambda_EDT=0.0; no independent '
                        'clean boundaries on training frames)', 'prompted': False, 'trained': False}
    gate_b1 = paired_gate(neural[best_gray], neural['B1_L1geom'])
    b1_fbr = neural['B1_L1geom']['headline']['false_bridge_rate']
    g_fbr = neural[best_gray]['headline']['false_bridge_rate']
    b1_fbr_ok = b1_fbr is not None and b1_fbr <= FBR_MAX and (g_fbr is None or b1_fbr <= g_fbr)
    b1_promoted = bool(gate_b1['passes'] and b1_fbr_ok)
    kills['B1_L1geom'] = {'paired_gate_vs_best_grayscale': gate_b1, 'false_bridge_rate': b1_fbr,
                          'best_grayscale_false_bridge_rate': g_fbr, 'fbr_ok': b1_fbr_ok,
                          'dropped': not b1_promoted,
                          'reason': None if b1_promoted else
                          ('no paired dev improvement (descriptive gate failed)' if not gate_b1['passes'] else
                           'false_bridge_rate > 0.10 or worse than best grayscale')}
    selected = 'B1_L1geom' if b1_promoted else best_gray
    vs_rfs = paired_gate(auto['rfs_4fold'], neural[selected])
    vs_a0 = paired_gate(neural['A0_rough_L1'], neural[best_gray])

    # ---- compat slice (F3 models: train F0+F1+F2, val 46, 38 + 05) ----
    compat = {'definition': 'member1_compat_6_3: train F0+F1+F2 (6 frames), val F3 (Os80_IIb_46, Os80_IIb_38) + '
                            'Os80_IIb_05; numbers from the F3-fold models only; secondary comparison bridge',
              'val_frames': split['member1_compat_6_3']['val'], 'methods': {}}
    for name, rec in list(neural.items()) + list(auto.items()):
        if 'per_frame' not in rec:
            continue
        fr = [f for f in split['tem_cv_folds']['F3']['val']]
        compat['methods'][name] = {
            'mean_centerline_f1_50nm_F3': EM.mean_of([rec['per_frame'][f]['headline'] for f in fr], 'centerline_f1_50nm'),
            'mean_cldice_F3': EM.mean_of([rec['per_frame'][f]['headline'] for f in fr], 'cldice'),
            'mean_confirmed_bg_fp_rate_F3': EM.mean_of([rec['per_frame'][f]['headline'] for f in fr],
                                                       'confirmed_bg_fp_rate')}
    # F3-only 05 numbers for neural arms (recomputed from OOF files)
    for name in [n for n in neural if 'train_runs' in neural[n]]:
        z = np.load(runs_dir / 'oof' / name / f'{DET05}.npz')
        rows05 = [_eval_frame(z[k].astype(np.float32), DET05) for k in z.files if k.startswith('prob_F3_')]
        compat['methods'][name]['Os80_IIb_05_F3_models'] = {
            k: EM.mean_of([r['headline'] for r in rows05], k) for k in ('centerline_f1_50nm', 'cldice',
                                                                        'confirmed_bg_fp_rate')}
    compat['methods']['rfs_4fold']['Os80_IIb_05_F3_models'] = rfs_compat_05(runs_dir)
    selection = autonomous_selection(auto, neural, selected, vs_rfs)

    # ---- GPU ledger ----
    gpu_h = gpu_s_total / 3600.0
    ledger_path = REPO / LEDGER
    ledger = json.loads(ledger_path.read_text(encoding='utf-8')) if ledger_path.is_file() else {
        'schema_version': '1_11_rd_gpu_budget_ledger/v1', 'cap_gpu_hours': TOTAL_GPU_CAP_H, 'milestones': {}}
    if not args.smoke:
        ledger['milestones']['RD-M1'] = {'gpu_hours': round(gpu_h, 4), 'gpu_wall_s': round(gpu_s_total, 1),
                                         'cap_gpu_hours': M1_GPU_CAP_H, 'device': torch.cuda.get_device_name(0),
                                         'measure': 'torch.cuda.synchronize()-bracketed wall time of every U-Net '
                                                    'training + inference run (CPU baselines excluded)',
                                         'note': 'A0..A3 + B1 x F0..F3 x 3 seeds, 320 steps each'}
        ledger['total_gpu_hours'] = round(sum(m['gpu_hours'] for m in ledger['milestones'].values()), 4)
        if gpu_h > M1_GPU_CAP_H or ledger['total_gpu_hours'] > TOTAL_GPU_CAP_H:
            log('WARNING: GPU budget exceeded')
        write_json(ledger_path, ledger)

    # ---- summary ----
    for rec in list(auto.values()) + list(neural.values()):
        rec.pop('_null_scores', None)
    summary = {
        'schema_version': 'bm_1_11_rd_m1/v1', 'spec': 'SPEC-1.11-RD-03', 'date_jst': '2026-12-15',
        'challenge': '1.11', 'authorization': 'DEC-41 (LLM-Wiki/decisions.md)',
        'plan': 'knowledge/handoff/plan_1_11_redesigned_roadmap.md sections 2.2, 3.1, 5.2, 6.1-6.3',
        'command': command_string(argv if argv is not None else sys.argv[1:]),
        'git_base_commit': git('rev-parse', 'HEAD'),
        'smoke': bool(args.smoke),
        'split': {'path': SPLIT_JSON, 'sha256': sp['sha256'], 'verified_before_training': True},
        'split_label': 'dev only: grouped 4-fold CV (F0..F3) over the 8 thickness-eligible reviewed TEM frames of one '
                       'specimen (Os80_IIb); nothing here is held-out or fresh',
        **read_ledger_report(split),
        'cv_frames': _G['cv_frames'], 'detection_only_frame': DET05,
        'headline_metrics': list(EM.HEADLINE_METRICS),
        'headline_note': 'overlap metrics are agreement with the rough hand-painted brush (vs_rough_brush), never '
                         'physical truth; rough-brush fgDice is reported only under ablation_diagnostics',
        'protocol': {
            'threshold': EM.THRESHOLD, 'null_shifts_nm': list(EM.NULL_SHIFTS_NM), 'null_clear_of_paint_nm':
                EM.NULL_CLEAR_NM, 'window_sites': EM.WINDOW_SITES, 'site_score': 'max prob over +-50 nm along the '
                'normal (pilot response_at_sites)', 'nonblank_rule': 'pilot_1_11/pipeline.py:_blank (median local SD '
                '(31 px box) along the window < 0.5 * frame level_mad -> blank)',
            'shifted_null_fp_pct': 'share of eligible shifted-null sites with site score >= 0.5',
            'confirmed_bg_fp_rate': 'null_fp_area_rate(prob >= 0.5, RD-M0 bg=0 mask)',
            'gap_insertion': {k: (list(v) if isinstance(v, tuple) else v) for k, v in EM.GAP.items()},
            'gap_insertion_rules': 'segments chosen from brush geometry only (eligible sites, chord deviation <= 15 nm '
                                   'over 400 nm, salted-hash order, centres >= 1 um apart); bg0 texture patch '
                                   'spliced with 10 nm feather; evaluable = unedited prediction present over the gap '
                                   'AND edited prediction present on both flanks (>= 50 %)',
            'train': TRAIN | {'steps': steps}, 'arms': ARMS, 'seeds': list(seeds),
            'kill_switches': {'fbr_max': FBR_MAX, 'promotion_gate': PROMOTION, 'selection_rule': SELECTION_RULE},
            'frozen_before_run': 'every parameter above is fixed in scripts/bm_1_11_m1_train.py and '
                                 'src/mic_agent/bm_1_11/eval_metrics.py before the first RD-M1 run (B-2)'},
        'gap_plan_info': gap_plan_info,
        'autonomous_b5_baselines': auto,
        'tier1_neural_arms': neural,
        'prompted_diagnostics': prompted,
        'kill_switches': kills,
        'best_grayscale_arm': best_gray, 'best_grayscale_note': best_gray_note, 'b1_loss_id': b1_loss,
        'selected_m1_arm': selected, **selection,
        'selection_rule': SELECTION_RULE,
        'selected_vs_rfs_4fold_paired': vs_rfs,
        'best_grayscale_vs_A0_rough_paired': vs_a0,
        'member1_compat_6_3': compat,
        'gpu': {'gpu_hours_rd_m1': round(gpu_h, 4), 'gpu_wall_s': round(gpu_s_total, 1),
                'cap_rd_m1_gpu_hours': M1_GPU_CAP_H, 'cumulative_gpu_hours': ledger.get('total_gpu_hours'),
                'cap_total_gpu_hours': TOTAL_GPU_CAP_H, 'device': torch.cuda.get_device_name(0),
                'within_caps': bool(gpu_h <= M1_GPU_CAP_H and (ledger.get('total_gpu_hours') or 0) <= TOTAL_GPU_CAP_H)},
        'cpu_baseline_wall_s': round(cpu_baseline_s, 1),
        'wall_time_s': round(time.time() - t_start, 1),
        'artifacts_local_only': {'oof': f'{splits.rel(runs_dir, REPO)}/oof/<arm>/<frame>.npz',
                                 'checkpoints': f'{splits.rel(runs_dir, REPO)}/ckpt/<arm>/<fold>_s<seed>.pt',
                                 'ledger': LEDGER},
        'caveats': [
            'single specimen (Os80_IIb); all numbers are dev (grouped CV) and descriptive',
            'overlap metrics are agreement with a rough brush; off-brush BM is unknown, so precision against the '
            'brush understates true precision for every method alike',
            'bg=0 labels are the DEC-41 audited empty-lumen fallback (automated, not human-confirmed); '
            'confirmed_bg_fp_rate is measured on the same automated masks',
            'artificial-gap insertion splices bright lumen texture; it tests bridging of an abrupt, high-contrast '
            'break, not of a subtle biological interruption',
            'classical ridge baselines are scored with their binary masks (no continuous score), so their window '
            'AUCs are coarse',
            'B1 bundles two changes (13-ch L1 input and the 0.15 orientation loss); it cannot attribute an effect to '
            'either alone', SELECTION_CAVEAT],
    }
    EM.validate_rd_m1_report_separation(summary, split)
    frozen_after = git('status', '--porcelain', '--', *FROZEN_PATHS)
    summary['frozen_paths_clean_after_run'] = frozen_after is not None and not frozen_after.strip()
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / 'summary_m1.json', summary)
    (out_dir / 'NOTES.md').write_text(render_notes(summary), encoding='utf-8')
    log(f'done: selected {selected}; GPU {gpu_h:.3f} h; wall {time.time() - t_start:.0f} s -> {out_dir}')
    return 0


# ================================================================================================ refresh ==
SELECTION_CAVEAT = ('best_autonomous_detector is ranked under an FBR rule that lets a method with few or no evaluable '
                    'inserted gaps pass (a gap is evaluable only if the unedited prediction covers it); for a sparse '
                    'binary-mask baseline such as frangi_dark_ridge the FBR is weak evidence and the window AUC is '
                    'coarse (see best_autonomous_detector_note for the evaluable-gap count)')
# Report blocks holding measured numbers: --refresh-report must leave every one of them byte-identical.
METRIC_KEYS = ('autonomous_b5_baselines', 'tier1_neural_arms', 'prompted_diagnostics', 'kill_switches',
               'best_grayscale_arm', 'best_grayscale_note', 'b1_loss_id', 'selected_m1_arm', 'selected_vs_rfs_4fold_paired',
               'best_grayscale_vs_A0_rough_paired', 'gpu', 'gap_plan_info', 'protocol', 'split', 'cv_frames',
               'command', 'git_base_commit', 'wall_time_s', 'cpu_baseline_wall_s', 'frozen_paths_clean_after_run')
R1_REVIEW = {
    'path': 'runs/1_11_rd/reviews/rd_m1_r1_gpt63.md', 'round': 1,
    'reviewer_model': 'gpt-6.3-astra (as named by the orchestrator brief and the file name; blind, read-only)',
    'verdict': 'REQUEST_CHANGES', 'findings': {'MUST_FIX': 3, 'SHOULD_FIX': 4, 'MINOR': 1},
    'remediation_author': 'claude-opus-5-5',
    'remediation': {
        'best_autonomous_detector': 'no longer the failed neural fallback; selected_m1_neural_fallback + '
                                    'neural_selection_passed added; ranked over all autonomous candidates',
        'd4_orientation_target': 'exactness claim narrowed in features_l1 docstrings (skeletonize is not exactly D4); '
                                 'training builds (u, w) once on the native frame; rectangle counterexample tested',
        'challenge_2_4_paths': 'not a code change: the RD-M1 commit stages RD-M1 paths by name and excludes every '
                               'Challenge 2.4 path (G-2)',
        'frame_access_audit': 'read ledger + payload SHA-256 before decode; frames_read / prohibited lists observed',
        'rough_target': 'A0 rough_brush target validated against the RD-02 contract and the bg=0 digest',
        'hessian_trace': 'documented as the compressed Laplacian trace with its saddle / longitudinal limitation; '
                         'formula unchanged so B1 checkpoints stay reproducible; saddle test added',
        'tests': 'summary required by default (MIC_ALLOW_MISSING_M1_SUMMARY=1 to bypass); independent NumPy D4 '
                 'reference; rectangle and saddle tests',
        'rfs_05_compat_row': 'rfs_4fold Os80_IIb_05_F3_models filled from saved OOF prob_F3'},
    'round_2': 'REQUEST_CHANGES (runs/1_11_rd/reviews/rd_m1_r2_gpt63.md)'}
R2_REVIEW = {
    'path': 'runs/1_11_rd/reviews/rd_m1_r2_gpt63.md', 'round': 2,
    'reviewer_model': 'gpt-6.3-astra (as named by the file name; the review calls itself a direct independent Codex '
                      'review; blind, read-only)',
    'verdict': 'REQUEST_CHANGES',
    'round_1_closeout': {'closed': ['MUST_FIX #2 D4 equivariance', 'MUST_FIX #3 git isolation', 'SHOULD_FIX #1-#4',
                                    'MINOR #1 rfs 05 compat row'],
                         'open': ['MUST_FIX #1 autonomous selection']},
    'findings': {'MUST_FIX': 1, 'SHOULD_FIX': 0, 'MINOR': 0},
    'remediation_author': 'claude-opus-5-5',
    'remediation': {
        'best_autonomous_detector': 'eligibility made explicit and independent of baseline F1: a neural arm is '
                                    'eligible only if it is the selected arm AND neural_selection_passed; invariant '
                                    'guard raises if a failed neural candidate comes out on top; ranking carries an '
                                    'eligible flag',
        'best_autonomous_detector_note': 'no longer contradicts its inputs: "binary mask, so coarse" only for binary '
                                         'score maps; FBR flood clause only when false_bridge_rate > 0.10; '
                                         'selected-arm sentence states pass / fail with its three criteria',
        'tests': 'failed-fallback (F1 0.20, FBR 0.05, gate fail), passing-arm (gate pass) and baseline-only '
                 '(rfs_4fold) synthetic cases'},
    'round_3': 'pending'}


def _geom_only_worker(fid: str):
    f = _G['frames'][fid]
    return fid, EM.build_frame_geometry(fid, f['img'], f['brush'], f['px'])


def _file_sha(p: Path) -> str | None:
    return sha256_bytes(p.read_bytes()) if p.is_file() else None


def refresh_report(args, argv) -> int:
    """Re-derive report-level fields on the saved RD-M1 summary without training (no GPU, no ledger write).

    Re-runs step 0 (split digest) and step 1 (ledgered frame reads, payload SHA-256, eroded + rough target contracts)
    and the window geometry; fills the ``rfs_4fold`` 05 compat row from the saved OOF ``prob_F3``; recomputes the
    selection / frame-access fields; hard-stops if any measured block in ``METRIC_KEYS`` would change.
    """
    if args.smoke:
        raise SystemExit('--refresh-report and --smoke are exclusive')
    t0 = time.time()
    runs_dir, out_dir = REPO / args.runs, REPO / args.out
    ledger_sha = _file_sha(REPO / LEDGER)
    sp = verify_split()
    split = sp['split']
    log(f'split verified sha256={sp["sha256"]}')
    _G['split'] = split
    _G['cv_frames'] = [f for k in sorted(split['tem_cv_folds']) for f in split['tem_cv_folds'][k]['val']]
    bg_manifest = json.loads((REPO / BG_MANIFEST).read_text(encoding='utf-8'))
    frozen_before = git('status', '--porcelain', '--', *FROZEN_PATHS)
    if frozen_before is None or frozen_before.strip():
        raise SystemExit(f'HARD STOP: frozen 1.11 paths are not clean: {frozen_before!r}')
    frames = load_frames(split, bg_manifest)
    _G['frames'] = frames
    with mp.get_context('fork').Pool(min(args.workers, len(frames))) as pool:
        _G['geom'] = dict(pool.map(_geom_only_worker, list(frames)))
    s = json.loads((out_dir / 'summary_m1.json').read_text(encoding='utf-8'))
    if s['split']['sha256'] != sp['sha256'] or s.get('smoke'):
        raise SystemExit('HARD STOP: saved summary is a smoke run or was built on another split')
    before = copy.deepcopy(s)
    c = s['autonomous_b5_baselines']['rfs_4fold']['cohort_tem8']
    geo = (sum(_G['geom'][f].n_pos_windows for f in _G['cv_frames']),
           sum(_G['geom'][f].n_null_windows for f in _G['cv_frames']))
    if geo != (c['pooled_n_pos_windows'], c['pooled_n_null_windows']):
        raise SystemExit(f'HARD STOP: rebuilt window geometry {geo} differs from the saved summary')

    s['member1_compat_6_3']['methods']['rfs_4fold']['Os80_IIb_05_F3_models'] = rfs_compat_05(runs_dir)
    s.update(autonomous_selection(s['autonomous_b5_baselines'], s['tier1_neural_arms'], s['selected_m1_arm'],
                                  s['selected_vs_rfs_4fold_paired']))
    s.update(read_ledger_report(split))
    if SELECTION_CAVEAT not in s['caveats']:
        s['caveats'].append(SELECTION_CAVEAT)
    s.setdefault('reviews', {})['rd_m1_r1'] = R1_REVIEW
    s['reviews']['rd_m1_r2'] = R2_REVIEW
    frozen_after = git('status', '--porcelain', '--', *FROZEN_PATHS)
    s['report_refresh'] = {
        'command': command_string(argv if argv is not None else sys.argv[1:]).replace(
            'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ', ''),
        'date_jst': '2026-12-15', 'git_head_at_refresh': git('rev-parse', 'HEAD'),
        'gpu_used': False, 'training_run': False, 'gpu_ledger_written': False,
        'reason': 'RD-M1 review round 2 remediation (report-level fields only; round 1 remediation already applied)',
        'recomputed': ['member1_compat_6_3.methods.rfs_4fold.Os80_IIb_05_F3_models', 'selected_m1_neural_fallback',
                       'neural_selection_passed', 'best_autonomous_detector (+ rule, note, ranking)', 'frames_read',
                       'frames_payload_sha256_verified', 'prohibited_frames_opened', 'reserved / unlabelled / '
                       'sbfsem_frames_read', 'frame_read_ledger', 'caveats (+1)', 'reviews'],
        're_verified': ['split sha256 + committed copy', 'frame payload sha256 vs manifest', 'lumen digests',
                        'eroded + rough RD-02 target contracts and bg=0 digests', 'pooled window geometry counts'],
        'metric_blocks_unchanged': list(METRIC_KEYS), 'frozen_paths_clean': bool(frozen_after is not None
                                                                                 and not frozen_after.strip()),
        'wall_time_s': None}
    EM.validate_rd_m1_report_separation(s, split)
    changed = [k for k in METRIC_KEYS if s.get(k) != before.get(k)]
    for m, r in s['member1_compat_6_3']['methods'].items():
        old = before['member1_compat_6_3']['methods'].get(m, {})
        if {k: v for k, v in r.items() if not (m == 'rfs_4fold' and k == 'Os80_IIb_05_F3_models')} != \
                {k: v for k, v in old.items() if not (m == 'rfs_4fold' and k == 'Os80_IIb_05_F3_models')}:
            changed.append(f'member1_compat_6_3.{m}')
    if changed:
        raise SystemExit(f'HARD STOP: refresh would change measured blocks {changed}')
    if _file_sha(REPO / LEDGER) != ledger_sha:
        raise SystemExit('HARD STOP: GPU ledger changed during --refresh-report')
    s['report_refresh']['wall_time_s'] = round(time.time() - t0, 1)
    write_json(out_dir / 'summary_m1.json', s)
    (out_dir / 'NOTES.md').write_text(render_notes(s), encoding='utf-8')
    log(f'refreshed {splits.rel(out_dir, REPO)}: best_autonomous_detector {s["best_autonomous_detector"]}; '
        f'neural fallback {s["selected_m1_neural_fallback"]} (passed {s["neural_selection_passed"]}); '
        f'frames read {len(s["frames_read"])}, payload-verified {len(s["frames_payload_sha256_verified"])}')
    return 0


# ================================================================================================ notes ==
def _fmt(v, n=3):
    if v is None:
        return 'n/a'
    if isinstance(v, float):
        return f'{v:.{n}f}'
    return str(v)


def _review_line(s: dict) -> str:
    r1 = (s.get('reviews') or {}).get('rd_m1_r1')
    if not r1:
        return 'No blind review has been run on this milestone yet (RT-12 round 1 pending).'
    f = r1['findings']
    return (f'Blind review round 1 (`{r1["path"]}`, {r1["reviewer_model"]}): {r1["verdict"]}, {f["MUST_FIX"]} '
            f'MUST_FIX / {f["SHOULD_FIX"]} SHOULD_FIX / {f["MINOR"]} MINOR; remediated by '
            f'`{r1["remediation_author"]}` (report-level fields, docstrings, tests; no metric changed); round 2 '
            f'{r1["round_2"]}.' + _review_line_r2(s))


def _review_line_r2(s: dict) -> str:
    r2 = (s.get('reviews') or {}).get('rd_m1_r2')
    if not r2:
        return ' Not approved.'
    f, c = r2['findings'], r2['round_1_closeout']
    return (f' Blind review round 2 (`{r2["path"]}`, {r2["reviewer_model"]}): {r2["verdict"]}; round 1 closed: '
            f'{", ".join(c["closed"])}; still open: {", ".join(c["open"])} ({f["MUST_FIX"]} MUST_FIX / '
            f'{f["SHOULD_FIX"]} SHOULD_FIX / {f["MINOR"]} MINOR); remediated by `{r2["remediation_author"]}` '
            f'(selection eligibility, note text, tests; no metric changed); round 3 {r2["round_3"]}. Not approved.')


def render_notes(s: dict) -> str:
    H = ('centerline_f1_50nm', 'centerline_f1_25nm', 'cldice', 'ms_dice_10nm', 'assd_nm', 'window_roc_auc_all',
         'window_roc_auc_nonblank', 'shifted_null_fp_pct', 'confirmed_bg_fp_rate', 'false_bridge_rate', 'gap_recall')
    short = ('F1@50', 'F1@25', 'clDice', 'msDice10', 'ASSD nm', 'AUC all', 'AUC nonblank', 'null FP %', 'bg FP',
             'FBR', 'gap rec')

    def table(recs: dict) -> list[str]:
        lines = ['| method | ' + ' | '.join(short) + ' | n gaps eval |', '|---|' + '---|' * (len(H) + 1)]
        for m, r in recs.items():
            if 'headline' not in r:
                lines.append(f'| `{m}` | ' + ' | '.join(['—'] * len(H)) + f' | {r.get("status", "")} |')
                continue
            h = r['headline']
            lines.append(f'| `{m}` | ' + ' | '.join(_fmt(h.get(k), 2 if k in ('assd_nm', 'shifted_null_fp_pct') else 3)
                                                 for k in H) + f' | {_fmt(r["cohort_tem8"].get("n_gaps_evaluable"), 1)} / '
                         f'{_fmt(r["cohort_tem8"].get("n_gaps_inserted"), 0)} (per seed) |')
        return lines

    k = s['kill_switches']
    g = s['gpu']
    out = [
        '# Challenge 1.11 RD-M1: Tier-1 core + L1 geometry + autonomous B-5 baselines (SPEC-1.11-RD-03)', '',
        f'Split: **dev only** ({s["split_label"]}). Authorization `DEC-41`. Plan: `{s["plan"]}`.', '',
        '## What was run (R-2, B-7)', '',
        f'- Command: `{s["command"]}`',
        f'- `git_base_commit`: `{s["git_base_commit"]}` (RD-M1 files uncommitted at run time)',
        f'- Split `{s["split"]["path"]}` SHA-256 `{s["split"]["sha256"]}` verified before training (B-2).',
        f'- Frames read (observed read ledger): {len(s["frames_read"])} — '
        + ', '.join(f'`{f}`' for f in s['frames_read']) + f'; image payload SHA-256 verified before decode: '
        f'{len(s.get("frames_payload_sha256_verified", []))}/{len(s["frames_read"])}; prohibited frames opened '
        f'(reserved / RD-M2 unlabelled / fold-locked / SBF-SEM): '
        f'{", ".join(s.get("prohibited_frames_opened", [])) or "none"}.',
        f'- GPU: {g["gpu_hours_rd_m1"]} GPU-h on {g["device"]} (cap {g["cap_rd_m1_gpu_hours"]}); cumulative '
        f'{g["cumulative_gpu_hours"]} GPU-h (cap {g["cap_total_gpu_hours"]}). Wall time {s["wall_time_s"]} s.',
        '- Author: `claude-opus-5-5` (R-4). ' + _review_line(s)]
    rr = s.get('report_refresh')
    if rr:
        out.append(f'- Report refresh (no training, no GPU, GPU ledger not written): `{rr["command"]}` at HEAD '
                   f'`{rr["git_head_at_refresh"]}`; re-verified: {"; ".join(rr["re_verified"])}. Every measured '
                   'block is byte-identical to the training run; only report-level fields were recomputed.')
    out += [
        '',
        '## Autonomous B-5 baselines (same F0..F3 folds; macro mean over 8 TEM frames; overlap = vs rough brush)', '',
        *table(s['autonomous_b5_baselines']), '',
        '## Tier-1 NativeResUNet2D arms (F0..F3 x seeds 42/137/2026, equal budget; mean over seeds)', '',
        *table(s['tier1_neural_arms']), '',
        f'- Equal budget per (fold, seed, arm): patch {s["protocol"]["train"]["patch_size"]}, batch '
        f'{s["protocol"]["train"]["batch_size"]}, {s["protocol"]["train"]["steps"]} steps, lr '
        f'{s["protocol"]["train"]["lr"]} AdamW + cosine, bf16 AMP, 65/20/15 sampling, full D4.',
        '- `B2_edt`: DISABLED_BY_GATE (lambda_EDT = 0.0; no independent clean boundaries on training frames).', '',
        '## Kill switches and selection (R-5)', '',
    ]
    for a in GRAY_ARMS:
        out.append(f'- `{a}`: FBR {_fmt(k[a]["false_bridge_rate"])}; passes FBR <= 0.10: {k[a]["passes_fbr_gate"]}; '
                   f'dropped: {k[a]["dropped"]}' + (f' ({k[a]["reason"]})' if k[a]['reason'] else ''))
    gb = k['B1_L1geom']['paired_gate_vs_best_grayscale']
    out += [f'- Best grayscale arm: `{s["best_grayscale_arm"]}`' + (f' — {s["best_grayscale_note"]}'
                                                                   if s['best_grayscale_note'] else '') +
            f'; B1 trained with loss `{s["b1_loss_id"]}`.',
            f'- `B1_L1geom` vs best grayscale (F1@50, per-frame mean over seeds): {gb["frame_wins"]}/{gb["n_frames"]} '
            f'frame wins, mean Δ {_fmt(gb["mean_delta"], 4)}, bootstrap 95% CI {gb["bootstrap_ci95"]}; gate passes: '
            f'{gb["passes"]}; FBR {_fmt(k["B1_L1geom"]["false_bridge_rate"])} vs '
            f'{_fmt(k["B1_L1geom"]["best_grayscale_false_bridge_rate"])}; dropped: {k["B1_L1geom"]["dropped"]}'
            + (f' ({k["B1_L1geom"]["reason"]})' if k['B1_L1geom']['reason'] else ''),
            f'- `selected_m1_arm` = `{s["selected_m1_arm"]}` ({s["selection_rule"]}).']
    if 'best_autonomous_detector' in s and 'selected_m1_neural_fallback' in s:
        out += [f'- **`selected_m1_neural_fallback` = `{s["selected_m1_neural_fallback"]}`; '
                f'`neural_selection_passed` = {s["neural_selection_passed"]}** ({s["neural_selection_rule"]}).',
                f'- **`best_autonomous_detector` = `{s["best_autonomous_detector"]}`** '
                f'({s["best_autonomous_detector_rule"]}). {s["best_autonomous_detector_note"]}',
                '- Ranking (eligible, passes FBR rule, F1@50, FBR, AUC all): ' + '; '.join(
                    f'`{r["method"]}` {r.get("eligible", "n/a")}, {r["passes_fbr"]}, '
                    f'{_fmt(r["centerline_f1_50nm"], 4)}, '
                    f'{_fmt(r["false_bridge_rate"])}, {_fmt(r["window_roc_auc_all"])}'
                    for r in s['best_autonomous_detector_ranking']) + '.']
    v = s['selected_vs_rfs_4fold_paired']
    out += [f'- Selected arm vs `rfs_4fold` (descriptive dev gate, F1@50): {v["frame_wins"]}/{v["n_frames"]} wins, '
            f'mean Δ {_fmt(v["mean_delta"], 4)}, CI {v["bootstrap_ci95"]}, passes {v["passes"]}.']
    a0 = s['best_grayscale_vs_A0_rough_paired']
    out += [f'- Best grayscale (eroded) vs `A0_rough_L1` (F1@50): {a0["frame_wins"]}/{a0["n_frames"]} wins, mean Δ '
            f'{_fmt(a0["mean_delta"], 4)}, CI {a0["bootstrap_ci95"]}.', '']
    out += ['## Detection stress `Os80_IIb_05` (15.61 nm/px; never thickness)', '',
            '| method | F1@50 | clDice | AUC all | AUC nonblank | null FP % | bg FP |', '|---|---|---|---|---|---|---|']
    for tbl in ('autonomous_b5_baselines', 'tier1_neural_arms'):
        for m, r in s[tbl].items():
            d = r.get('detection_stress_05')
            if d:
                h = d['headline']
                out.append(f'| `{m}` | {_fmt(h["centerline_f1_50nm"])} | {_fmt(h["cldice"])} | '
                           f'{_fmt(h["window_roc_auc_all"])} | {_fmt(h["window_roc_auc_nonblank"])} | '
                           f'{_fmt(h["shifted_null_fp_pct"], 2)} | {_fmt(h["confirmed_bg_fp_rate"])} |')
    p = s['prompted_diagnostics']
    out += ['', '## Prompted diagnostics (separate table; frozen v2r2, not re-run; never head-to-head)', '',
            f'Source `{p["source"]}` (SHA-256 `{p["source_sha256"]}`). These methods are seeded by the painted strokes.',
            '', '| method | F1@50 | clDice | ASSD nm | window AUC | null FP % (mean / pooled) | abstention % |',
            '|---|---|---|---|---|---|---|']
    for m, r in p['methods'].items():
        out.append(f'| `{m}` | {_fmt(r["mean_centerline_f1_50nm"])} | {_fmt(r["mean_cldice_vs_brush"])} | '
                   f'{_fmt(r["mean_assd_nm"], 1)} | {_fmt(r["window_roc_auc"])} | '
                   f'{_fmt(r["mean_shifted_null_profile_fp_pct"], 2)} / {_fmt(r["pooled_shifted_null_fp_rate_pct"], 2)} '
                   f'| {_fmt(r["mean_abstention_pct"], 2)} |')
    rp = s['autonomous_b5_baselines']['rfs_4fold']
    out += ['', '## `rfs_4fold` details', '',
            f'- Folds (val / train) identical to `split_1_11_v1.json`: ' +
            '; '.join(f'{k}: val {v["val"]}' for k, v in rp['folds'].items()) + '.',
            f'- Labels: {rp["labels"]}.',
            f'- Parity of the model-returning re-implementation vs pilot `forest_fold`: {rp["parity_check"]}.',
            f'- Frames lacking bg=0: {rp["frames_lacking_bg0"] or "none"}; every TEM frame uses the DEC-41 audited '
            'empty-lumen bg=0 (not human-confirmed).', '',
            '## member1_compat_6_3 (secondary bridge; F3-fold models only)', '',
            '| method | F1@50 (46, 38) | clDice | bg FP | 05 F1@50 (F3 models) |', '|---|---|---|---|---|']
    for m, r in s['member1_compat_6_3']['methods'].items():
        o5 = r.get('Os80_IIb_05_F3_models', {}) or {}
        out.append(f'| `{m}` | {_fmt(r["mean_centerline_f1_50nm_F3"])} | {_fmt(r["mean_cldice_F3"])} | '
                   f'{_fmt(r["mean_confirmed_bg_fp_rate_F3"])} | {_fmt(o5.get("centerline_f1_50nm"))} |')
    out += ['', '## Not run / not verified (R-2)', '',
            '- ' + _review_line(s),
            '- No unlabelled, reserved or SBF-SEM frame was read; RD-M2..RD-M5 not started.',
            '- No human confirmation of bg=0 masks; no independent width reference (no thickness claim; DEC-39).',
            '- The prompted table is copied from v2r2, not re-run.', '',
            '## Caveats (R-5, B-8)', ''] + [f'- {c}' for c in s['caveats']] + [
            '', 'Full per-frame, per-seed and per-insertion records: `summary_m1.json`. Local-only artefacts: '
            f'`{s["artifacts_local_only"]["oof"]}`, `{s["artifacts_local_only"]["checkpoints"]}`.', '']
    return '\n'.join(out)


if __name__ == '__main__':
    raise SystemExit(main())
