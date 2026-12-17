#!/usr/bin/env python3
"""RD-M2 for Challenge 1.11: L2 VFM compartment prior (B3) + one-cycle semi-supervised student (B4), SPEC-1.11-RD-04.

Plan: ``knowledge/handoff/plan_1_11_redesigned_roadmap.md`` sections 3.2, 4.3, 5.2, 6.1-6.3; authorization DEC-41.
Every number is **dev** (grouped 4-fold CV ``F0..F3`` over the 8 thickness-eligible reviewed TEM frames of one specimen,
``Os80_IIb``; ``Os80_IIb_05`` is detection stress only). Frames opened: the 9 reviewed TEM frames and the 26 frames of
``rd_m2_unlabelled_pool`` (pseudo-labels only); never a reserved prospective, fold-locked (19, 20, 37) or SBF-SEM frame.

Steps (all rules fixed in this file and in ``src/mic_agent/bm_1_11/{vfm_l2,semisup}.py`` before the run, B-2)
0. Verify ``split_1_11_v1.sha256`` vs the committed split, the GPU ledger caps and clean frozen / RD-M0 / RD-M1 paths.
1. Reviewed frames through the RD-M1 read ledger (payload SHA-256 before decode, RD-02 target contracts); RD-M1 frame
   geometry and the exact shared gap-insertion plans (parity-checked against ``summary_m1.json``); distractor sites.
2. ``B3_L2prior``: per fold, frozen DINOv2 tokens -> PCA(32) + spherical k-means(4) fitted on the 6 training-fold
   frames only -> ``B(x)``; ``NativeResUNet2D(in_channels=2)`` on ``[norm_img, mad_norm(B)]`` with the RD-M1 equal budget
   and ``BioLoss('L1')`` (same as ``A1_eroded_L1``); nuisance audit; B3 kill switch vs ``A1_eroded_L1``.
3. ``B4_semisup``: teacher = B3 if it survives, else the RD-M1 ``A1_eroded_L1`` fold checkpoints. 3 seeds x 4 rot90 TTA
   pseudo-labels on pool frames allocated to other folds; one student per (fold, seed), 320 steps of
   ``L_reviewed + 0.2 L_pseudo``; hard rollback on dev CV only.
4. Controls: collagen D-band and non-BM membrane distractor FP, shared gap insertion (FBR), gain / gamma jitter.
5. Separated report tables, descriptive dev gates, autonomous selection (failed neural arms never promoted, MVP
   fallback when no RD-M2 arm survives or no survivor passes its dev gate vs ``rfs_4fold``), GPU ledger,
   ``summary_m2.json`` and ``NOTES.md``.

Review round 1 (``runs/1_11_rd/reviews/rd_m2_r1_gpt63.md``) added: every opened input PNG (images, annotation and lumen
masks) re-read and verified (``verify_opened_png_inputs``); the plan 5.2 supervised factorial ``{L1, L4, L6} x
{rough_brush, eroded_rim_255}`` (RD-M1 cells A0..A3 reused, ``A4_rough_L4`` / ``A5_rough_L6`` trained with the RD-M1
trainer); persisted pseudo-bg masks + ``bg_confirmation_manifest.json``; the unrounded B3 kill-switch gain; the
corrected MVP fallback. ``--complete-r1`` applies these to the saved run without re-training B3 / B4.

Usage::

    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ~/.venvs/mic_toolcards/bin/python scripts/bm_1_11_m2_semisup.py
    ... --smoke        # 4 steps, seed 42, 2 pool frames per fold, 1 jitter; writes only under runs/1_11_rd/m2/smoke
    ... --complete-r1  # review round 1 completion on the saved run (B3 / B4 kept verbatim)
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from scipy import ndimage as ndi

REPO = Path(__file__).resolve().parents[1]
if str(REPO / 'src') not in sys.path:
    sys.path.insert(0, str(REPO / 'src'))

from mic_agent.bm_1_11 import DATA_REL, load_script_module, splits, targets  # noqa: E402
from mic_agent.bm_1_11 import eval_metrics as EM  # noqa: E402
from mic_agent.bm_1_11 import features_l1 as FL  # noqa: E402
from mic_agent.bm_1_11 import semisup as SS  # noqa: E402
from mic_agent.bm_1_11 import vfm_l2 as V  # noqa: E402
from mic_agent.pilot_1_11 import q9_diagnostics as Q9  # noqa: E402

M1 = load_script_module('bm_1_11_m1_train', REPO)
G = M1._G

M1_SUMMARY = 'bench/results/2026-12-15-1-11-rd-m1/summary_m1.json'
M1_RUNS = 'runs/1_11_rd/m1'
DEFAULT_OUT = 'bench/results/2026-12-15-1-11-rd-m2'
DEFAULT_RUNS = 'runs/1_11_rd/m2'
PROTECTED_RESULTS = ('bench/results/2026-12-15-1-11-rd-m0', 'bench/results/2026-12-15-1-11-rd-m1')
LEDGER = M1.LEDGER
DET05 = M1.DET05
SEEDS = M1.SEEDS
M2_GPU_CAP_H = 6.0
TOTAL_GPU_CAP_H = 24.0
TRAIN = dict(M1.TRAIN)
TEACHER_FALLBACK = 'A1_eroded_L1'
ARMS = {
    'B3_L2prior': {'input': 'gray+l2', 'loss': 'L1', 'target': 'eroded_rim_255', 'ori_weight': 0.0,
                   'role': 'L2 VFM compartment-interface prior ablation (2-ch [norm_img, mad_norm(B)])'},
    'B4_semisup': {'input': 'teacher input', 'loss': 'L1', 'target': 'eroded_rim_255 + pseudo trinary',
                   'ori_weight': 0.0, 'role': 'one-cycle semi-supervised student (L_reviewed + 0.2 L_pseudo)'},
}
B3_KILL = {'min_macro_f1_gain_vs_A1': 0.02, 'min_frame_wins_vs_A1': 6, 'n_frames': 8,
           'distractor_fp_pct': 'must not be worse than A1_eroded_L1', 'false_bridge_rate':
           'must not be worse than A1_eroded_L1 (not evaluable counts as worse)',
           'nuisance_max_abs_r': V.NUISANCE_R_MAX}
DISTRACTOR = {'collagen_min_periods': Q9.MIN_PERIODS, 'd_period_nm': Q9.D_PERIOD_NM, 'grid_stride_px': 40,
              'brush_clear_nm': 450.0, 'membrane_grad_sigma_nm': 10.0, 'membrane_grad_quantile': 0.95,
              'site_reach_nm': 25.0, 'threshold': EM.THRESHOLD,
              'membrane_rule': 'grid point >= 450 nm from any brush stroke, not collagen-like, Gaussian (10 nm) '
                               'gradient magnitude >= the 95th percentile of the frame\'s >= 450 nm region',
              'collagen_rule': 'q9_diagnostics.collagen_grid run >= 3 consecutive 67 +- 10 nm D-periods, >= 450 nm '
                               'from any brush stroke',
              'score': 'max probability within +-25 nm (square) of the site; FP when >= 0.5'}
JITTER = {'gain_0.8': ('gain', 0.8), 'gain_1.2': ('gain', 1.2), 'gamma_0.8': ('gamma', 0.8),
          'gamma_1.25': ('gamma', 1.25)}
JITTER_RULE = ('gain: img * g (no clipping); gamma: 255 * (img / 255) ** gamma; the whole pipeline is re-run on the '
               'transformed frame (per-frame MAD normalisation, DINOv2 grey percentiles and B(x) recomputed); shifts '
               'are mean(p_t - p_0) / SD(p_0) (prob) and the same on logit(p) (eps 1e-4); mask flip % = share of '
               'pixels whose prob >= 0.5 decision changes; F1@50 and window AUC_all deltas are t minus original')
ALL_NEURAL_ARMS = ('A1_eroded_L1', 'B3_L2prior', 'B4_semisup')
DISTRACTOR_METHODS = ('A1_eroded_L1', 'B1_L1geom', 'B3_L2prior', 'B4_semisup', 'rfs_4fold', 'frangi_dark_ridge')
PROMOTION = dict(M1.PROMOTION, label=SS.DEV_GATE_LABEL)


def log(*a) -> None:
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def command_string(argv) -> str:
    return M1.command_string(argv).replace('scripts/bm_1_11_m1_train.py', 'scripts/bm_1_11_m2_semisup.py')


class GpuClock:
    """``torch.cuda.synchronize()``-bracketed wall time of every GPU section; hard stop past the RD-M2 cap."""

    def __init__(self, cap_h: float):
        self.s, self.cap_s, self.parts = 0.0, cap_h * 3600.0, {}

    def __call__(self, name: str):
        clock = self

        class _C:
            def __enter__(self):
                import torch
                torch.cuda.synchronize()
                self.t = time.perf_counter()

            def __exit__(self, *exc):
                import torch
                torch.cuda.synchronize()
                dt = time.perf_counter() - self.t
                clock.s += dt
                clock.parts[name] = clock.parts.get(name, 0.0) + dt
                if clock.s > clock.cap_s:
                    raise SystemExit(f'HARD STOP: RD-M2 GPU time {clock.s / 3600:.3f} h exceeds the cap')
        return _C()


# ================================================================================================ step 0 ==
def check_ledger_before() -> dict:
    p = REPO / LEDGER
    led = json.loads(p.read_text(encoding='utf-8')) if p.is_file() else {'milestones': {}}
    prior = sum(m['gpu_hours'] for k, m in led.get('milestones', {}).items() if k != 'RD-M2')
    if prior + 0.0 > TOTAL_GPU_CAP_H:
        raise SystemExit(f'HARD STOP: cumulative GPU-h {prior} already exceeds {TOTAL_GPU_CAP_H}')
    if prior + M2_GPU_CAP_H > TOTAL_GPU_CAP_H:
        raise SystemExit('HARD STOP: RD-M2 cap would push the cumulative ledger past 24 GPU-h')
    return {'prior_milestones_gpu_hours': round(prior, 4), 'rd_m2_cap': M2_GPU_CAP_H, 'total_cap': TOTAL_GPU_CAP_H}


def check_protected_clean() -> None:
    out = M1.git('status', '--porcelain', '--', *M1.FROZEN_PATHS, *PROTECTED_RESULTS)
    if out is None or out.strip():
        raise SystemExit(f'HARD STOP: frozen 1.11 / RD-M0 / RD-M1 paths are not clean: {out!r}')


def slim(rec: dict, source: str) -> dict:
    keep = ('role', 'prompted', 'headline', 'cohort_tem8', 'per_frame', 'folds', 'detection_stress_05', 'input',
            'loss_id', 'target', 'seeds', 'budget', 'labels', 'score_map', 'ablation_diagnostics')
    out = {k: copy.deepcopy(rec[k]) for k in keep if k in rec}
    out['source'] = source
    return out


# ================================================================================================ frames ==
def read_pool_frames(split: dict, ids: list[str]) -> dict[str, dict]:
    rows = M1.manifest_rows()
    sbf = M1.prohibited_pools(split)['sbfsem']
    SS.validate_semisup_pool(split['rd_m2_unlabelled_pool']['frames'], split, sbf)
    if not set(ids) <= set(split['rd_m2_unlabelled_pool']['frames']):
        raise SystemExit('HARD STOP: pool read outside rd_m2_unlabelled_pool')
    M1._PERMITTED.update(ids)
    gray = REPO / DATA_REL / 'preprocessed' / 'images_gray'
    out = {}
    for fid in sorted(ids):
        r = rows[fid]
        if r['modality'] != 'TEM' or r['label_status'] == 'reviewed':
            raise SystemExit(f'{fid}: not an unlabelled TEM frame')
        img = M1.read_frame_png(fid, gray / f'{fid}.png', r['image_sha256']).astype(np.float32)
        out[fid] = {'img': img, 'px': float(r['pixel_size_nm']), 'norm_stats': FL.mad_stats(img),
                    'grey_stats': V.grey_stats(img), 'tier': splits.tier_key(float(r['pixel_size_nm']))}
    return out


OPENED_PNG_PATHS = {'image': '{data}/preprocessed/images_gray/{fid}.png',
                    'annotation': '{data}/annotations/masks_trinary/{fid}_mask.png',
                    'lumen': 'runs/1_11_rd/m0/bg_masks/{fid}_lumen.png'}
EXPECTED_OPENED_PNGS = 9 * 3 + 26          # 9 reviewed x (image, annotation, lumen) + 26 pool images
PAIR_AUDIT_REL = f'{DATA_REL}/index/pair_audit.csv'
NXS_DIR_REL = f'{DATA_REL}/raw/TEM_nxs_files'
NXS_BRUSH_KEY = 'entry1/measurement/event2/image1/image_2d/real'
OPENED_PATHS_VERIFICATION = (
    '{n} opened PNG paths (= every path of frame_read_ledger) re-read and verified: images by file SHA-256 vs '
    'manifest image_sha256; RD-M0 lumen masks by mask_sha256 + pixel count vs bg_confirmation_manifest.json; '
    'annotation masks by {{0,1,255}} values (no 255 in the reviewed TEM annotations), brush (== 1) mask_sha256 vs '
    'the trusted digest of the paired raw upstream Nomad annotation ({nxs_key} > 0 of the pair_audit.csv '
    'ann_nxs_name file; {n_nxs} .nxs files re-read), n_brush and the rebuilt eroded_rim_255 n_fg / n_bg0 / bg=0 '
    'mask_sha256 vs bg_confirmation_manifest.json; file SHA-256 recorded for all')


def _decode_png(data: bytes) -> np.ndarray:
    import io
    from PIL import Image
    with Image.open(io.BytesIO(data)) as im:
        return np.asarray(im)


def load_trusted_brush_sha256(reviewed=splits.REVIEWED_TEM, root: Path = REPO) -> dict[str, dict[str, Any]]:
    """Independent expected annotation digests (review round 2, MUST_FIX): for each reviewed TEM frame, re-read the
    paired raw upstream Nomad HDF5 annotation (``pair_audit.csv`` ``ann_nxs_name``) and return
    ``{frame_id: {'brush_mask_sha256', 'source_nxs', 'allow_255'}}`` with ``brush = image_2d/real > 0``."""
    import csv
    import h5py
    rows = {r['frame_id']: r for r in csv.DictReader((root / PAIR_AUDIT_REL).open(encoding='utf-8', newline=''))}
    out: dict[str, dict[str, Any]] = {}
    for fid in sorted(set(reviewed)):
        r = rows.get(fid)
        if r is None:
            raise ValueError(f'{fid}: not in {PAIR_AUDIT_REL}')
        if r['modality'] != 'TEM' or not r['ann_nxs_name']:
            raise ValueError(f'{fid}: pair_audit row is not a TEM frame with a paired .nxs annotation')
        with h5py.File(root / NXS_DIR_REL / r['ann_nxs_name'], 'r') as h:
            nxs_mask = np.asarray(h[NXS_BRUSH_KEY][()]) > 0
        out[fid] = {'brush_mask_sha256': targets.mask_sha256(nxs_mask), 'source_nxs': r['ann_nxs_name'],
                    'allow_255': False}
    return out


def verify_opened_png_inputs(opened_ledger: dict, manifest_rows: dict, bg_manifest: dict, *, reviewed, pool,
                             root: Path = REPO, expected_n: int | None = EXPECTED_OPENED_PNGS,
                             trusted_brush: Mapping[str, Mapping[str, Any]] | None = None) -> dict:
    """Re-read and verify **every** opened input PNG of the read ledger (review round 1, MUST_FIX #2).

    ``opened_ledger`` maps frame id -> opened repo-relative paths. Reviewed frames must have opened exactly their
    image, annotation (stroke) mask and RD-M0 lumen mask; pool frames exactly their image. Checks:

    * image: file SHA-256 == manifest ``image_sha256``;
    * lumen: ``targets.mask_sha256(png > 0) == confirmed_lumen_mask_sha256`` and its pixel count ==
      ``confirmed_lumen_px`` of ``bg_confirmation_manifest.json``; file SHA-256 recorded;
    * annotation: values in ``{0, 1, 255}`` (no 255 unless the trusted record allows it); ``#(raw == 1) == n_brush``;
      the rebuilt ``eroded_rim_255`` target (brush + verified lumen) has ``#(== 1) == n_fg``, ``#(== 0) == n_bg0`` and
      ``mask_sha256(eroded == 0) == mask_sha256``; ``mask_sha256(raw == 1)`` equals the independent trusted brush
      digest (``trusted_brush``; default: the paired raw upstream ``.nxs`` via ``load_trusted_brush_sha256``), which
      rejects count-preserving edits such as a shifted brush (review round 2); file SHA-256 recorded.

    Returns ``{path: {frame_id, kind, file_sha256, checks}}``; raises ``ValueError`` on any mismatch, any unexpected or
    missing path, when the verified path set differs from the ledger's (or has ``expected_n`` != its size), or when
    reviewed annotations were opened but no trusted brush digests are given or loadable (fail closed).
    """
    import hashlib
    reviewed, pool = set(reviewed), set(pool)
    opened_reviewed = sorted(reviewed & set(opened_ledger))
    if trusted_brush is None and opened_reviewed:
        if not ((root / PAIR_AUDIT_REL).is_file() and (root / NXS_DIR_REL).is_dir()):
            raise ValueError('trusted annotation brush digests are required to verify reviewed annotation PNGs')
        trusted_brush = load_trusted_brush_sha256(opened_reviewed, root=root)
    trusted_brush = trusted_brush or {}
    bg_by = {f['frame_id']: f for f in bg_manifest['frames']}
    ledger_paths = {p for ps in opened_ledger.values() for p in ps}
    out: dict[str, dict] = {}
    sha = lambda b: hashlib.sha256(b).hexdigest()
    for fid in sorted(opened_ledger):
        exp = {k: t.format(data=DATA_REL, fid=fid) for k, t in OPENED_PNG_PATHS.items()}
        kinds = {}
        for p in sorted(set(opened_ledger[fid])):
            k = next((k for k, v in exp.items() if v == p), None)
            if k is None:
                raise ValueError(f'{fid}: unexpected opened path {p}')
            kinds[k] = p
        need = {'image', 'annotation', 'lumen'} if fid in reviewed else ({'image'} if fid in pool else None)
        if need is None:
            raise ValueError(f'{fid}: opened frame is neither reviewed nor in the RD-M2 pool')
        if set(kinds) != need:
            raise ValueError(f'{fid}: opened {sorted(kinds)} != expected {sorted(need)}')
        row = manifest_rows[fid]
        data = (root / kinds['image']).read_bytes()
        d = sha(data)
        if d != row['image_sha256']:
            raise ValueError(f'{fid}: image {kinds["image"]} sha256 {d} != manifest image_sha256')
        out[kinds['image']] = {'frame_id': fid, 'kind': 'image', 'file_sha256': d,
                               'checks': {'file_sha256_eq_manifest_image_sha256': True}}
        if fid not in reviewed:
            continue
        rec = bg_by.get(fid)
        if rec is None:
            raise ValueError(f'{fid}: no bg_confirmation_manifest entry')
        ldata = (root / kinds['lumen']).read_bytes()
        lumen = _decode_png(ldata) > 0
        if targets.mask_sha256(lumen) != rec['confirmed_lumen_mask_sha256']:
            raise ValueError(f'{fid}: lumen PNG mask_sha256 != confirmed_lumen_mask_sha256')
        if int(lumen.sum()) != int(rec['confirmed_lumen_px']):
            raise ValueError(f'{fid}: lumen PNG has {int(lumen.sum())} px != confirmed_lumen_px {rec["confirmed_lumen_px"]}')
        out[kinds['lumen']] = {'frame_id': fid, 'kind': 'lumen', 'file_sha256': sha(ldata),
                               'checks': {'mask_sha256_eq_confirmed_lumen_mask_sha256': True,
                                          'px_eq_confirmed_lumen_px': True}}
        adata = (root / kinds['annotation']).read_bytes()
        raw = _decode_png(adata)
        vals = set(np.unique(raw).tolist())
        if not vals <= {0, 1, 255}:
            raise ValueError(f'{fid}: annotation PNG values {sorted(vals)} not within {{0, 1, 255}}')
        tb = trusted_brush.get(fid)
        if tb is None:
            raise ValueError(f'{fid}: no trusted annotation brush digest')
        if not tb.get('allow_255', True) and not (raw != 255).all():
            raise ValueError(f'{fid}: annotation PNG has 255 pixels, not allowed by the trusted record')
        cnt = rec['eroded_rim_255_target_counts']
        brush = raw == 1
        if int(brush.sum()) != int(cnt['n_brush']):
            raise ValueError(f'{fid}: annotation brush px {int(brush.sum())} != n_brush {cnt["n_brush"]}')
        eroded = targets.build_trinary_target(brush, float(row['pixel_size_nm']), lumen, mode='eroded_rim_255')
        if int((eroded == 1).sum()) != int(cnt['n_fg']) or int((eroded == 0).sum()) != int(cnt['n_bg0']):
            raise ValueError(f'{fid}: rebuilt eroded target n_fg / n_bg0 differ from the manifest counts')
        if targets.mask_sha256(eroded == 0) != rec['mask_sha256']:
            raise ValueError(f'{fid}: rebuilt bg=0 mask_sha256 != manifest mask_sha256')
        got_brush_sha = targets.mask_sha256(brush)
        if got_brush_sha != tb['brush_mask_sha256']:
            raise ValueError(f'{fid}: annotation brush mask_sha256 {got_brush_sha} != trusted upstream NXS digest')
        out[kinds['annotation']] = {'frame_id': fid, 'kind': 'annotation', 'file_sha256': sha(adata),
                                    'checks': {'values_within_0_1_255': True, 'n_brush_eq_manifest': True,
                                               'eroded_n_fg_eq_manifest': True, 'eroded_n_bg0_eq_manifest': True,
                                               'bg0_mask_sha256_eq_manifest': True,
                                               'brush_mask_sha256_eq_trusted_nxs': True,
                                               'trusted_brush_mask_sha256': got_brush_sha,
                                               'trusted_source_nxs': tb.get('source_nxs')}}
    if set(out) != ledger_paths:
        raise ValueError(f'verified paths differ from the read ledger: unverified {sorted(ledger_paths - set(out))}')
    if expected_n is not None and len(out) != expected_n:
        raise ValueError(f'{len(out)} opened PNG paths verified, expected {expected_n}')
    return out


def ledger_report(split: dict, pool_ids: list[str], bg_manifest: dict | None = None) -> dict:
    opened = set(M1._OPENED_FRAMES)
    pools = M1.prohibited_pools(split)
    permitted = set(splits.REVIEWED_TEM) | set(pool_ids)
    prohibited = pools['reserved'] | pools['fold_locked_unlabelled'] | pools['sbfsem']
    rep = {'frames_read': sorted(opened),
           'frames_payload_sha256_verified': sorted(M1._PAYLOAD_VERIFIED),
           'prohibited_frames_opened': sorted(opened & prohibited),
           'unpermitted_frames_opened': sorted(opened - permitted),
           'reserved_frames_read': sorted(opened & pools['reserved']),
           'fold_locked_frames_read': sorted(opened & pools['fold_locked_unlabelled']),
           'sbfsem_frames_read': sorted(opened & pools['sbfsem']),
           'unlabelled_pool_frames_read': sorted(opened & pools['rd_m2_unlabelled']),
           'frame_read_ledger': {f: sorted(set(p)) for f, p in sorted(M1._OPENED_FRAMES.items())},
           'frame_access_audit': 'observed read ledger (bm_1_11_m1_train.read_frame_png) vs permitted = reviewed TEM '
                                 '(split tem_cv_folds val U Os80_IIb_05) U rd_m2_unlabelled_pool; prohibited = '
                                 'reserved U fold_locked_unlabelled U SBF-SEM; image payload SHA-256 verified '
                                 'against manifest image_sha256 before decode'}
    if rep['prohibited_frames_opened'] or rep['unpermitted_frames_opened']:
        raise SystemExit(f'HARD STOP: prohibited / unpermitted frames opened: {rep["prohibited_frames_opened"]} '
                         f'{rep["unpermitted_frames_opened"]}')
    if set(rep['frames_payload_sha256_verified']) != opened:
        raise SystemExit('HARD STOP: an opened frame image was not payload-verified')
    if bg_manifest is not None:
        try:
            trusted = load_trusted_brush_sha256(sorted(set(splits.REVIEWED_TEM) & opened))
            ver = verify_opened_png_inputs(rep['frame_read_ledger'], M1.manifest_rows(), bg_manifest,
                                           reviewed=splits.REVIEWED_TEM, pool=pool_ids,
                                           expected_n=EXPECTED_OPENED_PNGS if len(pool_ids) == 26 else None,
                                           trusted_brush=trusted)
        except (ValueError, OSError, KeyError) as e:
            raise SystemExit(f'HARD STOP: opened PNG verification failed: {e}')
        rep['opened_paths_verified'] = ver
        rep['opened_paths_verification'] = OPENED_PATHS_VERIFICATION.format(n=len(ver), nxs_key=NXS_BRUSH_KEY,
                                                                            n_nxs=len(trusted))
    return rep


# ================================================================================================ distractors ==
def distractor_sites(img: np.ndarray, brush: np.ndarray, px: float, level_mad: float) -> dict[str, np.ndarray]:
    pts, run = Q9.collagen_grid(img, px, level_mad, stride_px=DISTRACTOR['grid_stride_px'])
    far = targets.brush_distance_nm(brush, px) >= DISTRACTOR['brush_clear_nm']
    on_far = far[pts[:, 0], pts[:, 1]]
    coll = run >= DISTRACTOR['collagen_min_periods']
    g = ndi.gaussian_gradient_magnitude(np.asarray(img, np.float64), DISTRACTOR['membrane_grad_sigma_nm'] / px)
    thr = float(np.quantile(g[far], DISTRACTOR['membrane_grad_quantile'])) if far.any() else np.inf
    mem = (g[pts[:, 0], pts[:, 1]] >= thr) & on_far & ~coll
    return {'collagen': pts[coll & on_far], 'membrane': pts[mem]}


def _distractor_worker(fid):
    f = G['frames'][fid]
    return fid, distractor_sites(f['img'], f['brush'], f['px'], G['geom'][fid].level_mad)


def site_scores(prob: np.ndarray, pts: np.ndarray, px: float) -> np.ndarray:
    k = max(0, int(round(DISTRACTOR['site_reach_nm'] / px)))
    if not len(pts):
        return np.zeros(0)
    mx = ndi.maximum_filter(np.asarray(prob, np.float32), size=2 * k + 1, mode='nearest')
    return mx[pts[:, 0], pts[:, 1]]


def distractor_counts(prob: np.ndarray, fid: str) -> dict[str, int]:
    s = G['distractors'][fid]
    px = G['frames'][fid]['px']
    out = {}
    for kind in ('collagen', 'membrane'):
        sc = site_scores(prob, s[kind], px)
        out[f'{kind}_fp'] = int((sc >= DISTRACTOR['threshold']).sum())
        out[f'{kind}_n'] = int(len(sc))
    return out


def summarize_distractors(per_rep: dict[Any, dict[str, dict]]) -> dict:
    """``per_rep[rep][fid] = counts`` -> pooled-over-frames FP % per replicate, then the mean over replicates."""
    reps = {}
    for rep, rows in per_rep.items():
        c = {k: sum(r[k] for r in rows.values()) for k in ('collagen_fp', 'collagen_n', 'membrane_fp', 'membrane_n')}
        pct = lambda fp, n: (100.0 * fp / n) if n else None
        reps[rep] = {'collagen_fp_pct': pct(c['collagen_fp'], c['collagen_n']),
                     'membrane_fp_pct': pct(c['membrane_fp'], c['membrane_n']),
                     'distractor_fp_pct': pct(c['collagen_fp'] + c['membrane_fp'], c['collagen_n'] + c['membrane_n']),
                     **c}
    keys = ('collagen_fp_pct', 'membrane_fp_pct', 'distractor_fp_pct')
    out = {k: EM.mean_of(list(reps.values()), k) for k in keys}
    first = next(iter(per_rep.values()))
    out['n_sites'] = {'collagen': sum(r['collagen_n'] for r in first.values()),
                      'membrane': sum(r['membrane_n'] for r in first.values())}
    out['per_frame'] = {f: {'collagen_fp_pct': EM.mean_of([{'v': 100.0 * per_rep[r][f]['collagen_fp'] /
                                                            per_rep[r][f]['collagen_n']} for r in per_rep
                                                           if per_rep[r][f]['collagen_n']], 'v'),
                            'membrane_fp_pct': EM.mean_of([{'v': 100.0 * per_rep[r][f]['membrane_fp'] /
                                                            per_rep[r][f]['membrane_n']} for r in per_rep
                                                           if per_rep[r][f]['membrane_n']], 'v'),
                            'n_collagen': first[f]['collagen_n'], 'n_membrane': first[f]['membrane_n']}
                        for f in sorted(first)}
    out['n_replicates'] = len(reps)
    return out


def _frangi_worker(fid):
    f = G['frames'][fid]
    return fid, distractor_counts(M1.classical_predict('frangi_dark_ridge', f['img'], f['px']), fid)


def saved_oof_distractors(arm: str, seeds, runs_rel: str = M1_RUNS) -> dict:
    per = {}
    for fid in G['cv_frames']:
        z = np.load(REPO / runs_rel / 'oof' / arm / f'{fid}.npz')
        keys = ['prob'] if arm == 'rfs_4fold' else [f'prob_s{s}' for s in seeds]
        for k in keys:
            per.setdefault(k, {})[fid] = distractor_counts(z[k].astype(np.float32), fid)
    return per


# ================================================================================================ model helpers ==
def gray_feat(img: np.ndarray, stats) -> np.ndarray:
    return FL.mad_normalize(img, stats=stats)[None]


def l2_feat(img: np.ndarray, stats, bmap: np.ndarray, bstats) -> np.ndarray:
    return np.stack([FL.mad_normalize(img, stats=stats), FL.mad_normalize(bmap, stats=bstats)])


def load_unet(path: Path, device):
    import torch
    from mic_agent.bm_1_11.models import NativeResUNet2D
    ck = torch.load(path, map_location='cpu', weights_only=False)
    m = NativeResUNet2D(in_channels=ck['in_channels'], base_channels=TRAIN['base_channels'])
    m.load_state_dict(ck['state_dict'])
    return m.to(device).eval(), ck


def predict(model, x, device) -> np.ndarray:
    from mic_agent.bm_1_11.models import predict_sliding_window
    return predict_sliding_window(model, x, device, TRAIN['inference']['tile_size'], TRAIN['inference']['stride'])[0]


def infer_into_preds(arm: str, fold: str, seed: int, model, device, feat_of, crop_feat) -> None:
    """Val + 05 probabilities and the shared gap-crop pairs, stored where ``bm_1_11_m1_train`` evaluators look."""
    val = list(G['split']['tem_cv_folds'][fold]['val'])
    preds = {fid: (predict(model, feat_of(fid), device).astype(np.float16), None) for fid in val + [DET05]}
    crops = {}
    for fid in val:
        pre, post = [], []
        for p in G['plans'][fid]:
            r0, c0, r1, c1 = p.crop_box
            pre.append(predict(model, crop_feat(fid, G['frames'][fid]['img'][r0:r1, c0:c1], p, False),
                               device).astype(np.float16))
            post.append(predict(model, crop_feat(fid, p.edited_crop, p, True), device).astype(np.float16))
        crops[fid] = (pre, post)
    G['preds'][(arm, fold, seed)] = {'preds': preds, 'crops': crops}


def evaluate_arm(arm: str, workers: int, role: str, extra: dict) -> dict:
    keys = [k for k in G['preds'] if k[0] == arm]
    with mp.get_context('fork').Pool(min(workers, len(keys))) as pool:
        ev = pool.map(M1._neural_eval_worker, keys)
    rows_by_seed, gaps_by_seed, det05 = {}, {}, []
    for (a, fold, seed), rows, gg in ev:
        for fid, r in rows.items():
            if fid == DET05:
                det05.append(r)
            else:
                rows_by_seed.setdefault(seed, {})[fid] = r
        gaps_by_seed.setdefault(seed, []).extend(gg)
    rec = M1.method_record(rows_by_seed, gaps_by_seed, role)
    rec['detection_stress_05'] = {'note': 'Os80_IIb_05 scored by every (fold, seed) model (mean); detection stress '
                                          'only, never thickness', **M1.frame_table({DET05: det05})[DET05]}
    rec.update(extra)
    return rec


def preds_distractors(arm: str) -> dict:
    per = {}
    for (a, fold, seed), d in G['preds'].items():
        if a != arm:
            continue
        for fid, (prob, _) in d['preds'].items():
            if fid != DET05:
                per.setdefault(f's{seed}', {})[fid] = distractor_counts(prob.astype(np.float32), fid)
    return per


def save_oof(arm: str, runs_dir: Path) -> None:
    oof = {}
    for (a, fold, seed), d in G['preds'].items():
        if a != arm:
            continue
        for fid, (prob, _) in d['preds'].items():
            key = f'prob_{fold}_s{seed}' if fid == DET05 else f'prob_s{seed}'
            oof.setdefault(fid, {})[key] = prob
    od = runs_dir / 'oof' / arm
    od.mkdir(parents=True, exist_ok=True)
    for fid, arrs in oof.items():
        np.savez_compressed(od / f'{fid}.npz', **arrs)


# ================================================================================================ factorial ==
# plan 5.2 (RD-M2 row): supervised-only {L1, L4, L6} x {rough_brush, eroded_rim_255} at the RD-M1 equal budget.
# RD-M1 trained four cells (A0..A3); RD-M2 trains the two missing rough-brush cells with the same code path
# (bm_1_11_m1_train.run_arm: same TRAIN dict, PatchSampler, seeds, folds, inference and OOF layout).
FACTORIAL_M1_CELLS = ('A0_rough_L1', 'A1_eroded_L1', 'A2_eroded_L4', 'A3_eroded_L6')
FACTORIAL_NEW = {
    'A4_rough_L4': {'input': 'gray', 'loss': 'L4', 'target': 'rough_brush', 'ori_weight': 0.0,
                    'role': 'supervised factorial cell (plan 5.2): BioLoss("L4") on rough_brush + confirmed_bg0'},
    'A5_rough_L6': {'input': 'gray', 'loss': 'L6', 'target': 'rough_brush', 'ori_weight': 0.0,
                    'role': 'supervised factorial cell (plan 5.2): BioLoss("L6") on rough_brush + confirmed_bg0'},
}
FACTORIAL_ORDER = ('A0_rough_L1', 'A1_eroded_L1', 'A4_rough_L4', 'A2_eroded_L4', 'A5_rough_L6', 'A3_eroded_L6')
FACTORIAL_PROTOCOL = {
    'cells': {a: list(SS.SUPERVISED_FACTORIAL[a]) for a in FACTORIAL_ORDER},
    'rule': 'plan 5.2 RD-M2 row: supervised-only {L1, L4, L6} x {rough_brush, eroded_rim_255 + confirmed_bg0}, 1-ch '
            'mad-normalised grayscale, NativeResUNet2D, patch 384, batch 8, 320 steps, lr 0.002, AdamW + cosine, bf16 '
            'AMP, full D4, 65/20/15 sampling, F0..F3 x seeds {42, 137, 2026}; A0..A3 reused verbatim from RD-M1, '
            'A4_rough_L4 / A5_rough_L6 trained in RD-M2 with the RD-M1 trainer (bm_1_11_m1_train.run_arm)',
    'role': 'comparison table only: no factorial cell is an RD-M2 promotion candidate (plan 6.1 gates B3 / B4)'}
FACTORIAL_CAVEATS = (
    'the six supervised factorial cells are a same-budget comparison, not a promotion route; A4_rough_L4 / '
    'A5_rough_L6 were trained in RD-M2 (review round 1) by the unchanged RD-M1 trainer in a later process, so they '
    'share code, budget, folds, seeds and gap plans with A0..A3 but not the CUDA run',
    'rough_brush cells train on the painted brush as foreground (A0 is the RD-M1 ablation comparator); their '
    'overlap scores are agreement with that same brush and so favour them by construction',
    'jitter invariance was measured for A1_eroded_L1, B3_L2prior and B4_semisup only (not for A0, A2..A5)')


def factorial_table(sup: dict) -> dict:
    """Compact six-cell view (headline F1@50, FBR, AUC, distractor FP, provenance) of ``supervised_and_vfm_arms``."""
    out = {}
    for a in FACTORIAL_ORDER:
        r = sup[a]
        h = r['headline']
        out[a] = {'loss_id': r['loss_id'], 'target': r['target'], 'provenance': r['provenance'],
                  'centerline_f1_50nm': h.get('centerline_f1_50nm'), 'cldice': h.get('cldice'),
                  'window_roc_auc_all': h.get('window_roc_auc_all'), 'false_bridge_rate': h.get('false_bridge_rate'),
                  'gap_recall': h.get('gap_recall'), 'distractor_fp_pct': r['distractor_fp']['distractor_fp_pct'],
                  'n_gaps_evaluable_per_replicate': r.get('cohort_tem8', {}).get('n_gaps_evaluable')}
    return {'note': 'dev grouped 4-fold CV, 8 TEM frames, mean over seeds; overlap vs rough brush; descriptive',
            'cells': out}


def _runs_folds_seeds(train_runs: dict, split: dict) -> tuple[list[str], list[int]]:
    """Folds and seeds of a ``train_runs`` record; every run must train on exactly the other folds' frames."""
    folds = sorted({k.split('_s')[0] for k in train_runs})
    seeds = sorted({int(k.split('_s')[1]) for k in train_runs}, key=list(SEEDS).index)
    if set(train_runs) != {f'{k}_s{s}' for k in folds for s in seeds}:
        raise SystemExit(f'HARD STOP: train_runs {sorted(train_runs)} is not a full fold x seed grid')
    cv = split['tem_cv_folds']
    for run, info in train_runs.items():
        k = run.split('_s')[0]
        want = sorted(f for kk, v in cv.items() if kk != k for f in v['val'])
        if info['train_frames'] != want:
            raise SystemExit(f'HARD STOP: {run} trained on {info["train_frames"]} != other folds {want}')
    return folds, seeds


def tag_cell(rec: dict, arm: str, provenance: str, budget: dict, folds: list[str], seeds: list[int]) -> dict:
    loss_id, target = SS.SUPERVISED_FACTORIAL[arm]
    if rec.get('loss_id') != loss_id or rec.get('target') != target:
        raise SystemExit(f'HARD STOP: {arm} record is ({rec.get("loss_id")}, {rec.get("target")}) != {(loss_id, target)}')
    rec.update({'factorial_cell': [loss_id, target], 'provenance': provenance, 'budget': dict(budget),
                'folds': list(folds), 'seeds': list(seeds), 'input': 'gray'})
    return rec


def rd_m1_cell(m1s: dict, arm: str, split: dict, dist: dict) -> dict:
    src = m1s['tier1_neural_arms'][arm]
    folds, seeds = _runs_folds_seeds(src['train_runs'], split)
    rec = slim(src, f'{M1_SUMMARY} tier1_neural_arms.{arm} (verbatim)')
    rec['distractor_fp'] = dist
    budget = {k: m1s['protocol']['train'][k] for k in ('patch_size', 'batch_size', 'lr', 'steps')} | {
        'seeds': list(m1s['protocol']['seeds'])}
    if {k: src['budget'][k] for k in ('patch_size', 'batch_size', 'lr', 'steps')} != \
            {k: budget[k] for k in ('patch_size', 'batch_size', 'lr', 'steps')}:
        raise SystemExit(f'HARD STOP: {arm} RD-M1 budget {src["budget"]} differs from the RD-M1 protocol')
    return tag_cell(rec, arm, 'RD-M1 reused verbatim', budget, folds, seeds)


def tag_non_cell(rec: dict, provenance: str, split: dict) -> dict:
    """Provenance / budget / folds tags of a non-factorial supervised arm (``B1_L1geom``, ``B3_L2prior``)."""
    folds, seeds = _runs_folds_seeds(rec['train_runs'], split) if 'train_runs' in rec else (None, None)
    rec['provenance'] = provenance
    if folds is not None:
        rec['folds'], rec['seeds'] = folds, seeds
    return rec


def rd_m1_b1(m1s: dict, split: dict, dist: dict) -> dict:
    src = m1s['tier1_neural_arms']['B1_L1geom']
    folds, seeds = _runs_folds_seeds(src['train_runs'], split)
    rec = slim(src, f'{M1_SUMMARY} tier1_neural_arms.B1_L1geom (verbatim)')
    rec.update({'distractor_fp': dist, 'provenance': 'RD-M1 reused verbatim', 'folds': folds, 'seeds': seeds,
                'budget': dict(src['budget']) | {'seeds': list(m1s['protocol']['seeds'])}})
    return rec


def train_factorial_arm(arm: str, runs_dir: Path, seeds, steps: int, device, clock, workers: int) -> tuple[dict, dict]:
    """Train + evaluate one missing factorial cell with ``bm_1_11_m1_train.run_arm`` (checkpoints / OOF under
    ``runs_dir``). Returns ``(record, distractor summary)``; the arm's in-memory predictions are freed afterwards."""
    spec = FACTORIAL_NEW[arm]
    M1.ARMS[arm] = {k: spec[k] for k in ('input', 'loss', 'target', 'ori_weight', 'role')}   # in-memory only
    with clock(f'train_infer_{arm}'):
        info = M1.run_arm(arm, spec['loss'], seeds, steps, runs_dir, device)
    budget = {k: TRAIN[k] for k in ('patch_size', 'batch_size', 'lr')} | {'steps': steps, 'seeds': list(seeds)}
    rec = evaluate_arm(arm, workers, spec['role'], {
        'input': 'gray', 'loss_id': spec['loss'], 'target': spec['target'], 'ori_loss_weight': 0.0,
        'lambda_edt': 0.0, 'seeds': list(seeds), 'budget': budget, 'gpu_wall_s': round(clock.parts[f'train_infer_{arm}'], 1),
        'train_runs': info['train_info'], 'trainer': 'bm_1_11_m1_train.run_arm (RD-M1 code path, unchanged)'})
    rec.pop('_null_scores', None)
    dist = summarize_distractors(preds_distractors(arm))
    rec['distractor_fp'] = dist
    folds, sds = _runs_folds_seeds(info['train_info'], G['split'])
    tag_cell(rec, arm, 'RD-M2 trained', budget, folds, sds)
    for key in [k for k in G['preds'] if k[0] == arm]:
        del G['preds'][key]
    h = rec['headline']
    log(f'  {arm}: F1@50 {h["centerline_f1_50nm"]} AUC_all {h["window_roc_auc_all"]} FBR {h["false_bridge_rate"]} '
        f'distractor FP {dist["distractor_fp_pct"]}')
    return rec, dist


def _raw_f1_worker(key):
    runs_rel, arm, fid, seed = key
    z = np.load(REPO / runs_rel / 'oof' / arm / f'{fid}.npz')
    f = G['frames'][fid]
    r = EM.REG.centerline_f1_nm(z[f'prob_s{seed}'].astype(np.float32) >= EM.THRESHOLD, f['brush'], f['px'], tol_nm=50.0)
    return key, None if r['f1'] is None else float(r['f1'])


def raw_macro_f1(arms: dict[str, str], seeds, workers: int) -> dict[str, float]:
    """Unrounded macro centerline_f1_50nm (mean over seeds of the 8-frame mean) from saved OOF maps."""
    keys = [(rr, a, f, s) for a, rr in arms.items() for f in G['cv_frames'] for s in seeds]
    with mp.get_context('fork').Pool(min(workers, len(keys))) as pool:
        res = dict(pool.map(_raw_f1_worker, keys))
    out = {}
    for a, rr in arms.items():
        per_seed = []
        for s in seeds:
            v = [res[(rr, a, f, s)] for f in G['cv_frames'] if res[(rr, a, f, s)] is not None]
            per_seed.append(float(np.mean(v)))
        out[a] = float(np.mean(per_seed))
    return out


# ================================================================================================ B3 kill ==
def b3_kill_decision(a1: dict, b3: dict, gate: dict, nuisance: dict, dfp_a1: float | None,
                     dfp_b3: float | None, f1_raw: dict | None = None) -> dict:
    """B3 kill switch (plan 3.2): killed if any criterion fails; ``None`` comparisons count as failing.

    The F1@50 gain is compared **unrounded** with the frozen ``0.02`` (RD-M2 review round 1, SHOULD_FIX #2): from
    ``f1_raw = {'A1_eroded_L1': .., 'B3_L2prior': ..}`` (macro means recomputed without rounding) when given, else from
    the headline values; it is rounded only for display, so a gain of ``0.01996`` fails.
    """
    if f1_raw is not None:
        f1a, f1b = f1_raw.get('A1_eroded_L1'), f1_raw.get('B3_L2prior')
        src = 'unrounded macro centerline_f1_50nm recomputed from the saved OOF maps (f1_raw)'
    else:
        f1a, f1b = a1['headline'].get('centerline_f1_50nm'), b3['headline'].get('centerline_f1_50nm')
        src = 'headline centerline_f1_50nm values, difference not rounded'
    fa, fb = a1['headline'].get('false_bridge_rate'), b3['headline'].get('false_bridge_rate')
    raw_gain = None if f1a is None or f1b is None else float(f1b) - float(f1a)
    gain = None if raw_gain is None else round(raw_gain, 4)
    checks = {
        'macro_f1_gain_ge_0.02': bool(raw_gain is not None and raw_gain >= B3_KILL['min_macro_f1_gain_vs_A1']),
        'frame_wins_ge_6_of_8': bool(gate.get('frame_wins', 0) >= B3_KILL['min_frame_wins_vs_A1']),
        'distractor_fp_not_worse': bool(dfp_a1 is not None and dfp_b3 is not None and dfp_b3 <= dfp_a1),
        'false_bridge_rate_not_worse': bool(fa is not None and fb is not None and fb <= fa),
        'no_nuisance_clustering': not bool(nuisance.get('flag', True)),
    }
    return {'killed': not all(checks.values()), 'checks': checks, 'macro_f1_gain_vs_A1': gain,
            'macro_f1_gain_vs_A1_unrounded': raw_gain, 'macro_f1_gain_source': src,
            'gain_comparison': 'unrounded gain >= 0.02 (rounded to 4 dp for display only)',
            'frame_wins_vs_A1': gate.get('frame_wins'), 'distractor_fp_pct': {'A1_eroded_L1': dfp_a1, 'B3_L2prior': dfp_b3},
            'false_bridge_rate': {'A1_eroded_L1': fa, 'B3_L2prior': fb},
            'nuisance_max_abs_r': nuisance.get('max_abs_r'), 'rule': B3_KILL,
            'failed': [k for k, v in checks.items() if not v]}


M2_SURVIVOR_ORDER = ('B4_semisup', 'B3_L2prior')


def m2_selection_and_mvp_fallback(auto: dict, sup: dict, semi: dict, kill: dict, rollback: dict, gates: dict,
                                  a1: dict, a1_vs_rfs: dict) -> tuple[dict, dict]:
    """RD-M2 selection (plan 6.1; review round 1 SHOULD_FIX #1). Returns ``(selection, mvp_fallback)``.

    A neural arm is carried only if it survived its own check (``B4`` not rolled back / ``B3`` not killed) AND passes
    its descriptive dev gate vs ``rfs_4fold`` (``gates['<arm>_vs_rfs_4fold']['passes']``: >= 7/8 frame wins and CI
    excluding 0). Otherwise - no survivor, or every survivor misses that gate - the MVP fallback applies:
    ``selected_m2_neural_candidate = None`` and the best RD-M1 autonomous detector is carried, with the RD-M1
    ``A1_eroded_L1`` fallback ranked by ``autonomous_selection`` (which never promotes a failed neural arm).
    """
    alive = {'B4_semisup': not rollback['rolled_back'], 'B3_L2prior': not kill['killed']}
    survivors = [a for a in M2_SURVIVOR_ORDER if alive[a]]
    gate_pass = {a: bool(gates.get(f'{a}_vs_rfs_4fold', {}).get('passes')) for a in survivors}
    candidate = next((a for a in survivors if gate_pass[a]), None)
    if candidate:
        crec = semi.get(candidate) or sup[candidate]
        sel = M1.autonomous_selection(auto, {candidate: crec}, candidate, gates[f'{candidate}_vs_rfs_4fold'])
        mvp = {'applied': False, 'note': f'surviving RD-M2 neural candidate {candidate} passes its descriptive dev '
                                         f'gate vs rfs_4fold', 'survivors': survivors, 'vs_rfs_gate_passes': gate_pass}
    else:
        sel = M1.autonomous_selection(auto, {TEACHER_FALLBACK: a1}, TEACHER_FALLBACK, a1_vs_rfs)
        if survivors:
            why = (f'surviving arm(s) {survivors} miss the descriptive dev gate vs rfs_4fold (>= 7/8 wins AND CI > 0): '
                   f'{gate_pass}')
        else:
            why = 'B3_L2prior killed and B4_semisup rolled back'
        mvp = {'applied': True, 'note': f'{why}: MVP fallback (plan 6.1) - proceed to RD-M3/RD-M4 with the best RD-M1 '
                                        'autonomous detector; no RD-M2 neural arm is carried forward',
               'carried_detector': sel['best_autonomous_detector'], 'rd_m1_neural_fallback': TEACHER_FALLBACK,
               'survivors': survivors, 'vs_rfs_gate_passes': gate_pass,
               'rule': 'MVP fallback whenever no RD-M2 arm survives its kill switch / rollback OR no survivor passes '
                       'its descriptive dev gate vs rfs_4fold'}
    sel['selected_m2_neural_candidate'] = candidate
    if candidate is None and sel['best_autonomous_detector'] in M2_SURVIVOR_ORDER:
        raise RuntimeError('MVP fallback must never carry an RD-M2 neural arm')
    return sel, mvp


def dev_gate(a: dict, b: dict, name: str) -> dict:
    g = M1.paired_gate(a, b)
    return {'label': SS.DEV_GATE_LABEL, 'comparison': name, **g,
            'note': 'descriptive dev promotion gate (>= 7/8 frame wins AND frame-bootstrap 95% CI of the mean paired '
                    'difference excluding 0); binomial tail is a reference only, not inferential superiority'}


# ================================================================================================ student ==
def train_student(arm: dict, loss_id: str, fold_idx: int, seed: int, train_ids: list[str], feats_rev: dict,
                  ps_frames: dict, feats_ps: dict, device, steps: int, in_ch: int):
    import torch
    from mic_agent.bm_1_11.models import NativeResUNet2D
    reg = load_script_module('mic_bio_loss_registry')
    torch.manual_seed(seed)
    model = NativeResUNet2D(in_channels=in_ch, base_channels=TRAIN['base_channels']).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=TRAIN['lr'], weight_decay=TRAIN['weight_decay'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    crit = reg.BioLoss(loss_id)
    rs = M1.PatchSampler(G['frames'], train_ids, arm, feats_rev, None, np.random.default_rng([seed, fold_idx]))
    ps = M1.PatchSampler(ps_frames, sorted(ps_frames), arm, feats_ps, None, np.random.default_rng([seed, fold_idx, 1]))
    B = TRAIN['batch_size']
    skipped, losses, parts_rev, parts_ps = 0, [], [], []
    model.train()
    for step in range(steps):
        x, y, _, _ = rs.sample(B)
        xp, yp, _, _ = ps.sample(B)
        xb = torch.from_numpy(np.concatenate([x, xp])).to(device, non_blocking=True)
        yr = torch.from_numpy(y.astype(np.int64)).to(device, non_blocking=True)
        yq = torch.from_numpy(yp.astype(np.int64)).to(device, non_blocking=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = model(xb)
        with torch.autocast('cuda', enabled=False):
            lg = out['bm_logits'].float()
            loss, parts = SS.student_loss(crit, lg[:B], yr, lg[B:], yq)
        if loss is None:
            skipped += 1
            opt.zero_grad(set_to_none=True)
            sched.step()
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        losses.append(float(loss.detach()))
        if parts['reviewed'] is not None:
            parts_rev.append(parts['reviewed'])
        if parts['pseudo'] is not None:
            parts_ps.append(parts['pseudo'])
    r4 = M1.r4
    return model, {'skipped_steps': skipped, 'loss_first10': r4(np.mean(losses[:10]) if losses else None),
                   'loss_last10': r4(np.mean(losses[-10:]) if losses else None),
                   'reviewed_loss_last10': r4(np.mean(parts_rev[-10:]) if parts_rev else None),
                   'pseudo_loss_last10': r4(np.mean(parts_ps[-10:]) if parts_ps else None),
                   'n_pseudo_terms': len(parts_ps)}


def _pseudo_target_worker(key):
    """Pseudo target of one (fold, pool frame) + its bg=0 provenance entry; the lumen and bg0 masks are written to
    ``G['pseudo_bg_dir']`` (git-ignored). The per-frame record keeps only counts (provenance -> the manifest entry)."""
    fold, fid = key
    mean_p, sd_p = G['ps_stats'][key]
    pf = G['pool'][fid]
    tgt, rec, masks = SS.build_pseudo_trinary_target(mean_p, sd_p, pf['img'], pf['px'], return_masks=True)
    ent = SS.build_pseudo_bg_manifest_entry(f'{fold}:{fid}', rec, masks, G.get('pseudo_bg_dir'), REPO)
    rec = {k: v for k, v in rec.items() if k not in SS.PROVENANCE_ONLY_KEYS}
    return key, tgt, rec, ent


PSEUDO_BG_MANIFEST_SCHEMA = 'bm_1_11_rd_m2_pseudo_bg_confirmation_manifest/v1'


def write_pseudo_bg_manifest(entries: dict, runs_dir: Path, teacher: str, split_sha: str) -> dict:
    """Write ``<runs>/pseudo_bg/bg_confirmation_manifest.json`` and verify every saved mask against its digests."""
    n_pos = SS.validate_pseudo_bg_provenance(entries, mask_loader=lambda p: _decode_png((REPO / p).read_bytes()))
    man = {'schema_version': PSEUDO_BG_MANIFEST_SCHEMA, 'spec': 'SPEC-1.11-RD-04', 'split_sha256': split_sha,
           'teacher': teacher, 'method': SS.PSEUDO_BG_METHOD, 'bg_min_dist_nm': targets.BG_MIN_DIST_NM,
           'n_entries': len(entries), 'n_entries_bg0_px_gt_0': n_pos,
           'note': 'pseudo bg=0 is the DEC-41 audited empty-lumen fallback on unlabelled pool frames, not '
                   'human-confirmed; masks are 0/255 PNGs, digests are targets.mask_sha256 of the boolean masks',
           'entries': entries}
    p = runs_dir / 'pseudo_bg' / 'bg_confirmation_manifest.json'
    M1.write_json(p, man)
    return {'path': splits.rel(p, REPO), 'sha256': M1.sha256_bytes(p.read_bytes()), 'n_entries': len(entries),
            'n_entries_bg0_px_gt_0': n_pos}


# ================================================================================================ jitter ==
def jitter_image(img: np.ndarray, kind: str, v: float) -> np.ndarray:
    x = np.asarray(img, np.float32)
    if kind == 'gain':
        return (x * v).astype(np.float32)
    if kind == 'gamma':
        return (255.0 * np.power(np.clip(x, 0, None) / 255.0, v)).astype(np.float32)
    raise ValueError(kind)


def _shift_stats(p0: np.ndarray, pt: np.ndarray) -> dict:
    p0 = p0.astype(np.float64)
    pt = pt.astype(np.float64)
    eps = 1e-4
    lg = lambda p: np.log(np.clip(p, eps, 1 - eps) / np.clip(1 - p, eps, 1 - eps))
    l0, lt = lg(p0), lg(pt)
    sd0, sdl = p0.std(), l0.std()
    return {'prob_shift_sd': float((pt - p0).mean() / sd0) if sd0 > 0 else None,
            'logit_shift_sd': float((lt - l0).mean() / sdl) if sdl > 0 else None,
            'mean_abs_prob_shift': float(np.abs(pt - p0).mean()),
            'mask_flip_pct': float(100.0 * ((pt >= 0.5) != (p0 >= 0.5)).mean())}


def _jitter_eval_worker(key):
    prob = G['jit'][key].astype(np.float32)
    fid = key[3]
    f = G['frames'][fid]
    f1 = EM.REG.centerline_f1_nm(prob >= EM.THRESHOLD, f['brush'], f['px'], tol_nm=50.0)['f1']
    s = EM.null_window_scores(prob, G['geom'][fid])
    return key, {'f1': None if f1 is None else float(f1), 'auc': EM.auc(s['pos'], s['neg'])}


# ================================================================================================ main ==
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', default=DEFAULT_OUT)
    ap.add_argument('--runs', default=DEFAULT_RUNS)
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--smoke', action='store_true', help='4 steps, seed 42, 2 pool frames per fold, 1 jitter; '
                                                         'writes only under runs/1_11_rd/m2/smoke')
    ap.add_argument('--complete-r1', action='store_true',
                    help='close review round 1 on the saved run: keep B3/B4 verbatim, verify all opened PNGs, train '
                         'only A4_rough_L4 / A5_rough_L6, persist the pseudo-bg manifest (parity-checked), re-derive '
                         'the unrounded kill switch and the corrected selection; updates summary_m2.json / NOTES.md')
    ap.add_argument('--refresh-annotation-audit', action='store_true',
                    help='CPU only, no training: re-verify all 53 opened PNGs of the saved run (annotation brushes vs '
                         'the raw upstream .nxs digests) and rewrite only opened_paths_verified / '
                         'opened_paths_verification in summary_m2.json, then NOTES.md')
    args = ap.parse_args(argv)
    if args.refresh_annotation_audit:
        if args.smoke or args.complete_r1:
            raise SystemExit('--refresh-annotation-audit is exclusive with --smoke / --complete-r1')
        return refresh_annotation_audit(args)
    if args.complete_r1:
        if args.smoke:
            raise SystemExit('--complete-r1 and --smoke are exclusive')
        return complete_r1(args, argv)
    t_start = time.time()
    steps = 4 if args.smoke else TRAIN['steps']
    seeds = (42,) if args.smoke else SEEDS
    runs_dir = REPO / args.runs / ('smoke' if args.smoke else '')
    out_dir = runs_dir / 'smoke_report' if args.smoke else REPO / args.out
    runs_dir.mkdir(parents=True, exist_ok=True)
    jitters = dict(list(JITTER.items())[2:3]) if args.smoke else JITTER
    workers = args.workers
    ctx = mp.get_context('fork')

    # ---- step 0 ----
    sp = M1.verify_split()
    split = sp['split']
    log(f'split verified sha256={sp["sha256"]}')
    ledger_pre = check_ledger_before()
    check_protected_clean()
    m1s = json.loads((REPO / M1_SUMMARY).read_text(encoding='utf-8'))
    if m1s.get('smoke') or m1s['split']['sha256'] != sp['sha256']:
        raise SystemExit('HARD STOP: RD-M1 summary is a smoke run or built on another split')
    m1_train = m1s['protocol']['train']
    SS.assert_equal_budget({'RD-M1 protocol': {**m1_train, 'seeds': m1s['protocol']['seeds']},
                            'this script': {**TRAIN, 'seeds': list(SEEDS)}})
    if m1s['tier1_neural_arms'][TEACHER_FALLBACK]['loss_id'] != 'L1':
        raise SystemExit('HARD STOP: A1_eroded_L1 was not trained with BioLoss("L1")')
    G['split'] = split
    folds = split['tem_cv_folds']
    G['cv_frames'] = [f for k in sorted(folds) for f in folds[k]['val']]
    train_of = {k: sorted(f for kk, v in folds.items() if kk != k for f in v['val']) for k in folds}
    reserved = set(split['reserved_prospective_pool']['frames'])
    locked = set(split['fold_locked_unlabelled'])
    sbf = M1.prohibited_pools(split)['sbfsem']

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
        G['distractors'] = dict(pool.map(_distractor_worker, G['cv_frames']))
    for fid in G['cv_frames']:
        d = G['distractors'][fid]
        log(f'  distractors {fid}: collagen {len(d["collagen"])} membrane {len(d["membrane"])}')

    import torch
    device = torch.device('cuda')
    clock = GpuClock(M2_GPU_CAP_H)
    G['preds'] = {}
    G['feats_gray'] = {f: gray_feat(frames[f]['img'], frames[f]['norm_stats']) for f in frames}
    gstats = {f: V.grey_stats(frames[f]['img']) for f in frames}

    # ---- step 2: L2 prior (B3) ----
    with clock('dinov2_tokens_fit_prior'):
        vfm = V.load_dinov2(device)
        rng = np.random.default_rng(V.FIT_SEED)
        toks = {f: V.sample_frame_tokens(vfm, frames[f]['img'], frames[f]['px'], device, V.TOKENS_PER_FRAME, rng,
                                         gstats[f]) for f in G['cv_frames']}
    l2 = {}
    for k in sorted(folds):
        l2[k] = V.fit_fold_l2_model({f: toks[f] for f in train_of[k]}, train_of[k], fold=k,
                                    val_ids=list(folds[k]['val']) + [DET05], locked_ids=locked,
                                    reserved_ids=reserved)
        log(f'  L2 {k}: fit on {l2[k].fit_frames} share {l2[k].cluster_share_fit}')
    del toks
    bmaps: dict[str, dict[str, dict]] = {}
    with clock('dinov2_tokens_fit_prior'):
        for f in frames:
            bmaps[f] = V.prior_maps(vfm, l2, frames[f]['img'], frames[f]['px'], device, gstats[f])
    bstats = {(f, k): FL.mad_stats(bmaps[f][k]['B']) for f in frames for k in folds}
    G['feats_b3'] = {k: {f: l2_feat(frames[f]['img'], frames[f]['norm_stats'], bmaps[f][k]['B'], bstats[(f, k)])
                         for f in frames} for k in folds}
    # gap-crop B maps (fold model of the crop's own validation frame; frame-level normalisation statistics)
    crop_b = {}
    with clock('dinov2_tokens_fit_prior'):
        for k in sorted(folds):
            for fid in folds[k]['val']:
                f = frames[fid]
                for p in G['plans'][fid]:
                    r0, c0, r1, c1 = p.crop_box
                    for edited, im in ((False, f['img'][r0:r1, c0:c1]), (True, p.edited_crop)):
                        crop_b[(fid, p.gap_index, edited)] = V.predict_l2_interface_prior(
                            vfm, l2[k], im, f['px'], device, gstats[fid])
    # nuisance audit on OOF validation frames
    fold_of = {f: k for k, v in folds.items() for f in v['val']}
    frame_rows, tile_rows = [], []
    for fid in G['cv_frames']:
        k = fold_of[fid]
        bm = bmaps[fid][k]
        img = frames[fid]['img']
        px = frames[fid]['px']
        fmad = float(1.4826 * np.median(np.abs(img - np.median(img))))
        frame_rows.append({'frame_id': fid, 'fold': k, 'log_px': math.log(px), 'frame_mad': fmad,
                           'seam_ratio': V.seam_discontinuity_ratio(bm['B'], bm['tile_px'], bm['tile_boxes']),
                           **V.b_summary(bm['B']), 'cluster_share': bm['cluster_share']})
        t = bm['tile_px']
        for i, (r, c) in enumerate(bm['tile_boxes']):
            tile = img[r:r + t, c:c + t]
            tile_rows.append({'log_px': math.log(px), 'tile_mad': float(1.4826 * np.median(np.abs(tile - np.median(tile)))),
                              'b_mean': bm['tile_b_mean'][i], 'b_p95': bm['tile_b_p95'][i], 'b_sd': bm['tile_b_sd'][i]})
    nuisance = V.audit_l2_nuisance(frame_rows, tile_rows)
    nuisance['frames'] = [{k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()} for r in frame_rows]
    log(f'  nuisance max|r| {nuisance["max_abs_r"]} ({nuisance["max_abs_r_term"]}) flag {nuisance["flag"]}')

    # B3 training
    arm_b3 = {'input': 'l2', 'target': 'eroded_rim_255', 'ori_weight': 0.0}
    b3_runs = {}
    for fi, k in enumerate(sorted(folds)):
        for seed in seeds:
            with clock('train_infer_B3'):
                t0 = time.perf_counter()
                model, info = M1.train_one('B3_L2prior', arm_b3, 'L1', k, fi, seed, train_of[k], G['feats_b3'][k],
                                           None, device, steps)
                infer_into_preds('B3_L2prior', k, seed, model, device, lambda fid, kk=k: G['feats_b3'][kk][fid],
                                 lambda fid, im, p, ed: l2_feat(im, frames[fid]['norm_stats'],
                                                                crop_b[(fid, p.gap_index, ed)], bstats[(fid, fold_of[fid])]))
                dt = time.perf_counter() - t0
            ck = runs_dir / 'ckpt' / 'B3_L2prior' / f'{k}_s{seed}.pt'
            ck.parent.mkdir(parents=True, exist_ok=True)
            torch.save({'state_dict': model.state_dict(), 'arm': 'B3_L2prior', 'loss_id': 'L1', 'fold': k,
                        'seed': seed, 'train_frames': train_of[k], 'in_channels': 2, 'train_config': TRAIN,
                        'l2_fit_frames': l2[k].fit_frames}, ck)
            b3_runs[f'{k}_s{seed}'] = {**info, 'gpu_wall_s': round(dt, 2), 'train_frames': train_of[k]}
            log(f'  B3 {k} seed {seed}: {dt:.1f}s loss {info["loss_first10"]} -> {info["loss_last10"]}')
            del model
            torch.cuda.empty_cache()
    save_oof('B3_L2prior', runs_dir)
    budget = {k: TRAIN[k] for k in ('patch_size', 'batch_size', 'lr')} | {'steps': steps, 'seeds': list(seeds)}
    b3 = evaluate_arm('B3_L2prior', workers, ARMS['B3_L2prior']['role'], {
        'input': '2-ch [mad_norm(img), mad_norm(B(x))], B(x) from the fold-safe DINOv2 PCA/k-means of each fold',
        'loss_id': 'L1', 'target': 'eroded_rim_255', 'ori_loss_weight': 0.0, 'lambda_edt': 0.0,
        'seeds': list(seeds), 'budget': budget, 'gpu_wall_s': round(clock.parts['train_infer_B3'], 1),
        'train_runs': b3_runs})
    dist = {'B3_L2prior': summarize_distractors(preds_distractors('B3_L2prior'))}
    h = b3['headline']
    log(f'  B3: F1@50 {h["centerline_f1_50nm"]} AUC_all {h["window_roc_auc_all"]} FBR {h["false_bridge_rate"]}')

    # distractors of saved RD-M1 OOF + frangi
    for arm in ('A1_eroded_L1', 'B1_L1geom', 'rfs_4fold', 'A0_rough_L1', 'A2_eroded_L4', 'A3_eroded_L6'):
        dist[arm] = summarize_distractors(saved_oof_distractors(arm, seeds))
    with ctx.Pool(min(workers, 8)) as pool:
        fr = dict(pool.map(_frangi_worker, G['cv_frames']))
    dist['frangi_dark_ridge'] = summarize_distractors({'det': fr})
    cells = {a: rd_m1_cell(m1s, a, split, dist[a]) for a in FACTORIAL_M1_CELLS}
    a1 = cells['A1_eroded_L1']
    gate_b3_a1 = dev_gate(a1, b3, 'B3_L2prior vs A1_eroded_L1')
    f1_raw = raw_macro_f1({'A1_eroded_L1': M1_RUNS, 'B3_L2prior': splits.rel(runs_dir, REPO)}, seeds, workers)
    kill = b3_kill_decision(a1, b3, gate_b3_a1, nuisance, dist['A1_eroded_L1']['distractor_fp_pct'],
                            dist['B3_L2prior']['distractor_fp_pct'], f1_raw=f1_raw)
    # plan 5.2: the two missing supervised factorial cells (rough_brush x {L4, L6}), RD-M1 code path and budget
    for arm in FACTORIAL_NEW:
        cells[arm], dist[arm] = train_factorial_arm(arm, runs_dir, seeds, steps, device, clock, workers)
    log(f'  B3 kill switch: killed={kill["killed"]} failed={kill["failed"]}')

    # ---- step 3: teacher, pseudo-labels, student (B4) ----
    teacher = 'B3_L2prior' if not kill['killed'] else TEACHER_FALLBACK
    teacher_ck = (runs_dir / 'ckpt' / 'B3_L2prior') if teacher == 'B3_L2prior' else (REPO / M1_RUNS / 'ckpt' / TEACHER_FALLBACK)
    pool_ids = SS.validate_semisup_pool(split['rd_m2_unlabelled_pool']['frames'], split, sbf)
    ps_by_fold = {k: SS.fold_pseudo_frames(split, k) for k in folds}
    if args.smoke:
        ps_by_fold = {k: v[:2] for k, v in ps_by_fold.items()}
    used = sorted({f for v in ps_by_fold.values() for f in v})
    pool_frames = read_pool_frames(split, used)
    G['pool'] = pool_frames
    if teacher == 'B3_L2prior':
        with clock('teacher_pseudo_labels'):
            pool_b = {f: V.prior_maps(vfm, l2, pool_frames[f]['img'], pool_frames[f]['px'], device,
                                      pool_frames[f]['grey_stats']) for f in used}

    def pool_feat(fid, k):
        pf = pool_frames[fid]
        if teacher == 'B3_L2prior':
            b = pool_b[fid][k]['B']
            return l2_feat(pf['img'], pf['norm_stats'], b, FL.mad_stats(b))
        return gray_feat(pf['img'], pf['norm_stats'])

    def rev_feats(k):
        return G['feats_b3'][k] if teacher == 'B3_L2prior' else G['feats_gray']

    # parity: RD-M1 A1 checkpoint re-inference vs saved OOF (one frame, one seed)
    with clock('teacher_pseudo_labels'):
        m, ck = load_unet(REPO / M1_RUNS / 'ckpt' / TEACHER_FALLBACK / 'F0_s42.pt', device)
        p_new = predict(m, G['feats_gray']['Os80_IIb_17'], device)
        del m
    p_old = np.load(REPO / M1_RUNS / 'oof' / TEACHER_FALLBACK / 'Os80_IIb_17.npz')['prob_s42'].astype(np.float32)
    a1_parity = {'checkpoint': f'{M1_RUNS}/ckpt/{TEACHER_FALLBACK}/F0_s42.pt', 'frame': 'Os80_IIb_17',
                 'max_abs_diff_vs_saved_oof_float16': round(float(np.abs(p_new - p_old).max()), 5),
                 'mask_agreement_pct': round(float(100 * ((p_new >= .5) == (p_old >= .5)).mean()), 4)}
    log(f'  A1 parity {a1_parity}')

    G['ps_stats'] = {}
    teacher_runs = {}
    for k in sorted(folds):
        models = []
        for seed in SS.TEACHER_SEEDS if not args.smoke else seeds:
            m, ck = load_unet(teacher_ck / f'{k}_s{seed}.pt', device)
            if ck['train_frames'] != train_of[k]:
                raise SystemExit(f'HARD STOP: teacher {k} s{seed} trained on {ck["train_frames"]}')
            models.append(m)
        teacher_runs[k] = [f'{k}_s{s}' for s in (SS.TEACHER_SEEDS if not args.smoke else seeds)]
        with clock('teacher_pseudo_labels'):
            for fid in ps_by_fold[k]:
                x = pool_feat(fid, k)
                probs = []
                for m in models:
                    probs += SS.tta_forward(lambda xt, mm=m: predict(mm, xt, device), x)
                G['ps_stats'][(k, fid)] = SS.ensemble_mean_sd(probs)
        del models
        torch.cuda.empty_cache()
        log(f'  teacher {teacher} fold {k}: ensemble on {len(ps_by_fold[k])} pool frames')
    G['pseudo_bg_dir'] = runs_dir / 'pseudo_bg'
    with ctx.Pool(min(workers, 32)) as pool:
        pres = pool.map(_pseudo_target_worker, sorted(G['ps_stats']))
    ps_targets = {key: tgt for key, tgt, _, _ in pres}
    ps_records = {key: rec for key, _, rec, _ in pres}
    ps_bg_entries = {f'{k}:{f}': e for (k, f), _, _, e in pres}
    ps_bg_file = write_pseudo_bg_manifest(ps_bg_entries, runs_dir, teacher, sp['sha256'])
    del G['ps_stats']
    tier_of = {f: pool_frames[f]['tier'] for f in used}
    conc_fold = {k: SS.concentration_diagnostics({f: ps_records[(k, f)] for f in ps_by_fold[k]}, tier_of)
                 for k in sorted(folds)}
    pooled = {}
    for (k, f), r in ps_records.items():
        pooled.setdefault(f, {'pseudo_fg_px': 0})['pseudo_fg_px'] += r['pseudo_fg_px']
    conc_all = SS.concentration_diagnostics(pooled, tier_of)
    concentration = {'pooled_over_folds': conc_all, 'per_fold': conc_fold,
                     'concentrated': bool(conc_all['concentrated'] or any(c['concentrated'] for c in conc_fold.values())),
                     'rule': 'concentrated if the pooled (all fold teachers) or any single fold\'s admitted pseudo-fg '
                             'puts >= 50 % in one tier or one overlap cluster'}
    for k in sorted(folds):
        c = conc_fold[k]
        log(f'  pseudo {k}: total fg px {c["total"]:.0f} max tier {c["max_tier"]} {c["max_tier_share"]} '
            f'max cluster {c["max_cluster_share"]}')

    in_ch = 2 if teacher == 'B3_L2prior' else 1
    arm_b4 = {'input': 'l2' if in_ch == 2 else 'gray', 'target': 'eroded_rim_255', 'ori_weight': 0.0}
    b4_runs = {}
    for fi, k in enumerate(sorted(folds)):
        ps_frames = {f: {'img': pool_frames[f]['img'], 'eroded': ps_targets[(k, f)], 'bg0': ps_targets[(k, f)] == 0}
                     for f in ps_by_fold[k]}
        feats_ps = {f: pool_feat(f, k) for f in ps_by_fold[k]}
        for seed in seeds:
            with clock('train_infer_B4'):
                t0 = time.perf_counter()
                model, info = train_student(arm_b4, 'L1', fi, seed, train_of[k], rev_feats(k), ps_frames, feats_ps,
                                            device, steps, in_ch)
                if in_ch == 2:
                    infer_into_preds('B4_semisup', k, seed, model, device, lambda fid, kk=k: G['feats_b3'][kk][fid],
                                     lambda fid, im, p, ed: l2_feat(im, frames[fid]['norm_stats'],
                                                                    crop_b[(fid, p.gap_index, ed)],
                                                                    bstats[(fid, fold_of[fid])]))
                else:
                    infer_into_preds('B4_semisup', k, seed, model, device, lambda fid: G['feats_gray'][fid],
                                     lambda fid, im, p, ed: gray_feat(im, frames[fid]['norm_stats']))
                dt = time.perf_counter() - t0
            ck = runs_dir / 'ckpt' / 'B4_semisup' / f'{k}_s{seed}.pt'
            ck.parent.mkdir(parents=True, exist_ok=True)
            torch.save({'state_dict': model.state_dict(), 'arm': 'B4_semisup', 'loss_id': 'L1', 'fold': k,
                        'seed': seed, 'train_frames': train_of[k], 'pseudo_frames': ps_by_fold[k],
                        'in_channels': in_ch, 'teacher': teacher, 'train_config': TRAIN}, ck)
            b4_runs[f'{k}_s{seed}'] = {**info, 'gpu_wall_s': round(dt, 2), 'train_frames': train_of[k],
                                       'pseudo_frames': ps_by_fold[k]}
            log(f'  B4 {k} seed {seed}: {dt:.1f}s loss {info["loss_first10"]} -> {info["loss_last10"]} '
                f'(rev {info["reviewed_loss_last10"]}, pseudo {info["pseudo_loss_last10"]})')
            del model
            torch.cuda.empty_cache()
        del ps_frames, feats_ps
    save_oof('B4_semisup', runs_dir)
    b4 = evaluate_arm('B4_semisup', workers, ARMS['B4_semisup']['role'], {
        'input': '2-ch [mad_norm(img), mad_norm(B(x))]' if in_ch == 2 else '1-ch mad_norm(img)', 'loss_id': 'L1',
        'target': 'reviewed eroded_rim_255 + confirmed_bg0 / pseudo trinary (pool)', 'ori_loss_weight': 0.0,
        'lambda_edt': 0.0, 'teacher': teacher, 'pseudo_weight': SS.PSEUDO_WEIGHT,
        'pseudo_batch_size': TRAIN['batch_size'], 'seeds': list(seeds), 'budget': budget,
        'gpu_wall_s': round(clock.parts['train_infer_B4'], 1), 'train_runs': b4_runs,
        'init': 'from scratch (same seed and reviewed patch stream as the teacher arm); 320 steps total per (fold, '
                'seed): each step = 8 reviewed + 8 pseudo patches'})
    dist['B4_semisup'] = summarize_distractors(preds_distractors('B4_semisup'))
    h = b4['headline']
    log(f'  B4: F1@50 {h["centerline_f1_50nm"]} AUC_all {h["window_roc_auc_all"]} FBR {h["false_bridge_rate"]}')
    teacher_rec = b3 if teacher == 'B3_L2prior' else a1
    t_metrics = {'split': SS.ROLLBACK_SPLIT, **{k: teacher_rec['headline'][k] for k in
                                                ('centerline_f1_50nm', 'false_bridge_rate')},
                 'distractor_fp_pct': dist[teacher]['distractor_fp_pct']}
    s_metrics = {'split': SS.ROLLBACK_SPLIT, **{k: b4['headline'][k] for k in ('centerline_f1_50nm', 'false_bridge_rate')},
                 'distractor_fp_pct': dist['B4_semisup']['distractor_fp_pct']}
    conc_flat = {**{k: conc_all[k] for k in ('max_tier_share', 'max_tier', 'max_cluster_share', 'max_cluster',
                                              'threshold')},
                 'concentrated': concentration['concentrated'],
                 'concentrated_folds': [k for k, c in conc_fold.items() if c['concentrated']],
                 'concentrated_pooled': conc_all['concentrated']}
    rollback = SS.evaluate_student_rollback(t_metrics, s_metrics, conc_flat)
    rollback['teacher_arm'] = teacher
    log(f'  B4 rollback: {rollback["rolled_back"]} {rollback["reasons"]}')

    # ---- step 4: jitter invariance (A1 RD-M1 checkpoints, B3, B4) ----
    G['jit'] = {}
    shift_rows: dict[tuple, dict] = {}
    for arm in ALL_NEURAL_ARMS:
        ckdir = (REPO / M1_RUNS / 'ckpt' / arm) if arm == 'A1_eroded_L1' else (runs_dir / 'ckpt' / arm)
        uses_b = arm == 'B3_L2prior' or (arm == 'B4_semisup' and in_ch == 2)
        for k in sorted(folds):
            for fid in folds[k]['val']:
                f = frames[fid]
                variants = {'orig': None, **jitters}
                feats = {}
                with clock('jitter'):
                    for name, spec in variants.items():
                        im = f['img'] if spec is None else jitter_image(f['img'], *spec)
                        if uses_b:
                            bm = V.prior_maps(vfm, {k: l2[k]}, im, f['px'], device, V.grey_stats(im))[k]['B']
                            feats[name] = l2_feat(im, FL.mad_stats(im), bm, FL.mad_stats(bm))
                        else:
                            feats[name] = gray_feat(im, FL.mad_stats(im))
                    for seed in seeds:
                        m, _ = load_unet(ckdir / f'{k}_s{seed}.pt', device)
                        p0 = predict(m, feats['orig'], device)
                        G['jit'][(arm, k, seed, fid, 'orig')] = p0.astype(np.float16)
                        for name in jitters:
                            pt = predict(m, feats[name], device)
                            G['jit'][(arm, k, seed, fid, name)] = pt.astype(np.float16)
                            shift_rows[(arm, k, seed, fid, name)] = _shift_stats(p0, pt)
                        del m
        log(f'  jitter {arm}: done')
    with ctx.Pool(min(workers, 48)) as pool:
        jev = dict(pool.map(_jitter_eval_worker, sorted(G['jit'])))
    jitter = {'rule': JITTER_RULE, 'transforms': {k: list(v) for k, v in jitters.items()}, 'arms': {}}
    for arm in ALL_NEURAL_ARMS:
        jitter['arms'][arm] = {}
        for name in jitters:
            keys = [k for k in shift_rows if k[0] == arm and k[4] == name]
            rows = []
            for key in keys:
                o = jev[key[:4] + ('orig',)]
                t = jev[key]
                rows.append({**shift_rows[key],
                             'f1_delta': None if o['f1'] is None or t['f1'] is None else t['f1'] - o['f1'],
                             'auc_delta': None if o['auc'] is None or t['auc'] is None else t['auc'] - o['auc']})
            cell = {m: EM.mean_of(rows, m) for m in ('prob_shift_sd', 'logit_shift_sd', 'mean_abs_prob_shift',
                                                     'mask_flip_pct', 'f1_delta', 'auc_delta')}
            cell['max_abs_prob_shift_sd'] = EM._r(max((abs(r['prob_shift_sd']) for r in rows
                                                       if r['prob_shift_sd'] is not None), default=None))
            cell['n'] = len(rows)
            cell['within_0.2_sd'] = bool(cell['max_abs_prob_shift_sd'] is not None and cell['max_abs_prob_shift_sd'] < 0.2)
            jitter['arms'][arm][name] = cell
    del G['jit']

    # ---- step 5: report ----
    auto = {m: slim(r, f'{M1_SUMMARY} autonomous_b5_baselines.{m} (verbatim)')
            for m, r in m1s['autonomous_b5_baselines'].items()}
    for m in ('rfs_4fold', 'frangi_dark_ridge'):
        auto[m]['rd_m2_distractor_fp'] = {k: dist[m][k] for k in ('collagen_fp_pct', 'membrane_fp_pct',
                                                                   'distractor_fp_pct')}
    b1 = rd_m1_b1(m1s, split, dist['B1_L1geom'])
    tag_non_cell(b3, 'RD-M2 trained', split)
    b3['distractor_fp'] = dist['B3_L2prior']
    b4['distractor_fp'] = dist['B4_semisup']
    b3['kill_switch'] = kill
    b3['status'] = 'KILLED (kill switch)' if kill['killed'] else 'SURVIVED'
    b4['rollback'] = rollback
    b4['status'] = 'ROLLED_BACK' if rollback['rolled_back'] else 'ACCEPTED'
    sup = {**{a: cells[a] for a in FACTORIAL_ORDER}, 'B1_L1geom': b1, 'B3_L2prior': b3}
    semi = {'B4_semisup': b4}
    for r in list(sup.values()) + list(semi.values()):
        r.pop('_null_scores', None)
    gates = {'B3_L2prior_vs_A1_eroded_L1': gate_b3_a1,
             'B3_L2prior_vs_rfs_4fold': dev_gate(auto['rfs_4fold'], b3, 'B3_L2prior vs rfs_4fold'),
             'B4_semisup_vs_teacher': dev_gate(teacher_rec, b4, f'B4_semisup vs teacher {teacher}'),
             'B4_semisup_vs_rfs_4fold': dev_gate(auto['rfs_4fold'], b4, 'B4_semisup vs rfs_4fold')}
    sel, mvp = m2_selection_and_mvp_fallback(auto, sup, semi, kill, rollback, gates, a1,
                                             m1s['selected_vs_rfs_4fold_paired'])
    ps_frame_tab = {f'{k}:{f}': {'fold': k, 'frame': f, 'tier': tier_of[f], **ps_records[(k, f)]}
                    for (k, f) in sorted(ps_records)}
    tiers: dict[str, dict] = {}
    for (k, f), r in ps_records.items():
        t = tiers.setdefault(tier_of[f], {'fg': 0, 'n': 0, 'bg0': 0})
        t['fg'] += r['pseudo_fg_px']
        t['bg0'] += r['bg0_px']
        t['n'] += r['n_px']
    per_tier = {t: {'pseudo_fg_frac': round(v['fg'] / v['n'], 6), 'bg0_frac': round(v['bg0'] / v['n'], 6)}
                for t, v in sorted(tiers.items())}
    per_cluster = {}
    for c in SS.OVERLAP_CLUSTERS_IN_POOL:
        rr = [r for (k, f), r in ps_records.items() if f in c]
        per_cluster[SS.cluster_name(c)] = {'pseudo_fg_frac_mean': EM.mean_of(rr, 'pseudo_fg_frac'),
                                           'n_frame_folds': len(rr)}
    n_sat = sum(r['pseudo_fg_saturated'] for r in ps_records.values())
    n_bsat = sum(r['bg0_saturated'] for r in ps_records.values())
    pseudo = {
        'pool': 'rd_m2_unlabelled_pool (26 TEM frames)', 'pseudo_frames_used': used,
        'pseudo_frames_by_fold': ps_by_fold,
        'fold_rule': 'student for validation fold k pseudo-labels only pool groups allocated to another fold '
                     '(splits.rd_m2_training_frames minus fold-locked 19/20/37)',
        'teacher': teacher, 'teacher_checkpoints': {k: [f'{splits.rel(teacher_ck, REPO)}/{r}.pt' for r in v]
                                                     for k, v in teacher_runs.items()},
        'teacher_ensemble': f'{len(SS.TEACHER_SEEDS)} seeds x {len(SS.TTA_OPS)} rot90 TTA ops',
        'rules': {'p_min': SS.P_MIN, 'sd_max': SS.SD_MAX, 'collar_nm': SS.COLLAR_NM,
                  'bg0': 'targets.audit_empty_lumen_bg AND >= 450 nm from pseudo-fg, validated with '
                         'targets.validate_trinary_target_contract; everything else 255',
                  'pseudo_fg_saturation_frac': SS.PSEUDO_FG_SATURATION_FRAC,
                  'bg0_saturation_frac': SS.BG0_SATURATION_FRAC},
        'per_frame': ps_frame_tab, 'per_tier': per_tier, 'per_overlap_cluster': per_cluster,
        'concentration': concentration,
        'bg_confirmation_manifest': {'file': ps_bg_file, 'entries': ps_bg_entries},
        'saturation': {'n_frame_folds': len(ps_records), 'n_pseudo_fg_saturated': n_sat, 'n_bg0_saturated': n_bsat,
                       'note': ('teacher over-segmentation saturates the admitted pseudo-foreground (> 10 % of the '
                                f'frame) on {n_sat}/{len(ps_records)} frame-folds') if n_sat else
                       'no frame-fold exceeds the 10 % pseudo-foreground saturation flag'}}
    gpu_h = clock.s / 3600.0
    ledger_path = REPO / LEDGER
    ledger = json.loads(ledger_path.read_text(encoding='utf-8'))
    if not args.smoke:
        ledger['milestones']['RD-M2'] = {
            'gpu_hours': round(gpu_h, 4), 'gpu_wall_s': round(clock.s, 1), 'cap_gpu_hours': M2_GPU_CAP_H,
            'device': torch.cuda.get_device_name(0), 'parts_s': {k: round(v, 1) for k, v in clock.parts.items()},
            'measure': 'torch.cuda.synchronize()-bracketed wall time of DINOv2 token / prior extraction, U-Net '
                       'training + inference, teacher pseudo-labelling and jitter inference (CPU work excluded)',
            'note': 'B3_L2prior + B4_semisup + A4_rough_L4 + A5_rough_L6 x F0..F3 x 3 seeds, 320 steps each'}
        ledger['total_gpu_hours'] = round(sum(m['gpu_hours'] for m in ledger['milestones'].values()), 4)
        M1.write_json(ledger_path, ledger)
    within = bool(gpu_h <= M2_GPU_CAP_H and (ledger.get('total_gpu_hours') or 0) <= TOTAL_GPU_CAP_H)
    headline_whitelist = list(EM.HEADLINE_METRICS)
    abl = {m: r.get('ablation_diagnostics') for t in (auto, sup, semi) for m, r in t.items()
           if isinstance(r, dict) and r.get('ablation_diagnostics')}
    summary = {
        'schema_version': 'bm_1_11_rd_m2/v1', 'spec': 'SPEC-1.11-RD-04', 'date_jst': '2026-12-15', 'challenge': '1.11',
        'authorization': 'DEC-41 (LLM-Wiki/decisions.md)',
        'plan': 'knowledge/handoff/plan_1_11_redesigned_roadmap.md sections 3.2, 4.3, 5.2, 6.1-6.3',
        'command': command_string(argv if argv is not None else sys.argv[1:]),
        'git_base_commit': M1.git('rev-parse', 'HEAD'), 'smoke': bool(args.smoke),
        'split': {'path': M1.SPLIT_JSON, 'sha256': sp['sha256'], 'verified_before_training': True},
        'split_label': 'dev only: grouped 4-fold CV (F0..F3) over the 8 thickness-eligible reviewed TEM frames of one '
                       'specimen (Os80_IIb); unlabelled pool frames only feed pseudo-labels; nothing here is held-out '
                       'or fresh',
        **ledger_report(split, used, bg_manifest),
        'pseudo_frames_used': used,
        'cv_frames': G['cv_frames'], 'detection_only_frame': DET05,
        'headline_metrics': headline_whitelist,
        'headline_note': 'overlap metrics are agreement with the rough hand-painted brush (vs_rough_brush), never '
                         'physical truth; rough-brush fgDice is reported only under ablation_diagnostics',
        'rd_m1_reference': {'path': M1_SUMMARY, 'sha256': M1.sha256_bytes((REPO / M1_SUMMARY).read_bytes()),
                            'reused_verbatim': ['autonomous_b5_baselines', 'prompted_diagnostics',
                                                *[f'tier1_neural_arms.{a}' for a in FACTORIAL_M1_CELLS],
                                                'tier1_neural_arms.B1_L1geom'],
                            'a1_checkpoint_parity': a1_parity, 'gap_plans_identical_to_rd_m1': True},
        'protocol': {
            'train': TRAIN | {'steps': steps}, 'seeds': list(seeds), 'arms': {**ARMS, **FACTORIAL_NEW},
            'equal_budget': budget, 'supervised_factorial': FACTORIAL_PROTOCOL,
            'b3_kill_switch': B3_KILL, 'distractors': DISTRACTOR, 'jitter': {'rule': JITTER_RULE},
            'promotion_gate': PROMOTION, 'semisup': {'p_min': SS.P_MIN, 'sd_max': SS.SD_MAX, 'collar_nm': SS.COLLAR_NM,
                                                     'pseudo_weight': SS.PSEUDO_WEIGHT, 'max_cycles': SS.MAX_CYCLES,
                                                     'concentration_max': SS.CONCENTRATION_MAX,
                                                     'tta_ops': list(SS.TTA_OPS), 'teacher_seeds': list(SS.TEACHER_SEEDS)},
            'l2': {'fov_nm': V.FOV_NM, 'min_tile_px': V.MIN_TILE_PX, 'input_px': V.VFM_INPUT_PX, 'n_pca': V.N_PCA,
                   'k': V.K_CLUSTERS, 'tau': V.SOFTMAX_TAU, 'tokens_per_frame': V.TOKENS_PER_FRAME,
                   'grey': 'frame p1..p99 -> [0, 1], (g, g, g), ImageNet mean / std', 'b_unit': V.B_UNIT,
                   'nuisance_r_max': V.NUISANCE_R_MAX},
            'frozen_before_run': 'every parameter above is fixed in scripts/bm_1_11_m2_semisup.py and '
                                 'src/mic_agent/bm_1_11/{vfm_l2,semisup}.py before the first RD-M2 run (B-2)'},
        'l2_prior': {'provenance': V.vfm_provenance(),
                     'fits': {k: l2[k].record() for k in sorted(folds)},
                     'l2_fit_frames': {k: l2[k].fit_frames for k in sorted(folds)},
                     'nuisance_audit': nuisance},
        'autonomous_b5_baselines': auto,
        'supervised_and_vfm_arms': sup,
        'supervised_factorial': factorial_table(sup),
        'semisup_arms': semi,
        'prompted_diagnostics': copy.deepcopy(m1s['prompted_diagnostics']),
        'ablation_diagnostics': {'note': 'rough-brush fgDice (agreement with the painted brush) - ablation only, never '
                                         'a headline', 'methods': abl},
        'pseudo_labels': pseudo,
        'controls': {'distractor_fp': {'definition': DISTRACTOR, 'methods': dist},
                     'gap_insertion': {m: {'false_bridge_rate': r['headline'].get('false_bridge_rate'),
                                           'gap_recall': r['headline'].get('gap_recall'),
                                           'n_gaps_evaluable_per_replicate': r.get('cohort_tem8', {}).get('n_gaps_evaluable'),
                                           'n_gaps_inserted_per_replicate': r.get('cohort_tem8', {}).get('n_gaps_inserted'),
                                           'passes_fbr_le_0.10': M1._passes_fbr(r) if r['headline'].get('false_bridge_rate') is not None else None}
                                       for t in (auto, sup, semi) for m, r in t.items() if 'headline' in r
                                       and m not in M1.CONTROLS},
                     'jitter_invariance': jitter},
        'b3_kill_switch': kill, 'b4_rollback': rollback,
        'promotion_gates': gates,
        'selection': {**sel, 'mvp_fallback': mvp},
        'best_autonomous_detector': sel['best_autonomous_detector'],
        'gpu': {'gpu_hours_rd_m2': round(gpu_h, 4), 'gpu_wall_s': round(clock.s, 1),
                'parts_s': {k: round(v, 1) for k, v in clock.parts.items()},
                'cap_rd_m2_gpu_hours': M2_GPU_CAP_H, 'cumulative_gpu_hours': ledger.get('total_gpu_hours'),
                'cap_total_gpu_hours': TOTAL_GPU_CAP_H, 'ledger_before': ledger_pre,
                'device': torch.cuda.get_device_name(0), 'within_caps': within},
        'wall_time_s': None,
        'artifacts_local_only': {'oof': f'{splits.rel(runs_dir, REPO)}/oof/<arm>/<frame>.npz',
                                 'checkpoints': f'{splits.rel(runs_dir, REPO)}/ckpt/<arm>/<fold>_s<seed>.pt',
                                 'ledger': LEDGER},
        'caveats': [
            'single specimen (Os80_IIb); all numbers are dev (grouped CV) and descriptive',
            'overlap metrics are agreement with a rough brush; off-brush BM is unknown, so precision against the '
            'brush understates true precision for every method alike',
            'bg=0 labels (reviewed and pseudo) are the DEC-41 audited empty-lumen fallback, not human-confirmed',
            'distractor sites are automatic (D-band periodicity / gradient rules, >= 450 nm from brush); an '
            'unpainted BM segment can still sit among the membrane sites, so distractor FP is an upper bound',
            'the RD-M1 teacher A1_eroded_L1 marks most non-lumen tissue as foreground (see its pred_fg_px), so '
            'its pseudo-labels are dominated by that over-segmentation (pseudo_labels.saturation)',
            'B4 sees 8 reviewed + 8 pseudo patches per step (320 steps, same as every arm); its compute per step is '
            'therefore about twice the supervised arms\'',
            'artificial-gap insertion splices bright lumen texture; it tests bridging of an abrupt, high-contrast '
            'break, not of a subtle biological interruption', *FACTORIAL_CAVEATS],
    }
    SS.validate_rd_m2_report(summary, split)
    SS.assert_equal_budget({a: sup[a]['budget'] for a in ('B3_L2prior', *FACTORIAL_NEW)} | {'B4_semisup': b4['budget']},
                           SS.EQUAL_BUDGET if not args.smoke else {**SS.EQUAL_BUDGET, 'steps': steps, 'seeds': list(seeds)})
    if not args.smoke:
        SS.validate_supervised_factorial(sup)
        SS.validate_pseudo_bg_provenance(pseudo['bg_confirmation_manifest']['entries'])
    check_protected_clean()
    summary['frozen_paths_clean_after_run'] = True
    summary['wall_time_s'] = round(time.time() - t_start, 1)
    out_dir.mkdir(parents=True, exist_ok=True)
    M1.write_json(out_dir / 'summary_m2.json', summary)
    write_notes(summary, out_dir)
    log(f'done: B3 killed={kill["killed"]}, B4 rolled back={rollback["rolled_back"]}, best autonomous '
        f'{sel["best_autonomous_detector"]}; GPU {gpu_h:.3f} h; wall {time.time() - t_start:.0f} s -> {out_dir}')
    return 0


# ================================================================================================ --complete-r1 ==
REVIEW_R1 = 'runs/1_11_rd/reviews/rd_m2_r1_gpt63.md'
PRESERVED_ARMS = ('B3_L2prior', 'B4_semisup')


def _tree_digests(runs_dir: Path, arms=PRESERVED_ARMS) -> dict[str, str]:
    out = {}
    for sub in ('ckpt', 'oof'):
        for arm in arms:
            for p in sorted((runs_dir / sub / arm).glob('*')):
                out[splits.rel(p, REPO)] = M1.sha256_bytes(p.read_bytes())
    return out


def _canon(o):
    return json.loads(splits.canonical_json_bytes(o))


def complete_r1(args, argv) -> int:
    """Close RD-M2 review round 1 on the saved run (no re-training of B3 / B4).

    Keeps every saved ``B3_L2prior`` / ``B4_semisup`` checkpoint, OOF map, metric and jitter record verbatim
    (artefact SHA-256 before == after, records deep-equal), and adds: the 53-path opened-PNG verification; the two
    missing plan-5.2 factorial cells ``A4_rough_L4`` / ``A5_rough_L6`` (RD-M1 trainer and budget) with full metrics,
    gap insertion and distractor FP, plus distractor FP of the RD-M1 cells A0 / A2 / A3 from their saved OOF maps; the
    persisted pseudo-bg masks + manifest from a deterministic re-run of the A1 teacher ensemble, asserted equal to the
    saved per-frame pseudo-label records; the unrounded B3 kill switch; the corrected MVP-fallback selection.
    """
    t_start = time.time()
    runs_dir = REPO / args.runs
    out_dir = REPO / args.out
    workers = args.workers
    ctx = mp.get_context('fork')
    steps, seeds = TRAIN['steps'], SEEDS
    sp = M1.verify_split()
    split = sp['split']
    log(f'[complete-r1] split verified sha256={sp["sha256"]}')
    ledger_pre = check_ledger_before()
    check_protected_clean()
    m1s = json.loads((REPO / M1_SUMMARY).read_text(encoding='utf-8'))
    s_path = out_dir / 'summary_m2.json'
    old_bytes = s_path.read_bytes()
    old = json.loads(old_bytes)
    if old.get('smoke') or old.get('spec') != 'SPEC-1.11-RD-04' or old['split']['sha256'] != sp['sha256']:
        raise SystemExit('HARD STOP: saved summary_m2.json is a smoke run, another spec or another split')
    if 'r1_completion' in old:
        raise SystemExit('HARD STOP: summary_m2.json already carries r1_completion (run once)')
    if old['pseudo_labels']['teacher'] != TEACHER_FALLBACK or not old['b3_kill_switch']['killed']:
        raise SystemExit('HARD STOP: --complete-r1 expects the saved run with B3 killed and the A1 teacher')
    if m1s['split']['sha256'] != sp['sha256']:
        raise SystemExit('HARD STOP: RD-M1 summary built on another split')
    SS.assert_equal_budget({'RD-M1 protocol': {**m1s['protocol']['train'], 'seeds': m1s['protocol']['seeds']},
                            'this script': {**TRAIN, 'seeds': list(SEEDS)}})
    keep = {t: copy.deepcopy(old[t][a]) for t, a in (('supervised_and_vfm_arms', 'B3_L2prior'),
                                                     ('semisup_arms', 'B4_semisup'))}
    keep_other = {k: copy.deepcopy(old[k]) for k in ('b4_rollback', 'promotion_gates', 'autonomous_b5_baselines',
                                                     'prompted_diagnostics', 'l2_prior')}
    keep_jitter = copy.deepcopy(old['controls']['jitter_invariance'])
    digests_before = _tree_digests(runs_dir)
    log(f'[complete-r1] {len(digests_before)} saved B3/B4 checkpoint + OOF files hashed')

    # ---- reviewed frames (ledger), geometry, gap plans, distractor sites ----
    G['split'] = split
    folds = split['tem_cv_folds']
    G['cv_frames'] = [f for k in sorted(folds) for f in folds[k]['val']]
    train_of = {k: sorted(f for kk, v in folds.items() if kk != k for f in v['val']) for k in folds}
    bg_manifest = json.loads((REPO / M1.BG_MANIFEST).read_text(encoding='utf-8'))
    frames = M1.load_frames(split, bg_manifest)
    G['frames'] = frames
    G['nonai'] = load_script_module('mic_1_11_nonai_benchmark')
    with ctx.Pool(min(workers, 9)) as pool:
        res = pool.map(M1._geom_worker, list(frames))
    G['geom'] = {fid: g for fid, g, _, _ in res}
    G['plans'] = {fid: p for fid, _, p, _ in res if fid != DET05}
    if json.loads(json.dumps({fid: i for fid, _, _, i in res if i is not None})) != m1s['gap_plan_info']:
        raise SystemExit('HARD STOP: gap-insertion plans differ from RD-M1 (shared plans required)')
    with ctx.Pool(min(workers, 8)) as pool:
        G['distractors'] = dict(pool.map(_distractor_worker, G['cv_frames']))

    # ---- parity: distractor FP recomputed from every saved OOF must equal the saved values ----
    dist_old = old['controls']['distractor_fp']['methods']
    dist = {}
    parity = {}
    for arm, rr in (('A1_eroded_L1', M1_RUNS), ('B1_L1geom', M1_RUNS), ('rfs_4fold', M1_RUNS),
                    ('B3_L2prior', args.runs), ('B4_semisup', args.runs)):
        d = summarize_distractors(saved_oof_distractors(arm, seeds, rr))
        parity[arm] = _canon(d) == _canon(dist_old[arm])
        if not parity[arm]:
            raise SystemExit(f'HARD STOP: distractor FP of saved {arm} OOF differs from summary_m2.json')
    log(f'[complete-r1] distractor parity vs saved summary: {parity}')
    for arm in ('A0_rough_L1', 'A2_eroded_L4', 'A3_eroded_L6'):
        dist[arm] = summarize_distractors(saved_oof_distractors(arm, seeds))
        log(f'  {arm} (saved RD-M1 OOF) distractor FP {dist[arm]["distractor_fp_pct"]}')
    dist['A1_eroded_L1'] = dist_old['A1_eroded_L1']

    # ---- unrounded B3 kill switch (SHOULD_FIX #2) ----
    f1_raw = raw_macro_f1({'A1_eroded_L1': M1_RUNS, 'B3_L2prior': args.runs}, seeds, workers)
    f1_parity = {}
    for a, t in (('A1_eroded_L1', 'supervised_and_vfm_arms'), ('B3_L2prior', 'supervised_and_vfm_arms')):
        head = old[t][a]['headline']['centerline_f1_50nm']
        f1_parity[a] = {'unrounded': f1_raw[a], 'saved_headline': head, 'abs_diff': abs(f1_raw[a] - head)}
        if abs(f1_raw[a] - head) > 2e-4:
            raise SystemExit(f'HARD STOP: recomputed {a} F1@50 {f1_raw[a]} far from the saved headline {head}')
    log(f'[complete-r1] unrounded F1@50 {f1_raw}')
    cells = {a: rd_m1_cell(m1s, a, split, dist[a]) for a in FACTORIAL_M1_CELLS}
    a1 = cells['A1_eroded_L1']
    if _canon({k: a1[k] for k in ('headline', 'per_frame')}) != _canon(
            {k: old['supervised_and_vfm_arms']['A1_eroded_L1'][k] for k in ('headline', 'per_frame')}):
        raise SystemExit('HARD STOP: A1_eroded_L1 record differs from the saved summary')
    b3 = copy.deepcopy(keep['supervised_and_vfm_arms'])
    kill = b3_kill_decision(a1, b3, old['promotion_gates']['B3_L2prior_vs_A1_eroded_L1'], old['l2_prior']['nuisance_audit'],
                            dist_old['A1_eroded_L1']['distractor_fp_pct'], dist_old['B3_L2prior']['distractor_fp_pct'],
                            f1_raw=f1_raw)
    ok = old['b3_kill_switch']
    if kill['killed'] != ok['killed'] or kill['checks'] != ok['checks']:
        raise SystemExit(f'HARD STOP: unrounded kill decision {kill["checks"]} differs from the saved {ok["checks"]}')
    log(f'[complete-r1] B3 kill switch (unrounded gain {kill["macro_f1_gain_vs_A1_unrounded"]:.6f}): '
        f'killed={kill["killed"]} failed={kill["failed"]}')

    # ---- GPU: pseudo-bg manifest (parity fail-fast), then the A4 / A5 factorial cells ----
    import torch
    device = torch.device('cuda')
    prior_m2_h = json.loads((REPO / LEDGER).read_text(encoding='utf-8'))['milestones']['RD-M2']['gpu_hours']
    clock = GpuClock(M2_GPU_CAP_H - prior_m2_h)
    G['preds'] = {}
    G['feats_gray'] = {f: gray_feat(frames[f]['img'], frames[f]['norm_stats']) for f in frames}
    for arm in FACTORIAL_NEW:
        if (runs_dir / 'ckpt' / arm).exists() or (runs_dir / 'oof' / arm).exists():
            raise SystemExit(f'HARD STOP: {arm} artefacts already exist under {args.runs}')

    sbf = M1.prohibited_pools(split)['sbfsem']
    SS.validate_semisup_pool(split['rd_m2_unlabelled_pool']['frames'], split, sbf)
    ps_by_fold = {k: SS.fold_pseudo_frames(split, k) for k in folds}
    if ps_by_fold != old['pseudo_labels']['pseudo_frames_by_fold']:
        raise SystemExit('HARD STOP: pseudo frames by fold differ from the saved run')
    used = sorted({f for v in ps_by_fold.values() for f in v})
    pool_frames = read_pool_frames(split, used)
    G['pool'] = pool_frames
    teacher_ck = REPO / M1_RUNS / 'ckpt' / TEACHER_FALLBACK
    G['ps_stats'] = {}
    for k in sorted(folds):
        models = []
        for seed in SS.TEACHER_SEEDS:
            m, ck = load_unet(teacher_ck / f'{k}_s{seed}.pt', device)
            if ck['train_frames'] != train_of[k]:
                raise SystemExit(f'HARD STOP: teacher {k} s{seed} trained on {ck["train_frames"]}')
            models.append(m)
        with clock('pseudo_bg_manifest'):
            for fid in ps_by_fold[k]:
                x = gray_feat(pool_frames[fid]['img'], pool_frames[fid]['norm_stats'])
                probs = []
                for m in models:
                    probs += SS.tta_forward(lambda xt, mm=m: predict(mm, xt, device), x)
                G['ps_stats'][(k, fid)] = SS.ensemble_mean_sd(probs)
        del models
        torch.cuda.empty_cache()
        log(f'  teacher {TEACHER_FALLBACK} fold {k}: ensemble on {len(ps_by_fold[k])} pool frames')
    G['pseudo_bg_dir'] = runs_dir / 'pseudo_bg'
    with ctx.Pool(min(workers, 32)) as pool:
        pres = pool.map(_pseudo_target_worker, sorted(G['ps_stats']))
    del G['ps_stats']
    old_pf = old['pseudo_labels']['per_frame']
    mism = {}
    for (k, f), _, rec, _ in pres:
        want = {kk: v for kk, v in old_pf[f'{k}:{f}'].items() if kk not in ('fold', 'frame', 'tier')}
        if _canon(rec) != _canon(want):
            mism[f'{k}:{f}'] = {kk: (rec.get(kk), want.get(kk)) for kk in set(rec) | set(want)
                                if _canon({'v': rec.get(kk)}) != _canon({'v': want.get(kk)})}
    if mism or len(pres) != len(old_pf):
        raise SystemExit(f'HARD STOP: re-run pseudo-label records differ from the saved B4 run: {mism}')
    ps_bg_entries = {f'{k}:{f}': e for (k, f), _, _, e in pres}
    ps_bg_file = write_pseudo_bg_manifest(ps_bg_entries, runs_dir, TEACHER_FALLBACK, sp['sha256'])
    log(f'[complete-r1] pseudo-bg parity: {len(pres)}/{len(old_pf)} frame-fold records identical; manifest '
        f'{ps_bg_file["path"]} ({ps_bg_file["n_entries_bg0_px_gt_0"]} with bg0 > 0)')
    del pres
    for arm in FACTORIAL_NEW:
        cells[arm], dist[arm] = train_factorial_arm(arm, runs_dir, seeds, steps, device, clock, workers)

    # ---- opened-PNG verification (MUST_FIX #2) ----
    led = ledger_report(split, used, bg_manifest)
    for k in ('frames_read', 'frames_payload_sha256_verified', 'frame_read_ledger', 'unlabelled_pool_frames_read',
              'reserved_frames_read', 'fold_locked_frames_read', 'sbfsem_frames_read', 'prohibited_frames_opened',
              'unpermitted_frames_opened'):
        if _canon(led[k]) != _canon(old[k]):
            raise SystemExit(f'HARD STOP: read ledger {k} differs from the saved run')
    log(f'[complete-r1] opened PNG paths verified: {len(led["opened_paths_verified"])}')

    # ---- report ----
    gpu_add_h = clock.s / 3600.0
    sup = {**{a: cells[a] for a in FACTORIAL_ORDER},
           'B1_L1geom': rd_m1_b1(m1s, split, dist_old['B1_L1geom']), 'B3_L2prior': b3}
    tag_non_cell(b3, 'RD-M2 trained', split)
    b3['kill_switch'] = kill
    semi = {'B4_semisup': copy.deepcopy(keep['semisup_arms'])}
    auto = copy.deepcopy(keep_other['autonomous_b5_baselines'])
    gates = copy.deepcopy(keep_other['promotion_gates'])
    sel, mvp = m2_selection_and_mvp_fallback(auto, sup, semi, kill, keep_other['b4_rollback'], gates, a1,
                                             m1s['selected_vs_rfs_4fold_paired'])
    if sel['best_autonomous_detector'] != old['best_autonomous_detector'] or \
            mvp['applied'] != old['selection']['mvp_fallback']['applied']:
        raise SystemExit('HARD STOP: corrected selection changes the saved outcome unexpectedly; inspect first')
    new = copy.deepcopy(old)
    new.update({k: v for k, v in led.items()})
    new['supervised_and_vfm_arms'] = sup
    new['supervised_factorial'] = factorial_table(sup)
    new['b3_kill_switch'] = kill
    new['selection'] = {**sel, 'mvp_fallback': mvp}
    new['best_autonomous_detector'] = sel['best_autonomous_detector']
    new['pseudo_labels']['bg_confirmation_manifest'] = {'file': ps_bg_file, 'entries': ps_bg_entries}
    new['rd_m1_reference']['reused_verbatim'] = [
        'autonomous_b5_baselines', 'prompted_diagnostics', *[f'tier1_neural_arms.{a}' for a in FACTORIAL_M1_CELLS],
        'tier1_neural_arms.B1_L1geom']
    new['protocol']['arms'] = {**old['protocol']['arms'], **FACTORIAL_NEW}
    new['protocol']['supervised_factorial'] = FACTORIAL_PROTOCOL
    for arm in ('A0_rough_L1', 'A2_eroded_L4', 'A3_eroded_L6', *FACTORIAL_NEW):
        new['controls']['distractor_fp']['methods'][arm] = dist[arm]
        r = sup[arm]
        new['controls']['gap_insertion'][arm] = {
            'false_bridge_rate': r['headline'].get('false_bridge_rate'), 'gap_recall': r['headline'].get('gap_recall'),
            'n_gaps_evaluable_per_replicate': r.get('cohort_tem8', {}).get('n_gaps_evaluable'),
            'n_gaps_inserted_per_replicate': r.get('cohort_tem8', {}).get('n_gaps_inserted'),
            'passes_fbr_le_0.10': M1._passes_fbr(r) if r['headline'].get('false_bridge_rate') is not None else None}
        if r.get('ablation_diagnostics'):
            new['ablation_diagnostics']['methods'][arm] = r['ablation_diagnostics']
    new['caveats'] = list(old['caveats']) + [c for c in FACTORIAL_CAVEATS if c not in old['caveats']]
    ledger_path = REPO / LEDGER
    ledger = json.loads(ledger_path.read_text(encoding='utf-8'))
    m2l = ledger['milestones']['RD-M2']
    parts_add = {k: round(v, 1) for k, v in clock.parts.items()}
    m2l['gpu_hours'] = round(m2l['gpu_hours'] + gpu_add_h, 4)
    m2l['gpu_wall_s'] = round(m2l['gpu_wall_s'] + clock.s, 1)
    m2l['parts_s'] = {**m2l['parts_s'], **parts_add}
    m2l['note'] = (m2l['note'] + '; review round 1 completion (--complete-r1): A4_rough_L4 + A5_rough_L6 x F0..F3 '
                   'x 3 seeds, 320 steps each, + A1 teacher re-run for the pseudo-bg manifest')
    m2l['r1_completion'] = {'gpu_hours': round(gpu_add_h, 4), 'gpu_wall_s': round(clock.s, 1), 'parts_s': parts_add,
                            'device': torch.cuda.get_device_name(0),
                            'measure': 'torch.cuda.synchronize()-bracketed wall time; train_infer_* sections wrap '
                                       'bm_1_11_m1_train.run_arm whole (training, OOF / gap-crop inference and its '
                                       'checkpoint + OOF writes), pseudo_bg_manifest = A1 teacher 3-seed x 4-op TTA '
                                       'inference on the 78 pool frame-folds (CPU target building excluded)'}
    ledger['total_gpu_hours'] = round(sum(m['gpu_hours'] for m in ledger['milestones'].values()), 4)
    within = bool(m2l['gpu_hours'] <= M2_GPU_CAP_H and ledger['total_gpu_hours'] <= TOTAL_GPU_CAP_H)
    if not within:
        raise SystemExit('HARD STOP: GPU caps exceeded')
    new['gpu'].update({'gpu_hours_rd_m2': m2l['gpu_hours'], 'gpu_wall_s': m2l['gpu_wall_s'], 'parts_s': m2l['parts_s'],
                       'cumulative_gpu_hours': ledger['total_gpu_hours'], 'within_caps': within,
                       'r1_completion_gpu_hours': round(gpu_add_h, 4), 'r1_completion_parts_s': parts_add,
                       'r1_completion_ledger_before': ledger_pre})
    new['artifacts_local_only']['pseudo_bg_masks'] = f'{args.runs}/pseudo_bg/<fold>_<frame>_{{lumen,bg0}}.png'
    new['artifacts_local_only']['pseudo_bg_manifest'] = ps_bg_file['path']
    digests_after = _tree_digests(runs_dir)
    if digests_after != digests_before:
        raise SystemExit('HARD STOP: a saved B3 / B4 checkpoint or OOF file changed')
    new['r1_completion'] = {
        'review': REVIEW_R1, 'verdict_addressed': 'REQUEST_CHANGES (3 MUST_FIX / 2 SHOULD_FIX)',
        'command': command_string(argv if argv is not None else sys.argv[1:]),
        'git_base_commit': M1.git('rev-parse', 'HEAD'), 'date_jst': time.strftime('%Y-%m-%d %H:%M', time.localtime()),
        'previous_summary_sha256': M1.sha256_bytes(old_bytes),
        'fixes': {
            'MUST_FIX_1_pseudo_bg_provenance': f'{len(ps_bg_entries)} (fold, frame) entries with lumen / bg0 '
                                               'mask_sha256, criteria, min distance, saved mask paths + PNG SHA-256; '
                                               'validate_pseudo_bg_provenance passed with saved-mask re-hash',
            'MUST_FIX_2_opened_png_verification': f'{len(led["opened_paths_verified"])} opened PNG paths re-read and '
                                                  'verified (= every frame_read_ledger path)',
            'MUST_FIX_3_supervised_factorial': 'six {L1, L4, L6} x {rough_brush, eroded_rim_255} cells; A4_rough_L4 '
                                               '/ A5_rough_L6 trained; validate_supervised_factorial passed',
            'SHOULD_FIX_1_mvp_fallback': 'm2_selection_and_mvp_fallback: MVP whenever no survivor or no survivor '
                                         'passes its vs-rfs_4fold dev gate',
            'SHOULD_FIX_2_unrounded_kill': 'b3_kill_decision compares the unrounded gain recomputed from saved OOF'},
        'preserved_verbatim': {'arms': list(PRESERVED_ARMS), 'artefact_files_hashed': len(digests_before),
                               'artefact_sha256_unchanged': True,
                               'records_metrics_unchanged': ['B3_L2prior headline / per_frame / cohort / gates',
                                                             'B4_semisup (whole record)', 'b4_rollback',
                                                             'promotion_gates', 'jitter_invariance',
                                                             'pseudo_labels.per_frame']},
        'parity_checks': {'distractor_fp_from_saved_oof_equals_summary': parity,
                          'unrounded_f1_vs_saved_headline': f1_parity,
                          'pseudo_label_records_identical': f'{len(old_pf)}/{len(old_pf)}',
                          'read_ledger_identical': True, 'gap_plans_identical_to_rd_m1': True,
                          'b3_kill_decision_unchanged': True, 'selection_outcome_unchanged': True},
        'gpu_hours_added': round(gpu_add_h, 4), 'wall_time_s': None}
    # ---- validate, verify untouched, write ----
    for t, a in (('supervised_and_vfm_arms', 'B3_L2prior'), ('semisup_arms', 'B4_semisup')):
        base = {k: v for k, v in new[t][a].items() if k not in ('provenance', 'folds', 'kill_switch')}
        ref = {k: v for k, v in keep[t].items() if k not in ('provenance', 'folds', 'kill_switch')}
        if _canon(base) != _canon(ref):
            raise SystemExit(f'HARD STOP: {a} record changed beyond its provenance tags')
    for k, v in keep_other.items():
        if _canon(new[k]) != _canon(v):
            raise SystemExit(f'HARD STOP: {k} changed')
    if _canon(new['controls']['jitter_invariance']) != _canon(keep_jitter):
        raise SystemExit('HARD STOP: jitter_invariance changed')
    SS.validate_rd_m2_report(new, split)
    SS.validate_supervised_factorial(new['supervised_and_vfm_arms'])
    SS.assert_equal_budget({a: new['supervised_and_vfm_arms'][a]['budget'] for a in ('B3_L2prior', *FACTORIAL_NEW)}
                           | {'B4_semisup': new['semisup_arms']['B4_semisup']['budget']})
    SS.validate_pseudo_bg_provenance(ps_bg_entries, mask_loader=lambda p: _decode_png((REPO / p).read_bytes()))
    if len(new['opened_paths_verified']) != EXPECTED_OPENED_PNGS:
        raise SystemExit('HARD STOP: opened_paths_verified != 53')
    check_protected_clean()
    new['r1_completion']['wall_time_s'] = round(time.time() - t_start, 1)
    M1.write_json(ledger_path, ledger)
    M1.write_json(s_path, new)
    write_notes(new, out_dir)
    log(f'[complete-r1] done: GPU +{gpu_add_h:.3f} h (RD-M2 {m2l["gpu_hours"]} h, total {ledger["total_gpu_hours"]} h); '
        f'wall {time.time() - t_start:.0f} s -> {s_path}')
    return 0


# ================================================================================================ --refresh-annotation-audit ==
REFRESHED_KEYS = ('opened_paths_verified', 'opened_paths_verification')


def refresh_annotation_audit(args) -> int:
    """Close RD-M2 review round 2 on CPU (no training, no checkpoint / OOF / metric / ledger change).

    Re-verifies every opened PNG of the saved read ledger with the annotation brush checked against the raw upstream
    ``.nxs`` digest, asserts the recorded file SHA-256 of all 53 paths are unchanged, and rewrites only
    ``opened_paths_verified`` / ``opened_paths_verification`` of ``summary_m2.json`` (every other key deep-equal), then
    re-renders ``NOTES.md``.
    """
    t0 = time.time()
    out_dir = REPO / args.out
    s_path = out_dir / 'summary_m2.json'
    sp = M1.verify_split()
    log(f'[refresh-annotation-audit] split verified sha256={sp["sha256"]}')
    old = json.loads(s_path.read_bytes())
    if old.get('smoke') or old.get('spec') != 'SPEC-1.11-RD-04' or old['split']['sha256'] != sp['sha256']:
        raise SystemExit('HARD STOP: saved summary_m2.json is a smoke run, another spec or another split')
    if 'r1_completion' not in old or len(old.get('opened_paths_verified', {})) != EXPECTED_OPENED_PNGS:
        raise SystemExit('HARD STOP: --refresh-annotation-audit expects the round-1-completed summary (53 paths)')
    pool = old['pseudo_frames_used']
    if pool != old['unlabelled_pool_frames_read']:
        raise SystemExit('HARD STOP: pseudo_frames_used != unlabelled_pool_frames_read')
    bg_manifest = json.loads((REPO / M1.BG_MANIFEST).read_text(encoding='utf-8'))
    reviewed_opened = sorted(set(splits.REVIEWED_TEM) & set(old['frame_read_ledger']))
    try:
        trusted = load_trusted_brush_sha256(reviewed_opened)
        ver = verify_opened_png_inputs(old['frame_read_ledger'], M1.manifest_rows(), bg_manifest,
                                       reviewed=splits.REVIEWED_TEM, pool=pool, trusted_brush=trusted)
    except (ValueError, OSError, KeyError) as e:
        raise SystemExit(f'HARD STOP: opened PNG verification failed: {e}')
    if len(ver) != EXPECTED_OPENED_PNGS or set(ver) != set(old['opened_paths_verified']):
        raise SystemExit('HARD STOP: re-verified path set != the saved 53 opened_paths_verified')
    changed = [p for p, v in ver.items() if v['file_sha256'] != old['opened_paths_verified'][p]['file_sha256']]
    if changed:
        raise SystemExit(f'HARD STOP: opened PNG file SHA-256 changed since the saved run: {changed}')
    n_ann = sum(v['kind'] == 'annotation' and v['checks'].get('brush_mask_sha256_eq_trusted_nxs') is True
                for v in ver.values())
    if n_ann != len(reviewed_opened):
        raise SystemExit(f'HARD STOP: {n_ann} annotation records verified against .nxs, expected {len(reviewed_opened)}')
    new = copy.deepcopy(old)
    new['opened_paths_verified'] = ver
    new['opened_paths_verification'] = OPENED_PATHS_VERIFICATION.format(n=len(ver), nxs_key=NXS_BRUSH_KEY,
                                                                        n_nxs=len(trusted))
    if any(_canon(new[k]) != _canon(old[k]) for k in set(old) | set(new) if k not in REFRESHED_KEYS):
        raise SystemExit('HARD STOP: a key other than opened_paths_verified / opened_paths_verification changed')
    old_notes = (out_dir / 'NOTES.md').read_text(encoding='utf-8')
    M1.write_json(s_path, new)
    write_notes(new, out_dir)
    a, b = old_notes.splitlines(), (out_dir / 'NOTES.md').read_text(encoding='utf-8').splitlines()
    gone = sorted(set(a) - set(b))
    added = sorted(set(b) - set(a))
    log(f'[refresh-annotation-audit] {len(ver)} paths verified ({n_ann} annotations vs raw .nxs digests); '
        f'NOTES.md lines removed {len(gone)} / added {len(added)} (other lines only re-ordered); '
        f'{time.time() - t0:.1f} s -> {s_path}')
    return 0


# ================================================================================================ notes ==
NEGATIVE_CONTROL_LINES = [
    '## Negative-control finding & `DEC-41a` motivation (R-5)', '',
    '- `RD-M2` (together with `RD-M1`) establishes a clean **negative-control ablation proof**: when supervision sets '
    'only empty lumen/airspace (`>= 450 nm` from brush) to `bg=0` and leaves 100% of non-BM tissue as `255` IGNORE, '
    'all 9 scratch 24-ch `NativeResUNet2D` configurations (`{A0..A5, B1, B3, B4}`) converge to the same '
    'empty-airspace vs. tissue shortcut (**67.41–74.66%** OOF foreground at `p >= 0.5`, specifically `B3_L2prior` '
    '69.04% and `B4_semisup` 74.66%; **98.7–99.8%** distractor FP; **0.698–0.969** false-bridge rate; and **78/78** '
    'saturated pseudo-foreground frame-folds causing `B4_semisup` confirmation-bias rollback).',
    '- Because the resulting `RD-M1`/`RD-M2` MVP fallback (`frangi_dark_ridge`, `clDice 0.003`, `msDice10 0.002`, '
    '`1.0/32` evaluable gaps) is too sparse for downstream morphometry and SBF-SEM propagation, `RD-M3..RD-M5` must not '
    'advance `frangi_dark_ridge`; this motivates `DEC-41a` (`nnPU` + uniform area prior + phase-randomized '
    'contrast-null supervision, float32 logit storage, and `Apache-2.0` `dinov2-base` LoRA + multi-scale CNN stem) on '
    'the identical frozen `split_1_11_v1.json` CV before unlocking `RD-M3`.', '']


def write_notes(s: dict, out_dir: Path) -> Path:
    p = out_dir / 'NOTES.md'
    p.write_text(render_notes(s), encoding='utf-8')
    return p

_f = M1._fmt


def _review_status(s: dict) -> str:
    r = s.get('r1_completion')
    if not r:
        return 'No blind review has been run on this milestone yet (RT-12 round 1 pending).'
    return (f'Round 1 blind review `{r["review"]}` (`gpt-6.3-astra`): {r["verdict_addressed"]}; every finding fixed by '
            f'`--complete-r1` (below). Round 2 review pending (RT-12).')


def _r1_lines(s: dict) -> list[str]:
    r = s.get('r1_completion')
    out = []
    if s.get('opened_paths_verified'):
        n = len(s['opened_paths_verified'])
        kinds: dict[str, int] = {}
        for v in s['opened_paths_verified'].values():
            kinds[v['kind']] = kinds.get(v['kind'], 0) + 1
        out.append(f'- Opened-PNG verification: {n}/{sum(len(v) for v in s["frame_read_ledger"].values())} '
                   f'read-ledger paths re-read and verified ({", ".join(f"{c} {k}" for k, c in sorted(kinds.items()))}): '
                   f'{s.get("opened_paths_verification", "")}.')
    if r:
        pc = r['parity_checks']
        out += [f'- Review round 1 completion: `{r["command"]}` at `{r["git_base_commit"]}` ({r["date_jst"]} JST; '
                f'wall {r["wall_time_s"]} s; +{r["gpu_hours_added"]} GPU-h). Previous summary SHA-256 '
                f'`{r["previous_summary_sha256"]}`.',
                f'- Preserved verbatim: {", ".join(r["preserved_verbatim"]["arms"])} checkpoints + OOF '
                f'({r["preserved_verbatim"]["artefact_files_hashed"]} files, SHA-256 unchanged) and '
                f'{"; ".join(r["preserved_verbatim"]["records_metrics_unchanged"])}.',
                f'- Parity: distractor FP recomputed from saved OOF equals the summary for '
                f'{", ".join(a for a, v in pc["distractor_fp_from_saved_oof_equals_summary"].items() if v)}; '
                f'pseudo-label records {pc["pseudo_label_records_identical"]} identical on re-run; read ledger '
                f'identical; B3 kill decision and selection outcome unchanged; unrounded F1@50 vs saved headline: '
                + '; '.join(f'{a} {v["unrounded"]:.6f} vs {v["saved_headline"]}'
                            for a, v in pc['unrounded_f1_vs_saved_headline'].items()) + '.']
    return out


def _factorial_lines(s: dict) -> list[str]:
    fx = s.get('supervised_factorial')
    if not fx:
        return []
    out = ['## Supervised factorial {L1, L4, L6} x {rough_brush, eroded_rim_255} (plan 5.2; equal budget)', '',
           '| cell | loss | target | provenance | F1@50 | clDice | AUC all | FBR | gap rec | distractor FP % |',
           '|---|---|---|---|---|---|---|---|---|---|']
    for a, c in fx['cells'].items():
        out.append(f'| `{a}` | {c["loss_id"]} | {c["target"]} | {c["provenance"]} | {_f(c["centerline_f1_50nm"])} | '
                   f'{_f(c["cldice"])} | {_f(c["window_roc_auc_all"])} | {_f(c["false_bridge_rate"])} | '
                   f'{_f(c["gap_recall"])} | {_f(c["distractor_fp_pct"], 1)} |')
    out += ['', f'- {s["protocol"]["supervised_factorial"]["rule"]}. {s["protocol"]["supervised_factorial"]["role"]}. '
                f'{fx["note"]}.', '']
    return out


def _pseudo_bg_lines(ps: dict) -> list[str]:
    m = ps.get('bg_confirmation_manifest')
    if not m:
        return []
    f = m['file']
    return [f'- Pseudo-bg provenance: `{f["path"]}` (SHA-256 `{f["sha256"]}`, git-ignored) + '
            f'`pseudo_labels.bg_confirmation_manifest` in `summary_m2.json`: {f["n_entries"]} (fold, frame) entries, '
            f'{f["n_entries_bg0_px_gt_0"]} with bg0 > 0, each with lumen / bg0 `mask_sha256`, audit criteria, '
            'minimum bg0-to-pseudo-fg distance (>= 450 nm) and saved 0/255 mask PNGs re-hashed by '
            '`semisup.validate_pseudo_bg_provenance`.']


def render_notes(s: dict) -> str:
    H = ('centerline_f1_50nm', 'centerline_f1_25nm', 'cldice', 'ms_dice_10nm', 'assd_nm', 'window_roc_auc_all',
         'window_roc_auc_nonblank', 'shifted_null_fp_pct', 'confirmed_bg_fp_rate', 'false_bridge_rate', 'gap_recall')
    short = ('F1@50', 'F1@25', 'clDice', 'msDice10', 'ASSD nm', 'AUC all', 'AUC nonblank', 'null FP %', 'bg FP',
             'FBR', 'gap rec')
    dist = s['controls']['distractor_fp']['methods']

    def table(recs: dict) -> list[str]:
        lines = ['| method | ' + ' | '.join(short) + ' | distractor FP % | n gaps eval |',
                 '|---|' + '---|' * (len(H) + 2)]
        for m, r in recs.items():
            if 'headline' not in r:
                continue
            h = r['headline']
            d = dist.get(m, {}).get('distractor_fp_pct')
            lines.append(f'| `{m}` | ' + ' | '.join(_f(h.get(k), 2 if k in ('assd_nm', 'shifted_null_fp_pct') else 3)
                                                 for k in H) + f' | {_f(d, 1)} | '
                         f'{_f(r.get("cohort_tem8", {}).get("n_gaps_evaluable"), 1)} / '
                         f'{_f(r.get("cohort_tem8", {}).get("n_gaps_inserted"), 0)} |')
        return lines

    k = s['b3_kill_switch']
    rb = s['b4_rollback']
    ps = s['pseudo_labels']
    g = s['gpu']
    nu = s['l2_prior']['nuisance_audit']
    sel = s['selection']
    out = [
        '# Challenge 1.11 RD-M2: L2 VFM compartment prior + one-cycle semi-supervised student (SPEC-1.11-RD-04)', '',
        f'Split: **dev only** ({s["split_label"]}). Authorization `DEC-41`. Plan: `{s["plan"]}`.', '',
        '## What was run (R-2, B-7)', '',
        f'- Command: `{s["command"]}`',
        f'- `git_base_commit`: `{s["git_base_commit"]}` (RD-M2 files uncommitted at run time).',
        f'- Split `{s["split"]["path"]}` SHA-256 `{s["split"]["sha256"]}` verified before training (B-2).',
        f'- Frames read (observed read ledger): {len(s["frames_read"])} = 9 reviewed TEM + '
        f'{len(s["unlabelled_pool_frames_read"])} `rd_m2_unlabelled_pool` frames; image payload SHA-256 verified '
        f'before decode: {len(s["frames_payload_sha256_verified"])}/{len(s["frames_read"])}; reserved read: '
        f'{s["reserved_frames_read"] or "none"}; fold-locked (19/20/37) read: {s["fold_locked_frames_read"] or "none"}; '
        f'SBF-SEM read: {s["sbfsem_frames_read"] or "none"}.',
        f'- GPU: {g["gpu_hours_rd_m2"]} GPU-h on {g["device"]} (cap {g["cap_rd_m2_gpu_hours"]}); cumulative '
        f'{g["cumulative_gpu_hours"]} GPU-h (cap {g["cap_total_gpu_hours"]}); parts (s): {g["parts_s"]}. Wall '
        f'time {s["wall_time_s"]} s.',
        '- Author: `claude-opus-5-5` (R-4). ' + _review_status(s),
        *_r1_lines(s),
        f'- RD-M1 reuse: {", ".join(s["rd_m1_reference"]["reused_verbatim"])} copied from `{s["rd_m1_reference"]["path"]}` '
        f'(SHA-256 `{s["rd_m1_reference"]["sha256"]}`); gap-insertion plans identical to RD-M1; A1 checkpoint '
        f're-inference parity {s["rd_m1_reference"]["a1_checkpoint_parity"]}.', '',
        '## Supervised and VFM arms (macro mean over 8 TEM frames; overlap = vs rough brush)', '',
        *table(s['supervised_and_vfm_arms']), '',
        *_factorial_lines(s),
        '## Semi-supervised arm', '', *table(s['semisup_arms']), '',
        '## Autonomous B-5 baselines (RD-M1, verbatim; distractor FP measured in RD-M2)', '',
        *table(s['autonomous_b5_baselines']), '',
        f'- Equal budget per (fold, seed, arm): {s["protocol"]["equal_budget"]}; AdamW + cosine, bf16 AMP, '
        '65/20/15 sampling, full D4; `BioLoss("L1")` as `A1_eroded_L1`.', '',
        '## L2 prior (B3) and its kill switch (R-5)', '',
        f'- Backbone `{s["l2_prior"]["provenance"]["model_id"]}` @ `{s["l2_prior"]["provenance"]["revision"]}` '
        f'({s["l2_prior"]["provenance"]["licence"]}, offline). Optional: '
        + '; '.join(f'`{a}` {b}' for a, b in s['l2_prior']['provenance']['optional_backbones'].items()) + '.',
        '- Fit frames per fold (training-fold reviewed frames only): '
        + '; '.join(f'{f}: {", ".join(v)}' for f, v in s['l2_prior']['l2_fit_frames'].items()) + '.',
        f'- Nuisance audit: max |r| = {_f(nu["max_abs_r"])} (`{nu["max_abs_r_term"]}`), flag {nu["flag"]} '
        f'(threshold {nu["r_max"]}; {nu["n_terms_not_evaluable"]} terms not evaluable). Chance reference (diagnostic '
        f'only, flag unchanged): the per-frame rule fires on {_f(nu["per_frame_chance_reference"]["rate"])} of '
        f'{nu["per_frame_chance_reference"]["n_perm"]} covariate permutations '
        f'({nu["per_frame_chance_reference"].get("n_frames")} frames x {nu["per_frame_chance_reference"].get("n_terms")} '
        'terms), so this kill switch has low specificity at n = 8.',
        f'- **B3 kill switch: killed = {k["killed"]}**; macro F1@50 gain vs A1 {_f(k["macro_f1_gain_vs_A1"], 4)} '
        + (f'(unrounded {k["macro_f1_gain_vs_A1_unrounded"]:.6f}, compared unrounded; ' if
           k.get('macro_f1_gain_vs_A1_unrounded') is not None else '(') +
        f'need >= 0.02), frame wins {k["frame_wins_vs_A1"]}/8 (need >= 6), distractor FP % {k["distractor_fp_pct"]}, '
        f'FBR {k["false_bridge_rate"]}; failed: {", ".join(k["failed"]) or "none"}.', '',
        '## Pseudo-labels and the B4 rollback (R-5)', '',
        f'- Teacher: `{ps["teacher"]}` ({ps["teacher_ensemble"]}); admission mean p >= {ps["rules"]["p_min"]} and SD <= '
        f'{ps["rules"]["sd_max"]}; collar {ps["rules"]["collar_nm"]} nm; bg=0: {ps["rules"]["bg0"]}.',
        f'- Pool frames used ({len(ps["pseudo_frames_used"])}): {", ".join(ps["pseudo_frames_used"])}.',
        f'- Saturation: {ps["saturation"]["note"]}; bg=0 saturated on {ps["saturation"]["n_bg0_saturated"]} '
        f'frame-folds.',
        '- Pseudo-fg fraction by tier: ' + '; '.join(f'{t} nm/px {_f(v["pseudo_fg_frac"], 4)}'
                                                     for t, v in ps['per_tier'].items()) + '.',
        '- Pseudo-fg by overlap cluster: ' + '; '.join(f'{c} mean frac {_f(v["pseudo_fg_frac_mean"], 4)} '
                                                       f'({v["n_frame_folds"]} frame-folds)'
                                                       for c, v in ps['per_overlap_cluster'].items()) + '.',
        f'- Concentration (pooled over fold teachers): max tier share {_f(ps["concentration"]["pooled_over_folds"]["max_tier_share"])} '
        f'(`{ps["concentration"]["pooled_over_folds"]["max_tier"]}`), max cluster share '
        f'{_f(ps["concentration"]["pooled_over_folds"]["max_cluster_share"])}; concentrated (pooled or any fold): '
        f'{ps["concentration"]["concentrated"]}.',
        *_pseudo_bg_lines(ps),
        f'- **B4 rollback (dev CV only, max 1 cycle): rolled back = {rb["rolled_back"]}**. '
        + ('Reasons: ' + '; '.join(rb['reasons']) + '.' if rb['reasons'] else 'No rollback criterion fired.'),
        f'  Teacher {rb["teacher"]}; student {rb["student"]}.', '',
        '## Descriptive dev promotion gates (F1@50, per-frame mean over seeds)', '']
    for name, gt in s['promotion_gates'].items():
        out.append(f'- `{name}` ({gt["label"]}): {gt["frame_wins"]}/{gt["n_frames"]} wins, mean Δ '
                   f'{_f(gt["mean_delta"], 4)}, CI {gt["bootstrap_ci95"]}, passes {gt["passes"]}.')
    out += ['', '## Selection (failed neural arms never promoted)', '',
            f'- RD-M2 neural candidate carried forward: `{sel["selected_m2_neural_candidate"]}`; MVP fallback applied: '
            f'{sel["mvp_fallback"]["applied"]} — {sel["mvp_fallback"]["note"]}.',
            f'- **`best_autonomous_detector` = `{sel["best_autonomous_detector"]}`** ({sel["best_autonomous_detector_rule"]}). '
            f'{sel["best_autonomous_detector_note"]}', '',
            '## Controls', '', '### Distractor false positives (prob >= 0.5 within +-25 nm of the site)', '',
            f'Collagen: {DISTRACTOR["collagen_rule"]}. Membrane: {DISTRACTOR["membrane_rule"]}.', '',
            '| method | collagen FP % | membrane FP % | combined FP % | n sites (collagen / membrane) |',
            '|---|---|---|---|---|']
    for m, d in dist.items():
        out.append(f'| `{m}` | {_f(d["collagen_fp_pct"], 1)} | {_f(d["membrane_fp_pct"], 1)} | '
                   f'{_f(d["distractor_fp_pct"], 1)} | {d["n_sites"]["collagen"]} / {d["n_sites"]["membrane"]} |')
    out += ['', '### Gap insertion (shared RD-M1 plans; FBR <= 0.10 required)', '',
            '| method | FBR | gap recall | evaluable / inserted (per replicate) | passes |', '|---|---|---|---|---|']
    for m, r in s['controls']['gap_insertion'].items():
        out.append(f'| `{m}` | {_f(r["false_bridge_rate"])} | {_f(r["gap_recall"])} | '
                   f'{_f(r["n_gaps_evaluable_per_replicate"], 1)} / {_f(r["n_gaps_inserted_per_replicate"], 0)} | '
                   f'{r["passes_fbr_le_0.10"]} |')
    j = s['controls']['jitter_invariance']
    out += ['', '### Gain / gamma jitter (OOF folds; mean over frames and seeds)', '', f'{j["rule"]}.', '',
            '| arm | transform | prob shift (SD) | logit shift (SD) | mean abs Δp | mask flip % | ΔF1@50 | ΔAUC all |',
            '|---|---|---|---|---|---|---|---|']
    for arm, cells in j['arms'].items():
        for t, c in cells.items():
            out.append(f'| `{arm}` | {t} | {_f(c["prob_shift_sd"])} | {_f(c["logit_shift_sd"])} | '
                       f'{_f(c["mean_abs_prob_shift"], 4)} | {_f(c["mask_flip_pct"], 2)} | {_f(c["f1_delta"], 4)} | '
                       f'{_f(c["auc_delta"], 4)} |')
    p = s['prompted_diagnostics']
    out += ['', '## Prompted diagnostics (separate table; frozen v2r2 via RD-M1, not re-run; never head-to-head)', '',
            f'Source `{p["source"]}`; methods: {", ".join(f"`{m}`" for m in p["methods"])}.', '',
            *(NEGATIVE_CONTROL_LINES if s.get('r1_completion') and not s.get('smoke') else []),
            '## Not run / not verified (R-2)', '',
            ('- Round 2 blind review not yet run (RT-12).' if s.get('r1_completion') else
             '- No blind review yet (RT-12 round 1 pending).'),
            '- No reserved prospective, fold-locked or SBF-SEM frame was read; RD-M3..RD-M5 not started; H1-2b not run.',
            '- `H-optimus-0` and `EM-DINO` not run (SKIPPED_OPTIONAL); no VFM fine-tuning.',
            '- No human confirmation of bg=0 masks or of distractor sites; no thickness claim (DEC-39).', '',
            '## Caveats (R-5, B-8)', ''] + [f'- {c}' for c in s['caveats']] + [
            '', 'Full per-frame, per-seed, per-insertion and per-pseudo-frame records: `summary_m2.json`. Local-only '
            f'artefacts: `{s["artifacts_local_only"]["oof"]}`, `{s["artifacts_local_only"]["checkpoints"]}`.', '']
    return '\n'.join(out)


if __name__ == '__main__':
    raise SystemExit(main())
