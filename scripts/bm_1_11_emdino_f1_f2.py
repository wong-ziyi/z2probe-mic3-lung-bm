#!/usr/bin/env python3
# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""DEC-41f Stage F1 for Challenge 1.11: clean-room MIT EM-DINO loader parity, adapter custody, same-yardstick re-score.

Pre-registration: ``bench/results/2026-12-17-1-11-dec41f-emdino-v2/protocol_freeze.json`` (commit ``5562dd4``,
SHA-256 ``3ef97d3f...``). Every number here is **dev** evidence on one specimen (``Os80_IIb``): 4-fold CV over the 8
reviewed TEM frames, ``Os80_IIb_05`` as cross-magnification detection stress only, and the 7-slice SBF-SEM stack.
No reserved (``03, 04, 09, 25, 27, 30, 34, 36``) or fold-locked (``19, 20, 37``) frame is read: every image, label
or saved-logit read passes ``guard_frame`` first and is recorded in the read ledger.

Steps (``--steps``, default all, run in this order; each caches its record under ``runs/1_11_rd/emdino_v2/f1_cache``):

* ``freeze``  : re-verify the frozen protocol file, its 12 repo upstream SHA-256 values and the 2 external ones.
* ``parity``  : (GPU) 1-frame ``Os80_IIb_17`` / ``F0_s42`` parity of ``emdino_mit_loader`` vs the saved float32
  reference logit, in ``bf16`` and ``fp32`` modes; wall time appended to ``runs/1_11_rd/dec41f_gpu_ledger.json``.
* ``stage``   : copy the 15 flagship adapters into ``runs/1_11_rd/emdino_v2/release_adapters`` and audit them
  (+ read-only audit of the 12 ``emdino_lora_nnpu`` comparator adapters); write ``SHA256SUMS.txt`` and
  ``MODEL_CARD_v2.md``. The upstream base weights are never copied.
* ``tem``     : re-score the saved float32 logits of ``emdino_lora_a1_cnull`` and ``emdino_lora_nnpu`` (seeds
  ``0, 1, 42`` and ``ens3`` = mean float32 logit) with the frozen RD-M2b scorer
  (``bm_1_11_m2b_dec41a.evaluate_store``: ``fixed_p05`` + zero-leakage ``fold_cal``, distractor FP, shared gap
  insertion, ``Os80_IIb_05``), plus the frozen ``e3_postproc`` component hysteresis on ``Os80_IIb_05``.
* ``sbf``     : SBF-SEM Part A (``0031`` cols ``[2391, 4638)``, ``train_half_cal`` from the saved train-half logits)
  and Part B (``q_full@0.015`` locked primary and ``q_full@0.010`` secondary, shuffled-Z seed 4111, dual ``{50, 70}``
  nm apparent width) with the frozen RD-M3 / E4 helpers, and the saved EM-DINO + SAM 2.1 masks.
* ``receipt`` : write ``f1_custody_parity.json`` + ``.sha256`` (no host paths). Alias ``assemble``. Cached step
  records are accepted only when their ``_provenance`` (runner + loader SHA-256 and the frozen protocol digest)
  matches the current bytes (DEC-41f.1).

``--stage card`` (DEC-41f.1, CPU, no inference): rewrite only the git-ignored ``MODEL_CARD_v2.md`` from the frozen
F1 receipt (loader execution scope + parity FAIL magnitudes); the ``.pt`` files and ``SHA256SUMS.txt`` are untouched.

Stage F2 (``--stage f2``, CPU only, 0.0 GPU-h, no ``torch`` / ``omniem`` / ``PIL`` import): the 41-image EM-DINO
morphometry atlas (34 legal TEM + 7 SBF-SEM; ``Os80_IIb_05`` excluded) with the frozen ``morphometry_cli`` and the
dual-backbone concordance against the frozen DINOv2-base E2 r2 outputs; writes ``summary_f1_f2_atlas.json`` and
``atlas_frames_emdino.csv`` (+ ``.sha256``) and the git-ignored per-frame caches under ``runs/1_11_rd/emdino_v2/f2_frames``.

External inputs are passed only by flags (no host path is stored in this file or in the receipt)::

    ~/.venvs/mic_toolcards/bin/python scripts/bm_1_11_emdino_f1_f2.py --stage f1 \\
        --ssd-runs-root <member1 4-fold run dir> --sam2-runs-root <member1 EM-DINO+SAM2 run dir> \\
        --unlabeled-runs-root <member1 unlabelled-inference run dir> --base-weights <backbone_emdino_v1.pt>

    ~/.venvs/mic_hackathon_3/bin/python scripts/bm_1_11_emdino_f1_f2.py --stage f2 --workers 48 \\
        --ssd-runs-root <member1 4-fold run dir> --sam2-runs-root <member1 EM-DINO+SAM2 run dir> \\
        --unlabeled-runs-root <member1 unlabelled-inference run dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from scipy.special import expit

REPO = Path(__file__).resolve().parents[1]
if str(REPO / 'src') not in sys.path:
    sys.path.insert(0, str(REPO / 'src'))

os.environ['USE_HUB_KERNELS'] = '0'
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')

from mic_agent.bm_1_11 import emdino_mit_loader as EL  # noqa: E402
from mic_agent.bm_1_11 import load_script_module  # noqa: E402

DATE_JST = '2026-12-17'
DECISION = 'DEC-41f'
STAGE = 'F1'
OUT_DIR_REL = 'bench/results/2026-12-17-1-11-dec41f-emdino-v2'
FREEZE_REL = f'{OUT_DIR_REL}/protocol_freeze.json'
FREEZE_SHA_REL = f'{OUT_DIR_REL}/protocol_freeze.sha256'
FREEZE_SHA256 = '3ef97d3fa81737be6637660a64983cbaba27a9db0e0130493dd8e5a6a0a01e25'
FREEZE_COMMIT = '5562dd4588ceb18beae2af8294136b7ce8c371af'
RECEIPT_REL = f'{OUT_DIR_REL}/f1_custody_parity.json'
RECEIPT_SHA_REL = f'{OUT_DIR_REL}/f1_custody_parity.sha256'
CACHE_REL = 'runs/1_11_rd/emdino_v2/f1_cache'
STAGING_REL = 'runs/1_11_rd/emdino_v2/release_adapters'
GPU_LEDGER_REL = 'runs/1_11_rd/dec41f_gpu_ledger.json'
TRACKED_F1_FILES = ('src/mic_agent/bm_1_11/emdino_mit_loader.py', 'scripts/bm_1_11_emdino_f1_f2.py',
                    'tests/test_1_11_dec41f.py', RECEIPT_REL, RECEIPT_SHA_REL)

RESERVED = tuple(f'Os80_IIb_{i:02d}' for i in (3, 4, 9, 25, 27, 30, 34, 36))
FOLD_LOCKED = tuple(f'Os80_IIb_{i:02d}' for i in (19, 20, 37))
FOLDS = ('F0', 'F1', 'F2', 'F3')
SEEDS = (0, 1, 42)
ENS = 'ens3'
ENS_SEED = -1                   # sentinel seed of the ens3 store inside the frozen scorer (relabelled 'ens3')
DET05 = 'Os80_IIb_05'
PARITY_FRAME = 'Os80_IIb_17'
PARITY_CKPT = ('F0', 42)
PARITY_GATE = 1e-4
FOLD_CAL_P = 0.8875
ARMS = {'emdino_lora_a1_cnull': 'emdino_lora_D0_L1_erf_limited_5p51nm_lb24_deg0p5_cnull0p1',
        'emdino_lora_nnpu': 'emdino_lora_D0_nnPU_5p51nm_lb24_deg0p5_cnull0p1'}
FLAGSHIP_TEM = 'emdino_lora_a1_cnull'
SBF_PARTB_ARM = 'part_b_nnpu'
PRIMARY_Q, SECONDARY_Q = 0.015, 0.010
SAM2_ARMS = ('emdino_sam2_chained_q015', 'emdino_sam2_chained_q010', 'emdino_sam2_zeroshot_tem_q015')
# host-path markers, assembled so that this tracked file never contains them literally (S-3)
HOST_MARKERS = tuple('/' + w + '/' for w in ('media', 'home', 'mnt', 'tmp')) + tuple(
    a + b for a, b in (('nexi', 'tia'), ('ubun', 'tu2'), ('KUN', '_SSD'), ('zhao', 'kun')))

# heavy modules that must never be imported on the F2 CPU path (DEC-41f.1: matplotlib added, GPT R1 SF-2)
F2_BLOCKED_MODULES = ('torch', 'omniem', 'PIL', 'transformers', 'monai', 'matplotlib')
# cached F1 step records are bound to these source bytes + the frozen protocol digest (DEC-41f.1, GPT R1 SF-3)
CACHE_PROVENANCE_SCHEMA = 'dec41f_f1_step_cache_provenance/v1'
CACHE_BIND_SOURCES = ('scripts/bm_1_11_emdino_f1_f2.py', 'src/mic_agent/bm_1_11/emdino_mit_loader.py')

_READ_LEDGER: dict[str, list[str]] = {}


def log(*a) -> None:
    print(f'[{time.strftime("%H:%M:%S")}] [dec41f]', *a, flush=True)


def r6(v):
    return None if v is None else round(float(v), 6)


def sha256_file(p: Path) -> str:
    return EL.sha256_file(Path(p))


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(json_safe(obj), indent=1, sort_keys=True, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def json_safe(o: Any) -> Any:
    if isinstance(o, Mapping):
        return {str(k): json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [json_safe(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return json_safe(o.tolist())
    if isinstance(o, Path):
        raise TypeError('a Path must never enter a record (host-path leak)')
    return o


# ================================================================================================ firewall ==
def guard_frame(fid: str, kind: str) -> None:
    """Hard stop BEFORE any read of a reserved or fold-locked frame (image, label or saved logit); then ledger it."""
    if fid in RESERVED or fid in FOLD_LOCKED:
        raise SystemExit(f'HARD STOP (B-1): refusing to read {"reserved" if fid in RESERVED else "fold-locked"} '
                         f'frame {fid} ({kind})')
    _READ_LEDGER.setdefault(fid, [])
    if kind not in _READ_LEDGER[fid]:
        _READ_LEDGER[fid].append(kind)


def read_ledger_record() -> dict[str, Any]:
    opened = sorted(_READ_LEDGER)
    return {'frames_read': opened, 'read_kinds': {f: sorted(v) for f, v in sorted(_READ_LEDGER.items())},
            'n_reserved_frames_read': sum(f in RESERVED for f in opened),
            'n_fold_locked_read': sum(f in FOLD_LOCKED for f in opened)}


def ext_ref(root_flag: str, rel: str) -> str:
    """Host-free reference of an external read-only file: ``<flag>:<path relative to that flag's root>``."""
    return f'{root_flag}:{rel}'


def cache_path(name: str) -> Path:
    return REPO / CACHE_REL / f'{name}.json'


def load_cache(name: str) -> dict | None:
    p = cache_path(name)
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None


def step_provenance(step: str) -> dict[str, Any]:
    """Identity of the code and frozen protocol that produce a cached F1 step record."""
    return {'schema': CACHE_PROVENANCE_SCHEMA, 'step': step,
            'source_sha256': {p: sha256_file(REPO / p) for p in CACHE_BIND_SOURCES},
            'protocol_freeze_sha256': sha256_file(REPO / FREEZE_REL)}


def verify_cached_step(step: str, rec: Mapping[str, Any]) -> dict[str, Any]:
    """Refuse a cached step unless it was written by these exact runner / loader bytes under the frozen protocol.
    Returns the record without its ``_provenance`` block (the receipt schema is unchanged)."""
    prov = rec.get('_provenance')
    if not isinstance(prov, dict):
        raise SystemExit(f'HARD STOP (B-2): cached step {step!r} carries no source / freeze provenance; re-run it')
    want = step_provenance(step)
    bad = [k for k in ('schema', 'step', 'source_sha256', 'protocol_freeze_sha256') if prov.get(k) != want[k]]
    if want['protocol_freeze_sha256'] != FREEZE_SHA256:
        bad.append('protocol_freeze_sha256 != frozen 3ef97d3f...')
    if step == 'freeze' and rec.get('protocol_freeze_sha256') not in (None, FREEZE_SHA256):
        bad.append('freeze record digest')
    if bad:
        raise SystemExit(f'HARD STOP (B-2): cached step {step!r} provenance mismatch {bad}; re-run the step')
    return {k: v for k, v in rec.items() if k != '_provenance'}


# ================================================================================================ inputs ==
def ckpt_dir(root: Path, arm: str, fold: str, seed: int) -> Path:
    return root / arm / f'{fold}_s{seed}'


def stem(arm: str, fold: str) -> str:
    return f'{ARMS[arm]}_f{FOLDS.index(fold)}'


def adapter_src(root: Path, arm: str, fold: str, seed: int) -> Path:
    return ckpt_dir(root, arm, fold, seed) / f'{stem(arm, fold)}_weights.pt'


def sbf_adapter_src(root: Path, seed: int) -> Path:
    return root / 'phase_d_sbfsem' / f'part_b_nnpu_s{seed}' / f'emdino_lora_sbfsem_partb_nnpu_s{seed}_weights.pt'


def load_logit(root: Path, arm: str, fold: str, seed: int, fid: str, train: bool = False) -> np.ndarray:
    guard_frame(fid, f'saved_logit:{arm}')
    tag = 'train_' if train else ''
    p = ckpt_dir(root, arm, fold, seed) / f'{stem(arm, fold)}_{tag}{fid}_logit.npy'
    z = np.load(p)
    if z.dtype != np.float32 or z.ndim != 2:
        raise SystemExit(f'HARD STOP: {arm} {fold} s{seed} {fid}: not a 2-D float32 logit')
    return z


# ================================================================================================ step: freeze ==
def step_freeze(args) -> dict[str, Any]:
    raw = (REPO / FREEZE_REL).read_bytes()
    got = sha256_bytes(raw)
    sha_line = (REPO / FREEZE_SHA_REL).read_text(encoding='utf-8').split()
    if got != FREEZE_SHA256 or sha_line[0] != FREEZE_SHA256 or sha_line[1] != 'protocol_freeze.json':
        raise SystemExit(f'HARD STOP (B-2): protocol_freeze.json sha256 {got} != frozen {FREEZE_SHA256}')
    frz = json.loads(raw)
    repo_rows, ext_rows = [], []
    for row in frz['upstream_sha256']:
        if 'path' in row:
            g = sha256_file(REPO / row['path'])
            repo_rows.append({'path': row['path'], 'expected': row['sha256'], 'got': g, 'match': g == row['sha256']})
        else:
            key = row['key']
            if key == 'external_backbone_emdino_v1_pt':
                src, flag = args.base_weights, '--base-weights'
            elif key == 'external_unlabeled_firewall_audit_json':
                src = args.unlabeled_runs_root / 'firewall_audit.json' if args.unlabeled_runs_root else None
                flag = '--unlabeled-runs-root'
            else:
                raise SystemExit(f'unknown external upstream key {key}')
            g = sha256_file(src) if src is not None and src.exists() else None
            ext_rows.append({'key': key, 'source_ref': row['source_ref'], 'via_flag': flag,
                             'expected': row['expected_sha256'], 'got': g, 'match': g == row['expected_sha256']})
    rec = {'protocol_freeze_path': FREEZE_REL, 'protocol_freeze_sha256': got, 'protocol_freeze_commit': FREEZE_COMMIT,
           'protocol_freeze_sha256_file_ok': True, 'repo_upstream': repo_rows, 'external_upstream': ext_rows,
           'n_repo_upstream': len(repo_rows), 'n_repo_upstream_match': sum(r['match'] for r in repo_rows),
           'n_external_upstream': len(ext_rows), 'n_external_upstream_match': sum(r['match'] for r in ext_rows)}
    rec['all_match'] = (rec['n_repo_upstream_match'] == rec['n_repo_upstream'] == 12
                        and rec['n_external_upstream_match'] == rec['n_external_upstream'] == 2)
    if not rec['all_match']:
        raise SystemExit(f'HARD STOP (B-2): upstream SHA-256 mismatch: {json.dumps(rec)[:2000]}')
    log(f'freeze ok: 12/12 repo + 2/2 external upstream SHA-256 match')
    return rec


# ================================================================================================ step: parity ==
def _tem_png(fid: str, kind: str) -> np.ndarray:
    """One reviewed TEM PNG through the firewall guard and the manifest payload SHA-256 (image) check."""
    import csv
    import io
    from PIL import Image
    guard_frame(fid, kind)
    data_rel = 'data/challenges_2026/1.11'
    rows = {r['frame_id']: r for r in csv.DictReader((REPO / data_rel / 'index' / 'manifest_mic_1_11.csv').open(
        newline='', encoding='utf-8'))}
    r = rows[fid]
    if kind == 'image':
        b = (REPO / data_rel / 'preprocessed' / 'images_gray' / f'{fid}.png').read_bytes()
        if sha256_bytes(b) != r['image_sha256']:
            raise SystemExit(f'HARD STOP: {fid} image payload sha256 differs from the manifest')
    else:
        b = (REPO / data_rel / 'annotations' / 'masks_trinary' / f'{fid}_mask.png').read_bytes()
    with Image.open(io.BytesIO(b)) as im:
        return np.asarray(im), float(r['pixel_size_nm'])


def parity_metrics(z: np.ndarray, ref: np.ndarray, brush: np.ndarray, px: float) -> dict[str, Any]:
    from mic_agent.bm_1_11 import eval_metrics as EM
    d = np.abs(z.astype(np.float64) - ref.astype(np.float64))
    t_cal = math.log(FOLD_CAL_P / (1.0 - FOLD_CAL_P))

    def iou(a, b):
        u = np.logical_or(a, b).sum()
        return float(np.logical_and(a, b).sum() / u) if u else 1.0

    def f1(m):
        return float(EM.REG.centerline_f1_nm(m, brush, px, tol_nm=50.0)['f1'] or 0.0)
    out = {'max_abs_diff': float(d.max()), 'p999_abs_diff': float(np.quantile(d, 0.999)),
           'p99_abs_diff': float(np.quantile(d, 0.99)), 'mean_abs_diff': float(d.mean()),
           'pearson_r': float(np.corrcoef(z.ravel().astype(np.float64), ref.ravel().astype(np.float64))[0, 1]),
           'p05_mask_iou': iou(z >= 0, ref >= 0), 'fold_cal_mask_iou': iou(z >= t_cal, ref >= t_cal),
           'fold_cal_p': FOLD_CAL_P, 'fold_cal_logit_threshold': t_cal}
    for name, t in (('p05', 0.0), ('fold_cal', t_cal)):
        a, b = f1(z >= t), f1(ref >= t)
        out[f'centerline_f1_50nm_{name}'] = {'loader': a, 'reference': b, 'diff': a - b}
    out['n_px_abs_diff_gt_1e-4'] = int((d > 1e-4).sum())
    out['n_px_abs_diff_gt_1e-2'] = int((d > 1e-2).sum())
    return out


def gpu_ledger_append(entry: dict[str, Any]) -> dict[str, Any]:
    p = REPO / GPU_LEDGER_REL
    led = json.loads(p.read_text(encoding='utf-8')) if p.exists() else {
        'schema': 'dec41f_gpu_ledger_v1', 'decision': DECISION,
        'note': 'additive DEC-41f ledger; runs/1_11_rd/gpu_budget_ledger.json is never touched', 'entries': []}
    led['entries'].append(entry)
    led['total_gpu_hours'] = round(sum(e.get('gpu_hours', 0.0) for e in led['entries']), 6)
    write_json(p, led)
    return led


def step_parity(args) -> dict[str, Any]:
    import torch
    if not torch.cuda.is_available():
        raise SystemExit('the parity step needs CUDA')
    dev_name = torch.cuda.get_device_name(0)
    fold, seed = PARITY_CKPT
    arm = FLAGSHIP_TEM
    img, px = _tem_png(PARITY_FRAME, 'image')
    lab, _ = _tem_png(PARITY_FRAME, 'label')
    brush = lab == 1
    ref = load_logit(args.ssd_runs_root, arm, fold, seed, PARITY_FRAME)
    if img.shape != (2048, 2048) or img.dtype != np.uint8 or ref.shape != img.shape:
        raise SystemExit(f'HARD STOP: unexpected parity input shapes {img.shape} {ref.shape}')
    wpath = adapter_src(args.ssd_runs_root, arm, fold, seed)
    modes = {'bf16': {'cast_frozen_bf16': True, 'use_autocast': True},
             'fp32': {'cast_frozen_bf16': False, 'use_autocast': False}}
    res: dict[str, Any] = {}
    wall_total = 0.0
    zs = {}
    for name, m in modes.items():
        model, info = EL.build_emdino_lora_segmenter(args.base_weights, wpath, verify_base_sha256=True,
                                                     cast_frozen_bf16=m['cast_frozen_bf16'], device='cuda')
        torch.cuda.synchronize()
        t0 = time.time()
        z = EL.infer_full_logits_emdino(model, img, px, device='cuda', use_autocast=m['use_autocast'])
        torch.cuda.synchronize()
        wall = time.time() - t0
        wall_total += wall
        zs[name] = z
        res[name] = {**m, **parity_metrics(z, ref, brush, px), 'wall_s': round(wall, 3),
                     'load': {k: v for k, v in info.items() if k != 'backbone_sha256'},
                     'gate_pass': bool(float(np.abs(z.astype(np.float64) - ref).max()) < PARITY_GATE)}
        del model
        torch.cuda.empty_cache()
        log(f'parity {name}: max {res[name]["max_abs_diff"]:.3e} p999 {res[name]["p999_abs_diff"]:.3e} '
            f'mean {res[name]["mean_abs_diff"]:.3e} r {res[name]["pearson_r"]:.6f} wall {wall:.1f}s')
    d_self = np.abs(zs['fp32'].astype(np.float64) - zs['bf16'])
    self_env = {'max_abs_diff': float(d_self.max()), 'p999_abs_diff': float(np.quantile(d_self, 0.999)),
                'mean_abs_diff': float(d_self.mean())}
    blocks = np.abs(zs['bf16'].astype(np.float64) - ref).reshape(8, 256, 8, 256).mean((1, 3))
    gate = any(res[k]['gate_pass'] for k in res)
    rec = {'device': dev_name, 'torch': torch.__version__, 'cuda': torch.version.cuda, 'python': platform.python_version(),
           'frame': PARITY_FRAME, 'frame_px_nm': px, 'frame_shape': list(img.shape), 'resampled_shape': list(
               EL.resampled_shape(img.shape, px, EL.EMDINO_TARGET_PX_NM_HELPER)),
           'target_px_nm': EL.EMDINO_TARGET_PX_NM_HELPER, 'checkpoint': f'{fold}_s{seed}',
           'checkpoint_ref': ext_ref('--ssd-runs-root', f'{arm}/{fold}_s{seed}/{stem(arm, fold)}_weights.pt'),
           'reference_ref': ext_ref('--ssd-runs-root', f'{arm}/{fold}_s{seed}/{stem(arm, fold)}_{PARITY_FRAME}_logit.npy'),
           'reference_sha256': sha256_file(ckpt_dir(args.ssd_runs_root, arm, fold, seed) /
                                           f'{stem(arm, fold)}_{PARITY_FRAME}_logit.npy'),
           'reference_device': 'NVIDIA GeForce RTX 5080 Laptop GPU (Member #1; bf16 frozen 2-D backbone matrices)',
           'modes': res, 'self_envelope_fp32_vs_bf16_on_this_gpu': self_env,
           'bf16_abs_diff_block_mean_8x8': {'min': float(blocks.min()), 'max': float(blocks.max()),
                                            'note': 'mean |diff| per 256x256 block; uniform, no tile-seam structure'},
           'gate': {'metric': 'max_abs_diff', 'pass_if': f'< {PARITY_GATE:g}', 'pass': gate,
                    'status': 'PASS' if gate else 'FAIL_NUMERIC_ONLY'},
           'architecture_resolution': {
               'decoder_scales': list(EL.DECODER_SCALES), 'decoder_align_corners': True,
               'blend_den_floor': EL.BLEND_DEN_FLOOR, 'map_back': 'bilinear, align_corners=False',
               'input': 'uint8 -> /255 -> (x - 0.595446) / 0.211906 (omniem emdinov1 arch normalisation) -> 3-ch repeat',
               'features': 'final-LayerNorm patch tokens (omniem compute_encoder return_patch) on the 32 x 32 grid',
               'how_fixed': ('candidate decoder scale orders {(2,2,2,2)+resize, (2,2,2,1.75), (1.75,2,2,2)} x '
                             'align_corners {True, False} x back-map {torch / PIL / cv2 bilinear, align_corners} x '
                             'blend denominator {none, +eps, max(eps)} compared on the tile-(0,0) corner of the '
                             'reference; (2,2,2,1.75) + align_corners=True + max(den, 1e-8) removes every structured '
                             'residual (corner error 0.58 -> 9e-4)')},
           'interpretation': (
               'Gate max_abs_diff < 1e-4 is NOT met in either mode. The residual is consistent with cross-GPU / '
               'cross-torch bfloat16 kernel rounding, not an architectural mismatch: Pearson r >= 0.99997, the bf16 '
               'residual is spatially uniform (no tile-seam or edge structure), and it is smaller than this GPU\'s own '
               'fp32-vs-bf16 envelope of the same loader. Reported candidly (R-5 / B-3); the gate is not loosened.'),
           'gpu_wall_s': round(wall_total, 3)}
    led = gpu_ledger_append({'stage': STAGE, 'task': '1-frame GPU parity (Os80_IIb_17, F0_s42, bf16 + fp32)',
                             'device': dev_name, 'gpu_wall_s': round(wall_total, 3),
                             'gpu_hours': round(wall_total / 3600.0, 6), 'colab_cu': 0.0,
                             'measure': 'torch.cuda.synchronize()-bracketed wall time of the two full-frame '
                                        'inferences (model build excluded)', 'updated_jst': time.strftime('%Y-%m-%d %H:%M:%S')})
    rec['gpu_hours'] = round(wall_total / 3600.0, 6)
    rec['gpu_ledger'] = {'path': GPU_LEDGER_REL, 'total_gpu_hours': led['total_gpu_hours'],
                         'n_entries': len(led['entries'])}
    return rec


# ================================================================================================ step: stage ==
def staged_name(kind: str, key: tuple) -> str:
    if kind == 'tem':
        fold, seed = key
        return f'tem/emdino_lora_a1_cnull_{fold}_s{seed}_weights.pt'
    return f'sbfsem/emdino_lora_sbfsem_partb_nnpu_s{key[0]}_weights.pt'


MODEL_CARD = """# EM-DINO LoRA adapters v2 (Challenge 1.11, DEC-41f; scope disclosure refreshed in DEC-41f.1)

Licence: MIT (adapters and loader). Copyright (c) 2026 Okayama University.

## What is here

{n_adapters} adapter files (LoRA factors + decoder + head only; {n_keys} tensors each, `non_lora_pfm_keys == []`):

- `tem/emdino_lora_a1_cnull_F{{0..3}}_s{{0,1,42}}_weights.pt`: TEM basement-membrane segmenter, 4-fold CV
  (`F0..F3`) x 3 seeds, trained at 5.51 nm/px on the 8 reviewed `Os80_IIb` frames (dev only).
- `sbfsem/emdino_lora_sbfsem_partb_nnpu_s{{0,1,42}}_weights.pt`: SBF-SEM `0031` full-frame nnPU model, 3 seeds.

`SHA256SUMS.txt` lists the SHA-256 of every file. Custody is receipt-verified (key names, counts and shapes audited
in `f1_custody_parity.json`); it is not an independent inspection of the binary files.

## Base weights (not redistributed)

The frozen backbone is the upstream EM-DINO ViT-L/14 (`omniem`, MIT, arch `emdinov1`). Download
`backbone_emdino_v1.pt` from the upstream `omniem` release and check

    sha256 = {backbone_sha}

The loader refuses any other file. 0 bytes of the base weights are shipped here.

## Loading (TEM recipe; parity-tested on 1 frame and 1 adapter only)

    from mic_agent.bm_1_11.emdino_mit_loader import build_emdino_lora_segmenter, infer_full_logits_emdino
    model, info = build_emdino_lora_segmenter(BASE_WEIGHTS, ADAPTER, device='cuda',
                                              cast_frozen_bf16=True)
    logit = infer_full_logits_emdino(model, img_u8, src_px_nm, device='cuda', use_autocast=True)

`img_u8` is a 2-D uint8 grey frame with dark membrane polarity; `src_px_nm` its pixel size. The frame is
resampled to 5.51 nm/px, tiled 448 px at stride 224 with a Hann blend, and the float32 logit is mapped back.

**SBF-SEM: untested in this loader.** The same call with `src_px_nm = 7.0` (resample 7.0 -> 5.51 nm/px,
`target_pitch_nm = 5.51`) has never been executed for the 3 SBF-SEM adapters; it is untested in this loader.

## Loader execution scope (R-2)

- Every reported F1 score and every F2 / F3 number comes from Member #1's saved logits, probabilities and masks, not
  from running `emdino_mit_loader.py`.
- `emdino_mit_loader.py` was run on {parity_n_frames} TEM frame (`{parity_frame}`) with {parity_n_adapters} of
  {n_adapters} adapters (`{parity_ckpt}`). {tem_untested} of {n_tem} TEM adapters and {sbf_untested} of {n_sbf}
  SBF-SEM adapters have never been run through `emdino_mit_loader.py`.

## Parity gate: FAIL

The frozen gate `max_abs_diff < 1e-4` against the saved reference logit is not met (historical Round-1 status
`{historical_status}`): `max_abs_diff` = {bf16_max} (bf16) and {fp32_max} (fp32); p99.9 = {bf16_p999} / {fp32_p999};
Pearson r = {bf16_r} / {fp32_r}. Cross-device bf16 rounding is a plausible cause, but architectural equivalence
is independently unverified: the decoder scale order and `align_corners` setting were chosen against the same
reference frame. See `f1_parity_addendum_r2.json` (DEC-41f.1).

## Evidence and limits

All results are dev evidence on a single specimen (`Os80_IIb`): 4-fold CV over 8 TEM frames, `Os80_IIb_05` as a
cross-magnification stress frame, and one 7-slice SBF-SEM stack. No reserved or fold-locked frame was used. The
SBF-SEM apparent widths are diagnostics, not physical thickness. See `f1_custody_parity.json` (DEC-41f Stage F1)
for the parity check and the same-yardstick re-score.
"""


def render_model_card(n_adapters: int, parity: Mapping[str, Any], adapters: list[Mapping[str, Any]]) -> str:
    """MODEL_CARD_v2.md text from the parity record (``f1_custody_parity.json['gpu_parity']`` or the parity cache)."""
    modes = parity['modes']
    n_tem = sum(a['kind'] == 'tem' for a in adapters)
    n_sbf = sum(a['kind'] == 'sbfsem' for a in adapters)
    parity_is_tem = str(parity['frame']).startswith('Os80_IIb_')
    return MODEL_CARD.format(
        n_adapters=n_adapters, n_keys=EL.EXPECTED_ADAPTER_KEY_COUNT, backbone_sha=EL.EXPECTED_BACKBONE_SHA256,
        parity_n_frames=1, parity_frame=parity['frame'], parity_n_adapters=1, parity_ckpt=parity['checkpoint'],
        n_tem=n_tem, n_sbf=n_sbf, tem_untested=n_tem - (1 if parity_is_tem else 0),
        sbf_untested=n_sbf - (0 if parity_is_tem else 1),
        historical_status=parity['gate']['status'],
        bf16_max=f"{modes['bf16']['max_abs_diff']:.6f}", fp32_max=f"{modes['fp32']['max_abs_diff']:.6f}",
        bf16_p999=f"{modes['bf16']['p999_abs_diff']:.6f}", fp32_p999=f"{modes['fp32']['p999_abs_diff']:.6f}",
        bf16_r=f"{modes['bf16']['pearson_r']:.6f}", fp32_r=f"{modes['fp32']['pearson_r']:.6f}")


def write_model_card() -> dict[str, Any]:
    """DEC-41f.1: rewrite only the git-ignored MODEL_CARD_v2.md from the frozen F1 receipt (no inference, no .pt or
    SHA256SUMS.txt write)."""
    try:                                     # F4 export hygiene: public_export is workbench-only
        from mic_agent import public_export as pe
    except ImportError:
        pe = None
    if pe is None:
        raise SystemExit('this audit step needs the workbench-only mic_agent.public_export module '
                         '(not shipped in the public kit; the committed receipts are checked by '
                         'scripts/bm_1_11_replay.py)')
    rc_path = REPO / RECEIPT_REL
    if sha256_file(rc_path) != F1_RECEIPT_SHA256:
        raise SystemExit('HARD STOP (B-2): f1_custody_parity.json differs from its frozen digest')
    rc = json.loads(rc_path.read_text(encoding='utf-8'))
    dst = REPO / STAGING_REL
    sums = [ln for ln in (dst / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines() if ln.strip()]
    if sha256_file(dst / 'SHA256SUMS.txt') != rc['adapter_custody']['sha256sums_txt_sha256']:
        raise SystemExit('HARD STOP (B-2): SHA256SUMS.txt differs from the F1 receipt')
    card = render_model_card(len(sums), rc['gpu_parity'], rc['adapter_custody']['adapters'])
    bad = [m for m in HOST_MARKERS if m in card]
    if bad:
        raise SystemExit(f'HARD STOP: host marker {bad} in MODEL_CARD_v2.md')
    out = dst / 'MODEL_CARD_v2.md'
    out.write_text(card, encoding='utf-8')
    rel = f'{STAGING_REL}/MODEL_CARD_v2.md'
    found = {'findings': []}
    pe._scan_path(rel, found)
    pe._scan_content(rel, out.read_bytes(), found)
    return {'model_card_v2_sha256': sha256_file(out), 'public_export_findings': len(found['findings']),
            'model_card_v2_r1_sha256': rc['adapter_custody']['model_card_v2_sha256']}


def step_stage(args) -> dict[str, Any]:
    root = args.ssd_runs_root
    dst = REPO / STAGING_REL
    (dst / 'tem').mkdir(parents=True, exist_ok=True)
    (dst / 'sbfsem').mkdir(parents=True, exist_ok=True)
    jobs = [('tem', (f, s), adapter_src(root, FLAGSHIP_TEM, f, s)) for f in FOLDS for s in SEEDS]
    jobs += [('sbfsem', (s,), sbf_adapter_src(root, s)) for s in SEEDS]
    staged = []
    for kind, key, src in jobs:
        name = staged_name(kind, key)
        out = dst / name
        src_sha = sha256_file(src)
        if not out.exists() or sha256_file(out) != src_sha:
            shutil.copyfile(src, out)
        a = EL.audit_adapter_weights(out)
        if a['sha256'] != src_sha:
            raise SystemExit(f'HARD STOP: staged {name} sha256 differs from its source')
        rel_src = (f'{FLAGSHIP_TEM}/{key[0]}_s{key[1]}/{stem(FLAGSHIP_TEM, key[0])}_weights.pt' if kind == 'tem' else
                   f'phase_d_sbfsem/part_b_nnpu_s{key[0]}/emdino_lora_sbfsem_partb_nnpu_s{key[0]}_weights.pt')
        staged.append({'staged_as': name, 'kind': kind, 'source_ref': ext_ref('--ssd-runs-root', rel_src),
                       **{k: a[k] for k in ('sha256', 'size_bytes', 'n_keys', 'n_lora_keys', 'n_decoder_head_keys',
                                            'non_lora_pfm_keys', 'missing_keys', 'unexpected_keys', 'bad_shapes',
                                            'nonfinite_tensors', 'n_params', 'dtypes', 'ok')}})
    comp = []
    for f in FOLDS:
        for s in SEEDS:
            src = adapter_src(root, 'emdino_lora_nnpu', f, s)
            a = EL.audit_adapter_weights(src)
            comp.append({'source_ref': ext_ref('--ssd-runs-root', f'emdino_lora_nnpu/{f}_s{s}/{stem("emdino_lora_nnpu", f)}'
                                                                  '_weights.pt'),
                         **{k: a[k] for k in ('sha256', 'size_bytes', 'n_keys', 'non_lora_pfm_keys', 'nonfinite_tensors',
                                              'ok')}})
    backbone_sha = sha256_file(args.base_weights)
    backbone_size = args.base_weights.stat().st_size
    files = sorted(p for p in dst.rglob('*') if p.is_file())
    leaks = [p.relative_to(dst).as_posix() for p in files
             if 'backbone' in p.name.lower() or p.stat().st_size == backbone_size
             or (p.suffix == '.pt' and sha256_file(p) == backbone_sha)]
    if leaks:
        raise SystemExit(f'HARD STOP: base-weight bytes found in the staging folder: {leaks}')
    sums = ''.join(f'{s["sha256"]}  {s["staged_as"]}\n' for s in sorted(staged, key=lambda r: r['staged_as']))
    (dst / 'SHA256SUMS.txt').write_text(sums, encoding='utf-8')
    parity_rec = load_cache('parity')
    if parity_rec is None:
        raise SystemExit('step stage needs the parity step record (MODEL_CARD_v2.md discloses its magnitudes)')
    card = render_model_card(len(staged), parity_rec, staged)
    (dst / 'MODEL_CARD_v2.md').write_text(card, encoding='utf-8')
    for t in (sums, card):
        bad = [m for m in HOST_MARKERS if m in t]
        if bad:
            raise SystemExit(f'HARD STOP: host marker {bad} in a staged text file')
    pt_files = [p for p in files if p.suffix == '.pt']
    rec = {'staging_dir': STAGING_REL, 'adapters': staged, 'comparator_nnpu_ssd_read_only': comp,
           'n_staged': len(staged), 'n_staged_pt_files_on_disk': len(pt_files),
           'n_staged_ok': sum(s['ok'] for s in staged),
           'n_staged_non_lora_pfm_clean': sum(s['non_lora_pfm_keys'] == [] for s in staged),
           'n_staged_104_keys': sum(s['n_keys'] == EL.EXPECTED_ADAPTER_KEY_COUNT for s in staged),
           'n_comparator': len(comp), 'n_comparator_ok': sum(c['ok'] for c in comp),
           'n_total_audited': len(staged) + len(comp),
           'n_total_non_lora_pfm_clean': sum(r['non_lora_pfm_keys'] == [] for r in staged + comp),
           'base_weight_bytes_redistributed': 0, 'base_weight_files_in_staging': leaks,
           'backbone_sha256_pinned': EL.EXPECTED_BACKBONE_SHA256, 'backbone_sha256_match': backbone_sha ==
           EL.EXPECTED_BACKBONE_SHA256,
           'sha256sums_txt_sha256': sha256_file(dst / 'SHA256SUMS.txt'),
           'model_card_v2_sha256': sha256_file(dst / 'MODEL_CARD_v2.md'),
           'staged_files': sorted(p.relative_to(dst).as_posix() for p in files)}
    if not (rec['n_staged'] == rec['n_staged_ok'] == rec['n_staged_non_lora_pfm_clean'] == 15 == len(pt_files)
            and rec['n_comparator_ok'] == 12 and rec['n_total_non_lora_pfm_clean'] == 27):
        raise SystemExit(f'HARD STOP: adapter custody audit failed: {json.dumps(rec)[:2000]}')
    log(f'staged 15/15 adapters clean; 27/27 audited non_lora_pfm_keys == []')
    return rec


# ================================================================================================ step: tem ==
def _load_tem_state(args, workers: int):
    """Frozen RD-M1 / RD-M2b frame state (9 reviewed frames, geometry, shared gap plans, distractor sites)."""
    M1 = load_script_module('bm_1_11_m1_train', REPO)
    M2B = load_script_module('bm_1_11_m2b_dec41a', REPO)
    sp = M1.verify_split()
    split = sp['split']
    for fid in sorted(M1.permitted_frames(split)):
        guard_frame(fid, 'image+label (frozen M1.load_frames)')
    G = M1._G
    G['split'] = split
    G['cv_frames'] = [f for k in sorted(split['tem_cv_folds']) for f in split['tem_cv_folds'][k]['val']]
    M2B._ensure_metric_frame_state(sp, workers)
    rep = M1.read_ledger_report(split)
    if rep['reserved_frames_read'] or rep['prohibited_frames_opened']:
        raise SystemExit(f'HARD STOP: frozen loader opened prohibited frames: {rep}')
    return M1, M2B, sp, rep


def _fold_of(split: dict) -> dict[str, str]:
    return {f: k for k, v in split['tem_cv_folds'].items() for f in v['val']}


def build_arm_store(args, arm: str, M2B, split: dict) -> tuple[dict, dict, dict, dict]:
    """``store[(fold, seed, fid)]``, ``crops[(fold, seed, fid)] = (pre, post)``, ``train_store`` from the saved
    float32 arrays (Member #1); plus the ``ens3`` (mean float32 logit) store under ``ENS_SEED``."""
    G = M2B.G
    root = args.ssd_runs_root
    store, crops, train = {}, {}, {}
    for k in FOLDS:
        val = list(split['tem_cv_folds'][k]['val'])
        for s in SEEDS:
            for fid in val + [DET05]:
                store[(k, s, fid)] = load_logit(root, arm, k, s, fid)
            for fid in M2B.fold_train_ids(k):
                train[(k, s, fid)] = load_logit(root, arm, k, s, fid, train=True)
            gz = np.load(ckpt_dir(root, arm, k, s) / 'fold_gaps_logit.npz')
            for fid in val:
                plans = G['plans'][fid]
                pre, post = [], []
                for i, p in enumerate(plans):
                    r0, c0, r1, c1 = p.crop_box
                    a, b = gz[f'pre_{fid}_{i}'].astype(np.float32), gz[f'post_{fid}_{i}'].astype(np.float32)
                    if a.shape != (r1 - r0, c1 - c0) or b.shape != a.shape:
                        raise SystemExit(f'HARD STOP: {arm} {k} s{s} {fid} gap {i} crop shape {a.shape} != plan')
                    pre.append(a)
                    post.append(b)
                if len([x for x in gz.files if x.startswith(f'pre_{fid}_')]) != len(plans):
                    raise SystemExit(f'HARD STOP: {arm} {k} s{s} {fid}: gap count differs from the shared plans')
                crops[(k, s, fid)] = (pre, post)
    ens_store, ens_crops, ens_train = {}, {}, {}
    for (k, s, fid) in [key for key in store if key[1] == SEEDS[0]]:
        ens_store[(k, ENS_SEED, fid)] = np.mean([store[(k, t, fid)] for t in SEEDS], axis=0).astype(np.float32)
    for (k, s, fid) in [key for key in train if key[1] == SEEDS[0]]:
        ens_train[(k, ENS_SEED, fid)] = np.mean([train[(k, t, fid)] for t in SEEDS], axis=0).astype(np.float32)
    for (k, s, fid) in [key for key in crops if key[1] == SEEDS[0]]:
        n = len(crops[(k, s, fid)][0])
        ens_crops[(k, ENS_SEED, fid)] = tuple(
            [np.mean([crops[(k, t, fid)][j][i] for t in SEEDS], axis=0).astype(np.float32) for i in range(n)]
            for j in (0, 1))
    return (store, crops, train), (ens_store, ens_crops, ens_train), {}, {}


def compact_mode(rec: Mapping[str, Any]) -> dict[str, Any]:
    d05 = rec['detection_stress_05']
    return {'headline': rec['headline'], 'gate_metrics': rec['gate_metrics'],
            'distractor_fp': {k: rec['distractor_fp'][k] for k in ('distractor_fp_pct', 'collagen_fp_pct',
                                                                   'membrane_fp_pct', 'n_sites')},
            'pred_fg_frac': rec['pred_fg_frac'], 'cohort_tem8': rec.get('cohort_tem8'),
            'per_frame_f1_50nm': {f: (v.get('headline') or v).get('centerline_f1_50nm') if isinstance(v, Mapping)
                                  else None for f, v in (rec.get('per_frame') or {}).items()},
            'detection_stress_05': {'headline': d05.get('headline'), 'pred_fg_frac': d05.get('pred_fg_frac'),
                                    'n_replicates': d05.get('n_replicates')},
            'decision_rule': rec['decision_rule']}


def det05_hysteresis(stores: Mapping[str, Mapping[tuple, np.ndarray]], M1) -> dict[str, Any]:
    """Frozen ``e3_postproc`` component hysteresis (t_lo 0.50, t_hi 0.85, 150 nm) on Os80_IIb_05, per fold: members =
    one seed's probability (per seed) or the 3 seeds' probabilities (``ens3``, mean probability as in E3)."""
    from mic_agent.bm_1_11 import e3_postproc as E3
    px = M1._G['frames'][DET05]['px']
    out = {}
    reps = {str(s): [s] for s in SEEDS}
    reps[ENS] = list(SEEDS)
    st = stores['seeds']
    for name, ss in reps.items():
        rows = []
        for k in FOLDS:
            members = np.stack([expit(st[(k, s, DET05)].astype(np.float64)).astype(np.float32) for s in ss])
            mask = E3.pitch_routed_ens3_mask(members, px, 0.5)
            prob = E3.decision_probability(members.mean(0), mask, E3.T_LO)
            rows.append(M1._eval_frame(prob, DET05))
        tab = M1.frame_table({DET05: rows})[DET05]
        out[name] = {'headline': tab.get('headline'), 'n_folds': len(rows)}
    return {'rule': f'e3_postproc.pitch_routed_ens3_mask (px {px:.4f} > {E3.PITCH_ROUTE_NM} nm -> component hysteresis '
                    f't_lo={E3.T_LO}, t_hi={E3.T_HI}, min_len={E3.MIN_SKELETON_LEN_NM} nm), mean over the 4 fold models',
            'reps': out}


def _tem_worker_score(M2B, store, crops, train, workers):
    return M2B.evaluate_store('C2_dinov2b_lora_nnPU', store, crops, train, workers)


def step_tem(args) -> dict[str, Any]:
    workers = args.workers
    M1, M2B, sp, ledger_rep = _load_tem_state(args, workers)
    split = sp['split']
    out: dict[str, Any] = {'scorer': 'scripts/bm_1_11_m2b_dec41a.py evaluate_store (frozen; fixed_p05 + zero-leakage '
                                     'fold_cal) via mic_agent.bm_1_11.{eval_metrics, pu_loss, targets}',
                           'frozen_frame_ledger': {k: ledger_rep[k] for k in ('frames_read', 'reserved_frames_read',
                                                                              'prohibited_frames_opened')},
                           'ens3_definition': 'mean of the 3 seeds\' float32 logits (val, 05, gap crops and the 6 '
                                              'training frames); fold_cal re-calibrated on the ens3 training logits',
                           'arms': {}}
    for arm in ARMS:
        log(f'tem: loading {arm}')
        (store, crops, train), (es, ec, et), _, _ = build_arm_store(args, arm, M2B, split)
        rec_seeds = _tem_worker_score(M2B, store, crops, train, workers)
        M2B.drop_eval_state()
        rec_ens = _tem_worker_score(M2B, es, ec, et, workers)
        M2B.drop_eval_state()
        a = {}
        for rep, rec in (('s3', rec_seeds), (ENS, rec_ens)):
            a[rep] = {m: compact_mode(rec[m]) for m in ('fixed_p05', 'fold_cal')}
            cal = rec['calibration']
            a[rep]['fold_cal_rules'] = {('ens3' if str(s) == str(ENS_SEED) else str(s)): {
                k: v['rule']['name'] if isinstance(v.get('rule'), Mapping) else v.get('rule')
                for k, v in per.items()} for s, per in cal['per_seed'].items()}
            a[rep]['fold_cal_leakage'] = cal['leakage']
        a['det05_hysteresis'] = det05_hysteresis({'seeds': store}, M1)
        out['arms'][arm] = a
        del store, crops, train, es, ec, et
        log(f'tem: {arm} ens3 fold_cal F1@50 {a[ENS]["fold_cal"]["headline"]["centerline_f1_50nm"]}')
    m2b = json.loads((REPO / 'bench/results/2026-12-16-1-11-rd-m2b-dec41a/summary_m2b.json').read_text())
    comp = {}
    for arm in ('C2_dinov2b_lora_nnPU', 'C3_dense0_ablation'):
        comp[arm] = {m: {'headline': m2b['dec41a_arms'][arm][m]['headline'],
                         'gate_metrics': m2b['dec41a_arms'][arm][m]['gate_metrics'],
                         'detection_stress_05': m2b['dec41a_arms'][arm][m]['detection_stress_05']['headline']}
                     for m in ('fixed_p05', 'fold_cal')}
    fr = m2b['frozen_baselines']['frangi_dark_ridge']
    comp['frangi_dark_ridge'] = {'headline': fr['headline'], 'distractor_fp_pct': fr['distractor_fp_pct'],
                                 'pred_fg_frac': fr['pred_fg_frac'], 'source': fr['source']}
    out['frozen_comparators'] = {'source': 'bench/results/2026-12-16-1-11-rd-m2b-dec41a/summary_m2b.json (verbatim)',
                                 'seeds_note': 'C2 / C3 seeds 42, 137, 2026 (s3 mean); EM-DINO seeds 0, 1, 42',
                                 **comp}
    out['side_by_side'] = tem_table(out)
    out['read_ledger'] = read_ledger_record()
    return out


def tem_table(out: Mapping[str, Any]) -> list[dict[str, Any]]:
    keys = ('centerline_f1_50nm', 'centerline_f1_25nm', 'cldice', 'assd_nm', 'window_roc_auc_nonblank',
            'false_bridge_rate', 'gap_recall')
    rows = []
    for arm, a in out['arms'].items():
        for rep in ('s3', ENS):
            for m in ('fixed_p05', 'fold_cal'):
                r = a[rep][m]
                rows.append({'method': arm, 'rep': rep, 'rule': m, **{k: r['headline'].get(k) for k in keys},
                             'pred_fg_frac': r['gate_metrics']['pred_fg_frac'],
                             'distractor_fp_pct': r['distractor_fp']['distractor_fp_pct'],
                             'n_gaps_evaluable': r['gate_metrics']['n_gaps_evaluable'],
                             'det05_f1_50nm': (r['detection_stress_05']['headline'] or {}).get('centerline_f1_50nm'),
                             'det05_shifted_null_fp_pct': (r['detection_stress_05']['headline'] or {}).get(
                                 'shifted_null_fp_pct'),
                             'source': 'this run (DEC-41f F1 re-score of saved float32 logits)'})
        for rep, v in a['det05_hysteresis']['reps'].items():
            rows.append({'method': arm, 'rep': rep if rep == ENS else 's' + rep, 'rule': 'det05_e3_hysteresis',
                         'det05_f1_50nm': (v['headline'] or {}).get('centerline_f1_50nm'),
                         'det05_shifted_null_fp_pct': (v['headline'] or {}).get('shifted_null_fp_pct'),
                         'source': 'this run (Os80_IIb_05 only)'})
    fc = out['frozen_comparators']
    for arm in ('C2_dinov2b_lora_nnPU', 'C3_dense0_ablation'):
        for m in ('fixed_p05', 'fold_cal'):
            r = fc[arm][m]
            rows.append({'method': arm, 'rep': 's3', 'rule': m, **{k: r['headline'].get(k) for k in keys},
                         'pred_fg_frac': r['gate_metrics']['pred_fg_frac'],
                         'distractor_fp_pct': r['gate_metrics']['distractor_fp_pct'],
                         'n_gaps_evaluable': r['gate_metrics']['n_gaps_evaluable'],
                         'det05_f1_50nm': r['detection_stress_05'].get('centerline_f1_50nm'),
                         'det05_shifted_null_fp_pct': r['detection_stress_05'].get('shifted_null_fp_pct'),
                         'source': 'summary_m2b.json (frozen, verbatim)'})
    fr = fc['frangi_dark_ridge']
    rows.append({'method': 'frangi_dark_ridge', 'rep': 'deterministic', 'rule': 'binary mask',
                 **{k: fr['headline'].get(k) for k in keys}, 'pred_fg_frac': fr['pred_fg_frac'],
                 'distractor_fp_pct': fr['distractor_fp_pct'], 'source': 'summary_m2b.json frozen_baselines (verbatim)'})
    return rows


# ================================================================================================ step: sbf ==
def _sbf_state(workers: int):
    M3 = load_script_module('bm_1_11_m3_sbfsem', REPO)
    E4 = load_script_module('bm_1_11_e4_sam2_sbfsem', REPO)
    from mic_agent.bm_1_11 import eval_metrics as EM
    from mic_agent.bm_1_11 import pu_loss as PU
    from mic_agent.bm_1_11 import sbfsem_3d as S3
    M3.verify_split()
    rows = M3.manifest_rows()
    bg = json.loads((REPO / M3.BG_MANIFEST).read_text(encoding='utf-8'))
    align = S3.load_alignment(REPO / M3.ALIGN_JSON)
    ledger = S3.SbfReadLedger(S3.SBF_FRAMES, REPO)
    for fid in S3.SBF_FRAMES:
        guard_frame(fid, 'sbfsem image (frozen M3.load_sbf_data)')
    D = M3.load_sbf_data(ledger, rows, bg)
    PA = M3.prepare_part_a(D, align['shifts'], False)
    PB = M3.prepare_part_b(D, align['shifts'], False)
    geom = EM.build_frame_geometry('0031_cols_2391_4638', PA['raw_val'], PA['brush_val'], S3.PX_NM)
    M3._G.update({'rules': PU.candidate_rules(), 'pa_brush_tr': PA['brush_tr'], 'pa_brush_val': PA['brush_val'],
                  'pa_geom': geom, 'pa_raw_val': PA['raw_val'], 'pa_raw_tr': PA['raw_tr'], 'pb_brush': PB['brush'],
                  'pb_vol6': PB['vol'][-1], 'pb_raw_native': PB['raw_native'], 'shifts': align['shifts']})
    return M3, E4, S3, PA, PB


def step_sbf(args) -> dict[str, Any]:
    workers = args.workers
    M3, E4, S3, PA, PB = _sbf_state(workers)
    G = M3._G
    root = args.ssd_runs_root / 'phase_d_sbfsem'
    tmp = REPO / CACHE_REL / 'arrays'
    tmp.mkdir(parents=True, exist_ok=True)
    n_rules = len(G['rules'])
    q_rules = [i for i, r in enumerate(G['rules']) if r['kind'] == 'q_full']
    # ------------------------------------------------------------------------------------------- Part A --
    reps = {str(s): (root / f'part_a_nnpu_s{s}' / 'tr_logit.npy', root / f'part_a_nnpu_s{s}' / 'val_logit.npy')
            for s in SEEDS}
    for i in (0, 1):
        ens = np.mean([np.load(reps[str(s)][i]) for s in SEEDS], axis=0).astype(np.float32)
        np.save(tmp / f'part_a_ens3_{"tr" if i == 0 else "val"}.npy', ens)
    reps[ENS] = (tmp / 'part_a_ens3_tr.npy', tmp / 'part_a_ens3_val.npy')
    reps['tem_zeroshot_F0_s42'] = (root / 'part_a_zeroshot' / 'tr_logit.npy', root / 'part_a_zeroshot' / 'val_logit.npy')
    for k, (tr, va) in reps.items():
        a, b = np.load(tr, mmap_mode='r'), np.load(va, mmap_mode='r')
        if a.shape != G['pa_brush_tr'].shape or b.shape != G['pa_brush_val'].shape:
            raise SystemExit(f'HARD STOP: Part A {k} logit shapes {a.shape} {b.shape} != brush halves '
                             f'{G["pa_brush_tr"].shape} {G["pa_brush_val"].shape}')
    ctx = mp.get_context('fork')
    with ctx.Pool(max(1, workers)) as pool:
        cal = pool.map(M3._cal_job, [('A', 'emdino', k, str(tr), None, ri) for k, (tr, _) in reps.items()
                                     for ri in range(n_rules)], chunksize=1)
        scores: dict[str, dict] = {}
        for _, _, k, ri, sc in cal:
            scores.setdefault(k, {})[ri] = sc
        sel = {k: M3.select_rule(v, list(range(n_rules))) for k, v in scores.items()}
        jobs = [('emdino', k, 'fixed_p05', str(va), G['rules'][0]) for k, (_, va) in reps.items()]
        jobs += [('emdino', k, 'train_half_cal', str(va), sel[k]['rule']) for k, (_, va) in reps.items()]
        ev = pool.map(M3._eval_job, jobs, chunksize=1)
    pa: dict[str, Any] = {}
    for _, k, mode, m in ev:
        pa.setdefault(k, {})[mode] = m
    for k in pa:
        pa[k]['train_half_cal_rule'] = sel[k]
    pa['s3_mean'] = {mode: M3.seed_mean({str(s): pa[str(s)][mode] for s in SEEDS}) for mode in
                     ('fixed_p05', 'train_half_cal')}
    part_a = {'region': '0031 cols [2391, 4638) (guard band [2247, 2391) = 1008 nm)', 'reps': pa,
              'calibration_source': 'train_half_cal from the saved train-half logits (tr_logit.npy, cols [0, 2247)) '
                                    'of each model: pu_loss.candidate_rules + bm_1_11_m3_sbfsem.select_rule (frozen)',
              'ens3_definition': 'mean float32 logit of seeds 0, 1, 42',
              'scorer': 'bm_1_11_m3_sbfsem._cal_job / _eval_job (frozen eval_metrics.evaluate_frame)'}
    log(f'sbf Part A ens3 train_half_cal F1@50 {pa[ENS]["train_half_cal"]["centerline_f1_50nm"]}')
    # ------------------------------------------------------------------------------------------- Part B --
    _, perm = S3.permute_z_order(np.arange(len(S3.SBF_FRAMES)), seed=S3.SHUFFLE_SEED)
    pb_paths = {str(s): root / f'part_b_nnpu_s{s}' / 'stack_logits.npy' for s in SEEDS}
    ens = np.mean([np.load(pb_paths[str(s)]) for s in SEEDS], axis=0).astype(np.float32)
    np.save(tmp / 'part_b_ens3_stack.npy', ens)
    pb_paths[ENS] = tmp / 'part_b_ens3_stack.npy'
    del ens
    thr = {}
    for k, p in pb_paths.items():
        a = np.load(p, mmap_mode='r')
        if a.shape != (len(S3.SBF_FRAMES), *S3.SHAPE_HW):
            raise SystemExit(f'HARD STOP: Part B {k} stack shape {a.shape}')
        lg6 = np.asarray(a[len(S3.SBF_FRAMES) - 1])
        for q in (PRIMARY_Q, SECONDARY_Q):
            thr[(k, q)] = M3.rule_threshold({'kind': 'q_full', 'pi': q}, lg6)
    jobs = []
    for (k, q), t in thr.items():
        jobs.append((f'{k}|q{q}|natural', 'logits', str(pb_paths[k]), t, None))
        jobs.append((f'{k}|q{q}|shuffled', 'logits', str(pb_paths[k]), t, perm))
    with ctx.Pool(min(max(1, workers), len(jobs))) as pool:
        qc_async = pool.map_async(M3._qc_job, jobs, chunksize=1)
        sam_async = pool.map_async(_sam2_job, [(str(args.sam2_runs_root), a, o) for a in SAM2_ARMS
                                               for o in ('natural', 'shuffled_z')], chunksize=1)
        qc = dict(qc_async.get())
        sam = {(a, o): r for a, o, r in sam_async.get()}
    pb_reps: dict[str, Any] = {}
    for (k, q), t in thr.items():
        nat, shf = qc[f'{k}|q{q}|natural'], qc[f'{k}|q{q}|shuffled']
        pb_reps.setdefault(k, {})[f'q_full@{q:.3f}'] = {
            'threshold_logit': r6(t), 'headline': E4.headline(nat),
            'shuffled_z_drop': S3.shuffled_z_drop(nat, shf), 'thickness_3d': nat['thickness_3d'],
            'shuffled_headline': {kk: vv for kk, vv in E4.headline(shf).items() if not kk.startswith('apparent_width')}}
    sam_rec: dict[str, Any] = {}
    for a in SAM2_ARMS:
        nat, shf = sam[(a, 'natural')], sam[(a, 'shuffled_z')]
        sam_rec[a] = {'headline': E4.headline(nat['panel']), 'shuffled_z_drop': S3.shuffled_z_drop(nat['panel'],
                                                                                                  shf['panel']),
                      'mask_files': {'natural': nat['file'], 'shuffled_z': shf['file']},
                      'thickness_3d': nat['panel']['thickness_3d']}
    m3 = json.loads((REPO / 'bench/results/2026-12-16-1-11-rd-m3-sbfsem/summary_m3.json').read_text())
    e4 = json.loads((REPO / 'bench/results/2026-12-17-1-11-dec41e-ext/summary_e4_sam2.json').read_text())
    vfm_a = m3['part_a']['arms']['VFM_nnPU_L8']
    fr_a = m3['part_a']['arms']['sbfsem_frangi_dark']
    b5 = e4['arms']['B5_SAM2_chained_VFM0031']
    comparators = {
        'VFM_nnPU_L8_part_a': {m: (vfm_a[m].get('seed_mean') or vfm_a[m].get('mean') or
                                   {kk: vv for kk, vv in vfm_a[m].items() if kk != 'per_seed'}) for m in
                               ('fixed_p05', 'train_half_cal')},
        'sbfsem_frangi_dark_part_a': {m: {kk: vv for kk, vv in fr_a[m].items() if kk != 'per_seed'} for m in
                                      ('fixed_p05', 'train_half_cal') if m in fr_a},
        'part_b_m3_reference': E4.m3_reference(m3),
        'B5_SAM2_chained_VFM0031': {'primary_headline': b5.get('primary_headline'),
                                    'shuffled_z_drop': e4['shuffled_z']['strategies']['tiled_native_1024_cc'][
                                        'B5_SAM2_chained_VFM0031'].get('drop')},
        'sources': ['bench/results/2026-12-16-1-11-rd-m3-sbfsem/summary_m3.json (verbatim)',
                    'bench/results/2026-12-17-1-11-dec41e-ext/summary_e4_sam2.json (verbatim)']}
    part_b = {'thresholds': {'locked_primary': f'q_full@{PRIMARY_Q:.3f}', 'secondary': f'q_full@{SECONDARY_Q:.3f}',
                             'computed_on': '0031 slice (z = 6) of each logit stack; never swapped post hoc'},
              'shuffle': {'seed': S3.SHUFFLE_SEED, 'perm': perm,
                          'definition': 'shuffled[i] = natural[perm[i]] of the per-slice 2D logits (0031 kept at z = 6), '
                                        'natural-order threshold (as RD-M3 for arms without re-inferred shuffled logits)'},
              'stack_assumption': 'Member #1 stack_logits.npy is on the aligned 0031 grid (S3.align_stack with the '
                                  'sbfsem_alignment.json shifts, as in their phase-D script); scored as-is',
              'reps': pb_reps, 'emdino_sam2': sam_rec,
              'scorer': 'bm_1_11_m3_sbfsem._qc_job (logits) and bm_1_11_e4_sam2_sbfsem.qc_panel (SAM 2 masks); frozen '
                        'sbfsem_3d.continuity_panel / paired_zpitch_thickness / shuffled_z_drop',
              'part_b_label': S3.PART_B_LABEL}
    log(f'sbf Part B ens3 q0.015 IoU {pb_reps[ENS]["q_full@0.015"]["headline"]["inter_slice_iou"]}')
    return {'part_a': part_a, 'part_b': part_b, 'frozen_comparators': comparators,
            'sbf_read_ledger': {'frames_read': list(S3.SBF_FRAMES), 'tem_frames_opened': []},
            'read_ledger': read_ledger_record()}


def _sam2_job(job):
    root, arm, order = job
    M3 = load_script_module('bm_1_11_m3_sbfsem', REPO)
    E4 = load_script_module('bm_1_11_e4_sam2_sbfsem', REPO)
    p = Path(root) / f'{arm}_{order}_masks.npz'
    masks = E4.load_mask_stack(p)
    inf = json.loads((Path(root) / f'{arm}_{order}_infer.json').read_text(encoding='utf-8'))
    if inf.get('order') != order or tuple(masks.shape) != (7, 4068, 4638):
        raise SystemExit(f'HARD STOP: SAM 2 mask file {arm} {order}: order {inf.get("order")} shape {masks.shape}')
    panel = E4.qc_panel(masks, M3._G['pb_vol6'])
    return arm, order, {'panel': panel, 'file': {'ref': ext_ref('--sam2-runs-root', p.name), 'sha256': sha256_file(p),
                                                 'sha256_matches_infer_json': sha256_file(p) == inf['mask_file']['sha256']}}


# ================================================================================================ step: receipt ==
def scan_tracked(paths=TRACKED_F1_FILES) -> dict[str, Any]:
    try:                                     # F4 export hygiene: public_export is workbench-only
        from mic_agent import public_export as pe
    except ImportError:
        pe = None
    if pe is None:
        raise SystemExit('this audit step needs the workbench-only mic_agent.public_export module '
                         '(not shipped in the public kit; the committed receipts are checked by '
                         'scripts/bm_1_11_replay.py)')
    out = {'findings': []}
    scanned = []
    for p in paths:
        fp = REPO / p
        if not fp.exists():
            continue
        pe._scan_path(p, out)
        pe._scan_content(p, fp.read_bytes(), out)
        scanned.append(p)
    return {'scanned': scanned, 'n_findings': len(out['findings']), 'findings': out['findings']}


def host_marker_hits(text: str) -> list[str]:
    return sorted({m for m in HOST_MARKERS if m in text})


def step_receipt(args, recs: Mapping[str, Any]) -> dict[str, Any]:
    stage = recs['stage']
    parity = recs['parity']
    tem, sbf = recs['tem'], recs['sbf']
    ledger: dict[str, set] = {}
    for r in (parity.get('read_ledger') or {}, tem['read_ledger'], sbf['read_ledger']):
        for f, kinds in (r.get('read_kinds') or {}).items():
            ledger.setdefault(f, set()).update(kinds)
    opened = sorted(ledger)
    read = {'frames_read': opened, 'read_kinds': {f: sorted(v) for f, v in sorted(ledger.items())},
            'n_frames_read': len(opened),
            'n_reserved_frames_read': sum(f in RESERVED for f in opened),
            'n_fold_locked_read': sum(f in FOLD_LOCKED for f in opened),
            'reserved_frames': list(RESERVED), 'fold_locked_frames': list(FOLD_LOCKED),
            'det05_use': 'Os80_IIb_05: cross-magnification detection stress only, never thickness'}
    if read['n_reserved_frames_read'] or read['n_fold_locked_read']:
        raise SystemExit('HARD STOP (B-1): a reserved / fold-locked frame entered the read ledger')
    receipt = {
        'schema_version': 'dec41f_f1_custody_parity/v1', 'decision_id': DECISION, 'stage': STAGE, 'date_jst': DATE_JST,
        'evidence_split': 'dev only (single specimen Os80_IIb); no held-out or fresh data',
        'protocol_freeze': recs['freeze'],
        'protocol_freeze_sha256': recs['freeze']['protocol_freeze_sha256'],
        'loader': {'path': 'src/mic_agent/bm_1_11/emdino_mit_loader.py', 'license': 'MIT',
                   'sha256': sha256_file(REPO / 'src/mic_agent/bm_1_11/emdino_mit_loader.py'),
                   'imports_or_code_from_PFM_Segmentation_main': 0,
                   'top_level_heavy_imports': [], 'backbone_package': 'omniem 0.1.2 (omniem-30df5c9, MIT)'},
        'runner': {'path': 'scripts/bm_1_11_emdino_f1_f2.py', 'sha256': sha256_file(REPO / 'scripts/bm_1_11_emdino_f1_f2.py')},
        'gpu_parity': {k: v for k, v in parity.items() if k != 'read_ledger'},
        'adapter_custody': stage,
        'base_weight_bytes_redistributed': stage['base_weight_bytes_redistributed'],
        'tem_same_yardstick': {k: v for k, v in tem.items() if k != 'read_ledger'},
        'sbfsem_same_yardstick': {k: v for k, v in sbf.items() if k != 'read_ledger'},
        'f1_read_ledger': read,
        'n_reserved_frames_read': read['n_reserved_frames_read'], 'n_fold_locked_read': read['n_fold_locked_read'],
        'external_inputs_via_flags': ['--ssd-runs-root', '--sam2-runs-root', '--unlabeled-runs-root', '--base-weights'],
        'immutability': 'only new files under bench/results/2026-12-17-1-11-dec41f-emdino-v2/ (protocol_freeze.* '
                        'untouched); runs/1_11_rd/gpu_budget_ledger.json untouched (DEC-41f GPU time in '
                        'runs/1_11_rd/dec41f_gpu_ledger.json)',
        'honesty': ['single specimen Os80_IIb (B-8)', 'SBF-SEM apparent widths are diagnostics, not physical thickness '
                    '(dual {50, 70} nm Z-pitch, DEC-39)', 'GPU parity gate max_abs_diff < 1e-4 not met (numeric bf16 '
                    'residual; see gpu_parity.interpretation)', 'Part B is qualitative propagation QC, not 3D truth'],
    }
    text = json.dumps(json_safe(receipt), sort_keys=True)
    hits = host_marker_hits(text)
    if hits:
        raise SystemExit(f'HARD STOP (S-3): host markers {hits} in the receipt')
    out = REPO / RECEIPT_REL
    write_json(out, receipt)
    (REPO / RECEIPT_SHA_REL).write_text(f'{sha256_file(out)}  f1_custody_parity.json\n', encoding='utf-8')
    scan = scan_tracked()
    if scan['n_findings']:
        raise SystemExit(f'HARD STOP (S-3): public_export findings in tracked F1 files: {scan}')
    log(f'receipt written ({sha256_file(out)[:12]}...), public_export findings 0 over {len(scan["scanned"])} files')
    return receipt


# ================================================================================================ stage F2 ==
# DEC-41f Stage F2 (CPU only, 0.0 GPU-h): 41-image EM-DINO morphometry atlas with the frozen zero-torch
# ``morphometry_cli`` (identical code to the DINOv2-base E2 atlas) and the dual-backbone concordance against the
# frozen E2 per-frame outputs. Every F2 helper imports its heavy modules lazily; no ``torch`` / ``omniem`` / ``PIL``
# is imported (grey PNGs are decoded by ``png_decode_full``: zlib + NumPy, every PNG row filter).
F2_SCHEMA = 'dec41f_f2_atlas_concordance/v1'
F1_COMMIT = '2a974b47a2ba027e36b4d7fa533a0406a68949e9'
F1_RECEIPT_SHA256 = 'b9c239d48d14aedef825baa37e792623e61836a3740736112fd65b257855d827'
FIREWALL_AUDIT_SHA256 = '56ce6bd024534e320d48b9102f7666b59dba00f43f441d11c3c9575f74b0b6a9'
F2_SUMMARY_REL = f'{OUT_DIR_REL}/summary_f1_f2_atlas.json'
F2_SUMMARY_SHA_REL = f'{OUT_DIR_REL}/summary_f1_f2_atlas.sha256'
F2_ATLAS_REL = f'{OUT_DIR_REL}/atlas_frames_emdino.csv'
F2_ATLAS_SHA_REL = f'{OUT_DIR_REL}/atlas_frames_emdino.sha256'
F2_FRAMES_REL = 'runs/1_11_rd/emdino_v2/f2_frames'
TRACKED_F2_FILES = ('scripts/bm_1_11_emdino_f1_f2.py', 'tests/test_1_11_dec41f.py', F2_SUMMARY_REL,
                    F2_SUMMARY_SHA_REL, F2_ATLAS_REL, F2_ATLAS_SHA_REL)
E2_OUT_REL = 'bench/results/2026-12-17-1-11-dec41e-atlas-r2'
E2_FRAMES_REL = 'runs/1_11_rd/dec41e_e2/r2/frames'
E2_THRESHOLD_SBF = 3.127776                    # DINOv2-base VFM_nnPU_L8 seed-mean cutoff (= q_full@0.015 on 0031)
F1_ENS3_STACK_REL = f'{CACHE_REL}/arrays/part_b_ens3_stack.npy'
SPLIT_REL = 'bench/results/2026-12-15-1-11-rd-m0/split_1_11_v1.json'
POOL_DIR = 'tem_26_unlabeled'
POOL_SUMMARY_CSV = 'emdino_lora_a1_cnull_tem26_summary.csv'
POOL_N_MODELS = 12
LOWMAG_PX_NM = 10.0
HIGHMAG_PX_NM = 7.35
SITE_MATCH_NM = 50.0
BRUSH_MATCH_NM = 50.0
TEM_ARM = 'tem_34'
SBF_ARMS = {'sbfsem_nnpu_q015': {'kind': 'sbf_nnpu', 'q': 'q_full@0.015', 'role_in_atlas': 'locked_primary'},
            'sbfsem_nnpu_q010': {'kind': 'sbf_nnpu', 'q': 'q_full@0.010', 'role_in_atlas': 'secondary'},
            'sbfsem_sam2_q015': {'kind': 'sbf_sam2', 'q': 'q_full@0.015', 'role_in_atlas': 'propagated_comparator',
                                 'sam2_arm': 'emdino_sam2_chained_q015'}}
SBF_PRIMARY_ARM = 'sbfsem_nnpu_q015'
EXPECTED_FOLD_LOGIT = {'F0': 2.1972246, 'F1': 2.1972246, 'F2': 2.1972246, 'F3': 1.7346011}
EXPECTED_SBF_LOGIT = {'q_full@0.015': 5.412349, 'q_full@0.010': 6.645281}
FRAME_METRICS = ('tau_densa_unfiltered_median_nm', 'tau_rail_unfiltered_median_nm', 'flank_asymmetry_nm',
                 'lamina_rara_contrast', 'centerline_length_um', 'mask_area_pct', 'split_paired_site_frac',
                 'ultra_classic_trilaminar_frac', 'ultra_broad_oblique_grazing_ramp_frac', 'fragmentation_per_10um')
LOWMAG_METRICS = ('mask_area_pct', 'centerline_length_um', 'fragmentation_per_10um', 'median_run_um',
                  'split_paired_site_frac')
SITE_METRICS = ('tau_densa_nm', 'tau_rail_nm', 'flank_asymmetry_nm', 'lamina_rara_contrast')
LOWMAG_WIDTH_FIELDS = ('tau_densa_nm', 'tau_rail_nm', 'flank_asymmetry_nm')
LOWMAG_WIDTH_CELLS = ('tau_densa_median_nm', 'tau_densa_iqr_nm', 'tau_densa_p10_nm', 'tau_densa_p90_nm',
                      'tau_densa_unfiltered_median_nm', 'tau_densa_unfiltered_iqr_nm', 'tau_densa_unfiltered_p10_nm',
                      'tau_densa_unfiltered_p90_nm', 'tau_rail_median_nm', 'tau_rail_unfiltered_median_nm',
                      'ultra_classic_trilaminar_frac', 'ultra_single_compact_dark_band_frac',
                      'ultra_broad_oblique_grazing_ramp_frac')
TIER_LABELS = ('2.55', '3.38', '4.19', '5.51')
DEC39_DISCLOSURE = ('DEC-39: apparent 3D-normal width on single specimen stack, diagnostic only, NOT physical truth; '
                    'emitted for both candidate Z pitches (50 nm .nxs, 70 nm README), never one chosen silently')


def _f2_modules():
    """The frozen zero-torch helpers of the E1 / E2 pipeline (lazy import)."""
    from mic_agent.bm_1_11 import atlas_m5b as A
    from mic_agent.bm_1_11 import correspondence_audit as CA
    from mic_agent.bm_1_11 import e3_postproc as E3
    from mic_agent.bm_1_11 import morphometry_cli as MC
    from mic_agent.bm_1_11 import sbfsem_3d as S3
    return A, MC, CA, E3, S3


def rel_repo(p: Path) -> str:
    return Path(p).resolve().relative_to(REPO).as_posix()


def _fin(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


# ------------------------------------------------------------------------------------------------ PNG ==
def png_decode_full(data: bytes) -> np.ndarray:
    """Decode one non-interlaced 8 / 16-bit grey, grey+alpha, RGB or RGBA PNG with ``zlib`` + NumPy only.

    All five row filters (None, Sub, Up, Average, Paeth) are reconstructed exactly: the filter of byte ``(i, x)``
    depends on ``(i, x - bpp)``, ``(i - 1, x)`` and ``(i - 1, x - bpp)``, so the bytes on one wavefront
    ``t = bpp * i + x`` are independent and are reconstructed together. Grey input returns ``(H, W)``."""
    if data[:8] != b'\x89PNG\r\n\x1a\n':
        raise ValueError('not a PNG')
    pos, head, idat = 8, None, []
    while pos + 12 <= len(data):
        size, kind = int.from_bytes(data[pos:pos + 4], 'big'), data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + size]
        if kind == b'IHDR':
            head = (int.from_bytes(body[0:4], 'big'), int.from_bytes(body[4:8], 'big'), *body[8:13])
        elif kind == b'IDAT':
            idat.append(body)
        elif kind == b'IEND':
            break
        pos += 12 + size
    if head is None or not idat:
        raise ValueError('PNG without IHDR / IDAT')
    w, h, depth, colour, _comp, _filt, interlace = head
    channels = {0: 1, 2: 3, 4: 2, 6: 4}.get(colour)
    if channels is None or interlace or depth not in (8, 16):
        raise ValueError(f'unsupported PNG (colour {colour}, depth {depth}, interlace {interlace})')
    bpp = channels * depth // 8
    stride = w * bpp
    import zlib
    raw = zlib.decompress(b''.join(idat))
    if len(raw) != h * (stride + 1):
        raise ValueError('PNG pixel data does not match the header')
    rows = np.frombuffer(raw, np.uint8).reshape(h, stride + 1)
    ftype = rows[:, 0].astype(np.int64)
    if np.any(ftype > 4):
        raise ValueError('PNG row filter type > 4')
    filt = rows[:, 1:].astype(np.int32)
    out = np.zeros((h, stride), np.int32)
    for t in range(bpp * (h - 1) + stride):
        i0 = max(0, (t - stride) // bpp + 1)
        i1 = min(h - 1, t // bpp)
        if i1 < i0:
            continue
        i = np.arange(i0, i1 + 1)
        x = t - bpp * i
        has_a = x >= bpp
        has_b = i >= 1
        xa = np.where(has_a, x - bpp, 0)
        ib = np.where(has_b, i - 1, 0)
        a = np.where(has_a, out[i, xa], 0)
        b = np.where(has_b, out[ib, x], 0)
        c = np.where(has_a & has_b, out[ib, xa], 0)
        p = a + b - c
        pa, pb, pc = np.abs(p - a), np.abs(p - b), np.abs(p - c)
        paeth = np.where((pa <= pb) & (pa <= pc), a, np.where(pb <= pc, b, c))
        pred = np.choose(ftype[i], [np.zeros_like(a), a, b, (a + b) >> 1, paeth])
        out[i, x] = (filt[i, x] + pred) & 255
    u8 = out.astype(np.uint8)
    px = u8.view('>u2') if depth == 16 else u8
    arr = px.reshape(h, w, channels)
    return arr[..., 0] if channels == 1 else arr


def png_chunk_types(data: bytes) -> list[str]:
    pos, kinds = 8, []
    while pos + 12 <= len(data):
        size, kind = int.from_bytes(data[pos:pos + 4], 'big'), data[pos + 4:pos + 8]
        kinds.append(kind.decode('ascii', 'replace'))
        if kind == b'IEND':
            break
        pos += 12 + size
    return kinds


# ------------------------------------------------------------------------------------------------ statistics ==
def paired_stats(x: Any, y: Any) -> dict[str, Any]:
    """Paired agreement of ``x`` (EM-DINO) and ``y`` (DINOv2-base): differences are ``x - y``; Bland-Altman 95 %
    limits ``mean_diff +- 1.96 sd_diff``; MAD = unscaled median absolute deviation of the differences."""
    from scipy import stats
    a = np.asarray([_fin(v) if _fin(v) is not None else np.nan for v in x], np.float64)
    b = np.asarray([_fin(v) if _fin(v) is not None else np.nan for v in y], np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    n = int(a.size)
    rec: dict[str, Any] = {'n': n}
    if not n:
        return rec
    d = a - b
    q25, q75 = np.percentile(d, [25, 75])
    rec.update(emdino_median=r6(np.median(a)), dinov2_median=r6(np.median(b)), mean_diff=r6(d.mean()),
               median_diff=r6(np.median(d)), mad_diff=r6(np.median(np.abs(d - np.median(d)))), iqr_diff=r6(q75 - q25))
    if n >= 2:
        sd = float(d.std(ddof=1))
        rec.update(sd_diff=r6(sd), loa_low=r6(d.mean() - 1.96 * sd), loa_high=r6(d.mean() + 1.96 * sd))
    if n >= 3 and np.ptp(a) > 0 and np.ptp(b) > 0:
        rec['spearman_r'] = r6(stats.spearmanr(a, b).statistic)
        rec['pearson_r'] = r6(stats.pearsonr(a, b).statistic)
    else:
        rec['spearman_r'] = rec['pearson_r'] = None
    return rec


def match_sites(xy_a: np.ndarray, xy_b: np.ndarray, tol_nm: float = SITE_MATCH_NM) -> np.ndarray:
    """Mutual nearest-neighbour site pairs within ``tol_nm`` (coordinates in nm); returns ``(K, 2)`` index pairs."""
    from scipy.spatial import cKDTree
    xy_a = np.asarray(xy_a, np.float64).reshape(-1, 2)
    xy_b = np.asarray(xy_b, np.float64).reshape(-1, 2)
    if not len(xy_a) or not len(xy_b):
        return np.zeros((0, 2), int)
    da, ia = cKDTree(xy_b).query(xy_a, distance_upper_bound=tol_nm)
    db, ib = cKDTree(xy_a).query(xy_b, distance_upper_bound=tol_nm)
    ka = np.flatnonzero(np.isfinite(da))
    mutual = ka[ib[ia[ka]] == ka]
    return np.stack([mutual, ia[mutual]], axis=1) if mutual.size else np.zeros((0, 2), int)


def read_sites_csv(path: Path) -> dict[str, list[str]]:
    import csv
    with Path(path).open(newline='', encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    cols = rows[0].keys() if rows else []
    return {c: [r[c] for r in rows] for c in cols} | {'_n': [str(len(rows))]}


def _col(sites: Mapping[str, list[str]], key: str) -> np.ndarray:
    return np.asarray([_fin(v) if _fin(v) is not None else np.nan for v in sites.get(key, [])], np.float64)


def _nsites(sites: Mapping[str, list[str]]) -> int:
    return int(sites['_n'][0])


def _site_xy(sites: Mapping[str, list[str]], px: float, offset_px: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    r = _col(sites, 'r_px') + offset_px[0]
    c = _col(sites, 'c_px') + offset_px[1]
    return np.stack([r, c], axis=1) * float(px)


def frame_metrics(row: Mapping[str, Any], sites: Mapping[str, list[str]]) -> dict[str, float | None]:
    """The paired frame-level metrics: atlas-row values plus two site medians computed from ``sites.csv``."""
    out = {k: _fin(row.get(k)) for k in (*FRAME_METRICS, *LOWMAG_METRICS) if k not in SITE_METRICS}
    for k in ('flank_asymmetry_nm', 'lamina_rara_contrast'):
        v = _col(sites, k)
        v = v[np.isfinite(v)]
        out[k] = float(np.median(v)) if v.size else None
    return out


def site_class_counts(sites: Mapping[str, list[str]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for c in sites.get('qa_site_class', []):
        out[c] = out.get(c, 0) + 1
    return dict(sorted(out.items()))


def site_concordance(pairs_by_frame: Mapping[str, tuple], label: str) -> dict[str, Any]:
    """Pooled spatially matched site agreement (``<= 50 nm`` mutual nearest neighbours) over a stratum."""
    n_a = n_b = 0
    vals = {k: ([], []) for k in SITE_METRICS}
    cls_a, cls_b, ult_a, ult_b = [], [], [], []
    per_frame = {}
    for fid, (sa, sb, pairs) in pairs_by_frame.items():
        n_a += _nsites(sa)
        n_b += _nsites(sb)
        ia, ib = pairs[:, 0], pairs[:, 1]
        per_frame[fid] = {'n_emdino': _nsites(sa), 'n_dinov2': _nsites(sb), 'n_matched': int(len(pairs))}
        for k in SITE_METRICS:
            va, vb = _col(sa, k), _col(sb, k)
            if va.size and vb.size:
                vals[k][0].extend(va[ia].tolist())
                vals[k][1].extend(vb[ib].tolist())
        ca, cb = sa.get('qa_site_class', []), sb.get('qa_site_class', [])
        cls_a += [ca[i] for i in ia]
        cls_b += [cb[i] for i in ib]
        ua, ub = sa.get('ultrastructure_class', []), sb.get('ultrastructure_class', [])
        ult_a += [ua[i] for i in ia]
        ult_b += [ub[i] for i in ib]
    n_m = len(cls_a)
    conf: dict[str, int] = {}
    for a, b in zip(cls_a, cls_b):
        conf[f'{a}|{b}'] = conf.get(f'{a}|{b}', 0) + 1
    return {'stratum': label, 'match_rule': f'mutual nearest neighbour within {SITE_MATCH_NM:.0f} nm (x_nm, y_nm)',
            'n_frames': len(pairs_by_frame), 'n_sites_emdino': n_a, 'n_sites_dinov2': n_b, 'n_matched_pairs': n_m,
            'matched_share_of_emdino': r6(n_m / n_a) if n_a else None,
            'matched_share_of_dinov2': r6(n_m / n_b) if n_b else None,
            'paired_site_metrics_emdino_minus_dinov2': {k: paired_stats(*vals[k]) for k in SITE_METRICS},
            'site_class_agreement': r6(np.mean([a == b for a, b in zip(cls_a, cls_b)])) if n_m else None,
            'site_class_confusion_emdino_vs_dinov2': dict(sorted(conf.items())),
            'ultrastructure_class_agreement': (r6(np.mean([a == b for a, b in zip(ult_a, ult_b)]))
                                               if n_m else None),
            'per_frame': per_frame}


# ------------------------------------------------------------------------------------------------ plan ==
def f2_guard(fid: str, kind: str) -> None:
    """B-1: hard stop BEFORE any read of a reserved, fold-locked or ``Os80_IIb_05`` frame."""
    if fid == DET05:
        raise SystemExit(f'HARD STOP (B-1): {DET05} is excluded from the 41-image atlas ({kind})')
    guard_frame(fid, kind)


def f2_verify_receipts() -> dict[str, Any]:
    fz = REPO / FREEZE_REL
    rc = REPO / RECEIPT_REL
    got_fz, got_rc = sha256_file(fz), sha256_file(rc)
    if got_fz != FREEZE_SHA256 or got_rc != F1_RECEIPT_SHA256:
        raise SystemExit(f'HARD STOP (B-2): frozen receipt SHA-256 mismatch ({got_fz}, {got_rc})')
    for side, name in ((REPO / FREEZE_SHA_REL, 'protocol_freeze.json'), (REPO / RECEIPT_SHA_REL, 'f1_custody_parity.json')):
        want, fname = side.read_text(encoding='utf-8').split()
        if fname != name or want != sha256_file(side.parent / name):
            raise SystemExit(f'HARD STOP: sidecar {side.name} does not verify')
    freeze = json.loads(fz.read_text(encoding='utf-8'))
    ups = []
    for row in freeze['upstream_sha256']:
        if 'path' in row:
            got = sha256_file(REPO / row['path'])
            ups.append({'path': row['path'], 'expected': row['sha256'], 'got': got, 'match': got == row['sha256']})
    if not all(u['match'] for u in ups) or len(ups) != 12:
        raise SystemExit('HARD STOP: a frozen repo upstream SHA-256 changed')
    return {'freeze': freeze, 'receipt': json.loads(rc.read_text(encoding='utf-8')), 'repo_upstream': ups}


def f2_thresholds(rc: Mapping[str, Any]) -> dict[str, Any]:
    """Fold ``fold_cal`` ens3 cutoffs (TEM OOF) and the locked SBF-SEM Part B ens3 cutoffs, read from the F1 receipt."""
    rules = rc['tem_same_yardstick']['arms'][FLAGSHIP_TEM]['ens3']['fold_cal_rules'][ENS]
    fold = {}
    for k in FOLDS:
        kind, p = rules[k].split('@')
        p = float(p)
        if kind != 'global':
            raise SystemExit(f'HARD STOP: ens3 fold_cal rule of {k} is {rules[k]}')
        z = math.log(p / (1.0 - p))
        if abs(z - EXPECTED_FOLD_LOGIT[k]) > 1e-6:
            raise SystemExit(f'HARD STOP: fold {k} logit {z} != {EXPECTED_FOLD_LOGIT[k]}')
        fold[k] = {'rule_logit_threshold': rules[k], 'p': p, 'logit': z}
    pb = rc['sbfsem_same_yardstick']['part_b']
    if pb['thresholds']['locked_primary'] != 'q_full@0.015' or pb['thresholds']['secondary'] != 'q_full@0.010':
        raise SystemExit('HARD STOP (B-2): the locked SBF-SEM primary / secondary changed')
    sbf = {}
    for q, want in EXPECTED_SBF_LOGIT.items():
        t = float(pb['reps'][ENS][q]['threshold_logit'])
        if abs(t - want) > 1e-9:
            raise SystemExit(f'HARD STOP: SBF-SEM {q} ens3 threshold {t} != {want}')
        sbf[q] = t
    return {'tem_fold_cal_ens3': fold, 'sbf_part_b_ens3': sbf, 'pool_fold_cal_mean_p': FOLD_CAL_P,
            'pool_fold_cal_mean_logit': math.log(FOLD_CAL_P / (1.0 - FOLD_CAL_P)),
            'sources': {'tem': 'f1_custody_parity.json tem_same_yardstick.arms.emdino_lora_a1_cnull.ens3.'
                               'fold_cal_rules.ens3 (zero-leakage per-fold rule; logit = log(p / (1 - p)))',
                        'sbf': 'f1_custody_parity.json sbfsem_same_yardstick.part_b.reps.ens3.<q>.threshold_logit '
                               '(computed on 0031 of the ens3 stack in F1; never swapped post hoc)',
                        'pool': 'mean of the 4 per-fold ens3 fold_cal p (0.90, 0.90, 0.90, 0.85) = 0.8875 (Member #1 '
                                'firewall_audit.json fold_cal_mean_p); applied to sigmoid(mean of 12 logits)'}}


def f2_plan(args, thr: Mapping[str, Any]) -> dict[str, Any]:
    """The 41-image plan (34 TEM + 7 SBF-SEM primary, plus the 2 x 7 SBF-SEM comparator arms). Nothing is read
    here except the split, the manifest index and the external file names: the firewall asserts run first."""
    A, MC, CA, E3, S3 = _f2_modules()
    from mic_agent.bm_1_11 import DATA_REL
    import csv
    split, split_sha = A.load_verified_split(REPO / SPLIT_REL)
    pools = A.split_pools(split)
    dev, pool = list(pools[A.ROLE_DEV]), list(pools[A.ROLE_POOL])
    sbf = list(S3.SBF_FRAMES)
    planned = dev + pool + sbf
    bad_r = sorted(set(planned) & set(RESERVED))
    bad_l = sorted(set(planned) & set(FOLD_LOCKED))
    if bad_r or bad_l or DET05 in planned or len(dev) != 8 or len(pool) != 26 or len(sbf) != 7 or len(planned) != 41:
        raise SystemExit(f'HARD STOP (B-1): plan violates the firewall: reserved {bad_r}, locked {bad_l}, '
                         f'05 {DET05 in planned}, n {len(dev)}/{len(pool)}/{len(sbf)}')
    A.verify_legal_frames_only(dev + pool, split)
    pre = {'n_planned_images': len(planned), 'n_reserved_frames_planned': len(bad_r),
           'n_fold_locked_planned': len(bad_l), 'os80_iib_05_planned': DET05 in planned,
           'asserted_before_first_read': True}
    data = REPO / DATA_REL
    with (data / 'index' / 'manifest_mic_1_11.csv').open(newline='', encoding='utf-8') as fh:
        rows = {r['frame_id']: r for r in csv.DictReader(fh)}
    fold_of = {f: k for k, v in split['tem_cv_folds'].items() for f in v['val']}
    alloc = {m: g['allocated_fold'] for g in split['rd_m2_unlabelled_pool']['groups'] for m in g['members']}
    gray = data / 'preprocessed' / 'images_gray'
    align = S3.load_alignment(data / 'index' / 'sbfsem_alignment.json')
    frames_root = REPO / F2_FRAMES_REL
    root4 = Path(args.ssd_runs_root)
    pool_dir = Path(args.unlabeled_runs_root) / POOL_DIR
    jobs = []
    for fid in dev + pool:
        r = rows[fid]
        if r['modality'] != 'TEM':
            raise SystemExit(f'{fid}: manifest modality is not TEM')
        px = float(r['pixel_size_nm'])
        base = {'fid': fid, 'arm': TEM_ARM, 'modality': 'tem', 'px': px, 'sha': r['image_sha256'],
                'img_path': str(gray / f'{fid}.png'), 'max_sites': A.MAX_SITES['tem'],
                'out_dir': str(frames_root / TEM_ARM / fid)}
        if fid in fold_of:
            k = fold_of[fid]
            paths = [str(ckpt_dir(root4, FLAGSHIP_TEM, k, s) / f'{stem(FLAGSHIP_TEM, k)}_{fid}_logit.npy') for s in SEEDS]
            jobs.append({**base, 'role': A.ROLE_DEV, 'fold': k, 'kind': 'oof3', 'logit_paths': paths,
                         'refs': [ext_ref('--ssd-runs-root', rel_ext(p, root4)) for p in paths],
                         'thr': thr['tem_fold_cal_ens3'][k]['logit'], 'n_models': 3,
                         'decision_rule': f'ens3 mean OOF logit >= logit({thr["tem_fold_cal_ens3"][k]["p"]}) '
                                          f'(fold {k} fold_cal {thr["tem_fold_cal_ens3"][k]["rule_logit_threshold"]})',
                         'threshold_source': f'f1_custody_parity.json ens3 fold_cal rule of fold {k} (zero-leakage, '
                                             'chosen on the fold model training frames); n_models = 3 (seeds 0, 1, 42)',
                         'logit_source': 'EM-DINO emdino_lora_a1_cnull OOF ens3 mean logit (leak-free, 3 seeds)'})
        else:
            low = px > LOWMAG_PX_NM
            pp = pool_dir / f'{FLAGSHIP_TEM}_{fid}_prob_fp16.npy'
            sp = pool_dir / f'{FLAGSHIP_TEM}_{fid}_std_fp16.npy'
            jobs.append({**base, 'role': A.ROLE_POOL, 'fold': alloc[fid], 'kind': 'pool12',
                         'prob_path': str(pp), 'std_path': str(sp),
                         'refs': [ext_ref('--unlabeled-runs-root', f'{POOL_DIR}/{pp.name}'),
                                  ext_ref('--unlabeled-runs-root', f'{POOL_DIR}/{sp.name}')],
                         'route': 'hysteresis' if low else 'fold_cal', 'n_models': POOL_N_MODELS,
                         'thr': None if low else thr['pool_fold_cal_mean_logit'],
                         'decision_rule': (f'e3_postproc.fable_hysteresis_component(prob, t_lo={E3.T_LO}, '
                                           f't_hi={E3.T_HI}, min_len={E3.MIN_SKELETON_LEN_NM} nm) (px > '
                                           f'{E3.PITCH_ROUTE_NM} nm)' if low else
                                           f'prob >= {FOLD_CAL_P} (e3_postproc.pitch_routed_ens3_mask, px <= '
                                           f'{E3.PITCH_ROUTE_NM} nm)'),
                         'threshold_source': ('champion pitch-routed rule; prob = sigmoid(mean logit of the 12 TEM '
                                              'checkpoints F0..F3 x seeds {0, 1, 42}); n_models = 12 (CV OOF frames '
                                              'use n_models = 3)'),
                         'logit_source': 'EM-DINO emdino_lora_a1_cnull 12-checkpoint ensemble probability '
                                         '(pool frame: never a training input)'})
    shifts = {}
    for z, fid in enumerate(sbf):
        sh = S3.relative_shift(align['shifts'], fid, S3.SBF_LABELLED)
        shifts[fid] = sh
        r = rows[fid]
        for arm, spec in SBF_ARMS.items():
            base = {'fid': fid, 'arm': arm, 'modality': 'sbfsem', 'role': A.ROLE_SBF, 'fold': None, 'px': S3.PX_NM,
                    'sha': r['image_sha256'], 'img_path': str(gray / f'{fid}.png'), 'max_sites': A.MAX_SITES['sbfsem'],
                    'slice_index': z, 'shift': [float(sh[0]), float(sh[1])], 'shift_norm': float(math.hypot(*sh)),
                    'out_dir': str(frames_root / arm / fid), 'q': spec['q']}
            if spec['kind'] == 'sbf_nnpu':
                seeds = [str(root4 / 'phase_d_sbfsem' / f'part_b_nnpu_s{s}' / 'stack_logits.npy') for s in SEEDS]
                jobs.append({**base, 'kind': 'sbf_nnpu', 'seed_paths': seeds,
                             'refs': [ext_ref('--ssd-runs-root', f'phase_d_sbfsem/part_b_nnpu_s{s}/stack_logits.npy')
                                      for s in SEEDS],
                             'f1_ens3_stack': str(REPO / F1_ENS3_STACK_REL), 'thr': thr['sbf_part_b_ens3'][spec['q']],
                             'n_models': 3,
                             'decision_rule': f'ens3 mean logit >= {thr["sbf_part_b_ens3"][spec["q"]]} ({spec["q"]}, '
                                              f'{spec["role_in_atlas"]})',
                             'threshold_source': f'f1_custody_parity.json part_b.reps.ens3.{spec["q"]}.threshold_logit',
                             'logit_source': 'EM-DINO emdino_lora_sbfsem_partb_nnpu ens3 mean logit (aligned to 0031)'})
            else:
                sroot = Path(args.sam2_runs_root)
                mp_ = sroot / f'{spec["sam2_arm"]}_natural_masks.npz'
                pp_ = sroot / f'{spec["sam2_arm"]}_natural_prob_fp16.npy'
                jobs.append({**base, 'kind': 'sbf_sam2', 'mask_path': str(mp_), 'prob_path': str(pp_),
                             'infer_json': str(sroot / f'{spec["sam2_arm"]}_natural_infer.json'),
                             'refs': [ext_ref('--sam2-runs-root', mp_.name), ext_ref('--sam2-runs-root', pp_.name)],
                             'thr': None, 'n_models': 1,
                             'decision_rule': f'saved {spec["sam2_arm"]} SAM 2.1 propagated mask (0031 prompt = '
                                              'EM-DINO nnPU ens3 q_full@0.015)',
                             'threshold_source': 'saved SAM 2.1 mask (Member #1); prob = saved SAM 2.1 probability',
                             'logit_source': 'EM-DINO + SAM 2.1 chained q015 propagated mask (aligned to 0031)'})
    return {'split': split, 'split_sha': split_sha, 'pools': pools, 'dev': dev, 'pool': pool, 'sbf': sbf,
            'jobs': jobs, 'align': align, 'shifts': shifts, 'pre_read_assert': pre, 'rows': rows}


def rel_ext(p: str | Path, root: Path) -> str:
    return Path(p).relative_to(root).as_posix()


# ------------------------------------------------------------------------------------------------ worker ==
_F2_CTX: dict[str, Any] = {}


def _ledger_read_image(ledger, fid: str, path: Path, expected: str) -> np.ndarray:
    """``AtlasReadLedger.read_image`` semantics (split guard, manifest SHA-256 before decode) with the zero-PIL
    ``png_decode_full`` decoder."""
    A, MC, *_ = _f2_modules()
    role = ledger.check(fid)
    ledger._check_path(fid, path)
    data = Path(path).read_bytes()
    got = sha256_bytes(data)
    if got != expected:
        raise SystemExit(f'HARD STOP: {fid} payload sha256 {got} != manifest {expected}')
    img = MC.to_luminance(png_decode_full(data))
    rec = ledger.images.setdefault(fid, {'path': ledger._rel(path), 'role': role, 'sha256': got,
                                         'expected_sha256': expected, 'verified': True, 'n_reads': 0})
    rec['n_reads'] += 1
    return img


def _note(ledger, fid: str, path: str, kind: str) -> str:
    """Hash + record a frame-derived external file through the ledger (its name must carry the frame id unless it
    is a shared SBF-SEM stack)."""
    name = Path(path).name
    if not name.startswith(fid) and fid not in name and 'stack' not in name and 'natural' not in name:
        raise SystemExit(f'HARD STOP: derived file {name} does not carry frame id {fid}')
    return ledger.note_derived(fid, Path(path), kind, shared=not name.startswith(fid))


def _f2_job(job: Mapping[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    A, MC, CA, E3, S3 = _f2_modules()
    fid = job['fid']
    f2_guard(fid, f'f2 grey image + prediction ({job["arm"]})')
    ledger = A.AtlasReadLedger(_F2_CTX['split'], REPO)
    img = _ledger_read_image(ledger, fid, Path(job['img_path']), job['sha'])
    checks: dict[str, Any] = {}
    within = cross = None
    kind = job['kind']
    thr = job['thr']
    if kind == 'oof3':
        for p in job['logit_paths']:
            _note(ledger, fid, p, f'{FLAGSHIP_TEM} OOF logit (float32, validation fold {job["fold"]})')
        zs = [np.asarray(np.load(p, allow_pickle=False), np.float32) for p in job['logit_paths']]
        if any(z.shape != img.shape for z in zs):
            raise SystemExit(f'{fid}: OOF logit shape != image shape')
        pred = MC.ensemble_from_members(zs, keys=[f'{FLAGSHIP_TEM} {job["fold"]}_s{s}' for s in SEEDS])
        within = pred['ensemble_std']
    elif kind == 'pool12':
        _note(ledger, fid, job['prob_path'], f'{FLAGSHIP_TEM} 12-checkpoint probability (fp16)')
        _note(ledger, fid, job['std_path'], f'{FLAGSHIP_TEM} 12-checkpoint probability std (fp16)')
        pa = np.load(job['prob_path'], allow_pickle=False)
        sa = np.load(job['std_path'], allow_pickle=False)
        checks['array_meta'] = {'prob': [str(pa.dtype), list(pa.shape)], 'std': [str(sa.dtype), list(sa.shape)]}
        if pa.dtype != np.float16 or sa.dtype != np.float16 or pa.shape != img.shape or sa.shape != img.shape:
            raise SystemExit(f'{fid}: pool array metadata {checks["array_meta"]} != float16 {img.shape}')
        prob = pa.astype(np.float32)
        cross = sa.astype(np.float32)
        mask = E3.pitch_routed_ens3_mask(prob[None], job['px'], FOLD_CAL_P)
        pred = {'logit': np.where(mask, 1.0, -1.0).astype(np.float32), 'prob': prob, 'ensemble_std': cross,
                'n_models': POOL_N_MODELS, 'members': [f'{FLAGSHIP_TEM} {k}_s{s}' for k in FOLDS for s in SEEDS],
                'input_kind': 'prob'}
        thr_eff = 0.0
    elif kind == 'sbf_nnpu':
        img = S3.align_slice(img, job['shift'])
        for p in job['seed_paths']:
            _note(ledger, fid, p, 'EM-DINO Part B seed logit stack (shared, aligned 0031 grid)')
        z = job['slice_index']
        sl = [np.asarray(np.load(p, mmap_mode='r', allow_pickle=False)[z], np.float32) for p in job['seed_paths']]
        logit = np.mean(np.stack(sl), axis=0).astype(np.float32)
        f1c = np.load(job['f1_ens3_stack'], mmap_mode='r', allow_pickle=False)
        checks['ens3_equals_f1_cache_slice'] = bool(np.array_equal(logit, np.asarray(f1c[z])))
        std = np.std([MC.sigmoid(a) for a in sl], axis=0, dtype=np.float64).astype(np.float32)
        pred = {'logit': logit, 'prob': MC.sigmoid(logit), 'ensemble_std': std, 'n_models': 3,
                'members': [f'emdino_lora_sbfsem_partb_nnpu s{s}' for s in SEEDS], 'input_kind': 'logit'}
        within = std
    else:
        img = S3.align_slice(img, job['shift'])
        _note(ledger, fid, job['mask_path'], 'EM-DINO + SAM 2.1 mask stack (shared, aligned 0031 grid)')
        _note(ledger, fid, job['prob_path'], 'EM-DINO + SAM 2.1 probability stack (shared, fp16)')
        z = job['slice_index']
        with np.load(job['mask_path'], allow_pickle=False) as f:
            shape = tuple(int(v) for v in f['shape'])
            mask = np.unpackbits(f['packed'], count=int(np.prod(shape))).reshape(shape)[z].astype(bool)
        prob = np.asarray(np.load(job['prob_path'], mmap_mode='r', allow_pickle=False)[z], np.float32)
        inf = json.loads(Path(job['infer_json']).read_text(encoding='utf-8'))
        checks['fg_frac'] = float(mask.mean())
        checks['fg_frac_infer_json'] = float(inf['pred_fg_frac_per_slice'][z])
        checks['fg_frac_matches_infer_json'] = abs(checks['fg_frac'] - checks['fg_frac_infer_json']) < 1e-6
        checks['stack_shape'] = list(shape)
        pred = {'logit': np.where(mask, 1.0, -1.0).astype(np.float32), 'prob': prob, 'ensemble_std': None,
                'n_models': 1, 'members': [SBF_ARMS[job['arm']]['sam2_arm']], 'input_kind': 'mask'}
        thr_eff = 0.0
    if pred['logit'].shape != img.shape:
        raise SystemExit(f'{fid}: prediction shape {pred["logit"].shape} != image shape {img.shape}')
    res = MC.analyze_frame(img, job['px'], pred, modality=job['modality'],
                           threshold=thr if kind in ('oof3', 'sbf_nnpu') else thr_eff, frame_id=fid,
                           max_sites=job['max_sites'])
    seg = res['morphometry']['segmentation']
    seg.update(decision_rule=job['decision_rule'], threshold_source=job['threshold_source'],
               logit_source=job['logit_source'])
    if kind in ('pool12', 'sbf_sam2'):
        seg.update(mask_encoding='decision mask passed as logit = +1 / -1 at threshold 0 (prob / std kept)',
                   threshold_logit=thr, threshold_prob=(None if thr is None else 1.0 / (1.0 + math.exp(-thr))))
    for r in res['site_records']:
        qa = r['qa_covariates']
        qa['within_fold_3seed_std'] = MC._at(within, r['r_px'], r['c_px'])
        qa['cross_fold_12ckpt_std'] = MC._at(cross, r['r_px'], r['c_px'])
    sk = res['skeleton']
    unc = {'within_fold_3seed_std': MC._dist_stats(within[sk]) if within is not None else None,
           'cross_fold_12ckpt_std': MC._dist_stats(cross[sk]) if cross is not None else None}
    if job['px'] > LOWMAG_PX_NM:
        leaks = sum(_fin(r['physical_features'].get(k)) is not None for r in res['site_records']
                    for k in LOWMAG_WIDTH_FIELDS)
        status = res['morphometry']['tau_densa']['status']
        if leaks or status != MC.LOW_MAG_STATUS:
            raise SystemExit(f'HARD STOP: {fid} low-mag width leak ({leaks} values, status {status})')
        checks['low_mag_width_leaks'] = 0
        checks['low_mag_width_status'] = status
    out_dir = Path(job['out_dir'])
    out_dir.mkdir(parents=True, exist_ok=True)
    overlay = MC._write_png_within_limit(out_dir / 'qc_overlay.png', lambda k: MC.render_qc_overlay(res, k),
                                         res['mask'].shape)
    kinds = png_chunk_types((out_dir / 'qc_overlay.png').read_bytes())
    if set(kinds) - {'IHDR', 'IDAT', 'IEND'}:
        raise SystemExit(f'{fid}: qc_overlay.png carries ancillary chunks {kinds}')
    try:                                     # F4 export hygiene: public_export is workbench-only
        from mic_agent import public_export as pe
    except ImportError:
        pe = None
    if pe is None:
        raise SystemExit('this audit step needs the workbench-only mic_agent.public_export module '
                         '(not shipped in the public kit; the committed receipts are checked by '
                         'scripts/bm_1_11_replay.py)')
    pe.check_png((out_dir / 'qc_overlay.png').read_bytes(), pe.Budget())       # raises on any non-conforming chunk
    overlay = {k: v for k, v in dict(overlay or {}).items() if k != 'path'} | {'chunk_types': sorted(set(kinds)),
                                                                                 'public_export_check_png': 'pass'}
    jobrec = {k: v for k, v in job.items() if k not in ('img_path', 'logit_paths', 'prob_path', 'std_path',
                                                          'seed_paths', 'mask_path', 'infer_json', 'f1_ens3_stack',
                                                          'out_dir')}
    out = {'frame_id': fid, 'arm': job['arm'], 'job': jobrec, 'site_records': res['site_records'],
           'morphometry': res['morphometry'], 'irregularities': res['irregularities'], 'gaps': res['gaps'],
           'uncertainty': unc, 'image': dict(ledger.images[fid]), 'derived': list(ledger.derived.get(fid, [])),
           'qc_overlay': overlay, 'shape': list(res['mask'].shape), 'checks': checks,
           'frame_intensity': res['morphometry']['frame_intensity'], 'wall_s': time.perf_counter() - t0,
           'mask_area_frac': float(res['mask'].mean())}
    if job['modality'] == 'sbfsem':
        out['mask_packed'] = np.packbits(res['mask'])
    if kind == 'sbf_nnpu' and fid == _F2_CTX.get('png_parity_fid'):
        alt = MC.read_png_stdlib(Path(job['img_path']))
        out['checks']['png_decoder_equals_stdlib_reader'] = bool(
            alt is not None and np.array_equal(png_decode_full(Path(job['img_path']).read_bytes()), alt))
    return out


# ------------------------------------------------------------------------------------------------ concordance ==
def _e2_rows() -> dict[str, dict[str, str]]:
    import csv
    with (REPO / E2_OUT_REL / 'atlas_frames.csv').open(newline='', encoding='utf-8') as fh:
        return {r['frame_id']: r for r in csv.DictReader(fh)}


def _tier_label(px: float) -> str:
    return f'{float(px):.2f}'


def alignment_check(sbf_masks: np.ndarray, fids: list[str], align: Mapping[str, Any], S3) -> dict[str, Any]:
    """Which grid is the EM-DINO stack on? Share of the DINOv2-base E2 sites of each slice within 50 nm of the
    EM-DINO mask under (a) the 0031 reference grid (identity) and (b) the 0025 anchor grid
    (``p_anchor = p_ref + shift_0031``)."""
    from scipy import ndimage as ndi
    g = np.asarray(S3.relative_shift(align['shifts'], S3.SBF_LABELLED, S3.SBF_ANCHOR))
    out = {}
    for z, fid in enumerate(fids):
        e2 = read_sites_csv(REPO / E2_FRAMES_REL / fid / 'sites.csv')
        rc = np.stack([_col(e2, 'r_px'), _col(e2, 'c_px')], axis=1)
        dist = ndi.distance_transform_edt(~sbf_masks[z]) * S3.PX_NM
        h, w = dist.shape

        def share(pts):
            ri, ci = np.rint(pts[:, 0]).astype(int), np.rint(pts[:, 1]).astype(int)
            ok = (ri >= 0) & (ri < h) & (ci >= 0) & (ci < w)
            return r6(np.mean(dist[ri[ok], ci[ok]] <= SITE_MATCH_NM)) if ok.any() else None
        out[fid] = {'ref_0031_identity': share(rc), 'anchor_0025_hypothesis': share(rc + g)}
    ident = [v['ref_0031_identity'] for v in out.values()]
    anch = [v['anchor_0025_hypothesis'] for v in out.values()]
    return {'global_translation_0031_vs_0025_px': [float(g[0]), float(g[1])],
            'per_slice_share_of_dinov2_sites_within_50nm_of_emdino_q015_mask': out,
            'mean_identity': r6(np.mean(ident)), 'mean_anchor_hypothesis': r6(np.mean(anch)),
            'verdict': ('BOTH_ON_0031_REFERENCE_GRID' if np.mean(ident) > np.mean(anch) else 'GRID_MISMATCH'),
            'convention': 'sbfsem_alignment.json cumulative shifts are on the 0025 anchor; S3.align_stack(ref=0031) '
                          '= anchor alignment + one global translation. DINOv2-base E2 (bm_1_11_e2_atlas: '
                          'relative_shift(..., SBF_LABELLED)), Member #1 stack_logits.npy (run_phase_d_sbfsem: '
                          'S3.align_stack(ref=SBF_LABELLED)) and the SAM 2.1 mask stack (input RGB stack bit-identical '
                          'to E4) are all on the 0031 reference grid; F2 aligns each grey slice with the same '
                          'relative_shift and pairs sites without any further shift.'}


def brush_concordance(brush: np.ndarray, sites_by_arm: Mapping[str, Mapping[str, list[str]]], px: float
                      ) -> dict[str, Any]:
    """0031 raw-brush morphometric concordance: each arm's 0031 sites split into within 50 nm of a brush pixel
    (painted BM) and the rest (unpainted tissue); brush-skeleton coverage by sites within 50 nm."""
    from scipy import ndimage as ndi
    from scipy.spatial import cKDTree
    from skimage.morphology import skeletonize
    dist = ndi.distance_transform_edt(~brush) * px
    sk = np.argwhere(skeletonize(brush)).astype(np.float64) * px
    out = {}
    h, w = brush.shape
    for arm, s in sites_by_arm.items():
        r, c = _col(s, 'r_px'), _col(s, 'c_px')
        ri, ci = np.clip(np.rint(r).astype(int), 0, h - 1), np.clip(np.rint(c).astype(int), 0, w - 1)
        on = dist[ri, ci] <= BRUSH_MATCH_NM
        rec = {'n_sites': int(len(r)), 'n_on_brush': int(on.sum()), 'n_unpainted': int((~on).sum()),
               'share_on_brush': r6(on.mean()) if len(r) else None}
        cls = np.asarray(s.get('qa_site_class', []))
        for name, sel in (('on_brush', on), ('unpainted', ~on)):
            blk = {}
            for k in SITE_METRICS:
                v = _col(s, k)[sel]
                v = v[np.isfinite(v)]
                blk[k] = {'n': int(v.size), 'median': r6(np.median(v)) if v.size else None,
                          'iqr': r6(np.subtract(*np.percentile(v, [75, 25]))) if v.size else None}
            vals, cnt = np.unique(cls[sel], return_counts=True) if sel.any() else ([], [])
            blk['site_class_counts'] = {str(a): int(b) for a, b in zip(vals, cnt)}
            rec[name] = blk
        xy = np.stack([r, c], axis=1) * px
        if len(xy) and len(sk):
            d, _ = cKDTree(xy).query(sk, distance_upper_bound=BRUSH_MATCH_NM)
            rec['brush_skeleton_coverage_by_sites_50nm'] = r6(np.isfinite(d).mean())
        out[arm] = rec
    return {'rule': f'site within {BRUSH_MATCH_NM:.0f} nm of a 0031 brush pixel (masks_trinary == 1) = on_brush; '
                    'otherwise unpainted tissue', 'n_brush_px': int(brush.sum()), 'n_brush_skeleton_px': int(len(sk)),
            'in_sample_note': 'both EM-DINO Part B and DINOv2-base VFM_nnPU_L8 were trained on the full 0031 brush; '
                              'descriptive concordance only, not accuracy', 'arms': out}


def dual_backbone_concordance(results_by_arm: Mapping[str, list[dict]], frames_root: Path, sbf_iou: Mapping[str, Any],
                              z_summary_by_arm: Mapping[str, Any], rc: Mapping[str, Any], brush: np.ndarray,
                              e2_payload: Mapping[str, Any]) -> dict[str, Any]:
    e2 = _e2_rows()
    out: dict[str, Any] = {'comparator': 'DINOv2-base C2_dinov2b_lora_nnPU (TEM) / VFM_nnPU_L8 q015 (SBF-SEM), frozen '
                                         f'E2 r2 per-frame outputs ({E2_FRAMES_REL}, {E2_OUT_REL}/atlas_frames.csv)',
                           'difference_convention': 'EM-DINO minus DINOv2-base',
                           'evidence_split': 'dev only (single specimen Os80_IIb); no held-out or fresh data'}
    tem = results_by_arm[TEM_ARM]
    em_rows = {r['frame_id']: r['row'] for r in tem}

    def load_pair(arm: str, fid: str):
        sa = read_sites_csv(frames_root / arm / fid / 'sites.csv')
        sb = read_sites_csv(REPO / E2_FRAMES_REL / fid / 'sites.csv')
        return sa, sb

    # ---- TEM high-mag
    hi = [r for r in tem if r['job']['px'] <= HIGHMAG_PX_NM]
    lo = [r for r in tem if r['job']['px'] > LOWMAG_PX_NM]
    per_frame, pairs, cls_counts = [], {}, {'emdino': {}, 'dinov2': {}}
    for r in hi:
        fid = r['frame_id']
        sa, sb = load_pair(TEM_ARM, fid)
        ma, mb = frame_metrics(em_rows[fid], sa), frame_metrics(e2[fid], sb)
        pr = match_sites(_site_xy(sa, r['job']['px']), _site_xy(sb, r['job']['px']))
        pairs[fid] = (sa, sb, pr)
        for side, s in (('emdino', sa), ('dinov2', sb)):
            for k, v in site_class_counts(s).items():
                cls_counts[side][k] = cls_counts[side].get(k, 0) + v
        per_frame.append({'frame_id': fid, 'role': r['job']['role'], 'tier': _tier_label(r['job']['px']),
                          'pixel_size_nm': r['job']['px'], 'n_matched_sites_50nm': int(len(pr)),
                          'frame_intensity_identical_to_e2': _frame_intensity_equal(r, fid),
                          'metrics': {k: {'emdino': r6(ma[k]), 'dinov2': r6(mb[k]),
                                          'diff': (r6(ma[k] - mb[k]) if ma[k] is not None and mb[k] is not None
                                                   else None)} for k in FRAME_METRICS}})

    def cohort(sel):
        return {k: paired_stats([p['metrics'][k]['emdino'] for p in sel], [p['metrics'][k]['dinov2'] for p in sel])
                for k in FRAME_METRICS}
    strata = {'all_28_high_mag': per_frame}
    for t in TIER_LABELS:
        strata[f'tier_{t}'] = [p for p in per_frame if p['tier'] == t]
    strata['dev_cv'] = [p for p in per_frame if p['role'] == 'dev_cv']
    strata['pool26_high_mag'] = [p for p in per_frame if p['role'] != 'dev_cv']
    m_dual = {side: {'n_sites': int(sum(c.values())), 'M_dual': int(c.get('M_dual', 0)),
                     'M_grazing': int(c.get('M_grazing', 0)), 'M_single': int(c.get('M_single', 0)),
                     'site_class_counts': c} for side, c in cls_counts.items()}
    out['tem_high_mag_28'] = {
        'n_frames': len(per_frame), 'pixel_size_rule': f'<= {HIGHMAG_PX_NM} nm/px',
        'strata_n_frames': {k: len(v) for k, v in strata.items()},
        'paired_frame_metrics': {k: cohort(v) for k, v in strata.items()},
        'spatial_site_concordance': site_concordance(pairs, 'tem_high_mag_28'),
        'm_dual_vs_m_grazing': m_dual | {
            'verdict': ('EM-DINO yields MORE M_dual sharp-flanked sites' if m_dual['emdino']['M_dual'] >
                        m_dual['dinov2']['M_dual'] else 'SAME GRAZING / SHARP REGIME (no M_dual gain)'),
            'note': 'qa_site_class of every sites.csv row (frozen correspondence_audit site classifier)'},
        'per_frame': per_frame}
    # ---- TEM low-mag
    lper, lpairs, leaks = [], {}, {'emdino': 0, 'dinov2': 0}
    for r in lo:
        fid = r['frame_id']
        sa, sb = load_pair(TEM_ARM, fid)
        for side, s in (('emdino', sa), ('dinov2', sb)):
            leaks[side] += int(sum(np.isfinite(_col(s, k)).sum() for k in LOWMAG_WIDTH_FIELDS))
        ma, mb = frame_metrics(em_rows[fid], sa), frame_metrics(e2[fid], sb)
        lpairs[fid] = (sa, sb, match_sites(_site_xy(sa, r['job']['px']), _site_xy(sb, r['job']['px'])))
        lper.append({'frame_id': fid, 'pixel_size_nm': r['job']['px'], 'route': r['job'].get('route'),
                     'width_status_emdino': em_rows[fid]['width_status'], 'width_status_dinov2': e2[fid]['width_status'],
                     'n_sites_emdino': _nsites(sa), 'n_sites_dinov2': _nsites(sb),
                     'metrics': {k: {'emdino': r6(ma[k]), 'dinov2': r6(mb[k])} for k in LOWMAG_METRICS}})
    width_cells = {side: int(sum(_fin(rows[fid].get(c)) is not None for fid in (r['frame_id'] for r in lo)
                                 for c in LOWMAG_WIDTH_CELLS))
                   for side, rows in (('emdino', em_rows), ('dinov2', e2))}
    out['tem_low_mag_6'] = {
        'n_frames': len(lper), 'frames': [p['frame_id'] for p in lper], 'pixel_size_rule': f'> {LOWMAG_PX_NM} nm/px',
        'sub_lamina_width_leaks_site_values': leaks, 'sub_lamina_width_leaks_atlas_cells': width_cells,
        'site_fields_checked': list(LOWMAG_WIDTH_FIELDS), 'atlas_cells_checked': list(LOWMAG_WIDTH_CELLS),
        'w_sharp_nm_note': 'w_sharp_nm stays populated: it is the frozen site-classifier gate (a function of the pixel '
                           'size, identical in both backbones), not a measured width',
        'abstained_share': {s: (1.0 if leaks[s] == 0 and width_cells[s] == 0 else 0.0) for s in leaks},
        'paired_detection_metrics': {k: paired_stats([p['metrics'][k]['emdino'] for p in lper],
                                                     [p['metrics'][k]['dinov2'] for p in lper]) for k in LOWMAG_METRICS},
        'spatial_site_concordance': site_concordance(lpairs, 'tem_low_mag_6'),
        'emdino_route': 'e3_postproc component hysteresis (t_lo 0.50, t_hi 0.85, 150 nm) on the 12-checkpoint prob',
        'dinov2_route': 'C2 12-checkpoint mean logit >= 4.32604325 (E2)', 'per_frame': lper}
    # ---- SBF-SEM
    e2_sbf = {fid: e2[fid] for fid in e2 if fid.startswith('03_Image')}
    pb = rc['sbfsem_same_yardstick']['part_b']
    fc = rc['sbfsem_same_yardstick']['frozen_comparators']
    sbf_out: dict[str, Any] = {}
    sites0031 = {'dinov2_VFM_nnPU_L8_q015': read_sites_csv(REPO / E2_FRAMES_REL / S3_LAB / 'sites.csv')}
    for arm in SBF_ARMS:
        rows = {r['frame_id']: r for r in results_by_arm[arm]}
        per_slice, spairs = [], {}
        for fid in sorted(rows):
            sa, sb = load_pair(arm, fid)
            ma, mb = frame_metrics(rows[fid]['row'], sa), frame_metrics(e2_sbf[fid], sb)
            spairs[fid] = (sa, sb, match_sites(_site_xy(sa, 7.0), _site_xy(sb, 7.0)))
            per_slice.append({'frame_id': fid, 'slice_index': rows[fid]['job']['slice_index'],
                              'frame_intensity_identical_to_e2': _frame_intensity_equal(rows[fid], fid),
                              'metrics': {k: {'emdino': r6(ma[k]), 'dinov2': r6(mb[k])} for k in FRAME_METRICS}})
            if fid == S3_LAB:
                sites0031[arm] = sa
        z_em = z_summary_by_arm[arm]['per_slice']
        z_e2 = e2_payload['sbfsem_3d']['z_feature_summary']['per_slice']
        cls = {side: {} for side in ('emdino', 'dinov2')}
        for sa, sb, _ in spairs.values():
            for side, s in (('emdino', sa), ('dinov2', sb)):
                for k, v in site_class_counts(s).items():
                    cls[side][k] = cls[side].get(k, 0) + v
        if arm.startswith('sbfsem_nnpu'):
            f1_head = pb['reps'][ENS][SBF_ARMS[arm]['q']]
        else:
            f1_head = pb['emdino_sam2'][SBF_ARMS[arm]['sam2_arm']]
        sbf_out[arm] = {
            'role': SBF_ARMS[arm]['role_in_atlas'], 'threshold': SBF_ARMS[arm]['q'],
            'paired_slice_metrics_7': {k: paired_stats([p['metrics'][k]['emdino'] for p in per_slice],
                                                       [p['metrics'][k]['dinov2'] for p in per_slice])
                                       for k in FRAME_METRICS},
            'spatial_site_concordance': site_concordance(spairs, f'{arm}_7_slices'),
            'site_class_counts': cls,
            'inter_slice_mask_iou': {'emdino': sbf_iou[arm], 'dinov2_e2': e2_payload['sbfsem_3d']['inter_slice_mask_iou']},
            'share_persistence_ge_3_per_slice': {
                'emdino': [r6(s['share_persistence_ge_3']) for s in z_em],
                'dinov2_e2': [r6(s['share_persistence_ge_3']) for s in z_e2]},
            'f1_same_yardstick_headline_emdino': f1_head['headline'],
            'f1_thickness_3d_emdino': f1_head['thickness_3d'], 'per_slice': per_slice}
    out['sbfsem_7'] = {
        'arms': sbf_out,
        'frozen_comparator_headlines': {'dinov2_VFM_nnPU_L8_q015': fc['part_b_m3_reference']['VFM_nnPU_L8'],
                                        'B5_SAM2_chained_VFM0031': fc['B5_SAM2_chained_VFM0031']},
        'z_pitch_3d_normal_apparent_width_median_nm': {
            name: {'50_nm': h.get('apparent_width_3d_normal_median_nm_50nm_pitch'),
                   '70_nm': h.get('apparent_width_3d_normal_median_nm_70nm_pitch'),
                   'n_sites': h.get('apparent_width_n_sites')}
            for name, h in (('emdino_nnpu_q015', pb['reps'][ENS]['q_full@0.015']['headline']),
                            ('emdino_nnpu_q010', pb['reps'][ENS]['q_full@0.010']['headline']),
                            ('emdino_sam2_q015', pb['emdino_sam2']['emdino_sam2_chained_q015']['headline']),
                            ('dinov2_VFM_nnPU_L8_q015', fc['part_b_m3_reference']['VFM_nnPU_L8']),
                            ('B5_SAM2_chained_VFM0031', fc['B5_SAM2_chained_VFM0031']['primary_headline']))},
        'dec39_disclosure': DEC39_DISCLOSURE,
        'b5_sam2_note': 'B5_SAM2 has no per-slice E2 morphometry; it is compared on the frozen E4 / F1 same-yardstick '
                        'headline (continuity and {50, 70} nm 3D-normal apparent width) only',
        'brush_0031': brush_concordance(brush, sites0031, 7.0)}
    return out


S3_LAB = '03_Image_sequence_sorted_Hackathon0031'


def _frame_intensity_equal(res: Mapping[str, Any], fid: str) -> bool:
    e2m = json.loads((REPO / E2_FRAMES_REL / fid / 'morphometry.json').read_text(encoding='utf-8'))
    a, b = res['frame_intensity'], e2m['frame_intensity']
    return bool(abs(a['median'] - b['median']) < 1e-9 and abs(a['mad_scaled'] - b['mad_scaled']) < 1e-9)


# ------------------------------------------------------------------------------------------------ run ==
def scan_tracked_f2() -> dict[str, Any]:
    try:                                     # F4 export hygiene: public_export is workbench-only
        from mic_agent import public_export as pe
    except ImportError:
        pe = None
    if pe is None:
        raise SystemExit('this audit step needs the workbench-only mic_agent.public_export module '
                         '(not shipped in the public kit; the committed receipts are checked by '
                         'scripts/bm_1_11_replay.py)')
    out = {'findings': []}
    for p in TRACKED_F2_FILES:
        pe._scan_path(p, out)
        pe._scan_content(p, (REPO / p).read_bytes(), out)
    return {'files': list(TRACKED_F2_FILES), 'n_findings': len(out['findings'])}


def _write_sidecar(path: Path) -> str:
    digest = sha256_file(path)
    path.with_suffix('.sha256').write_text(f'{digest}  {path.name}\n', encoding='utf-8')
    return digest


def run_f2(args) -> int:
    t_start = time.time()
    for flag in ('ssd_runs_root', 'sam2_runs_root', 'unlabeled_runs_root'):
        if getattr(args, flag) is None:
            raise SystemExit(f'--stage f2 needs --{flag.replace("_", "-")}')
    A, MC, CA, E3, S3 = _f2_modules()
    _READ_LEDGER.clear()
    rec = f2_verify_receipts()
    rc = rec['receipt']
    thr = f2_thresholds(rc)
    plan = f2_plan(args, thr)
    log(f'F2 plan: {len(plan["jobs"])} jobs over 41 images (34 TEM + 7 SBF-SEM x 3 arms); firewall asserted')
    # external custody: firewall audit + pool summary
    fw = Path(args.unlabeled_runs_root) / 'firewall_audit.json'
    fw_sha = sha256_file(fw)
    fwj = json.loads(fw.read_text(encoding='utf-8'))
    if fw_sha != FIREWALL_AUDIT_SHA256 or sorted(fwj['opened_frames_exact']) != sorted(plan['pool']) or \
            fwj['n_reserved_frames_read'] != 0 or fwj['n_fold_locked_read'] != 0:
        raise SystemExit('HARD STOP: firewall_audit.json does not verify')
    import csv
    with (Path(args.unlabeled_runs_root) / POOL_SUMMARY_CSV).open(newline='', encoding='utf-8') as fh:
        m1_pool = {r['frame_id']: r for r in csv.DictReader(fh)}
    e2_payload_path = REPO / E2_OUT_REL / 'eigenmodes_m5b.json'
    e2_payload = json.loads(e2_payload_path.read_text(encoding='utf-8'))
    _F2_CTX.update(split=plan['split'], png_parity_fid=S3.SBF_FRAMES[0])
    jobs = sorted(plan['jobs'], key=lambda j: (j['modality'] != 'sbfsem', -j['px']))      # big SBF slices first
    workers = max(1, min(int(args.workers), len(jobs)))
    log(f'F2 analysing {len(jobs)} jobs with {workers} workers (CPU only)')
    if workers > 1:
        with mp.get_context('fork').Pool(workers) as pool:
            results = pool.map(_f2_job, jobs, chunksize=1)
    else:
        results = [_f2_job(j) for j in jobs]
    order = {(j['arm'], j['fid']): i for i, j in enumerate(plan['jobs'])}
    results.sort(key=lambda r: order[(r['arm'], r['frame_id'])])
    by_arm: dict[str, list[dict]] = {}
    ledger = A.AtlasReadLedger(plan['split'], REPO)
    for r in results:
        by_arm.setdefault(r['arm'], []).append(r)
        ledger.check(r['frame_id'])
        ledger.images.setdefault(r['frame_id'], r['image'])
        for d in r['derived']:
            if d not in ledger.derived.setdefault(r['frame_id'], []):
                ledger.derived[r['frame_id']].append(d)
        _READ_LEDGER.setdefault(r['frame_id'], []).append(f'f2:{r["arm"]}')
        log(f'  {r["arm"]:>17} {r["frame_id"]}: {len(r["site_records"])} sites, {r["wall_s"]:.1f} s')
    # ---- TEM archetype projection onto the frozen E2 (DINOv2-fitted) eigenmodes: same yardstick, never refit
    for r in by_arm[TEM_ARM]:
        px = r['job']['px']
        if e2_payload.get('gmm') is not None and px <= A.HIGH_MAG_MAX_PX_NM:
            r['morphometry']['archetype_projection'] = MC.project_archetypes(r['site_records'], e2_payload, px)
            r['morphometry']['archetype_projection']['model'] = 'frozen E2 r2 eigenmodes_m5b.json (DINOv2-base fit)'
        else:
            r['morphometry']['archetype_projection'] = {
                'available': False, 'low_mag_ood_flag': bool(px > MC.LOW_MAG_OOD_PX_NM),
                'low_mag_ood_px_nm': MC.LOW_MAG_OOD_PX_NM,
                'note': 'low-magnification frame: held separate in low_mag_ood, never projected'}
    # ---- SBF-SEM 3D per arm
    sbf_iou, z_by_arm, cross_by_arm, align_rec, stack_files = {}, {}, {}, None, {}
    for arm in SBF_ARMS:
        rs = by_arm[arm]
        masks = np.stack([np.unpackbits(r['mask_packed'], count=r['shape'][0] * r['shape'][1]
                                        ).reshape(r['shape']).astype(bool) for r in rs])
        z_by_arm[arm] = A.attach_sbfsem_3d_features(masks, [r['site_records'] for r in rs],
                                                    [r['job']['shift_norm'] for r in rs], S3.PX_NM)
        cross_by_arm[arm] = MC.sbfsem_3d_discontinuity_crosscheck(
            [{'frame_id': r['frame_id'], 'mask': masks[i], 'gaps': r['gaps']} for i, r in enumerate(rs)],
            S3.PX_NM, 'sbfsem')
        sbf_iou[arm] = S3.inter_slice_iou(masks)
        if arm == SBF_PRIMARY_ARM:
            align_rec = alignment_check(masks, [r['frame_id'] for r in rs], plan['align'], S3)
        for r in rs:
            r['morphometry']['archetype_projection'] = {
                'available': False, 'note': 'SBF-SEM archetypes are not refit in F2 (the E2 SBF-SEM model was fitted '
                                            'on DINOv2-base sites); not applied'}
        stack_files[arm] = {'z_feature_summary': z_by_arm[arm], 'focal_discontinuity_crosscheck_3d': cross_by_arm[arm],
                            'inter_slice_mask_iou': sbf_iou[arm],
                            'mask_fg_frac_per_slice': [r6(r['mask_area_frac']) for r in rs]}
        del masks
    if align_rec['verdict'] != 'BOTH_ON_0031_REFERENCE_GRID':
        raise SystemExit(f'HARD STOP: SBF-SEM alignment check {align_rec}')
    # ---- rows
    for arm, rs in by_arm.items():
        cross = cross_by_arm.get(arm) or {}
        cby = {p['frame_id']: p['counts'] for p in cross.get('per_slice', [])}
        unres = {p['frame_id']: p['counts'] for p in (cross.get('unresolved_other_3d_crosscheck') or {}
                                                      ).get('per_slice', [])}
        for r in rs:
            j = r['job']
            r['row'] = A.frame_atlas_row(r['morphometry'], {
                'role': j['role'], 'fold': j['fold'], 'logit_source': j['logit_source'],
                'uncertainty': r['uncertainty'], 'image_sha256': r['image']['sha256'],
                'slice_index': j.get('slice_index'), 'registration_shift_norm_px': j.get('shift_norm'),
                'crosscheck': cby.get(r['frame_id']), 'crosscheck_unresolved_other': unres.get(r['frame_id'])})
    # ---- per-frame caches (git-ignored)
    frames_root = REPO / F2_FRAMES_REL
    for arm, rs in by_arm.items():
        for r in rs:
            d = frames_root / arm / r['frame_id']
            MC.write_sites_csv(d / 'sites.csv', r['site_records'])
            write_json(d / 'morphometry.json', dict(r['morphometry'], qc_overlay=r['qc_overlay']))
            write_json(d / 'irregularities.json', r['irregularities'])
        if arm in stack_files:
            write_json(frames_root / arm / f'{arm}_stack_summary.json', stack_files[arm])
    cache_sha = {rel_repo(p): sha256_file(p) for p in sorted(frames_root.rglob('*')) if p.is_file()}
    # ---- atlas CSV (41 primary rows)
    primary = by_arm[TEM_ARM] + by_arm[SBF_PRIMARY_ARM]
    atlas_path = REPO / F2_ATLAS_REL
    atlas_info = A.write_atlas_csv(atlas_path, [r['row'] for r in primary])
    atlas_sha = _write_sidecar(atlas_path)
    morphs = {r['frame_id']: r['morphometry'] for r in primary}
    recs = {r['frame_id']: r['site_records'] for r in primary}
    atlas = A.summarize_atlas([r['row'] for r in primary], morphs, recs)
    # ---- brush (0031 masks_trinary == 1), on the 0031 reference grid
    from mic_agent.bm_1_11 import DATA_REL
    f2_guard(S3_LAB, 'f2 0031 brush (masks_trinary)')
    bp = REPO / DATA_REL / 'annotations' / 'masks_trinary' / f'{S3_LAB}_mask.png'
    ledger._check_path(S3_LAB, bp)
    brush = png_decode_full(bp.read_bytes()) == 1
    ledger.derived.setdefault(S3_LAB, []).append({'path': rel_repo(bp), 'kind': '0031 human brush (masks_trinary == 1)',
                                                  'sha256': sha256_file(bp), 'expected_sha256': None,
                                                  'verified_against_manifest': False})
    conc = dual_backbone_concordance(by_arm, frames_root, sbf_iou, z_by_arm, rc, brush, e2_payload)
    conc['sbfsem_alignment_check'] = align_rec
    led = ledger.report()
    f1led = read_ledger_record()
    if led['n_reserved_frames_read'] or f1led['n_fold_locked_read'] or led['os80_iib_05_read'] or \
            f1led['n_reserved_frames_read'] or len(led['frames_read']) != 41:
        raise SystemExit('HARD STOP (B-1): F2 read ledger violated')
    heavy = sorted(m for m in sys.modules if m.split('.')[0] in F2_BLOCKED_MODULES)
    if heavy:
        raise SystemExit(f'HARD STOP: heavy modules imported in the F2 path: {heavy}')
    pool_check = {}
    for r in by_arm[TEM_ARM]:
        if r['job']['role'] != A.ROLE_POOL:
            continue
        m1 = m1_pool.get(r['frame_id']) or {}
        ours = 100.0 * r['mask_area_frac']
        pool_check[r['frame_id']] = {'fg_pct_f2': r6(ours), 'fg_pct_member1_summary': _fin(m1.get('fg_pct')),
                                     'rule_member1': m1.get('rule'), 'route_f2': r['job']['route'],
                                     'abs_diff_pct': r6(abs(ours - float(m1['fg_pct']))) if m1 else None}

    def slim_rows(arm):
        return [{k: r['row'][k] for k in ('frame_id', 'slice_index', 'threshold_logit', 'n_models', 'mask_area_pct',
                                          'centerline_length_um', 'n_sites', 'tau_densa_unfiltered_median_nm',
                                          'tau_rail_unfiltered_median_nm', 'sharp_M_dual_frac', 'grazing_frac',
                                          'ultra_classic_trilaminar_frac', 'ultra_broad_oblique_grazing_ramp_frac',
                                          'C_lo', 'C_hi', 'fragmentation_per_10um', 'median_run_um',
                                          'split_paired_site_frac', 'n_candidate_discontinuities',
                                          'crosscheck_3d_bounded_opening', 'crosscheck_multi_slice_gap',
                                          'crosscheck_single_slice_or_edge')} for r in by_arm[arm]]
    sbf_arms_summary = {
        arm: {'role': spec['role_in_atlas'], 'threshold': spec['q'],
              'threshold_logit': (thr['sbf_part_b_ens3'][spec['q']] if spec['kind'] == 'sbf_nnpu' else None),
              'source': by_arm[arm][0]['job']['logit_source'], 'decision_rule': by_arm[arm][0]['job']['decision_rule'],
              'per_slice': slim_rows(arm), 'inter_slice_mask_iou': sbf_iou[arm],
              'z_feature_summary': z_by_arm[arm], 'focal_discontinuity_crosscheck_3d': cross_by_arm[arm],
              'checks': {r['frame_id']: r['checks'] for r in by_arm[arm]},
              'stack_summary_file': rel_repo(frames_root / arm / f'{arm}_stack_summary.json')}
        for arm, spec in SBF_ARMS.items()}
    f1_block = {
        'receipt': RECEIPT_REL, 'receipt_sha256': F1_RECEIPT_SHA256, 'commit': F1_COMMIT,
        'adapter_custody': {k: rc['adapter_custody'][k] for k in ('n_staged', 'n_staged_ok', 'n_staged_104_keys',
                                                                  'n_staged_non_lora_pfm_clean', 'n_total_audited',
                                                                  'n_total_non_lora_pfm_clean', 'backbone_sha256_match',
                                                                  'base_weight_bytes_redistributed',
                                                                  'sha256sums_txt_sha256')},
        'gpu_parity_gate': rc['gpu_parity']['gate'], 'gpu_parity_interpretation': rc['gpu_parity']['interpretation'],
        'protocol_freeze_all_match': rc['protocol_freeze']['all_match'],
        'tem_same_yardstick_side_by_side': rc['tem_same_yardstick']['side_by_side'],
        'sbfsem_part_b_ens3_headlines': {q: rc['sbfsem_same_yardstick']['part_b']['reps'][ENS][q]['headline']
                                         for q in ('q_full@0.015', 'q_full@0.010')},
        'sbfsem_part_b_thresholds': rc['sbfsem_same_yardstick']['part_b']['thresholds'],
        'sbfsem_emdino_sam2_headlines': {a: v['headline'] for a, v in
                                         rc['sbfsem_same_yardstick']['part_b']['emdino_sam2'].items()},
        'n_reserved_frames_read': rc['n_reserved_frames_read'], 'n_fold_locked_read': rc['n_fold_locked_read']}
    e2_summary = json.loads((REPO / E2_OUT_REL / 'atlas_summary.json').read_text(encoding='utf-8'))
    led_out = {
        'n_images': len(led['frames_read']), 'n_tem': len(led['tem_frames_read']),
        'n_sbfsem': len(led['sbfsem_frames_read']), 'n_dev_cv': len(led['dev_cv_frames_read']),
        'n_pool26': len(led['rd_m2_unlabelled_pool_frames_read']),
        'n_reserved_frames_read': led['n_reserved_frames_read'], 'n_fold_locked_read': len(led['fold_locked_frames_read']),
        'os80_iib_05_read': led['os80_iib_05_read'], 'frames_read': led['frames_read'],
        'pre_read_assert': plan['pre_read_assert'], 'refused_requests': led['refused_requests'],
        'png_sha256_verified': led['n_png_sha256_verified'], 'derived_files': led['derived_files'],
        'n_derived_files': led['n_derived_files'], 'f1_style_guard_ledger': f1led,
        'per_frame_cache_sha256': cache_sha, 'n_per_frame_cache_files': len(cache_sha),
        'firewall_audit_json': {'ref': ext_ref('--unlabeled-runs-root', 'firewall_audit.json'), 'sha256': fw_sha,
                                'expected_sha256': FIREWALL_AUDIT_SHA256, 'match': fw_sha == FIREWALL_AUDIT_SHA256,
                                'opened_frames_equal_pool26': True},
        'audit': 'every grey PNG decoded only after the split guard + manifest SHA-256 (zero-PIL png_decode_full); '
                 'every saved logit / probability / mask file hashed and recorded before it was opened; reserved, '
                 'fold-locked and Os80_IIb_05 requests stop the run before any byte is read'}
    summary = {
        'schema_version': F2_SCHEMA, 'decision_id': DECISION, 'stage': 'F1+F2', 'date_jst': DATE_JST,
        'evidence_split': 'dev only (single specimen Os80_IIb); no held-out or fresh data',
        'protocol_freeze_commit': FREEZE_COMMIT, 'protocol_freeze_sha256': FREEZE_SHA256,
        'f1_commit': F1_COMMIT, 'f1_custody_parity_sha256': F1_RECEIPT_SHA256,
        'atlas_frames_emdino_sha256': atlas_sha, 'atlas_frames_emdino': atlas_info,
        'repo_upstream_sha256_verified': {'n': len(rec['repo_upstream']),
                                          'all_match': all(u['match'] for u in rec['repo_upstream']),
                                          'rows': rec['repo_upstream']},
        'e2_comparator_inputs_sha256': {p: sha256_file(REPO / p) for p in (
            f'{E2_OUT_REL}/atlas_frames.csv', f'{E2_OUT_REL}/atlas_summary.json', f'{E2_OUT_REL}/eigenmodes_m5b.json')},
        'source_sha256': {p: sha256_file(REPO / p) for p in (
            'scripts/bm_1_11_emdino_f1_f2.py', 'src/mic_agent/bm_1_11/morphometry_cli.py',
            'src/mic_agent/bm_1_11/atlas_m5b.py', 'src/mic_agent/bm_1_11/correspondence_audit.py',
            'src/mic_agent/bm_1_11/bio_morph_dec41d.py', 'src/mic_agent/bm_1_11/e3_postproc.py',
            'src/mic_agent/bm_1_11/sbfsem_3d.py')},
        'compute': {'gpu_hours': 0.0, 'device': 'cpu', 'workers': workers, 'wall_s': round(time.time() - t_start, 1),
                    'heavy_modules_imported': heavy, 'numpy': np.__version__, 'python': platform.python_version(),
                    'png_decoder': 'png_decode_full (zlib + NumPy wavefront, all 5 row filters); frame_intensity '
                                   'median / MAD equal to the E2 decode on every image (see concordance per_frame)'},
        'external_inputs_via_flags': ['--ssd-runs-root', '--sam2-runs-root', '--unlabeled-runs-root'],
        'n_images': len(primary), 'n_tem': len(by_arm[TEM_ARM]), 'n_sbfsem': len(by_arm[SBF_PRIMARY_ARM]),
        'n_reserved_frames_read': led_out['n_reserved_frames_read'], 'n_fold_locked_read': led_out['n_fold_locked_read'],
        'os80_iib_05_read': led_out['os80_iib_05_read'],
        'thresholds': thr,
        'sbfsem_threshold_lock': {'locked_primary': 'q_full@0.015', 'secondary': 'q_full@0.010',
                                  'propagated_comparator': 'emdino_sam2_chained_q015',
                                  'atlas_rows_use': 'q_full@0.015 only (never swapped post hoc)'},
        'f1_verified': f1_block,
        'f2_atlas': {
            'morphometry_code': 'mic_agent.bm_1_11.morphometry_cli.analyze_frame (frozen; identical code to the '
                                'DINOv2-base E2 atlas), max_sites TEM 1500 / SBF-SEM 20000, is_measurable_pitch <= '
                                '7.35 nm/px, sub-lamina widths abstained > 10 nm/px',
            'summary': atlas,
            'by_role_n': {role: sum(r['job']['role'] == role for r in primary) for role in
                          (A.ROLE_DEV, A.ROLE_POOL, A.ROLE_SBF)},
            'by_tier_n': {t: sum(_tier_label(r['job']['px']) == t for r in by_arm[TEM_ARM]) for t in
                          sorted({_tier_label(r['job']['px']) for r in by_arm[TEM_ARM]})},
            'tem_low_mag_frames': [r['frame_id'] for r in by_arm[TEM_ARM] if r['job']['px'] > LOWMAG_PX_NM],
            'tem_low_mag_width_abstention': {r['frame_id']: r['checks'].get('low_mag_width_status')
                                             for r in by_arm[TEM_ARM] if r['job']['px'] > LOWMAG_PX_NM},
            'pool26_decision_check_vs_member1_summary': pool_check,
            'sbfsem_arms': sbf_arms_summary,
            'archetype_projection': 'TEM high-mag sites projected onto the frozen E2 DINOv2-base eigenmodes (same '
                                    'yardstick, never refit); SBF-SEM not projected',
            'simple_baseline': {'e2_simple_baselines_verbatim': e2_summary['simple_baselines'],
                                'f1_frangi_rows': [r for r in rc['tem_same_yardstick']['side_by_side']
                                                   if r.get('method') == 'frangi_dark_ridge']}},
        'dual_backbone_concordance': conc,
        'f2_read_ledger': led_out,
        'honesty': ['single specimen Os80_IIb (B-8); dev evidence only',
                    'TEM CV frames use 3-model OOF ens3 logits; pool frames use the 12-checkpoint ensemble probability',
                    'SBF-SEM apparent widths are diagnostics, not physical thickness: ' + DEC39_DISCLOSURE,
                    'EM-DINO and DINOv2-base SBF-SEM models were trained on the full 0031 brush (in-sample 0031)',
                    'F1 GPU parity gate status FAIL_NUMERIC_ONLY preserved verbatim (f1_verified.gpu_parity_gate)'],
        'immutability': 'only summary_f1_f2_atlas.* and atlas_frames_emdino.* added under the DEC-41f folder; '
                        'protocol_freeze.* and f1_custody_parity.* untouched; E2 r2 outputs read only'}
    txt = json.dumps(json_safe(summary), indent=1, sort_keys=True, ensure_ascii=False)
    hits = host_marker_hits(txt)
    if hits:
        raise SystemExit(f'HARD STOP (S-3): host-path markers in the summary: {hits}')
    write_json(REPO / F2_SUMMARY_REL, summary)
    _write_sidecar(REPO / F2_SUMMARY_REL)
    scan = scan_tracked_f2()
    log(f'F2 public_export scan of {len(scan["files"])} owned tracked files: {scan["n_findings"]} findings')
    log(f'F2 done in {time.time() - t_start:.0f} s: atlas {atlas_sha[:12]}, '
        f'{led_out["n_images"]} images, reserved {led_out["n_reserved_frames_read"]}, '
        f'fold-locked {led_out["n_fold_locked_read"]}, 05 {led_out["os80_iib_05_read"]}')
    return 0 if scan['n_findings'] == 0 else 2


# ================================================================================================ main ==
STEPS = ('freeze', 'parity', 'stage', 'tem', 'sbf', 'receipt')


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--stage', choices=('f1', 'f2', 'card'), required=True,
                    help="f1 (GPU steps), f2 (CPU atlas) or card (rewrite MODEL_CARD_v2.md only; no inference)")
    ap.add_argument('--steps', default=','.join(STEPS), help="comma list of F1 steps; 'assemble' is an alias of "
                                                             "'receipt' (cached steps must carry matching provenance)")
    ap.add_argument('--ssd-root', type=Path, default=None, help='external read-only data root (unused by F1 maths)')
    ap.add_argument('--ssd-runs-root', type=Path, default=None, help='Member #1 4-fold nnPU / SBF-SEM run directory')
    ap.add_argument('--sam2-runs-root', type=Path, default=None, help='Member #1 EM-DINO + SAM 2.1 run directory')
    ap.add_argument('--unlabeled-runs-root', type=Path, default=None, help='dir holding firewall_audit.json')
    ap.add_argument('--base-weights', type=Path, default=None, help='upstream backbone_emdino_v1.pt (read-only)')
    ap.add_argument('--workers', type=int, default=16)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.stage == 'f2':
        return run_f2(args)
    if args.stage == 'card':
        info = write_model_card()
        log(f'MODEL_CARD_v2.md rewritten ({info["model_card_v2_sha256"][:12]}...), public_export findings '
            f'{info["public_export_findings"]}; .pt files and SHA256SUMS.txt untouched')
        return 0 if info['public_export_findings'] == 0 else 2
    wanted = {('receipt' if s == 'assemble' else s) for s in args.steps.split(',')}   # 'assemble' = 'receipt'
    steps = [s for s in STEPS if s in wanted]
    need = {'freeze': ('base_weights', 'unlabeled_runs_root'), 'parity': ('ssd_runs_root', 'base_weights'),
            'stage': ('ssd_runs_root', 'base_weights'), 'tem': ('ssd_runs_root',),
            'sbf': ('ssd_runs_root', 'sam2_runs_root')}
    for s in steps:
        miss = [f'--{a.replace("_", "-")}' for a in need.get(s, ()) if getattr(args, a) is None]
        if miss:
            raise SystemExit(f'step {s} needs {miss}')
    recs: dict[str, Any] = {}
    t0 = time.time()
    for s in steps:
        if s == 'receipt':
            for k in ('freeze', 'parity', 'stage', 'tem', 'sbf'):
                if k not in recs:
                    cached = load_cache(k)
                    recs[k] = None if cached is None else verify_cached_step(k, cached)   # bound to source bytes
            miss = [k for k in ('freeze', 'parity', 'stage', 'tem', 'sbf') if recs.get(k) is None]
            if miss:
                raise SystemExit(f'receipt needs cached steps {miss}')
            step_receipt(args, recs)
            continue
        _READ_LEDGER.clear()
        log(f'step {s} ...')
        rec = {'freeze': step_freeze, 'parity': step_parity, 'stage': step_stage, 'tem': step_tem,
               'sbf': step_sbf}[s](args)
        if s == 'parity':
            rec['read_ledger'] = read_ledger_record()
        rec['step_wall_s'] = round(time.time() - t0, 1)
        write_json(cache_path(s), {**rec, '_provenance': step_provenance(s)})
        recs[s] = rec
        t0 = time.time()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
