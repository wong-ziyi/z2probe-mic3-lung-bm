# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
r"""DEC-41e v1.1 Phase D (E4): Apache-2.0 SAM 2.1 zero-shot video-memory propagation on SBF-SEM ``0031 -> 0025``.

Closes the ``"B5_SAM2": "SKIPPED_OPTIONAL"`` gap of RD-M3 Part B (``summary_m3.json``, which stays untouched) with an
additive comparator. Model: ``facebook/sam2.1-hiera-small`` at the pinned 40-char revision (Apache-2.0, recorded in
``submission/LICENSING.md`` before the first download), run through the native ``transformers`` ``Sam2VideoModel`` /
``Sam2VideoProcessor`` (no ``sam2`` pip package, no ``ultralytics``, no SAM 3). ``torch`` / ``transformers`` /
``huggingface_hub`` are imported lazily inside the GPU functions only; importing this file needs NumPy + SciPy.

Modal isolation: only the 7 SBF-SEM grey frames ``0025..0031`` and the ``0031`` brush annotation are opened, each
through ``sbfsem_3d.SbfReadLedger`` (payload SHA-256 checked against the manifest). Zero TEM frames, zero reserved
frames. The chained arm's prompt is a mask derived from the committed RD-M3 Part B ``VFM_nnPU_L8`` logits of ``0031``.

Two strictly separate arms (one SAM 2 session set each, nothing shared but the frozen image pixels):

* ``B5_SAM2_prompted_0031brush`` (``prompted = True``): mask prompt = the human ``0031`` brush.
* ``B5_SAM2_chained_VFM0031`` (``prompted = False``): mask prompt = ``VFM_nnPU_L8`` ``0031`` logits ``>= 3.127776``
  (the frozen RD-M3 Part B decision threshold); the human brush is never passed to SAM 2 in this arm.

Prompts exist on the conditioning frame ``0031`` only (temporal index 0 of ``[0031, 0030, ..., 0025]``); the outputs
are put back in natural order ``[0025..0031]`` before the frozen Part B continuity panel is computed.

Strategies (frozen before the full run; ``PRIMARY_STRATEGY`` is the headline, the others are disclosed variants;
``tiled_native_1024_union`` changes the prompt granularity on the same tiles, ``fullframe_1024_cc`` is a combined
full-frame vs tiled comparison that does not isolate resolution alone):

* ``tiled_native_1024_cc`` (primary): 1024 x 1024 native crops (7.0 nm/px, no resampling), stride 512, every
  8-connected component of the prompt inside a tile is one SAM 2 object; Hann-blended tile probabilities.
* ``tiled_native_1024_union``: same tiles, one object per tile (union of the prompt pixels).
* ``fullframe_1024_cc``: the whole 4068 x 4638 frame through the processor's internal 1024 x 1024 resize
  (31.7 x 27.8 nm per internal pixel), one object per connected component.

Stages::

    # 1. CPU: derive the chained-arm prompt, optionally pack the Colab payload (SBF-SEM inputs + minimal code only)
    python scripts/bm_1_11_e4_sam2_sbfsem.py --stage prep [--pack-colab runs/1_11_rd/dec41e_e4/colab_payload.tar]
    # 2. GPU (PyTorch + transformers): SAM 2 propagation, writes packed masks + infer_manifest.json
    python scripts/bm_1_11_e4_sam2_sbfsem.py --stage infer [--data-root DIR] [--runs-dir DIR] [--allow-download]
    # 3. CPU: frozen Part B QC panel, figures, summary_e4_sam2.json (+ .sha256), NOTES_e4.md, additive GPU ledger
    python scripts/bm_1_11_e4_sam2_sbfsem.py --stage score --workers 12
    ... --smoke     # small ROI, runs/1_11_rd/dec41e_e4/smoke only (no bench files, no ledger)
"""
from __future__ import annotations

import argparse
import ast
import csv
import difflib
import hashlib
import json
import math
import multiprocessing as mp
import os
import shlex
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO / 'src') not in sys.path:
    sys.path.insert(0, str(REPO / 'src'))
os.environ['USE_HUB_KERNELS'] = '0'      # pure PyTorch ops only (no Hub compute kernels, L-2)

from mic_agent.bm_1_11 import sbfsem_3d as S3  # noqa: E402

# ------------------------------------------------------------------------------------- frozen protocol (B-2) --
SCHEMA_VERSION = 'bm_1_11_dec41e_e4_sam2_summary/v1'
DATE_JST = '2026-12-17'
DATA_REL = 'data/challenges_2026/1.11'
OUT_REL = 'bench/results/2026-12-17-1-11-dec41e-ext'
RUNS_REL = 'runs/1_11_rd/dec41e_e4'
LEDGER_REL = 'runs/1_11_rd/dec41e_e4_gpu_ledger.json'
SUMMARY_NAME = 'summary_e4_sam2.json'
SHA_NAME = 'summary_e4_sam2.sha256'
NOTES_NAME = 'NOTES_e4.md'
SELF_REL = 'scripts/bm_1_11_e4_sam2_sbfsem.py'
SOURCE_FILES = (SELF_REL, 'src/mic_agent/bm_1_11/sbfsem_3d.py')
LICENSING_MD = 'submission/LICENSING.md'
SPLIT_JSON = 'bench/results/2026-12-15-1-11-rd-m0/split_1_11_v1.json'

MODEL_ID = 'facebook/sam2.1-hiera-small'
MODEL_REVISION = 'ee5bba1d82bb8749febdf90f45e84b687142ba03'
MODEL_LICENCE = 'Apache-2.0'
MODEL_WEIGHTS_FILE = 'model.safetensors'
MODEL_WEIGHTS_SHA256 = '0a4067b11ce1e23d5229203f11c718a823060d15a4b23fa2372a7d4b77cbbc60'
MODEL_FILES = ('config.json', MODEL_WEIGHTS_FILE, 'preprocessor_config.json', 'processor_config.json',
               'video_preprocessor_config.json')
TRANSFORMERS_PIN = '5.27.1'
FORBIDDEN_MODULES = ('timm', 'peft', 'ultralytics', 'bm3d', 'sam2')
SAM2_INTERNAL_PX = 1024              # Sam2VideoProcessor target size == model.config.image_size
SAM2_MASK_GRID_PX = 256              # mask-decoder logit grid for a 1024 px input (stride 4)

M3_SUMMARY = 'bench/results/2026-12-16-1-11-rd-m3-sbfsem/summary_m3.json'
M3_SUMMARY_SHA256 = '84510187cd6aa64f31c35cb27e956f03ddcc57b81a40f6bd1516b50811424869'
M3_LOGITS = {'VFM_nnPU_L8': 'runs/1_11_rd/m3/part_b/logits/VFM_nnPU_L8_natural_seedmean.npy',
             '2D_slice_indep': 'runs/1_11_rd/m3/part_b/logits/2D_slice_indep_natural_seedmean.npy'}
VFM_PROMPT_ARM = 'VFM_nnPU_L8'
VFM_PROMPT_THRESHOLD = 3.127776      # summary_m3.json part_b.arms.VFM_nnPU_L8.threshold_logit (frozen)
VFM_PROMPT_NAME = 'vfm_nnpu_l8_0031_ge_3p127776.npz'

ARM_PROMPTED = 'B5_SAM2_prompted_0031brush'
ARM_CHAINED = 'B5_SAM2_chained_VFM0031'
ARMS: dict[str, dict[str, Any]] = {
    ARM_PROMPTED: {
        'prompted': True, 'prompt_source': 'human_0031_brush', 'human_brush_used_as_sam2_prompt': True,
        'role': 'SAM 2.1 video-memory propagation from the human 0031 brush mask prompt (prompted, zero-shot: no '
                'SAM 2 weight is trained)'},
    ARM_CHAINED: {
        'prompted': False, 'prompt_source': 'VFM_nnPU_L8_0031_prediction', 'human_brush_used_as_sam2_prompt': False,
        'role': 'autonomous chained propagation: SAM 2.1 prompted only by the frozen VFM_nnPU_L8 prediction of 0031 '
                '(logit >= 3.127776); no human brush is passed to SAM 2'}}
CHAINED_DISCLOSURE = ('The chained arm uses no human brush at SAM 2 prompt time, but its prompt is the RD-M3 Part B '
                      'VFM_nnPU_L8 prediction of 0031, and that model was trained on the 0031 brush (full-0031, '
                      'in-sample). "Autonomous" therefore means no human prompt at inference, not label-free.')
STRATEGIES: dict[str, dict[str, Any]] = {
    'tiled_native_1024_cc': {'region': 'tile', 'prompt_mode': 'cc_objects', 'primary': True},
    'tiled_native_1024_union': {'region': 'tile', 'prompt_mode': 'union', 'primary': False},
    'fullframe_1024_cc': {'region': 'full', 'prompt_mode': 'cc_objects', 'primary': False}}
PRIMARY_STRATEGY = 'tiled_native_1024_cc'
TILE_PX = 1024
TILE_STRIDE = 512
PROB_THRESHOLD = 0.5                 # SAM 2's native mask threshold (logit 0.0); never tuned
LOGIT_CLAMP = 32.0
RGB_CLIP_SIGMA = 3.0
CC_STRUCTURE = ((1, 1, 1), (1, 1, 1), (1, 1, 1))    # 8-connectivity
PROPAGATION_ORDER = tuple(f[-4:] for f in S3.SBF_FRAMES[::-1])   # ('0031', '0030', ..., '0025')
ORDERS = ('natural', 'shuffled_z')
SMOKE_ROI = 1152
PX = S3.PX_NM
LAMINA_DENSA_NM = (30.0, 70.0)
PRE_REGISTRATION = {
    'frozen_before_full_run': True,
    'primary_strategy': PRIMARY_STRATEGY,
    'decision_rule': 'mask = Hann-blended tile probability >= 0.5 (SAM 2 native mask threshold, logit 0.0); no '
                     'threshold, prompt or tiling parameter is tuned on any Part B outcome',
    'object_merge_rule': 'per frame: max over the objects of the 256 x 256 mask-decoder logits (clamped to +-32), '
                         'one bilinear upsampling by Sam2VideoProcessor.post_process_masks, then sigmoid',
    'tile_blend_rule': 'Hann-weighted mean of the tile probabilities over every covering tile (sbfsem_3d.hann2d); a '
                       'tile without prompt pixels on 0031 has no SAM 2 object and contributes probability 0',
    'empty_object_rule': 'an object whose mask prompt has zero pixels on the SAM 2 internal grid (after the '
                         'processor\'s own bilinear antialiased mask resize, >= 0.5) is not submitted to SAM 2 and is '
                         'counted in n_objects_empty_after_internal_resize; a region whose objects are all empty has '
                         'no object (probability 0)',
    'slice_0031_rule': 'slice 0031 (z = 6) of every scored stack is the exact prompt mask (the conditioning frame: '
                       'SAM 2 copies a mask prompt on its frame); the SAM 2 echo of that frame is reported only as '
                       'cond_frame_echo_iou',
    'shuffled_z_rule': 're-propagation on the shuffled-Z stack (sbfsem_3d.permute_z_order, seed 4111, 0031 kept at '
                       'z = 6), scored in the shuffled stack order; SAM 2 is sequence-aware, so permuting the natural '
                       'masks is reported only as a secondary diagnostic',
    'rgb_rule': 'uint8 = rint(255 * (clip(z, -3, 3) + 3) / 6) of the Part B normalised aligned slice '
                '(z = (img - median) / (1.4826 MAD) per slice), replicated to 3 channels',
    'variants': 'tiled_native_1024_union keeps the tiles and the blend and changes the prompt granularity (one object '
                'per tile instead of one per connected component, hence fewer submitted objects). fullframe_1024_cc is '
                'a combined full-frame vs tiled comparison (simultaneously changing internal spatial resolution, '
                'spatial context, connected-component partitioning, overlap blending, and submitted object count; '
                'does not isolate resolution alone). Every variant is reported; none replaces the primary after the '
                'run',
    'variants_wording_amended': 'Round 2 (SF-1): only this description was reworded after the run; the strategies, '
                                'the primary choice and every number are unchanged. The earlier text said that '
                                'fullframe_1024_cc changes only the internal resolution, which overstated the '
                                'isolation'}
FULLFRAME_SCOPE = ('combined full-frame vs tiled comparison (simultaneously changing internal spatial resolution, '
                   'spatial context, connected-component partitioning, overlap blending, and submitted object count; '
                   'does not isolate resolution alone)')
INFER_DIFF_NAME = 'e4_infer_vs_score_diff.patch'
# MF-1: definitions whose source must be identical between the executed inference script and this file.
INFERENCE_FUNCTIONS = ('load_sbf_inputs', 'build_vfm_prompt', 'arm_prompts', 'Sam2Backend', 'propagate_stack',
                       'masks_from_prob')
INFERENCE_HELPERS = ('manifest_rows', 'prepare_part_b', 'isolation_report', 'load_vfm_prompt', 'to_rgb_gray_u8',
                     'stack_to_temporal', 'temporal_to_stack', 'prompt_objects', 'sigmoid', 'strategy_regions',
                     'region_weight', 'save_mask_stack', 'load_mask_stack', 'mask_sha256', 'run_key', 'sha_file',
                     'sha_bytes', 'source_hashes', 'forbidden_modules_absent', 'canonical_json_bytes', 'write_json',
                     'build_parser', 'main')
INFERENCE_CONSTANTS = ('MODEL_ID', 'MODEL_REVISION', 'MODEL_WEIGHTS_FILE', 'MODEL_WEIGHTS_SHA256', 'SAM2_INTERNAL_PX',
                       'SAM2_MASK_GRID_PX', 'VFM_PROMPT_ARM', 'VFM_PROMPT_THRESHOLD', 'VFM_PROMPT_NAME', 'ARM_PROMPTED',
                       'ARM_CHAINED', 'ARMS', 'STRATEGIES', 'PRIMARY_STRATEGY', 'TILE_PX', 'TILE_STRIDE',
                       'PROB_THRESHOLD', 'LOGIT_CLAMP', 'RGB_CLIP_SIGMA', 'CC_STRUCTURE', 'PROPAGATION_ORDER', 'ORDERS',
                       'SMOKE_ROI', 'PX', 'DEFAULT_BATCH')
LICENCE_CHRONOLOGY_DISCLOSURE = (
    'R-5: for the Colab infer run the claim that this row existed before the first download is NOT machine-verified. '
    'submission/LICENSING.md was uncommitted at infer time and was not part of colab_payload.tar, and the infer stage '
    'of that script version did not check it. The ordering rests on the self-reported pre-registration note of the '
    'authoring session (a coordinator progress note recorded 2026-12-16T17:38:59Z, before the Colab runtime was '
    'created) and on that session\'s own account that the row was written before its first Hugging Face snapshot '
    'download. Verified here: the row is present at scoring, with the file SHA-256 recorded')
LICENCE_ENFORCEMENT = ('stage_infer() now calls licensing_row_present() and stops before Sam2Backend / from_pretrained '
                       'when the pinned Apache-2.0 row is absent; pack_colab_payload() ships submission/LICENSING.md '
                       'so the same guard runs offline on a remote runtime')

DEFAULT_BATCH = 32
BATCH_NOTE = ('--batch = maximum number of SAM 2 objects per inference session (memory bound only). SAM 2 tracks every '
              'object independently (own memory bank and object pointers, shared frozen image features), so splitting '
              'the objects of a region over several sessions does not change any object\'s logits')

_G: dict[str, Any] = {}


# ================================================================================================ small helpers ==
def log(*a) -> None:
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def canonical_json_bytes(obj: Any) -> bytes:
    return (json.dumps(S3.json_safe(obj), sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False)
            + '\n').encode('utf-8')


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json_bytes(obj))


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(path: Path, chunk: int = 1 << 24) -> str | None:
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open('rb') as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def mask_sha256(mask: np.ndarray) -> str:
    m = np.ascontiguousarray(np.asarray(mask, bool))
    return sha_bytes(str(m.shape).encode() + np.packbits(m).tobytes())


def rel(path: Path) -> str:
    p = Path(path).resolve()
    try:
        return p.relative_to(REPO.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def git(*args: str) -> str | None:
    try:
        r = subprocess.run(['git', '-C', str(REPO), *args], capture_output=True, text=True, timeout=60)
    except Exception:
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def source_hashes() -> dict[str, str | None]:
    return {f: sha_file(REPO / f) for f in SOURCE_FILES}


def forbidden_modules_absent() -> dict[str, bool]:
    return {m: m not in sys.modules for m in FORBIDDEN_MODULES}


def save_mask_stack(path: Path, masks: np.ndarray) -> dict[str, Any]:
    m = np.ascontiguousarray(np.asarray(masks, bool))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, packed=np.packbits(m), shape=np.asarray(m.shape, np.int64))
    return {'path': path.name, 'sha256': sha_file(path), 'mask_sha256': mask_sha256(m), 'shape': list(m.shape)}


def load_mask_stack(path: Path) -> np.ndarray:
    with np.load(path) as z:
        shape = tuple(int(v) for v in z['shape'])
        return np.unpackbits(z['packed'], count=int(np.prod(shape))).reshape(shape).astype(bool)


# ================================================================================================ protocol maths ==
def to_rgb_gray_u8(norm: np.ndarray, clip_sigma: float = RGB_CLIP_SIGMA) -> np.ndarray:
    """Deterministic uint8 grey level of a Part B normalised slice / stack (``PRE_REGISTRATION['rgb_rule']``); the three
    RGB channels handed to SAM 2 are this array replicated."""
    z = np.clip(np.asarray(norm, np.float32), -clip_sigma, clip_sigma)
    return np.rint(255.0 * (z + clip_sigma) / (2.0 * clip_sigma)).astype(np.uint8)


def stack_to_temporal(stack: np.ndarray) -> np.ndarray:
    """Stack order (``z = 0..6``, the conditioning slice ``0031`` last) -> SAM 2 temporal order (``0031`` first)."""
    return np.ascontiguousarray(np.asarray(stack)[::-1])


def temporal_to_stack(video: np.ndarray) -> np.ndarray:
    """Inverse of ``stack_to_temporal``: temporal index ``t`` goes back to stack index ``Z - 1 - t``."""
    return np.ascontiguousarray(np.asarray(video)[::-1])


def prompt_objects(mask: np.ndarray, mode: str) -> list[np.ndarray]:
    """SAM 2 objects of one region from the 0031 prompt mask: ``'union'`` -> one object (all prompt pixels);
    ``'cc_objects'`` -> one object per 8-connected component, in ``scipy.ndimage.label`` scan order."""
    from scipy import ndimage as ndi
    m = np.asarray(mask, bool)
    if not m.any():
        return []
    if mode == 'union':
        return [m.copy()]
    if mode == 'cc_objects':
        lab, n = ndi.label(m, structure=np.asarray(CC_STRUCTURE, bool))
        return [lab == k for k in range(1, n + 1)]
    raise ValueError(f'unknown prompt mode {mode!r}')


def sigmoid(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, np.float32), -LOGIT_CLAMP, LOGIT_CLAMP)))).astype(np.float32)


def strategy_regions(shape_hw: Sequence[int], strategy: str, tile: int = TILE_PX, stride: int = TILE_STRIDE
                     ) -> list[tuple[int, int, int, int]]:
    """``(r0, c0, r1, c1)`` regions of a strategy on a ``(H, W)`` grid (one full-frame region, or the tile lattice)."""
    h, w = int(shape_hw[0]), int(shape_hw[1])
    if STRATEGIES[strategy]['region'] == 'full':
        return [(0, 0, h, w)]
    th, tw = min(tile, h), min(tile, w)
    return [(r, c, r + th, c + tw) for r in S3.tile_starts(h, th, stride) for c in S3.tile_starts(w, tw, stride)]


def region_weight(h: int, w: int) -> np.ndarray:
    """Separable Hann blend weight of an ``h x w`` region (same window + floor as ``sbfsem_3d.hann2d``)."""
    wr, wc = np.hanning(h + 2)[1:-1], np.hanning(w + 2)[1:-1]
    return (np.outer(wr, wc) + 1e-3).astype(np.float32)


def internal_resize_disclosure(shape_hw: Sequence[int] = S3.SHAPE_HW, px_nm: float = PX, tile: int = TILE_PX,
                               stride: int = TILE_STRIDE, internal: int = SAM2_INTERNAL_PX,
                               grid: int = SAM2_MASK_GRID_PX) -> dict[str, Any]:
    """What ``Sam2VideoProcessor`` does to the pixels, per strategy: the processor resizes every video frame to
    ``internal x internal`` (square, aspect ratio not preserved) and the mask decoder answers on a ``grid x grid``
    logit map that is upsampled bilinearly back to the region."""
    h, w = int(shape_hw[0]), int(shape_hw[1])
    out: dict[str, Any] = {
        'processor': 'transformers Sam2VideoProcessor / Sam2VideoVideoProcessor (bilinear resize, rescale 1/255, '
                     'ImageNet mean / std)',
        'processor_internal_size_px': [internal, internal], 'model_image_size_px': internal,
        'mask_decoder_logit_grid_px': [grid, grid], 'native_px_nm': float(px_nm),
        'lamina_densa_nm': list(LAMINA_DENSA_NM), 'strategies': {}}
    for name, cfg in STRATEGIES.items():
        rh, rw = (h, w) if cfg['region'] == 'full' else (min(tile, h), min(tile, w))
        sy, sx = rh / internal, rw / internal
        rec = {'region': cfg['region'], 'prompt_mode': cfg['prompt_mode'], 'primary': bool(cfg['primary']),
               'input_region_px_hw': [rh, rw], 'internal_px_hw': [internal, internal],
               'resize_factor_y': S3._r(sy, 4), 'resize_factor_x': S3._r(sx, 4),
               'resampled': bool(rh != internal or rw != internal),
               'aspect_ratio_preserved': bool(abs(sy - sx) < 1e-9),
               'effective_nm_per_px_y': S3._r(px_nm * sy, 3), 'effective_nm_per_px_x': S3._r(px_nm * sx, 3),
               'mask_logit_cell_nm_y': S3._r(px_nm * rh / grid, 3), 'mask_logit_cell_nm_x': S3._r(px_nm * rw / grid, 3),
               'lamina_densa_width_in_internal_px': [S3._r(v / (px_nm * max(sy, sx)), 2) for v in LAMINA_DENSA_NM],
               'lamina_densa_width_in_mask_logit_cells': [S3._r(v / (px_nm * max(rh, rw) / grid), 2)
                                                          for v in LAMINA_DENSA_NM]}
        if cfg['region'] == 'tile':
            rec.update({'tile_px': int(tile), 'tile_stride_px': int(stride), 'tile_overlap_px': int(tile - stride),
                        'n_tiles': len(strategy_regions((h, w), name, tile, stride)), 'blend': 'Hann'})
        out['strategies'][name] = rec
    return out


# ================================================================================================ data ==
def manifest_rows(data_root: Path) -> dict[str, dict]:
    with (Path(data_root) / 'index' / 'manifest_mic_1_11.csv').open(newline='', encoding='utf-8') as fh:
        return {r['frame_id']: r for r in csv.DictReader(fh)}


def load_sbf_inputs(data_root: Path, ledger: S3.SbfReadLedger) -> dict[str, Any]:
    """The 7 SBF-SEM grey frames + the 0031 brush, all through the read ledger. The manifest is consulted for the 7
    SBF-SEM rows only; no path of any other frame is ever built."""
    data_root = Path(data_root)
    rows = manifest_rows(data_root)
    imgs = {}
    for fid in S3.SBF_FRAMES:
        r = rows[fid]
        if r['modality'] != 'SBFSEM' or abs(float(r['pixel_size_nm']) - PX) > 1e-6 or r['polarity'] != 'dark':
            raise SystemExit(f'{fid}: manifest row is not a 7.0 nm/px dark-polarity SBF-SEM frame')
        img = ledger.read_png(fid, data_root / 'preprocessed' / 'images_gray' / f'{fid}.png', r['image_sha256'])
        if img.ndim != 2 or img.shape != S3.SHAPE_HW:
            raise SystemExit(f'{fid}: unexpected grey frame shape {img.shape}')
        imgs[fid] = img.astype(np.float32)
    fid = S3.SBF_LABELLED
    bpath = data_root / 'annotations' / 'masks_trinary' / f'{fid}_mask.png'
    raw = ledger.read_png(fid, bpath)
    if not set(np.unique(raw).tolist()) <= {0, 1, 255}:
        raise SystemExit(f'{fid}: stroke mask not trinary')
    align = S3.load_alignment(data_root / 'index' / 'sbfsem_alignment.json')
    if align['px_nm'] != PX:
        raise SystemExit('sbfsem_alignment.json pixel size differs from 7.0 nm/px')
    tem_ids = sorted(f for f, r in rows.items() if r['modality'] == 'TEM')
    return {'img': imgs, 'brush': raw == 1, 'brush_png_sha256': sha_file(bpath), 'align': align,
            'manifest_tem_ids': tem_ids, 'manifest_n_rows': len(rows)}


def prepare_part_b(D: Mapping[str, Any], smoke: bool, smoke_roi: int = SMOKE_ROI) -> dict[str, Any]:
    """Part B arrays, identical to ``bm_1_11_m3_sbfsem.prepare_part_b``: per-slice full-frame ``(median, MAD)``,
    bilinear alignment on the 0031 grid; ``smoke`` crops the densest-brush box."""
    fids = S3.SBF_FRAMES
    stats = {f: S3.mad_stats(D['img'][f]) for f in fids}
    vol = S3.align_stack([S3.normalize(D['img'][f], stats[f]) for f in fids], fids, D['align']['shifts'],
                         ref=S3.SBF_LABELLED)
    box = S3.densest_box(D['brush'], min(smoke_roi, *S3.SHAPE_HW)) if smoke else (0, 0, *S3.SHAPE_HW)
    rs, cs = slice(box[0], box[2]), slice(box[1], box[3])
    return {'vol': np.ascontiguousarray(vol[:, rs, cs]), 'brush': np.ascontiguousarray(D['brush'][rs, cs]),
            'stats': {f: [float(v) for v in stats[f]] for f in fids}, 'box': [int(v) for v in box]}


def isolation_report(ledger: S3.SbfReadLedger, tem_ids: Sequence[str] = (), reserved_ids: Sequence[str] = (),
                     extra_pools: Mapping[str, Sequence[str]] | None = None) -> dict[str, Any]:
    """Observed read ledger -> the E4 isolation record. ``SbfReadLedger.report`` raises ``PermissionError`` on any
    TEM / reserved / unpermitted frame, so a returned record always has ``n_reserved_frames_read == 0`` and
    ``tem_frames_opened == []``."""
    pools = {'tem': set(tem_ids), 'reserved': set(reserved_ids)}
    for k, v in (extra_pools or {}).items():
        pools[k] = set(v)
    rep = ledger.report(pools)
    out = {'frames_read': rep['frames_read'], 'frames_payload_sha256_verified': rep['frames_payload_sha256_verified'],
           'frame_read_ledger': rep['frame_read_ledger'], 'tem_frames_opened': rep['tem_frames_read'],
           'n_tem_frames_read': rep['n_tem_frames_read'], 'reserved_frames_read': rep['reserved_frames_read'],
           'n_reserved_frames_read': len(rep['reserved_frames_read']),
           'rd_m2_pool_frames_read': rep['rd_m2_pool_frames_read'],
           'fold_locked_frames_read': rep['fold_locked_frames_read'],
           'reviewed_tem_frames_read': rep['reviewed_tem_frames_read'],
           'unpermitted_frames_read': rep['unpermitted_frames_read'],
           'n_tem_ids_checked': len(pools['tem']), 'n_reserved_ids_checked': len(pools['reserved']),
           'audit': 'observed sbfsem_3d.SbfReadLedger: only the 7 SBF-SEM grey frames 0025..0031 and the 0031 brush '
                    'annotation are opened; a non-SBF-SEM frame id raises PermissionError before any byte is read'}
    if out['n_reserved_frames_read'] != 0 or out['tem_frames_opened'] != [] or out['unpermitted_frames_read']:
        raise PermissionError(f'E4 modal isolation violated: {out}')
    if not set(out['frames_read']) <= set(S3.SBF_FRAMES):
        raise PermissionError('E4 modal isolation violated: a non-SBF-SEM frame id was read')
    return out


# ================================================================================================ prompts ==
def load_m3_summary() -> dict[str, Any]:
    raw = (REPO / M3_SUMMARY).read_bytes()
    got = sha_bytes(raw)
    if got != M3_SUMMARY_SHA256:
        raise SystemExit(f'HARD STOP: {M3_SUMMARY} sha256 {got} != immutable {M3_SUMMARY_SHA256}')
    return json.loads(raw)


def build_vfm_prompt(runs_dir: Path) -> dict[str, Any]:
    """Chained-arm prompt: ``VFM_nnPU_L8`` Part B logits of slice 0031 (``[6]``) ``>= 3.127776``, saved as a packed
    full-frame mask so the 3.7 GB logit stack never has to leave this machine."""
    m3 = load_m3_summary()
    arm = m3['part_b']['arms'][VFM_PROMPT_ARM]
    if float(arm['threshold_logit']) != VFM_PROMPT_THRESHOLD:
        raise SystemExit('HARD STOP: summary_m3.json VFM_nnPU_L8 threshold differs from the frozen 3.127776')
    src = REPO / M3_LOGITS[VFM_PROMPT_ARM]
    lg = np.load(src, mmap_mode='r')
    if tuple(lg.shape) != (len(S3.SBF_FRAMES), *S3.SHAPE_HW):
        raise SystemExit(f'unexpected VFM logits shape {lg.shape}')
    mask = np.asarray(lg[len(S3.SBF_FRAMES) - 1]) >= VFM_PROMPT_THRESHOLD
    fg = S3._r(float(mask.mean()), 6)
    if fg != arm['pred_fg_frac_per_slice'][-1]:
        raise SystemExit(f'HARD STOP: rebuilt VFM 0031 mask fg {fg} != committed {arm["pred_fg_frac_per_slice"][-1]}')
    path = runs_dir / 'prompts' / VFM_PROMPT_NAME
    rec = save_mask_stack(path, mask)
    meta = {**rec, 'path': rel(path), 'source_logits': M3_LOGITS[VFM_PROMPT_ARM], 'source_logits_sha256': sha_file(src),
            'source_slice': '0031 (index 6)', 'threshold_logit': VFM_PROMPT_THRESHOLD, 'rule': 'logit >= threshold',
            'fg_frac': fg, 'n_px': int(mask.sum()), 'm3_summary': M3_SUMMARY, 'm3_summary_sha256': M3_SUMMARY_SHA256}
    write_json(runs_dir / 'prompts' / 'vfm_prompt_manifest.json', meta)
    return meta


def load_vfm_prompt(prompt_dir: Path) -> tuple[np.ndarray, dict[str, Any]]:
    meta = json.loads((prompt_dir / 'vfm_prompt_manifest.json').read_text(encoding='utf-8'))
    path = prompt_dir / VFM_PROMPT_NAME
    if sha_file(path) != meta['sha256']:
        raise SystemExit('HARD STOP: VFM prompt file differs from its manifest')
    mask = load_mask_stack(path)
    if mask.shape != S3.SHAPE_HW or mask_sha256(mask) != meta['mask_sha256']:
        raise SystemExit('HARD STOP: VFM prompt mask differs from its manifest')
    if float(meta['threshold_logit']) != VFM_PROMPT_THRESHOLD:
        raise SystemExit('HARD STOP: VFM prompt threshold differs from the frozen 3.127776')
    return mask, meta


def arm_prompts(brush: np.ndarray, vfm_mask: np.ndarray) -> dict[str, np.ndarray]:
    """One prompt mask per arm. This is the only place an arm is bound to its prompt source: the chained arm gets the
    VFM mask and nothing else."""
    out = {ARM_PROMPTED: np.asarray(brush, bool), ARM_CHAINED: np.asarray(vfm_mask, bool)}
    if out[ARM_PROMPTED].shape != out[ARM_CHAINED].shape:
        raise ValueError('prompt masks must share one grid')
    if mask_sha256(out[ARM_PROMPTED]) == mask_sha256(out[ARM_CHAINED]):
        raise ValueError('the chained-arm prompt is identical to the human brush')
    return out


# ================================================================================================ SAM 2 backend ==
class Sam2Backend:
    """The only PyTorch / transformers code path. ``track`` runs one SAM 2 video session (mask prompts on temporal
    frame 0 only) and returns the per-frame max-over-objects low-resolution logits; ``upsample`` is the processor's
    own bilinear post-processing back to the region size."""

    def __init__(self, device: str | None = None, resize_px: int = SAM2_INTERNAL_PX, allow_download: bool = False,
                 threads: int | None = None, batch: int = DEFAULT_BATCH) -> None:
        if not allow_download:
            os.environ['HF_HUB_OFFLINE'] = '1'
            os.environ['TRANSFORMERS_OFFLINE'] = '1'
        os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
        import torch
        import transformers
        from huggingface_hub import hf_hub_download
        from transformers import Sam2VideoInferenceSession, Sam2VideoModel, Sam2VideoProcessor
        self.torch = torch
        self._session_cls = Sam2VideoInferenceSession
        self.batch = max(1, int(batch))
        if threads:
            torch.set_num_threads(int(threads))
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        weights = Path(hf_hub_download(MODEL_ID, MODEL_WEIGHTS_FILE, revision=MODEL_REVISION))
        got = sha_file(weights)
        if got != MODEL_WEIGHTS_SHA256:
            raise SystemExit(f'HARD STOP: {MODEL_WEIGHTS_FILE} sha256 {got} != pinned {MODEL_WEIGHTS_SHA256}')
        self.model = Sam2VideoModel.from_pretrained(MODEL_ID, revision=MODEL_REVISION).to(self.device).eval()
        self.processor = Sam2VideoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
        vp = self.processor.video_processor
        size = {k: int(getattr(vp.size, k, None) or vp.size[k]) for k in ('height', 'width')}
        self.internal_px = int(self.model.config.image_size)
        if (size['height'], size['width']) != (self.internal_px, self.internal_px) or \
                int(self.processor.target_size) != self.internal_px:
            raise SystemExit('HARD STOP: processor size differs from model.config.image_size')
        if int(resize_px) != self.internal_px:
            raise SystemExit(f'--resize-px {resize_px} is not supported by {MODEL_ID}: the pinned checkpoint and '
                             f'processor run at {self.internal_px} x {self.internal_px} only')
        self.info = {
            'model_id': MODEL_ID, 'revision': MODEL_REVISION, 'licence': MODEL_LICENCE,
            'weights_file': MODEL_WEIGHTS_FILE, 'weights_sha256': got,
            'model_class': type(self.model).__name__, 'processor_class': type(self.processor).__name__,
            'video_processor_class': type(vp).__name__, 'transformers_version': transformers.__version__,
            'torch_version': torch.__version__, 'device': self.device,
            'device_name': torch.cuda.get_device_name(0) if self.device.startswith('cuda') else 'cpu',
            'dtype': 'float32', 'model_image_size_px': self.internal_px,
            'processor_size_px': [size['height'], size['width']],
            'processor_do_resize': bool(vp.do_resize), 'processor_resample': int(vp.resample),
            'processor_image_mean': [float(v) for v in vp.image_mean],
            'processor_image_std': [float(v) for v in vp.image_std],
            'num_maskmem': int(self.model.config.num_maskmem), 'downloads_allowed': bool(allow_download),
            'max_objects_per_session': self.batch,
            'hub_kernels_disabled': os.environ.get('USE_HUB_KERNELS') == '0',
            'forbidden_modules_absent': forbidden_modules_absent()}
        self.gpu_s = 0.0

    def _sync(self) -> None:
        if self.device.startswith('cuda'):
            self.torch.cuda.synchronize()

    def prompt_px_internal(self, objects: Sequence[np.ndarray]) -> list[int]:
        """Prompt pixels of each object after the processor's own mask resize to the internal grid (bilinear,
        antialias, ``>= 0.5``; identity for a region that is already ``internal x internal``)."""
        torch = self.torch
        out = []
        for m in objects:
            t = torch.from_numpy(np.ascontiguousarray(m)).float()[None, None]
            if tuple(t.shape[-2:]) != (self.internal_px, self.internal_px):
                t = torch.nn.functional.interpolate(t, size=(self.internal_px, self.internal_px), align_corners=False,
                                                    mode='bilinear', antialias=True)
                t = (t >= 0.5).float()
            out.append(int(t.sum().item()))
        return out

    def track(self, video_gray_u8: np.ndarray, objects: Sequence[np.ndarray]) -> dict[str, Any]:
        """``video_gray_u8``: ``(T, h, w)`` uint8 in temporal order (frame 0 = 0031). ``objects``: boolean ``(h, w)``
        mask prompts, added to frame 0 only. Returns ``lowres_max`` ``(T, g, g)`` float32 (max over objects of the
        clamped mask logits) and ``n_objects_present`` ``(T,)`` (objects with a positive object score)."""
        torch = self.torch
        if not len(objects):
            raise ValueError('track needs at least one object')
        video = np.repeat(np.asarray(video_gray_u8, np.uint8)[..., None], 3, axis=-1)
        t_n, h, w = video.shape[:3]
        objects = [np.ascontiguousarray(np.asarray(m, bool)) for m in objects]
        self._sync()
        t0 = time.perf_counter()
        best, present = None, [0] * t_n
        with torch.inference_mode():
            pv = self.processor.video_processor(videos=video, device='cpu', return_tensors='pt').pixel_values_videos[0]
            if int(pv.shape[0]) != t_n or tuple(pv.shape[-2:]) != (self.internal_px, self.internal_px):
                raise RuntimeError(f'unexpected processed video shape {tuple(pv.shape)}')
            for c0 in range(0, len(objects), self.batch):
                chunk = objects[c0:c0 + self.batch]
                session = self._session_cls(video=pv, video_height=h, video_width=w, inference_device=self.device,
                                            video_storage_device=self.device, inference_state_device=self.device,
                                            dtype=torch.float32, max_vision_features_cache_size=1)
                self.processor.add_inputs_to_inference_session(
                    inference_session=session, frame_idx=0, obj_ids=list(range(1, len(chunk) + 1)), input_masks=chunk)
                prompt_frames = sorted({f for d in session.mask_inputs_per_obj.values() for f in d})
                if prompt_frames != [0] or any(d for d in session.point_inputs_per_obj.values()):
                    raise RuntimeError(f'prompt leak: SAM 2 inputs on temporal frames {prompt_frames} (only 0 = 0031)')
                self.model(inference_session=session, frame_idx=0)
                seen = set()
                for out in self.model.propagate_in_video_iterator(session, start_frame_idx=0):
                    t = int(out.frame_idx)
                    pm = out.pred_masks.float().clamp(-LOGIT_CLAMP, LOGIT_CLAMP)      # (K, 1, g, g)
                    if int(pm.shape[0]) != len(chunk):
                        raise RuntimeError('SAM 2 returned a different number of objects')
                    cur = pm.amax(dim=0)[0]
                    if best is None:
                        best = torch.full((t_n, *cur.shape), -LOGIT_CLAMP, dtype=torch.float32, device=cur.device)
                    best[t] = torch.maximum(best[t], cur)
                    present[t] += int((out.object_score_logits.reshape(-1) > 0).sum().item())
                    seen.add(t)
                if seen != set(range(t_n)):
                    raise RuntimeError('SAM 2 propagation skipped a frame')
                del session
            lowres = best.cpu().numpy().astype(np.float32)
        self._sync()
        self.gpu_s += time.perf_counter() - t0
        return {'lowres_max': lowres, 'n_objects_present': present, 'prompt_frames': [0]}

    def upsample(self, lowres: np.ndarray, hw: Sequence[int]) -> np.ndarray:
        """``(T, g, g)`` logits -> ``(T, h, w)`` float32 through ``Sam2VideoProcessor.post_process_masks``."""
        torch = self.torch
        self._sync()
        t0 = time.perf_counter()
        with torch.inference_mode():
            x = torch.from_numpy(np.asarray(lowres, np.float32))[:, None].to(self.device)
            y = self.processor.post_process_masks([x], original_sizes=[[int(hw[0]), int(hw[1])]], binarize=False)[0]
            out = y[:, 0].float().cpu().numpy()
        self._sync()
        self.gpu_s += time.perf_counter() - t0
        return out


def propagate_stack(backend: Any, vol_u8: np.ndarray, prompt: np.ndarray, strategy: str, tile: int = TILE_PX,
                    stride: int = TILE_STRIDE, progress: Any = None) -> tuple[np.ndarray, dict[str, Any]]:
    """One (arm, strategy, order) run. ``vol_u8``: ``(Z, H, W)`` uint8 in stack order with the conditioning slice
    (0031) LAST; ``prompt``: boolean ``(H, W)`` mask of that slice (the arm's only prompt). Returns the blended
    probability ``(Z, H, W)`` float32 in the same stack order and the run statistics. ``backend`` needs ``track`` and
    ``upsample`` (``Sam2Backend``, or a NumPy stand-in in the unit tests)."""
    vol_u8 = np.asarray(vol_u8)
    prompt = np.asarray(prompt, bool)
    z_n, h, w = vol_u8.shape
    if prompt.shape != (h, w):
        raise ValueError('prompt and volume grids differ')
    cfg = STRATEGIES[strategy]
    regions = strategy_regions((h, w), strategy, tile, stride)
    acc = np.zeros((z_n, h, w), np.float32)
    wsum = np.zeros((h, w), np.float32)
    st = {'strategy': strategy, 'region': cfg['region'], 'prompt_mode': cfg['prompt_mode'], 'n_regions': len(regions),
          'n_regions_with_prompt': 0, 'n_objects': 0, 'n_object_frames': 0, 'n_objects_empty_after_internal_resize': 0,
          'prompt_px_native': int(prompt.sum()), 'prompt_px_internal_grid': 0, 'objects_per_region_max': 0,
          'prompt_frames_temporal': [0], 'prompt_frames': [PROPAGATION_ORDER[0]],
          'n_objects_present_per_temporal_frame': [0] * z_n}
    echo_i = echo_u = 0
    for i, (r0, c0, r1, c1) in enumerate(regions):
        wgt = region_weight(r1 - r0, c1 - c0)
        wsum[r0:r1, c0:c1] += wgt
        objs = prompt_objects(prompt[r0:r1, c0:c1], cfg['prompt_mode'])
        if objs and hasattr(backend, 'prompt_px_internal'):
            ppx = backend.prompt_px_internal(objs)
            st['n_objects_empty_after_internal_resize'] += int(sum(1 for v in ppx if v == 0))
            st['prompt_px_internal_grid'] += int(sum(ppx))
            objs = [o for o, v in zip(objs, ppx) if v > 0]          # PRE_REGISTRATION['empty_object_rule']
        if not objs:
            continue                                    # no prompt on 0031 here: no object, probability 0
        video = stack_to_temporal(vol_u8[:, r0:r1, c0:c1])
        res = backend.track(video, objs)
        if list(res.get('prompt_frames', [0])) != [0]:
            raise RuntimeError('prompt leak: SAM 2 inputs beyond temporal frame 0')
        prob = sigmoid(backend.upsample(res['lowres_max'], (r1 - r0, c1 - c0)))
        acc[:, r0:r1, c0:c1] += temporal_to_stack(prob) * wgt[None]
        st['n_regions_with_prompt'] += 1
        st['n_objects'] += len(objs)
        st['n_object_frames'] += len(objs) * z_n
        st['objects_per_region_max'] = max(st['objects_per_region_max'], len(objs))
        for t, v in enumerate(res.get('n_objects_present', [])):
            st['n_objects_present_per_temporal_frame'][t] += int(v)
        echo = prob[0] >= PROB_THRESHOLD                # SAM 2 echo of the conditioning frame inside this region
        pr = prompt[r0:r1, c0:c1]
        echo_i += int((echo & pr).sum())
        echo_u += int((echo | pr).sum())
        if progress is not None:
            progress(i + 1, len(regions))
    prob_full = acc / np.maximum(wsum, 1e-6)[None]
    st['cond_frame_echo_iou'] = S3._r(echo_i / echo_u) if echo_u else None
    st['cond_frame_echo_iou_note'] = ('IoU of the SAM 2 conditioning-frame output (256-grid echo of the mask prompt, '
                                      'pooled over regions) with the prompt; the scored 0031 slice is the prompt')
    return prob_full, st


def masks_from_prob(prob: np.ndarray, prompt: np.ndarray) -> np.ndarray:
    """Decision rule + ``slice_0031_rule``: ``prob >= 0.5`` on the propagated slices, the exact prompt on the last
    (conditioning) slice."""
    m = np.asarray(prob) >= PROB_THRESHOLD
    m[-1] = np.asarray(prompt, bool)
    return m


def run_key(strategy: str, arm: str, order: str) -> str:
    return f'{strategy}__{arm}__{order}'


# ================================================================================================ stages ==
def stage_prep(args, runs_dir: Path) -> dict[str, Any]:
    meta = build_vfm_prompt(runs_dir)
    log(f'prep: VFM prompt {meta["path"]} fg {meta["fg_frac"]} ({meta["n_px"]} px)')
    if args.pack_colab:
        pack = pack_colab_payload(Path(args.pack_colab), Path(args.data_root), runs_dir)
        log(f'prep: Colab payload {pack["tar"]} ({pack["bytes"] / 1e6:.1f} MB, {pack["n_files"]} files, '
            f'{pack["n_tem_files"]} TEM files)')
        meta['colab_payload'] = pack
    return meta


def pack_colab_payload(tar_path: Path, data_root: Path, runs_dir: Path) -> dict[str, Any]:
    """Uncompressed tar with ONLY: this runner, the three ``mic_agent`` files it imports, the 7 SBF-SEM grey PNGs, the
    0031 brush PNG, ``sbfsem_alignment.json``, an SBF-SEM-only copy of the manifest (7 rows) and the VFM prompt mask.
    No TEM pixel and no TEM manifest row is packed."""
    rows = manifest_rows(data_root)
    sbf_rows = [rows[f] for f in S3.SBF_FRAMES]
    if any(r['modality'] != 'SBFSEM' for r in sbf_rows):
        raise SystemExit('pack: a selected manifest row is not SBF-SEM')
    stage = runs_dir / 'colab_payload_stage'
    man_path = stage / 'manifest_mic_1_11.csv'
    man_path.parent.mkdir(parents=True, exist_ok=True)
    with man_path.open('w', newline='', encoding='utf-8') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(sbf_rows[0].keys()))
        wr.writeheader()
        wr.writerows(sbf_rows)
    files: list[tuple[Path, str]] = [(REPO / SELF_REL, SELF_REL)]
    for f in ('src/mic_agent/__init__.py', 'src/mic_agent/bm_1_11/__init__.py', 'src/mic_agent/bm_1_11/sbfsem_3d.py'):
        files.append((REPO / f, f))
    for fid in S3.SBF_FRAMES:
        files.append((data_root / 'preprocessed' / 'images_gray' / f'{fid}.png',
                      f'data/preprocessed/images_gray/{fid}.png'))
    files.append((data_root / 'annotations' / 'masks_trinary' / f'{S3.SBF_LABELLED}_mask.png',
                  f'data/annotations/masks_trinary/{S3.SBF_LABELLED}_mask.png'))
    files.append((data_root / 'index' / 'sbfsem_alignment.json', 'data/index/sbfsem_alignment.json'))
    files.append((man_path, 'data/index/manifest_mic_1_11.csv'))
    files.append((runs_dir / 'prompts' / VFM_PROMPT_NAME, f'prompts/{VFM_PROMPT_NAME}'))
    files.append((runs_dir / 'prompts' / 'vfm_prompt_manifest.json', 'prompts/vfm_prompt_manifest.json'))
    files.append((REPO / LICENSING_MD, LICENSING_MD))           # MF-3: the infer-stage licence guard needs it remotely
    listing = []
    for src, arc in files:
        if not src.is_file():
            raise SystemExit(f'pack: missing {src}')
        fid = next((f for f in rows if f in Path(arc).name and rows[f]['modality'] == 'TEM'), None)
        if fid is not None or '/Os80_' in arc:
            raise SystemExit(f'pack: refusing a TEM-derived file {arc}')
        listing.append({'arcname': arc, 'bytes': src.stat().st_size, 'sha256': sha_file(src)})
    pm = stage / 'payload_manifest.json'
    write_json(pm, {'files': listing, 'n_tem_files': 0, 'n_manifest_rows': len(sbf_rows),
                    'frames': list(S3.SBF_FRAMES), 'model_revision': MODEL_REVISION})
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, 'w') as tf:
        for src, arc in files:
            tf.add(src, arcname=arc)
        tf.add(pm, arcname='payload_manifest.json')
    return {'tar': rel(tar_path), 'bytes': tar_path.stat().st_size, 'sha256': sha_file(tar_path),
            'n_files': len(listing) + 1, 'n_tem_files': 0, 'files': [f['arcname'] for f in listing]}


def stage_infer(args, runs_dir: Path) -> dict[str, Any]:
    licence_precheck = licensing_row_present(LICENSING_MD)      # MF-3 (L-2): before any frame read or model download
    if not licence_precheck['present']:
        raise SystemExit(f'HARD STOP (L-2): {LICENSING_MD} lacks the pinned {MODEL_ID}@{MODEL_REVISION} '
                         f'{MODEL_LICENCE} row; refusing to initialise or download the model')
    smoke = bool(args.smoke)
    t_start = time.time()
    src_sha = source_hashes()
    ledger = S3.SbfReadLedger(S3.SBF_FRAMES, REPO)
    D = load_sbf_inputs(Path(args.data_root), ledger)
    PB = prepare_part_b(D, smoke, args.smoke_roi)
    iso = isolation_report(ledger, D['manifest_tem_ids'])
    prompt_dir = Path(args.prompt_dir) if args.prompt_dir else runs_dir.parent / 'prompts' if smoke else \
        runs_dir / 'prompts'
    vfm_full, vfm_meta = load_vfm_prompt(prompt_dir)
    b = PB['box']
    prompts = arm_prompts(PB['brush'], vfm_full[b[0]:b[2], b[1]:b[3]])
    vol_u8 = to_rgb_gray_u8(PB['vol'])
    rgb_sha = sha_bytes(vol_u8.tobytes())
    _, perm = S3.permute_z_order(np.arange(len(S3.SBF_FRAMES)), seed=S3.SHUFFLE_SEED)
    stacks = {'natural': vol_u8, 'shuffled_z': vol_u8[perm]}
    strategies = [s for s in STRATEGIES if s in args.strategies.split(',')] if args.strategies else list(STRATEGIES)
    arms = [a for a in ARMS if a in args.arms.split(',')] if args.arms else list(ARMS)
    log(f'infer ({"SMOKE" if smoke else "FULL"}): box {b}; strategies {strategies}; arms {arms}; perm {perm}')
    backend = Sam2Backend(args.device, args.resize_px, args.allow_download, args.threads, args.batch)
    log(f'  model {MODEL_ID}@{MODEL_REVISION[:12]} on {backend.info["device_name"]} '
        f'(transformers {backend.info["transformers_version"]}, torch {backend.info["torch_version"]})')
    runs: dict[str, Any] = {}
    for strategy in strategies:
        for arm in arms:
            for order in ORDERS:
                key = run_key(strategy, arm, order)
                g0, t0, last = backend.gpu_s, time.time(), [time.time()]

                def progress(i, n, key=key, last=last):
                    if time.time() - last[0] > 60 or i == n:
                        last[0] = time.time()
                        log(f'    {key}: region {i}/{n} | SAM 2 wall {backend.gpu_s:.0f} s')
                prob, st = propagate_stack(backend, stacks[order], prompts[arm], strategy, args.tile_px,
                                           args.tile_stride, progress)
                masks = masks_from_prob(prob, prompts[arm])
                rec = save_mask_stack(runs_dir / 'masks' / f'{key}.npz', masks)
                st.update({'arm': arm, 'order': order, 'prompted': ARMS[arm]['prompted'],
                           'prompt_source': ARMS[arm]['prompt_source'], 'prompt_mask_sha256': mask_sha256(prompts[arm]),
                           'stack_order_frames': [S3.SBF_FRAMES[i][-4:] for i in (perm if order == 'shuffled_z'
                                                                                 else range(len(perm)))],
                           'temporal_order_frames': [S3.SBF_FRAMES[i][-4:] for i in
                                                     (perm if order == 'shuffled_z' else list(range(len(perm))))[::-1]],
                           'sam2_wall_s': round(backend.gpu_s - g0, 2), 'wall_s': round(time.time() - t0, 2),
                           'pred_fg_frac_per_slice': [S3._r(float(m.mean()), 6) for m in masks],
                           'prob_ge_frac_per_slice': {f'{thr:.1f}': [S3._r(float((p >= thr).mean()), 6) for p in prob]
                                                      for thr in (0.3, 0.5, 0.7)},
                           'mask_file': rec})
                runs[key] = st
                log(f'  {key}: {st["n_objects"]} objects / {st["n_regions_with_prompt"]} of {st["n_regions"]} '
                    f'regions, SAM 2 {st["sam2_wall_s"]} s, fg {st["pred_fg_frac_per_slice"]}')
                del prob, masks
    man = {'schema_version': 'bm_1_11_dec41e_e4_infer_manifest/v1', 'date_jst': DATE_JST,
           'mode': 'smoke' if smoke else 'full', 'argv': list(sys.argv[1:]), 'source_sha256': src_sha,
           'model': backend.info, 'box_native_rc': b, 'volume_shape': list(PB['vol'].shape), 'px_nm': PX,
           'part_b_stats': PB['stats'], 'rgb_gray_u8_stack_sha256': rgb_sha,
           'alignment_shifts_px': D['align']['shifts'], 'perm': perm,
           'perm_frames': [S3.SBF_FRAMES[i][-4:] for i in perm], 'propagation_order': list(PROPAGATION_ORDER),
           'tile_px': int(args.tile_px), 'tile_stride_px': int(args.tile_stride), 'resize_px': int(args.resize_px),
           'batch': int(args.batch), 'batch_note': BATCH_NOTE,
           'prompts': {ARM_PROMPTED: {'sha256': mask_sha256(prompts[ARM_PROMPTED]),
                                      'n_px': int(prompts[ARM_PROMPTED].sum()),
                                      'brush_png_sha256': D['brush_png_sha256']},
                       ARM_CHAINED: {'sha256': mask_sha256(prompts[ARM_CHAINED]),
                                     'n_px': int(prompts[ARM_CHAINED].sum()), 'vfm_prompt_manifest': vfm_meta}},
           'modality_isolation': iso, 'runs': runs, 'sam2_wall_s_total': round(backend.gpu_s, 2),
           'gpu_hours': round(backend.gpu_s / 3600.0, 4), 'wall_s': round(time.time() - t_start, 1),
           'strategies_run': strategies, 'arms_run': arms,
           'forbidden_modules_absent_after_run': forbidden_modules_absent(),
           'data_root_is_repo_default': Path(args.data_root).resolve() == (REPO / DATA_REL).resolve()}
    man['licensing_md_precheck'] = licence_precheck             # MF-3: recorded before the model was initialised
    write_json(runs_dir / 'infer_manifest.json', man)
    log(f'infer done: SAM 2 wall {backend.gpu_s:.1f} s ({man["gpu_hours"]} h); manifest '
        f'{rel(runs_dir / "infer_manifest.json")}')
    return man


# ================================================================================================ scoring ==
def qc_panel(masks: np.ndarray, vol6: np.ndarray, px_nm: float = PX) -> dict[str, Any]:
    """Part B continuity / Z-persistence / paired Z-pitch width of one aligned boolean stack. Body identical to
    ``bm_1_11_m3_sbfsem._qc_job`` (frozen ``sbfsem_3d`` helpers only); ``vol6`` is the normalised 0031 slice."""
    masks = np.asarray(masks, bool)
    panel, arr = S3.continuity_panel(masks, px_nm)
    thick = S3.paired_zpitch_thickness(vol6, masks, arr['sites'], arr['normals'], arr['runs'], px_nm)
    d = S3.distance_maps_px(masks[-1:])[0]
    tol = S3.Z_MATCH_NM / px_nm
    agree = []
    for z in range(len(masks) - 1):
        sk = S3.skeleton_sites(masks[z], 200000)
        agree.append(S3._r(float((S3._lookup(d, sk) <= tol).mean())) if len(sk) else None)
    return {**panel, 'thickness_3d': thick, 'share_of_slice_centreline_within_50nm_of_registered_copy': agree}


def _qc_job(job):
    name, kind, path, thr, perm = job
    if kind == 'masks':
        masks = load_mask_stack(Path(path))
    else:                                               # 'logits': an RD-M3 Part B logit stack (parity reference)
        vol = np.load(path, mmap_mode='r')
        b = _G['box']
        masks = np.asarray(vol[:, b[0]:b[2], b[1]:b[3]]) >= thr
    if perm is not None:
        masks = masks[perm]
    return name, qc_panel(masks, _G['vol6'])


def headline(panel: Mapping[str, Any]) -> dict[str, Any]:
    zp = panel['z_persistence']
    pair = panel['thickness_3d']['z_pitch_pair_nm']
    share = [v for v in panel['share_of_slice_centreline_within_50nm_of_registered_copy'] if v is not None]
    fg = panel['pred_fg_frac_per_slice']
    return {'inter_slice_iou': panel['inter_slice_iou']['mean'],
            'inter_slice_cl_f1_50nm': panel['inter_slice_cl_f1_50nm']['mean'],
            'persist_ge3_slices': zp['persist_ge3_slices'],
            'persist_ge3_shifted_null': zp['shifted_null']['persist_ge3_slices'],
            'persist_ge3_minus_null': zp['persist_ge3_minus_null'],
            'mean_run_length_slices': panel['mean_run_length_slices'], 'n_sites_0031': zp['n_sites'],
            'apparent_width_3d_normal_median_nm_50nm_pitch': pair['50_nm']['median_nm'],
            'apparent_width_3d_normal_median_nm_70nm_pitch': pair['70_nm']['median_nm'],
            'apparent_width_n_sites': pair['50_nm']['n_sites'],
            'share_within_50nm_of_registered_copy_mean': S3._r(float(np.mean(share))) if share else None,
            'pred_fg_frac_0031': fg[-1], 'pred_fg_frac_min_0025_0030': min(fg[:-1]),
            'pred_fg_frac_max_0025_0030': max(fg[:-1])}


def m3_reference(m3: Mapping[str, Any]) -> dict[str, Any]:
    """Committed RD-M3 Part B rows, quoted verbatim from the immutable ``summary_m3.json``."""
    out = {}
    for arm in ('Registered-Copy', 'Registered-Copy_pred', '2D_slice_indep', 'VFM_nnPU_L8'):
        rec = m3['part_b']['arms'][arm]
        h = headline(rec)
        h['threshold_logit'] = rec.get('threshold_logit')
        drop = (m3['part_b']['shuffled_z']['arms'].get(arm) or {}).get('drop')
        h['shuffled_z_drop'] = drop
        out[arm] = h
    return out


def _json_diff(a: Any, b: Any, path: str = '') -> list[dict[str, Any]]:
    """Leaf-by-leaf differences of two JSON-like values (``abs_diff`` for numbers)."""
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        out = []
        for k in sorted(set(a) | set(b)):
            out += _json_diff(a.get(k), b.get(k), f'{path}.{k}' if path else str(k))
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out += _json_diff(x, y, f'{path}[{i}]')
        return out
    if a == b:
        return []
    num = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (a, b))
    return [{'path': path, 'e4_scorer': a, 'summary_m3': b, 'abs_diff': S3._r(abs(a - b), 6) if num else None}]


PARITY_PANEL_KEYS = ('inter_slice_iou', 'inter_slice_cl_f1_50nm', 'z_persistence', 'mean_run_length_slices',
                     'pred_fg_frac_per_slice', 'thickness_3d',
                     'share_of_slice_centreline_within_50nm_of_registered_copy')


def parity_check(recomputed: Mapping[str, Any], m3: Mapping[str, Any]) -> dict[str, Any]:
    """This script's scorer vs the committed RD-M3 numbers, on the same saved logits and the committed (6-decimal)
    thresholds. ``headline_parity``: every headline number equal; ``exact_parity``: every panel field equal."""
    out: dict[str, Any] = {'arms': {}}
    keys = ('inter_slice_iou', 'inter_slice_cl_f1_50nm', 'persist_ge3_slices', 'persist_ge3_shifted_null',
            'mean_run_length_slices', 'n_sites_0031', 'apparent_width_3d_normal_median_nm_50nm_pitch',
            'apparent_width_3d_normal_median_nm_70nm_pitch', 'apparent_width_n_sites',
            'share_within_50nm_of_registered_copy_mean')
    head_ok, full_ok, worst = True, True, 0.0
    for arm, panel in recomputed.items():
        ref = m3['part_b']['arms'][arm]
        a, b = headline(panel), headline(ref)
        head = {k: {'e4_scorer': a[k], 'summary_m3': b[k], 'equal': a[k] == b[k]} for k in keys}
        got = json.loads(canonical_json_bytes({k: panel[k] for k in PARITY_PANEL_KEYS}))
        diffs = _json_diff(got, {k: ref[k] for k in PARITY_PANEL_KEYS})
        out['arms'][arm] = {'headline': head, 'headline_equal': all(v['equal'] for v in head.values()),
                            'full_panel_json_equal': not diffs, 'n_differing_fields': len(diffs),
                            'differing_fields': diffs[:20], 'threshold_logit_used': ref.get('threshold_logit')}
        head_ok = head_ok and out['arms'][arm]['headline_equal']
        full_ok = full_ok and not diffs
        worst = max([worst] + [d['abs_diff'] for d in diffs if d['abs_diff'] is not None])
    out.update({'headline_parity': bool(head_ok), 'exact_parity': bool(full_ok),
                'max_abs_numeric_diff': S3._r(worst, 6),
                'method': 'qc_panel of this script applied to the saved RD-M3 Part B seed-mean logits at the committed '
                          'thresholds, compared field by field with the immutable summary_m3.json',
                'note': 'summary_m3.json stores each decision threshold rounded to 6 decimals while RD-M3 applied the '
                        'unrounded quantile. The 1e-4 differences listed in differing_fields are consistent with the '
                        '6-decimal threshold rounding in summary_m3.json; exclusive causation was not re-tested '
                        'against the unrounded threshold mask'})
    return out


def export_figures(fig_dir: Path, vol: np.ndarray, brush: np.ndarray, masks: Mapping[str, np.ndarray], box,
                   smoke: bool) -> dict[str, Any]:
    """Metadata-stripped XY / XZ / YZ PNGs (same crop rule, colours and scale bars as RD-M3 ``export_figures``).
    ``masks``: boolean ``(7, H, W)`` stacks keyed ``prompted`` / ``chained`` (primary strategy), ``vfm`` (committed
    VFM_nnPU_L8) and ``<strategy>::chained`` for the strategy comparison."""
    col = {'prediction': (255, 0, 200), 'brush': (0, 230, 0), 'registered_copy': (0, 230, 255)}
    h, w = brush.shape
    size = min(512, h, w)
    sub = brush.copy()
    c_lo = max(0, S3.VAL_COLS[0] - box[1])
    if c_lo < w - size:
        sub[:, :c_lo] = False
    cb = S3.densest_box(sub, size, stride=32)
    rs, cs = slice(cb[0], cb[2]), slice(cb[1], cb[3])
    lo, hi = np.percentile(vol[:, rs, cs], (0.5, 99.5))
    k = 2
    files: dict[str, np.ndarray] = {}

    def gray(a):
        return S3.gray_u8(a, (lo, hi))

    def xy(z: int, pred: np.ndarray, ref: np.ndarray, ref_color, label: str | None = None) -> np.ndarray:
        rgb = gray(vol[z][rs, cs])
        rgb = S3.tint(rgb, S3.contour(ref[rs, cs], 1), ref_color, 1.0)
        rgb = S3.tint(rgb, S3.contour(pred[z][rs, cs], 1), col['prediction'], 1.0)
        rgb = S3.upscale(rgb, k)
        rgb = S3.draw_scale_bar(rgb, PX / k, 1000.0, '1000 nm')
        if label:
            head = S3.draw_label(np.zeros((20, rgb.shape[1], 3), np.uint8), label, (4, 2), 13)
            rgb = np.concatenate([head, rgb])
        return rgb

    for short in ('prompted', 'chained'):
        ref = masks[short][-1]                         # the arm's own 0031 prompt = its Registered-Copy reference
        for z, tag in ((6, '0031'), (3, '0028'), (0, '0025')):
            files[f'e4_xy_{tag}_{short}.png'] = xy(z, masks[short], ref, col['brush'] if short == 'prompted' and z == 6
                                                   else col['registered_copy'])
    comp = [xy(3, masks[f'{s}::chained'], masks['chained'][-1], col['registered_copy'], s) for s in STRATEGIES
            if f'{s}::chained' in masks]
    if comp:
        files['e4_xy_0028_chained_strategy_compare.png'] = np.concatenate(comp, axis=1)
    row = cb[0] + int(np.argmax(brush[rs, cs].sum(1)))
    colx = cb[1] + int(np.argmax(brush[rs, cs].sum(0)))
    pad_w, head_h = 84, 20

    def strip(zw_img, zw_pred, zw_ref, pitch: float, label: str) -> np.ndarray:
        g = S3.stretch_z(gray(zw_img), pitch, PX, k)
        ref = S3.stretch_z(np.repeat(zw_ref[None], zw_img.shape[0], 0), pitch, PX, k)
        pr = S3.stretch_z(zw_pred, pitch, PX, k)
        g = S3.tint(g, S3.contour(ref, 1), col['registered_copy'], 1.0)
        g = S3.tint(g, S3.contour(pr, 1), col['prediction'], 1.0)
        g = np.concatenate([np.zeros((g.shape[0], pad_w, 3), np.uint8), g], axis=1)
        g = S3.draw_scale_bar(g, PX / k, 200.0, 'Z 200 nm', vertical=True, corner='bl', margin=6)
        head = S3.draw_label(np.zeros((head_h, g.shape[1], 3), np.uint8), label, (pad_w + 4, 2), 13)
        return np.concatenate([head, g])

    def reslice(axis: str, pitch: float) -> np.ndarray:
        rows_ = []
        for short, label in (('prompted', ARM_PROMPTED), ('chained', ARM_CHAINED), ('vfm', 'VFM_nnPU_L8 (RD-M3)')):
            if short not in masks:
                continue
            m = masks[short]
            if axis == 'xz':
                img, p, ref = vol[:, row, cs], m[:, row, cs], m[-1][row, cs]
            else:
                img, p, ref = vol[:, rs, colx], m[:, rs, colx], m[-1][rs, colx]
            rows_.append(strip(img, p, ref, pitch, f'{label} vs its 0031 copy, {int(pitch)} nm/slice'))
        out = np.concatenate(rows_ + [np.zeros((40, rows_[0].shape[1], 3), np.uint8)])
        return S3.draw_scale_bar(out, PX / k, 500.0, '500 nm', margin=8)

    for pitch in S3.Z_PITCHES_NM:
        files[f'e4_xz_reslice_{int(pitch)}nm.png'] = reslice('xz', pitch)
        files[f'e4_yz_reslice_{int(pitch)}nm.png'] = reslice('yz', pitch)
    man = {'metadata_stripped': True, 'attribution': S3.DATASET_ATTRIBUTION, 'files': {},
           'crop_box_part_b_grid_rc': [int(v) for v in cb], 'part_b_box_native_rc': [int(v) for v in box],
           'xz_row': int(row), 'yz_col': int(colx), 'px_nm': PX, 'display_upscale': k,
           'z_pitches_nm': list(S3.Z_PITCHES_NM),
           'colours': {'sam2_or_vfm_prediction_contour': col['prediction'], 'brush_contour_0031': col['brush'],
                       'arm_0031_prompt_copied_through_z': col['registered_copy']},
           'content': f'aligned 0025..0031 stack (z = 0..6, 0031 grid); E4 SAM 2.1 Part B qualitative propagation QC '
                      f'visuals, primary strategy {PRIMARY_STRATEGY}; no labels exist on 0025..0030',
           'banners': 'strategy / arm name labels only', 'personal_data': 'none', 'smoke': bool(smoke)}
    for name, rgb in files.items():
        r = S3.write_png_stripped(fig_dir / name, rgb)
        man['files'][name] = {'path': rel(fig_dir / name), **r}
    write_json(fig_dir / 'manifest.json', man)
    return man


def stage_score(args, runs_dir: Path, out_dir: Path) -> dict[str, Any]:
    smoke = bool(args.smoke)
    t_start = time.time()
    m3 = load_m3_summary()
    inf = json.loads((runs_dir / 'infer_manifest.json').read_text(encoding='utf-8'))
    if inf['mode'] != ('smoke' if smoke else 'full'):
        raise SystemExit('infer manifest mode differs from the requested mode')
    if inf['model']['revision'] != MODEL_REVISION or inf['model']['weights_sha256'] != MODEL_WEIGHTS_SHA256:
        raise SystemExit('HARD STOP: infer manifest model pin differs from this script')
    licence_row = licensing_row_present(LICENSING_MD)
    if not licence_row['present']:
        raise SystemExit('HARD STOP (L-2): submission/LICENSING.md lacks the pinned SAM 2.1 Apache-2.0 row')
    licence_row.update({
        'verified': 'row present at scoring; file SHA-256 recorded in sha256',
        'chronology': {'machine_verified_before_first_download': False, 'status': 'UNVERIFIED_SELF_REPORTED',
                       'infer_stage_precheck_recorded': 'licensing_md_precheck' in inf,
                       'disclosure': LICENCE_CHRONOLOGY_DISCLOSURE, 'enforcement_now': LICENCE_ENFORCEMENT}})
    src_score = source_hashes()
    ivs = infer_vs_score_record(runs_dir, (runs_dir / 'smoke_report' if smoke else out_dir) / INFER_DIFF_NAME, inf)
    if ivs['score_stage_sha256'] != src_score[SELF_REL]:
        raise SystemExit('HARD STOP: the runner changed on disk while scoring')
    commands = {'infer': command_string(inf['argv']), 'score': command_string(sys.argv[1:])}
    commands_check = {'infer': check_command(commands['infer'], inf['argv']),
                      'score': check_command(commands['score'], sys.argv[1:])}
    if any(not v['shlex_round_trip'] or v['bash_n_returncode'] != 0 for v in commands_check.values()):
        raise SystemExit(f'HARD STOP (MF-2): a recorded command is not shell-safe: {commands_check}')
    split = json.loads((REPO / SPLIT_JSON).read_text(encoding='utf-8'))
    ledger = S3.SbfReadLedger(S3.SBF_FRAMES, REPO)
    D = load_sbf_inputs(REPO / DATA_REL, ledger)
    PB = prepare_part_b(D, smoke, args.smoke_roi)
    reserved = list(split['reserved_prospective_pool']['frames'])
    if set(reserved) & set(S3.SBF_FRAMES):
        raise SystemExit('HARD STOP: a reserved frame id is an SBF-SEM frame')
    iso = isolation_report(ledger, D['manifest_tem_ids'], reserved,
                           {'rd_m2_pool': split['rd_m2_unlabelled_pool']['frames'],
                            'fold_locked': split['fold_locked_unlabelled']})
    iso['infer_stage'] = inf['modality_isolation']
    if inf['modality_isolation']['n_reserved_frames_read'] != 0 or inf['modality_isolation']['tem_frames_opened']:
        raise SystemExit('HARD STOP: the infer stage read a TEM / reserved frame')
    box = PB['box']
    if inf['box_native_rc'] != box or inf['volume_shape'] != list(PB['vol'].shape):
        raise SystemExit('infer manifest grid differs from the rebuilt Part B grid')
    grid_parity = {'volume_shape': list(PB['vol'].shape), 'summary_m3_volume_shape': m3['part_b']['volume_shape'],
                   'box_native_rc': box, 'summary_m3_box_native_rc': m3['part_b']['box_native_rc'],
                   'part_b_stats_equal_summary_m3': PB['stats'] == {
                       k: [float(x) for x in v] for k, v in m3['data']['normalisation']['part_b_stats'].items()},
                   'alignment_shifts_equal_summary_m3': {k: list(v) for k, v in D['align']['shifts'].items()} ==
                   {k: list(v) for k, v in m3['data']['alignment']['shifts_px'].items()},
                   'infer_stage_part_b_stats_equal': inf['part_b_stats'] == PB['stats'],
                   'infer_stage_rgb_stack_sha256': inf['rgb_gray_u8_stack_sha256'],
                   'local_rgb_stack_sha256': sha_bytes(to_rgb_gray_u8(PB['vol']).tobytes()),
                   'brush_px': int(D['brush'].sum()),
                   'summary_m3_brush_px': m3['data']['target_contract_0031_full']['n_brush']}
    grid_parity['infer_stage_rgb_stack_bit_identical'] = (grid_parity['infer_stage_rgb_stack_sha256'] ==
                                                          grid_parity['local_rgb_stack_sha256'])
    if not smoke:
        check_input_parity(grid_parity)
    vfm_full, vfm_meta = load_vfm_prompt(runs_dir.parent / 'prompts' if smoke else runs_dir / 'prompts')
    prompts = arm_prompts(PB['brush'], vfm_full[box[0]:box[2], box[1]:box[3]])
    for arm in ARMS:
        if inf['prompts'][arm]['sha256'] != mask_sha256(prompts[arm]):
            raise SystemExit(f'HARD STOP: {arm} prompt of the infer stage differs from the local prompt')
    _, perm = S3.permute_z_order(np.arange(len(S3.SBF_FRAMES)), seed=S3.SHUFFLE_SEED)
    if perm != inf['perm'] or perm != m3['part_b']['shuffled_z']['perm']:
        raise SystemExit('HARD STOP: shuffled-Z permutation differs from RD-M3 Part B')
    strategies, arms = inf['strategies_run'], inf['arms_run']
    if not smoke and (strategies != list(STRATEGIES) or arms != list(ARMS)):
        raise SystemExit('HARD STOP: the full run must hold every frozen strategy and both arms')

    # ---- verify the downloaded masks, build the QC job list ---------------------------------------------------
    jobs = []
    for strategy in strategies:
        for arm in arms:
            for order in ORDERS:
                key = run_key(strategy, arm, order)
                p = runs_dir / 'masks' / f'{key}.npz'
                rec = inf['runs'][key]['mask_file']
                if sha_file(p) != rec['sha256']:
                    raise SystemExit(f'HARD STOP: {p.name} differs from the infer manifest')
                jobs.append((key, 'masks', str(p), None, None))
            jobs.append((run_key(strategy, arm, 'permuted_natural'), 'masks',
                         str(runs_dir / 'masks' / f'{run_key(strategy, arm, "natural")}.npz'), None, perm))
    for strategy in strategies:                         # 0031 slice == exact prompt (conditioning frame rule)
        for arm in arms:
            for order in ORDERS:
                m = load_mask_stack(runs_dir / 'masks' / f'{run_key(strategy, arm, order)}.npz')
                if not np.array_equal(m[-1], prompts[arm]):
                    raise SystemExit('HARD STOP: slice 0031 of a mask stack is not the exact prompt')
    parity_arms = {}
    if not args.skip_parity and not smoke:
        for arm in ('VFM_nnPU_L8', '2D_slice_indep'):
            thr = float(m3['part_b']['arms'][arm]['threshold_logit'])
            jobs.append((f'parity::{arm}', 'logits', str(REPO / M3_LOGITS[arm]), thr, None))
    _G.update({'vol6': PB['vol'][-1], 'box': box})
    log(f'score ({"SMOKE" if smoke else "FULL"}): {len(jobs)} QC jobs on {args.workers} workers')
    with mp.get_context('fork').Pool(max(1, int(args.workers))) as pool:
        qc = dict(pool.map(_qc_job, jobs, chunksize=1))
    for k in list(qc):
        if k.startswith('parity::'):
            parity_arms[k.split('::', 1)[1]] = qc.pop(k)
    parity = parity_check(parity_arms, m3) if parity_arms and not smoke else {
        'exact_parity': None, 'status': 'NOT_RUN (smoke ROI or --skip-parity)'}
    if not smoke and not args.skip_parity:
        log(f'scorer parity: headline {parity["headline_parity"]}, every field {parity["exact_parity"]}, max abs '
            f'numeric diff {parity["max_abs_numeric_diff"]}')
        if not parity['headline_parity']:
            raise SystemExit('HARD STOP: the E4 scorer does not reproduce the summary_m3.json headline numbers')

    # ---- per arm / strategy records -----------------------------------------------------------------------------
    arms_out: dict[str, Any] = {}
    shuf_out: dict[str, Any] = {
        'seed': S3.SHUFFLE_SEED, 'perm': perm, 'perm_frames': [S3.SBF_FRAMES[i][-4:] for i in perm],
        'definition': 'shuffled[i] = natural[perm[i]]; 0025..0030 deranged, 0031 kept at z = 6 (identical permutation '
                      'to RD-M3 Part B); SAM 2 is re-propagated from 0031 through the shuffled stack and continuity is '
                      'measured in the shuffled stack order with the same fixed decision rule',
        'strategies': {}}
    for arm in arms:
        rec = {**ARMS[arm], 'prompt_frames': [PROPAGATION_ORDER[0]], 'prompt_slices_unlabelled_0025_0030': [],
               'prompt': inf['prompts'][arm], 'threshold_prob': PROB_THRESHOLD, 'threshold_logit': 0.0,
               'mask_source': 'sam2_video_propagation', 'strategies': {}}
        for strategy in strategies:
            nat = qc[run_key(strategy, arm, 'natural')]
            run = inf['runs'][run_key(strategy, arm, 'natural')]
            rec['strategies'][strategy] = {**nat, 'headline': headline(nat), 'primary': strategy == PRIMARY_STRATEGY,
                                           'run': run}
            sh = qc[run_key(strategy, arm, 'shuffled_z')]
            pn = qc[run_key(strategy, arm, 'permuted_natural')]
            shuf_out['strategies'].setdefault(strategy, {})[arm] = {
                'method': 're-propagation of SAM 2 on the shuffled-Z stack',
                'drop': S3.shuffled_z_drop(nat, sh),
                'shuffled': {k: v for k, v in sh.items() if k != 'thickness_3d'},
                'run': inf['runs'][run_key(strategy, arm, 'shuffled_z')],
                'permuted_natural_masks_diagnostic': {
                    'method': 'natural-order SAM 2 masks permuted (no re-propagation); secondary diagnostic',
                    'drop': S3.shuffled_z_drop(nat, pn)}}
        if PRIMARY_STRATEGY in rec['strategies']:
            rec['primary_strategy'] = PRIMARY_STRATEGY
            rec['primary_headline'] = rec['strategies'][PRIMARY_STRATEGY]['headline']
        arms_out[arm] = rec
    S3.validate_zpitch_pair(arms_out)

    # ---- figures ------------------------------------------------------------------------------------------------
    fig_dir = runs_dir / 'figures'
    fmasks: dict[str, np.ndarray] = {}
    fig_strategy = PRIMARY_STRATEGY if PRIMARY_STRATEGY in strategies else strategies[0]
    for short, arm in (('prompted', ARM_PROMPTED), ('chained', ARM_CHAINED)):
        if arm in arms:
            fmasks[short] = load_mask_stack(runs_dir / 'masks' / f'{run_key(fig_strategy, arm, "natural")}.npz')
    if ARM_CHAINED in arms:
        for s in strategies:
            fmasks[f'{s}::chained'] = load_mask_stack(runs_dir / 'masks' / f'{run_key(s, ARM_CHAINED, "natural")}.npz')
    if (REPO / M3_LOGITS['VFM_nnPU_L8']).is_file():
        lg = np.load(REPO / M3_LOGITS['VFM_nnPU_L8'], mmap_mode='r')
        fmasks['vfm'] = np.asarray(lg[:, box[0]:box[2], box[1]:box[3]]) >= VFM_PROMPT_THRESHOLD
    fig_man = export_figures(fig_dir, PB['vol'], PB['brush'], fmasks, box, smoke) \
        if {'prompted', 'chained'} <= set(fmasks) else {'files': {}}
    del fmasks

    # ---- comparison table -----------------------------------------------------------------------------------------
    ref = m3_reference(m3)
    table = []
    for name in ('Registered-Copy', 'Registered-Copy_pred', '2D_slice_indep', 'VFM_nnPU_L8'):
        d = ref[name]['shuffled_z_drop'] or {}
        table.append({'arm': name, 'strategy': None, 'source': f'{M3_SUMMARY} part_b.arms (committed RD-M3, verbatim)',
                      'prompted': None, **{k: v for k, v in ref[name].items() if k != 'shuffled_z_drop'},
                      'shuffled_z_iou_drop': (d.get('inter_slice_iou') or {}).get('drop'),
                      'shuffled_z_persist_ge3_drop': (d.get('persist_ge3_slices') or {}).get('drop'),
                      'shuffled_z_drops_cleanly': d.get('continuity_drops_cleanly')})
    for strategy in strategies:
        for arm in arms:
            d = shuf_out['strategies'][strategy][arm]['drop']
            table.append({'arm': arm, 'strategy': strategy, 'primary': strategy == PRIMARY_STRATEGY,
                          'source': f'{OUT_REL}/{SUMMARY_NAME} arms.{arm}.strategies.{strategy}',
                          'prompted': ARMS[arm]['prompted'], **arms_out[arm]['strategies'][strategy]['headline'],
                          'threshold_logit': 0.0,
                          'shuffled_z_iou_drop': d['inter_slice_iou']['drop'],
                          'shuffled_z_persist_ge3_drop': d['persist_ge3_slices']['drop'],
                          'shuffled_z_drops_cleanly': d['continuity_drops_cleanly']})

    disclosure = internal_resize_disclosure((box[2] - box[0], box[3] - box[1]), PX, inf['tile_px'],
                                            inf['tile_stride_px'], inf['model']['model_image_size_px'])
    disclosure['runtime_processor_size_px'] = inf['model']['processor_size_px']
    disclosure['strategies']['fullframe_1024_cc']['comparison_scope'] = FULLFRAME_SCOPE
    disclosure['runtime_processor_resample'] = inf['model']['processor_resample']
    internal = int(inf['model']['model_image_size_px'])
    for strategy in strategies:
        regions = strategy_regions(PB['brush'].shape, strategy, inf['tile_px'], inf['tile_stride_px'])
        area_native = sum((r1 - r0) * (c1 - c0) for r0, c0, r1, c1 in regions)
        recs = {}
        for arm in arms:
            run = inf['runs'][run_key(strategy, arm, 'natural')]
            native_sum = int(sum(int(prompts[arm][r0:r1, c0:c1].sum()) for r0, c0, r1, c1 in regions))
            frac_native = native_sum / area_native
            frac_internal = run['prompt_px_internal_grid'] / (len(regions) * internal * internal)
            present = run['n_objects_present_per_temporal_frame']
            recs[arm] = {
                'prompt_px_native': run['prompt_px_native'],
                'prompt_px_native_summed_over_regions': native_sum,
                'prompt_px_internal_grid_summed_over_regions': run['prompt_px_internal_grid'],
                'prompt_area_ratio_internal_over_native': S3._r(frac_internal / frac_native) if frac_native else None,
                'n_objects_submitted': run['n_objects'],
                'n_objects_empty_after_internal_resize': run['n_objects_empty_after_internal_resize'],
                'cond_frame_echo_iou': run['cond_frame_echo_iou'],
                'n_objects_with_positive_object_score_at_0031': present[0],
                'n_objects_with_positive_object_score_at_0025': present[-1],
                'note': 'tiles overlap, so pixel and object counts of the tiled strategies are sums over tiles'}
        disclosure['strategies'][strategy]['prompt_px'] = recs

    gpu_h = float(inf['gpu_hours'])
    smoke_man = runs_dir / 'colab_out' / 'extracted' / 'out_smoke' / 'infer_manifest.json'
    gpu_smoke = None
    if not smoke and smoke_man.is_file():               # GPU smoke run on the same runtime, before the full run
        sm = json.loads(smoke_man.read_text(encoding='utf-8'))
        gpu_smoke = {'gpu_hours': float(sm['gpu_hours']), 'sam2_wall_s': sm['sam2_wall_s_total'],
                     'box_native_rc': sm['box_native_rc'], 'manifest': rel(smoke_man),
                     'note': 'functional ROI smoke on the same runtime before the full run; no number of it is '
                             'reported as a result'}
    summary: dict[str, Any] = {
        'schema_version': SCHEMA_VERSION, 'decision': 'DEC-41e (E4), LLM-Wiki/decisions.md',
        'plan': 'knowledge/strategy_1_11/DEC41E_MORPHOMETRY_ATLAS_AND_EXTENSION_PLAN.md', 'date_jst': DATE_JST,
        'mode': 'smoke' if smoke else 'full', 'git_head': git('rev-parse', 'HEAD'),
        'commands': commands, 'commands_check': commands_check,
        'commands_format': 'shlex.join (shell-safe); checked with shlex.split and bash -n',
        'source_sha256': {'score_stage': src_score, 'infer_stage': inf['source_sha256']},
        'infer_vs_score_diff': ivs,
        'review': {'round_1': 'runs/1_11_rd/reviews/dec41e_p1_e4_r1_gpt63.md (REJECT; MF-1..MF-3, SF-1..SF-3)',
                   'round_2_closeout': 'CPU re-score only, 0.0 GPU-h, no Colab runtime; the masks, the infer manifest '
                                       'and every Part B number are those of the original run',
                   'fixes': {'MF-1': 'infer_vs_score_diff + tracked e4_infer_vs_score_diff.patch',
                             'MF-2': 'commands recorded with shlex.join; commands_check',
                             'MF-3': 'model.licensing_md.chronology disclosure; licence guard in stage_infer; '
                                     'LICENSING.md shipped in the Colab payload',
                             'SF-1': 'pre_registration.variants reworded (combined comparison)',
                             'SF-2': 'scorer_parity.note qualified',
                             'SF-3': 'infer_stage_rgb_stack_bit_identical enforced (check_input_parity, validator)'}},
        'label': S3.PART_B_LABEL,
        'scope': 'qualitative propagation QC on unlabelled 0025..0030 of one specimen stack (dev); no labels exist '
                 'there, so every number is a Z-continuity measurement, not a segmentation accuracy',
        'model': {**inf['model'], 'licensing_md': licence_row,
                  'loader': 'transformers Sam2VideoModel / Sam2VideoProcessor / Sam2VideoInferenceSession (native); '
                            'no sam2 pip package, no ultralytics, no SAM 3',
                  'zero_shot': 'no SAM 2 weight is trained or adapted'},
        'pre_registration': dict(PRE_REGISTRATION),
        'internal_resize_disclosure': disclosure,
        'modality_isolation': iso,
        'n_reserved_frames_read': iso['n_reserved_frames_read'], 'tem_frames_opened': iso['tem_frames_opened'],
        'data': {'frames': list(S3.SBF_FRAMES), 'px_nm': PX, 'shape_hw': list(S3.SHAPE_HW),
                 'propagation_order': list(PROPAGATION_ORDER), 'conditioning_frame': PROPAGATION_ORDER[0],
                 'scoring_order': [f[-4:] for f in S3.SBF_FRAMES],
                 'alignment': {'source': f'{DATA_REL}/index/sbfsem_alignment.json',
                               'shifts_px': D['align']['shifts'],
                               'interpolation': 'ndi.shift order=1 mode=nearest on the 0031 grid '
                                                '(sbfsem_3d.align_stack)'},
                 'normalisation': {'rule': 'clip((img - median) / max(1.4826 MAD, 1e-6), -6, 6) per full slice '
                                           '(sbfsem_3d.normalize), identical to RD-M3 Part B',
                                   'part_b_stats': PB['stats']},
                 'rgb': PRE_REGISTRATION['rgb_rule'], 'box_native_rc': box, 'volume_shape': list(PB['vol'].shape),
                 'part_b_parity_with_summary_m3': grid_parity,
                 'z_pitch_candidates_nm': list(S3.Z_PITCHES_NM)},
        'arms': arms_out,
        'chained_arm_disclosure': CHAINED_DISCLOSURE,
        'shuffled_z': shuf_out,
        'comparison_table': table,
        'summary_m3_reference': {'path': M3_SUMMARY, 'sha256': M3_SUMMARY_SHA256, 'untouched': True, 'rows': ref,
                                 'B5_SAM2_in_summary_m3': m3['part_b']['B5_SAM2'],
                                 'note': 'summary_m3.json keeps its SKIPPED_OPTIONAL record; E4 is additive'},
        'scorer_parity': parity,
        'dec39_disclosure': S3.DEC39_DISCLOSURE,
        'z_persistence_rule': m3['part_b']['z_persistence_rule'],
        'figures': {'dir': rel(fig_dir), 'manifest': rel(fig_dir / 'manifest.json'),
                    'files': {k: v['sha256'] for k, v in fig_man['files'].items()}, 'metadata_stripped': True},
        'compute': {'device': inf['model']['device_name'], 'where': args.where or 'not recorded',
                    'sam2_wall_s': inf['sam2_wall_s_total'], 'gpu_hours': gpu_h, 'colab_cu': args.colab_cu,
                    'gpu_smoke_on_same_runtime': gpu_smoke,
                    'gpu_hours_total_incl_smoke': round(gpu_h + (gpu_smoke['gpu_hours'] if gpu_smoke else 0.0), 4),
                    'plan_estimate_gpu_hours': 0.4,
                    'infer_wall_s': inf['wall_s'], 'gpu_ledger': LEDGER_REL, 'ledger_written': False,
                    'parts_s': {k: v['sam2_wall_s'] for k, v in inf['runs'].items()},
                    'measure': 'torch.cuda.synchronize()-bracketed wall time of the SAM 2 sessions and mask '
                               'upsampling (plain wall time on CPU)',
                    'frozen_ledger_untouched': 'runs/1_11_rd/gpu_budget_ledger.json and '
                                               'runs/1_11_rd/dec41e_gpu_ledger.json are not written by E4'},
        'reading': None, 'wall_s': None}
    summary['reading'] = build_reading(summary)
    val = validate_summary_e4(summary)
    summary['validation'] = val
    summary['wall_s'] = round(time.time() - t_start, 1)
    if smoke:
        d = runs_dir / 'smoke_report'
        write_json(d / SUMMARY_NAME, summary)
        (d / NOTES_NAME).write_text(render_notes(summary), encoding='utf-8')
        log(f'smoke summary: {rel(d / SUMMARY_NAME)}')
        return summary
    summary['compute']['ledger_written'] = True
    write_ledger(summary)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = canonical_json_bytes(summary)
    (out_dir / SUMMARY_NAME).write_bytes(raw)
    (out_dir / SHA_NAME).write_text(f'{sha_bytes(raw)}  {SUMMARY_NAME}\n', encoding='utf-8')
    (out_dir / NOTES_NAME).write_text(render_notes(summary), encoding='utf-8')
    log(f'summary: {rel(out_dir / SUMMARY_NAME)} sha256 {sha_bytes(raw)}')
    return summary


def licensing_row_present(path: str | Path | None = None) -> dict[str, Any]:
    """Is the pinned ``MODEL_ID`` / ``MODEL_REVISION`` / Apache-2.0 table row in ``submission/LICENSING.md`` (or
    ``path``)? Returns the check with the file SHA-256; a missing file is ``present = False``."""
    p = REPO / (path or LICENSING_MD)
    out = {'path': rel(p), 'present': False, 'model_id': MODEL_ID, 'revision': MODEL_REVISION,
           'licence': MODEL_LICENCE, 'sha256': None}
    if not p.is_file():
        return out
    raw = p.read_bytes()
    rows = [ln for ln in raw.decode('utf-8').splitlines() if MODEL_ID in ln and ln.lstrip().startswith('|')]
    out['present'] = bool(any(MODEL_REVISION in ln and MODEL_LICENCE in ln for ln in rows))
    out['sha256'] = sha_bytes(raw)
    return out


# ================================================================================================ R2 receipts ==
def command_string(argv: Sequence[str]) -> str:
    """Shell-safe record of one invocation of this runner (MF-2): ``shlex.join``, never a raw string join."""
    return shlex.join(['python', SELF_REL, *[str(a) for a in argv]])


def check_command(cmd: str, argv: Sequence[str]) -> dict[str, Any]:
    """``shlex.split`` round trip and ``bash -n`` syntax check of a recorded command."""
    r = subprocess.run(['bash', '-n', '-c', cmd], capture_output=True, text=True, timeout=30)
    return {'shlex_round_trip': shlex.split(cmd) == ['python', SELF_REL, *[str(a) for a in argv]],
            'bash_n_returncode': int(r.returncode)}


def check_input_parity(grid_parity: Mapping[str, Any]) -> None:
    """Full-run hard stop (SF-3): Part B grid, normalisation, alignment and brush parity with ``summary_m3.json``, and
    the infer-stage RGB stack must be bit-identical to the one rebuilt at scoring."""
    bad = [k for k in ('part_b_stats_equal_summary_m3', 'alignment_shifts_equal_summary_m3',
                       'infer_stage_part_b_stats_equal', 'infer_stage_rgb_stack_bit_identical')
           if grid_parity.get(k) is not True]
    if grid_parity.get('infer_stage_rgb_stack_sha256') != grid_parity.get('local_rgb_stack_sha256') and \
            'infer_stage_rgb_stack_bit_identical' not in bad:
        bad.append('infer_stage_rgb_stack_bit_identical')
    if grid_parity['volume_shape'] != grid_parity['summary_m3_volume_shape']:
        bad.append('volume_shape')
    if grid_parity['brush_px'] != grid_parity['summary_m3_brush_px']:
        bad.append('brush_px')
    if bad:
        raise SystemExit(f'HARD STOP: Part B grid / input parity failed: {bad}')


def _top_level_definitions(src: str) -> dict[str, dict[str, Any]]:
    """``name -> {start, end, source, ast}`` of every top-level function, class and simple assignment."""
    out: dict[str, dict[str, Any]] = {}
    for node in ast.parse(src).body:
        names = []
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names = [node.name]
        elif isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names = [node.target.id]
        start = min([node.lineno] + [d.lineno for d in getattr(node, 'decorator_list', [])])
        for name in names:
            out[name] = {'start': int(start), 'end': int(node.end_lineno),
                         'source': ast.get_source_segment(src, node), 'ast': ast.dump(node)}
    return out


def compare_inference_source(old_src: str, new_src: str) -> dict[str, Any]:
    """MF-1: does ``new_src`` (the scoring-time script) change anything the inference run executed in ``old_src``?

    Changed line blocks come from ``difflib.SequenceMatcher`` (no context lines). A block counts against a definition
    when it touches that definition's line range in either file. ``stage_infer`` is reported separately: only pure
    insertions are tolerated there (the Round 2 licence guard)."""
    old, new = _top_level_definitions(old_src), _top_level_definitions(new_src)
    ol, nl = old_src.splitlines(), new_src.splitlines()
    ops = [o for o in difflib.SequenceMatcher(None, ol, nl, autojunk=False).get_opcodes() if o[0] != 'equal']

    def touches(name: str) -> int:
        n = 0
        for tag, i1, i2, j1, j2 in ops:
            hit = False
            if name in old and tag in ('replace', 'delete'):
                hit = i1 + 1 <= old[name]['end'] and i2 >= old[name]['start']
            if name in new and tag in ('replace', 'insert') and not hit:
                hit = j1 + 1 <= new[name]['end'] and j2 >= new[name]['start']
            n += int(hit)
        return n

    def group(names: Sequence[str]) -> dict[str, Any]:
        per = {}
        for name in names:
            both = name in old and name in new
            per[name] = {'in_infer_script': name in old, 'in_score_script': name in new,
                         'source_equal': bool(both and old[name]['source'] == new[name]['source']),
                         'ast_equal': bool(both and old[name]['ast'] == new[name]['ast']),
                         'n_changed_blocks': touches(name)}
        return per

    fn, hp, cn = group(INFERENCE_FUNCTIONS), group(INFERENCE_HELPERS), group(INFERENCE_CONSTANTS)
    si = {'source_equal': False, 'n_deleted_or_replaced_lines': None, 'inserted_lines': []}
    if 'stage_infer' in old and 'stage_infer' in new:
        a, b = old['stage_infer']['source'].splitlines(), new['stage_infer']['source'].splitlines()
        sops = [o for o in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if o[0] != 'equal']
        si = {'source_equal': a == b,
              'n_deleted_or_replaced_lines': int(sum(i2 - i1 for t, i1, i2, _, _ in sops if t != 'insert')),
              'inserted_lines': [ln.strip() for t, _, _, j1, j2 in sops if t == 'insert' for ln in b[j1:j2]]}
    changed = sorted(k for k in old if k in new and old[k]['source'] != new[k]['source'])

    def n_bad(per: Mapping[str, Any]) -> int:
        return int(sum(v['n_changed_blocks'] for v in per.values()) +
                   sum(1 for v in per.values() if not (v['source_equal'] and v['ast_equal'])))

    return {'n_changed_hunks_in_inference_functions': n_bad(fn),
            'n_changed_hunks_in_inference_helpers_and_constants': n_bad(hp) + n_bad(cn),
            'inference_functions': fn, 'inference_helpers': hp, 'inference_constants': cn, 'stage_infer': si,
            'n_changed_line_blocks_total': len(ops),
            'changed_top_level_definitions': changed,
            'added_top_level_definitions': sorted(k for k in new if k not in old),
            'removed_top_level_definitions': sorted(k for k in old if k not in new),
            'method': 'ast top-level definitions + difflib.SequenceMatcher line blocks (no context); a definition is '
                      'unchanged only when its source text and its ast.dump are both equal and no changed block '
                      'touches its line range in either file'}


def unified_patch(old_src: str, new_src: str, infer_sha: str) -> str:
    """Unified diff with repository-relative labels only (no machine path, no timestamp)."""
    return ''.join(difflib.unified_diff(old_src.splitlines(True), new_src.splitlines(True),
                                        fromfile=f'infer_{infer_sha[:8]}:{SELF_REL}',
                                        tofile=f'score_head:{SELF_REL}'))


def recover_infer_script(runs_dir: Path, infer_sha: str) -> Path:
    """The exact script the infer stage executed: ``<runs_dir>/infer_script_<sha8>.py``, re-extracted from the
    preserved ``colab_payload.tar`` when missing; its SHA-256 must equal the infer manifest's."""
    path = runs_dir / f'infer_script_{infer_sha[:8]}.py'
    if not path.is_file():
        tar_path = runs_dir / 'colab_payload.tar'
        if not tar_path.is_file():
            raise SystemExit(f'HARD STOP (MF-1): neither {path.name} nor colab_payload.tar holds the infer script')
        with tarfile.open(tar_path) as tf:
            data = tf.extractfile(SELF_REL).read()
        if sha_bytes(data) != infer_sha:
            raise SystemExit('HARD STOP (MF-1): the script in colab_payload.tar is not the one the infer stage ran')
        path.write_bytes(data)
    if sha_file(path) != infer_sha:
        raise SystemExit(f'HARD STOP (MF-1): {path.name} sha256 differs from the infer manifest')
    return path


def infer_vs_score_record(runs_dir: Path, patch_path: Path, inf: Mapping[str, Any]) -> dict[str, Any]:
    """MF-1 receipt: recover the inference source, write the unified diff against this file and hard-stop when any
    inference function, helper or constant differs (or ``stage_infer`` lost / replaced a line)."""
    infer_sha = inf['source_sha256'][SELF_REL]
    new_bytes = (REPO / SELF_REL).read_bytes()
    score_sha = sha_bytes(new_bytes)
    if infer_sha == score_sha:
        old_bytes, src_note = new_bytes, 'identical to the scoring script (same SHA-256)'
    else:
        src = recover_infer_script(runs_dir, infer_sha)
        old_bytes = src.read_bytes()
        src_note = (f'{rel(src)} (git-ignored), byte-identical to {SELF_REL} inside the preserved '
                    f'{rel(runs_dir / "colab_payload.tar")}')
    old_src, new_src = old_bytes.decode('utf-8'), new_bytes.decode('utf-8')
    patch = unified_patch(old_src, new_src, infer_sha).encode('utf-8')
    patch_path.parent.mkdir(parents=True, exist_ok=True)
    patch_path.write_bytes(patch)
    cmp_ = compare_inference_source(old_src, new_src)
    rec = {'infer_stage_sha256': infer_sha, 'infer_stage_source': src_note, 'score_stage_sha256': score_sha,
           'diff_patch': rel(patch_path), 'diff_patch_sha256': sha_bytes(patch), 'diff_patch_bytes': len(patch),
           'diff_patch_labels': [f'infer_{infer_sha[:8]}:{SELF_REL}', f'score_head:{SELF_REL}'],
           'n_unified_hunks': int(sum(1 for ln in patch.decode('utf-8').splitlines() if ln.startswith('@@ '))),
           **cmp_,
           'verdict': 'No inference function, helper or frozen constant differs between the executed infer script and '
                      'the scoring script, so the Colab inference behaviour is unchanged. stage_infer differs only by '
                      'inserted lines (the Round 2 licence guard and its manifest record). The other changes are the '
                      'licence check and payload packing for future runs (licensing_row_present, pack_colab_payload), '
                      'the PRE_REGISTRATION variants wording, and scoring / reporting code'}
    si = cmp_['stage_infer']
    if cmp_['n_changed_hunks_in_inference_functions'] != 0 or \
            cmp_['n_changed_hunks_in_inference_helpers_and_constants'] != 0 or \
            (not si['source_equal'] and si['n_deleted_or_replaced_lines'] != 0):
        raise SystemExit('HARD STOP (MF-1): inference-relevant source differs between the infer and score stages; see '
                         f'{rel(patch_path)}')
    return rec


def write_ledger(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Additive E4-only ledger (``runs/1_11_rd/dec41e_e4_gpu_ledger.json``); no other ledger is opened for writing."""
    c = summary['compute']
    led = {'schema': 'dec41e_e4_gpu_ledger_v1', 'decision': 'DEC-41e', 'entries': {'E4': {
        'device': c['device'], 'where': c['where'], 'gpu_wall_s': c['sam2_wall_s'], 'gpu_hours': c['gpu_hours'],
        'colab_cu': c['colab_cu'], 'infer_wall_s': c['infer_wall_s'], 'measure': c['measure'],
        'gpu_smoke_on_same_runtime': c['gpu_smoke_on_same_runtime'],
        'gpu_hours_total_incl_smoke': c['gpu_hours_total_incl_smoke'],
        'model': f'{MODEL_ID}@{MODEL_REVISION}', 'updated_jst': time.strftime('%Y-%m-%d %H:%M:%S'),
        'parts_s': dict(c['parts_s'])}},
        'r2_closeout': 'Round 2 close-out re-scored on CPU only: 0.0 GPU-h, no Colab runtime',
        'note': 'additive ledger of DEC-41e E4 only; runs/1_11_rd/gpu_budget_ledger.json and '
                'runs/1_11_rd/dec41e_gpu_ledger.json stay untouched',
        'total_gpu_hours': c['gpu_hours_total_incl_smoke']}
    write_json(REPO / LEDGER_REL, led)
    return led


# ================================================================================================ validation ==
def validate_summary_e4(s: Mapping[str, Any]) -> dict[str, Any]:
    """Contract of ``summary_e4_sam2.json``; raises ``ValueError`` on any violation."""
    def need(cond: bool, msg: str) -> None:
        if not cond:
            raise ValueError(f'summary_e4_sam2: {msg}')

    need(s.get('schema_version') == SCHEMA_VERSION, 'schema_version')
    m = s['model']
    need(m['model_id'] == MODEL_ID and m['revision'] == MODEL_REVISION, 'model pin')
    need(len(m['revision']) == 40 and all(c in '0123456789abcdef' for c in m['revision']), '40-char revision')
    need(m['licence'] == 'Apache-2.0', 'licence must be Apache-2.0')
    need(m['weights_sha256'] == MODEL_WEIGHTS_SHA256, 'weights sha256')
    need(bool(m['licensing_md']['present']), 'LICENSING.md row')
    need(m['licensing_md']['chronology']['machine_verified_before_first_download'] is False and
         bool(m['licensing_md']['chronology']['disclosure']), 'licence chronology disclosure')
    ivs = s['infer_vs_score_diff']
    need(ivs['n_changed_hunks_in_inference_functions'] == 0, 'inference functions differ from the infer script')
    need(ivs['n_changed_hunks_in_inference_helpers_and_constants'] == 0, 'inference helpers / constants differ')
    need(ivs['stage_infer']['source_equal'] or ivs['stage_infer']['n_deleted_or_replaced_lines'] == 0,
         'stage_infer lost or replaced a line')
    need(ivs['infer_stage_sha256'] == s['source_sha256']['infer_stage'][SELF_REL] and
         ivs['score_stage_sha256'] == s['source_sha256']['score_stage'][SELF_REL], 'infer / score script sha256')
    for k in ('infer', 'score'):
        need(s['commands_check'][k]['shlex_round_trip'] is True and s['commands_check'][k]['bash_n_returncode'] == 0,
             f'recorded {k} command is not shell-safe')
        need(shlex.join(shlex.split(s['commands'][k])) == s['commands'][k], f'{k} command is not shlex.join output')
    need(s['data']['part_b_parity_with_summary_m3']['infer_stage_rgb_stack_bit_identical'] is True,
         'infer-stage RGB stack is not bit-identical to the scoring-stage stack')
    need(all(m['forbidden_modules_absent'].values()), 'a forbidden module was imported')
    need(s['n_reserved_frames_read'] == 0, 'n_reserved_frames_read must be 0')
    need(s['tem_frames_opened'] == [], 'tem_frames_opened must be []')
    iso = s['modality_isolation']
    need(iso['n_reserved_frames_read'] == 0 and iso['tem_frames_opened'] == [] and iso['n_tem_frames_read'] == 0,
         'isolation record')
    need(set(iso['frames_read']) <= set(S3.SBF_FRAMES), 'non-SBF-SEM frame read')
    need(iso['infer_stage']['n_reserved_frames_read'] == 0 and iso['infer_stage']['tem_frames_opened'] == [],
         'infer-stage isolation record')
    arms = s['arms']
    need(set(arms) <= set(ARMS) and len(arms) >= 1, 'unknown arm')
    for name, a in arms.items():
        want = ARMS[name]
        need(a['prompted'] is want['prompted'], f'{name}: prompted flag')
        need(a['prompt_source'] == want['prompt_source'], f'{name}: prompt_source')
        need(a['human_brush_used_as_sam2_prompt'] is want['human_brush_used_as_sam2_prompt'], f'{name}: brush flag')
        need(a['prompt_frames'] == ['0031'] and a['prompt_slices_unlabelled_0025_0030'] == [],
             f'{name}: prompts beyond 0031')
        need(a['threshold_prob'] == PROB_THRESHOLD, f'{name}: threshold')
        for sname, rec in a['strategies'].items():
            need(sname in STRATEGIES, f'{name}: unknown strategy {sname}')
            need(rec['run']['prompt_frames'] == ['0031'] and rec['run']['prompt_frames_temporal'] == [0],
                 f'{name}/{sname}: run prompt frames')
            need(rec['run']['prompted'] is want['prompted'], f'{name}/{sname}: run prompted flag')
            for k in ('inter_slice_iou', 'inter_slice_cl_f1_50nm', 'z_persistence', 'thickness_3d',
                      'share_of_slice_centreline_within_50nm_of_registered_copy', 'pred_fg_frac_per_slice'):
                need(k in rec, f'{name}/{sname}: missing {k}')
    if ARM_PROMPTED in arms and ARM_CHAINED in arms:
        need(arms[ARM_PROMPTED]['prompted'] is True and arms[ARM_CHAINED]['prompted'] is False, 'arm separation')
        need(arms[ARM_PROMPTED]['prompt']['sha256'] != arms[ARM_CHAINED]['prompt']['sha256'], 'arms share a prompt')
    d = s['internal_resize_disclosure']
    need(d['processor_internal_size_px'] == [SAM2_INTERNAL_PX, SAM2_INTERNAL_PX], 'processor size disclosure')
    need(d['runtime_processor_size_px'] == [SAM2_INTERNAL_PX, SAM2_INTERNAL_PX], 'runtime processor size')
    for sname, rec in d['strategies'].items():
        for k in ('input_region_px_hw', 'internal_px_hw', 'resize_factor_y', 'resize_factor_x',
                  'effective_nm_per_px_y', 'effective_nm_per_px_x', 'mask_logit_cell_nm_y', 'mask_logit_cell_nm_x',
                  'resampled'):
            need(k in rec, f'resize disclosure {sname}: missing {k}')
    need(s['pre_registration']['primary_strategy'] == PRIMARY_STRATEGY, 'primary strategy')
    need(s['summary_m3_reference']['sha256'] == M3_SUMMARY_SHA256, 'summary_m3 sha256')
    need(s['label'] == S3.PART_B_LABEL, 'label')
    bad = S3.find_forbidden_terms(s, S3.FORBIDDEN_PART_B_TERMS)
    need(not bad, f'forbidden Part B terms {bad}')
    n_pairs = S3.validate_zpitch_pair(s['arms'])
    need(s['shuffled_z']['seed'] == S3.SHUFFLE_SEED, 'shuffled-Z seed')
    return {'ok': True, 'n_zpitch_pairs': int(n_pairs), 'n_arms': len(arms),
            'n_strategies': len({k for a in arms.values() for k in a['strategies']})}


# ================================================================================================ reading / notes ==
def build_reading(s: Mapping[str, Any]) -> dict[str, Any]:
    """Descriptive comparison only (no pass / fail criterion is introduced): which of SAM 2 (primary strategy) and
    the committed RD-M3 rows is higher on each continuity number."""
    ref = s['summary_m3_reference']['rows']
    out: dict[str, Any] = {'kind': 'descriptive; no new pass criterion; Part B measures Z-continuity, not accuracy',
                           'primary_strategy': PRIMARY_STRATEGY, 'arms': {}}
    for name, a in s['arms'].items():
        if PRIMARY_STRATEGY not in a['strategies']:
            continue
        h = a['strategies'][PRIMARY_STRATEGY]['headline']
        cmp_ = {}
        for other in ('VFM_nnPU_L8', '2D_slice_indep'):
            cmp_[other] = {k: {'sam2': h[k], other: ref[other][k],
                               'sam2_minus_ref': S3._r(h[k] - ref[other][k]) if h[k] is not None and
                               ref[other][k] is not None else None}
                           for k in ('inter_slice_iou', 'inter_slice_cl_f1_50nm', 'persist_ge3_slices')}
        fg0 = h['pred_fg_frac_0031']
        out['arms'][name] = {
            'vs': cmp_,
            'fg_frac_ratio_to_0031_min_max': [S3._r(h['pred_fg_frac_min_0025_0030'] / fg0) if fg0 else None,
                                              S3._r(h['pred_fg_frac_max_0025_0030'] / fg0) if fg0 else None],
            'shuffled_z_drops_cleanly': s['shuffled_z']['strategies'][PRIMARY_STRATEGY][name]['drop'][
                'continuity_drops_cleanly']}
    full = 'fullframe_1024_cc'
    out['internal_resize_finding'] = {}
    for name, a in s['arms'].items():
        if full not in a['strategies'] or PRIMARY_STRATEGY not in a['strategies']:
            continue
        rec = {}
        for strat in (PRIMARY_STRATEGY, full):
            h = a['strategies'][strat]['headline']
            fg0 = h['pred_fg_frac_0031']
            rec[strat] = {'cond_frame_echo_iou': a['strategies'][strat]['run']['cond_frame_echo_iou'],
                          'fg_frac_ratio_to_0031_min_max': [S3._r(h['pred_fg_frac_min_0025_0030'] / fg0),
                                                            S3._r(h['pred_fg_frac_max_0025_0030'] / fg0)],
                          'inter_slice_iou': h['inter_slice_iou']}
        out['internal_resize_finding'][name] = rec
    out['caveats'] = [
        'A copied mask scores 1.0 on every continuity number (Registered-Copy), so a higher continuity is not a '
        'better segmentation; SAM 2 is prompted with a 0031 mask and its memory favours staying on that mask.',
        'No labels exist on 0025..0030; none of these numbers is an accuracy.',
        'Inter-slice IoU and persistence rise with mask width and area: read them beside the foreground-fraction '
        'column (a mask that grows from slice to slice also scores higher).',
        CHAINED_DISCLOSURE,
        'The SAM 2 mask decoder answers on a 256 x 256 grid per 1024 px input: 28 nm per logit cell in the native '
        'tiles and about 127 x 111 nm per cell full-frame, against a 30-70 nm lamina densa.',
        S3.DEC39_DISCLOSURE]
    return out


def _f(v, n=3):
    if v is None:
        return 'n/a'
    if isinstance(v, bool):
        return 'yes' if v else 'no'
    if isinstance(v, int):
        return str(v)
    return f'{float(v):.{n}f}'


def render_notes(s: Mapping[str, Any]) -> str:
    m, d, c = s['model'], s['internal_resize_disclosure'], s['compute']
    iv = s['infer_vs_score_diff']
    iso = s['modality_isolation']
    L = [f'# DEC-41e E4: SAM 2.1 zero-shot SBF-SEM propagation `0031 -> 0025` ({s["mode"]} run, {s["date_jst"]} JST)',
         '',
         f'Additive comparator for the `"B5_SAM2": "SKIPPED_OPTIONAL"` record of RD-M3 Part B. `{M3_SUMMARY}` is '
         f'untouched (SHA-256 `{M3_SUMMARY_SHA256[:8]}...`). Source of every number below: `{OUT_REL}/{SUMMARY_NAME}`.',
         '',
         '**Split and scope:** dev, one specimen stack (`Os80_IIb`, 7 SBF-SEM slices at 7.0 nm/px). Part B is a '
         'qualitative propagation QC. No labels exist on `0025..0030`, so the numbers measure Z-continuity, not '
         'segmentation accuracy. A copied mask scores 1.0 on every one of them.',
         ''] + (['**SMOKE RUN:** the SAM 2 rows below come from a small ROI and are not comparable with the full-frame '
                 'RD-M3 rows.', ''] if s['mode'] == 'smoke' else []) + [
         '## Model and licence',
         '',
         f'- `{m["model_id"]}` at revision `{m["revision"]}`, {m["licence"]}; weights SHA-256 `{m["weights_sha256"]}`.',
         f'- Loaded with `transformers` {m["transformers_version"]} `{m["model_class"]}` / `{m["processor_class"]}` '
         f'(torch {m["torch_version"]}, {m["device_name"]}, {m["dtype"]}). No `sam2` pip package, no `ultralytics`, '
         f'no SAM 3. No SAM 2 weight was trained.',
         f'- Licence row in `{LICENSING_MD}`: {"present" if m["licensing_md"]["present"] else "ABSENT"} at scoring '
         f'(file SHA-256 `{m["licensing_md"]["sha256"]}`).',
         f'- Licence chronology ({m["licensing_md"]["chronology"]["status"]}). '
         f'{m["licensing_md"]["chronology"]["disclosure"]}. {m["licensing_md"]["chronology"]["enforcement_now"]}.',
         '',
         '## Arms (kept separate)',
         '',
         '| Arm | `prompted` | SAM 2 prompt (on `0031` only) | prompt px |',
         '| --- | --- | --- | --- |']
    for name, a in s['arms'].items():
        L.append(f'| `{name}` | `{a["prompted"]}` | {a["prompt_source"]} | {a["prompt"]["n_px"]} |')
    L += ['', s['chained_arm_disclosure'], '',
          f'Propagation order `{" -> ".join(s["data"]["propagation_order"])}` (conditioning frame `0031` = temporal '
          f'index 0). Outputs are put back in natural order `0025..0031` before scoring. Slice `0031` of each scored '
          f'stack is the exact prompt.',
          '',
          '## Internal resize disclosure',
          '',
          f'`Sam2VideoProcessor` resizes every frame to {d["processor_internal_size_px"][0]} x '
          f'{d["processor_internal_size_px"][1]} px (bilinear, aspect ratio not preserved); the mask decoder answers '
          f'on a {d["mask_decoder_logit_grid_px"][0]} x {d["mask_decoder_logit_grid_px"][1]} logit grid. The lamina '
          f'densa is {LAMINA_DENSA_NM[0]:.0f}-{LAMINA_DENSA_NM[1]:.0f} nm wide.',
          '',
          '| Strategy | input region (px) | nm per internal px (y, x) | nm per mask-logit cell (y, x) | lamina densa '
          'in logit cells | resampled |',
          '| --- | --- | --- | --- | --- | --- |']
    for name, r in d['strategies'].items():
        if not any(name in a['strategies'] for a in s['arms'].values()):
            continue
        L.append(f'| `{name}`{" (primary)" if r["primary"] else ""} | {r["input_region_px_hw"][0]} x '
                 f'{r["input_region_px_hw"][1]} | {r["effective_nm_per_px_y"]}, {r["effective_nm_per_px_x"]} | '
                 f'{r["mask_logit_cell_nm_y"]}, {r["mask_logit_cell_nm_x"]} | '
                 f'{r["lamina_densa_width_in_mask_logit_cells"][0]}-{r["lamina_densa_width_in_mask_logit_cells"][1]} | '
                 f'{"yes" if r["resampled"] else "no"} |')
    L += ['', 'What reaches SAM 2: prompt area on the internal grid relative to the native prompt area, objects whose '
              'prompt vanishes in the processor\'s mask resize, the IoU of the SAM 2 conditioning-frame echo '
              '(256-grid) with the prompt, and the objects SAM 2 still scores as present on the last slice. Tiles '
              'overlap, so the counts of the tiled strategies are sums over tiles.', '',
          '| Strategy | Arm | objects submitted | objects empty after resize | prompt area internal / native | '
          'echo IoU on `0031` | objects present at `0031` -> `0025` |',
          '| --- | --- | --- | --- | --- | --- | --- |']
    for name, r in d['strategies'].items():
        for arm, q in (r.get('prompt_px') or {}).items():
            L.append(f'| `{name}` | `{arm}` | {q["n_objects_submitted"]} | '
                     f'{q["n_objects_empty_after_internal_resize"]} | '
                     f'{_f(q["prompt_area_ratio_internal_over_native"])} | {_f(q["cond_frame_echo_iou"])} | '
                     f'{q["n_objects_with_positive_object_score_at_0031"]} -> '
                     f'{q["n_objects_with_positive_object_score_at_0025"]} |')
    pr = s['pre_registration']
    L += ['', '## Frozen before the full run', '',
          f'- Primary strategy: `{pr["primary_strategy"]}`. {pr["variants"]}.',
          f'- {pr["variants_wording_amended"]}.',
          f'- Decision rule: {pr["decision_rule"]}.',
          f'- Object merge: {pr["object_merge_rule"]}.',
          f'- Tile blend: {pr["tile_blend_rule"]}.',
          f'- Slice `0031`: {pr["slice_0031_rule"]}.',
          f'- Shuffled-Z control: {pr["shuffled_z_rule"]}.',
          f'- RGB conversion: {pr["rgb_rule"]}.',
          '',
          '## Part B continuity panel (dev, qualitative; n = 1 stack of 7 slices)',
          '',
          '| Arm | Strategy | inter-slice IoU | clF1@50 nm | persist >= 3 | shifted null | shuffled-Z IoU drop | '
          'shuffled-Z persist drop | drops cleanly | width 50 / 70 nm pitch (nm) | fg frac 0031 / min..max '
          '0025-0030 | within 50 nm of 0031 copy |',
          '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for r in s['comparison_table']:
        strat = '(RD-M3, committed)' if r['strategy'] is None else \
            f'`{r["strategy"]}`' + (' (primary)' if r.get('primary') else '')
        L.append(f'| `{r["arm"]}` | {strat} | {_f(r["inter_slice_iou"])} | {_f(r["inter_slice_cl_f1_50nm"])} | '
                 f'{_f(r["persist_ge3_slices"])} | {_f(r["persist_ge3_shifted_null"], 4)} | '
                 f'{_f(r["shuffled_z_iou_drop"])} | {_f(r["shuffled_z_persist_ge3_drop"])} | '
                 f'{_f(r["shuffled_z_drops_cleanly"])} | '
                 f'{_f(r["apparent_width_3d_normal_median_nm_50nm_pitch"], 1)} / '
                 f'{_f(r["apparent_width_3d_normal_median_nm_70nm_pitch"], 1)} (n = {r["apparent_width_n_sites"]}) | '
                 f'{_f(r["pred_fg_frac_0031"], 4)} / {_f(r["pred_fg_frac_min_0025_0030"], 4)}..'
                 f'{_f(r["pred_fg_frac_max_0025_0030"], 4)} | {_f(r["share_within_50nm_of_registered_copy_mean"])} |')
    L += ['', f'The RD-M3 rows are quoted verbatim from `{M3_SUMMARY}`. Widths are the apparent 3D-normal width at '
              f'persisting sites for both candidate Z pitches. {s["dec39_disclosure"]}.', '']
    par = s['scorer_parity']
    if par.get('exact_parity') is None:
        L += [f'Scorer parity with `summary_m3.json`: {par.get("status")}.', '']
    else:
        L += [f'Scorer parity (same saved RD-M3 logits, committed thresholds): headline numbers reproduce '
              f'`summary_m3.json` {"exactly" if par["headline_parity"] else "NOT exactly"}; every panel field equal: '
              f'{"yes" if par["exact_parity"] else "no"} (max absolute numeric difference '
              f'{par["max_abs_numeric_diff"]}). ' + '; '.join(
                  f'`{a}`: {r["n_differing_fields"]} differing field(s)' for a, r in par['arms'].items()) +
              f'. {par["note"]}.', '']
    rd = s['reading']
    L += ['## Reading (descriptive, no new pass criterion)', '']
    for name, a in rd['arms'].items():
        v, t = a['vs']['VFM_nnPU_L8'], a['vs']['2D_slice_indep']
        L.append(f'- `{name}` (`{rd["primary_strategy"]}`): inter-slice IoU {_f(v["inter_slice_iou"]["sam2"])} vs '
                 f'`VFM_nnPU_L8` {_f(v["inter_slice_iou"]["VFM_nnPU_L8"])} and `2D_slice_indep` '
                 f'{_f(t["inter_slice_iou"]["2D_slice_indep"])}; clF1@50 nm {_f(v["inter_slice_cl_f1_50nm"]["sam2"])} '
                 f'vs {_f(v["inter_slice_cl_f1_50nm"]["VFM_nnPU_L8"])}; persist >= 3 '
                 f'{_f(v["persist_ge3_slices"]["sam2"])} vs {_f(v["persist_ge3_slices"]["VFM_nnPU_L8"])}. Foreground '
                 f'area on `0025..0030` is {_f(a["fg_frac_ratio_to_0031_min_max"][0], 2)}x to '
                 f'{_f(a["fg_frac_ratio_to_0031_min_max"][1], 2)}x the `0031` prompt area. Shuffled-Z continuity drops '
                 f'cleanly: {_f(a["shuffled_z_drops_cleanly"])}.')
    if rd.get('internal_resize_finding'):
        L += ['', 'Full frame (31.7 x 27.8 nm per internal pixel) against the native tiles. This is a '
                  f'{FULLFRAME_SCOPE}:', '']
        for name, r in rd['internal_resize_finding'].items():
            t, f = r[PRIMARY_STRATEGY], r['fullframe_1024_cc']
            L.append(f'- `{name}`: the SAM 2 echo of the `0031` prompt keeps IoU {_f(t["cond_frame_echo_iou"])} in the '
                     f'native tiles and {_f(f["cond_frame_echo_iou"])} full-frame; the propagated masks cover '
                     f'{_f(t["fg_frac_ratio_to_0031_min_max"][0], 2)}x-{_f(t["fg_frac_ratio_to_0031_min_max"][1], 2)}x '
                     f'the prompt area in the tiles and {_f(f["fg_frac_ratio_to_0031_min_max"][0], 2)}x-'
                     f'{_f(f["fg_frac_ratio_to_0031_min_max"][1], 2)}x full-frame. The full-frame inter-slice IoU '
                     f'({_f(f["inter_slice_iou"])}) comes with these wider masks, so it is not evidence of better '
                     f'tracking, and the difference cannot be attributed to resolution alone.')
    L += ['', 'Caveats:', ''] + [f'- {t}' for t in rd['caveats']]
    L += ['', '## Isolation', '',
          f'- Frames read: {", ".join(f[-4:] for f in iso["frames_read"])} (SBF-SEM only; payload SHA-256 verified '
          f'for {len(iso["frames_payload_sha256_verified"])} of 7).',
          f'- `n_reserved_frames_read = {s["n_reserved_frames_read"]}`, `tem_frames_opened = '
          f'{s["tem_frames_opened"]}`, checked against {iso["n_tem_ids_checked"]} TEM ids and '
          f'{iso["n_reserved_ids_checked"]} reserved ids.',
          '',
          '## Compute', '',
          f'- {c["device"]} ({c["where"]}): SAM 2 wall {c["sam2_wall_s"]} s = {c["gpu_hours"]} GPU-h for the full '
          f'run; {c["gpu_hours_total_incl_smoke"]} GPU-h including the functional ROI smoke on the same runtime. The '
          f'plan estimated about {c["plan_estimate_gpu_hours"]} GPU-h for E4, so the spend is above the estimate. '
          f'Colab CU {c["colab_cu"]}.',
          f'- Ledger: `{c["gpu_ledger"]}` (additive; the frozen ledgers are not written).',
          '',
          '## Figures', '',
          f'Metadata-stripped PNGs in `{s["figures"]["dir"]}` (git-ignored): '
          + ', '.join(f'`{k}`' for k in sorted(s['figures']['files'])) + '.',
          '',
          '## Inference source against the committed script', '',
          f'- Infer stage ran `{SELF_REL}` with SHA-256 `{iv["infer_stage_sha256"]}`: {iv["infer_stage_source"]}.',
          f'- Score stage ran the script with SHA-256 `{iv["score_stage_sha256"]}`.',
          f'- Exact unified diff: `{iv["diff_patch"]}` (SHA-256 `{iv["diff_patch_sha256"]}`, '
          f'{iv["n_unified_hunks"]} hunks, {iv["n_changed_line_blocks_total"]} changed line blocks).',
          f'- `n_changed_hunks_in_inference_functions = {iv["n_changed_hunks_in_inference_functions"]}` over '
          + ', '.join(f'`{k}`' for k in iv['inference_functions']) + '; '
          f'{iv["n_changed_hunks_in_inference_helpers_and_constants"]} over {len(iv["inference_helpers"])} helper '
          f'functions and {len(iv["inference_constants"])} frozen constants (source text and AST both compared).',
          f'- `stage_infer`: {iv["stage_infer"]["n_deleted_or_replaced_lines"]} deleted or replaced lines, '
          f'{len(iv["stage_infer"]["inserted_lines"])} inserted lines (the licence guard and its manifest record).',
          '- Other changed definitions (scoring, reporting, text): '
          + ', '.join(f'`{k}`' for k in iv['changed_top_level_definitions'] if k != 'stage_infer') + '.',
          f'- {iv["verdict"]}.',
          '',
          '## Commands', '',
          'Recorded with `shlex.join`; both pass `shlex.split` and `bash -n`.', '',
          '```bash', s['commands']['infer'], s['commands']['score'], '```', '',
          '## Review', '',
          f'- Round 1: {s["review"]["round_1"]}.',
          f'- Round 2 close-out: {s["review"]["round_2_closeout"]}.', '',
          '## Not run / not verified', '',
          '- Repeats: SAM 2 inference uses no sampling; one run per arm and strategy. Run-to-run GPU floating-point '
          'variation was not measured.',
          '- No protected split exists: the SBF-SEM stack has one labelled slice and is dev only.',
          '- Other SAM 2 sizes (tiny / base+ / large), point or box prompts, and re-prompting on later slices were '
          'not run.', '']
    return '\n'.join(L)


# ================================================================================================ CLI ==
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--stage', choices=('prep', 'infer', 'score', 'all'), default='all')
    p.add_argument('--smoke', action='store_true', help='small ROI; runs/1_11_rd/dec41e_e4/smoke only')
    p.add_argument('--smoke-roi', type=int, default=SMOKE_ROI)
    p.add_argument('--batch', type=int, default=DEFAULT_BATCH, help=BATCH_NOTE)
    p.add_argument('--resize-px', type=int, default=SAM2_INTERNAL_PX,
                   help='SAM 2 internal square input size; must equal the checkpoint image size (1024)')
    p.add_argument('--tile-px', type=int, default=TILE_PX)
    p.add_argument('--tile-stride', type=int, default=TILE_STRIDE)
    p.add_argument('--data-root', default=str(REPO / DATA_REL),
                   help='root holding preprocessed/images_gray, annotations/masks_trinary and index/')
    p.add_argument('--runs-dir', default=None)
    p.add_argument('--prompt-dir', default=None)
    p.add_argument('--out', default=None)
    p.add_argument('--device', default=None)
    p.add_argument('--threads', type=int, default=None)
    p.add_argument('--workers', type=int, default=12)
    p.add_argument('--allow-download', action='store_true',
                   help='let transformers fetch the pinned revision from the Hugging Face Hub (default: offline cache)')
    p.add_argument('--strategies', default=None, help='comma-separated subset (smoke / debugging only)')
    p.add_argument('--arms', default=None, help='comma-separated subset (smoke / debugging only)')
    p.add_argument('--pack-colab', default=None, help='prep: also write the Colab payload tar to this path')
    p.add_argument('--skip-parity', action='store_true', help='score: skip the RD-M3 scorer parity recomputation')
    p.add_argument('--where', default=None, help='score: where the GPU stage ran (recorded verbatim)')
    p.add_argument('--colab-cu', type=float, default=None, help='score: Colab compute units spent (recorded verbatim)')
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    smoke = bool(args.smoke)
    if not smoke and (args.strategies or args.arms or args.tile_px != TILE_PX or args.tile_stride != TILE_STRIDE):
        raise SystemExit('HARD STOP (B-2): the full run uses the frozen strategies, arms and tiling only')
    base = Path(args.runs_dir) if args.runs_dir else REPO / RUNS_REL
    runs_dir = base / 'smoke' if smoke and not args.runs_dir else base
    out_dir = REPO / (args.out or OUT_REL)
    if args.stage in ('prep', 'all'):
        stage_prep(args, base)
    if args.stage in ('infer', 'all'):
        stage_infer(args, runs_dir)
    if args.stage in ('score', 'all'):
        stage_score(args, runs_dir, out_dir)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
