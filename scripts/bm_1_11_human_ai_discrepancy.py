#!/usr/bin/env python3
# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""DEC-41g for Challenge 1.11: the human-AI 3-way discrepancy atlas (CPU only, 0.0 GPU-h).

Pre-registration: ``bench/results/2026-12-17-1-11-dec41g-discrepancy/protocol_freeze_dec41g.json`` (SHA-256
``b4793d3f...``; verified against its ``.sha256`` sidecar and the constant below before any input is read). Every
number is **dev only, single specimen Os80_IIb**: the 8 legal labelled TEM frames of the 4-fold CV (out-of-fold
predictions only) and the val half ``[:, 2391:4638]`` of the SBF-SEM slice ``0031``.

Per frame, five binary masks (``dual_ai_mask = mask_emdino & mask_dinov2``, ``human_raw_brush``,
``human_eroded_rim_255``, ``mask_emdino``, ``mask_dinov2``) are measured with the frozen engine
``mic_agent.bm_1_11.morphometry_cli.analyze_frame`` on the raw greyscale pixels. Each sampled site is assigned to the
frozen 50 nm strata with exact Euclidean distance transforms. Six primary features are compared at the frame level
(Family A: ``DualAI_minus_Human`` vs ``Human_intersect_DualAI``; Family B: ``Human_minus_DualAI`` vs
``human_raw_brush_matched``) with the exact paired Wilcoxon signed-rank test, the exact ``2^n`` sign-flip test and a
6-feature Holm-Bonferroni correction. The SBF-SEM ``0031`` block is descriptive only (zero p-values). A seeded
stratified random visual gallery (zero manual picking) is written as clean ``IHDR / IDAT / IEND`` PNGs.

Custody: every read goes through ``Ledger.read``, which refuses a reserved (``03, 04, 09, 25, 27, 30, 34, 36``),
fold-locked (``19, 20, 37``) or ``Os80_IIb_05`` path before any byte is opened and requires every other input to match
its frozen SHA-256 (the freeze JSON and its sidecar are self-checked by ``verify_freeze``). The external OOF
logits are read from the run folder given with ``--ssd-runs-root`` (read-only; only relative sub-paths are recorded).
Nothing is written outside the receipt and figure folders.

Imports: standard library, NumPy, SciPy and ``mic_agent.bm_1_11.{morphometry_cli, targets}``. The workbench-only
``mic_agent.public_export`` audit is optional (PNG and output scans are skipped cleanly when it is absent).

Usage (deterministic, fixed seed, 0.0 GPU-h)::

    python scripts/bm_1_11_human_ai_discrepancy.py --ssd-runs-root <run folder of the frozen ssd_run_id>

Round 2 (DEC-41g.1, additive B-2 / B-3, after the blind review ``runs/1_11_rd/reviews/dec41g_r1_gpt63.md``)::

    python scripts/bm_1_11_human_ai_discrepancy.py --r2 --no-figures --ssd-runs-root <external_ssd_run_root>

``--r2`` verifies the preserved Round-1 ``summary_dec41g.json`` / ``read_ledger_dec41g.json`` against their sidecars,
recomputes with SciPy exact Wilcoxon called first on every primary feature, refuses symlinked paths before any byte is
opened, proves exact numerical reproduction of Round 1 and writes only ``summary_dec41g_r2.json``,
``read_ledger_dec41g_r2.json`` and ``NOTES.md`` (+ sidecars). Without ``--r2`` the runner refuses to overwrite existing
Round-1 receipts.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import struct
import sys
import warnings
import zlib
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from scipy import ndimage as ndi
from scipy import stats as sps

REPO = Path(__file__).resolve().parents[1]
if str(REPO / 'src') not in sys.path:
    sys.path.insert(0, str(REPO / 'src'))

from mic_agent.bm_1_11 import morphometry_cli as MC  # noqa: E402
from mic_agent.bm_1_11 import targets as TG  # noqa: E402

try:                                         # export hygiene: public_export is workbench-only
    from mic_agent import public_export as pe
except ImportError:                          # pragma: no cover - public kit
    pe = None

# ================================================================================================ constants ==
SCHEMA = 'dec41g_discrepancy_summary/v1'
LEDGER_SCHEMA = 'dec41g_read_ledger/v1'
DECISION = 'DEC-41g'
DATE_JST = '2026-12-17'
OUT_DIR_REL = 'bench/results/2026-12-17-1-11-dec41g-discrepancy'
FIG_DIR_REL = 'runs/1_11_rd/dec41g_discrepancy/figures'
FREEZE_NAME = 'protocol_freeze_dec41g.json'
FREEZE_SIDECAR = 'protocol_freeze_dec41g.sha256'
FREEZE_SHA256 = 'b4793d3fafaa430555fc38dd52c9b520288ac458b67e69b33214af771f74942d'
SUMMARY_NAME = 'summary_dec41g.json'
LEDGER_NAME = 'read_ledger_dec41g.json'
NOTES_NAME = 'NOTES.md'
SIDECARS = {SUMMARY_NAME: 'summary_dec41g.sha256', LEDGER_NAME: 'read_ledger_dec41g.sha256',
            NOTES_NAME: 'NOTES.sha256'}
# Round-2 remediation (DEC-41g.1, additive B-2 / B-3): the Round-1 receipts of f9ad162 are never rewritten
SCHEMA_R2 = 'dec41g_discrepancy_summary/v1.r2'
LEDGER_SCHEMA_R2 = 'dec41g_read_ledger/v1.r2'
SUMMARY_R2_NAME = 'summary_dec41g_r2.json'
LEDGER_R2_NAME = 'read_ledger_dec41g_r2.json'
SIDECARS_R2 = {SUMMARY_R2_NAME: 'summary_dec41g_r2.sha256', LEDGER_R2_NAME: 'read_ledger_dec41g_r2.sha256',
               NOTES_NAME: 'NOTES.sha256'}
R1_IMMUTABLE = (SUMMARY_NAME, SIDECARS[SUMMARY_NAME], LEDGER_NAME, SIDECARS[LEDGER_NAME])
R1_COMMIT = 'f9ad162'
R1_REVIEW_FILE = 'runs/1_11_rd/reviews/dec41g_r1_gpt63.md'
SCRIPT_REL = 'scripts/bm_1_11_human_ai_discrepancy.py'
CANONICAL_COMMAND_R2 = ('~/.venvs/mic_hackathon_3/bin/python scripts/bm_1_11_human_ai_discrepancy.py --r2 --no-figures '
                        '--ssd-runs-root <external_ssd_run_root>')
SSD_WRITES_SCOPE = ('application-level read-only ledger accounting (zero write calls issued by this script; not an '
                    'OS-level filesystem audit)')

RESERVED = frozenset(('Os80_IIb_03', 'Os80_IIb_04', 'Os80_IIb_09', 'Os80_IIb_25', 'Os80_IIb_27', 'Os80_IIb_30',
                      'Os80_IIb_34', 'Os80_IIb_36'))
FOLD_LOCKED = frozenset(('Os80_IIb_19', 'Os80_IIb_20', 'Os80_IIb_37'))
DET05 = 'Os80_IIb_05'

TOL_NM = 50.0
MAX_SITES = {'tem': 5000, 'sbfsem': 20000}
CURVATURE_MAX_EDGE_NM = MC.CURVATURE_MAX_EDGE_NM
MEASURABLE = ('M_dual', 'M_single', 'M_grazing')
EXCLUDED = ('X_tier', 'X_fov', 'X_collagen', 'M_low_contrast_or_unmeasurable')
ANALYZED_MASKS = ('dual_ai_mask', 'human_raw_brush', 'human_eroded_rim_255', 'mask_emdino', 'mask_dinov2')
DIST_MASKS = ('dual_ai_mask', 'human_raw_brush', 'mask_emdino', 'mask_dinov2')
PRIMARY = ('tau_densa_nm', 'lamina_rara_contrast', 'flank_asymmetry_nm', 'curvature_rad_per_um',
           'split_paired_frac', 'trilaminar_vs_compact_frac')
EXPLORATORY = ('normalized_contrast', 'broad_grazing_frac', 'tau_rail_nm', 'qa_ensemble_std')
MEDIAN_FEATURES = ('tau_densa_nm', 'lamina_rara_contrast', 'flank_asymmetry_nm', 'curvature_rad_per_um',
                   'normalized_contrast', 'tau_rail_nm')
# stratum -> (source mask, [(distance mask, 'le' | 'gt'), ...]); every condition at TOL_NM (frozen rules)
STRATA: dict[str, tuple[str, tuple[tuple[str, str], ...]]] = {
    'Human_intersect_DualAI': ('dual_ai_mask', (('human_raw_brush', 'le'),)),
    'human_raw_brush_matched': ('human_raw_brush', (('dual_ai_mask', 'le'),)),
    'human_eroded_rim_matched': ('human_eroded_rim_255', (('dual_ai_mask', 'le'),)),
    'DualAI_minus_Human': ('dual_ai_mask', (('human_raw_brush', 'gt'),)),
    'Human_minus_DualAI': ('human_raw_brush', (('mask_emdino', 'gt'), ('mask_dinov2', 'gt'))),
    'Human_minus_DualAI_eroded_rim': ('human_eroded_rim_255', (('mask_emdino', 'gt'), ('mask_dinov2', 'gt'))),
    'SingleAI_only_EMDINO': ('mask_emdino', (('human_raw_brush', 'gt'), ('mask_dinov2', 'gt'))),
    'SingleAI_only_DINOv2': ('mask_dinov2', (('human_raw_brush', 'gt'), ('mask_emdino', 'gt'))),
}
UNCERTAINTY_STRATA = ('SingleAI_only_EMDINO', 'SingleAI_only_DINOv2')
FAMILIES = {'A': ('DualAI_minus_Human', 'Human_intersect_DualAI'),
            'B': ('Human_minus_DualAI', 'human_raw_brush_matched')}
CROSS_SOURCE = ('Human_minus_DualAI', 'Human_intersect_DualAI')
MIN_SITES = 20
UNDERPOWERED_N = 6
ALPHA = 0.05
BOOT_B = 10000
SEED = 2026
SIGNFLIP_TOL = 1e-12
FOLDS = ('F0', 'F1', 'F2', 'F3')
OVERLAP_FOLDS = ('F1', 'F3')
GALLERY_STRATA = ('Human_intersect_DualAI', 'DualAI_minus_Human', 'Human_minus_DualAI')
GALLERY_N = {'tem': 12, 'sbfsem': 6}
CROP = 256
THUMB_K = 2                                   # composite sheets show 2x2 block means (128 px tiles)
SHEET_COLS = 6
PNG_MAX_BYTES = MC.PNG_MAX_BYTES
OVERLAY = {'human_raw_brush': (230, 60, 200), 'dual_ai_mask': (40, 220, 90), 'both': (250, 250, 250),
           'site': (255, 225, 30)}
OVERLAY_ALPHA = 0.45
STRATUM_COLOURS = {'Human_intersect_DualAI': (250, 250, 250), 'DualAI_minus_Human': (40, 220, 90),
                   'Human_minus_DualAI': (230, 60, 200)}
HOST_MARKERS = tuple(f'/{d}/' for d in ('home', 'mnt', 'media'))     # never written into any output
ID_RX = re.compile(r'Os80_IIb_(\d{2})')


# ================================================================================================ helpers ==
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fin(v: Any) -> float | None:
    """Finite float or ``None``."""
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def clean(o: Any) -> Any:
    """JSON-safe copy: NumPy scalars to Python, non-finite floats to ``None``, tuples to lists."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return fin(o)
    return o


def dumps(o: Any) -> str:
    return json.dumps(clean(o), indent=1, sort_keys=True, ensure_ascii=True, allow_nan=False) + '\n'


def sidecar_line(name: str, data: bytes) -> str:
    return f'{sha256_bytes(data)}  {name}\n'


# ================================================================================================ ledger ==
class Ledger:
    """Every file opened by DEC-41g. ``guard`` refuses a reserved / fold-locked / ``Os80_IIb_05`` path before any
    byte is opened; every other read must match a frozen SHA-256 pin (``ValueError`` otherwise) and is recorded with
    its relative path (repo-relative, or relative to the frozen SSD run root)."""

    def __init__(self, repo_root: Path | None = None, ssd_root: Path | None = None, ssd_run_id: str = '') -> None:
        self.roots = {'repo': Path(repo_root) if repo_root is not None else REPO}
        if ssd_root is not None:
            self.roots['ssd_run'] = Path(ssd_root)
        self.ssd_run_id = ssd_run_id
        self.pins: dict[tuple[str, str], str] = {}
        self.files: dict[tuple[str, str], dict[str, Any]] = {}
        self.refused: list[dict[str, str]] = []
        self.symlink_refused: list[dict[str, str]] = []
        self.frames: set[str] = set()

    @staticmethod
    def protected_id(rel: str) -> str | None:
        norm = Path(str(rel)).as_posix()
        for m in ID_RX.finditer(norm):
            fid = m.group(0)
            if fid in RESERVED or fid in FOLD_LOCKED or fid == DET05:
                return fid
        return None

    def guard(self, rel: str) -> None:
        fid = self.protected_id(rel)
        if fid is not None:
            self.refused.append({'path': Path(str(rel)).as_posix(), 'frame_id': fid})
            raise SystemExit(f'HARD STOP (B-1): refused read of {fid} ({Path(str(rel)).as_posix()})')

    def pin(self, root: str, rel: str, sha256: str) -> None:
        self.pins[(root, Path(rel).as_posix())] = str(sha256)

    def no_symlink(self, root: str, rel: str) -> Path:
        """R2 hardening (SHOULD_FIX b): before any byte is opened, refuse a path whose target or any component
        between the root folder and the target is a symlink, or whose resolved target leaves the root folder."""
        base = self.roots[root]
        cur = base
        for part in Path(rel).parts:
            cur = cur / part
            if cur.is_symlink():
                self.symlink_refused.append({'root': root, 'path': rel})
                raise SystemExit(f'HARD STOP (B-1): symlink component in {root}:{rel} refused before any byte '
                                 'is opened')
        if not cur.resolve().is_relative_to(base.resolve()):
            self.symlink_refused.append({'root': root, 'path': rel})
            raise SystemExit(f'HARD STOP (B-1): {root}:{rel} resolves outside its root folder')
        return cur

    def r2_counts(self) -> dict[str, Any]:
        """R2 custody split (MUST_FIX 1, SHOULD_FIX c): pinned inputs vs unpinned self-checked freeze files."""
        rows = [self.files[k] for k in sorted(self.files)]
        pinned = [r for r in rows if r['sha256_matches_freeze']]
        return {'n_pinned_inputs_matched': len(pinned),
                'n_pinned_repo_inputs_matched': sum(r['root'] == 'repo' for r in pinned),
                'n_pinned_ssd_inputs_matched': sum(r['root'] != 'repo' for r in pinned),
                'n_unpinned_freeze_self_checked': len(rows) - len(pinned),
                'unpinned_freeze_self_checked': [r['path'] for r in rows if not r['sha256_matches_freeze']],
                'unpinned_note': ('the protocol freeze JSON and its .sha256 sidecar carry no frozen pin of their own; '
                                  'verify_freeze() checks the JSON digest against its sidecar and the runner constant '
                                  'FREEZE_SHA256 before any other file is read'),
                'n_symlink_refused': len(self.symlink_refused),
                'ssd_writes_scope': SSD_WRITES_SCOPE}

    def read(self, rel: str, purpose: str, root: str = 'repo', pinned: bool = True) -> bytes:
        rel = Path(str(rel)).as_posix()
        self.guard(rel)                                           # before any byte is opened
        if rel.startswith('/') or '..' in rel.split('/'):
            raise ValueError(f'only relative paths are read: {rel}')
        if root not in self.roots:
            raise SystemExit(f'no root {root!r} configured (pass --ssd-runs-root for the external OOF logits)')
        key = (root, rel)
        if pinned and key not in self.pins:
            raise ValueError(f'unpinned read {root}:{rel} (every input must carry a frozen SHA-256)')
        target = self.no_symlink(root, rel)                       # lstat / resolve only: no byte opened yet
        data = target.read_bytes()
        sha = sha256_bytes(data)
        if pinned and sha != self.pins[key]:
            raise ValueError(f'SHA-256 mismatch for {root}:{rel}: {sha[:12]} != frozen {self.pins[key][:12]}')
        row = self.files.get(key)
        if row is None:
            self.files[key] = {'root': root if root == 'repo' else f'ssd_run:{self.ssd_run_id}', 'path': rel,
                               'sha256': sha, 'bytes': len(data), 'purpose': purpose, 'n_reads': 1,
                               'sha256_matches_freeze': bool(pinned)}
        else:
            if row['sha256'] != sha:
                raise SystemExit(f'HARD STOP: {rel} changed between two reads')
            row['n_reads'] += 1
        for m in ID_RX.finditer(rel):
            self.frames.add(m.group(0))
        return data

    def summary(self) -> dict[str, Any]:
        rows = [self.files[k] for k in sorted(self.files)]
        return {'n_files_opened': len(rows),
                'n_repo_files': sum(r['root'] == 'repo' for r in rows),
                'n_ssd_files': sum(r['root'] != 'repo' for r in rows),
                'n_reserved_frames_read': len(self.frames & RESERVED),
                'n_fold_locked_read': len(self.frames & FOLD_LOCKED),
                'os80_iib_05_read': DET05 in self.frames,
                'n_refused': len(self.refused),
                'ssd_writes': 0,
                'frames_read': sorted(self.frames),
                'files': rows}


# ================================================================================================ decoding ==
def png_decode(data: bytes) -> np.ndarray:
    """Non-interlaced 8 / 16-bit grey, grey+alpha, RGB or RGBA PNG with ``zlib`` + NumPy only; all five row filters
    are reconstructed exactly along the ``t = bpp * i + x`` wavefront (bytes on one wavefront are independent)."""
    if data[:8] != b'\x89PNG\r\n\x1a\n':
        raise ValueError('not a PNG')
    pos, head, idat = 8, None, []
    while pos + 12 <= len(data):
        size, kind = int.from_bytes(data[pos:pos + 4], 'big'), data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + size]
        if kind == b'IHDR':
            head = struct.unpack('>IIBBBBB', body)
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
    raw = zlib.decompress(b''.join(idat))
    if len(raw) != h * (stride + 1):
        raise ValueError('PNG pixel data does not match the header')
    rows = np.frombuffer(raw, np.uint8).reshape(h, stride + 1)
    ftype = rows[:, 0].astype(np.int64)
    if np.any(ftype > 4):
        raise ValueError('PNG row filter type > 4')
    filt = rows[:, 1:].astype(np.int32)
    if np.all(ftype <= 2):                                       # fast path: None / Sub / Up
        out8 = rows[:, 1:].copy()
        sub = np.flatnonzero(ftype == 1)
        if sub.size:
            out8[sub] = np.cumsum(out8[sub].reshape(sub.size, w, bpp), axis=1,
                                  dtype=np.uint8).reshape(sub.size, stride)
        for i in np.flatnonzero(ftype == 2):
            if i:
                out8[i] += out8[i - 1]
        u8 = out8
    else:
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


def _png_chunk(kind: bytes, body: bytes) -> bytes:
    return struct.pack('>I', len(body)) + kind + body + struct.pack('>I', zlib.crc32(kind + body) & 0xFFFFFFFF)


def png_encode_rgb(rgb: np.ndarray, level: int = 9) -> bytes:
    """8-bit RGB PNG with exactly ``IHDR``, one ``IDAT`` and ``IEND`` (``zlib`` + ``struct`` only, Up row filter)."""
    arr = np.ascontiguousarray(np.asarray(rgb).astype(np.uint8))
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f'expected HxWx3 RGB, got {arr.shape}')
    h, w = arr.shape[:2]
    raw = arr.reshape(h, w * 3)
    rows = np.empty((h, 1 + w * 3), np.uint8)
    rows[:, 0] = 2
    rows[0, 1:] = raw[0]
    rows[1:, 1:] = raw[1:] - raw[:-1]
    ihdr = struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)
    return (b'\x89PNG\r\n\x1a\n' + _png_chunk(b'IHDR', ihdr) + _png_chunk(b'IDAT', zlib.compress(rows.tobytes(), level))
            + _png_chunk(b'IEND', b''))


def load_npy(data: bytes) -> np.ndarray:
    return np.load(io.BytesIO(data), allow_pickle=False)


def load_npz(data: bytes) -> dict[str, np.ndarray]:
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        return {k: np.asarray(z[k]) for k in z.files}


def check_array(a: np.ndarray, shape: Sequence[int], dtype: str, what: str) -> np.ndarray:
    if tuple(a.shape) != tuple(int(s) for s in shape) or str(a.dtype) != dtype:
        raise SystemExit(f'HARD STOP: {what} is {a.shape} {a.dtype}, frozen {tuple(shape)} {dtype}')
    if a.dtype.kind == 'f' and not np.all(np.isfinite(a)):
        raise SystemExit(f'HARD STOP: {what} holds non-finite values')
    return a


def ens3(arrays: Sequence[np.ndarray]) -> np.ndarray:
    """float32 mean of the 3 seed logits."""
    return np.stack([np.asarray(a, np.float32) for a in arrays]).mean(axis=0, dtype=np.float32)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return MC.sigmoid(z)


# ================================================================================================ geometry ==
def distance_map(mask: np.ndarray, px_nm: float) -> np.ndarray:
    """``d(X)`` in nm: exact Euclidean distance from every pixel to the nearest pixel of ``X`` (0 inside ``X``);
    an empty ``X`` gives ``inf`` everywhere."""
    m = np.asarray(mask, bool)
    if not m.any():
        return np.full(m.shape, np.inf)
    return ndi.distance_transform_edt(~m, sampling=(float(px_nm), float(px_nm)))


def site_pixel(r: float, c: float, shape: Sequence[int]) -> tuple[int, int]:
    ri, ci = int(round(float(r))), int(round(float(c)))
    return min(max(ri, 0), int(shape[0]) - 1), min(max(ci, 0), int(shape[1]) - 1)


def stratum_member(dists: Mapping[str, np.ndarray], rules: Sequence[tuple[str, str]], r: float, c: float,
                   tol_nm: float = TOL_NM) -> bool:
    for name, op in rules:
        d = dists[name]
        ri, ci = site_pixel(r, c, d.shape)
        v = float(d[ri, ci])
        if op == 'le' and not v <= tol_nm:
            return False
        if op == 'gt' and not v > tol_nm:
            return False
    return True


def assign_strata(records_by_mask: Mapping[str, Sequence[Mapping[str, Any]]], dists: Mapping[str, np.ndarray],
                  tol_nm: float = TOL_NM) -> dict[str, list[int]]:
    """Stratum -> indices of the sites of its source mask that satisfy the frozen 50 nm rules."""
    out: dict[str, list[int]] = {}
    for name, (src, rules) in STRATA.items():
        recs = records_by_mask.get(src, ())
        out[name] = [i for i, rec in enumerate(recs)
                     if stratum_member(dists, rules, rec['r_px'], rec['c_px'], tol_nm)]
    return out


def site_measurable(rec: Mapping[str, Any]) -> bool:
    return rec['qa_covariates']['site_class'] in MEASURABLE


# ================================================================================================ features ==
def _median(vals: Iterable[Any]) -> float | None:
    v = [x for x in (fin(t) for t in vals) if x is not None]
    return float(np.median(np.asarray(v, np.float64))) if v else None


def _desc(vals: Iterable[Any]) -> dict[str, Any]:
    v = np.asarray([x for x in (fin(t) for t in vals) if x is not None], np.float64)
    if not v.size:
        return {'n': 0, 'median': None, 'q25': None, 'q75': None, 'iqr': None}
    q25, med, q75 = (float(t) for t in np.percentile(v, (25, 50, 75)))
    return {'n': int(v.size), 'median': med, 'q25': q25, 'q75': q75, 'iqr': q75 - q25}


def site_value(rec: Mapping[str, Any], feat: str, spread: float | None = None,
               curvature_ok: bool = True) -> float | None:
    if feat == 'qa_ensemble_std':
        return spread
    if feat == 'curvature_rad_per_um' and not curvature_ok:
        return None
    return fin(rec['physical_features'].get(feat))


def stratum_features(recs: Sequence[Mapping[str, Any]], spreads: Sequence[float | None] | None = None,
                     curvature_ok: bool = True) -> dict[str, Any]:
    """Frame x stratum values of the 6 primary and 4 exploratory features over the measurable-class sites."""
    idx = [i for i, r in enumerate(recs) if site_measurable(r)]
    spreads = list(spreads) if spreads is not None else [None] * len(recs)
    classes: dict[str, int] = {}
    for r in recs:
        k = r['qa_covariates']['site_class']
        classes[k] = classes.get(k, 0) + 1
    n = len(idx)
    ultra = [recs[i]['biological_tags'].get('ultrastructure_class') for i in idx]
    n_tri = sum(u == 'classic_trilaminar' for u in ultra)
    n_cmp = sum(u == 'single_compact_dark_band' for u in ultra)
    n_broad = sum(u == 'broad_oblique_grazing_ramp' for u in ultra)
    n_pair = sum(bool(recs[i]['biological_tags'].get('is_paired_interstitial')) for i in idx)
    prim = {f: _median(site_value(recs[i], f, curvature_ok=curvature_ok) for i in idx)
            for f in ('tau_densa_nm', 'lamina_rara_contrast', 'flank_asymmetry_nm', 'curvature_rad_per_um')}
    prim['split_paired_frac'] = n_pair / n if n else None
    prim['trilaminar_vs_compact_frac'] = n_tri / (n_tri + n_cmp) if (n_tri + n_cmp) else None
    expl = {'normalized_contrast': _median(site_value(recs[i], 'normalized_contrast') for i in idx),
            'broad_grazing_frac': n_broad / n if n else None,
            'tau_rail_nm': _median(site_value(recs[i], 'tau_rail_nm') for i in idx),
            'qa_ensemble_std': _median(spreads[i] for i in idx)}
    n_fin = {f: sum(site_value(recs[i], f, spreads[i], curvature_ok) is not None for i in idx)
             for f in (*MEDIAN_FEATURES, 'qa_ensemble_std')}
    return {'n_sites_all': len(recs), 'n_measurable': n, 'site_class_counts': dict(sorted(classes.items())),
            'n_finite_per_feature': n_fin,
            'ultrastructure_counts': {'classic_trilaminar': n_tri, 'single_compact_dark_band': n_cmp,
                                      'broad_oblique_grazing_ramp': n_broad,
                                      'other_abstained': n - n_tri - n_cmp - n_broad},
            'n_split_paired': n_pair, 'primary': prim, 'exploratory_secondary': expl}


def stratum_descriptive(recs: Sequence[Mapping[str, Any]], spreads: Sequence[float | None] | None = None,
                        curvature_ok: bool = True) -> dict[str, Any]:
    """SBF-SEM block: counts, medians, IQRs and proportions only (no test statistic of any kind)."""
    base = stratum_features(recs, spreads, curvature_ok)
    idx = [i for i, r in enumerate(recs) if site_measurable(r)]
    spreads = list(spreads) if spreads is not None else [None] * len(recs)
    dist = {f: _desc(site_value(recs[i], f, spreads[i], curvature_ok) for i in idx)
            for f in (*MEDIAN_FEATURES, 'qa_ensemble_std')}
    return {**base, 'distribution': dist}


# ================================================================================================ statistics ==
def signflip_exact(delta: Sequence[float]) -> float | None:
    """Exact two-sided paired sign-flip p over all ``2^n`` sign vectors, statistic ``|mean(delta)|``."""
    d = np.asarray(delta, np.float64)
    n = d.size
    if n == 0:
        return None
    signs = 1 - 2 * ((np.arange(2 ** n)[:, None] >> np.arange(n)[None, :]) & 1)
    t = np.abs((signs * d[None, :]).mean(axis=1))
    t_obs = abs(float(d.mean()))
    return float(np.count_nonzero(t >= t_obs - SIGNFLIP_TOL)) / float(2 ** n)


def wilcoxon_exact(delta: Sequence[float]) -> dict[str, Any]:
    """Two-sided exact Wilcoxon signed-rank with the frozen arguments (``zero_method='wilcox'``, ``method='exact'``).

    Round 2 (MUST_FIX 2): SciPy is always called first whenever ``n > 0``, zeros and ties included. The exact
    sign-flip p is substituted only when SciPy itself refuses (``ValueError``) or emits a warning; the substitution
    and its reason are then disclosed. The exact sign-flip p is returned alongside in every case."""
    d = np.asarray(delta, np.float64)
    sf = signflip_exact(d)
    if d.size == 0:
        return {'p': None, 'method': 'none (n = 0)', 'statistic': None, 'signflip_p': sf, 'substituted': False,
                'substitution_reason': None}
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            res = sps.wilcoxon(d, alternative='two-sided', zero_method='wilcox', method='exact')
        if caught:
            reason = 'scipy warning: ' + str(caught[0].message)[:120]
        else:
            return {'p': float(res.pvalue), 'method': 'scipy.stats.wilcoxon exact two-sided',
                    'statistic': float(res.statistic), 'signflip_p': sf, 'substituted': False,
                    'substitution_reason': None}
    except ValueError as exc:
        reason = f'scipy refused: {exc}'[:160]
    return {'p': sf, 'method': 'exact sign-flip (substituted for Wilcoxon)', 'statistic': None, 'signflip_p': sf,
            'substituted': True, 'substitution_reason': reason}


def holm(pvals: Sequence[float | None], m: int | None = None) -> list[float | None]:
    """Holm-Bonferroni adjusted p-values over ``m`` hypotheses (default: the list length); a missing p counts as 1.0
    in the step-down and is returned as ``None``."""
    m = len(pvals) if m is None else int(m)
    p = np.array([1.0 if fin(v) is None else float(v) for v in pvals], np.float64)
    order = np.argsort(p, kind='mergesort')
    adj = np.empty_like(p)
    running = 0.0
    for rank, j in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[j]))
        adj[j] = running
    return [None if fin(v) is None else float(a) for v, a in zip(pvals, adj)]


def bootstrap_median_ci(delta: Sequence[float], b: int = BOOT_B, seed: int = SEED) -> list[float] | None:
    d = np.asarray(delta, np.float64)
    if d.size == 0:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(int(b), d.size))
    meds = np.median(d[idx], axis=1)
    lo, hi = np.percentile(meds, (2.5, 97.5))
    return [float(lo), float(hi)]


def sign_counts(delta: Sequence[float]) -> dict[str, Any]:
    d = np.asarray(delta, np.float64)
    pos, neg = int(np.sum(d > 0)), int(np.sum(d < 0))
    med = float(np.median(d)) if d.size else 0.0
    k = pos if med > 0 else (neg if med < 0 else max(pos, neg))
    return {'n': int(d.size), 'n_pos': pos, 'n_neg': neg, 'n_zero': int(d.size) - pos - neg,
            'same_sign_k': k, 'same_sign_k_of_n': f'{k}/{int(d.size)}'}


def _effect(delta: Sequence[float]) -> dict[str, Any]:
    d = np.asarray(delta, np.float64)
    return {'median_delta': float(np.median(d)) if d.size else None,
            'mean_delta': float(d.mean()) if d.size else None, **sign_counts(d)}


def paired_deltas(rows: Sequence[Mapping[str, Any]], feat: str, block: str = 'primary') -> list[dict[str, Any]]:
    """Per eligible frame: ``Delta_f = test - reference`` when both values are finite."""
    out = []
    for r in rows:
        t, ref = fin(r['test'][block].get(feat)), fin(r['reference'][block].get(feat))
        if t is not None and ref is not None:
            out.append({'frame_id': r['frame_id'], 'fold': r['fold'], 'px_nm': r['px_nm'], 'delta': t - ref})
    return out


def family_rows(frames: Sequence[Mapping[str, Any]], test: str, ref: str) -> tuple[list[dict[str, Any]], list[str]]:
    rows, excluded = [], []
    for f in frames:
        a, b = f['strata'][test], f['strata'][ref]
        if a['n_measurable'] >= MIN_SITES and b['n_measurable'] >= MIN_SITES:
            rows.append({'frame_id': f['frame_id'], 'fold': f['fold'], 'px_nm': f['px_nm'], 'test': a,
                         'reference': b})
        else:
            excluded.append(f['frame_id'])
    return rows, excluded


def sensitivity(dd: Sequence[Mapping[str, Any]], tiers: Mapping[str, float]) -> dict[str, Any]:
    def eff(sel):
        return _effect([x['delta'] for x in sel])
    out = {'tier_split': {k: eff([x for x in dd if abs(x['px_nm'] - v) < 1e-6]) for k, v in tiers.items()},
           'leave_one_fold_out': {f'drop_{k}': eff([x for x in dd if x['fold'] != k]) for k in FOLDS},
           'drop_overlap_group': {f'drop_{k}': eff([x for x in dd if x['fold'] != k]) for k in OVERLAP_FOLDS}}
    out['drop_overlap_group']['drop_F1_and_F3'] = eff([x for x in dd if x['fold'] not in OVERLAP_FOLDS])
    out['note'] = 'descriptive only (median Delta_f and same-sign k/n); no test in any sensitivity subset'
    return out


def run_family(frames: Sequence[Mapping[str, Any]], test: str, ref: str, tiers: Mapping[str, float],
               label: str) -> dict[str, Any]:
    rows, excluded = family_rows(frames, test, ref)
    n_elig = len(rows)
    feats: dict[str, Any] = {}
    for feat in PRIMARY:
        dd = paired_deltas(rows, feat)
        delta = [x['delta'] for x in dd]
        w = wilcoxon_exact(delta)
        feats[feat] = {'n_frames': len(dd), 'frames': [x['frame_id'] for x in dd],
                       'deltas': {x['frame_id']: x['delta'] for x in dd},
                       'underpowered_for_holm': len(dd) < UNDERPOWERED_N,
                       'primary_p': w['p'], 'primary_p_method': w['method'], 'wilcoxon_statistic': w['statistic'],
                       'wilcoxon_substituted': w['substituted'],
                       'wilcoxon_substitution_reason': w.get('substitution_reason'),
                       'signflip_p': signflip_exact(delta),
                       'p_floor_two_sided': (2.0 / 2 ** len(dd)) if dd else None,
                       'bootstrap_median_ci95': bootstrap_median_ci(delta),
                       **_effect(delta), 'sensitivity': sensitivity(dd, tiers)}
    adj = holm([feats[f]['primary_p'] for f in PRIMARY], m=len(PRIMARY))
    adj_sf = holm([feats[f]['signflip_p'] for f in PRIMARY], m=len(PRIMARY))
    for f, a, s in zip(PRIMARY, adj, adj_sf):
        feats[f]['holm_p'] = a
        feats[f]['holm_reject_at_0_05'] = bool(a is not None and a <= ALPHA)
        feats[f]['signflip_holm_p'] = s
        feats[f]['signflip_holm_reject_at_0_05'] = bool(s is not None and s <= ALPHA)
    expl = {}
    for feat in EXPLORATORY:
        dd = paired_deltas(rows, feat, 'exploratory_secondary')
        delta = [x['delta'] for x in dd]
        expl[feat] = {'n_frames': len(dd), 'deltas': {x['frame_id']: x['delta'] for x in dd}, **_effect(delta),
                      'uncorrected_signflip_p_exploratory': signflip_exact(delta)}
    return {'label': label, 'test_arm': test, 'reference_arm': ref, 'min_sites_per_arm': MIN_SITES,
            'n_frames_eligible': n_elig, 'frames_eligible': [r['frame_id'] for r in rows],
            'frames_excluded_lt_min_sites': excluded,
            'underpowered_for_holm': n_elig < UNDERPOWERED_N,
            'n_holm_rejections': sum(feats[f]['holm_reject_at_0_05'] for f in PRIMARY),
            'n_signflip_holm_rejections': sum(feats[f]['signflip_holm_reject_at_0_05'] for f in PRIMARY),
            'primary_features': feats,
            'exploratory_secondary': {'quarantined': True, 'in_holm_family': False,
                                      'note': 'exploratory, never in a Holm family; uncorrected values only',
                                      'features': expl}}


def cross_source(frames: Sequence[Mapping[str, Any]], tiers: Mapping[str, float]) -> dict[str, Any]:
    test, ref = CROSS_SOURCE
    rows, excluded = family_rows(frames, test, ref)
    out = {}
    for feat in PRIMARY:
        dd = paired_deltas(rows, feat)
        delta = [x['delta'] for x in dd]
        out[feat] = {'n_frames': len(dd), **_effect(delta), 'uncorrected_signflip_p_sensitivity': signflip_exact(delta)}
    return {'label': 'cross-source sensitivity (outside Holm): Human_minus_DualAI on human_raw_brush vs '
                     'Human_intersect_DualAI on dual_ai_mask', 'in_holm_family': False,
            'n_frames_eligible': len(rows), 'frames_excluded_lt_min_sites': excluded, 'features': out}


# ================================================================================================ analysis ==
def analyze_masks(img: np.ndarray, px: float, masks: Mapping[str, np.ndarray], fid: str, modality: str
                  ) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    recs, meta = {}, {}
    for name in ANALYZED_MASKS:
        m = np.asarray(masks[name], bool)
        pred = {'logit': np.where(m, np.float32(1.0), np.float32(-1.0)).astype(np.float32),
                'prob': m.astype(np.float32), 'ensemble_std': None}
        res = MC.analyze_frame(img, px, pred, modality=modality, threshold=0.0, frame_id=fid,
                               max_sites=MAX_SITES[modality])
        s = res['morphometry']['sites']
        spacing = s['mean_site_spacing_nm']
        guard = spacing is not None and spacing > CURVATURE_MAX_EDGE_NM
        recs[name] = res['site_records']
        meta[name] = {'mask_px': int(m.sum()), 'n_candidate_sites': int(s['n_candidate_sites']),
                      'n_kept_sites': int(s['n_sites']), 'mean_site_spacing_nm': spacing,
                      'subsampled': bool(s['subsampled']), 'curvature_guard_nan': bool(guard),
                      'curvature_ok': not guard}
    return recs, meta


def frame_block(fid: str, fold: str | None, px: float, img: np.ndarray, masks: Mapping[str, np.ndarray],
                spread_map: np.ndarray, modality: str, descriptive: bool = False) -> tuple[dict[str, Any], dict]:
    recs, meta = analyze_masks(img, px, masks, fid, modality)
    dists = {k: distance_map(masks[k], px) for k in DIST_MASKS}
    strata_idx = assign_strata(recs, dists)
    strata, sites_keep = {}, {}
    for name, (src, _rules) in STRATA.items():
        sel = [recs[src][i] for i in strata_idx[name]]
        spreads = [fin(spread_map[site_pixel(r['r_px'], r['c_px'], spread_map.shape)]) for r in sel]
        ok = meta[src]['curvature_ok']
        strata[name] = (stratum_descriptive if descriptive else stratum_features)(sel, spreads, ok)
        strata[name]['source_mask'] = src
        if name in GALLERY_STRATA:
            sites_keep[name] = [{'r_px': r['r_px'], 'c_px': r['c_px'],
                                 'site_class': r['qa_covariates']['site_class'],
                                 'ultrastructure_class': r['biological_tags'].get('ultrastructure_class'),
                                 'is_paired_interstitial': bool(r['biological_tags'].get('is_paired_interstitial')),
                                 'qa_ensemble_std': sp,
                                 **{f: site_value(r, f, curvature_ok=ok) for f in MEDIAN_FEATURES}}
                                for r, sp in zip(sel, spreads) if site_measurable(r)]
    block = {'frame_id': fid, 'fold': fold, 'px_nm': px, 'masks': meta, 'strata': strata}
    return block, sites_keep


# ================================================================================================ gallery ==
def select_gallery(pool: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]], frame_order: Sequence[str],
                   n_per: int, seed: int = SEED) -> list[dict[str, Any]]:
    """Per stratum: a seeded random frame order, then round-robin draws of one uniformly random measurable-class
    site per frame without replacement (frames without remaining sites are skipped) until ``n_per`` crops."""
    rng = np.random.default_rng(seed)
    picks = []
    for stratum in GALLERY_STRATA:
        order = [frame_order[i] for i in rng.permutation(len(frame_order))]
        left = {f: list(range(len(pool[f][stratum]))) for f in order}
        k = 0
        while k < n_per and any(left[f] for f in order):
            for f in order:
                if k >= n_per:
                    break
                if not left[f]:
                    continue
                j = left[f].pop(int(rng.integers(len(left[f]))))
                s = pool[f][stratum][j]
                picks.append({'stratum': stratum, 'rank': k, 'frame_id': f, 'r_px': s['r_px'], 'c_px': s['c_px'],
                              'readouts': {kk: vv for kk, vv in s.items() if kk not in ('r_px', 'c_px')}})
                k += 1
    return picks


def crop_box(r: float, c: float, shape: Sequence[int], size: int = CROP) -> list[int]:
    ri, ci = site_pixel(r, c, shape)
    h = size // 2
    return [max(ri - h, 0), min(ri - h + size, int(shape[0])), max(ci - h, 0), min(ci - h + size, int(shape[1]))]


def render_pair(img: np.ndarray, human: np.ndarray, dual: np.ndarray, r: float, c: float) -> np.ndarray:
    """``raw | overlay`` (256 x 516 RGB). Out-of-image parts of a border crop stay black."""
    r0, r1, c0, c1 = crop_box(r, c, img.shape)
    ri, ci = site_pixel(r, c, img.shape)
    h = CROP // 2
    g = np.zeros((CROP, CROP), np.uint8)
    hm = np.zeros((CROP, CROP), bool)
    dm = np.zeros((CROP, CROP), bool)
    rr0, cc0 = r0 - (ri - h), c0 - (ci - h)
    g[rr0:rr0 + r1 - r0, cc0:cc0 + c1 - c0] = np.asarray(img[r0:r1, c0:c1]).astype(np.uint8)
    hm[rr0:rr0 + r1 - r0, cc0:cc0 + c1 - c0] = human[r0:r1, c0:c1]
    dm[rr0:rr0 + r1 - r0, cc0:cc0 + c1 - c0] = dual[r0:r1, c0:c1]
    raw = np.repeat(g[..., None], 3, axis=2)
    ov = raw.astype(np.float32)
    for sel, col in ((hm & ~dm, OVERLAY['human_raw_brush']), (dm & ~hm, OVERLAY['dual_ai_mask']),
                     (hm & dm, OVERLAY['both'])):
        ov[sel] = (1 - OVERLAY_ALPHA) * ov[sel] + OVERLAY_ALPHA * np.asarray(col, np.float32)
    ov = np.clip(np.rint(ov), 0, 255).astype(np.uint8)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):              # four ticks around the site, centre left clear
        for t in range(8, 18):
            y, x = h + dr * t, h + dc * t
            ov[max(y - 1, 0):y + 1, max(x - 1, 0):x + 1] = OVERLAY['site']
    sep = np.full((CROP, 4, 3), 255, np.uint8)
    return np.concatenate([raw, sep, ov], axis=1)


def thumb(pair: np.ndarray, k: int = THUMB_K) -> np.ndarray:
    h, w = pair.shape[0] // k * k, pair.shape[1] // k * k
    a = pair[:h, :w].astype(np.float32).reshape(h // k, k, w // k, k, 3).mean(axis=(1, 3))
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


def compose_sheet(tiles_by_stratum: Mapping[str, Sequence[np.ndarray]], cols: int = SHEET_COLS) -> np.ndarray:
    th, tw = CROP // THUMB_K, (2 * CROP + 4) // THUMB_K
    gap, band, head = 6, 12, 6
    width = cols * tw + (cols - 1) * gap
    blocks = []
    for stratum in GALLERY_STRATA:
        tiles = list(tiles_by_stratum.get(stratum, ()))
        nrow = max(1, math.ceil(len(tiles) / cols))
        blk = np.full((head + nrow * th + (nrow - 1) * gap, width, 3), 24, np.uint8)
        blk[:head] = STRATUM_COLOURS[stratum]
        for i, t in enumerate(tiles):
            rr, cc = divmod(i, cols)
            y, x = head + rr * (th + gap), cc * (tw + gap)
            blk[y:y + th, x:x + tw] = t[:th, :tw]
        blocks.append(blk)
        blocks.append(np.full((band, width, 3), 0, np.uint8))
    return np.concatenate(blocks[:-1], axis=0)


def check_png_clean(data: bytes) -> dict[str, Any]:
    chunks = png_chunk_types(data)
    out = {'chunks': chunks, 'chunk_set_ok': set(chunks) == {'IHDR', 'IDAT', 'IEND'}, 'bytes': len(data),
           'public_export_check_png': None}
    if pe is not None:
        try:
            fields = pe.check_png(data, pe.Budget())
            out['public_export_check_png'] = 'clean' if fields == [] else f'{len(fields)} metadata fields'
        except Exception as exc:                                     # noqa: BLE001 - recorded and raised below
            out['public_export_check_png'] = f'refused: {exc}'
    if not out['chunk_set_ok'] or len(data) > PNG_MAX_BYTES or out['public_export_check_png'] not in (None, 'clean'):
        raise SystemExit(f'HARD STOP: gallery PNG not clean ({out})')
    return out


def build_gallery(picks: Sequence[Mapping[str, Any]], frames_px: Mapping[str, Mapping[str, Any]], modality: str,
                  fig_dir: Path | None) -> dict[str, Any]:
    tiles: dict[str, list[np.ndarray]] = {}
    rows = []
    for p in picks:
        fr = frames_px[p['frame_id']]
        pair = render_pair(fr['img'], fr['human'], fr['dual'], p['r_px'], p['c_px'])
        data = png_encode_rgb(pair)
        chk = check_png_clean(data)
        ri, ci = site_pixel(p['r_px'], p['c_px'], fr['img'].shape)
        name = f'{modality}_{p["stratum"]}_{p["rank"]:02d}_{p["frame_id"]}_r{ri}_c{ci}.png'
        if fig_dir is not None:
            (fig_dir / 'crops').mkdir(parents=True, exist_ok=True)
            (fig_dir / 'crops' / name).write_bytes(data)
        tiles.setdefault(p['stratum'], []).append(thumb(pair))
        rows.append({'modality': modality, 'stratum': p['stratum'], 'rank': p['rank'], 'frame_id': p['frame_id'],
                     'r_px': p['r_px'], 'c_px': p['c_px'], 'crop_box_rc': crop_box(p['r_px'], p['c_px'],
                                                                                   fr['img'].shape),
                     'path': f'{FIG_DIR_REL}/crops/{name}', 'sha256': sha256_bytes(data), 'png': chk,
                     'local_feature_readouts': p['readouts']})
    sheet = compose_sheet(tiles)
    sheet_name = 'tem_discrepancy_gallery.png' if modality == 'tem' else 'sbfsem_0031_discrepancy_gallery.png'
    data = png_encode_rgb(sheet)
    chk = check_png_clean(data)
    if fig_dir is not None:
        fig_dir.mkdir(parents=True, exist_ok=True)
        (fig_dir / sheet_name).write_bytes(data)
    return {'sheet': {'path': f'{FIG_DIR_REL}/{sheet_name}', 'sha256': sha256_bytes(data),
                      'shape_hw': [int(sheet.shape[0]), int(sheet.shape[1])], 'png': chk},
            'crops': rows}


def gallery_counts(picks: Sequence[Mapping[str, Any]], n_per: int) -> dict[str, Any]:
    out = {}
    for s in GALLERY_STRATA:
        sel = [p for p in picks if p['stratum'] == s]
        frames: dict[str, int] = {}
        for p in sel:
            frames[p['frame_id']] = frames.get(p['frame_id'], 0) + 1
        out[s] = {'n_requested': n_per, 'n_drawn': len(sel), 'shortfall': n_per - len(sel),
                  'per_frame': dict(sorted(frames.items()))}
    return out


# ================================================================================================ pipeline ==
def verify_freeze(led: Ledger) -> tuple[dict[str, Any], bytes]:
    data = led.read(f'{OUT_DIR_REL}/{FREEZE_NAME}', 'DEC-41g protocol freeze (checked against its sidecar)',
                    pinned=False)
    side = led.read(f'{OUT_DIR_REL}/{FREEZE_SIDECAR}', 'protocol freeze sidecar', pinned=False).decode('ascii').split()
    sha = sha256_bytes(data)
    if not side or side[0] != sha or sha != FREEZE_SHA256:
        raise SystemExit(f'HARD STOP: {FREEZE_NAME} SHA-256 {sha[:12]} does not match its sidecar / {FREEZE_SHA256[:12]}')
    return json.loads(data.decode('utf-8')), data


def pin_all(led: Ledger, fr: Mapping[str, Any]) -> None:
    for u in fr['upstream_sha256']:
        led.pin('repo', u['path'], u['sha256'])
    for f in fr['tem_inputs']['frames']:
        for k in ('image', 'human_mask', 'dinov2_base_c2_oof'):
            led.pin('repo', f[k]['path'], f[k]['sha256'])
    sb = fr['sbfsem_inputs']
    led.pin('repo', sb['image']['path'], sb['image']['sha256'])
    led.pin('repo', sb['human_mask']['path'], sb['human_mask']['sha256'])
    for f in sb['dinov2_base_vfm_nnpu_l8_part_a_val']:
        led.pin('repo', f['path'], f['sha256'])
    for f in fr['external_ssd_oof_inputs']['files']:
        led.pin('ssd_run', f['rel_subpath'], f['sha256'])


def verify_upstream(led: Ledger, fr: Mapping[str, Any]) -> dict[str, Any]:
    """Read every upstream file (digest-checked) and re-derive the frozen firewall lists and the 4 cutoffs."""
    docs, raw_docs = {}, {}
    for u in fr['upstream_sha256']:
        data = led.read(u['path'], 'upstream receipt (digest check)')
        raw_docs[u['path']] = data
        if u['path'].endswith('.json'):
            docs[u['path']] = json.loads(data.decode('utf-8'))
    split = docs['bench/results/2026-12-15-1-11-rd-m0/split_1_11_v1.json']
    if sorted(split['reserved_prospective_pool']['frames']) != sorted(RESERVED) or \
            sorted(split['fold_locked_unlabelled']) != sorted(FOLD_LOCKED) or \
            sorted(fr['firewall']['reserved_frames']) != sorted(RESERVED) or \
            sorted(fr['firewall']['fold_locked_frames']) != sorted(FOLD_LOCKED):
        raise SystemExit('HARD STOP: firewall lists differ from split_1_11_v1.json / the freeze')
    th = fr['thresholds']
    f1 = docs['bench/results/2026-12-17-1-11-dec41f-emdino-v2/f1_custody_parity.json']
    em_rules = f1['tem_same_yardstick']['arms']['emdino_lora_a1_cnull']['ens3']['fold_cal_rules']['ens3']
    checks = {}
    for k in FOLDS:
        rule = em_rules[k]
        p = float(rule.split('@')[1])
        cut = math.log(p / (1.0 - p))
        want = th['emdino_tem_fold_cal_ens3']['per_fold'][k]
        if rule != want['rule'] or abs(cut - want['logit_cutoff']) > 1e-12:
            raise SystemExit(f'HARD STOP: EM-DINO {k} cutoff {rule} {cut} != frozen {want}')
        checks[f'emdino_tem_{k}'] = cut
    c2 = docs['runs/1_11_rd/m2b/eval/C2_dinov2b_lora_nnPU.json']['calibration']['per_seed']
    for k in FOLDS:
        ps = [float(c2[str(s)][k]['rule']['p']) for s in (42, 137, 2026)]
        if any(c2[str(s)][k]['rule']['kind'] != 'global' for s in (42, 137, 2026)):
            raise SystemExit(f'HARD STOP: C2 {k} fold_cal rule is not global')
        mean = math.fsum(math.log(p / (1.0 - p)) for p in ps) / 3.0
        want = th['dinov2_base_tem_fold_cal_ens3']['per_fold'][k]['logit_cutoff']
        if abs(mean - want) > 1e-6:
            raise SystemExit(f'HARD STOP: C2 {k} fold mean {mean} != frozen {want}')
        checks[f'dinov2_tem_{k}'] = mean
    sb = f1['sbfsem_same_yardstick']['part_a']['reps']['ens3']['train_half_cal']
    if abs(float(sb['threshold']) - th['emdino_sbfsem_0031_val_half_train_half_cal_ens3']['logit_cutoff']) > 1e-9:
        raise SystemExit('HARD STOP: EM-DINO SBF-SEM cutoff differs from f1_custody_parity.json')
    m3 = docs['bench/results/2026-12-16-1-11-rd-m3-sbfsem/summary_m3.json']
    per = m3['part_a']['arms']['VFM_nnPU_L8']['train_half_cal']['per_seed']
    cuts = [float(per[s]['threshold']) for s in ('42', '137', '2026')]
    dv = th['dinov2_base_sbfsem_0031_val_half_train_half_cal_ens3']
    if any(abs(a - float(dv['per_seed_cutoffs'][s])) > 1e-9 for a, s in zip(cuts, ('42', '137', '2026'))) or \
            abs(sum(cuts) / 3.0 - dv['logit_cutoff']) > 1e-9:
        raise SystemExit('HARD STOP: DINOv2-base SBF-SEM cutoffs differ from summary_m3.json')
    checks['emdino_sbfsem'] = float(sb['threshold'])
    checks['dinov2_sbfsem'] = sum(cuts) / 3.0
    rows = raw_docs['data/challenges_2026/1.11/index/manifest_mic_1_11.csv']
    lines = rows.decode('utf-8').splitlines()
    head = lines[0].split(',')
    man = {}
    for ln in lines[1:]:
        cells = ln.split(',')
        if len(cells) == len(head):
            man[cells[0]] = dict(zip(head, cells))
    for f in fr['tem_inputs']['frames']:
        row = man.get(f['frame_id'])
        if row is None or row['image_sha256'] != f['image']['sha256'] or \
                abs(float(row['pixel_size_nm']) - f['px_nm_manifest']) > 1e-9:
            raise SystemExit(f'HARD STOP: manifest row of {f["frame_id"]} differs from the freeze')
    sbf = fr['sbfsem_inputs']
    if man.get(sbf['frame_id'], {}).get('image_sha256') != sbf['image']['sha256']:
        raise SystemExit('HARD STOP: manifest row of 0031 differs from the freeze')
    return {'cutoffs_rederived': checks, 'firewall_lists_match_split': True, 'manifest_rows_match': True,
            'n_upstream_files': len(fr['upstream_sha256'])}


def load_tem_frame(led: Ledger, fr: Mapping[str, Any], f: Mapping[str, Any]) -> dict[str, Any]:
    fid, fold, px = f['frame_id'], f['fold'], float(f['px_nm_manifest'])
    led.guard(fid)
    img = check_array(png_decode(led.read(f['image']['path'], 'TEM grey image')), f['image']['shape'], 'uint8',
                      f'{fid} image')
    hm = check_array(png_decode(led.read(f['human_mask']['path'], 'TEM human mask')), f['human_mask']['shape'],
                     'uint8', f'{fid} human mask')
    if sorted(np.unique(hm).tolist()) != list(f['human_mask']['unique']):
        raise SystemExit(f'HARD STOP: {fid} human mask values {np.unique(hm)} != frozen {{0, 1}}')
    npz = load_npz(led.read(f['dinov2_base_c2_oof']['path'], 'DINOv2-base C2 OOF logits'))
    keys = fr['thresholds']['dinov2_base_tem_fold_cal_ens3']['npz_keys']
    dv = [check_array(npz[k], f['dinov2_base_c2_oof']['arrays'][k]['shape'],
                      f['dinov2_base_c2_oof']['arrays'][k]['dtype'], f'{fid} {k}') for k in keys]
    ssd = {x['rel_subpath']: x for x in fr['external_ssd_oof_inputs']['files']}
    em = [check_array(load_npy(led.read(p, 'EM-DINO OOF logit (external, read-only)', root='ssd_run')),
                      ssd[p]['shape'], ssd[p]['dtype'], f'{fid} {p.split("/")[1]}')
          for p in f['emdino_oof_rel_subpaths']]
    del npz
    em3, dv3 = ens3(em), ens3(dv)
    th = fr['thresholds']
    cut_em = th['emdino_tem_fold_cal_ens3']['per_fold'][fold]['logit_cutoff']
    cut_dv = th['dinov2_base_tem_fold_cal_ens3']['per_fold'][fold]['logit_cutoff']
    raw = hm == 1
    masks = {'mask_emdino': em3 >= cut_em, 'mask_dinov2': dv3 >= cut_dv, 'human_raw_brush': raw,
             'human_eroded_rim_255': TG.erode_brush_core(raw, px)}
    masks['dual_ai_mask'] = masks['mask_emdino'] & masks['mask_dinov2']
    n_raw, n_er = int(raw.sum()), int(masks['human_eroded_rim_255'].sum())
    if n_raw != f['human_mask']['n_raw_brush_px'] or n_er != f['human_mask']['n_eroded_rim_255_px']:
        raise SystemExit(f'HARD STOP: {fid} raw / eroded px {n_raw} / {n_er} != frozen')
    spread = np.abs(sigmoid(em3) - sigmoid(dv3)).astype(np.float32)
    return {'fid': fid, 'fold': fold, 'px': px, 'img': img, 'masks': masks, 'spread': spread,
            'cutoffs': {'emdino': cut_em, 'dinov2': cut_dv}}


def load_sbf(led: Ledger, fr: Mapping[str, Any]) -> dict[str, Any]:
    sb = fr['sbfsem_inputs']
    c0, c1 = sb['val_half_cols']
    img = check_array(png_decode(led.read(sb['image']['path'], 'SBF-SEM 0031 grey image')), sb['image']['shape'],
                      'uint8', '0031 image')[:, c0:c1]
    hm_full = check_array(png_decode(led.read(sb['human_mask']['path'], 'SBF-SEM 0031 human mask')),
                          sb['human_mask']['shape'], 'uint8', '0031 human mask')
    if sorted(np.unique(hm_full).tolist()) != list(sb['human_mask']['unique']):
        raise SystemExit('HARD STOP: 0031 human mask values differ from {0, 1}')
    hm = hm_full[:, c0:c1]
    if sorted(np.unique(hm).tolist()) != list(sb['human_mask']['unique_val_half']) or \
            list(img.shape) != list(sb['val_half_shape']):
        raise SystemExit('HARD STOP: 0031 val half differs from the freeze')
    dv = [check_array(load_npy(led.read(x['path'], 'DINOv2-base VFM_nnPU_L8 Part A val logit')), x['shape'],
                      x['dtype'], x['path'].rsplit('/', 1)[-1]) for x in sb['dinov2_base_vfm_nnpu_l8_part_a_val']]
    ssd = [x for x in fr['external_ssd_oof_inputs']['files'] if x['rel_subpath'].startswith('phase_d_sbfsem/')]
    em = [check_array(load_npy(led.read(x['rel_subpath'], 'EM-DINO Part A val logit (external, read-only)',
                                        root='ssd_run')), x['shape'], x['dtype'], x['rel_subpath'].split('/')[1])
          for x in ssd]
    em3, dv3 = ens3(em), ens3(dv)
    th = fr['thresholds']
    px = float(sb['px_nm'])
    raw = hm == 1
    masks = {'mask_emdino': em3 >= th['emdino_sbfsem_0031_val_half_train_half_cal_ens3']['logit_cutoff'],
             'mask_dinov2': dv3 >= th['dinov2_base_sbfsem_0031_val_half_train_half_cal_ens3']['logit_cutoff'],
             'human_raw_brush': raw, 'human_eroded_rim_255': TG.erode_brush_core(raw, px)}
    masks['dual_ai_mask'] = masks['mask_emdino'] & masks['mask_dinov2']
    if int(raw.sum()) != sb['human_mask']['n_raw_brush_px_val_half'] or \
            int(masks['human_eroded_rim_255'].sum()) != sb['human_mask']['n_eroded_rim_255_px_val_half']:
        raise SystemExit('HARD STOP: 0031 val-half raw / eroded px differ from the freeze')
    spread = np.abs(sigmoid(em3) - sigmoid(dv3)).astype(np.float32)
    return {'fid': sb['frame_id'], 'px': px, 'img': np.ascontiguousarray(img), 'masks': masks, 'spread': spread}


def mask_overlap(masks: Mapping[str, np.ndarray]) -> dict[str, int]:
    e, d, h = masks['mask_emdino'], masks['mask_dinov2'], masks['human_raw_brush']
    return {'mask_emdino_px': int(e.sum()), 'mask_dinov2_px': int(d.sum()), 'dual_ai_px': int((e & d).sum()),
            'human_raw_brush_px': int(h.sum()), 'human_eroded_rim_255_px': int(masks['human_eroded_rim_255'].sum()),
            'human_and_dual_px': int((h & e & d).sum())}


def run(ssd_root: Path, out_dir: Path, fig_dir: Path | None, log=print, r2: bool = False) -> dict[str, Any]:
    led = Ledger(REPO)
    fr, _ = verify_freeze(led)
    run_id = fr['external_ssd_oof_inputs']['ssd_run_id']
    if ssd_root.name != run_id:
        raise SystemExit(f'--ssd-runs-root must be the folder of the frozen ssd_run_id {run_id}')
    led.roots['ssd_run'] = Path(ssd_root)
    led.ssd_run_id = run_id
    pin_all(led, fr)
    upstream = verify_upstream(led, fr)
    tiers = {'high_mag_3.37705': fr['tem_inputs']['tiers_nm_per_px']['high_mag'],
             'low_mag_5.510343': fr['tem_inputs']['tiers_nm_per_px']['low_mag']}

    frames, pool, keep, overlap = [], {}, {}, {}
    for f in fr['tem_inputs']['frames']:
        d = load_tem_frame(led, fr, f)
        log(f'[DEC-41g] TEM {d["fid"]} ({d["fold"]}, {d["px"]} nm/px)')
        block, sites = frame_block(d['fid'], d['fold'], d['px'], d['img'], d['masks'], d['spread'], 'tem')
        block['cutoffs'] = d['cutoffs']
        overlap[d['fid']] = mask_overlap(d['masks'])
        block['mask_pixels'] = overlap[d['fid']]
        frames.append(block)
        pool[d['fid']] = sites
        keep[d['fid']] = {'img': d['img'], 'human': d['masks']['human_raw_brush'], 'dual': d['masks']['dual_ai_mask']}
        del d

    fam = {k: run_family(frames, t, r, tiers, k) for k, (t, r) in FAMILIES.items()}
    xs = cross_source(frames, tiers)
    order = [f['frame_id'] for f in frames]

    s = load_sbf(led, fr)
    log(f'[DEC-41g] SBF-SEM {s["fid"]} val half {s["img"].shape}')
    sblock, ssites = frame_block(s['fid'], None, s['px'], s['img'], s['masks'], s['spread'], 'sbfsem',
                                 descriptive=True)
    sblock['mask_pixels'] = mask_overlap(s['masks'])

    picks_tem = select_gallery(pool, order, GALLERY_N['tem'])
    picks_sbf = select_gallery({s['fid']: ssites}, [s['fid']], GALLERY_N['sbfsem'])
    if fig_dir is not None:
        g_tem = build_gallery(picks_tem, keep, 'tem', fig_dir)
        g_sbf = build_gallery(picks_sbf, {s['fid']: {'img': s['img'], 'human': s['masks']['human_raw_brush'],
                                                     'dual': s['masks']['dual_ai_mask']}}, 'sbfsem', fig_dir)
        manifest = {'schema': 'dec41g_gallery_manifest/v1', 'decision_id': DECISION, 'seed': SEED,
                    'selection': fr['visual_gallery_plan']['selection'], 'crop_px': CROP,
                    'overlay_legend': {'magenta': 'human_raw_brush only', 'green': 'dual_ai_mask only',
                                       'white': 'human_raw_brush and dual_ai_mask', 'yellow ticks': 'site centre'},
                    'tem': g_tem, 'sbfsem_0031_val_half': g_sbf,
                    'note': 'dev only, single specimen Os80_IIb; crops are un-cherry-picked seeded random draws'}
        (fig_dir / 'gallery_manifest.json').write_text(dumps(manifest), encoding='utf-8')

    ledger = {'schema': LEDGER_SCHEMA, 'decision_id': DECISION, 'date_jst': DATE_JST,
              'protocol_freeze': {'path': f'{OUT_DIR_REL}/{FREEZE_NAME}', 'sha256': FREEZE_SHA256,
                                  'sidecar_verified': True},
              'ssd_run_id': run_id, 'ssd_access': 'read-only (relative sub-paths only)', **led.summary()}
    req = fr['firewall']['requirements']
    for k in ('n_reserved_frames_read', 'n_fold_locked_read', 'os80_iib_05_read', 'ssd_writes'):
        if ledger[k] != req[k]:
            raise SystemExit(f'HARD STOP: {k} = {ledger[k]} != {req[k]}')
    n_ssd_frozen = fr['external_ssd_oof_inputs']['n_files']
    if ledger['n_ssd_files'] != n_ssd_frozen:
        raise SystemExit(f'HARD STOP: {ledger["n_ssd_files"]} external files read, frozen {n_ssd_frozen}')

    summary = build_summary(fr, upstream, frames, fam, xs, sblock, picks_tem, picks_sbf, ledger)
    if not r2:
        write_receipts(out_dir, summary, ledger)
        return {'summary': summary, 'ledger': ledger}
    # ---- Round 2 (additive): verify the preserved R1 receipts, compare, write only the *_r2 receipts + NOTES
    counts = led.r2_counts()
    if counts['n_pinned_inputs_matched'] + counts['n_unpinned_freeze_self_checked'] != ledger['n_files_opened'] or \
            counts['unpinned_freeze_self_checked'] != sorted([f'{OUT_DIR_REL}/{FREEZE_NAME}',
                                                              f'{OUT_DIR_REL}/{FREEZE_SIDECAR}']):
        raise SystemExit(f'HARD STOP: unexpected custody split {counts}')
    r1, r1_rows = read_r1_receipts()
    repro = r1_reproduction(summary, ledger, r1['summary'], r1['ledger'])
    repro['r1_summary_sha256'], repro['r1_ledger_sha256'] = r1['summary_sha256'], r1['ledger_sha256']
    ledger_r2 = {**ledger, 'schema': LEDGER_SCHEMA_R2, 'round': 'R2', **counts,
                 'n_files_opened_scope': ('analysis inputs only (the same 65 files as Round 1); the 4 preserved Round-1 '
                                          'receipt files and the runner itself are opened separately and listed under '
                                          'r1_receipt_check / execution_provenance'),
                 'r1_receipt_check': {'n_files_opened': len(r1_rows), 'files': r1_rows,
                                      'all_match_sidecars': all(r['sha256_matches_sidecar'] is not False
                                                                for r in r1_rows),
                                      'r1_files_written': 0}}
    summary_r2 = {**summary, 'schema': SCHEMA_R2, 'round': 'R2',
                  'custody': {**summary['custody'], **{k: counts[k] for k in (
                      'n_pinned_inputs_matched', 'n_pinned_repo_inputs_matched', 'n_pinned_ssd_inputs_matched',
                      'n_unpinned_freeze_self_checked', 'ssd_writes_scope')}},
                  'r1_reproduction': repro, 'execution_provenance': execution_provenance(run_id),
                  'remediation_r2': remediation_block(summary)}
    write_receipts_r2(out_dir, summary_r2, ledger_r2)
    return {'summary': summary_r2, 'ledger': ledger_r2}


# ================================================================================================ round 2 ==
def read_r1_receipts() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Read the preserved Round-1 summary and ledger (always from the repo receipt folder) through a separate guarded
    ledger, each pinned to the digest in its own ``.sha256`` sidecar; any mismatch is a hard stop."""
    led = Ledger(REPO)
    docs, rows = {}, []
    for key, name in (('summary', SUMMARY_NAME), ('ledger', LEDGER_NAME)):
        side_rel, rel = f'{OUT_DIR_REL}/{SIDECARS[name]}', f'{OUT_DIR_REL}/{name}'
        side_data = led.read(side_rel, 'Round-1 receipt sidecar (read-only)', pinned=False)
        side = side_data.decode('ascii').split()
        if len(side) != 2 or side[1] != name or len(side[0]) != 64:
            raise SystemExit(f'HARD STOP: malformed Round-1 sidecar {SIDECARS[name]}')
        led.pin('repo', rel, side[0])
        data = led.read(rel, 'Round-1 receipt (read-only, sidecar-checked)')   # ValueError on any mismatch
        docs[key] = json.loads(data.decode('utf-8'))
        docs[f'{key}_sha256'] = side[0]
        rows += [{'path': side_rel, 'role': 'Round-1 sidecar', 'sha256': sha256_bytes(side_data),
                  'bytes': len(side_data), 'sha256_matches_sidecar': None},
                 {'path': rel, 'role': 'Round-1 receipt', 'sha256': sha256_bytes(data), 'bytes': len(data),
                  'sha256_matches_sidecar': sha256_bytes(data) == side[0]}]
    return docs, rows


def _deep_diff(a: Any, b: Any, path: str = '') -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f'{path}/{k}')
            else:
                out += _deep_diff(a[k], b[k], f'{path}/{k}')
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [path]
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out += _deep_diff(x, y, f'{path}[{i}]')
        return out
    return [] if (type(a) is type(b) and a == b) else [path]


WILCOXON_IMPL_KEYS = ('primary_p_method', 'wilcoxon_statistic', 'wilcoxon_substituted', 'wilcoxon_substitution_reason')


def family_verdict(fam: Mapping[str, Any]) -> str:
    if fam['n_holm_rejections']:
        return 'HOLM_REJECTION'
    return 'INCONCLUSIVE' if fam['underpowered_for_holm'] else 'NULL_NOT_REJECTED'


def r1_reproduction(summary: Mapping[str, Any], ledger: Mapping[str, Any], r1s: Mapping[str, Any],
                    r1l: Mapping[str, Any]) -> dict[str, Any]:
    """Exact (bit-level float equality after the JSON round trip) comparison of the R2 recomputation with the
    preserved R1 receipts. The only allowed differences are the Wilcoxon implementation fields of features that R1
    preemptively substituted; every such difference is listed and the numerical p must still be identical."""
    s2, l2 = json.loads(dumps(summary)), json.loads(dumps(ledger))
    fams = {}
    n_delta_sets = n_delta_diff = n_p = n_p_diff = n_holm = n_holm_diff = n_sf_diff = 0
    for k in FAMILIES:
        f1, f2 = r1s['tem']['families'][k], s2['tem']['families'][k]
        feats = {}
        for f in PRIMARY:
            a, b = f1['primary_features'][f], f2['primary_features'][f]
            same = {'deltas': a['deltas'] == b['deltas'], 'primary_p': a['primary_p'] == b['primary_p'],
                    'holm_p': a['holm_p'] == b['holm_p'], 'signflip_p': a['signflip_p'] == b['signflip_p'],
                    'signflip_holm_p': a['signflip_holm_p'] == b['signflip_holm_p']}
            n_delta_sets += 1
            n_p += 1
            n_holm += 1
            n_delta_diff += not same['deltas']
            n_p_diff += not same['primary_p']
            n_holm_diff += not same['holm_p']
            n_sf_diff += not (same['signflip_p'] and same['signflip_holm_p'])
            feats[f] = {'identical': same, 'r1_primary_p': a['primary_p'], 'r2_primary_p': b['primary_p'],
                        'r1_holm_p': a['holm_p'], 'r2_holm_p': b['holm_p'],
                        'r1_method': a['primary_p_method'], 'r2_method': b['primary_p_method'],
                        'r1_substituted': a['wilcoxon_substituted'], 'r2_substituted': b['wilcoxon_substituted'],
                        'r1_substitution_reason': a['wilcoxon_substitution_reason'],
                        'r2_wilcoxon_statistic': b['wilcoxon_statistic']}
        fams[k] = {'r1_verdict': family_verdict(f1), 'r2_verdict': family_verdict(f2),
                   'verdict_identical': family_verdict(f1) == family_verdict(f2),
                   'r1_n_holm_rejections': f1['n_holm_rejections'], 'r2_n_holm_rejections': f2['n_holm_rejections'],
                   'n_frames_eligible_identical': f1['n_frames_eligible'] == f2['n_frames_eligible'],
                   'features': feats}
    diffs = _deep_diff(r1s, s2)
    allowed = [p for p in diffs if p.startswith('/tem/families/') and p.rsplit('/', 1)[-1] in WILCOXON_IMPL_KEYS]
    other = [p for p in diffs if p not in allowed]
    other = [p for p in other if p not in ('/schema',)]
    led_diff = _deep_diff(r1l, l2)
    site_same = (r1s['tem']['site_counts_by_frame'] == s2['tem']['site_counts_by_frame']
                 and r1s['tem']['site_counts_total'] == s2['tem']['site_counts_total'])
    sbf_same = r1s['sbfsem_0031'] == s2['sbfsem_0031']
    r1_subs = sorted(f'{k}:{f}' for k in FAMILIES for f in PRIMARY
                     if r1s['tem']['families'][k]['primary_features'][f]['wilcoxon_substituted'])
    r2_subs = sorted(f'{k}:{f}' for k in FAMILIES for f in PRIMARY
                     if s2['tem']['families'][k]['primary_features'][f]['wilcoxon_substituted'])
    out = {'r1_commit': R1_COMMIT, 'r1_summary_sha256': None, 'r1_ledger_sha256': None,
           'comparison': 'exact equality of JSON-round-tripped values (no tolerance)',
           'n_primary_delta_sets': n_delta_sets, 'n_primary_delta_sets_differing': n_delta_diff,
           'n_primary_p_values': n_p, 'n_primary_p_values_differing': n_p_diff,
           'n_holm_p_values': n_holm, 'n_holm_p_values_differing': n_holm_diff,
           'n_signflip_or_signflip_holm_differing': n_sf_diff,
           'site_counts_identical': site_same, 'sbfsem_block_identical': sbf_same,
           'verdicts_identical': all(v['verdict_identical'] for v in fams.values()),
           'families': fams,
           'r1_substituted_features': r1_subs, 'r2_substituted_features': r2_subs,
           'n_r2_substitutions': len(r2_subs),
           'summary_paths_differing_wilcoxon_implementation_only': allowed,
           'summary_paths_differing_other': other,
           'ledger_paths_differing': led_diff,
           'r1_implementation_deviation': (
               f'historical Round 1 ({R1_COMMIT}) preemptively skipped scipy.stats.wilcoxon whenever a delta set held '
               'a zero or a tied |delta| and substituted the exact sign-flip p, although the freeze substitutes only '
               'if SciPy refuses the exact computation; SciPy was never attempted for '
               + (', '.join(r1_subs) or 'no feature') + '. Round 2 calls SciPy first on every feature; the R1 receipts '
               'are preserved byte-for-byte and are not rewritten.')}
    if n_delta_diff or n_p_diff or n_holm_diff or n_sf_diff or not site_same or not sbf_same or other or led_diff \
            or not out['verdicts_identical']:
        raise SystemExit(f'HARD STOP: Round 2 does not reproduce Round 1 numerically ({other[:5]} {led_diff[:5]})')
    return out


def execution_provenance(run_id: str) -> dict[str, Any]:
    script = (REPO / SCRIPT_REL).read_bytes()
    import scipy                                                  # noqa: PLC0415 - version string only
    return {'canonical_command': CANONICAL_COMMAND_R2,
            'external_input_argument_convention': ('--ssd-runs-root is the read-only run folder whose name equals the '
                                                   f'frozen ssd_run_id {run_id}; only relative sub-paths are recorded'),
            'host_paths_recorded': False,
            'r1_commit': R1_COMMIT, 'r1_review_file': R1_REVIEW_FILE,
            'script_path': SCRIPT_REL, 'script_sha256': sha256_bytes(script),
            'script_revision_note': (f'Round-2 working-tree runner on top of {R1_COMMIT}; script_sha256 identifies the '
                                     'exact runner bytes that produced these receipts'),
            'python': '.'.join(str(v) for v in sys.version_info[:3]), 'numpy': np.__version__,
            'scipy': scipy.__version__, 'seed': SEED, 'gpu_h': 0.0}


def remediation_block(summary: Mapping[str, Any]) -> dict[str, Any]:
    first = ALPHA / len(PRIMARY)
    return {'review': R1_REVIEW_FILE, 'review_verdict': 'REQUEST_CHANGES (2 MUST_FIX, 3 SHOULD_FIX, 1 MINOR)',
            'must_fix_1_custody_wording': ('NOTES now states 63 frozen-SHA-256-pinned inputs plus 2 unpinned '
                                           'freeze / sidecar files self-checked by verify_freeze()'),
            'must_fix_2_wilcoxon': 'SciPy exact Wilcoxon is called first on every primary feature (zeros included)',
            'should_fix_a_provenance': 'execution_provenance block (redacted canonical command, runner SHA-256)',
            'should_fix_b_symlinks': ('Ledger.read refuses any symlink component or out-of-root resolution before '
                                      'any byte is opened'),
            'should_fix_c_ledger_scope': SSD_WRITES_SCOPE,
            'minor_power_note': {'first_holm_threshold': first,
                                 'two_sided_floor_by_n': {str(n): 2.0 / 2 ** n for n in (4, 5, 6, 7, 8)},
                                 'smallest_n_clearing_first_threshold': next(n for n in range(1, 30)
                                                                             if 2.0 / 2 ** n <= first),
                                 'note': ('even at n = 6 or 7 the exact two-sided floor 2/2^n cannot clear the first '
                                          'six-feature Holm threshold 0.05/6; the frozen n < 6 underpower flag is '
                                          'unchanged and the observed n = 4 INCONCLUSIVE reading is unaffected')}}


def build_summary(fr, upstream, frames, fam, xs, sblock, picks_tem, picks_sbf, ledger) -> dict[str, Any]:
    sb = fr['sbfsem_inputs']
    site_counts = {f['frame_id']: {k: {'n_sites_all': v['n_sites_all'], 'n_measurable': v['n_measurable']}
                                   for k, v in f['strata'].items()} for f in frames}
    totals = {k: {'n_sites_all': sum(site_counts[f][k]['n_sites_all'] for f in site_counts),
                  'n_measurable': sum(site_counts[f][k]['n_measurable'] for f in site_counts)} for k in STRATA}
    return {
        'schema': SCHEMA, 'decision_id': DECISION, 'parent_decision': fr['parent_decision'], 'date_jst': DATE_JST,
        'protocol_freeze': {'path': f'{OUT_DIR_REL}/{FREEZE_NAME}', 'sha256': FREEZE_SHA256},
        'protocol_freeze_dec41g_sha256': FREEZE_SHA256,
        'evidence_split': fr['evidence_split'], 'claim_scope': fr['claim_scope'],
        'compute': {'gpu_h': 0.0, 'device': 'cpu', 'training_runs': 0, 'inference_runs': 0,
                    'torch_imported': False},
        'custody': {k: ledger[k] for k in ('n_files_opened', 'n_repo_files', 'n_ssd_files',
                                           'n_reserved_frames_read', 'n_fold_locked_read', 'os80_iib_05_read',
                                           'ssd_writes', 'n_refused', 'frames_read')},
        'upstream_verification': upstream,
        'design': {'tolerance_nm': TOL_NM, 'max_sites': MAX_SITES, 'analyzed_masks': list(ANALYZED_MASKS),
                   'strata': {k: {'source_mask': v[0], 'rules': [f'd({m}) {"<=" if o == "le" else ">"} {TOL_NM} nm'
                                                                 for m, o in v[1]]} for k, v in STRATA.items()},
                   'uncertainty_strata': list(UNCERTAINTY_STRATA),
                   'site_eligibility': {'measurable_site_classes': list(MEASURABLE),
                                        'excluded_site_classes': list(EXCLUDED)},
                   'primary_features': list(PRIMARY), 'exploratory_secondary_quarantined': list(EXPLORATORY),
                   'engine_input_convention': fr['decomposition_and_morphometry']['engine_input_convention'],
                   'qa_ensemble_std_note': ('|sigmoid(EM-DINO ens3) - sigmoid(DINOv2-base ens3)| read by the runner '
                                            'at the site pixel (the engine receives ensemble_std = None per the '
                                            'frozen engine_input_convention, so the analysed geometry is unchanged)'),
                   'trilaminar_frac_note': 'computed over the measurable-class stratum sites',
                   'statistics': {'unit': 'frame', 'min_sites_per_arm': MIN_SITES,
                                  'underpowered_for_holm_if_n_lt': UNDERPOWERED_N, 'alpha': ALPHA,
                                  'bootstrap': {'B': BOOT_B, 'seed': SEED,
                                                'note': 'fresh default_rng(2026) per family x feature'},
                                  'holm_m': len(PRIMARY),
                                  'holm_missing_p': 'a feature without a test enters the step-down as p = 1.0'}},
        'tem': {'n_frames': len(frames), 'frames': frames, 'site_counts_by_frame': site_counts,
                'site_counts_total': totals,
                'families': fam, 'cross_source_sensitivity': xs,
                'gallery_selection': {'seed': SEED, 'counts': gallery_counts(picks_tem, GALLERY_N['tem']),
                                      'picks': [{k: p[k] for k in ('stratum', 'rank', 'frame_id', 'r_px', 'c_px')}
                                                for p in picks_tem]}},
        'sbfsem_0031': {'descriptive_only': True, 'frame_id': sb['frame_id'], 'val_half_cols': sb['val_half_cols'],
                        'px_nm': sb['px_nm'], 'z_pitch_nm': 'UNRESOLVED {50, 70}', 'block': sblock,
                        'gallery_selection': {'seed': SEED, 'counts': gallery_counts(picks_sbf,
                                                                                     GALLERY_N['sbfsem']),
                                              'picks': [{k: p[k] for k in ('stratum', 'rank', 'frame_id', 'r_px',
                                                                           'c_px')} for p in picks_sbf]}},
        'disclosures': {
            'single_specimen': 'single specimen Os80_IIb, dev only; never held-out, never a generalization claim',
            'firewall': '0/8 reserved, 0/3 fold-locked and 0 Os80_IIb_05 files read',
            'apparent_width_ceiling': 'DEC-39: apparent 2D width only, never physical thickness truth',
            'h1_2b': 'H1-2b = UNRESOLVED (0/8 reserved frames read)',
            'sbfsem_z_pitch': 'SBF-SEM Z-pitch is an unresolved dual {50, 70} nm',
            'dec41f_gpu_parity': 'DEC-41f F1 GPU parity < 1e-4: FAIL (historical Round-1 status FAIL_NUMERIC_ONLY)',
            'curvature_guard': 'curvature is set to NaN for a (frame, mask) whose mean site spacing exceeds 50 nm',
            'ensemble_std_routing': ('the dispatch brief asked to pass the inter-backbone spread as ensemble_std to '
                                     'analyze_frame; the frozen engine_input_convention fixes ensemble_std = None, '
                                     'so the runner follows the freeze and reads the spread at each site pixel')}}


def notes_md(summary: Mapping[str, Any], ledger: Mapping[str, Any]) -> str:
    """Deterministic Round-1 NOTES.md rendered only from the two JSON receipts (historical renderer, unchanged)."""
    return _notes(summary, ledger, r2=False)


def notes_md_r2(summary_r2: Mapping[str, Any], ledger_r2: Mapping[str, Any]) -> str:
    """Deterministic Round-2 NOTES.md rendered only from the two *_r2 JSON receipts."""
    return _notes(summary_r2, ledger_r2, r2=True)


def _r2_section(summary: Mapping[str, Any], ledger: Mapping[str, Any]) -> list[str]:
    rp, ep, rm = summary['r1_reproduction'], summary['execution_provenance'], summary['remediation_r2']
    mp = rm['minor_power_note']
    L = ['## Round 2 remediation (DEC-41g.1, additive)', '',
         f'Blind review `{ep["r1_review_file"]}`: {rm["review_verdict"]}. Round 2 recomputes everything from the same '
         f'65 inputs and writes only `{SUMMARY_R2_NAME}`, `{LEDGER_R2_NAME}` and this NOTES.md (with sidecars). The '
         f'Round-1 receipts of `{rp["r1_commit"]}` are preserved byte-for-byte and verified against their sidecars '
         f'before any write: `{SUMMARY_NAME}` SHA-256 `{rp["r1_summary_sha256"]}`, `{LEDGER_NAME}` SHA-256 '
         f'`{rp["r1_ledger_sha256"]}`.', '',
         f'- MUST_FIX 1 (custody wording): {ledger["n_files_opened"]} files opened: '
         f'{ledger["n_pinned_inputs_matched"]} frozen-SHA-256-pinned inputs ({ledger["n_pinned_repo_inputs_matched"]} '
         f'repo, {ledger["n_pinned_ssd_inputs_matched"]} external read-only) plus '
         f'{ledger["n_unpinned_freeze_self_checked"]} unpinned freeze/sidecar files self-checked by verify_freeze(). '
         'Round 1 wrongly said every one of the 65 matched a frozen SHA-256.',
         f'- MUST_FIX 2 (Wilcoxon): Round 2 called SciPy exact Wilcoxon (`zero_method=\'wilcox\'`, '
         f'`method=\'exact\'`) directly on all {len(PRIMARY)} primary features of both families '
         f'({rp["n_r2_substitutions"]} substitutions / refusals).']
    for k, fam in rp['families'].items():
        x = fam['features']['split_paired_frac']
        L.append(f'  Family {k} `split_paired_frac`: W = {x["r2_wilcoxon_statistic"]}, p = {x["r2_primary_p"]:.4f} '
                 f'(Round 1 sign-flip substitute p = {x["r1_primary_p"]:.4f}, identical).')
    L += [f'  Disclosed deviation: {rp["r1_implementation_deviation"]}',
          f'- R1 reproduction ({rp["comparison"]}): {rp["n_primary_delta_sets_differing"]}/{rp["n_primary_delta_sets"]} '
          f'primary delta sets, {rp["n_primary_p_values_differing"]}/{rp["n_primary_p_values"]} primary p-values and '
          f'{rp["n_holm_p_values_differing"]}/{rp["n_holm_p_values"]} Holm-adjusted p-values differ; site counts '
          f'identical: {rp["site_counts_identical"]}; SBF-SEM block identical: {rp["sbfsem_block_identical"]}; '
          'verdicts: ' + ', '.join(f'Family {k} {v["r1_verdict"]} -> {v["r2_verdict"]}'
                                    for k, v in rp['families'].items()) + '. Summary fields that differ are '
          f'Wilcoxon implementation fields only ({len(rp["summary_paths_differing_wilcoxon_implementation_only"])} '
          'paths); the ledger file list is identical.',
          f'- SHOULD_FIX a (provenance): `{ep["canonical_command"]}` (runner `{ep["script_path"]}` SHA-256 '
          f'`{ep["script_sha256"]}`, on top of `{ep["r1_commit"]}`; Python {ep["python"]}, NumPy {ep["numpy"]}, SciPy '
          f'{ep["scipy"]}). {ep["external_input_argument_convention"]}.',
          f'- SHOULD_FIX b (firewall): {rm["should_fix_b_symlinks"]}.',
          f'- SHOULD_FIX c (ledger scope): ssd_writes = {ledger["ssd_writes"]} is {ledger["ssd_writes_scope"]}.',
          f'- MINOR (power): {mp["note"]} (floors: n = 6 -> {mp["two_sided_floor_by_n"]["6"]:.4g}, n = 7 -> '
          f'{mp["two_sided_floor_by_n"]["7"]:.4g}, n = 8 -> {mp["two_sided_floor_by_n"]["8"]:.4g}; first threshold '
          f'{mp["first_holm_threshold"]:.5f}; smallest n that can clear it: {mp["smallest_n_clearing_first_threshold"]}).',
          '']
    return L


def _notes(summary: Mapping[str, Any], ledger: Mapping[str, Any], r2: bool) -> str:
    def num(v, nd=3):
        return 'NA' if v is None else (f'{v:.{nd}g}' if isinstance(v, float) else str(v))

    def pv(v):
        return 'NA' if v is None else f'{v:.4f}'

    tem = summary['tem']
    L = [f'# {summary["decision_id"]}: human-AI 3-way discrepancy atlas (Challenge 1.11)', '',
         f'Every number here is **dev only, single specimen Os80_IIb** ({summary["claim_scope"]}). '
         'The SBF-SEM Z-pitch is an unresolved dual `{50, 70}` nm, every width is an apparent 2D width under the '
         'DEC-39 ceiling, and `H1-2b = UNRESOLVED (0/8 reserved)`. DEC-41f F1 GPU parity (< 1e-4): **FAIL** '
         '(historical status `FAIL_NUMERIC_ONLY`). Compute: 0.0 GPU-h (CPU only, cached out-of-fold logits).', '',
         f'Protocol freeze: `{summary["protocol_freeze"]["path"]}` (SHA-256 `{summary["protocol_freeze"]["sha256"]}`).',
         '']
    if r2:
        L += _r2_section(summary, ledger)
    L += ['## Custody', '']
    if r2:
        L += [f'- files opened: {ledger["n_files_opened"]} ({ledger["n_repo_files"]} repo, {ledger["n_ssd_files"]} '
              f'external read-only from run `{ledger["ssd_run_id"]}`): {ledger["n_pinned_inputs_matched"]} '
              f'frozen-SHA-256-pinned inputs ({ledger["n_pinned_repo_inputs_matched"]} repo, '
              f'{ledger["n_pinned_ssd_inputs_matched"]} external read-only), every one matching its frozen SHA-256, '
              f'plus {ledger["n_unpinned_freeze_self_checked"]} unpinned freeze/sidecar files self-checked by '
              'verify_freeze() (' + ', '.join(f'`{p.rsplit("/", 1)[-1]}`'
                                             for p in ledger['unpinned_freeze_self_checked']) + ')',
              f'- Round-1 receipts additionally opened read-only for the reproduction check: '
              f'{ledger["r1_receipt_check"]["n_files_opened"]} (all match their sidecars: '
              f'{ledger["r1_receipt_check"]["all_match_sidecars"]}; Round-1 files written: '
              f'{ledger["r1_receipt_check"]["r1_files_written"]})',
              f'- symlinked or out-of-root paths refused: {ledger["n_symlink_refused"]}']
    else:
        L += [f'- files opened: {ledger["n_files_opened"]} ({ledger["n_repo_files"]} repo, {ledger["n_ssd_files"]} '
              f'external read-only from run `{ledger["ssd_run_id"]}`), every one matching its frozen SHA-256']
    L += [f'- reserved frames read: {ledger["n_reserved_frames_read"]}/8; fold-locked read: '
          f'{ledger["n_fold_locked_read"]}/3; Os80_IIb_05 read: {ledger["os80_iib_05_read"]}; SSD writes: '
          f'{ledger["ssd_writes"]}' + (f' ({ledger["ssd_writes_scope"]})' if r2 else ''), '',
         '## Site counts (TEM, 8 frames, all sites / measurable-class sites)', '',
         '| stratum | all sites | measurable |', '|---|---:|---:|']
    for k, v in tem['site_counts_total'].items():
        L.append(f'| {k} | {v["n_sites_all"]} | {v["n_measurable"]} |')
    L += ['', 'SingleAI_only_* strata are uncertainty strata: descriptive only, never pooled into consensus, never in '
              'a Holm family.', '']
    for key, fam in tem['families'].items():
        L += [f'## Family {key}: {fam["test_arm"]} minus {fam["reference_arm"]}', '',
              f'- n_frames_eligible = {fam["n_frames_eligible"]} (>= {fam["min_sites_per_arm"]} measurable sites in '
              f'each arm); excluded: {", ".join(fam["frames_excluded_lt_min_sites"]) or "none"}',
              f'- underpowered_for_holm = {fam["underpowered_for_holm"]}',
              f'- Holm rejections at 0.05: {fam["n_holm_rejections"]}/6 (sign-flip Holm: '
              f'{fam["n_signflip_holm_rejections"]}/6)', '',
              '| feature | n | median Delta | mean Delta | 95% CI (median) | k/n | p (primary) | method | Holm p | '
              'sign-flip p | sign-flip Holm p |',
              '|---|---:|---:|---:|---|---|---:|---|---:|---:|---:|']
        for f in PRIMARY:
            x = fam['primary_features'][f]
            ci = x['bootstrap_median_ci95']
            cis = 'NA' if ci is None else f'[{num(ci[0])}, {num(ci[1])}]'
            meth = 'Wilcoxon exact' if not x['wilcoxon_substituted'] else 'sign-flip (substituted)'
            if r2 and not x['wilcoxon_substituted']:
                meth = f'SciPy Wilcoxon exact (W = {num(x["wilcoxon_statistic"])})'
            L.append(f'| {f} | {x["n_frames"]} | {num(x["median_delta"])} | {num(x["mean_delta"])} | {cis} | '
                     f'{x["same_sign_k_of_n"]} | {pv(x["primary_p"])} | {meth} | {pv(x["holm_p"])} | '
                     f'{pv(x["signflip_p"])} | {pv(x["signflip_holm_p"])} |')
        L += ['', 'Exploratory secondary (quarantined, never in Holm, uncorrected):', '']
        for f, x in fam['exploratory_secondary']['features'].items():
            L.append(f'- {f}: n = {x["n_frames"]}, median Delta = {num(x["median_delta"])}, k/n = '
                     f'{x["same_sign_k_of_n"]}, uncorrected sign-flip p = {pv(x["uncorrected_signflip_p_exploratory"])}')
        L += ['', 'Sensitivity (descriptive, median Delta and k/n):', '']
        for f in PRIMARY:
            sen = fam['primary_features'][f]['sensitivity']
            parts = [f'{t}: {num(v["median_delta"])} ({v["same_sign_k_of_n"]})' for t, v in sen['tier_split'].items()]
            parts += [f'{t}: {num(v["median_delta"])} ({v["same_sign_k_of_n"]})'
                      for t, v in sen['leave_one_fold_out'].items()]
            parts.append(f'drop_F1_and_F3: {num(sen["drop_overlap_group"]["drop_F1_and_F3"]["median_delta"])} '
                         f'({sen["drop_overlap_group"]["drop_F1_and_F3"]["same_sign_k_of_n"]})')
            L.append(f'- {f}: ' + '; '.join(parts))
        if fam['n_holm_rejections'] == 0:
            n = fam['n_frames_eligible']
            floor = f'{2.0 / 2 ** n:.4g}' if n else 'NA'
            L += ['', f'**Null result (R-5):** no primary feature of Family {key} passes Holm at 0.05'
                      + (f' (underpowered for Holm: with n = {n} frames the exact two-sided floor is {floor}, so no '
                         'feature could pass; this is INCONCLUSIVE, not evidence of equivalence).'
                         if fam['underpowered_for_holm'] else '.')]
            if key == 'A' and fam['underpowered_for_holm']:
                L.append('The frozen positive reading of a Family A null (consensus unpainted AI detections match '
                         'the human-labelled BM distribution) is therefore NOT supported by this run; the per-frame '
                         'deltas above are descriptive only.')
            elif key == 'A':
                L.append('Stated positively: on this single specimen the consensus AI detections that the human did '
                         'not paint are not shown to differ from the human-labelled BM on the 6 primary features, '
                         'which supports (without proving) that they match the human-labelled BM distribution '
                         'rather than being systematic artefacts.')
        subs = [f for f in PRIMARY if fam['primary_features'][f]['wilcoxon_substituted']]
        if r2:
            L.append('')
            L.append(f'SciPy exact Wilcoxon was called directly on all {len(PRIMARY)} primary features of Family {key}; '
                     + ('substituted after a SciPy refusal / warning: ' + ', '.join(
                         f'{f} ({fam["primary_features"][f]["wilcoxon_substitution_reason"]})' for f in subs)
                        if subs else '0 substitutions or refusals.'))
        elif subs:
            L.append('')
            L.append('Wilcoxon exact refused (zero or tied deltas); exact sign-flip p substituted for: '
                     + ', '.join(f'{f} ({fam["primary_features"][f]["wilcoxon_substitution_reason"]})' for f in subs))
        L.append('')
    xs = tem['cross_source_sensitivity']
    L += ['## Cross-source sensitivity (outside Holm)', '', xs['label'], '']
    for f, x in xs['features'].items():
        L.append(f'- {f}: n = {x["n_frames"]}, median Delta = {num(x["median_delta"])}, k/n = {x["same_sign_k_of_n"]}, '
                 f'uncorrected sign-flip p = {pv(x["uncorrected_signflip_p_sensitivity"])}')
    curv = [f'{fr["frame_id"]}:{m}' for fr in tem['frames'] for m, v in fr['masks'].items() if v['curvature_guard_nan']]
    L += ['', f'Curvature spacing guard (> 50 nm mean site spacing, curvature set to NaN): '
              f'{", ".join(curv) if curv else "not triggered on any TEM (frame, mask)"}.', '']
    sbf = summary['sbfsem_0031']
    blk = sbf['block']
    L += ['## SBF-SEM 0031 val half (descriptive only, zero tests)', '',
          f'{sbf["frame_id"]} columns {sbf["val_half_cols"]} at {sbf["px_nm"]} nm/px; Z-pitch {sbf["z_pitch_nm"]}.', '',
          '| stratum | all sites | measurable | tau_densa median [IQR] nm | lamina_rara median | flank_asym median nm | '
          'curvature median rad/um | split_paired_frac | trilaminar_vs_compact_frac |',
          '|---|---:|---:|---|---:|---:|---:|---:|---:|']
    for k, v in blk['strata'].items():
        d, p = v['distribution'], v['primary']
        L.append(f'| {k} | {v["n_sites_all"]} | {v["n_measurable"]} | {num(d["tau_densa_nm"]["median"])} '
                 f'[{num(d["tau_densa_nm"]["iqr"])}] | {num(p["lamina_rara_contrast"])} | '
                 f'{num(p["flank_asymmetry_nm"])} | {num(p["curvature_rad_per_um"])} | {num(p["split_paired_frac"])} | '
                 f'{num(p["trilaminar_vs_compact_frac"])} |')
    scurv = [m for m, v in blk['masks'].items() if v['curvature_guard_nan']]
    L += ['', f'SBF-SEM curvature spacing guard: {", ".join(scurv) if scurv else "not triggered"}.', '',
          '## Visual gallery (seed 2026, stratified random, zero manual picking)', '']
    for mod, g in (('TEM', tem['gallery_selection']), ('SBF-SEM 0031', sbf['gallery_selection'])):
        L.append(f'- {mod}: ' + '; '.join(f'{s}: {c["n_drawn"]}/{c["n_requested"]}' for s, c in g['counts'].items()))
    L += ['- figures are git-ignored under `runs/1_11_rd/dec41g_discrepancy/figures/` (IHDR/IDAT/IEND only)', '',
          '## Disclosures', '']
    for k, v in summary['disclosures'].items():
        L.append(f'- {k}: {v}')
    L.append('')
    return '\n'.join(L)


def write_receipts(out_dir: Path, summary: Mapping[str, Any], ledger: Mapping[str, Any]) -> dict[str, str]:
    texts = {SUMMARY_NAME: dumps(summary), LEDGER_NAME: dumps(ledger),
             NOTES_NAME: notes_md(json.loads(dumps(summary)), json.loads(dumps(ledger)))}
    for name, txt in texts.items():
        for m in HOST_MARKERS:
            if m in txt:
                raise SystemExit(f'HARD STOP: host path marker {m!r} in {name}')
    out_dir.mkdir(parents=True, exist_ok=True)
    shas = {}
    for name, txt in texts.items():
        data = txt.encode('utf-8')
        (out_dir / name).write_bytes(data)
        (out_dir / SIDECARS[name]).write_text(sidecar_line(name, data), encoding='ascii')
        shas[name] = sha256_bytes(data)
    return shas


def write_receipts_r2(out_dir: Path, summary_r2: Mapping[str, Any], ledger_r2: Mapping[str, Any]) -> dict[str, str]:
    """Additive Round-2 writer: only ``summary_dec41g_r2``, ``read_ledger_dec41g_r2`` and ``NOTES`` (+ sidecars).
    The Round-1 summary / ledger and their sidecars are never opened for writing."""
    texts = {SUMMARY_R2_NAME: dumps(summary_r2), LEDGER_R2_NAME: dumps(ledger_r2),
             NOTES_NAME: notes_md_r2(json.loads(dumps(summary_r2)), json.loads(dumps(ledger_r2)))}
    targets = set(texts) | set(SIDECARS_R2.values())
    if targets & set(R1_IMMUTABLE) or FREEZE_NAME in targets or FREEZE_SIDECAR in targets:
        raise SystemExit('HARD STOP (B-2): Round 2 would overwrite an immutable Round-1 / freeze file')
    for name, txt in texts.items():
        for m in HOST_MARKERS:
            if m in txt:
                raise SystemExit(f'HARD STOP: host path marker {m!r} in {name}')
    out_dir.mkdir(parents=True, exist_ok=True)
    shas = {}
    for name, txt in texts.items():
        data = txt.encode('utf-8')
        (out_dir / name).write_bytes(data)
        (out_dir / SIDECARS_R2[name]).write_text(sidecar_line(name, data), encoding='ascii')
        shas[name] = sha256_bytes(data)
    return shas


def scan_outputs(paths: Sequence[Path]) -> int:
    """``public_export`` path + content scan of the written receipts (skipped when the module is absent)."""
    if pe is None:
        return 0
    out = {'findings': [], 'warnings': []}
    for p in paths:
        try:
            rel = p.resolve().relative_to(REPO).as_posix()
        except ValueError:
            rel = p.name
        pe._scan_path(rel, out)
        pe._scan_content(rel, p.read_bytes(), out)
    return len(out['findings'])


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description='DEC-41g human-AI 3-way discrepancy atlas (CPU only, 0.0 GPU-h, '
                                             'zero torch import).')
    ap.add_argument('--ssd-runs-root', default=None,
                    help='read-only run folder of the frozen external ssd_run_id (holds emdino_lora_a1_cnull/ and '
                         'phase_d_sbfsem/); required')
    ap.add_argument('--out-dir', default=OUT_DIR_REL,
                    help='receipt folder (default: the DEC-41g bench/results folder; relative to the repo or absolute)')
    ap.add_argument('--fig-dir', default=FIG_DIR_REL, help='git-ignored figure folder (relative to the repo)')
    ap.add_argument('--no-figures', action='store_true', help='skip writing the gallery PNGs and manifest')
    ap.add_argument('--r2', action='store_true',
                    help='additive Round-2 remediation: verify the preserved Round-1 receipts against their sidecars, '
                         'recompute, and write only summary_dec41g_r2 / read_ledger_dec41g_r2 / NOTES (+ sidecars); '
                         'never rewrites the Round-1 summary or ledger')
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.ssd_runs_root is None:
        raise SystemExit('--ssd-runs-root is required (read-only folder of the frozen external OOF run)')
    ssd = Path(args.ssd_runs_root)
    if not ssd.is_dir():
        raise SystemExit('--ssd-runs-root is not a folder')
    out_dir = Path(args.out_dir)
    out_dir = out_dir if out_dir.is_absolute() else REPO / out_dir
    fig = None if args.no_figures else (REPO / args.fig_dir)
    for p in (out_dir, fig):
        if p is not None and (p.resolve() == ssd.resolve() or ssd.resolve() in p.resolve().parents):
            raise SystemExit('HARD STOP: an output folder lies inside the read-only SSD run folder')
    if not args.r2 and any((out_dir / n).exists() for n in R1_IMMUTABLE):
        raise SystemExit('HARD STOP (B-2): Round-1 receipts already exist in the output folder and are immutable; '
                         'use --r2 for the additive Round-2 receipts')
    res = run(ssd, out_dir, fig, r2=args.r2)
    names = (SUMMARY_R2_NAME, LEDGER_R2_NAME, NOTES_NAME) if args.r2 else (SUMMARY_NAME, LEDGER_NAME, NOTES_NAME)
    n = scan_outputs([out_dir / n for n in names])
    if n:
        raise SystemExit(f'HARD STOP: public_export scan found {n} findings in the receipts')
    s = res['summary']
    for k, f in s['tem']['families'].items():
        print(f'[DEC-41g] Family {k}: n_frames_eligible={f["n_frames_eligible"]} '
              f'underpowered={f["underpowered_for_holm"]} holm_rejections={f["n_holm_rejections"]}')
    if args.r2:
        rp = s['r1_reproduction']
        print(f'[DEC-41g R2] substitutions={rp["n_r2_substitutions"]} delta/p/holm differing='
              f'{rp["n_primary_delta_sets_differing"]}/{rp["n_primary_p_values_differing"]}/'
              f'{rp["n_holm_p_values_differing"]} verdicts_identical={rp["verdicts_identical"]}')
    print(f'[DEC-41g] receipts written to {out_dir.name}/ (public_export findings: {n})')
    return 0


if __name__ == '__main__':
    sys.exit(main())
