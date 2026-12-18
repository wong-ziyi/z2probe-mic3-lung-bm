#!/usr/bin/env python3
# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""DEC-41f Stage F3 for Challenge 1.11: Audit-#19-remediated biomedical pattern discovery (B1-B5), CPU only.

Pre-registration: ``bench/results/2026-12-17-1-11-dec41f-emdino-v2/protocol_freeze.json`` (commit ``5562dd4``,
block ``stage_f3_audit19_remediated_patterns``). Upstream: Stage F1 (``2a974b4``, ``f1_custody_parity.json``) and
Stage F2 (``94259f7``, ``summary_f1_f2_atlas.json`` + ``atlas_frames_emdino.csv``). Every number is **dev only** on a
single specimen (``Os80_IIb``): 34 legal TEM frames (28 high-magnification ``<= 7.35 nm/px`` + 6 low-magnification
``> 10 nm/px``) and the 7-slice SBF-SEM stack ``0025..0031`` (7.0 nm/px, Z-pitch ``{50, 70}`` nm UNRESOLVED).

Inputs are the git-ignored F2 per-frame caches (``runs/1_11_rd/emdino_v2/f2_frames``), the frozen DINOv2-base E2 r2
per-frame outputs (``runs/1_11_rd/dec41e_e2/r2/frames``), frozen receipts under ``bench/results`` and, for the
zoomed candidate-opening crops only, the 7 legal SBF-SEM grey PNGs under ``data/challenges_2026/1.11``. No reserved
(``03, 04, 09, 25, 27, 30, 34, 36``), fold-locked (``19, 20, 37``) or ``Os80_IIb_05`` file is ever opened: every read
goes through ``Ledger.read``, which refuses such a path before any byte is read and records every opened file
(relative repo path + SHA-256) in ``read_ledger.json``.

Imports: standard library, NumPy, SciPy, ``mic_agent.bm_1_11.sbfsem_3d`` (NumPy / SciPy alignment helpers) and
``mic_agent.public_export`` (``check_png`` / ``_scan_*`` audits). No ``torch``, ``omniem``, ``PIL``, ``matplotlib``,
``sklearn``, ``transformers`` or ``monai``. PNG crops are written with ``zlib`` + ``struct`` (IHDR / IDAT / IEND only).

Usage (deterministic, fixed seed, 0.0 GPU-h)::

    ~/.venvs/mic_hackathon_3/bin/python scripts/bm_1_11_biomedical_patterns.py --r2

DEC-41f.1 (Round-1 blind dual-family review remediation): the 6 Round-1 receipts (``protocol_freeze``,
``f1_custody_parity``, ``summary_f1_f2_atlas``, ``atlas_frames_emdino``, ``summary_f3_patterns``, ``read_ledger``,
each + ``.sha256``) are frozen and verified before and after the run; this runner now writes only the additive
``summary_f3_patterns_r2.json``, ``read_ledger_r2.json``, ``f1_parity_addendum_r2.json`` (+ ``.sha256``) and
``NOTES.md`` + ``NOTES.sha256`` (``NOTES.md == notes_md_r2(summary_r2, addendum_r2)`` byte for byte). It recomputes
B2-B5 with the Round-1 seed, refuses to continue unless every Round-1 value is reproduced, then restores the frozen
cyclic axial test as the primary verdict, relabels the 5,040-ordering test as exploratory, adds a post hoc
slice-cluster bootstrap, enforces the F2 cache digests of ``summary_f1_f2_atlas.json`` (and the Round-1 ledger pins
of the E2 comparator files) before use, and recomputes the crop PNG bytes in memory without rewriting any figure.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import platform
import re
import struct
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy import stats as sps
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[1]
if str(REPO / 'src') not in sys.path:
    sys.path.insert(0, str(REPO / 'src'))

# ================================================================================================ constants ==
SCHEMA = 'dec41f_f3_patterns/v1'
LEDGER_SCHEMA = 'dec41f_f3_read_ledger/v1'
DECISION = 'DEC-41f'
STAGE = 'F3'
DATE_JST = '2026-12-17'
SEED = 2026
OUT_DIR_REL = 'bench/results/2026-12-17-1-11-dec41f-emdino-v2'
FIG_DIR_REL = 'runs/1_11_rd/emdino_v2/figures'
SUMMARY_NAME = 'summary_f3_patterns.json'
LEDGER_NAME = 'read_ledger.json'
NOTES_NAME = 'NOTES.md'

FREEZE_COMMIT = '5562dd4588ceb18beae2af8294136b7ce8c371af'
F1_COMMIT = '2a974b47a2ba027e36b4d7fa533a0406a68949e9'
F2_COMMIT = '94259f7e314cba8b099d2a9ab6039c4ec1dd8136'
PINNED = {                                                   # frozen DEC-41f receipts (never rewritten by F3)
    'protocol_freeze.json': '3ef97d3fa81737be6637660a64983cbaba27a9db0e0130493dd8e5a6a0a01e25',
    'f1_custody_parity.json': 'b9c239d48d14aedef825baa37e792623e61836a3740736112fd65b257855d827',
    'summary_f1_f2_atlas.json': '465f19e37ee2d020dd4426249599546ba73f4b69682d5469d41a282c49555a1d',
    'atlas_frames_emdino.csv': '5dc3aece067c230585b4e679f35d141ec4cdd5019644e44a8bb07926a9c53dcd',
}
SIDECARS = {'protocol_freeze.sha256': 'protocol_freeze.json', 'f1_custody_parity.sha256': 'f1_custody_parity.json',
            'summary_f1_f2_atlas.sha256': 'summary_f1_f2_atlas.json',
            'atlas_frames_emdino.sha256': 'atlas_frames_emdino.csv'}

RESERVED = tuple(f'Os80_IIb_{i:02d}' for i in (3, 4, 9, 25, 27, 30, 34, 36))
FOLD_LOCKED = tuple(f'Os80_IIb_{i:02d}' for i in (19, 20, 37))
DET05 = 'Os80_IIb_05'
SBF_FRAMES = tuple(f'03_Image_sequence_sorted_Hackathon{i:04d}' for i in range(25, 32))
SBF_REF = SBF_FRAMES[-1]
SBF_PX_NM = 7.0
Z_PITCHES_NM = (50.0, 70.0)
HIGHMAG_MAX_PX = 7.35
LOWMAG_MIN_PX = 10.0
TIER_LABELS = ('2.55', '3.38', '4.19', '5.51')

E2_FRAMES_REL = 'runs/1_11_rd/dec41e_e2/r2/frames'
F2_FRAMES_REL = 'runs/1_11_rd/emdino_v2/f2_frames'
TEM_ARMS = {'emdino': f'{F2_FRAMES_REL}/tem_34', 'dinov2': E2_FRAMES_REL}
TEM_ARM_LABEL = {'emdino': 'EM-DINO LoRA a1_cnull (F2 tem_34)', 'dinov2': 'DINOv2-base C2 LoRA nnPU (E2 r2)'}
SBF_ARMS = {'emdino_nnpu_q015': f'{F2_FRAMES_REL}/sbfsem_nnpu_q015',
            'emdino_sam2_q015': f'{F2_FRAMES_REL}/sbfsem_sam2_q015',
            'emdino_nnpu_q010': f'{F2_FRAMES_REL}/sbfsem_nnpu_q010',
            'dinov2_vfm_nnpu_l8_q015': E2_FRAMES_REL}
SBF_ARM_ROLE = {'emdino_nnpu_q015': 'EM-DINO Part B nnPU ens3 q_full@0.015 (locked primary)',
                'emdino_sam2_q015': 'EM-DINO + SAM 2.1 chained q015 (single propagated mask; no ensemble SD)',
                'emdino_nnpu_q010': 'EM-DINO Part B nnPU ens3 q_full@0.010 (secondary)',
                'dinov2_vfm_nnpu_l8_q015': 'DINOv2-base VFM_nnPU_L8 q015 (E2 r2 comparator)'}
STACK_SUMMARY = {a: f'{SBF_ARMS[a]}/{a.replace("emdino_", "sbfsem_")}_stack_summary.json'
                 for a in ('emdino_nnpu_q015', 'emdino_sam2_q015', 'emdino_nnpu_q010')}
E2_EIGEN_REL = 'bench/results/2026-12-17-1-11-dec41e-atlas-r2/eigenmodes_m5b.json'
E2_ATLAS_REL = 'bench/results/2026-12-17-1-11-dec41e-atlas-r2/atlas_frames.csv'
SPLIT_REL = 'bench/results/2026-12-15-1-11-rd-m0/split_1_11_v1.json'
GREY_REL = 'data/challenges_2026/1.11/preprocessed/images_gray/{fid}.png'
ALIGN_REL = 'data/challenges_2026/1.11/index/sbfsem_alignment.json'
AUDIT_REL = ('runs/1_11_rd/wheel_controller/audits/eval_20261217_1136_gpt63.md',
             'runs/1_11_rd/wheel_controller/audits/eval_20261217_1136_fable52.md')

BM_CLASSES = ('M_dual', 'M_grazing', 'M_single')
NUM_COLS = ('site_index', 'r_px', 'c_px', 'x_nm', 'y_nm', 'branch_id', 'tau_densa_nm', 'flank_asymmetry_nm',
            'curvature_rad_per_um', 'normalized_contrast', 'continuity_run_nm', 'lamina_rara_contrast',
            'paired_band_proximity', 'inter_lamina_sep_nm', 'qa_z_thick', 'qa_coherency', 'qa_ensemble_std',
            'qa_prob_mean', 'qa_pixel_size_nm', 'qa_frame_median', 'qa_frame_mad')
RUN_BREAK_NM = 40.0                     # consecutive sites farther apart than this start a new ordered contour run

# B2
ACF_FEATURES = ('tau_densa_nm', 'normalized_contrast', 'lamina_rara_contrast', 'curvature_rad_per_um',
                'flank_asymmetry_nm', 'is_paired_interstitial', 'qa_ensemble_std')
ACF_PHYSICAL = ACF_FEATURES[:-1]
ACF_MAX_LAG_NM = 600.0
ACF_BIN_NM = 10.0
ACF_MIN_PAIRS_POOLED = 100
ACF_MIN_PAIRS_FRAME = 30
AXIAL_MATCH_NM = 50.0
AXIAL_FEATURES = ACF_FEATURES
MATCHED_COUNT_REPS = 20

# B3
WINDOW_NM = 1000.0
WINDOW_MIN_SITES = 20
WINDOW_MIN_FINITE = 10
MODE_FEATURES = ('log_tau_densa_nm', 'log1p_flank_asymmetry_nm', 'lamina_rara_contrast', 'normalized_contrast',
                 'log1p_curvature_rad_per_um', 'log_continuity_run_nm', 'paired_band_proximity_mean')
MODE_FEATURES_PROFILE = MODE_FEATURES[:4]               # contour-coupling ablation: cross-sectional / intensity only
GEOMETRY_FEATURES = MODE_FEATURES[4:]
NUISANCE = ('qa_ensemble_std', 'qa_pixel_size_nm', 'qa_frame_median', 'qa_frame_mad', 'qa_coherency', 'qa_z_thick')
F7_THRESHOLD = 0.10
NULL_B = 500
TUCKER_RANK_LOCKED = 0.85
BOOT_B = 200
TEM_CV_FOLDS = 5

# B4
TRIAGE_RADIUS_NM = 150.0
TRIAGE_B = 1000
TRIAGE_FEATURES = ('curvature_rad_per_um', 'qa_ensemble_std', 'qa_prob_mean', 'tau_densa_nm', 'normalized_contrast')
CROP_PX = 192
CROP_N = 8
CROP_MIN_SEP_NM = 1400.0
CROP_NEIGHBOUR_NM = 75.0

# B5
MIN_GROUP_SITES = 20
B5_FEATURES = ('tau_densa_nm', 'normalized_contrast', 'lamina_rara_contrast', 'curvature_rad_per_um')
PERM_B = 5000
MDE_FACTOR = float(sps.norm.ppf(0.975) + sps.norm.ppf(0.80))   # 2.8016 (two-sided alpha 0.05, power 0.80)

FORBIDDEN_CLAIMS = tuple(' '.join(p) for p in (('Nyquist', 'law'), ('decorrelates', 'completely'),
                                               ('confirmed', 'pores'), ("Simpson's", 'paradox')))
HOST_MARKERS = tuple('/' + w + '/' for w in ('media', 'mnt', 'tmp')) + ('/' + 'home' + '/u',)
BLOCKED_MODULES = ('torch', 'omniem', 'monai', 'transformers', 'PIL', 'matplotlib', 'sklearn')
PNG_SIGNATURE = b'\x89PNG\r\n\x1a\n'

HONESTY = (
    'dev only, single specimen Os80_IIb (B-8): no held-out, fresh, cross-donor or clinical evidence',
    'SBF-SEM Z-pitch {50, 70} nm is UNRESOLVED; every axial statement is reported for both pitches',
    'all widths are apparent 2D / in-plane widths (DEC-39 apparent-width ceiling), never physical thickness truth',
    'H1-2b = UNRESOLVED (0/8 reserved frames read; the sealed prospective pool is untouched)',
    'F1 GPU parity gate status FAIL_NUMERIC_ONLY (max_abs_diff >= 1e-4 in both modes; Pearson r > 0.9999) is carried '
    'forward from Stage F1 unchanged',
    'segmentation overlap is scored against rough hand-painted brush annotations only',
    'every negative or inconclusive falsifier (F1, F2, F3, F7, F8) is reported as measured',
)


# ================================================================================================ utilities ==
def r6(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v
    if not math.isfinite(f):
        return None
    return float(f'{f:.6g}')


def js(o: Any) -> Any:
    """JSON-safe, rounded (6 significant digits), deterministic."""
    if isinstance(o, dict):
        return {str(k): js(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [js(v) for v in o]
    if isinstance(o, np.ndarray):
        return [js(v) for v in o.tolist()]
    if isinstance(o, (str,)) or o is None:
        return o
    return r6(o)


def dumps(obj: Any) -> bytes:
    return (json.dumps(js(obj), indent=1, sort_keys=True, ensure_ascii=False) + '\n').encode('utf-8')


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def fnum(v: Any) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return float('nan')
    return f if math.isfinite(f) else float('nan')


def holm(ps: Sequence[float | None]) -> list[float | None]:
    idx = [i for i, p in enumerate(ps) if p is not None and math.isfinite(p)]
    out: list[float | None] = [None] * len(ps)
    m = len(idx)
    running = 0.0
    for rank, i in enumerate(sorted(idx, key=lambda j: ps[j])):
        running = max(running, min(1.0, (m - rank) * float(ps[i])))
        out[i] = running
    return out


def rin(v: np.ndarray) -> np.ndarray:
    """Rank-based inverse-normal transform of the finite entries (frame-level shifts and scales removed)."""
    out = np.full(v.shape, np.nan)
    ok = np.isfinite(v)
    n = int(ok.sum())
    if n >= 3 and np.ptp(v[ok]) > 0:
        out[ok] = sps.norm.ppf((sps.rankdata(v[ok]) - 0.5) / n)
    return out


def tier_label(px: float) -> str:
    return f'{px:.2f}'


def find_forbidden(text: str) -> list[str]:
    low = text.lower()
    return [t for t in FORBIDDEN_CLAIMS if t.lower() in low]


def walk_strings(o: Any, path: str = ''):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from walk_strings(v, f'{path}.{k}')
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from walk_strings(v, f'{path}[{i}]')
    elif isinstance(o, str):
        yield path, o


def resolve_key_path(obj: Any, path: str) -> Any:
    cur = obj
    for part in path.split('.'):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            raise KeyError(path)
    return cur


# ================================================================================================ read ledger ==
class Ledger:
    """Every file opened by F3: guarded first (reserved / fold-locked / Os80_IIb_05 refused before any byte), then
    hashed and recorded with its relative repo path."""

    ID_RX = re.compile(r'Os80_IIb_(\d{2})')

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root is not None else REPO
        self.files: dict[str, dict[str, Any]] = {}
        self.refused: list[dict[str, str]] = []
        self.frames: set[str] = set()
        self.pin_prefixes: dict[str, str] = {}          # DEC-41f.1: every read under a prefix must match a digest
        self.pins: dict[str, str] = {}
        self.pin_verified: dict[str, set] = {}

    def pin(self, prefix: str, digests: Mapping[str, str], source: str) -> int:
        """Require every later read under ``prefix`` to equal its digest in ``digests`` (``ValueError`` otherwise:
        unpinned file or SHA-256 mismatch), checked on the read bytes before they are parsed."""
        pre = prefix.rstrip('/') + '/'
        self.pin_prefixes[pre] = source
        self.pin_verified.setdefault(source, set())
        n = 0
        for k, v in digests.items():
            if k.startswith(pre):
                self.pins[k] = v
                n += 1
        return n

    def _check_pin(self, rel: str, sha: str) -> None:
        for pre, src in self.pin_prefixes.items():
            if rel.startswith(pre):
                want = self.pins.get(rel)
                if want is None:
                    raise ValueError(f'unpinned cache file {rel} (no digest in {src})')
                if want != sha:
                    raise ValueError(f'cache SHA-256 mismatch for {rel}: {sha[:12]} != pinned {want[:12]} ({src})')
                self.pin_verified[src].add(rel)

    def guard(self, rel: str) -> None:
        for m in self.ID_RX.finditer(rel):
            fid = m.group(0)
            if fid in RESERVED or fid in FOLD_LOCKED or fid == DET05:
                self.refused.append({'path': rel, 'frame_id': fid})
                raise SystemExit(f'HARD STOP (B-1): refused read of {fid} ({rel})')

    def read(self, rel: str, purpose: str) -> bytes:
        rel = Path(rel).as_posix()
        self.guard(rel)
        data = (self.root / rel).read_bytes()
        sha = sha256_bytes(data)
        self._check_pin(rel, sha)
        row = self.files.get(rel)
        if row is None:
            self.files[rel] = {'path': rel, 'sha256': sha, 'bytes': len(data), 'purpose': purpose, 'n_reads': 1}
        else:
            if row['sha256'] != sha:
                raise SystemExit(f'HARD STOP: {rel} changed between two reads')
            row['n_reads'] += 1
        for m in self.ID_RX.finditer(rel):
            self.frames.add(m.group(0))
        for f in SBF_FRAMES:
            if f in rel:
                self.frames.add(f)
        return data

    def json(self, rel: str, purpose: str) -> Any:
        return json.loads(self.read(rel, purpose).decode('utf-8'))

    def record(self) -> dict[str, Any]:
        rows = [self.files[k] for k in sorted(self.files)]
        n_res = sum(1 for f in self.frames if f in RESERVED)
        n_fold = sum(1 for f in self.frames if f in FOLD_LOCKED)
        return {'n_files': len(rows), 'files': rows, 'frames_read': sorted(self.frames),
                'n_frames_read': len(self.frames), 'n_reserved_frames_read': n_res, 'n_fold_locked_read': n_fold,
                'os80_iib_05_read': DET05 in self.frames, 'refused_requests': list(self.refused)}


# ================================================================================================ verification ==
def verify_upstream(led: Ledger, when: str, pinned_map: Mapping[str, str] | None = None,
                    sidecar_map: Mapping[str, str] | None = None) -> dict[str, Any]:
    out_dir = REPO / OUT_DIR_REL
    pinned_map = PINNED if pinned_map is None else pinned_map
    sidecar_map = SIDECARS if sidecar_map is None else sidecar_map
    pinned = []
    for name, want in pinned_map.items():
        got = sha256_bytes(led.read(f'{OUT_DIR_REL}/{name}', f'frozen DEC-41f receipt ({when} verification)'))
        pinned.append({'file': name, 'expected': want, 'got': got, 'match': got == want})
    side = []
    for sc, name in sidecar_map.items():
        txt = led.read(f'{OUT_DIR_REL}/{sc}', f'frozen sidecar ({when} verification)').decode('utf-8').split()
        ok = len(txt) == 2 and txt[1] == name and txt[0] == sha256_bytes((out_dir / name).read_bytes())
        side.append({'sidecar': sc, 'names': name, 'match': bool(ok)})
    freeze = json.loads((out_dir / 'protocol_freeze.json').read_text(encoding='utf-8'))
    ups = []
    for row in freeze['upstream_sha256']:
        if 'path' in row:
            got = sha256_bytes(led.read(row['path'], f'protocol_freeze upstream ({when} verification)'))
            ups.append({'path': row['path'], 'expected': row['sha256'], 'got': got, 'match': got == row['sha256']})
    rec = {'when': when, 'pinned_receipts': pinned, 'sidecars': side, 'repo_upstream': ups,
           'n_repo_upstream': len(ups), 'all_match': all(p['match'] for p in pinned) and all(s['match'] for s in side)
           and all(u['match'] for u in ups) and len(ups) == 12}
    if not rec['all_match']:
        raise SystemExit(f'HARD STOP (B-2): upstream verification failed ({when})')
    return rec


# ================================================================================================ PNG ==
def png_chunk(kind: bytes, body: bytes) -> bytes:
    return struct.pack('>I', len(body)) + kind + body + struct.pack('>I', zlib.crc32(kind + body) & 0xFFFFFFFF)


def png_encode_rgb(rgb: np.ndarray) -> bytes:
    """8-bit RGB PNG with exactly IHDR, one IDAT, IEND (Sub row filter); no text / ICC / EXIF / DPI chunk."""
    arr = np.ascontiguousarray(np.asarray(rgb, np.uint8))
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f'expected HxWx3, got {arr.shape}')
    h, w = arr.shape[:2]
    raw = arr.reshape(h, w * 3)
    rows = np.empty((h, 1 + w * 3), np.uint8)
    rows[:, 0] = 1
    rows[:, 1:4] = raw[:, :3]
    rows[:, 4:] = raw[:, 3:] - raw[:, :-3]
    ihdr = struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)
    return (PNG_SIGNATURE + png_chunk(b'IHDR', ihdr) + png_chunk(b'IDAT', zlib.compress(rows.tobytes(), 9))
            + png_chunk(b'IEND', b''))


def png_chunk_types(data: bytes) -> list[str]:
    pos, kinds = 8, []
    while pos + 12 <= len(data):
        size, kind = struct.unpack('>I', data[pos:pos + 4])[0], data[pos + 4:pos + 8]
        kinds.append(kind.decode('ascii', 'replace'))
        if kind == b'IEND':
            break
        pos += 12 + size
    return kinds


def png_decode_grey(data: bytes) -> np.ndarray:
    """Decode an 8-bit grey (or grey-convertible RGB) non-interlaced PNG with zlib + NumPy. Rows with the None / Sub /
    Up filters are reconstructed vectorised; Average / Paeth rows fall back to an exact per-row loop."""
    if data[:8] != PNG_SIGNATURE:
        raise ValueError('not a PNG')
    pos, head, idat = 8, None, []
    while pos + 12 <= len(data):
        size, kind = struct.unpack('>I', data[pos:pos + 4])[0], data[pos + 4:pos + 8]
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
    w, h, depth, colour, _c, _f, interlace = head
    channels = {0: 1, 2: 3, 4: 2, 6: 4}.get(colour)
    if channels is None or interlace or depth != 8:
        raise ValueError(f'unsupported PNG (colour {colour}, depth {depth}, interlace {interlace})')
    bpp = channels
    stride = w * bpp
    raw = zlib.decompress(b''.join(idat))
    if len(raw) != h * (stride + 1):
        raise ValueError('PNG pixel data does not match the header')
    rows = np.frombuffer(raw, np.uint8).reshape(h, stride + 1)
    out = np.zeros((h, stride), np.uint8)
    prev = np.zeros(stride, np.uint8)
    for i in range(h):
        f, line = int(rows[i, 0]), rows[i, 1:]
        if f == 0:
            cur = line.copy()
        elif f == 1:
            cur = np.cumsum(line.reshape(w, bpp), axis=0, dtype=np.uint8).reshape(stride)
        elif f == 2:
            cur = line + prev
        elif f in (3, 4):
            cur = np.zeros(stride, np.uint8)
            a_i = b_i = c_i = 0
            pl = prev.astype(np.int32)
            for x in range(stride):
                a_i = int(cur[x - bpp]) if x >= bpp else 0
                b_i = int(pl[x])
                if f == 3:
                    pred = (a_i + b_i) >> 1
                else:
                    c_i = int(pl[x - bpp]) if x >= bpp else 0
                    p = a_i + b_i - c_i
                    pa, pb, pc = abs(p - a_i), abs(p - b_i), abs(p - c_i)
                    pred = a_i if pa <= pb and pa <= pc else (b_i if pb <= pc else c_i)
                cur[x] = (int(line[x]) + pred) & 255
        else:
            raise ValueError('PNG row filter type > 4')
        out[i] = cur
        prev = cur
    arr = out.reshape(h, w, channels)
    if channels == 1:
        return arr[..., 0]
    return arr[..., :3].mean(axis=2).astype(np.uint8) if channels >= 3 else arr[..., 0]


# ================================================================================================ data loading ==
def parse_sites(data: bytes) -> dict[str, Any]:
    rows = list(csv.DictReader(io.StringIO(data.decode('utf-8'))))
    out: dict[str, Any] = {'n': len(rows)}
    for c in NUM_COLS:
        out[c] = np.array([fnum(r.get(c)) for r in rows], np.float64)
    out['qa_site_class'] = np.array([r.get('qa_site_class', '') for r in rows], dtype=object)
    out['ultrastructure_class'] = np.array([r.get('ultrastructure_class', '') for r in rows], dtype=object)
    out['is_paired_interstitial'] = np.array([1.0 if r.get('is_paired_interstitial') == 'True' else 0.0
                                              for r in rows], np.float64)
    return out


def build_frame(fid: str, sites: dict[str, Any], px: float, tier: str, cluster: str, modality: str) -> dict[str, Any]:
    n = sites['n']
    order = np.argsort(sites['site_index'], kind='stable')
    for k, v in list(sites.items()):
        if isinstance(v, np.ndarray) and v.shape[:1] == (n,):
            sites[k] = v[order]
    x, y, br = sites['x_nm'], sites['y_nm'], sites['branch_id']
    step = np.hypot(np.diff(x), np.diff(y)) if n > 1 else np.zeros(0)
    brk = (br[1:] != br[:-1]) | ~(step <= RUN_BREAK_NM)
    run = np.concatenate([[0], np.cumsum(brk)]).astype(np.int64)
    inc = np.where(brk, 0.0, step)
    s = np.concatenate([[0.0], np.cumsum(inc)])
    starts = np.flatnonzero(np.concatenate([[True], brk]))
    ends = np.concatenate([starts[1:], [n]])
    bm = np.isin(sites['qa_site_class'], BM_CLASSES)
    fr = {'fid': fid, 'modality': modality, 'px': float(px), 'tier': tier, 'cluster': cluster, 'n': n,
          'sites': sites, 'run': run, 's': s, 'run_starts': starts, 'run_ends': ends, 'bm': bm,
          'step_median_nm': float(np.median(step[~brk])) if (~brk).any() else float('nan')}
    raw = {}
    for k in ACF_FEATURES:
        v = sites[k].copy()
        v[~bm] = np.nan
        raw[k] = v
    fr['raw'] = raw
    fr['rin'] = {k: rin(raw[k]) for k in ACF_FEATURES}
    return fr


def load_atlas(led: Ledger, rel: str) -> dict[str, dict[str, str]]:
    rows = list(csv.DictReader(io.StringIO(led.read(rel, 'frozen atlas frame table').decode('utf-8'))))
    return {r['frame_id']: r for r in rows}


def overlap_cluster_map(split: Mapping[str, Any], fids: Sequence[str]) -> dict[str, str]:
    out = {f: f for f in fids}
    for members in split['overlap_clusters']['clusters']:
        legal = sorted(m for m in members if m in out)
        for m in legal:
            out[m] = legal[0]
    return out


def load_all(led: Ledger) -> dict[str, Any]:
    split = led.json(SPLIT_REL, 'frozen split (overlap clusters, firewall lists)')
    atlas_em = load_atlas(led, f'{OUT_DIR_REL}/atlas_frames_emdino.csv')
    atlas_e2 = load_atlas(led, E2_ATLAS_REL)
    tem_fids = sorted(f for f, r in atlas_em.items() if r['modality'] == 'tem')
    sbf_fids = [f for f in SBF_FRAMES if f in atlas_em]
    if len(tem_fids) != 34 or len(sbf_fids) != 7 or set(tem_fids) & (set(RESERVED) | set(FOLD_LOCKED) | {DET05}):
        raise SystemExit('HARD STOP: atlas frame set is not the 34 legal TEM + 7 SBF-SEM')
    clusters = overlap_cluster_map(split, tem_fids)
    data: dict[str, Any] = {'split': split, 'atlas': {'emdino': atlas_em, 'dinov2': atlas_e2}, 'tem': {}, 'sbf': {},
                            'tem_fids': tem_fids, 'sbf_fids': sbf_fids, 'clusters': clusters, 'morph': {},
                            'irreg': {}}
    for arm, base in TEM_ARMS.items():
        frames, morph, irreg = {}, {}, {}
        for fid in tem_fids:
            led.guard(f'{base}/{fid}')
            px = float(atlas_em[fid]['pixel_size_nm'])
            s = parse_sites(led.read(f'{base}/{fid}/sites.csv', f'{arm} TEM per-site morphometry'))
            frames[fid] = build_frame(fid, s, px, tier_label(px), clusters[fid], 'tem')
            morph[fid] = led.json(f'{base}/{fid}/morphometry.json', f'{arm} TEM frame morphometry')
            irreg[fid] = led.json(f'{base}/{fid}/irregularities.json', f'{arm} TEM irregularity / gap list')
        data['tem'][arm] = frames
        data['morph'][('tem', arm)] = morph
        data['irreg'][('tem', arm)] = irreg
    for arm, base in SBF_ARMS.items():
        frames, morph = {}, {}
        for fid in sbf_fids:
            s = parse_sites(led.read(f'{base}/{fid}/sites.csv', f'{arm} SBF-SEM per-site morphometry (0031 grid)'))
            frames[fid] = build_frame(fid, s, SBF_PX_NM, '7.00', fid, 'sbfsem')
            morph[fid] = led.json(f'{base}/{fid}/morphometry.json', f'{arm} SBF-SEM slice morphometry')
            led.read(f'{base}/{fid}/irregularities.json', f'{arm} SBF-SEM slice irregularity list (hash only)')
        data['sbf'][arm] = frames
        data['morph'][('sbf', arm)] = morph
    data['stack'] = {a: led.json(p, f'{a} F2 stack summary (3D gap cross-check)') for a, p in STACK_SUMMARY.items()}
    data['e2_eigen'] = led.json(E2_EIGEN_REL, 'frozen DINOv2-base E2 eigenmodes / SBF-SEM 3D gap cross-check')
    data['f2_summary'] = led.json(f'{OUT_DIR_REL}/summary_f1_f2_atlas.json', 'Stage F2 summary (F1/F2 recap)')
    data['f1_receipt'] = led.json(f'{OUT_DIR_REL}/f1_custody_parity.json', 'Stage F1 receipt (recap)')
    data['freeze'] = led.json(f'{OUT_DIR_REL}/protocol_freeze.json', 'pre-registration (stage F3 block)')
    for p in AUDIT_REL:
        led.read(p, 'Audit #19 blocker text (requirements source)')
    return data


def high_mag(data: Mapping[str, Any]) -> list[str]:
    at = data['atlas']['emdino']
    return [f for f in data['tem_fids'] if float(at[f]['pixel_size_nm']) <= HIGHMAG_MAX_PX]


def low_mag(data: Mapping[str, Any]) -> list[str]:
    at = data['atlas']['emdino']
    return [f for f in data['tem_fids'] if float(at[f]['pixel_size_nm']) > LOWMAG_MIN_PX]


# ================================================================================================ B2: ACF ==
def frame_acf(fr: Mapping[str, Any], feats: Sequence[str] = ACF_FEATURES) -> np.ndarray:
    """Symmetric along-contour autocorrelation accumulators per feature and 10 nm lag bin:
    ``[n_pairs, sum(a + b), sum(a^2 + b^2), sum(a * b), sum(lag)]`` over same-run site pairs (rank-normal values)."""
    nb = int(ACF_MAX_LAG_NM // ACF_BIN_NM)
    acc = np.zeros((len(feats), nb, 5))
    Z = np.stack([fr['rin'][k] for k in feats])
    run, s, n = fr['run'], fr['s'], fr['n']
    for k in range(1, n):
        same = run[:-k] == run[k:]
        if not same.any():
            break
        lag = s[k:] - s[:-k]
        if lag[same].min() >= ACF_MAX_LAG_NM:
            break
        idx = np.flatnonzero(same & (lag < ACF_MAX_LAG_NM))
        if not idx.size:
            continue
        b = (lag[idx] // ACF_BIN_NM).astype(np.int64)
        L = lag[idx]
        A, B = Z[:, idx], Z[:, idx + k]
        ok = np.isfinite(A) & np.isfinite(B)
        for fi in range(len(feats)):
            o = ok[fi]
            if not o.any():
                continue
            bb, a, c = b[o], A[fi, o], B[fi, o]
            acc[fi, :, 0] += np.bincount(bb, minlength=nb)
            acc[fi, :, 1] += np.bincount(bb, weights=a + c, minlength=nb)
            acc[fi, :, 2] += np.bincount(bb, weights=a * a + c * c, minlength=nb)
            acc[fi, :, 3] += np.bincount(bb, weights=a * c, minlength=nb)
            acc[fi, :, 4] += np.bincount(bb, weights=L[o], minlength=nb)
    return acc


def acf_curve(acc: np.ndarray, min_pairs: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = acc[:, 0]
    with np.errstate(invalid='ignore', divide='ignore'):
        m = acc[:, 1] / (2 * n)
        var = acc[:, 2] / (2 * n) - m * m
        cov = acc[:, 3] / n - m * m
        r = cov / var
        lag = acc[:, 4] / n
    ok = (n >= min_pairs) & np.isfinite(r)
    return lag[ok], r[ok], n[ok]


def xi_from_curve(lag: np.ndarray, r: np.ndarray, thr: float) -> tuple[float | None, str]:
    """First lag at which r(lag) falls below ``thr`` (linear interpolation from r(0) = 1); ``None`` + reason when
    the curve never drops below ``thr`` within the maximum lag (right-censored) or has no valid bin."""
    if not lag.size:
        return None, 'no_valid_lag_bin'
    pl, pr = 0.0, 1.0
    for L, v in zip(lag, r):
        if v < thr:
            t = (pr - thr) / (pr - v) if pr != v else 0.0
            return pl + t * (L - pl), 'measured'
        pl, pr = L, v
    return None, f'censored_flat_not_below_threshold_within_{int(ACF_MAX_LAG_NM)}nm'


def acf_row(acc: np.ndarray, min_pairs: int, step_nm: float, label: dict[str, Any]) -> dict[str, Any]:
    lag, r, n = acf_curve(acc, min_pairs)
    x50, s50 = xi_from_curve(lag, r, 0.5)
    xe, se = xi_from_curve(lag, r, 1.0 / math.e)
    floor = 2.0 * step_nm
    row = dict(label)
    row.update({'xi_50_nm': x50, 'xi_50_status': s50, 'xi_1/e_nm': xe, 'xi_1/e_status': se,
                'r_first_bin': float(r[0]) if r.size else None, 'first_bin_lag_nm': float(lag[0]) if lag.size else None,
                'n_pairs_total': int(acc[:, 0].sum()), 'n_valid_bins': int(lag.size),
                'site_step_median_nm': step_nm, 'estimator_floor_nm': floor,
                'xi_50_at_or_below_floor': bool(x50 is not None and x50 <= floor),
                'r_at_lag_nm': {str(int(L // 50 * 50)): float(v) for L, v in zip(lag, r) if int(L) % 50 < 10}})
    return row


def b2_acf(data: Mapping[str, Any]) -> dict[str, Any]:
    hm = high_mag(data)
    rows, per_frame = [], {}
    feats = ACF_FEATURES
    for arm in TEM_ARMS:
        frames = data['tem'][arm]
        accs = {f: frame_acf(frames[f]) for f in hm}
        per_frame[arm] = {}
        for f in hm:
            per_frame[arm][f] = {}
            for fi, k in enumerate(feats):
                lag, r, _ = acf_curve(accs[f][fi], ACF_MIN_PAIRS_FRAME)
                per_frame[arm][f][k] = {'xi_50_nm': xi_from_curve(lag, r, 0.5)[0],
                                        'xi_1/e_nm': xi_from_curve(lag, r, 1 / math.e)[0]}
        groups = {t: [f for f in hm if frames[f]['tier'] == t] for t in TIER_LABELS}
        groups['all_high_mag_28'] = list(hm)
        for g, fl in groups.items():
            step = float(np.median([frames[f]['step_median_nm'] for f in fl]))
            for fi, k in enumerate(feats):
                acc = sum(accs[f][fi] for f in fl)
                rows.append(acf_row(acc, ACF_MIN_PAIRS_POOLED, step,
                                    {'modality': 'tem', 'backbone_arm': arm, 'tier_nm_per_px': g, 'n_frames': len(fl),
                                     'feature': k, 'role': 'nuisance_check' if k == 'qa_ensemble_std' else 'physical'}))
    for arm in SBF_ARMS:
        frames = data['sbf'][arm]
        accs = {f: frame_acf(frames[f]) for f in data['sbf_fids']}
        step = float(np.median([frames[f]['step_median_nm'] for f in data['sbf_fids']]))
        for fi, k in enumerate(feats):
            acc = sum(accs[f][fi] for f in data['sbf_fids'])
            row = acf_row(acc, ACF_MIN_PAIRS_POOLED, step,
                          {'modality': 'sbfsem', 'backbone_arm': arm, 'tier_nm_per_px': '7.00', 'n_frames': 7,
                           'feature': k, 'role': 'nuisance_check' if k == 'qa_ensemble_std' else 'physical'})
            if acc[:, 0].sum() == 0:
                row['xi_50_status'] = row['xi_1/e_status'] = 'not_available_single_model_no_ensemble_sd'
            for zp in Z_PITCHES_NM:
                row[f'xi_50_over_z_pitch_{int(zp)}nm'] = (row['xi_50_nm'] / zp) if row['xi_50_nm'] else None
            rows.append(row)
    # ---- F1 pixel-tier invariance (per-frame xi_50, censored at the max lag) + F8 cross-backbone replication
    f1 = {}
    for arm in TEM_ARMS:
        frames = data['tem'][arm]
        tests, pk = {}, []
        for k in feats:
            vals, pxs, tiers, n_cens = [], [], [], 0
            for f in hm:
                v = per_frame[arm][f][k]['xi_50_nm']
                if v is None:
                    n_cens += 1
                    v = ACF_MAX_LAG_NM
                vals.append(v)
                pxs.append(frames[f]['px'])
                tiers.append(frames[f]['tier'])
            vals = np.asarray(vals)
            grp = [vals[np.asarray(tiers) == t] for t in TIER_LABELS]
            try:
                kw = sps.kruskal(*[g for g in grp if g.size]) if np.ptp(vals) > 0 else None
            except ValueError:
                kw = None
            sp = sps.spearmanr(pxs, vals) if np.ptp(vals) > 0 else None
            p_kw = float(kw.pvalue) if kw is not None else None
            p_sp = float(sp.pvalue) if sp is not None else None
            tier_x = {r['tier_nm_per_px']: r['xi_50_nm'] for r in rows if r['backbone_arm'] == arm
                      and r['feature'] == k and r['tier_nm_per_px'] in TIER_LABELS}
            fin = [v for t, v in tier_x.items() if v is not None and t != '2.55']
            spread = (max(fin) / min(fin)) if len(fin) >= 2 and min(fin) > 0 else None
            tests[k] = {'n_frames': len(vals), 'n_frames_censored': n_cens,
                        'per_tier_n': {t: int(g.size) for t, g in zip(TIER_LABELS, grp)},
                        'per_tier_median_frame_xi_50_nm': {t: (float(np.median(g)) if g.size else None)
                                                           for t, g in zip(TIER_LABELS, grp)},
                        'pooled_tier_xi_50_nm': tier_x,
                        'pooled_tier_spread_ratio_3.38_4.19_5.51': spread,
                        'kruskal_wallis_H': float(kw.statistic) if kw is not None else None, 'kruskal_wallis_p': p_kw,
                        'spearman_rho_vs_pixel_size': float(sp.statistic) if sp is not None else None,
                        'spearman_p': p_sp}
            pk.append(min([p for p in (p_kw, p_sp) if p is not None], default=None))
        adj = holm(pk)
        for k, a in zip(feats, adj):
            t = tests[k]
            t['holm_p_min_of_two_tests'] = a
            t['F1_status'] = ('FALSIFIED (xi_50 depends on pixel tier)' if a is not None and a < 0.05 else
                              'NOT_FALSIFIED (no detectable tier dependence; low power, n = 1 / 10 / 5 / 12 frames)')
        f1[arm] = tests
    phys = [k for k in feats if k != 'qa_ensemble_std']
    f1_emdino_fals = [k for k in phys if f1['emdino'][k]['F1_status'].startswith('FALSIFIED')]
    f8 = {}
    for k in feats:
        a = [per_frame['emdino'][f][k]['xi_50_nm'] for f in hm]
        b = [per_frame['dinov2'][f][k]['xi_50_nm'] for f in hm]
        pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
        pe = next(r for r in rows if r['backbone_arm'] == 'emdino' and r['feature'] == k
                  and r['tier_nm_per_px'] == 'all_high_mag_28')
        pd = next(r for r in rows if r['backbone_arm'] == 'dinov2' and r['feature'] == k
                  and r['tier_nm_per_px'] == 'all_high_mag_28')
        ratio = (pe['xi_50_nm'] / pd['xi_50_nm']) if pe['xi_50_nm'] and pd['xi_50_nm'] else None
        sp = sps.spearmanr([p[0] for p in pairs], [p[1] for p in pairs]) if len(pairs) >= 5 else None
        same_f1 = f1['emdino'][k]['F1_status'].split()[0] == f1['dinov2'][k]['F1_status'].split()[0]
        ok = ratio is not None and 0.67 <= ratio <= 1.5 and same_f1
        f8[k] = {'pooled_high_mag_xi_50_emdino_nm': pe['xi_50_nm'], 'pooled_high_mag_xi_50_dinov2_nm': pd['xi_50_nm'],
                 'ratio_emdino_over_dinov2': ratio, 'n_frames_both_measured': len(pairs),
                 'per_frame_spearman_rho': float(sp.statistic) if sp is not None else None,
                 'per_frame_spearman_p': float(sp.pvalue) if sp is not None else None,
                 'F1_status_agrees': same_f1,
                 'F8_status': 'REPLICATED' if ok else 'NOT_REPLICATED'}
    return {'rows': rows, 'n_rows': len(rows), 'per_frame_xi': per_frame,
            'method': {'estimator': 'symmetric pooled Pearson autocorrelation of per-frame rank-inverse-normal values '
                                    'over same-run site pairs, 10 nm lag bins up to 600 nm (BM site classes M_dual / '
                                    'M_grazing / M_single only); xi = first lag where r(lag) < threshold, linear '
                                    'interpolation from r(0) = 1',
                       'thresholds': {'xi_50': 0.5, 'xi_1/e': round(1 / math.e, 6)},
                       'max_lag_nm': ACF_MAX_LAG_NM, 'bin_nm': ACF_BIN_NM, 'min_pairs_pooled_bin': ACF_MIN_PAIRS_POOLED,
                       'min_pairs_frame_bin': ACF_MIN_PAIRS_FRAME, 'run_break_nm': RUN_BREAK_NM,
                       'censoring': 'xi = null with a censored_flat_* status when r never drops below the threshold '
                                    'within 600 nm; no row is ever dropped',
                       'estimator_floor': 'rows with xi_50 <= 2 x median site step are flagged (near the '
                                          'discrete-site estimator floor)',
                       'per_frame_f1_censoring': 'censored per-frame xi_50 enter the rank tests at 600 nm (ties)',
                       'f1_multiplicity': 'min(Kruskal-Wallis p, Spearman p) per feature, then Holm over the 7 rows '
                                          '(including the qa_ensemble_std nuisance row); taking the smaller of two '
                                          'tests is liberal toward falsification, never toward invariance'},
            'F1_pixel_tier_invariance': {'tests': f1, 'features_falsified_emdino': f1_emdino_fals,
                                         'verdict_emdino': ('FALSIFIED for ' + ', '.join(f1_emdino_fals))
                                         if f1_emdino_fals else 'NOT_FALSIFIED (low power; descriptive spread '
                                                                'reported per feature)'},
            'F8_cross_backbone_acf': {'criterion': 'pooled high-mag xi_50 ratio EM-DINO / DINOv2-base within '
                                                   '[0.67, 1.5] and the same F1 status (defined in F3, descriptive; '
                                                   'not part of protocol_freeze)', 'features': f8,
                                      'n_replicated': sum(v['F8_status'] == 'REPLICATED' for v in f8.values()),
                                      'n_features': len(f8)}}


# ================================================================================================ B2: axial ==
def mutual_nn(xy_a: np.ndarray, xy_b: np.ndarray, tol: float) -> np.ndarray:
    if not len(xy_a) or not len(xy_b):
        return np.zeros((0, 2), int)
    da, ia = cKDTree(xy_b).query(xy_a, distance_upper_bound=tol)
    db, ib = cKDTree(xy_a).query(xy_b, distance_upper_bound=tol)
    ka = np.flatnonzero(np.isfinite(da))
    mutual = ka[ib[ia[ka]] == ka]
    return np.stack([mutual, ia[mutual]], axis=1) if mutual.size else np.zeros((0, 2), int)


PERMS7 = np.array(list(itertools.permutations(range(7))), np.int64)        # all 7! = 5040 slice orderings
PAIRS7 = np.array([(i, j) for i in range(7) for j in range(i + 1, 7)], np.int64)  # 21 slice pairs


def lag_stats(r: np.ndarray, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For orderings ``pos`` (P, 7) and pair values ``r`` (21,): T = mean(r | |dz| = 1) - mean(r | |dz| >= 2) and the
    OLS slope of r on |dz|."""
    dz = np.abs(pos[:, PAIRS7[:, 0]] - pos[:, PAIRS7[:, 1]]).astype(float)
    ok = np.isfinite(r)
    rr = np.where(ok, r, 0.0)
    adj = (dz == 1) & ok
    far = (dz >= 2) & ok
    with np.errstate(invalid='ignore', divide='ignore'):
        T = (adj * rr).sum(1) / adj.sum(1) - (far * rr).sum(1) / far.sum(1)
        w = np.broadcast_to(ok, dz.shape).astype(float)
        mx = (dz * w).sum(1) / w.sum(1)
        my = (rr * w).sum(1) / w.sum(1)
        slope = ((dz - mx[:, None]) * (rr - my[:, None]) * w).sum(1) / (((dz - mx[:, None]) ** 2) * w).sum(1)
    return T, slope


def exact_slice_tests(r: np.ndarray) -> dict[str, Any]:
    ident = np.arange(7)[None, :]
    T0, S0 = lag_stats(r, ident)
    T, S = lag_stats(r, PERMS7)
    cyc = np.array([[(i + k) % 7 for i in range(7)] for k in range(7)] +
                   [[(6 - i + k) % 7 for i in range(7)] for k in range(7)], np.int64)
    Tc, _ = lag_stats(r, cyc)
    t0, s0 = float(T0[0]), float(S0[0])
    jack = []
    for drop in range(7):
        rr = r.copy()
        rr[(PAIRS7[:, 0] == drop) | (PAIRS7[:, 1] == drop)] = np.nan
        jack.append(float(lag_stats(rr, ident)[0][0]))
    jack = np.asarray(jack)
    se = math.sqrt(6 / 7 * float(((jack - jack.mean()) ** 2).sum()))
    return {'T_adj_minus_far': t0, 'slope_r_per_dz': s0,
            'p_exact_5040_one_sided_T_ge': float(np.mean(T >= t0 - 1e-12)),
            'p_exact_5040_two_sided_abs_T': float(np.mean(np.abs(T) >= abs(t0) - 1e-12)),
            'p_exact_5040_slope_le': float(np.mean(S <= s0 + 1e-12)),
            'p_cyclic_14_one_sided_T_ge': float(np.mean(Tc >= t0 - 1e-12)),
            'p_cyclic_14_two_sided_abs_T': float(np.mean(np.abs(Tc) >= abs(t0) - 1e-12)),
            'n_cyclic_orderings': int(len(cyc)), 'cyclic_min_attainable_p': 2 / len(cyc),
            'n_orderings': int(len(PERMS7)), 'min_attainable_p': 2 / 5040,
            'jackknife_leave_one_slice_out_T': jack.tolist(), 'jackknife_se': se,
            'jackknife_95ci': [t0 - 1.96 * se, t0 + 1.96 * se]}


def b2_axial(data: Mapping[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    out = {}
    fids = data['sbf_fids']
    for arm in SBF_ARMS:
        fr = [data['sbf'][arm][f] for f in fids]
        bmxy = []
        for f in fr:
            idx = np.flatnonzero(f['bm'])
            bmxy.append((idx, np.stack([f['sites']['x_nm'][idx], f['sites']['y_nm'][idx]], 1)))
        matches = {}
        pair_rows = []
        for i, j in PAIRS7:
            ia, xa = bmxy[i]
            ib, xb = bmxy[j]
            m = mutual_nn(xa, xb, AXIAL_MATCH_NM)
            matches[(i, j)] = (ia[m[:, 0]], ib[m[:, 1]])
            pair_rows.append({'z_a': int(i), 'z_b': int(j), 'abs_dz': int(j - i), 'n_a': int(len(ia)),
                              'n_b': int(len(ib)), 'n_matched': int(len(m)),
                              'matched_fraction': len(m) / max(1, min(len(ia), len(ib)))})
        feats = {}
        for k in AXIAL_FEATURES:
            r = np.full(21, np.nan)
            n_used = np.zeros(21, int)
            kap = np.full(21, np.nan)
            pairs_vals = []
            for pi, (i, j) in enumerate(PAIRS7):
                sa, sb = matches[(i, j)]
                a, b = fr[i]['rin'][k][sa], fr[j]['rin'][k][sb]
                ok = np.isfinite(a) & np.isfinite(b)
                pairs_vals.append((a[ok], b[ok]))
                n_used[pi] = int(ok.sum())
                if ok.sum() >= 10 and np.ptp(a[ok]) > 0 and np.ptp(b[ok]) > 0:
                    r[pi] = float(np.corrcoef(a[ok], b[ok])[0, 1])
                if k == 'is_paired_interstitial':
                    ra, rb = fr[i]['raw'][k][sa], fr[j]['raw'][k][sb]
                    o2 = np.isfinite(ra) & np.isfinite(rb)
                    if o2.sum() >= 10:
                        po = float(np.mean(ra[o2] == rb[o2]))
                        pa, pb = float(ra[o2].mean()), float(rb[o2].mean())
                        pe = pa * pb + (1 - pa) * (1 - pb)
                        kap[pi] = (po - pe) / (1 - pe) if pe < 1 else np.nan
            if not np.isfinite(r).sum():
                feats[k] = {'available': False, 'reason': 'no finite values (single-model arm has no ensemble SD)'}
                continue
            tests = exact_slice_tests(r)
            # matched-count control: every pair downsampled to the smallest matched count, 20 seeded repeats
            nmin = int(min(n_used[np.isfinite(r)]))
            rmc = np.zeros(21)
            for _ in range(MATCHED_COUNT_REPS):
                for pi, (a, b) in enumerate(pairs_vals):
                    if not np.isfinite(r[pi]):
                        rmc[pi] = np.nan
                        continue
                    sel = rng.choice(len(a), nmin, replace=False)
                    rmc[pi] += np.corrcoef(a[sel], b[sel])[0, 1] / MATCHED_COUNT_REPS
            mc = exact_slice_tests(rmc)
            dz = PAIRS7[:, 1] - PAIRS7[:, 0]
            by_lag = {}
            for lab, sel in (('1', dz == 1), ('2', dz == 2), ('3+', dz >= 3)):
                by_lag[lab] = {'n_slice_pairs': int(sel.sum()), 'mean_r': float(np.nanmean(r[sel])),
                               'mean_matched_fraction': float(np.mean([pair_rows[q]['matched_fraction']
                                                                       for q in np.flatnonzero(sel)])),
                               'n_matched_sites_total': int(n_used[sel].sum())}
            rec = {'available': True, 'r_by_pair': r.tolist(), 'n_used_by_pair': n_used.tolist(), 'by_abs_dz': by_lag,
                   'r_adj': float(np.nanmean(r[dz == 1])), 'r_far': float(np.nanmean(r[dz >= 2])),
                   'exact_tests': tests,
                   'matched_count_control': {'n_per_pair': nmin, 'repeats': MATCHED_COUNT_REPS,
                                             'r_adj': float(np.nanmean(rmc[dz == 1])),
                                             'r_far': float(np.nanmean(rmc[dz >= 2])), 'exact_tests': mc}}
            if k == 'is_paired_interstitial':
                rec['cohen_kappa_adj'] = float(np.nanmean(kap[dz == 1]))
                rec['cohen_kappa_far'] = float(np.nanmean(kap[dz >= 2]))
            feats[k] = rec
        names = [k for k in AXIAL_FEATURES if feats[k].get('available')]
        adj = holm([feats[k]['exact_tests']['p_exact_5040_one_sided_T_ge'] for k in names])
        for k, a in zip(names, adj):
            feats[k]['holm_p_one_sided'] = a
            feats[k]['verdict'] = ('adjacent-slice excess persistence detected (exact slice-order test)'
                                   if a is not None and a < 0.05 else
                                   'no adjacent-slice excess detected (r_adj ~ r_far; not evidence of zero '
                                   'cross-slice correlation)')
        lr, nc = feats.get('lamina_rara_contrast', {}), feats.get('normalized_contrast', {})
        out[arm] = {'role': SBF_ARM_ROLE[arm], 'pairs': pair_rows,
                    'matched_fraction_by_abs_dz': {
                        lab: float(np.mean([p['matched_fraction'] for p in pair_rows if (p['abs_dz'] == int(lab[0])
                                            if lab != '3+' else p['abs_dz'] >= 3)])) for lab in ('1', '2', '3+')},
                    'features': feats,
                    'lamina_rara_vs_normalized_contrast': {
                        'lamina_rara_T': lr.get('exact_tests', {}).get('T_adj_minus_far'),
                        'lamina_rara_p': lr.get('exact_tests', {}).get('p_exact_5040_one_sided_T_ge'),
                        'normalized_contrast_T': nc.get('exact_tests', {}).get('T_adj_minus_far'),
                        'normalized_contrast_p': nc.get('exact_tests', {}).get('p_exact_5040_one_sided_T_ge')}}
    # xi ordering vs axial ordering (the Audit #19 lamina-rara / core-contrast contradiction), reported, not hidden
    return {'arms': out, 'n_slices': 7, 'n_slice_pairs': 21, 'specimen_disclosure':
            'n = 7 slices of 1 specimen stack (Os80_IIb); the 21 slice pairs share slices and are never treated as '
            'independent; inference permutes slice positions (all 7! = 5,040 orderings; Mantel-type exact test)',
            'z_pitch_nm': list(Z_PITCHES_NM), 'z_pitch_status': 'UNRESOLVED',
            'abs_dz_physical_nm': {str(d): [d * z for z in Z_PITCHES_NM] for d in range(1, 7)},
            'match_rule': f'mutual nearest neighbour within {AXIAL_MATCH_NM:.0f} nm on the aligned 0031 grid '
                          '(BM site classes only); r = Pearson of per-slice rank-normal values over matched sites',
            'forbidden_test_not_used': '21-pair label permutation (pairs share slices; not exchangeable)'}


# ================================================================================================ B3: modes ==
def frame_windows(fr: Mapping[str, Any], stride: float) -> tuple[list[dict[str, Any]], dict[str, int]]:
    st = fr['sites']
    bm, s = fr['bm'], fr['s']
    drops = {'n_candidate_windows': 0, 'too_few_bm_sites': 0}
    for k in MODE_FEATURES:
        drops[f'too_few_finite_{k}'] = 0
    rows = []
    for a0, a1 in zip(fr['run_starts'], fr['run_ends']):
        if a1 - a0 < 2:
            continue
        srun = s[a0:a1]
        if srun[-1] - srun[0] < 0.95 * WINDOW_NM:
            continue
        for w0 in np.arange(srun[0], srun[-1] - 0.95 * WINDOW_NM + 1e-9, stride):
            lo = a0 + int(np.searchsorted(srun, w0, 'left'))
            hi = a0 + int(np.searchsorted(srun, w0 + WINDOW_NM, 'left'))
            drops['n_candidate_windows'] += 1
            idx = np.arange(lo, hi)[bm[lo:hi]]
            if idx.size < WINDOW_MIN_SITES:
                drops['too_few_bm_sites'] += 1
                continue

            def med(v, tf):
                x = v[idx]
                x = x[np.isfinite(x)]
                return (float(np.median(tf(x))), int(x.size)) if x.size else (float('nan'), 0)
            tau, nt = med(st['tau_densa_nm'], lambda x: np.log(np.maximum(x, 1e-3)))
            fl, nf = med(st['flank_asymmetry_nm'], lambda x: np.log1p(np.abs(x)))
            lr, nl = med(st['lamina_rara_contrast'], lambda x: x)
            nc, nn = med(st['normalized_contrast'], lambda x: x)
            cu, ncu = med(st['curvature_rad_per_um'], lambda x: np.log1p(np.abs(x)))
            co, nco = med(st['continuity_run_nm'], lambda x: np.log(np.maximum(x, 1.0)))
            pb = st['paired_band_proximity'][idx]
            pb = pb[np.isfinite(pb)]
            vals = (tau, fl, lr, nc, cu, co, float(pb.mean()) if pb.size else float('nan'))
            counts = (nt, nf, nl, nn, ncu, nco, int(pb.size))
            w = {'frame': fr['fid'], 'cluster': fr['cluster'], 'tier': fr['tier'], 'x': np.array(vals),
                 'n_bm': int(idx.size)}
            ens = st['qa_ensemble_std'][idx]
            coh = st['qa_coherency'][idx]
            zt = st['qa_z_thick'][idx]
            w['nuis'] = np.array([float(np.nanmean(ens)) if np.isfinite(ens).any() else np.nan, fr['px'],
                                  float(np.nanmedian(st['qa_frame_median'])), float(np.nanmedian(st['qa_frame_mad'])),
                                  float(np.nanmean(coh)) if np.isfinite(coh).any() else np.nan,
                                  float(np.nanmedian(zt)) if np.isfinite(zt).any() else np.nan])
            w['bias'] = np.array([float(np.nanmedian(st['tau_densa_nm'][idx])), w['nuis'][4], w['nuis'][0]])
            bad = [k for k, c in zip(MODE_FEATURES, counts) if c < WINDOW_MIN_FINITE]
            for k in bad:
                drops[f'too_few_finite_{k}'] += 1
            w['kept'] = not bad
            rows.append(w)
    return rows, drops


def collect_windows(frames: Mapping[str, Any], fids: Sequence[str], stride: float) -> dict[str, Any]:
    allw, drops = [], {}
    for f in fids:
        w, d = frame_windows(frames[f], stride)
        allw += w
        for k, v in d.items():
            drops[k] = drops.get(k, 0) + v
    kept = [w for w in allw if w['kept']]
    dropped = [w for w in allw if not w['kept']]
    X = np.array([w['x'] for w in kept]) if kept else np.zeros((0, len(MODE_FEATURES)))
    N = np.array([w['nuis'] for w in kept]) if kept else np.zeros((0, len(NUISANCE)))
    bias = {}
    if kept and dropped:
        bk = np.array([w['bias'] for w in kept])
        bd = np.array([w['bias'] for w in dropped])
        for j, name in enumerate(('tau_densa_median_nm', 'qa_coherency_mean', 'qa_ensemble_std_mean')):
            a, b = bk[:, j], bd[:, j]
            a, b = a[np.isfinite(a)], b[np.isfinite(b)]
            if a.size >= 5 and b.size >= 5:
                u = sps.mannwhitneyu(a, b)
                bias[name] = {'kept_median': float(np.median(a)), 'dropped_median': float(np.median(b)),
                              'rank_biserial': float(1 - 2 * u.statistic / (a.size * b.size)),
                              'mannwhitney_p': float(u.pvalue)}
    drops['n_windows_kept'] = len(kept)
    drops['n_windows_dropped_after_bm_filter'] = len(dropped)
    return {'X': X, 'N': N, 'frames': np.array([w['frame'] for w in kept], dtype=object),
            'clusters': np.array([w['cluster'] for w in kept], dtype=object),
            'tiers': np.array([w['tier'] for w in kept], dtype=object), 'drops': drops,
            'window_missing_bias': bias, 'n_bm': np.array([w['n_bm'] for w in kept])}


def site_missing_bias(frames: Mapping[str, Any], fids: Sequence[str]) -> dict[str, Any]:
    """Sites with a non-finite flank_asymmetry_nm vs sites with a finite one (BM classes only)."""
    out = {'n_bm_sites': 0, 'n_flank_nonfinite': 0}
    agg = {k: ([], []) for k in ('tau_densa_nm', 'qa_coherency', 'qa_ensemble_std')}
    signs = {k: [] for k in agg}
    for f in fids:
        fr = frames[f]
        st, bm = fr['sites'], fr['bm']
        miss = bm & ~np.isfinite(st['flank_asymmetry_nm'])
        keep = bm & np.isfinite(st['flank_asymmetry_nm'])
        out['n_bm_sites'] += int(bm.sum())
        out['n_flank_nonfinite'] += int(miss.sum())
        for k in agg:
            a, b = st[k][keep], st[k][miss]
            a, b = a[np.isfinite(a)], b[np.isfinite(b)]
            agg[k][0].append(a)
            agg[k][1].append(b)
            if a.size >= 10 and b.size >= 10:
                signs[k].append(np.sign(np.median(b) - np.median(a)))
    out['flank_nonfinite_fraction'] = out['n_flank_nonfinite'] / max(1, out['n_bm_sites'])
    for k, (a, b) in agg.items():
        a, b = np.concatenate(a), np.concatenate(b)
        if a.size and b.size:
            out[k] = {'kept_median': float(np.median(a)), 'dropped_median': float(np.median(b)),
                      'dropped_minus_kept': float(np.median(b) - np.median(a)),
                      'frames_dropped_higher_fraction': float(np.mean(np.asarray(signs[k]) > 0)) if signs[k] else None,
                      'n_frames_compared': len(signs[k])}
        else:
            out[k] = {'available': False}
    return out


def pca(X: np.ndarray, k: int = 2) -> dict[str, Any]:
    mu, sd = X.mean(0), X.std(0, ddof=1)
    sd = np.where(sd > 0, sd, 1.0)
    Z = (X - mu) / sd
    _, S, Vt = np.linalg.svd(Z, full_matrices=False)
    V = Vt[:k].T.copy()
    for j in range(k):
        if V[np.argmax(np.abs(V[:, j])), j] < 0:
            V[:, j] *= -1
    evr = (S ** 2) / (S ** 2).sum()
    return {'V': V, 'evr': evr[:k], 'scores': Z @ V, 'Z': Z, 'n': len(X)}


def subspace_cosines(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    qa, _ = np.linalg.qr(A)
    qb, _ = np.linalg.qr(B)
    return np.clip(np.linalg.svd(qa.T @ qb, compute_uv=False), 0, 1)


def tucker(a: np.ndarray, b: np.ndarray) -> float:
    return float(abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def congruence(VA: np.ndarray, VB: np.ndarray) -> dict[str, float]:
    c = subspace_cosines(VA, VB)
    return {'cos_theta_1': float(c[0]), 'cos_theta_2': float(c[1]), 'rms_cos': float(math.sqrt(np.mean(c ** 2))),
            'tucker_pc1': tucker(VA[:, 0], VB[:, 0]), 'tucker_pc2': tucker(VA[:, 1], VB[:, 1]),
            'tucker_pc1_vs_pc2_swapped': tucker(VA[:, 0], VB[:, 1]),
            'tucker_pc2_vs_pc1_swapped': tucker(VA[:, 1], VB[:, 0])}


def congruence_null(A: Mapping[str, Any], B: Mapping[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    obs = congruence(A['V'], B['V'])
    keys = ('cos_theta_1', 'cos_theta_2', 'rms_cos', 'tucker_pc1', 'tucker_pc2')
    nulls = {'feature_label_permutation': {k: [] for k in keys}, 'within_column_row_permutation': {k: [] for k in keys}}
    p = A['V'].shape[0]
    for _ in range(NULL_B):
        perm = rng.permutation(p)
        c = congruence(A['V'], B['V'][perm])
        for k in keys:
            nulls['feature_label_permutation'][k].append(c[k])
        Zp = np.column_stack([rng.permutation(B['Z'][:, j]) for j in range(p)])
        c2 = congruence(A['V'], pca(Zp)['V'])
        for k in keys:
            nulls['within_column_row_permutation'][k].append(c2[k])
    res = {'observed': obs, 'B': NULL_B, 'nulls': {}}
    for name, d in nulls.items():
        res['nulls'][name] = {k: {'null_median': float(np.median(v)), 'null_p95': float(np.percentile(v, 95)),
                                  'empirical_p': float((1 + np.sum(np.asarray(v) >= obs[k] - 1e-12)) / (NULL_B + 1))}
                              for k, v in d.items()}
    sub_ok = all(res['nulls'][n][k]['empirical_p'] < 0.05 for n in res['nulls'] for k in ('cos_theta_1', 'cos_theta_2'))
    rank_ok = obs['tucker_pc1'] >= TUCKER_RANK_LOCKED and obs['tucker_pc2'] >= TUCKER_RANK_LOCKED
    res['rank_locked_pc1_pc2_tucker_ge_0.85'] = 'PASS' if rank_ok else 'MISS'
    res['subspace_2d_exceeds_both_nulls'] = bool(sub_ok)
    res['interpretation'] = ('rank-locked PC1/PC2 congruence passes' if rank_ok else
                             'rank-locked PC1-to-PC1 / PC2-to-PC2 criterion MISSED (stays a miss)') + '; ' + (
        'the 2D subspace exceeds both feature-permuted nulls (exploratory 2D subspace only)' if sub_ok else
        'the 2D subspace does not exceed both feature-permuted nulls')
    return res


def grouped_cv_r2(Y: np.ndarray, N: np.ndarray, groups: np.ndarray, folds: Sequence[set]) -> list[float]:
    pred = np.zeros_like(Y)
    for test in folds:
        te = np.isin(groups, list(test))
        tr = ~te
        if not te.any() or tr.sum() < 5:
            continue
        mu = np.nanmean(N[tr], axis=0)
        mu = np.where(np.isfinite(mu), mu, 0.0)
        Ntr = np.where(np.isfinite(N[tr]), N[tr], mu)
        Nte = np.where(np.isfinite(N[te]), N[te], mu)
        sd = Ntr.std(0)
        keep = sd > 1e-12
        Xtr = np.column_stack([np.ones(tr.sum()), (Ntr[:, keep] - Ntr[:, keep].mean(0)) / sd[keep]])
        Xte = np.column_stack([np.ones(te.sum()), (Nte[:, keep] - Ntr[:, keep].mean(0)) / sd[keep]])
        beta, *_ = np.linalg.lstsq(Xtr, Y[tr], rcond=None)
        pred[te] = Xte @ beta
    ss = ((Y - Y.mean(0)) ** 2).sum(0)
    return [float(1 - ((Y[:, j] - pred[:, j]) ** 2).sum() / ss[j]) for j in range(Y.shape[1])]


def f7_block(fit: Mapping[str, Any], N: np.ndarray, groups: np.ndarray, modality: str, nuis_names: Sequence[str]
             ) -> dict[str, Any]:
    ug = sorted(set(groups))
    if modality == 'tem':
        folds = [set(ug[i::TEM_CV_FOLDS]) for i in range(TEM_CV_FOLDS)]
        scheme = f'{TEM_CV_FOLDS}-fold grouped by TEM overlap cluster ({len(ug)} clusters)'
    else:
        folds = [{g} for g in ug]
        scheme = f'leave-one-slice-out ({len(ug)} slices)'
    cols = [NUISANCE.index(n) for n in nuis_names]
    r2 = grouped_cv_r2(fit['scores'], N[:, cols], groups, folds)
    no_z = [n for n in nuis_names if n != 'qa_z_thick']
    r2_noz = grouped_cv_r2(fit['scores'], N[:, [NUISANCE.index(n) for n in no_z]], groups, folds)
    uni = {}
    for n in nuis_names:
        u = grouped_cv_r2(fit['scores'], N[:, [NUISANCE.index(n)]], groups, folds)
        uni[n] = {'cv_r2_pc1': u[0], 'cv_r2_pc2': u[1]}
    return {'cv_scheme': scheme, 'nuisance_set': list(nuis_names), 'cv_r2_pc1': r2[0], 'cv_r2_pc2': r2[1],
            'single_nuisance_cv_r2': uni,
            'max_cv_r2': max(r2), 'pass_lt_0.10': bool(max(r2) < F7_THRESHOLD),
            'diagnostic_without_qa_z_thick': {'nuisance_set': no_z, 'cv_r2_pc1': r2_noz[0], 'cv_r2_pc2': r2_noz[1],
                                              'note': 'qa_z_thick is a standardised transform of tau_densa, so it '
                                                      'is circular for tau-loading modes; diagnostic only, the gate '
                                                      'uses the full brief-specified set'}}


def loadings(fit: Mapping[str, Any], names: Sequence[str]) -> dict[str, Any]:
    return {'explained_variance_ratio': fit['evr'].tolist(), 'n_windows': fit['n'],
            'pc1': dict(zip(names, fit['V'][:, 0].tolist())), 'pc2': dict(zip(names, fit['V'][:, 1].tolist()))}


def stability(W: Mapping[str, Any], cols: Sequence[int], full: Mapping[str, Any], modality: str,
              rng: np.random.Generator) -> dict[str, Any]:
    groups = W['clusters'] if modality == 'tem' else W['frames']
    ug = sorted(set(groups))
    stats_ = {'pc1': [], 'pc2': [], 'subspace_min_cos': []}
    if modality == 'tem':
        reps = [rng.choice(len(ug), len(ug), replace=True) for _ in range(BOOT_B)]
        scheme = f'overlap-cluster bootstrap B = {BOOT_B}'
    else:
        reps = [[i for i in range(len(ug)) if i != d] for d in range(len(ug))]
        scheme = 'leave-one-slice-out (7 refits)'
    for rep in reps:
        idx = np.concatenate([np.flatnonzero(groups == ug[i]) for i in rep])
        f = pca(W['X'][idx][:, cols])
        stats_['pc1'].append(tucker(f['V'][:, 0], full['V'][:, 0]))
        stats_['pc2'].append(tucker(f['V'][:, 1], full['V'][:, 1]))
        stats_['subspace_min_cos'].append(float(subspace_cosines(f['V'], full['V'])[1]))
    return {'scheme': scheme, **{k: {'median': float(np.median(v)), 'p05': float(np.percentile(v, 5))}
                                 for k, v in stats_.items()}}


def b3_modes(data: Mapping[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    hm = high_mag(data)
    sets = {'tem_emdino': (data['tem']['emdino'], hm, 'tem'), 'tem_dinov2': (data['tem']['dinov2'], hm, 'tem')}
    for arm in SBF_ARMS:
        sets[f'sbf_{arm}'] = (data['sbf'][arm], data['sbf_fids'], 'sbfsem')
    W50 = {k: collect_windows(fr, fl, WINDOW_NM / 2) for k, (fr, fl, _) in sets.items()}
    W00 = {k: collect_windows(fr, fl, WINDOW_NM) for k, (fr, fl, _) in sets.items()}
    feat_sets = {'full_7d': list(range(len(MODE_FEATURES))), 'profile_only_4d': list(range(4))}
    fits: dict[str, dict[str, Any]] = {}
    datasets = {}
    for name, (fr, fl, mod) in sets.items():
        W, W0 = W50[name], W00[name]
        rec = {'modality': mod, 'window_counts_50pct_overlap': W['drops'], 'window_counts_0pct_overlap': W0['drops'],
               'window_missing_bias': W['window_missing_bias'], 'site_missing_bias': site_missing_bias(fr, fl),
               'n_frames': len(fl), 'n_windows_50pct': int(len(W['X'])), 'n_windows_0pct': int(len(W0['X']))}
        nuis = [n for n in NUISANCE if np.isfinite(W['N'][:, NUISANCE.index(n)]).any()]
        rec['nuisance_available'] = nuis
        rec['nuisance_unavailable'] = [n for n in NUISANCE if n not in nuis]
        groups = W['clusters'] if mod == 'tem' else W['frames']
        groups0 = W0['clusters'] if mod == 'tem' else W0['frames']
        for fs, cols in feat_sets.items():
            names = [MODE_FEATURES[c] for c in cols]
            full = pca(W['X'][:, cols])
            non = pca(W0['X'][:, cols])
            wfc = W['X'][:, cols].copy()
            for f in set(W['frames']):
                m = W['frames'] == f
                wfc[m] -= np.median(wfc[m], axis=0)
            within = pca(wfc)
            fits[(name, fs)] = full
            fits[(name, fs, 'within')] = within
            sub = {'loadings_50pct_overlap': loadings(full, names),
                   'F7_50pct_overlap': f7_block(full, W['N'], groups, mod, nuis),
                   'loadings_0pct_overlap': loadings(non, names),
                   'F7_0pct_overlap': f7_block(non, W0['N'], groups0, mod, nuis),
                   'nonoverlap_vs_overlap_alignment': congruence(full['V'], non['V']),
                   'within_frame_centred_sensitivity': {
                       'loadings': loadings(within, names),
                       'alignment_with_primary': congruence(full['V'], within['V']),
                       'F7': f7_block(within, W['N'], groups, mod, nuis),
                       'note': 'frame-median-centred windows remove frame-level nuisance by construction; reported '
                               'as a sensitivity check only, never as the gate'},
                   'F2_stability': stability(W, cols, full, mod, rng)}
            rec[fs] = sub
        datasets[name] = rec
    comps = {'TEM_emdino_vs_SBF_emdino_nnpu_q015': ('tem_emdino', 'sbf_emdino_nnpu_q015'),
             'TEM_emdino_vs_SBF_emdino_sam2_q015': ('tem_emdino', 'sbf_emdino_sam2_q015'),
             'F8_TEM_emdino_vs_TEM_dinov2': ('tem_emdino', 'tem_dinov2'),
             'F8_SBF_emdino_nnpu_q015_vs_SBF_dinov2': ('sbf_emdino_nnpu_q015', 'sbf_dinov2_vfm_nnpu_l8_q015')}
    comparisons = {}
    for cname, (a, b) in comps.items():
        comparisons[cname] = {fs: congruence_null(fits[(a, fs)], fits[(b, fs)], rng) for fs in feat_sets}
    f7 = {}
    for name in ('tem_emdino', 'sbf_emdino_nnpu_q015', 'sbf_emdino_sam2_q015', 'tem_dinov2',
                 'sbf_dinov2_vfm_nnpu_l8_q015', 'sbf_emdino_nnpu_q010'):
        f7[name] = {fs: datasets[name][fs]['F7_50pct_overlap']['max_cv_r2'] for fs in feat_sets}
    gate_sets = ('tem_emdino', 'sbf_emdino_nnpu_q015', 'sbf_emdino_sam2_q015')
    gate_pass = all(datasets[n]['full_7d']['F7_50pct_overlap']['pass_lt_0.10'] for n in gate_sets)
    failing = [n for n in gate_sets if not datasets[n]['full_7d']['F7_50pct_overlap']['pass_lt_0.10']]
    return {'window': {'length_nm': WINDOW_NM, 'stride_nm_primary': WINDOW_NM / 2, 'overlap_primary': '50%',
                       'stride_nm_sensitivity': WINDOW_NM, 'overlap_sensitivity': '0% (non-overlapping)',
                       'min_bm_sites': WINDOW_MIN_SITES, 'min_finite_per_feature': WINDOW_MIN_FINITE,
                       'site_spacing_note': 'about 10.7 nm (TEM) / 15.6 nm (SBF-SEM) median site step, so a 1 um '
                                            'window holds about 90 / 64 sites'},
            'features': list(MODE_FEATURES), 'profile_only_features': list(MODE_FEATURES_PROFILE),
            'geometry_features_ablated': list(GEOMETRY_FEATURES), 'nuisance_features': list(NUISANCE),
            'excluded_from_features': 'every qa_* column (nuisance only)',
            'flank_asymmetry_handling': 'per-window median over finite values; a window with < 10 finite values of '
                                        'any feature is dropped (counts per feature in window_counts_*); kept vs '
                                        'dropped bias in window_missing_bias and site_missing_bias',
            'standardisation_primary': 'global z-score per dataset (no within-frame centring, so frame-level '
                                       'nuisance stays testable by F7)',
            'datasets': datasets, 'comparisons': comparisons,
            'F7_gate': {'threshold': F7_THRESHOLD, 'strict': True, 'applies_to': list(gate_sets),
                        'max_cv_r2_full_7d': {n: f7[n]['full_7d'] for n in f7},
                        'max_cv_r2_profile_only_4d': {n: f7[n]['profile_only_4d'] for n in f7},
                        'verdict': 'PASS' if gate_pass else 'FAIL', 'failing_datasets': failing,
                        'evaluated_on': ['TEM', 'SBF-SEM']},
            'rank_locked_gate_note': 'a missed rank-locked gate stays a miss; any 2D-subspace result is exploratory'}


# ================================================================================================ B4 ==
def window_means(fr: Mapping[str, Any], key: str) -> np.ndarray:
    """Mean of the BM-site values of ``key`` within +-150 nm arc length on the same ordered run, for every site."""
    st, s, run = fr['sites'], fr['s'], fr['run']
    v = st[key].copy()
    v[~fr['bm']] = np.nan
    ok = np.isfinite(v)
    cs = np.concatenate([[0.0], np.cumsum(np.where(ok, v, 0.0))])
    cn = np.concatenate([[0], np.cumsum(ok)])
    out = np.full(fr['n'], np.nan)
    for a0, a1 in zip(fr['run_starts'], fr['run_ends']):
        srun = s[a0:a1]
        lo = a0 + np.searchsorted(srun, srun - TRIAGE_RADIUS_NM, 'left')
        hi = a0 + np.searchsorted(srun, srun + TRIAGE_RADIUS_NM, 'right')
        n = cn[hi] - cn[lo]
        with np.errstate(invalid='ignore', divide='ignore'):
            out[a0:a1] = np.where(n > 0, (cs[hi] - cs[lo]) / np.maximum(n, 1), np.nan)
    return out


def anchors(fr: Mapping[str, Any], gaps: Sequence[Mapping[str, Any]]) -> tuple[np.ndarray, int]:
    st = fr['sites']
    tree = cKDTree(np.stack([st['r_px'], st['c_px']], 1))
    out, skipped = [], 0
    for g in gaps:
        d, i = tree.query([float(g['r_px']), float(g['c_px'])])
        if d * fr['px'] <= TRIAGE_RADIUS_NM:
            out.append(int(i))
        else:
            skipped += 1
    return np.asarray(out, np.int64), skipped


def triage(frames: Mapping[str, Any], gaps_by_frame: Mapping[str, list], rng: np.random.Generator) -> dict[str, Any]:
    feats = [k for k in TRIAGE_FEATURES]
    per = {}
    n_gaps = n_skip = 0
    for f, gaps in gaps_by_frame.items():
        fr = frames[f]
        a, sk = anchors(fr, gaps)
        n_skip += sk
        if not a.size:
            continue
        n_gaps += a.size
        wm = {k: window_means(fr, k) for k in feats}
        ends = np.unique(np.concatenate([fr['run_starts'], fr['run_ends'] - 1]))
        q75 = {k: float(np.nanpercentile(wm[k], 75)) if np.isfinite(wm[k]).any() else np.nan for k in feats}
        per[f] = {'a': a, 'wm': wm, 'ends': ends, 'n': fr['n'], 'q75': q75}
    res = {'n_gaps_anchored': n_gaps, 'n_gaps_skipped_no_site_within_150nm': n_skip, 'n_frames_with_gaps': len(per),
           'features': {}}
    if not per:
        return res

    def stat(k: str, idx_fn) -> float:
        tot, cnt = 0.0, 0
        for f, d in per.items():
            v = d['wm'][k][idx_fn(f, d)]
            v = v[np.isfinite(v)]
            tot += v.sum()
            cnt += v.size
        return tot / cnt if cnt else float('nan')

    def joint(idx_fn) -> float:
        hit = cnt = 0
        for f, d in per.items():
            i = idx_fn(f, d)
            c, e = d['wm']['curvature_rad_per_um'][i], d['wm']['qa_ensemble_std'][i]
            ok = np.isfinite(c) & np.isfinite(e)
            hit += int(((c > d['q75']['curvature_rad_per_um']) & (e > d['q75']['qa_ensemble_std']) & ok).sum())
            cnt += int(ok.sum())
        return hit / cnt if cnt else float('nan')

    shifts = [{f: int(rng.integers(1, d['n'])) for f, d in per.items()} for _ in range(TRIAGE_B)]
    endp = [{f: rng.choice(d['ends'], d['a'].size) for f, d in per.items()} for _ in range(TRIAGE_B)]
    for k in feats + ['joint_high_curvature_and_high_ensemble_sd']:
        fn = (lambda g: joint(g)) if k.startswith('joint') else (lambda g, k=k: stat(k, g))
        obs = fn(lambda f, d: d['a'])
        if not math.isfinite(obs):
            res['features'][k] = {'available': False, 'reason': 'no finite values (single-model arm: no ensemble SD)'}
            continue
        circ = np.array([fn(lambda f, d, s=s: (d['a'] + s[f]) % d['n']) for s in shifts])
        endn = np.array([fn(lambda f, d, e=e: e[f]) for e in endp])
        allsite = fn(lambda f, d: np.arange(d['n']))
        allend = fn(lambda f, d: d['ends'])
        rec = {'observed_gap_window_mean': obs, 'all_site_window_mean': allsite,
               'run_endpoint_window_mean': allend,
               'endpoint_bias_endpoint_minus_all_sites': allend - allsite}
        for nm, null in (('circular_shift', circ), ('endpoint_matched', endn)):
            null = null[np.isfinite(null)]
            sd = float(null.std(ddof=1)) if null.size > 1 else float('nan')
            rec[nm] = {'null_mean': float(null.mean()), 'z': (obs - null.mean()) / sd if sd > 0 else None,
                       'p_upper': float((1 + np.sum(null >= obs)) / (null.size + 1)),
                       'p_lower': float((1 + np.sum(null <= obs)) / (null.size + 1)), 'B': int(null.size)}
        if not k.startswith('joint'):
            agree = []
            for f, d in per.items():
                v = d['wm'][k][d['a']]
                base = np.nanmean(d['wm'][k])
                if np.isfinite(v).any() and np.isfinite(base):
                    agree.append(float(np.nanmean(v) > base))
            rec['frames_gap_above_frame_mean_fraction'] = float(np.mean(agree)) if agree else None
            rec['n_frames_compared'] = len(agree)
        res['features'][k] = rec
    return res


def tem_gaps(data: Mapping[str, Any], arm: str, fids: Sequence[str]) -> tuple[dict[str, list], dict[str, int]]:
    out, cov = {}, {'n_unresolved_other_total': 0, 'n_listed': 0}
    for f in fids:
        irr = data['irreg'][('tem', arm)][f]
        g = irr['triage']['unresolved_other_discontinuities']['gaps']
        out[f] = g
        cov['n_unresolved_other_total'] += int(irr['candidate_discontinuities']['n_unresolved_other_gaps'])
        cov['n_listed'] += len(g)
    return out, cov


def sbf_gap_list(data: Mapping[str, Any], arm: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if arm == 'dinov2_vfm_nnpu_l8_q015':
        blk = data['e2_eigen']['sbfsem_3d']['focal_discontinuity_crosscheck_3d']
        src = E2_EIGEN_REL + ' sbfsem_3d.focal_discontinuity_crosscheck_3d'
    else:
        blk = data['stack'][arm]['focal_discontinuity_crosscheck_3d']
        src = STACK_SUMMARY[arm] + ' focal_discontinuity_crosscheck_3d'
    u = blk['unresolved_other_3d_crosscheck']
    return u['gaps'], {'source': src, 'sharp_G_candidate_counts': blk['counts'],
                       'unresolved_other_counts': u['counts'],
                       'unresolved_other_per_slice': [{'frame_id': p['frame_id'], 'position': p['position'],
                                                       'counts': p['counts']} for p in u['per_slice']],
                       'n_unresolved_other_gaps': len(u['gaps'])}


def near_median(fr: Mapping[str, Any], tree: cKDTree, rc: Sequence[float], key: str, radius_nm: float
                ) -> tuple[float, int]:
    idx = tree.query_ball_point(rc, radius_nm / fr['px'])
    idx = [i for i in idx if fr['bm'][i]]
    v = fr['sites'][key][idx] if idx else np.zeros(0)
    v = v[np.isfinite(v)]
    return (float(np.median(v)), int(v.size)) if v.size else (float('nan'), 0)


def bounded_diagnostics(data: Mapping[str, Any], arm: str) -> dict[str, Any]:
    fids = data['sbf_fids']
    frames = [data['sbf'][arm][f] for f in fids]
    trees = [cKDTree(np.stack([f['sites']['r_px'], f['sites']['c_px']], 1)) for f in frames]
    gaps, counts = sbf_gap_list(data, arm)
    keys = ('tau_densa_nm', 'normalized_contrast', 'curvature_rad_per_um', 'qa_ensemble_std', 'qa_prob_mean')
    recs = []
    for g in gaps:
        z = int(g['slice_index'])
        if not 0 < z < 6:
            continue
        rc = (float(g['r_px']), float(g['c_px']))
        row = {'cls': g['crosscheck_class'], 'z': z, 'g': g}
        for k in keys:
            row[f'{k}_z'] = near_median(frames[z], trees[z], rc, k, TRIAGE_RADIUS_NM)[0]
            nb = [near_median(frames[j], trees[j], rc, k, TRIAGE_RADIUS_NM)[0] for j in (z - 1, z + 1)]
            row[f'{k}_nb'] = float(np.nanmean(nb)) if np.isfinite(nb).any() else float('nan')
        recs.append(row)
    out = {'counts': counts, 'n_interior_unresolved_other_gaps': len(recs)}
    cls_n = {}
    for r in recs:
        cls_n[r['cls']] = cls_n.get(r['cls'], 0) + 1
    out['interior_counts_by_class'] = cls_n
    comp = {}
    for k in keys:
        b = np.array([r[f'{k}_z'] for r in recs if r['cls'] == '3d_bounded_opening'])
        o = np.array([r[f'{k}_z'] for r in recs if r['cls'] != '3d_bounded_opening'])
        bn = np.array([r[f'{k}_nb'] for r in recs if r['cls'] == '3d_bounded_opening'])
        on = np.array([r[f'{k}_nb'] for r in recs if r['cls'] != '3d_bounded_opening'])
        rec: dict[str, Any] = {}
        for lab, x, y in (('flank_slice_z_bounded_vs_other', b, o), ('neighbours_z_pm1_bounded_vs_other', bn, on)):
            x, y = x[np.isfinite(x)], y[np.isfinite(y)]
            if x.size >= 5 and y.size >= 5:
                u = sps.mannwhitneyu(x, y)
                rec[lab] = {'bounded_median': float(np.median(x)), 'other_median': float(np.median(y)),
                            'n_bounded': int(x.size), 'n_other': int(y.size),
                            'rank_biserial': float(2 * u.statistic / (x.size * y.size) - 1),
                            'mannwhitney_p': float(u.pvalue)}
            else:
                rec[lab] = {'available': False, 'n_bounded': int(x.size), 'n_other': int(y.size)}
        pz = np.array([(r[f'{k}_z'], r[f'{k}_nb']) for r in recs if r['cls'] == '3d_bounded_opening'])
        if pz.size:
            ok = np.isfinite(pz).all(1)
            if ok.sum() >= 5 and np.ptp(pz[ok, 0] - pz[ok, 1]) > 0:
                w = sps.wilcoxon(pz[ok, 0], pz[ok, 1])
                rec['bounded_z_minus_neighbours'] = {'n': int(ok.sum()),
                                                     'median_diff': float(np.median(pz[ok, 0] - pz[ok, 1])),
                                                     'wilcoxon_p': float(w.pvalue)}
        comp[k] = rec
    out['diagnostics'] = comp
    sel = comp.get('normalized_contrast', {}).get('neighbours_z_pm1_bounded_vs_other', {})
    out['z_pm1_flank_selection_bias'] = (
        'neighbour-slice contrast differs between 3D-bounded and other gaps (rank-biserial '
        f'{fmt(sel.get("rank_biserial"))}, p = {fmt(sel.get("mannwhitney_p"))}): the z+-1 closure rule selects where the '
        'neighbouring slices are well segmented, so bounded flanks are not a random sample of the membrane'
        if sel.get('mannwhitney_p') is not None and sel['mannwhitney_p'] < 0.05 else
        'no detectable neighbour-slice contrast difference between 3D-bounded and other gaps at this n; the z+-1 '
        'closure rule still conditions on segmented neighbours by construction')
    cur = comp.get('curvature_rad_per_um', {}).get('flank_slice_z_bounded_vs_other', {})
    out['contour_coupling'] = (f'curvature at 3D-bounded vs other gaps: rank-biserial {fmt(cur.get("rank_biserial"))}, '
                               f'p = {fmt(cur.get("mannwhitney_p"))} (gap definition and curvature share the same contour)')
    out['_recs'] = recs
    return out


def b4(data: Mapping[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    hm = high_mag(data)
    bulk = {}
    for arm in TEM_ARMS:
        gaps, cov = tem_gaps(data, arm, hm)
        rec = triage(data['tem'][arm], gaps, rng)
        rec['gap_list_coverage'] = cov
        rec['scope'] = f'TEM high-mag 28 ({TEM_ARM_LABEL[arm]})'
        bulk[f'tem_{arm}'] = rec
    for arm in SBF_ARMS:
        gl, _ = sbf_gap_list(data, arm)
        by = {}
        for g in gl:
            by.setdefault(g['frame_id'], []).append(g)
        rec = triage(data['sbf'][arm], by, rng)
        rec['scope'] = f'SBF-SEM 7 slices ({SBF_ARM_ROLE[arm]})'
        bulk[f'sbf_{arm}'] = rec
    bounded = {arm: bounded_diagnostics(data, arm) for arm in SBF_ARMS}
    return {'bulk_qc_uncertainty_triage': {
        'framing': 'QC uncertainty triage (gaps are defined by segmentation dropout, so uncertainty enrichment is '
                   'expected and is not a biological finding)',
        'gap_class': 'G_unresolved_other', 'radius_nm': TRIAGE_RADIUS_NM, 'B': TRIAGE_B,
        'nulls': {'circular_shift': 'one random circular offset per frame over the ordered site sequence (wraps across '
                                    'runs; gap anchors are run ends, shifted anchors are mostly interior sites)',
                  'endpoint_matched': 'each gap anchor replaced by a random run endpoint of the same frame '
                                      '(branch-respecting; removes the endpoint-status confound)'},
        'endpoint_bias_disclosure': 'endpoint_bias_endpoint_minus_all_sites quantifies how much a run end alone '
                                    'shifts each feature; compare the circular-shift z with the endpoint-matched z',
        'arms': bulk},
        'exploratory_3d_bounded_candidate_openings': {
            'framing': 'exploratory 3D-bounded candidate openings (unverified visual-review candidates; not evidence '
                       'of biological apertures)',
            'protocol_freeze_n_candidates_note': 'protocol_freeze lists n_candidates = 230 for the EM-DINO + SAM 2.1 '
                                                 'arm; 230 is the SAM 2.1 3D object count of the E4 brief, not a gap '
                                                 'count. The measured G_unresolved_other 3d_bounded_opening count is '
                                                 'reported below as measured',
            'arms': {a: {k: v for k, v in d.items() if k != '_recs'} for a, d in bounded.items()}},
        '_bounded_recs': {a: d['_recs'] for a, d in bounded.items()}}


def make_crops(data: Mapping[str, Any], led: Ledger, recs: list[dict[str, Any]], write: bool = True) -> dict[str, Any]:
    """Zoomed z-1 | z | z+1 triptychs. ``write=False`` (DEC-41f.1 R2) recomputes the PNG bytes in memory only and
    compares them with any git-ignored figure already on disk (never deletes or rewrites a figure)."""
    try:                                     # F4 export hygiene: public_export is workbench-only
        from mic_agent import public_export as pe
    except ImportError:
        pe = None
    if pe is None:
        raise SystemExit('this audit step needs the workbench-only mic_agent.public_export module '
                         '(not shipped in the public kit; the committed receipts are checked by '
                         'scripts/bm_1_11_replay.py)')
    from mic_agent.bm_1_11 import sbfsem_3d as S3
    arm = 'emdino_sam2_q015'
    fids = data['sbf_fids']
    frames = [data['sbf'][arm][f] for f in fids]
    trees = [cKDTree(np.stack([f['sites']['r_px'], f['sites']['c_px']], 1)) for f in frames]
    cand = []
    for r in recs:
        if r['cls'] != '3d_bounded_opening':
            continue
        g, z = r['g'], r['z']
        rc = (float(g['r_px']), float(g['c_px']))
        sc, ns = [], []
        for j in (z - 1, z + 1):
            v, n = near_median(frames[j], trees[j], rc, 'normalized_contrast', CROP_NEIGHBOUR_NM)
            sc.append(v)
            ns.append(n)
        if min(ns) < 3 or not np.isfinite(sc).all():
            continue
        cand.append({'z': z, 'r': rc[0], 'c': rc[1], 'score': float(np.mean(sc)), 'n_nb': ns, 'g': g})
    cand.sort(key=lambda d: (-d['score'], d['z'], d['r'], d['c']))
    align = led.json(ALIGN_REL, 'SBF-SEM registration shifts (cumulative, 0025 anchor)')
    shifts = {k: (float(v['dy_px']), float(v['dx_px'])) for k, v in align['cumulative_shifts_px'].items()}
    hh = CROP_PX // 2
    atlas = data['atlas']['emdino']
    imgs: dict[int, np.ndarray] = {}
    img_meta = {}

    def slice_img(z: int) -> np.ndarray:
        if z not in imgs:
            fid = fids[z]
            raw = led.read(GREY_REL.format(fid=fid), 'legal SBF-SEM grey slice (crop visualisation only)')
            arr = png_decode_grey(raw)
            img_meta[fid] = {'sha256': sha256_bytes(raw), 'atlas_image_sha256': atlas[fid].get('image_sha256'),
                             'matches_atlas_image_sha256': sha256_bytes(raw) == atlas[fid].get('image_sha256'),
                             'shape_hw': list(arr.shape),
                             'shift_to_0031_grid_px': list(S3.relative_shift(shifts, fid, SBF_REF))}
            imgs[z] = S3.align_slice(arr, S3.relative_shift(shifts, fid, SBF_REF))
        return imgs[z]

    chosen = []
    for c in cand:
        if len(chosen) >= CROP_N:
            break
        if any(math.hypot(c['r'] - d['r'], c['c'] - d['c']) * SBF_PX_NM < CROP_MIN_SEP_NM for d in chosen):
            continue
        H, Wd = 4068, 4638
        if not (hh <= c['r'] < H - hh and hh <= c['c'] < Wd - hh):
            continue
        chosen.append(c)
    fig_dir = REPO / FIG_DIR_REL
    if write:
        fig_dir.mkdir(parents=True, exist_ok=True)
        for old in fig_dir.glob('f3_crop_*.png'):
            old.unlink()
    out = []
    for rank, c in enumerate(chosen, 1):
        r0, c0 = int(round(c['r'])) - hh, int(round(c['c'])) - hh
        panels = [slice_img(z)[r0:r0 + CROP_PX, c0:c0 + CROP_PX] for z in (c['z'] - 1, c['z'], c['z'] + 1)]
        lo, hi = np.percentile(np.concatenate([p.ravel() for p in panels]), [1, 99])
        sep = np.full((CROP_PX, 4, 3), 255, np.uint8)
        tiles = []
        for p in panels:
            g8 = np.clip((p - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
            rgb = np.repeat(g8[..., None], 3, axis=2)
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):          # four short ticks around the gap centre
                for t in range(10, 19):
                    rr, cc = hh + dr * t, hh + dc * t
                    rgb[max(rr - 1, 0):rr + 1, max(cc - 1, 0):cc + 1] = (255, 40, 40)
            tiles += [rgb, sep]
        trip = np.concatenate(tiles[:-1], axis=1)
        data_png = png_encode_rgb(trip)
        budget = pe.Budget()
        try:
            fields = pe.check_png(data_png, budget)
            ok, err = fields == [], None
        except pe.BadImage as e:                                        # pragma: no cover - defensive
            fields, ok, err = None, False, str(e)
        name = f'f3_crop_{rank:02d}_z{c["z"]}_r{int(round(c["r"]))}_c{int(round(c["c"]))}.png'
        if write:
            (fig_dir / name).write_bytes(data_png)
        out.append({'rank': rank, 'path': f'{FIG_DIR_REL}/{name}', 'frame_id': fids[c['z']], 'slice_index': c['z'],
                    'neighbour_frames': [fids[c['z'] - 1], fids[c['z'] + 1]],
                    'center_r_px_0031_grid': c['r'], 'center_c_px_0031_grid': c['c'],
                    'x_nm': c['c'] * SBF_PX_NM, 'y_nm': c['r'] * SBF_PX_NM, 'gap_sep_nm': c['g'].get('sep_nm'),
                    'flank_gap_score': c['score'],
                    'flank_gap_score_definition': 'mean over z-1 and z+1 of the median normalized_contrast of BM sites '
                                                  'within 75 nm of the gap centre (evidence that the neighbours are '
                                                  'closed); ranking key, not a biological score',
                    'n_neighbour_sites_z_minus_1_z_plus_1': c['n_nb'], 'crop_px': CROP_PX,
                    'crop_um': CROP_PX * SBF_PX_NM / 1000.0, 'layout': 'z-1 | z | z+1 (4 px white separators), '
                                                                      'joint 1-99 percentile stretch, red ticks mark '
                                                                      'the gap centre',
                    'png_sha256': sha256_bytes(data_png), 'png_bytes': len(data_png),
                    'png_chunks': png_chunk_types(data_png), 'check_png_ok': bool(ok),
                    'check_png_text_fields': 0 if fields == [] else (len(fields) if fields else None),
                    'check_png_error': err})
    return {'arm': arm, 'n_candidates_eligible': len(cand), 'n_crops': len(out), 'crops': out,
            'selection': f'interior-slice 3d_bounded_opening gaps with >= 3 BM sites within 75 nm on both z-1 and z+1, '
                         f'ranked by flank_gap_score, >= {CROP_MIN_SEP_NM:.0f} nm apart, crop fully inside the slice',
            'grey_slices_opened': img_meta, 'reserved_tem_frames_opened': 0,
            'alignment': 'S3.align_slice(grey, S3.relative_shift(sbfsem_alignment shifts, fid, 0031)): every slice on '
                         'the aligned 0031 grid shared with the site and gap coordinates',
            'framing': 'exploratory 3D-bounded candidate openings for human visual review only'}


# ================================================================================================ B5 ==
def lmm_random_intercept(y: np.ndarray, x: np.ndarray, g: np.ndarray) -> dict[str, Any]:
    """Random-intercept linear mixed model y = b0 + b1 x + u_g + e, with ANOVA (method-of-moments) variance components
    and the closed-form compound-symmetry GLS estimate of b1."""
    ug, gi = np.unique(g, return_inverse=True)
    G, N = len(ug), len(y)
    if G < 3:
        return {'available': False}
    ng = np.bincount(gi).astype(float)
    ym, xm = np.bincount(gi, y) / ng, np.bincount(gi, x) / ng
    yd, xd = y - ym[gi], x - xm[gi]
    bw = float((xd * yd).sum() / (xd * xd).sum()) if (xd * xd).sum() > 0 else 0.0
    s2 = float(((yd - bw * xd) ** 2).sum() / max(1, N - G - 1))
    b = np.polyfit(x, y, 1)
    e = y - np.polyval(b, x)
    em = np.bincount(gi, e) / ng
    msb = float((ng * (em - e.mean()) ** 2).sum() / (G - 1))
    n0 = (N - (ng ** 2).sum() / N) / (G - 1)
    su2 = max(0.0, (msb - s2) / n0)
    gam = su2 / (s2 + ng * su2)
    XtX = np.zeros((2, 2))
    Xty = np.zeros(2)
    for j in range(G):
        m = gi == j
        Xf = np.column_stack([np.ones(m.sum()), x[m]])
        xbar = Xf.mean(0)
        XtX += Xf.T @ Xf - gam[j] * ng[j] ** 2 * np.outer(xbar, xbar)
        Xty += Xf.T @ y[m] - gam[j] * ng[j] ** 2 * xbar * y[m].mean()
    XtX /= s2
    Xty /= s2
    cov = np.linalg.inv(XtX)
    beta = cov @ Xty
    se = math.sqrt(cov[1, 1])
    return {'available': True, 'beta': float(beta[1]), 'se': se, 'z': float(beta[1] / se),
            'p_normal': float(2 * sps.norm.sf(abs(beta[1] / se))), 'sigma2_frame': su2, 'sigma2_residual': s2,
            'n_groups': G, 'n_sites': N,
            'caveat': 'SE ignores along-contour site autocorrelation (anti-conservative); inference relies on the '
                      'frame-permutation and within-frame tests'}


def frame_permutation_spearman(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> dict[str, Any]:
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 4 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return {'available': False, 'n': int(x.size)}
    rho = float(sps.spearmanr(x, y).statistic)
    rx, ry = sps.rankdata(x), sps.rankdata(y)
    null = np.array([np.corrcoef(rx, rng.permutation(ry))[0, 1] for _ in range(PERM_B)])
    return {'available': True, 'n': int(x.size), 'spearman_rho': rho,
            'p_frame_permutation_two_sided': float((1 + np.sum(np.abs(null) >= abs(rho) - 1e-12)) / (PERM_B + 1)),
            'B': PERM_B}


def sign_flip_p(d: np.ndarray, rng: np.random.Generator) -> float:
    n = d.size
    obs = abs(d.mean())
    if n <= 16:
        signs = np.array(list(itertools.product((-1, 1), repeat=n)))
        null = np.abs((signs * d).mean(1))
        return float(np.mean(null >= obs - 1e-12))
    null = np.abs((rng.choice((-1, 1), (20000, n)) * d).mean(1))
    return float((1 + np.sum(null >= obs - 1e-12)) / 20001)


def contrast_endpoint(frames: Mapping[str, Any], fids: Sequence[str], feature: str, sel_a: Callable, sel_b: Callable,
                      groups: Mapping[str, str], rng: np.random.Generator) -> dict[str, Any]:
    ys, xs, gs, per = [], [], [], {}
    frac_a, fmed, mads = [], [], []
    for f in fids:
        fr = frames[f]
        st = fr['sites']
        v = st[feature]
        a = fr['bm'] & sel_a(fr) & np.isfinite(v)
        b = fr['bm'] & sel_b(fr) & np.isfinite(v)
        ys.append(np.concatenate([v[a], v[b]]))
        xs.append(np.concatenate([np.ones(a.sum()), np.zeros(b.sum())]))
        gs.append(np.full(a.sum() + b.sum(), groups[f], dtype=object))
        n_ab = a.sum() + b.sum()
        frac_a.append(a.sum() / n_ab if n_ab else np.nan)
        fmed.append(float(np.median(v[a | b])) if n_ab else np.nan)
        mads.append(float(np.nanmedian(st['qa_frame_mad'])))
        if a.sum() >= MIN_GROUP_SITES and b.sum() >= MIN_GROUP_SITES:
            per[f] = {'n_a': int(a.sum()), 'n_b': int(b.sum()), 'diff': float(np.median(v[a]) - np.median(v[b])),
                      'frame_mad': mads[-1]}
    y, x, g = np.concatenate(ys), np.concatenate(xs), np.concatenate(gs)
    out: dict[str, Any] = {'n_sites_a': int(x.sum()), 'n_sites_b': int((1 - x).sum()), 'n_frames': len(fids)}
    if x.sum() < MIN_GROUP_SITES or (1 - x).sum() < MIN_GROUP_SITES:
        out['available'] = False
        return out
    sd_all = float(np.std(y, ddof=1))
    pooled = float(np.median(y[x == 1]) - np.median(y[x == 0]))
    out['pooled_median_diff'] = pooled
    out['pooled_site_sd'] = sd_all
    out['lmm_random_intercept_by_frame'] = lmm_random_intercept(y, x, g)
    lofo = []
    for f in sorted(set(g)):
        m = g != f
        ya, yb = y[m & (x == 1)], y[m & (x == 0)]
        if ya.size and yb.size:
            lofo.append(float(np.median(ya) - np.median(yb)))
    out['leave_one_group_out_pooled_range'] = [min(lofo), max(lofo)] if lofo else None
    out['between_frame_fraction_a_vs_frame_median'] = frame_permutation_spearman(np.array(frac_a), np.array(fmed), rng)
    d = np.array([p['diff'] for p in per.values()])
    w: dict[str, Any] = {'n_informative_frames': int(d.size),
                         'informative_rule': f'>= {MIN_GROUP_SITES} finite sites in each group'}
    if d.size >= 3:
        boots = []
        keys = list(per)
        cl = np.array([groups[f] for f in keys], dtype=object)
        ucl = sorted(set(cl))
        for _ in range(PERM_B):
            pick = rng.choice(len(ucl), len(ucl), replace=True)
            idx = np.concatenate([np.flatnonzero(cl == ucl[i]) for i in pick])
            boots.append(d[idx].mean())
        sd = float(d.std(ddof=1))
        se = sd / math.sqrt(d.size)
        try:
            wil = float(sps.wilcoxon(d).pvalue) if np.ptp(d) > 0 or d.any() else None
        except ValueError:
            wil = None
        w.update({'mean_within_frame_diff': float(d.mean()), 'median_within_frame_diff': float(np.median(d)),
                  'standardised_mean_diff_per_site_sd': float(d.mean() / sd_all) if sd_all > 0 else None,
                  'cluster_bootstrap_95ci': [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                  'fraction_frames_same_sign_as_pooled': float(np.mean(np.sign(d) == np.sign(pooled)))
                  if pooled != 0 else None,
                  'sign_flip_p': sign_flip_p(d, rng), 'wilcoxon_p': wil,
                  'min_attainable_sign_flip_p': (2 / 2 ** d.size) if d.size <= 16 else 1 / 20001,
                  'sd_between_frame_diffs': sd,
                  'mde_80pct_power_alpha_0.05': MDE_FACTOR * se,
                  'post_hoc_power_at_observed_mean': float(sps.norm.cdf(abs(d.mean()) / se - 1.959964))
                  if se > 0 else None})
        mad = np.array([p['frame_mad'] for p in per.values()])
        cut = np.median(mad)
        lo_, hi_ = d[mad <= cut], d[mad > cut]
        w['F3_contrast_halves'] = {'low_frame_mad_mean_diff': float(lo_.mean()) if lo_.size else None,
                                   'high_frame_mad_mean_diff': float(hi_.mean()) if hi_.size else None,
                                   'n_low': int(lo_.size), 'n_high': int(hi_.size),
                                   'same_sign': bool(lo_.size and hi_.size and np.sign(lo_.mean()) ==
                                                     np.sign(hi_.mean()))}
        lofo_w = [float(np.delete(d, i).mean()) for i in range(d.size)]
        w['leave_one_frame_out_mean_range'] = [min(lofo_w), max(lofo_w)]
        w['per_frame'] = per
    out['within_frame'] = w
    return out


def b5(data: Mapping[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    hm, lm = high_mag(data), low_mag(data)
    at_em, at_e2 = data['atlas']['emdino'], data['atlas']['dinov2']
    clusters = data['clusters']

    def fsum(at, fl, k):
        return float(sum(fnum(at[f][k]) for f in fl if math.isfinite(fnum(at[f][k]))))

    def site_counts(frames, fl):
        n = bm = tau = split = fused = 0
        for f in fl:
            fr = frames[f]
            st = fr['sites']
            n += fr['n']
            bm += int(fr['bm'].sum())
            tau += int((fr['bm'] & np.isfinite(st['tau_densa_nm'])).sum())
            split += int((fr['bm'] & (st['is_paired_interstitial'] == 1)).sum())
            fused += int((fr['bm'] & (st['is_paired_interstitial'] == 0)).sum())
        return {'n_sites': n, 'n_bm_sites': bm, 'n_tau_densa_valid_sites': tau, 'n_split_paired_sites': split,
                'n_fused_single_sites': fused}

    def topo(at, fl):
        nj = fsum(at, fl, 'n_junctions')
        L = fsum(at, fl, 'centerline_length_um')
        dens = [fnum(at[f]['junction_density_per_10um']) for f in fl]
        dens = [v for v in dens if math.isfinite(v)]
        sp = [fnum(at[f]['split_paired_site_frac']) for f in fl]
        sp = [v for v in sp if math.isfinite(v)]
        return {'n_junctions': nj, 'centerline_length_um': L,
                'pooled_junction_density_per_10um': (nj / L * 10) if L else None,
                'median_frame_junction_density_per_10um': float(np.median(dens)) if dens else None,
                'median_frame_split_paired_site_frac': float(np.median(sp)) if sp else None}

    roles = {}
    for f in data['tem_fids']:
        roles[at_em[f]['role']] = roles.get(at_em[f]['role'], 0) + 1
    tiers = {}
    for f in data['tem_fids']:
        t = tier_label(float(at_em[f]['pixel_size_nm']))
        tiers[t] = tiers.get(t, 0) + 1
    hm_roles = {}
    for f in hm:
        hm_roles[at_em[f]['role']] = hm_roles.get(at_em[f]['role'], 0) + 1
    recon = {
        'tem_unlabelled_pool': roles.get('rd_m2_unlabelled_pool', 0), 'tem_dev_cv': roles.get('dev_cv', 0),
        'tem_all_legal': len(data['tem_fids']),
        'tem_high_mag_le_7.35': len(hm), 'tem_low_mag_gt_10.0': len(lm),
        'tem_high_mag_by_role': hm_roles, 'tem_by_tier_nm_per_px': dict(sorted(tiers.items())),
        'tem_high_mag_overlap_clusters': len(set(clusters[f] for f in hm)),
        'sbfsem_slices': len(data['sbf_fids']),
        'measurable_tier_images': len(hm) + len(data['sbf_fids']),
        'full_atlas_images': len(data['tem_fids']) + len(data['sbf_fids']),
        'excluded_tem': {'Os80_IIb_05_detection_stress_only': 1, 'reserved_sealed': len(RESERVED),
                         'fold_locked': len(FOLD_LOCKED)},
        'identities': {'26 + 8 = 34': roles.get('rd_m2_unlabelled_pool', 0) + roles.get('dev_cv', 0) == 34,
                       '28 + 6 = 34': len(hm) + len(lm) == 34,
                       '28 + 7 = 35': len(hm) + len(data['sbf_fids']) == 35,
                       '35 + 6 = 41': len(hm) + len(data['sbf_fids']) + len(lm) == 41,
                       '34 + 1 + 8 + 3 = 46 TEM in the release': len(data['tem_fids']) + 1 + 8 + 3 == 46},
        'low_mag_scope': 'detection and coarse dual-lamina topology only; ultrastructure_class and sub-lamina widths '
                         'abstained (width_status abstained_low_mag_pitch)',
        'junction_density_disclosure': 'junction counts are read from the F2 per-frame morphometry; the EM-DINO + SAM '
                                       '2.1 mask arm records about 20x more fusion / bifurcation junctions than the '
                                       'nnPU threshold arms on the same slices (a mask-topology difference), so '
                                       'junction density is not compared across SBF-SEM arms',
        'prior_rd_m5c_denominator_note': 'the RD-M5c "12/25" frame count fitted neither 28 frames nor 24 clusters; '
                                         'F3 states every informative-frame count with its rule (>= 20 sites per group)'}
    sites_tbl = {}
    for bb, at in (('emdino', at_em), ('dinov2', at_e2)):
        sites_tbl[bb] = {
            'tem_high_mag_28': {**site_counts(data['tem'][bb], hm),
                                'atlas_sum_ultra_n_valid_bm_sites': fsum(at, hm, 'ultra_n_valid_bm_sites'),
                                **topo(at, hm)},
            'tem_low_mag_6': {**topo(at, lm), 'atlas_sum_ultra_n_valid_bm_sites': fsum(at, lm, 'ultra_n_valid_bm_sites'),
                              'tau_densa': 'abstained'}}
    for arm in SBF_ARMS:
        at = at_e2 if arm.startswith('dinov2') else None
        rec = site_counts(data['sbf'][arm], data['sbf_fids'])
        mj = [data['morph'][('sbf', arm)][f]['dual_lamina_topology'] for f in data['sbf_fids']]
        nj = sum(int(m['fusion_bifurcation_junctions']['n_junctions']) for m in mj)
        L = sum(float(data['morph'][('sbf', arm)][f]['segmentation']['centerline_length_um'])
                for f in data['sbf_fids'])
        rec.update({'n_junctions': nj, 'centerline_length_um': L, 'pooled_junction_density_per_10um': nj / L * 10})
        if arm == 'emdino_nnpu_q015':
            rec['atlas_sum_ultra_n_valid_bm_sites'] = fsum(at_em, data['sbf_fids'], 'ultra_n_valid_bm_sites')
        if at is not None:
            rec['atlas_sum_ultra_n_valid_bm_sites'] = fsum(at, data['sbf_fids'], 'ultra_n_valid_bm_sites')
        sites_tbl.setdefault('sbfsem', {})[arm] = rec
    recon['site_counts'] = sites_tbl

    split_a = lambda fr: fr['sites']['is_paired_interstitial'] == 1          # noqa: E731
    split_b = lambda fr: fr['sites']['is_paired_interstitial'] == 0          # noqa: E731
    ultra_a = lambda fr: fr['sites']['ultrastructure_class'] == 'classic_trilaminar'        # noqa: E731
    ultra_b = lambda fr: fr['sites']['ultrastructure_class'] == 'single_compact_dark_band'  # noqa: E731
    endpoints = [(f'split_paired_vs_fused_single:{k}', k, split_a, split_b) for k in B5_FEATURES] + \
                [(f'classic_trilaminar_vs_single_compact_dark_band:{k}', k, ultra_a, ultra_b) for k in B5_FEATURES]
    scopes = {'tem_emdino': (data['tem']['emdino'], hm, clusters),
              'tem_dinov2': (data['tem']['dinov2'], hm, clusters)}
    for arm in ('emdino_nnpu_q015', 'emdino_sam2_q015', 'dinov2_vfm_nnpu_l8_q015'):
        scopes[f'sbf_{arm}'] = (data['sbf'][arm], data['sbf_fids'], {f: f for f in data['sbf_fids']})
    assoc = {}
    for sname, (frames, fl, grp) in scopes.items():
        res = {name: contrast_endpoint(frames, fl, k, a, b, grp, rng) for name, k, a, b in endpoints}
        names = [n for n in res if res[n].get('within_frame', {}).get('sign_flip_p') is not None]
        adj = holm([res[n]['within_frame']['sign_flip_p'] for n in names])
        for n, a in zip(names, adj):
            w = res[n]['within_frame']
            w['holm_sign_flip_p'] = a
            w['min_attainable_holm_p'] = min(1.0, w['min_attainable_sign_flip_p'] * len(names))
            floor_note = (f'; Holm floor {w["min_attainable_holm_p"]:.3g} at n = {w["n_informative_frames"]}, so '
                          'this test cannot reach 0.05' if w['min_attainable_holm_p'] >= 0.05 else '')
            w['framing'] = ('within-frame effect detected (Holm sign-flip p < 0.05)' if a is not None and a < 0.05
                            else 'did not replicate within-frame (statistical power disclosed: MDE '
                                 f'{w["mde_80pct_power_alpha_0.05"]:.4g}, n = {w["n_informative_frames"]} frames'
                                 f'{floor_note})')
            agree = w.get('fraction_frames_same_sign_as_pooled')
            lo, hi = w['leave_one_frame_out_mean_range']
            w['F2_cross_frame_stability'] = ('STABLE' if agree is not None and agree >= 0.75 and lo * hi > 0
                                             else 'NOT_STABLE')
            w['F3_contrast_invariance'] = 'SAME_SIGN' if w['F3_contrast_halves']['same_sign'] else 'SIGN_CHANGES'
        # inter-lamina separation vs tau within split-paired sites; junction density vs frame median tau
        rhos, pooled_x, pooled_y = [], [], []
        for f in fl:
            st, bm = frames[f]['sites'], frames[f]['bm']
            m = bm & (st['is_paired_interstitial'] == 1) & np.isfinite(st['inter_lamina_sep_nm']) & \
                np.isfinite(st['tau_densa_nm'])
            if m.sum() >= MIN_GROUP_SITES and np.ptp(st['inter_lamina_sep_nm'][m]) > 0:
                rhos.append(float(sps.spearmanr(st['inter_lamina_sep_nm'][m], st['tau_densa_nm'][m]).statistic))
            pooled_x += st['inter_lamina_sep_nm'][m].tolist()
            pooled_y += st['tau_densa_nm'][m].tolist()
        rr = np.array([r for r in rhos if math.isfinite(r)])
        sep = {'n_informative_frames': int(rr.size),
               'pooled_spearman_rho': float(sps.spearmanr(pooled_x, pooled_y).statistic) if len(pooled_x) > 10 else None,
               'n_pooled_sites': len(pooled_x)}
        if rr.size >= 3:
            z = np.arctanh(np.clip(rr, -0.999, 0.999))
            sep.update({'median_within_frame_rho': float(np.median(rr)), 'sign_flip_p_fisher_z': sign_flip_p(z, rng),
                        'fraction_positive': float(np.mean(rr > 0))})
        res['inter_lamina_sep_vs_tau_densa_split_sites'] = sep
        atl = at_em if sname in ('tem_emdino',) or sname.startswith('sbf_emdino') else at_e2
        if sname.startswith('tem'):
            jd = np.array([fnum(atl[f]['junction_density_per_10um']) for f in fl])
            tm = np.array([fnum(atl[f]['tau_densa_unfiltered_median_nm']) for f in fl])
        else:
            arm = sname[4:]
            mj = [data['morph'][('sbf', arm)][f] for f in fl]
            jd = np.array([float(m['dual_lamina_topology']['fusion_bifurcation_junctions']['density_per_10um'])
                           for m in mj])
            tm = np.array([float(np.nanmedian(frames[f]['raw']['tau_densa_nm'])) for f in fl])
        res['junction_density_vs_frame_median_tau'] = frame_permutation_spearman(jd, tm, rng)
        assoc[sname] = res
    # F8: within-frame sign agreement EM-DINO vs DINOv2-base
    f8 = {}
    for mod, (a, b) in {'tem': ('tem_emdino', 'tem_dinov2'),
                        'sbfsem': ('sbf_emdino_nnpu_q015', 'sbf_dinov2_vfm_nnpu_l8_q015')}.items():
        rows = {}
        for name, *_ in endpoints:
            wa, wb = assoc[a][name].get('within_frame', {}), assoc[b][name].get('within_frame', {})
            ma, mb = wa.get('mean_within_frame_diff'), wb.get('mean_within_frame_diff')
            pa, pb = wa.get('per_frame', {}), wb.get('per_frame', {})
            common = sorted(set(pa) & set(pb))
            rho = (float(sps.spearmanr([pa[f]['diff'] for f in common], [pb[f]['diff'] for f in common]).statistic)
                   if len(common) >= 5 else None)
            rows[name] = {'emdino_mean_diff': ma, 'dinov2_mean_diff': mb,
                          'same_sign': bool(ma is not None and mb is not None and np.sign(ma) == np.sign(mb)),
                          'per_frame_diff_spearman': rho, 'n_common_frames': len(common)}
        f8[mod] = {'endpoints': rows, 'n_same_sign': sum(r['same_sign'] for r in rows.values()),
                   'n_endpoints': len(rows)}
    lowmag = {bb: [{'frame_id': f, 'pixel_size_nm': fnum(at[f]['pixel_size_nm']),
                    'split_paired_site_frac': fnum(at[f]['split_paired_site_frac']),
                    'junction_density_per_10um': fnum(at[f]['junction_density_per_10um']),
                    'width_status': at[f]['width_status']} for f in lm] for bb, at in (('emdino', at_em),
                                                                                       ('dinov2', at_e2))}
    return {'denominator_reconciliation': recon, 'associations': assoc, 'F8_cross_backbone_within_frame': f8,
            'low_mag_coarse_topology': lowmag,
            'methods': {'a_pooled_frame_clustered': 'pooled site median difference, random-intercept LMM by frame '
                                                    '(TEM: overlap cluster), leave-one-group-out range, frame-level '
                                                    'Spearman (group fraction vs frame median) with frame permutation',
                        'b_within_frame': 'per-frame median difference in informative frames, cluster bootstrap CI, '
                                          'sign-flip permutation (exact for n <= 16), Wilcoxon, MDE (80% power), '
                                          'post-hoc power, leave-one-frame-out range',
                        'F2': 'STABLE if >= 75% of informative frames share the pooled sign and the leave-one-frame-out '
                              'within-frame mean never crosses 0',
                        'F3': 'within-frame mean difference has the same sign in low- and high-frame-MAD halves',
                        'ultrastructure_class_caveat': 'ultrastructure_class is assigned from the same intensity profile '
                                                       'as the contrast features, so class-contrast associations are '
                                                       'partly definitional'}}


# ================================================================================================ recap / notes ==
def recap_f1_f2(data: Mapping[str, Any]) -> dict[str, Any]:
    s = data['f2_summary']
    f1v = s['f1_verified']
    c = s['dual_backbone_concordance']
    return {'f1_commit': F1_COMMIT, 'f2_commit': F2_COMMIT,
            'f1_gpu_parity_gate_status': f1v['gpu_parity_gate']['status'],
            'f1_gpu_parity_interpretation': f1v.get('gpu_parity_interpretation'),
            'f1_adapter_custody_n_staged_ok': f1v['adapter_custody']['n_staged_ok'],
            'f1_base_weight_bytes_redistributed': f1v['adapter_custody']['base_weight_bytes_redistributed'],
            'f2_n_images': s['n_images'], 'f2_n_tem': s['n_tem'], 'f2_n_sbfsem': s['n_sbfsem'],
            'f2_sbfsem_threshold_lock': s['sbfsem_threshold_lock'],
            'f2_tem_high_mag_spatial_site_concordance': {
                k: c['tem_high_mag_28']['spatial_site_concordance'][k]
                for k in ('n_matched_pairs', 'matched_share_of_emdino', 'matched_share_of_dinov2',
                          'site_class_agreement', 'ultrastructure_class_agreement')},
            'f2_m_dual_vs_m_grazing_verdict': c['tem_high_mag_28']['m_dual_vs_m_grazing']['verdict'],
            'f2_sbfsem_alignment_verdict': c['sbfsem_alignment_check']['verdict'],
            'f2_sam2_q015_headline': {k: f1v['sbfsem_emdino_sam2_headlines']['emdino_sam2_chained_q015'][k]
                                      for k in ('inter_slice_cl_f1_50nm', 'inter_slice_iou', 'persist_ge3_slices',
                                                'apparent_width_3d_normal_median_nm_50nm_pitch',
                                                'apparent_width_3d_normal_median_nm_70nm_pitch')}}


def remediation_matrix() -> dict[str, Any]:
    return {
        'B1': {'audit19_critique': 'RD-M5c numbers rest on a git-ignored runner and receipts; the tracked test skips '
                                   'when the JSON is absent and checks literals; pre-registration and zero sealed reads '
                                   'are not provable from tracked history',
               'fix': 'tracked zero-Torch runner, summary + read ledger with SHA-256 sidecars, pre/post verification '
                      'of the 12 protocol upstream hashes and the 4 frozen DEC-41f receipts, non-skipping field-level '
                      'tests with tamper rejection',
               'json_key_paths': ['upstream_verification_pre', 'upstream_verification_post', 'read_ledger_sha256',
                                  'n_reserved_frames_read', 'n_fold_locked_read', 'os80_iib_05_read'],
               'status': 'REMEDIATED (inputs are git-ignored F2 caches; a clean clone verifies receipts and fields, '
                         'not a full rerun)'},
        'B2': {'audit19_critique': 'length-scale "law" contradicted by its own table; 4.19 nm/px tier omitted; '
                                   'xi_1/e used selectively; 21-pair permutation pseudo-replicated; tau_densa r_adj ~ '
                                   'r_far overstated; short scales near the estimator floor',
               'fix': 'xi_50 and xi_1/e on every row for all four TEM tiers and every SBF-SEM arm (censored rows kept '
                      'with null + status, floor flags); F1 Kruskal-Wallis / Spearman per backbone; exact 5,040-ordering '
                      'slice test with cyclic shifts, jackknife CIs and matched-count control; F8 on four arms',
               'json_key_paths': ['B2_scale_resolution.acf.rows', 'B2_scale_resolution.acf.F1_pixel_tier_invariance',
                                  'B2_scale_resolution.acf.F8_cross_backbone_acf', 'B2_scale_resolution.axial.arms'],
               'status': 'REMEDIATED (descriptive length-scale ordering only; see per-feature verdicts)'},
        'B3': {'audit19_critique': 'rank-locked cross-modality gate missed; SBF-SEM PC1 fails F7; modes partly built '
                                   'from coupled contour features; no congruence null; overlapping windows and missing '
                                   'sites unquantified',
               'fix': '1 um windows at 50% and 0% overlap, strict F7 < 0.10 on TEM and SBF-SEM with grouped CV, '
                      'profile-only ablation, B = 500 feature-label and within-column nulls, missing-site bias',
               'json_key_paths': ['B3_latent_modes.F7_gate', 'B3_latent_modes.comparisons',
                                  'B3_latent_modes.datasets'],
               'status': 'REMEDIATED (gate verdicts reported as measured)'},
        'B4': {'audit19_critique': 'uncertainty enrichment near-tautological; circular shifts ignore endpoint status; '
                                   'n = 9 bounded signal selection-prone',
               'fix': 'QC uncertainty triage framing, circular-shift and endpoint-matched nulls with endpoint bias, '
                      'z+-1 selection and contour-coupling diagnostics, metadata-free zoomed crops',
               'json_key_paths': ['B4_discontinuity_triage.bulk_qc_uncertainty_triage',
                                  'B4_discontinuity_triage.exploratory_3d_bounded_candidate_openings',
                                  'B4_discontinuity_triage.crops'],
               'status': 'REMEDIATED (exploratory candidates only)'},
        'B5': {'audit19_critique': 'within-frame null over-interpreted as a between-frame reversal; denominator 25 '
                                   'fits neither 28 frames nor 24 clusters; pooled and within-frame estimands differ',
               'fix': 'explicit denominator reconciliation (26/8/34, 28/6, 35/41, 24 clusters, site counts per '
                      'backbone), pooled + LMM + frame permutation and within-frame tests with MDE / power; null framed '
                      'as did not replicate within-frame',
               'json_key_paths': ['B5_ultrastructural_taxonomy.denominator_reconciliation',
                                  'B5_ultrastructural_taxonomy.associations',
                                  'B5_ultrastructural_taxonomy.F8_cross_backbone_within_frame'],
               'status': 'REMEDIATED'}}


def fmt(v: Any, nd: int = 3) -> str:
    if v is None:
        return 'null'
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not math.isfinite(f):
        return 'null'
    return f'{f:.{nd}g}' if abs(f) < 1e-3 and f != 0 else f'{f:.{nd}f}'


def notes_md(S: Mapping[str, Any]) -> str:
    L: list[str] = []
    a = L.append
    rc = S['f1_f2_recap']
    a('# DEC-41f EM-DINO v2: Stages F1, F2 and F3 (Challenge 1.11)')
    a('')
    a('Every number here is **dev only, single specimen Os80_IIb** (B-8). The SBF-SEM Z-pitch is an unresolved dual '
      '`{50, 70}` nm, every width is an apparent 2D width under the DEC-39 ceiling, and `H1-2b = UNRESOLVED (0/8 '
      'reserved)`. Stage F1 GPU parity is `' + rc['f1_gpu_parity_gate_status'] + '`. Every negative or inconclusive '
      'falsifier (F1, F2, F3, F7, F8) is listed as measured. **Stage F4 blind dual-family review is pending: Round 1 '
      'review has not yet run.**')
    a('')
    a('## Provenance')
    a('')
    a(f'- Pre-registration: `protocol_freeze.json` (commit `{FREEZE_COMMIT[:7]}`, SHA-256 `{PINNED["protocol_freeze.json"][:16]}...`).')
    a(f'- Stage F1: commit `{F1_COMMIT[:7]}`, `f1_custody_parity.json`. Stage F2: commit `{F2_COMMIT[:7]}`, '
      '`summary_f1_f2_atlas.json` + `atlas_frames_emdino.csv`.')
    a('- Stage F3: `scripts/bm_1_11_biomedical_patterns.py` (CPU only, 0.0 GPU-h, seed 2026, no torch / omniem / PIL / '
      'matplotlib / sklearn import). It writes `summary_f3_patterns.json`, `read_ledger.json` (+ `.sha256`), this file '
      'and git-ignored crops under `runs/1_11_rd/emdino_v2/figures/`.')
    up = S['upstream_verification_post']
    led = S['read_ledger_summary']
    a(f'- Upstream verification: {up["n_repo_upstream"]} protocol upstream hashes + 4 frozen DEC-41f receipts and '
      f'sidecars match before and after the run (`all_match = {S["upstream_verification_pre"]["all_match"]} / '
      f'{up["all_match"]}`).')
    a(f'- Read ledger: {led["n_files"]} files opened (relative repo paths + SHA-256); reserved frames read = '
      f'{led["n_reserved_frames_read"]}, fold-locked read = {led["n_fold_locked_read"]}, Os80_IIb_05 read = '
      f'{led["os80_iib_05_read"]}, refused requests = {len(led["refused_requests"])}.')
    a('')
    a('## Stage F1 and F2 recap')
    a('')
    a(f'- F1: {rc["f1_adapter_custody_n_staged_ok"]} / 15 adapters staged clean, base-weight bytes redistributed = '
      f'{rc["f1_base_weight_bytes_redistributed"]}; GPU parity gate `{rc["f1_gpu_parity_gate_status"]}` (the '
      '`max_abs_diff < 1e-4` gate is not met; disclosed, not re-run).')
    cc = rc['f2_tem_high_mag_spatial_site_concordance']
    a(f'- F2: {rc["f2_n_images"]}-image atlas ({rc["f2_n_tem"]} TEM + {rc["f2_n_sbfsem"]} SBF-SEM); SBF-SEM locked '
      f'primary `{rc["f2_sbfsem_threshold_lock"]["locked_primary"]}`, secondary '
      f'`{rc["f2_sbfsem_threshold_lock"]["secondary"]}`. High-mag TEM EM-DINO vs DINOv2-base: '
      f'{cc["n_matched_pairs"]} matched sites, site-class agreement {fmt(cc["site_class_agreement"])}, '
      f'ultrastructure-class agreement {fmt(cc["ultrastructure_class_agreement"])}; '
      f'M_dual vs M_grazing: {rc["f2_m_dual_vs_m_grazing_verdict"]}; alignment {rc["f2_sbfsem_alignment_verdict"]}.')
    hs = rc['f2_sam2_q015_headline']
    a(f'- EM-DINO + SAM 2.1 q015: inter-slice clF1@50 {fmt(hs["inter_slice_cl_f1_50nm"])}, IoU '
      f'{fmt(hs["inter_slice_iou"])}, persistence >= 3 slices {fmt(hs["persist_ge3_slices"])}, apparent 3D-normal '
      f'width {fmt(hs["apparent_width_3d_normal_median_nm_50nm_pitch"], 1)} / '
      f'{fmt(hs["apparent_width_3d_normal_median_nm_70nm_pitch"], 1)} nm at 50 / 70 nm pitch (apparent, diagnostic).')
    a('')
    a('## Audit #19 remediation matrix')
    a('')
    a('| Blocker | Audit #19 critique | F3 fix | JSON key paths | Status |')
    a('| --- | --- | --- | --- | --- |')
    for k, v in S['audit19_remediation_matrix'].items():
        a(f'| {k} | {v["audit19_critique"]} | {v["fix"]} | ' + ', '.join(f'`{p}`' for p in v['json_key_paths'])
          + f' | {v["status"]} |')
    a('')
    a('## Falsifier summary (F3)')
    a('')
    a('| Falsifier | Scope | Result |')
    a('| --- | --- | --- |')
    for row in S['falsifier_summary']:
        a(f'| {row["falsifier"]} | {row["scope"]} | {row["result"]} |')
    a('')
    # B2
    acf = S['B2_scale_resolution']['acf']
    a('## B2: along-contour length scales (every row, both xi)')
    a('')
    a('Per-frame rank-normal values, symmetric pooled autocorrelation over same-run site pairs, 10 nm bins to 600 nm. '
      '`null` = censored (r never fell below the threshold within 600 nm); `floor` = xi_50 <= 2 x site step.')
    a('')
    a('| Modality | Arm | Tier (nm/px) | n | Feature | xi_50 (nm) | xi_1/e (nm) | xi_50 status | xi_1/e status | Floor |')
    a('| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |')
    for r in acf['rows']:
        a(f'| {r["modality"]} | {r["backbone_arm"]} | {r["tier_nm_per_px"]} | {r["n_frames"]} | {r["feature"]} | '
          f'{fmt(r["xi_50_nm"], 1)} | {fmt(r["xi_1/e_nm"], 1)} | {r["xi_50_status"]} | {r["xi_1/e_status"]} | '
          f'{"yes" if r["xi_50_at_or_below_floor"] else "no"} |')
    a('')
    a('**F1 pixel-tier invariance** (per-frame xi_50; Kruskal-Wallis over tiers and Spearman vs pixel size, Holm over '
      'features):')
    a('')
    a('| Backbone | Feature | KW p | Spearman rho | Spearman p | Holm p | Tier spread (3.38/4.19/5.51) | F1 |')
    a('| --- | --- | --- | --- | --- | --- | --- | --- |')
    for bb, tests in acf['F1_pixel_tier_invariance']['tests'].items():
        for k, t in tests.items():
            a(f'| {bb} | {k} | {fmt(t["kruskal_wallis_p"])} | {fmt(t["spearman_rho_vs_pixel_size"])} | '
              f'{fmt(t["spearman_p"])} | {fmt(t["holm_p_min_of_two_tests"])} | '
              f'{fmt(t["pooled_tier_spread_ratio_3.38_4.19_5.51"], 2)} | {t["F1_status"].split(" (")[0]} |')
    a('')
    a(f'F8 (xi): {acf["F8_cross_backbone_acf"]["n_replicated"]} / {acf["F8_cross_backbone_acf"]["n_features"]} '
      'features replicated (criterion: ' + acf['F8_cross_backbone_acf']['criterion'] + ').')
    a('')
    ax = S['B2_scale_resolution']['axial']
    a('### SBF-SEM axial cross-slice persistence (n = 7 slices of 1 specimen stack)')
    a('')
    a(ax['specimen_disclosure'] + '. Z-pitch {50, 70} nm UNRESOLVED: |dz| = 1 is 50 or 70 nm, |dz| = 6 is 300 or 420 nm.')
    a('')
    a('| Arm | Feature | r_adj | r_far | T | exact p (5,040) | Holm p | matched-count T / p | jackknife 95% CI | Verdict |')
    a('| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |')
    for arm, d in ax['arms'].items():
        for k, f in d['features'].items():
            if not f.get('available'):
                a(f'| {arm} | {k} | - | - | - | - | - | - | - | not available ({f.get("reason")}) |')
                continue
            t, mc = f['exact_tests'], f['matched_count_control']['exact_tests']
            ci = t['jackknife_95ci']
            a(f'| {arm} | {k} | {fmt(f["r_adj"])} | {fmt(f["r_far"])} | {fmt(t["T_adj_minus_far"])} | '
              f'{fmt(t["p_exact_5040_one_sided_T_ge"])} | {fmt(f["holm_p_one_sided"])} | '
              f'{fmt(mc["T_adj_minus_far"])} / {fmt(mc["p_exact_5040_one_sided_T_ge"])} | '
              f'[{fmt(ci[0])}, {fmt(ci[1])}] | {f["verdict"]} |')
    a('')
    a('Matched fraction by |dz| (n_matched / min(n_a, n_b)): ' + '; '.join(
        f'{arm}: ' + ', '.join(f'{k} = {fmt(v)}' for k, v in d['matched_fraction_by_abs_dz'].items())
        for arm, d in ax['arms'].items()) + '.')
    a('')
    a('Candid notes: ' + ' '.join(S['B2_scale_resolution']['candid_notes']))
    a('')
    # B3
    b3_ = S['B3_latent_modes']
    a('## B3: latent morphometric modes (1 um windows)')
    a('')
    g = b3_['F7_gate']
    a(f'**F7 gate (strict < 0.10, TEM and SBF-SEM): {g["verdict"]}**' + (
        f' (failing: {", ".join(g["failing_datasets"])})' if g['failing_datasets'] else '') + '.')
    a('')
    a('| Dataset | windows 50% / 0% | EVR PC1 / PC2 | F7 max CV R2 (50%) | F7 (0%) | F7 4D profile-only | F2 PC1 p05 | '
      'non-overlap subspace cos |')
    a('| --- | --- | --- | --- | --- | --- | --- | --- |')
    for name, d in b3_['datasets'].items():
        full = d['full_7d']
        ev = full['loadings_50pct_overlap']['explained_variance_ratio']
        al = full['nonoverlap_vs_overlap_alignment']
        a(f'| {name} | {d["n_windows_50pct"]} / {d["n_windows_0pct"]} | {fmt(ev[0])} / {fmt(ev[1])} | '
          f'{fmt(full["F7_50pct_overlap"]["max_cv_r2"])} | {fmt(full["F7_0pct_overlap"]["max_cv_r2"])} | '
          f'{fmt(d["profile_only_4d"]["F7_50pct_overlap"]["max_cv_r2"])} | '
          f'{fmt(full["F2_stability"]["pc1"]["p05"])} | [{fmt(al["cos_theta_1"])}, {fmt(al["cos_theta_2"])}] |')
    a('')
    drv = []
    for name, d in b3_['datasets'].items():
        f7_ = d['full_7d']['F7_50pct_overlap']
        top = max(f7_['single_nuisance_cv_r2'].items(), key=lambda kv: max(kv[1]['cv_r2_pc1'], kv[1]['cv_r2_pc2']))
        noz = f7_['diagnostic_without_qa_z_thick']
        drv.append(f'{name}: strongest single nuisance {top[0]} (PC1 {fmt(top[1]["cv_r2_pc1"])}, PC2 '
                   f'{fmt(top[1]["cv_r2_pc2"])}); without qa_z_thick PC1 / PC2 = {fmt(noz["cv_r2_pc1"])} / '
                   f'{fmt(noz["cv_r2_pc2"])}')
    a('F7 drivers (diagnostic only; the gate uses the full set): ' + '; '.join(drv) + '.')
    a('')
    a('Congruence vs B = 500 feature-permuted nulls (empirical p for cos theta_1 / cos theta_2 under the '
      'feature-label and within-column nulls):')
    a('')
    a('| Comparison | Features | cos theta_1 | cos theta_2 | Tucker PC1 | Tucker PC2 | p (label) | p (column) | '
      'Rank-locked | 2D subspace |')
    a('| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |')
    for cname, d in b3_['comparisons'].items():
        for fs, c in d.items():
            o, n = c['observed'], c['nulls']
            a(f'| {cname} | {fs} | {fmt(o["cos_theta_1"])} | {fmt(o["cos_theta_2"])} | {fmt(o["tucker_pc1"])} | '
              f'{fmt(o["tucker_pc2"])} | {fmt(n["feature_label_permutation"]["cos_theta_1"]["empirical_p"])} / '
              f'{fmt(n["feature_label_permutation"]["cos_theta_2"]["empirical_p"])} | '
              f'{fmt(n["within_column_row_permutation"]["cos_theta_1"]["empirical_p"])} / '
              f'{fmt(n["within_column_row_permutation"]["cos_theta_2"]["empirical_p"])} | '
              f'{c["rank_locked_pc1_pc2_tucker_ge_0.85"]} | '
              f'{"exceeds both nulls (exploratory)" if c["subspace_2d_exceeds_both_nulls"] else "not above both nulls"} |')
    a('')
    a(b3_['rank_locked_gate_note'] + '. Missing sites: ' + '; '.join(
        f'{n}: {fmt(d["site_missing_bias"]["flank_nonfinite_fraction"])} of BM sites lack a finite flank asymmetry'
        for n, d in b3_['datasets'].items()) + '.')
    a('')
    # B4
    b4_ = S['B4_discontinuity_triage']
    a('## B4: discontinuity QC uncertainty triage and exploratory 3D-bounded candidate openings')
    a('')
    a('Bulk `G_unresolved_other` gaps (QC uncertainty triage; gaps are segmentation dropouts by definition):')
    a('')
    a('| Arm | gaps | Feature | observed | circular-shift z | endpoint-matched z | endpoint bias |')
    a('| --- | --- | --- | --- | --- | --- | --- |')
    for arm, d in b4_['bulk_qc_uncertainty_triage']['arms'].items():
        for k, f in d['features'].items():
            if not f.get('observed_gap_window_mean') and not f.get('available', True):
                a(f'| {arm} | {d["n_gaps_anchored"]} | {k} | not available | - | - | - |')
                continue
            a(f'| {arm} | {d["n_gaps_anchored"]} | {k} | {fmt(f["observed_gap_window_mean"])} | '
              f'{fmt(f["circular_shift"]["z"], 2)} | {fmt(f["endpoint_matched"]["z"], 2)} | '
              f'{fmt(f["endpoint_bias_endpoint_minus_all_sites"])} |')
    a('')
    ex = b4_['exploratory_3d_bounded_candidate_openings']
    a('Exploratory 3D-bounded candidate openings (`G_unresolved_other`, closed on z-1 and z+1; unverified):')
    a('')
    a('| Arm | 3d_bounded_opening | multi_slice_gap | single_slice_or_edge | interior gaps analysed |')
    a('| --- | --- | --- | --- | --- |')
    for arm, d in ex['arms'].items():
        c = d['counts']['unresolved_other_counts']
        a(f'| {arm} | {c["3d_bounded_opening"]} | {c["multi_slice_gap"]} | {c["single_slice_or_edge"]} | '
          f'{d["n_interior_unresolved_other_gaps"]} |')
    a('')
    a(ex['protocol_freeze_n_candidates_note'] + '.')
    a('')
    for arm, d in ex['arms'].items():
        a(f'- {arm}: z+-1 selection: {d["z_pm1_flank_selection_bias"]}. Contour coupling: {d["contour_coupling"]}.')
    cr = b4_['crops']
    a('')
    a(f'Crops: {cr["n_crops"]} metadata-free `z-1 | z | z+1` triptychs ({CROP_PX} x {CROP_PX} px per panel = '
      f'{CROP_PX * SBF_PX_NM / 1000:.3f} um) of the top EM-DINO + SAM 2.1 candidates, all `public_export.check_png` '
      f'clean = {all(c["check_png_ok"] for c in cr["crops"])}; 0 reserved TEM frames opened.')
    a('')
    # B5
    b5_ = S['B5_ultrastructural_taxonomy']
    rec = b5_['denominator_reconciliation']
    a('## B5: ultrastructural taxonomy and dual-lamina topology')
    a('')
    a(f'Denominators: {rec["tem_unlabelled_pool"]} unlabelled pool + {rec["tem_dev_cv"]} dev CV = '
      f'{rec["tem_all_legal"]} legal TEM; {rec["tem_high_mag_le_7.35"]} high-mag + {rec["tem_low_mag_gt_10.0"]} '
      f'low-mag = {rec["tem_all_legal"]}; {rec["measurable_tier_images"]} measurable-tier images '
      f'(+ {rec["tem_low_mag_gt_10.0"]} low-mag) = {rec["full_atlas_images"]} atlas images; '
      f'{rec["tem_high_mag_overlap_clusters"]} high-mag overlap clusters. Low-mag scope: ' + rec['low_mag_scope'] +
      '. ' + rec['junction_density_disclosure'] + '.')
    a('')
    a('| Backbone / scope | sites | BM sites | tau_densa valid | split-paired | fused-single | junctions / 10 um |')
    a('| --- | --- | --- | --- | --- | --- | --- |')
    for bb in ('emdino', 'dinov2'):
        t = rec['site_counts'][bb]['tem_high_mag_28']
        a(f'| {bb} TEM high-mag 28 | {t["n_sites"]} | {t["n_bm_sites"]} | {t["n_tau_densa_valid_sites"]} | '
          f'{t["n_split_paired_sites"]} | {t["n_fused_single_sites"]} | {fmt(t["pooled_junction_density_per_10um"])} |')
    for arm, t in rec['site_counts']['sbfsem'].items():
        a(f'| {arm} SBF-SEM 7 | {t["n_sites"]} | {t["n_bm_sites"]} | {t["n_tau_densa_valid_sites"]} | '
          f'{t["n_split_paired_sites"]} | {t["n_fused_single_sites"]} | {fmt(t["pooled_junction_density_per_10um"])} |')
    a('')
    a('| Scope | Endpoint | pooled diff | LMM beta (p) | within-frame mean diff [95% CI] | n frames | same sign | '
      'Holm p | MDE | F2 | F3 | Framing |')
    a('| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |')
    for sname, res in b5_['associations'].items():
        for ename, e in res.items():
            if 'within_frame' not in e:
                continue
            w = e['within_frame']
            if 'mean_within_frame_diff' not in w:
                a(f'| {sname} | {ename} | {fmt(e.get("pooled_median_diff"))} | - | - | {w["n_informative_frames"]} | '
                  '- | - | - | - | - | too few informative frames |')
                continue
            lm_ = e['lmm_random_intercept_by_frame']
            ci = w['cluster_bootstrap_95ci']
            a(f'| {sname} | {ename} | {fmt(e["pooled_median_diff"])} | {fmt(lm_.get("beta"))} '
              f'({fmt(lm_.get("p_normal"))}) | {fmt(w["mean_within_frame_diff"])} [{fmt(ci[0])}, {fmt(ci[1])}] | '
              f'{w["n_informative_frames"]} | {fmt(w["fraction_frames_same_sign_as_pooled"])} | '
              f'{fmt(w["holm_sign_flip_p"])} | {fmt(w["mde_80pct_power_alpha_0.05"])} | '
              f'{w["F2_cross_frame_stability"]} | {w["F3_contrast_invariance"]} | {w["framing"]} |')
    a('')
    f8 = b5_['F8_cross_backbone_within_frame']
    a('F8 (within-frame sign agreement EM-DINO vs DINOv2-base): ' + '; '.join(
        f'{m}: {d["n_same_sign"]} / {d["n_endpoints"]}' for m, d in f8.items()) + '. ' +
      b5_['methods']['ultrastructure_class_caveat'] + '.')
    a('')
    a('## Honesty disclosures (R-5, B-7, B-8)')
    a('')
    for h in S['honesty']:
        a(f'- {h}')
    a('- Stage F4 blind dual-family review is pending: Round 1 review has not yet run.')
    a('')
    return '\n'.join(L) + '\n'


def falsifier_summary(S: Mapping[str, Any]) -> list[dict[str, str]]:
    acf = S['B2_scale_resolution']['acf']
    b3_ = S['B3_latent_modes']
    b5_ = S['B5_ultrastructural_taxonomy']
    out = [{'falsifier': 'F1', 'scope': 'B2 TEM xi_50 vs pixel tier (EM-DINO)',
            'result': acf['F1_pixel_tier_invariance']['verdict_emdino']}]
    st = []
    for sname, res in b5_['associations'].items():
        for e in res.values():
            w = e.get('within_frame', {})
            if 'F2_cross_frame_stability' in w:
                st.append(w['F2_cross_frame_stability'])
    out.append({'falsifier': 'F2', 'scope': 'B5 within-frame endpoints (all scopes)',
                'result': f'{st.count("STABLE")} / {len(st)} endpoint x scope combinations STABLE'})
    tem_pc1 = b3_['datasets']['tem_emdino']['full_7d']['F2_stability']['pc1']['p05']
    out.append({'falsifier': 'F2', 'scope': 'B3 TEM EM-DINO PC1 overlap-cluster bootstrap',
                'result': f'p05 |Tucker| = {fmt(tem_pc1)}'})
    s3 = []
    for res in b5_['associations'].values():
        for e in res.values():
            w = e.get('within_frame', {})
            if 'F3_contrast_invariance' in w:
                s3.append(w['F3_contrast_invariance'])
    out.append({'falsifier': 'F3', 'scope': 'B5 within-frame effects across frame-MAD halves',
                'result': f'{s3.count("SAME_SIGN")} / {len(s3)} SAME_SIGN'})
    out.append({'falsifier': 'F7', 'scope': 'B3 strict CV R2 < 0.10 on TEM and SBF-SEM',
                'result': b3_['F7_gate']['verdict'] + (f' ({", ".join(b3_["F7_gate"]["failing_datasets"])})'
                                                       if b3_['F7_gate']['failing_datasets'] else '')})
    f8a = acf['F8_cross_backbone_acf']
    out.append({'falsifier': 'F8', 'scope': 'B2 xi_50 EM-DINO vs DINOv2-base',
                'result': f'{f8a["n_replicated"]} / {f8a["n_features"]} features REPLICATED'})
    for c in ('F8_TEM_emdino_vs_TEM_dinov2', 'F8_SBF_emdino_nnpu_q015_vs_SBF_dinov2'):
        cc = b3_['comparisons'][c]['full_7d']
        out.append({'falsifier': 'F8', 'scope': f'B3 {c}',
                    'result': f'rank-locked {cc["rank_locked_pc1_pc2_tucker_ge_0.85"]}; 2D subspace '
                              + ('above both nulls' if cc['subspace_2d_exceeds_both_nulls'] else 'not above both nulls')})
    for m, d in b5_['F8_cross_backbone_within_frame'].items():
        out.append({'falsifier': 'F8', 'scope': f'B5 {m} within-frame sign agreement',
                    'result': f'{d["n_same_sign"]} / {d["n_endpoints"]} endpoints same sign'})
    return out


def candid_axial_notes(ax: Mapping[str, Any], acf: Mapping[str, Any]) -> list[str]:
    notes = []
    for arm, d in ax['arms'].items():
        t = d['features'].get('tau_densa_nm', {})
        if t.get('available'):
            notes.append(f'{arm}: tau_densa r_adj = {fmt(t["r_adj"])} vs r_far = {fmt(t["r_far"])} '
                         f'(exact p = {fmt(t["exact_tests"]["p_exact_5040_one_sided_T_ge"])}); no sharp axial drop is '
                         'claimed and nonzero far-slice correlation is not evidence of zero cross-slice coupling.')
        c = d['lamina_rara_vs_normalized_contrast']
        x_lr = next((r['xi_50_nm'] for r in acf['rows'] if r['backbone_arm'] == arm
                     and r['feature'] == 'lamina_rara_contrast'), None)
        x_nc = next((r['xi_50_nm'] for r in acf['rows'] if r['backbone_arm'] == arm
                     and r['feature'] == 'normalized_contrast'), None)
        consistent = None
        if None not in (x_lr, x_nc, c['lamina_rara_T'], c['normalized_contrast_T']):
            consistent = (x_lr > x_nc) == (c['lamina_rara_T'] > c['normalized_contrast_T'])
        notes.append(f'{arm}: lamina_rara xi_50 {fmt(x_lr, 1)} nm with axial T {fmt(c["lamina_rara_T"])} '
                     f'(p {fmt(c["lamina_rara_p"])}) vs normalized_contrast xi_50 {fmt(x_nc, 1)} nm with T '
                     f'{fmt(c["normalized_contrast_T"])} (p {fmt(c["normalized_contrast_p"])}); in-plane length '
                     'ordering and axial persistence ordering are ' +
                     ('consistent' if consistent else 'NOT consistent (contradiction reported, not resolved)'
                      if consistent is not None else 'not comparable') + '.')
    return notes


# ================================================================================================ main ==
def strip_private(o: Any) -> Any:
    if isinstance(o, dict):
        return {k: strip_private(v) for k, v in o.items() if not str(k).startswith('_')}
    if isinstance(o, list):
        return [strip_private(v) for v in o]
    return o


def scan_outputs(paths: Sequence[str]) -> dict[str, Any]:
    try:                                     # F4 export hygiene: public_export is workbench-only
        from mic_agent import public_export as pe
    except ImportError:
        pe = None
    if pe is None:
        raise SystemExit('this audit step needs the workbench-only mic_agent.public_export module '
                         '(not shipped in the public kit; the committed receipts are checked by '
                         'scripts/bm_1_11_replay.py)')
    out = {'findings': []}
    hits = []
    for p in paths:
        pe._scan_path(p, out)
        data = (REPO / p).read_bytes()
        pe._scan_content(p, data, out)
        txt = data.decode('utf-8', 'replace')
        hits += [(p, m) for m in HOST_MARKERS if m in txt]
    return {'n_findings': len(out['findings']), 'host_marker_hits': [f'{p}:{m}' for p, m in hits]}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description='DEC-41f Stage F3: Audit-#19-remediated biomedical pattern discovery '
                                             '(CPU only, 0.0 GPU-h, zero torch / omniem / PIL import).')
    ap.add_argument('--seed', type=int, default=SEED, help='random seed (default 2026)')
    ap.add_argument('--no-crops', action='store_true', help='skip the zoomed SBF-SEM crops (smoke runs only)')
    ap.add_argument('--out-dir', default=OUT_DIR_REL, help='output folder relative to the repo (default DEC-41f)')
    ap.add_argument('--r2', action='store_true',
                    help='DEC-41f.1 Round-2 receipts (the only mode: the 6 Round-1 receipts are frozen and never '
                         'rewritten; writes summary_f3_patterns_r2 / read_ledger_r2 / f1_parity_addendum_r2 (+ .sha256) '
                         'and NOTES.md + NOTES.sha256; crops are recomputed in memory and compared, never rewritten)')
    return ap


# ================================================================================================ DEC-41f.1 R2 ==
# Round-1 blind dual-family review (gpt-6.3-astra + claude-fable-5-2, both REQUEST_CHANGES) remediation. Every R1
# receipt stays byte-identical; this runner now writes only the additive R2 receipts below.
DECISION_R2 = 'DEC-41f.1'
SCHEMA_R2 = 'dec41f_f3_patterns/v2_r2'
LEDGER_SCHEMA_R2 = 'dec41f_f3_read_ledger/v2_r2'
ADDENDUM_SCHEMA_R2 = 'dec41f_f1_parity_addendum/v1_r2'
SUMMARY_R2_NAME = 'summary_f3_patterns_r2.json'
LEDGER_R2_NAME = 'read_ledger_r2.json'
ADDENDUM_R2_NAME = 'f1_parity_addendum_r2.json'
NOTES_SHA_NAME = 'NOTES.sha256'
R2_SIDECARS = {SUMMARY_R2_NAME: 'summary_f3_patterns_r2.sha256', LEDGER_R2_NAME: 'read_ledger_r2.sha256',
               ADDENDUM_R2_NAME: 'f1_parity_addendum_r2.sha256', NOTES_NAME: NOTES_SHA_NAME}
PINNED_R1 = {**PINNED,                                         # all 6 Round-1 DEC-41f receipts (never rewritten)
             'summary_f3_patterns.json': 'da876cb70b0ef17e8fd89e42e0500e9d5926138cd6ffb708288ac21c7bad8811',
             'read_ledger.json': 'bcdc236c74a4f05fc036cfa15ec9b37c0d2d6a10fb798a256132224dadd29dd3'}
SIDECARS_R1 = {**SIDECARS, 'summary_f3_patterns.sha256': 'summary_f3_patterns.json',
               'read_ledger.sha256': 'read_ledger.json'}
FROZEN_R1_NAMES = frozenset(PINNED_R1) | frozenset(SIDECARS_R1)
F1_GPU_LEDGER_REL = 'runs/1_11_rd/dec41f_gpu_ledger.json'
MODEL_CARD_REL = 'runs/1_11_rd/emdino_v2/release_adapters/MODEL_CARD_v2.md'
SHA256SUMS_REL = 'runs/1_11_rd/emdino_v2/release_adapters/SHA256SUMS.txt'
REVIEW_R1_REL = ('runs/1_11_rd/reviews/dec41f_r1_gpt63.md', 'runs/1_11_rd/reviews/dec41f_r1_fable52.md')
CHRONOLOGY_JST = {'protocol_freeze_commit_5562dd4': '2026-12-17 15:04:07',
                  'f1_commit_2a974b4_first_tracked_loader_and_runner': '2026-12-17 15:46:55',
                  'f2_commit_94259f7': '2026-12-17 16:05:42', 'f3_commit_0598fb1': '2026-12-17 16:31:16'}
SLICE_BOOT_B = 1000
SLICE_BOOT_SEED_TAG = 411                     # bootstrap draws use default_rng([seed, 411, arm_index]) (not the main rng)
PAIR_INDEX7 = np.full((7, 7), -1, np.int64)
for _q, (_i, _j) in enumerate(PAIRS7):
    PAIR_INDEX7[_i, _j] = PAIR_INDEX7[_j, _i] = _q
CYCLIC_FLOOR = 2 / 14
EXPL_EXCL = 'exploratory_unrestricted_excess_ci_excludes_zero (frozen cyclic: INCONCLUSIVE, p_cyc >= 0.143)'
EXPL_SUGG = 'suggestive_unrestricted_ci_includes_zero (frozen cyclic: INCONCLUSIVE, p_cyc >= 0.143)'
EXPL_NONE = 'not_detected (frozen cyclic: INCONCLUSIVE)'
R2_COMMANDS = (
    '~/.venvs/mic_toolcards/bin/python scripts/bm_1_11_emdino_f1_f2.py --stage f1 --ssd-runs-root <member1 4-fold '
    'run dir> --sam2-runs-root <member1 EM-DINO+SAM2 run dir> --unlabeled-runs-root <member1 unlabelled-inference '
    'run dir> --base-weights <backbone_emdino_v1.pt>   (Stage F1, GPU; not re-run in DEC-41f.1)',
    '~/.venvs/mic_hackathon_3/bin/python scripts/bm_1_11_emdino_f1_f2.py --stage f2 --workers 48 --ssd-runs-root '
    '<member1 4-fold run dir> --sam2-runs-root <member1 EM-DINO+SAM2 run dir> --unlabeled-runs-root <member1 '
    'unlabelled-inference run dir>   (Stage F2, CPU; not re-run in DEC-41f.1)',
    '~/.venvs/mic_hackathon_3/bin/python scripts/bm_1_11_emdino_f1_f2.py --stage card   (DEC-41f.1: MODEL_CARD_v2.md '
    'only, no inference)',
    '~/.venvs/mic_hackathon_3/bin/python scripts/bm_1_11_biomedical_patterns.py --r2   (Stage F3 R2, CPU, 0.0 GPU-h, '
    'seed 2026; writes only the additive R2 receipts and NOTES.md)',
    '~/.venvs/mic_hackathon_3/bin/python -m pytest -q tests/test_1_11_dec41f.py tests/test_workflow_links.py',
    '~/.venvs/mic_toolcards/bin/python -m pytest -q tests/test_1_11_dec41f.py')
ATTRIBUTION_R2 = ('Round-1 blind reviews: gpt-6.3-astra (Codex, read-only) and claude-fable-5-2 (read-only), both '
                  'REQUEST_CHANGES. DEC-41f.1 remediation code, R2 receipts and this file: claude-opus-5-5 (Orca '
                  'worker), CPU only, no external inference provider; uncommitted until coordinator audit. Round 2 '
                  'review: pending.')
HONESTY_R2 = (
    'dev only, single specimen Os80_IIb (B-8): no held-out, fresh, cross-donor or clinical evidence',
    'SBF-SEM Z-pitch {50, 70} nm is UNRESOLVED; every axial statement is reported for both pitches',
    'all widths are apparent 2D / in-plane widths (DEC-39 apparent-width ceiling), never physical thickness truth',
    'H1-2b = UNRESOLVED (0/8 reserved frames read; the sealed prospective pool is untouched)',
    'F1 GPU parity gate: FAIL (historical Round-1 status FAIL_NUMERIC_ONLY preserved verbatim in '
    'f1_custody_parity.json); architectural equivalence of the loader is independently unverified '
    '(f1_parity_addendum_r2.json)',
    'the frozen cyclic / order-preserving axial test is INCONCLUSIVE everywhere (attainable floor 2/14 = 0.143); every '
    'axial detection comes from the unrestricted 5,040-ordering substitute test and is exploratory (DEC-41f.1)',
    'segmentation overlap is scored against rough hand-painted brush annotations only',
    'every negative or inconclusive falsifier (F1, F2, F3, F7, F8) is reported as measured',
)


def r1_subset_mismatches(r1: Any, new: Any, path: str = '', out: list | None = None, limit: int = 20) -> list[str]:
    """Paths where a Round-1 value is not reproduced by the R2 recomputation (R2 may add keys, never change one)."""
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(r1, dict):
        if not isinstance(new, dict):
            out.append(path)
            return out
        for k in sorted(r1):
            if k not in new:
                out.append(f'{path}.{k} (missing)')
            else:
                r1_subset_mismatches(r1[k], new[k], f'{path}.{k}', out, limit)
    elif isinstance(r1, list):
        if not isinstance(new, list) or len(new) != len(r1):
            out.append(f'{path} (length)')
            return out
        for i, (a, b) in enumerate(zip(r1, new)):
            r1_subset_mismatches(a, b, f'{path}[{i}]', out, limit)
    elif r1 != new:
        out.append(path)
    return out


def slice_cluster_bootstrap(r: np.ndarray, draws: np.ndarray) -> dict[str, Any]:
    """Post hoc slice-cluster bootstrap of T_adj_minus_far (DEC-41f.1; NOT the frozen slice-pair bootstrap).

    Each replicate draws 7 slices with replacement (``draws``: (B, 7) slice indices); every pair of draw positions
    whose slices differ contributes the observed r of that slice pair with its true |dz| (multiplicity kept), and
    T = mean(r | |dz| = 1) - mean(r | |dz| >= 2). Replicates without an adjacent or a far pair are degenerate."""
    a, b = draws[:, PAIRS7[:, 0]], draws[:, PAIRS7[:, 1]]
    q = PAIR_INDEX7[a, b]
    val = np.where(q >= 0, r[np.where(q >= 0, q, 0)], np.nan)
    ok = (q >= 0) & np.isfinite(val)
    dz = np.abs(a - b)
    adj, far = ok & (dz == 1), ok & (dz >= 2)
    vv = np.where(ok, val, 0.0)
    with np.errstate(invalid='ignore', divide='ignore'):
        T = (adj * vv).sum(1) / adj.sum(1) - (far * vv).sum(1) / far.sum(1)
    fin = np.isfinite(T)
    Tf = T[fin]
    lo, hi = (np.percentile(Tf, [2.5, 97.5]) if Tf.size else (np.nan, np.nan))
    return {'B': int(len(draws)), 'n_valid_replicates': int(fin.sum()), 'n_degenerate_replicates': int((~fin).sum()),
            'bootstrap_mean_T': float(Tf.mean()) if Tf.size else None,
            'bootstrap_se_T': float(Tf.std(ddof=1)) if Tf.size > 1 else None,
            'ci95_percentile': [float(lo), float(hi)],
            'label': 'post hoc (DEC-41f.1), not pre-registered; substitutes neither the frozen slice-pair bootstrap nor '
                     'the frozen cyclic test',
            'disclosure': 'n = 7 slices of one stack: a with-replacement draw of 7 slices has few distinct slices, so '
                          'the bootstrap distribution is coarse and discrete; the 21 slice pairs share slices and are '
                          'dependent; resampling slices (clusters) keeps that dependence but cannot remove the n = 7 '
                          'limitation'}


def exploratory_verdict(holm_p: float | None, ci: Sequence[float]) -> str:
    if holm_p is not None and holm_p < 0.05:
        return EXPL_EXCL if ci[0] > 0 else EXPL_SUGG
    return EXPL_NONE


def axial_r2_overlay(ax: dict[str, Any], seed: int) -> dict[str, Any]:
    """Restore the frozen cyclic test as the primary verdict; relabel the 5,040-ordering test as exploratory; add the
    post hoc slice-cluster bootstrap. R1 verdict strings are kept verbatim under ``r1_verdict_superseded``."""
    avail = [(arm, k) for arm, d in ax['arms'].items() for k, f in d['features'].items() if f.get('available')]
    n_total = len(avail)
    n_reach = sum(ax['arms'][a]['features'][k]['exact_tests']['p_cyclic_14_one_sided_T_ge'] < 0.05 for a, k in avail)
    if CYCLIC_FLOOR >= 0.05:
        frozen = f'INCONCLUSIVE (attainable_floor={CYCLIC_FLOOR:.4f}; {n_reach}/{n_total} features reach p < 0.05)'
    else:                                                                  # pragma: no cover - n = 7 is fixed
        frozen = f'{n_reach}/{n_total} features reach p < 0.05'
    counts = {EXPL_EXCL: 0, EXPL_SUGG: 0, EXPL_NONE: 0}
    for ai, (arm, d) in enumerate(ax['arms'].items()):
        draws = np.random.default_rng([seed, SLICE_BOOT_SEED_TAG, ai]).integers(0, 7, size=(SLICE_BOOT_B, 7))
        names = [k for k in AXIAL_FEATURES if d['features'][k].get('available')]
        cyc_holm = holm([d['features'][k]['exact_tests']['p_cyclic_14_one_sided_T_ge'] for k in names])
        for k, ch in zip(names, cyc_holm):
            f = d['features'][k]
            t = f['exact_tests']
            f['r1_verdict_superseded'] = f['verdict']
            f['frozen_cyclic_test'] = {
                'role': 'PRIMARY frozen test (protocol_freeze.json axial_test: exact cyclic / order-preserving '
                        'slice-level lag test)',
                'p_cyclic_14_one_sided_T_ge': t['p_cyclic_14_one_sided_T_ge'],
                'p_cyclic_14_two_sided_abs_T': t['p_cyclic_14_two_sided_abs_T'],
                'n_orderings': t['n_cyclic_orderings'], 'attainable_floor': CYCLIC_FLOOR,
                'holm_p_within_arm': ch}
            f['frozen_cyclic_verdict'] = frozen
            f['exploratory_test'] = {
                'label': 'exploratory (unrestricted substitute test, DEC-41f.1 deviation): exact 5,040-ordering '
                         'slice permutation, Holm over available features within the arm',
                'p_exact_5040_one_sided_T_ge': t['p_exact_5040_one_sided_T_ge'], 'holm_p': f['holm_p_one_sided']}
            boot = slice_cluster_bootstrap(np.asarray(f['r_by_pair'], float), draws)
            f['post_hoc_slice_cluster_bootstrap'] = boot
            f['post_hoc_slice_cluster_bootstrap_95ci'] = boot['ci95_percentile']
            ev = exploratory_verdict(f['holm_p_one_sided'], t['jackknife_95ci'])
            f['exploratory_verdict'] = ev
            f['verdict'] = ev
            counts[ev] += 1
    ax['frozen_cyclic_verdict'] = frozen
    ax['n_features_available'] = n_total
    ax['exploratory_verdict_counts'] = {'ci_excludes_zero': counts[EXPL_EXCL], 'suggestive_ci_includes_zero':
                                        counts[EXPL_SUGG], 'not_detected': counts[EXPL_NONE]}
    ax['inference_hierarchy'] = {
        'primary_frozen': 'exact cyclic / reversed slice-ordering test (14 orderings of the 7 ordered slices '
                          '0025..0031); one-sided T_adj_minus_far; lowest attainable p = 2/14 = 0.142857 because the '
                          'identity and its reversal give the same T, so no feature can reach p < 0.05',
        'exploratory': 'exact unrestricted 5,040-ordering slice permutation (Mantel-type) with Holm within arm: '
                       'DEC-41f.1 deviation from the frozen test, reported as exploratory only',
        'intervals': 'leave-one-slice-out jackknife 95% CI (Round 1, kept verbatim) + post hoc slice-cluster bootstrap '
                     '95% CI (B = 1000); the frozen slice-pair bootstrap CIs were not implemented in Round 1',
        'verdict_rule': f'{EXPL_EXCL} if Holm p < 0.05 and jackknife CI lower bound > 0; {EXPL_SUGG} if Holm p < '
                        f'0.05 and the CI includes 0; otherwise {EXPL_NONE}'}
    ax['r1_specimen_disclosure_superseded'] = ax['specimen_disclosure']
    ax['specimen_disclosure'] = ('n = 7 slices of 1 specimen stack (Os80_IIb); the 21 slice pairs share slices and are '
                                 'never treated as independent; the frozen cyclic test (14 orderings) is primary and '
                                 'INCONCLUSIVE; the 5,040-ordering Mantel-type test is exploratory (DEC-41f.1)')
    return ax


def candid_axial_notes_r2(ax: Mapping[str, Any], acf: Mapping[str, Any]) -> list[str]:
    notes = []
    for arm in sorted(ax['arms']):
        d = ax['arms'][arm]
        t = d['features'].get('tau_densa_nm', {})
        if t.get('available'):
            notes.append(f'{arm}: tau_densa r_adj = {fmt(t["r_adj"])} vs r_far = {fmt(t["r_far"])} (p_cyclic = '
                         f'{fmt(t["frozen_cyclic_test"]["p_cyclic_14_one_sided_T_ge"])}, exploratory 5,040 p = '
                         f'{fmt(t["exact_tests"]["p_exact_5040_one_sided_T_ge"])}); no sharp axial drop is claimed and '
                         'nonzero far-slice correlation is not evidence of zero cross-slice coupling.')
        c = d['lamina_rara_vs_normalized_contrast']
        row = {r['feature']: r for r in acf['rows'] if r['backbone_arm'] == arm and r['modality'] == 'sbfsem'}
        lr, nc = row.get('lamina_rara_contrast', {}), row.get('normalized_contrast', {})
        x_lr, x_nc = lr.get('xi_50_nm'), nc.get('xi_50_nm')
        consistent = None
        if None not in (x_lr, x_nc, c['lamina_rara_T'], c['normalized_contrast_T']):
            consistent = (x_lr > x_nc) == (c['lamina_rara_T'] > c['normalized_contrast_T'])
        notes.append(f'{arm}: lamina_rara xi_50 {fmt(x_lr, 1)} nm (estimator floor {fmt(lr.get("estimator_floor_nm"), 1)}'
                     f' nm, at or below floor = {lr.get("xi_50_at_or_below_floor")}) with axial T '
                     f'{fmt(c["lamina_rara_T"])} vs normalized_contrast xi_50 {fmt(x_nc, 1)} nm with T '
                     f'{fmt(c["normalized_contrast_T"])}; in-plane length ordering and axial persistence ordering are '
                     + ('consistent' if consistent else 'NOT consistent (contradiction reported, not resolved)'
                        if consistent is not None else 'not comparable')
                     + '; the lamina_rara xi_50 sits near the estimator floor, so the in-plane ordering is weak.')
    q = ax['arms'].get('dinov2_vfm_nnpu_l8_q015', {}).get('features', {}).get('qa_ensemble_std', {})
    if q.get('available'):
        notes.append('Nuisance persistence: dinov2_vfm_nnpu_l8_q015 qa_ensemble_std (a segmentation-uncertainty '
                     f'variable) shows adjacency excess T = {fmt(q["exact_tests"]["T_adj_minus_far"])}, Holm p = '
                     f'{fmt(q["holm_p_one_sided"])} (exploratory 5,040 test; p_cyclic = '
                     f'{fmt(q["frozen_cyclic_test"]["p_cyclic_14_one_sided_T_ge"])}), so adjacency excess can arise '
                     'from segmentation or registration artefacts rather than biology.')
    disagree = sorted(f'{arm} {k}' for arm, d in ax['arms'].items() for k, f in d['features'].items()
                      if f.get('available') and f['exploratory_verdict'] == EXPL_EXCL
                      and f['post_hoc_slice_cluster_bootstrap_95ci'][0] <= 0)
    n_excl = sum(f.get('exploratory_verdict') == EXPL_EXCL for d in ax['arms'].values() for f in d['features'].values())
    notes.append(f'Interval sensitivity: the post hoc slice-cluster bootstrap 95% CI includes 0 for {len(disagree)} of the '
                 f'{n_excl} rows whose jackknife CI excludes 0' + (f' ({", ".join(disagree)})' if disagree else '')
                 + '; with n = 7 slices both intervals are fragile, and the verdict rule uses the jackknife as '
                   'specified in DEC-41f.1.')
    mf = {a: ax['arms'][a]['matched_fraction_by_abs_dz'] for a in sorted(ax['arms'])}
    em, dv = mf.get('emdino_nnpu_q015'), mf.get('dinov2_vfm_nnpu_l8_q015')
    if em and dv:
        notes.append(f'Registration / matching-selection caveat: the matched fraction falls from {fmt(em["1"], 2)} to '
                     f'{fmt(em["3+"], 2)} (EM-DINO nnPU q015) and from {fmt(dv["1"], 2)} to {fmt(dv["3+"], 2)} '
                     '(DINOv2-base) between |dz| = 1 and |dz| >= 3; the matched-count control equalises n only, not '
                     'which sites survive matching.')
    return notes


def falsifier_summary_r2(S: Mapping[str, Any]) -> list[dict[str, str]]:
    acf = S['B2_scale_resolution']['acf']
    b3_ = S['B3_latent_modes']
    b5_ = S['B5_ultrastructural_taxonomy']
    out = [{'falsifier': 'F1', 'scope': 'B2 TEM xi_50 vs pixel tier (EM-DINO)',
            'result': acf['F1_pixel_tier_invariance']['verdict_emdino']}]
    dv = acf['F1_pixel_tier_invariance']['tests']['dinov2']
    fals = [(k, t) for k, t in sorted(dv.items()) if t['F1_status'].startswith('FALSIFIED')]
    res = ('FALSIFIED for ' + ', '.join(f'{k} (KW p {fmt(t["kruskal_wallis_p"])}, Holm p '
                                        f'{fmt(t["holm_p_min_of_two_tests"])})' for k, t in fals)
           + f'; {len(dv) - len(fals)} / {len(dv)} features NOT_FALSIFIED') if fals else 'NOT_FALSIFIED'
    out.append({'falsifier': 'F1', 'scope': 'B2 TEM xi_50 vs pixel tier (DINOv2-base)', 'result': res})
    st = []
    for sname in sorted(b5_['associations']):
        for _e, e in sorted(b5_['associations'][sname].items()):
            w = e.get('within_frame', {})
            if 'F2_cross_frame_stability' in w:
                st.append(w['F2_cross_frame_stability'])
    out.append({'falsifier': 'F2', 'scope': 'B5 within-frame endpoints (all scopes)',
                'result': f'{st.count("STABLE")} / {len(st)} endpoint x scope combinations STABLE'})
    tem_pc1 = b3_['datasets']['tem_emdino']['full_7d']['F2_stability']['pc1']['p05']
    out.append({'falsifier': 'F2', 'scope': 'B3 TEM EM-DINO PC1 overlap-cluster bootstrap',
                'result': f'p05 |Tucker| = {fmt(tem_pc1)}'})
    s3 = []
    for sname in sorted(b5_['associations']):
        for _e, e in sorted(b5_['associations'][sname].items()):
            w = e.get('within_frame', {})
            if 'F3_contrast_invariance' in w:
                s3.append(w['F3_contrast_invariance'])
    out.append({'falsifier': 'F3', 'scope': 'B5 within-frame effects across frame-MAD halves',
                'result': f'{s3.count("SAME_SIGN")} / {len(s3)} SAME_SIGN'})
    g = b3_['F7_gate']
    out.append({'falsifier': 'F7', 'scope': 'B3 strict CV R2 < 0.10, gated (3 EM-DINO datasets)',
                'result': g['verdict'] + (f' ({", ".join(sorted(g["failing_datasets"]))})' if g['failing_datasets']
                                          else '')})
    allv = g['max_cv_r2_full_7d']
    fails = sorted(n for n, v in allv.items() if v is None or v >= F7_THRESHOLD)
    comp = sorted(n for n in allv if n not in g['applies_to'])
    unav = sorted(n for n, d in b3_['datasets'].items() if d.get('nuisance_unavailable'))
    out.append({'falsifier': 'F7', 'scope': 'B3 strict CV R2 < 0.10, gated + comparator arms (' + ', '.join(comp) + ')',
                'result': f'{len(fails)} / {len(allv)} datasets fail (max CV R2 '
                          + ', '.join(f'{n} {fmt(allv[n])}' for n in sorted(allv)) + '); '
                          + '; '.join(f'{n} scored without {", ".join(b3_["datasets"][n]["nuisance_unavailable"])}'
                                      for n in unav)})
    f8a = acf['F8_cross_backbone_acf']
    lab = 'segmentation-backbone robustness, not independent replication'
    out.append({'falsifier': 'F8', 'scope': f'B2 xi_50 EM-DINO vs DINOv2-base ({lab})',
                'result': f'{f8a["n_replicated"]} / {f8a["n_features"]} features agree (criterion status label '
                          'REPLICATED)'})
    for c in ('F8_SBF_emdino_nnpu_q015_vs_SBF_dinov2', 'F8_TEM_emdino_vs_TEM_dinov2'):
        for fs in ('full_7d', 'profile_only_4d'):
            cc = b3_['comparisons'][c][fs]
            out.append({'falsifier': 'F8', 'scope': f'B3 {c} {fs} ({lab})',
                        'result': f'rank-locked {cc["rank_locked_pc1_pc2_tucker_ge_0.85"]}; 2D subspace '
                                  + ('above both nulls' if cc['subspace_2d_exceeds_both_nulls']
                                     else 'not above both nulls')})
    for m, d in sorted(b5_['F8_cross_backbone_within_frame'].items()):
        out.append({'falsifier': 'F8', 'scope': f'B5 {m} within-frame sign agreement ({lab})',
                    'result': f'{d["n_same_sign"]} / {d["n_endpoints"]} endpoints same sign'})
    return out


def remediation_matrix_r2(r1: Mapping[str, Any]) -> dict[str, Any]:
    upd = {
        'B1': ('ADDRESSED_R2',
               'receipt tests rehash the 11 tracked protocol upstream rows and pin the git-ignored GPU budget ledger '
               'to the receipt-recorded digest (11 + 1 = 12, no silent skip); test_dec41f_clean_export_receipt_suite '
               'runs the receipt tests inside a git-archive clean export; every consumed F2 cache file is checked '
               'against summary_f1_f2_atlas.json before use (tamper-tested); NOTES.md is byte-bound to the R2 JSON '
               '(NOTES.sha256). Inputs remain git-ignored caches, so a clean clone verifies receipts and fields, not '
               'a full rerun',
               ['read_ledger_r2_sha256', 'f2_cache_verification', 'r1_receipts_preserved', 'n_reserved_frames_read']),
        'B2': ('ADDRESSED_R2_WITH_DISCLOSED_DEVIATIONS',
               'the frozen cyclic test is the primary axial verdict and is INCONCLUSIVE (floor 2/14); the 5,040-ordering '
               'test is exploratory; the frozen slice-pair bootstrap was not run (jackknife kept, post hoc slice-cluster '
               'bootstrap added); the DINOv2-base F1 curvature falsification is listed in the falsifier summary',
               ['B2_scale_resolution.axial.frozen_cyclic_verdict', 'B2_scale_resolution.axial.inference_hierarchy',
                'protocol_deviations', 'falsifier_summary']),
        'B3': ('ADDRESSED_R2',
               'strict F7 fails on all 6 datasets (3 gated EM-DINO + 3 comparator arms), reported as measured; F8 '
               'relabelled segmentation-backbone robustness for both full_7d and profile_only_4d',
               ['B3_latent_modes.F7_gate', 'B3_latent_modes.comparisons', 'falsifier_summary']),
        'B4': ('ADDRESSED_R2',
               'exploratory candidates only; crop custody is receipt-verified (PNG bytes recomputed and compared when '
               'the git-ignored figures are present)',
               ['B4_discontinuity_triage.crops', 'B4_discontinuity_triage.exploratory_3d_bounded_candidate_openings']),
        'B5': ('ADDRESSED_R2',
               'post_hoc_power_at_observed_mean kept for Round-1 field parity but labelled descriptive (a function of '
               'the p-value; the MDE is the power statement)',
               ['B5_ultrastructural_taxonomy.denominator_reconciliation', 'B5_ultrastructural_taxonomy.associations',
                'B5_ultrastructural_taxonomy.post_hoc_power_label'])}
    out = {}
    for k in sorted(r1):
        v = dict(r1[k])
        status, detail, extra = upd[k]
        v['r1_status_superseded'] = v['status']
        v['status'] = status
        v['status_detail_r2'] = detail
        paths = ['read_ledger_r2_sha256' if p == 'read_ledger_sha256' else p for p in v['json_key_paths']]
        v['json_key_paths'] = paths + [p for p in extra if p not in paths]
        out[k] = v
    return out


def protocol_deviations(freeze: Mapping[str, Any]) -> list[dict[str, str]]:
    b2f = freeze['stage_f3_audit19_remediated_patterns']['B2_scale_resolution']
    n_cand = freeze['stage_f3_audit19_remediated_patterns']['B4_discontinuity_triage']['emdino_sam2_openings'][
        'n_candidates']
    return [
        {'id': 'DEV-1', 'frozen_text': b2f['axial_test'],
         'round1': 'verdicts and Holm correction were assigned from the unrestricted 5,040-ordering slice permutation '
                   '(not order-preserving); the 14-ordering cyclic p was computed but not reported in NOTES.md, and the '
                   'substitution was not disclosed',
         'r2': 'the frozen cyclic test is restored as the primary verdict (INCONCLUSIVE: attainable floor 2/14 = 0.143); '
               'the 5,040-ordering test is kept as exploratory (unrestricted substitute test) with a 3-tier verdict'},
        {'id': 'DEV-2', 'frozen_text': 'slice-pair bootstrap CIs (same axial_test clause)',
         'round1': 'a leave-one-slice-out jackknife replaced the slice-pair bootstrap; no axial bootstrap was run',
         'r2': 'jackknife CIs kept verbatim; a post hoc slice-cluster bootstrap (B = 1000) is added and labelled post '
               'hoc; neither is the frozen slice-pair bootstrap, so complete pre-registration compliance is not claimed'},
        {'id': 'DEV-3', 'frozen_text': 'falsifiers F1, F2, F3, F7, F8 named; only F7 (< 0.10) and the rank-locked note '
                                       'carry frozen thresholds',
         'round1': 'the F1 rule (min of KW and Spearman, Holm), F2 STABLE (>= 75% same sign and leave-one-out), F3 '
                   'SAME_SIGN halves and the F8 ratio [0.67, 1.5] were defined in the F3 runner after the freeze',
         'r2': 'disclosed; criteria unchanged (no loosening)'},
        {'id': 'DEV-4', 'frozen_text': 'protocol frozen before any F1 / F2 / F3 computation',
         'round1': 'true for the F1-F3 runs, but not for the data: the DINOv2-base arm was already analysed (RD-M5c / '
                   f'DEC-41e) and Member #1 EM-DINO outputs existed (the freeze itself cites n_candidates = {n_cand})',
         'r2': 'disclosed; the freeze bounds analysis choices, not prior exposure to the data'}]


def parity_addendum(data: Mapping[str, Any], led: Ledger) -> dict[str, Any]:
    rc = data['f1_receipt']
    gp = rc['gpu_parity']
    modes = gp['modes']
    keys = ('max_abs_diff', 'p999_abs_diff', 'p99_abs_diff', 'mean_abs_diff', 'pearson_r', 'p05_mask_iou',
            'fold_cal_mask_iou')
    observed = {m: {k: modes[m][k] for k in keys} for m in ('bf16', 'fp32')}
    gate_thr = 1e-4
    env = gp['self_envelope_fp32_vs_bf16_on_this_gpu']['max_abs_diff']
    r_min = min(modes[m]['pearson_r'] for m in modes)
    r_bound = math.floor(r_min * 1e6) / 1e6
    f0 = data['f2_summary']['thresholds']['tem_fold_cal_ens3']['F0']
    gled = led.json(F1_GPU_LEDGER_REL, 'DEC-41f GPU ledger (parity metering check)')
    card = led.read(MODEL_CARD_REL, 'refreshed MODEL_CARD_v2.md (digest only)')
    sums = led.read(SHA256SUMS_REL, 'adapter SHA256SUMS.txt (unchanged check)')
    cu = rc['adapter_custody']
    n_tem = sum(a['kind'] == 'tem' for a in cu['adapters'])
    n_sbf = sum(a['kind'] == 'sbfsem' for a in cu['adapters'])
    return {
        'schema_version': ADDENDUM_SCHEMA_R2, 'decision_id': DECISION_R2, 'stage': 'F1 parity addendum (R2)',
        'date_jst': DATE_JST, 'evidence_split': 'dev only (single specimen Os80_IIb); 1 TEM frame, 1 adapter',
        'f1_custody_parity_sha256': PINNED['f1_custody_parity.json'],
        'f1_custody_parity_unchanged': sha256_bytes(led.read(f'{OUT_DIR_REL}/f1_custody_parity.json',
                                                             'frozen F1 receipt (addendum pin)'))
        == PINNED['f1_custody_parity.json'],
        'gate': {'metric': gp['gate']['metric'], 'pass_if': gp['gate']['pass_if'], 'status': 'FAIL',
                 'historical_r1_status': gp['gate']['status'],
                 'note': 'plain gate status; the Round-1 label FAIL_NUMERIC_ONLY folded an interpretation into the '
                         'status and is preserved verbatim in f1_custody_parity.json only'},
        'frame': gp['frame'], 'checkpoint': gp['checkpoint'],
        'observed': observed,
        'max_abs_diff_over_gate': {m: modes[m]['max_abs_diff'] / gate_thr for m in ('bf16', 'fp32')},
        'fold_cal_threshold_disclosure': {
            'parity_mask_p': modes['bf16']['fold_cal_p'], 'parity_mask_logit': modes['bf16']['fold_cal_logit_threshold'],
            'f0_per_fold_rule_p': f0['p'], 'f0_per_fold_rule_logit': f0['logit'],
            'note': f'fold_cal_mask_iou is tested at the pooled p = {modes["bf16"]["fold_cal_p"]}; the F0 per-fold '
                    f'calibration rule is p = {f0["p"]} (summary_f1_f2_atlas.json thresholds.tem_fold_cal_ens3.F0)'},
        'pearson_bound': {'r1_text': 'Pearson r >= 0.99997', 'corrected_text': f'r >= {r_bound:.6f}',
                          'min_over_modes': r_min,
                          'note': 'the Round-1 bound holds for bf16 (0.999976) but not for fp32 (0.999966)'},
        'self_envelope': {
            'fp32_vs_bf16_on_this_gpu_max_abs_diff': env,
            'bounds_bf16': modes['bf16']['max_abs_diff'] <= env, 'bounds_fp32': modes['fp32']['max_abs_diff'] <= env,
            'statement': f'the local fp32-vs-bf16 envelope {env:.6f} bounds the bf16 residual '
                         f'{modes["bf16"]["max_abs_diff"]:.6f} only, NOT the fp32 residual '
                         f'{modes["fp32"]["max_abs_diff"]:.6f}'},
        'interpretation': {
            'r1_interpretation_superseded': gp['interpretation'],
            'r2': 'Cross-device bf16 rounding is a plausible contributor (spatially uniform residual, Pearson r >= '
                  f'{r_bound:.6f}), but architectural equivalence remains independently unverified: the decoder scale '
                  'order (2, 2, 2, 1.75) and align_corners = True were tuned against the same reference frame '
                  f'{gp["frame"]} that the gate uses, so the parity check does not exclude an architectural mismatch.'},
        'architecture_selection_disclosure': {
            'decoder_scales': gp['architecture_resolution']['decoder_scales'],
            'decoder_align_corners': gp['architecture_resolution']['decoder_align_corners'],
            'tuned_on_frame': gp['frame'], 'same_frame_as_gate': True,
            'how_fixed_r1_verbatim': gp['architecture_resolution']['how_fixed'],
            'search_code_tracked': False, 'search_gpu_time_metered': False,
            'gpu_ledger': {'path': F1_GPU_LEDGER_REL, 'n_entries': len(gled['entries']),
                           'total_gpu_hours': gled['total_gpu_hours'],
                           'entries': [{k: e[k] for k in ('task', 'gpu_wall_s', 'gpu_hours', 'updated_jst')}
                                       for e in gled['entries']]},
            'chronology_jst': CHRONOLOGY_JST,
            'chronology_note': 'the ledger logs only the final verification run; the parity search is in no tracked '
                               'code and its GPU time and timing are not recorded, so whether it ran before or after '
                               'the freeze commit is UNVERIFIED; the loader and runner were first tracked in the F1 '
                               'commit (after the freeze commit), and how much of their code was authored before the '
                               'freeze is not established from tracked history'},
        'loader_execution_scope': {
            'result_path': "all F1 scores and all F2 / F3 numbers come from Member #1's saved logits, probabilities and "
                           'masks, NOT from running emdino_mit_loader.py',
            'loader_runs': {'n_frames': 1, 'frame': gp['frame'], 'n_adapters': 1, 'adapter': gp['checkpoint'],
                            'n_adapters_total': len(cu['adapters'])},
            'n_tem_adapters': n_tem, 'n_tem_adapters_never_run_through_loader': n_tem - 1,
            'n_sbfsem_adapters': n_sbf, 'n_sbfsem_adapters_run_through_loader': 0,
            'statement': f'0/{n_sbf} SBF-SEM adapters and {n_tem - 1}/{n_tem} TEM adapters have never been run through '
                         'emdino_mit_loader.py',
            'sbfsem_resample_recipe': 'SBF-SEM 7.0 nm/px -> target_pitch_nm = 5.51 recipe in MODEL_CARD_v2.md: untested '
                                      'in this loader'},
        'attestations': {
            'loader_imports_or_code_from_PFM_Segmentation_main': {
                'value': rc['loader']['imports_or_code_from_PFM_Segmentation_main'],
                'basis': 'attested: a literal written by the F1 runner, not a measurement; the Round-1 Claude reviewer '
                         'spot-checked 2 reference files only'},
            'adapter_custody': 'receipt-verified key names / counts / shapes (f1_custody_parity.json); the .pt binaries '
                               'were not independently deserialised in DEC-41f.1'},
        'model_card_v2': {'path': MODEL_CARD_REL, 'r1_sha256': cu['model_card_v2_sha256'],
                          'r2_sha256': sha256_bytes(card),
                          'regenerated_by': 'scripts/bm_1_11_emdino_f1_f2.py --stage card',
                          'sha256sums_txt_unchanged': sha256_bytes(sums) == cu['sha256sums_txt_sha256'],
                          'note': 'git-ignored; only MODEL_CARD_v2.md was rewritten (no .pt, no SHA256SUMS.txt)'},
        'gpu_hours_r2': 0.0}


def notes_md_r2(S: Mapping[str, Any], A: Mapping[str, Any]) -> str:
    """NOTES.md generated only from the written R2 summary + parity addendum JSON (sorted iteration everywhere), so
    ``notes_md_r2(json.load(summary_r2), json.load(addendum)) == NOTES.md`` byte for byte."""
    L: list[str] = []
    a = L.append
    rc = S['f1_f2_recap']
    a('# DEC-41f EM-DINO v2: Stages F1, F2 and F3 with the DEC-41f.1 Round-2 remediation (Challenge 1.11)')
    a('')
    a('Every number here is **dev only, single specimen Os80_IIb** (B-8). The SBF-SEM Z-pitch is an unresolved dual '
      '`{50, 70}` nm, every width is an apparent 2D width under the DEC-39 ceiling, and `H1-2b = UNRESOLVED (0/8 '
      f'reserved)`. Stage F1 GPU parity gate: **{A["gate"]["status"]}** (historical Round-1 status '
      f'`{A["gate"]["historical_r1_status"]}`). The frozen axial test is **{S["B2_scale_resolution"]["axial"]["frozen_cyclic_verdict"]}**. '
      'Every negative or inconclusive falsifier (F1, F2, F3, F7, F8) is listed as measured.')
    a('')
    a('## Review status')
    a('')
    a(f'- {S["stage_f4_review_status"]}')
    a(f'- Attribution (R-4): {S["attribution"]}')
    a('')
    a('## Round-1 receipts preserved byte-identical (DEC-41f.1)')
    a('')
    a('| File | SHA-256 | Unchanged |')
    a('| --- | --- | --- |')
    for r in sorted(S['r1_receipts_preserved'], key=lambda x: x['file']):
        a(f'| `{r["file"]}` | `{r["expected"]}` | {r["match"]} |')
    a('')
    rp = S['r1_reproduction']
    a(f'R2 recomputation reproduces every Round-1 value it shares: {rp["n_mismatches"]} mismatches over sections '
      + ', '.join(f'`{x}`' for x in sorted(rp['sections'])) + '. R2 only adds keys and replaces verdict strings '
      '(Round-1 strings kept under `r1_*_superseded`).')
    a('')
    a('## DEC-41f.1 protocol deviations (disclosed, B-2)')
    a('')
    a('| ID | Frozen text | Round 1 | Round 2 |')
    a('| --- | --- | --- | --- |')
    for d in sorted(S['protocol_deviations'], key=lambda x: x['id']):
        a(f'| {d["id"]} | {d["frozen_text"]} | {d["round1"]} | {d["r2"]} |')
    a('')
    a('## Provenance and exact commands (B-10)')
    a('')
    a(f'- Pre-registration: `protocol_freeze.json` (commit `{FREEZE_COMMIT[:7]}`, SHA-256 '
      f'`{S["protocol_freeze_sha256"][:16]}...`). Stage F1 `{F1_COMMIT[:7]}`, F2 `{F2_COMMIT[:7]}`, F3 Round 1 '
      '`0598fb1`; DEC-41f.1 Round 2 uncommitted at generation time.')
    up = S['upstream_verification_post']
    a(f'- Upstream verification: {up["n_repo_upstream"]} protocol upstream hashes + {len(up["pinned_receipts"])} frozen '
      f'DEC-41f receipts and their sidecars match before and after the R2 run (`all_match = '
      f'{S["upstream_verification_pre"]["all_match"]} / {up["all_match"]}`).')
    led = S['read_ledger_summary']
    a(f'- Read ledger R2 (`read_ledger_r2.json`): {led["n_files"]} files opened (relative repo paths + SHA-256); '
      f'reserved frames read = {led["n_reserved_frames_read"]}, fold-locked read = {led["n_fold_locked_read"]}, '
      f'Os80_IIb_05 read = {led["os80_iib_05_read"]}, refused requests = {len(led["refused_requests"])} '
      '(attested_and_guarded: computed from the ledger, refused before any byte, hard stop if nonzero).')
    cv = S['f2_cache_verification']
    a(f'- F2 cache custody: {cv["f2_cache"]["n_verified"]} / {cv["f2_cache"]["n_consumed"]} consumed F2 cache files '
      f'match `summary_f1_f2_atlas.json` before use (`ValueError` on mismatch, tamper-tested). '
      f'{cv["e2_comparator"]["n_consumed"]} DINOv2-base E2 r2 comparator files: {cv["e2_comparator"]["disclosure"]}.')
    a('- Commands:')
    for c in S['commands']:
        a(f'  - `{c}`')
    a('')
    a('## Stage F1 parity addendum (`f1_parity_addendum_r2.json`)')
    a('')
    a(f'Gate `{A["gate"]["metric"]} {A["gate"]["pass_if"]}` on `{A["frame"]}` / `{A["checkpoint"]}`: '
      f'**{A["gate"]["status"]}** (receipt `f1_custody_parity.json` `{A["f1_custody_parity_sha256"][:16]}...` '
      f'unchanged = {A["f1_custody_parity_unchanged"]}).')
    a('')
    a('| Mode | max abs diff | x gate | p99.9 | p99 | mean | Pearson r | p05 mask IoU | fold_cal mask IoU |')
    a('| --- | --- | --- | --- | --- | --- | --- | --- | --- |')
    for m in sorted(A['observed']):
        o = A['observed'][m]
        a(f'| {m} | {o["max_abs_diff"]:.6f} | {A["max_abs_diff_over_gate"][m]:.0f} | {o["p999_abs_diff"]:.6f} | '
          f'{o["p99_abs_diff"]:.6f} | {o["mean_abs_diff"]:.6f} | {o["pearson_r"]:.6f} | {o["p05_mask_iou"]:.6f} | '
          f'{o["fold_cal_mask_iou"]:.6f} |')
    a('')
    a(f'- Correlation bound corrected: `{A["pearson_bound"]["r1_text"]}` -> `{A["pearson_bound"]["corrected_text"]}` '
      f'({A["pearson_bound"]["note"]}).')
    a(f'- Envelope: {A["self_envelope"]["statement"]}.')
    a(f'- Threshold: {A["fold_cal_threshold_disclosure"]["note"]}.')
    a(f'- Interpretation: {A["interpretation"]["r2"]}')
    asd = A['architecture_selection_disclosure']
    a(f'- Metering and chronology: GPU ledger `{asd["gpu_ledger"]["path"]}` holds {asd["gpu_ledger"]["n_entries"]} '
      'entry (' + '; '.join(f'{e["task"]}, {e["gpu_wall_s"]} s, {e["gpu_hours"]} GPU-h, {e["updated_jst"]} JST'
                            for e in asd['gpu_ledger']['entries'])
      + f'); {asd["chronology_note"]}. Commits (JST): '
      + ', '.join(f'{k} {v}' for k, v in sorted(asd['chronology_jst'].items(), key=lambda kv: (kv[1], kv[0]))) + '.')
    ls = A['loader_execution_scope']
    a(f'- Loader execution scope (R-2): {ls["result_path"]}. The loader was run on {ls["loader_runs"]["n_frames"]} '
      f'frame (`{ls["loader_runs"]["frame"]}`) with {ls["loader_runs"]["n_adapters"]} / '
      f'{ls["loader_runs"]["n_adapters_total"]} adapters (`{ls["loader_runs"]["adapter"]}`); {ls["statement"]}; '
      f'{ls["sbfsem_resample_recipe"]}.')
    mc = A['model_card_v2']
    a(f'- `MODEL_CARD_v2.md` (git-ignored) regenerated by `{mc["regenerated_by"]}`: SHA-256 `{mc["r1_sha256"][:16]}...` '
      f'-> `{mc["r2_sha256"][:16]}...`; `SHA256SUMS.txt` unchanged = {mc["sha256sums_txt_unchanged"]}.')
    att = A['attestations']
    a('- Attested, not measured: `loader.imports_or_code_from_PFM_Segmentation_main = '
      f'{att["loader_imports_or_code_from_PFM_Segmentation_main"]["value"]}` '
      f'({att["loader_imports_or_code_from_PFM_Segmentation_main"]["basis"]}); adapter custody: '
      f'{att["adapter_custody"]}; pool frames never a training input: {S["attestations"]["pool_frames_never_training_input"]}.')
    a('')
    a('## Stage F1 and F2 recap')
    a('')
    a(f'- F1: {rc["f1_adapter_custody_n_staged_ok"]} / 15 adapters staged clean (receipt-verified), base-weight bytes '
      f'redistributed = {rc["f1_base_weight_bytes_redistributed"]}; GPU parity gate {A["gate"]["status"]} '
      f'(Round-1 label `{rc["f1_gpu_parity_gate_status"]}`).')
    cc = rc['f2_tem_high_mag_spatial_site_concordance']
    a(f'- F2: {rc["f2_n_images"]}-image atlas ({rc["f2_n_tem"]} TEM + {rc["f2_n_sbfsem"]} SBF-SEM); SBF-SEM locked '
      f'primary `{rc["f2_sbfsem_threshold_lock"]["locked_primary"]}`, secondary '
      f'`{rc["f2_sbfsem_threshold_lock"]["secondary"]}`. High-mag TEM EM-DINO vs DINOv2-base: '
      f'{cc["n_matched_pairs"]} matched sites, site-class agreement {fmt(cc["site_class_agreement"])}, '
      f'ultrastructure-class agreement {fmt(cc["ultrastructure_class_agreement"])}; '
      f'M_dual vs M_grazing: {rc["f2_m_dual_vs_m_grazing_verdict"]}; alignment {rc["f2_sbfsem_alignment_verdict"]}.')
    hs = rc['f2_sam2_q015_headline']
    a(f'- EM-DINO + SAM 2.1 q015: inter-slice clF1@50 {fmt(hs["inter_slice_cl_f1_50nm"])}, IoU '
      f'{fmt(hs["inter_slice_iou"])}, persistence >= 3 slices {fmt(hs["persist_ge3_slices"])}, apparent 3D-normal '
      f'width {fmt(hs["apparent_width_3d_normal_median_nm_50nm_pitch"], 1)} / '
      f'{fmt(hs["apparent_width_3d_normal_median_nm_70nm_pitch"], 1)} nm at 50 / 70 nm pitch (apparent, diagnostic).')
    for d in S['scope_disclosures']:
        a(f'- {d}')
    a('')
    a('## Audit #19 remediation matrix (R2 statuses)')
    a('')
    a('| Blocker | Audit #19 critique | Fix | JSON key paths | Status | R2 detail |')
    a('| --- | --- | --- | --- | --- | --- |')
    for k, v in sorted(S['audit19_remediation_matrix'].items()):
        a(f'| {k} | {v["audit19_critique"]} | {v["fix"]} | ' + ', '.join(f'`{p}`' for p in v['json_key_paths'])
          + f' | {v["status"]} | {v["status_detail_r2"]} |')
    a('')
    a('## Falsifier summary (R2)')
    a('')
    a('| Falsifier | Scope | Result |')
    a('| --- | --- | --- |')
    for row in S['falsifier_summary']:
        a(f'| {row["falsifier"]} | {row["scope"]} | {row["result"]} |')
    a('')
    acf = S['B2_scale_resolution']['acf']
    a('## B2: along-contour length scales (every row, both xi)')
    a('')
    a('Per-frame rank-normal values, symmetric pooled autocorrelation over same-run site pairs, 10 nm bins to 600 nm. '
      '`null` = censored (r never fell below the threshold within 600 nm); `floor` = xi_50 <= 2 x site step.')
    a('')
    a('| Modality | Arm | Tier (nm/px) | n | Feature | xi_50 (nm) | xi_1/e (nm) | xi_50 status | xi_1/e status | Floor |')
    a('| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |')
    for r in sorted(acf['rows'], key=lambda x: (x['modality'], x['backbone_arm'], x['tier_nm_per_px'], x['feature'])):
        a(f'| {r["modality"]} | {r["backbone_arm"]} | {r["tier_nm_per_px"]} | {r["n_frames"]} | {r["feature"]} | '
          f'{fmt(r["xi_50_nm"], 1)} | {fmt(r["xi_1/e_nm"], 1)} | {r["xi_50_status"]} | {r["xi_1/e_status"]} | '
          f'{"yes" if r["xi_50_at_or_below_floor"] else "no"} |')
    a('')
    a('**F1 pixel-tier invariance** (per-frame xi_50; Kruskal-Wallis over tiers and Spearman vs pixel size, Holm over '
      'features; rule defined in the F3 runner after the freeze, DEV-3):')
    a('')
    a('| Backbone | Feature | KW p | Spearman rho | Spearman p | Holm p | Tier spread (3.38/4.19/5.51) | F1 |')
    a('| --- | --- | --- | --- | --- | --- | --- | --- |')
    for bb, tests in sorted(acf['F1_pixel_tier_invariance']['tests'].items()):
        for k, t in sorted(tests.items()):
            a(f'| {bb} | {k} | {fmt(t["kruskal_wallis_p"])} | {fmt(t["spearman_rho_vs_pixel_size"])} | '
              f'{fmt(t["spearman_p"])} | {fmt(t["holm_p_min_of_two_tests"])} | '
              f'{fmt(t["pooled_tier_spread_ratio_3.38_4.19_5.51"], 2)} | {t["F1_status"].split(" (")[0]} |')
    a('')
    a(f'F8 (xi; segmentation-backbone robustness, not independent replication): '
      f'{acf["F8_cross_backbone_acf"]["n_replicated"]} / {acf["F8_cross_backbone_acf"]["n_features"]} features agree '
      '(criterion: ' + acf['F8_cross_backbone_acf']['criterion'] + ').')
    a('')
    ax = S['B2_scale_resolution']['axial']
    a('### SBF-SEM axial cross-slice persistence (n = 7 slices of 1 specimen stack)')
    a('')
    a(ax['specimen_disclosure'] + '. Z-pitch {50, 70} nm UNRESOLVED: |dz| = 1 is 50 or 70 nm, |dz| = 6 is 300 or 420 nm.')
    a('')
    a(f'**Frozen cyclic test (primary): {ax["frozen_cyclic_verdict"]}.** Inference hierarchy: '
      + ' '.join(f'{k}: {v}.' for k, v in sorted(ax['inference_hierarchy'].items())))
    a('')
    a('| Arm | Feature | r_adj | r_far | T | p_cyclic (14; floor 0.143) | exploratory p (5,040) | Holm p (exploratory) | '
      'matched-count T / p | jackknife 95% CI | post hoc slice-cluster bootstrap 95% CI | Verdict |')
    a('| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |')
    for arm, d in sorted(ax['arms'].items()):
        for k, f in sorted(d['features'].items()):
            if not f.get('available'):
                a(f'| {arm} | {k} | - | - | - | - | - | - | - | - | - | not available ({f.get("reason")}) |')
                continue
            t, mc_ = f['exact_tests'], f['matched_count_control']['exact_tests']
            ci, bci = t['jackknife_95ci'], f['post_hoc_slice_cluster_bootstrap_95ci']
            a(f'| {arm} | {k} | {fmt(f["r_adj"])} | {fmt(f["r_far"])} | {fmt(t["T_adj_minus_far"])} | '
              f'{fmt(f["frozen_cyclic_test"]["p_cyclic_14_one_sided_T_ge"])} (floor '
              f'{fmt(f["frozen_cyclic_test"]["attainable_floor"])}) | {fmt(t["p_exact_5040_one_sided_T_ge"])} | '
              f'{fmt(f["holm_p_one_sided"])} | {fmt(mc_["T_adj_minus_far"])} / {fmt(mc_["p_exact_5040_one_sided_T_ge"])} | '
              f'[{fmt(ci[0])}, {fmt(ci[1])}] | [{fmt(bci[0])}, {fmt(bci[1])}] | {f["verdict"]} |')
    a('')
    vc = ax['exploratory_verdict_counts']
    a(f'Exploratory verdict counts over {ax["n_features_available"]} available arm x feature rows: '
      + ', '.join(f'{k} = {v}' for k, v in sorted(vc.items())) + '. Matched fraction by |dz| (n_matched / min(n_a, n_b)): '
      + '; '.join(f'{arm}: ' + ', '.join(f'{k} = {fmt(v)}' for k, v in sorted(d['matched_fraction_by_abs_dz'].items()))
                  for arm, d in sorted(ax['arms'].items())) + '.')
    a('')
    a('Candid notes: ' + ' '.join(S['B2_scale_resolution']['candid_notes']))
    a('')
    b3_ = S['B3_latent_modes']
    a('## B3: latent morphometric modes (1 um windows)')
    a('')
    g = b3_['F7_gate']
    a(f'**F7 gate (strict < 0.10, TEM and SBF-SEM; gated datasets {", ".join(sorted(g["applies_to"]))}): '
      f'{g["verdict"]}**' + (f' (failing: {", ".join(sorted(g["failing_datasets"]))})' if g['failing_datasets'] else '')
      + '. All 6 datasets, gated and comparator arms, are shown; none passes.')
    a('')
    a('| Dataset | Gated | windows 50% / 0% | EVR PC1 / PC2 | F7 max CV R2 (50%) | F7 (0%) | F7 4D profile-only | '
      'nuisance unavailable | F2 PC1 p05 | non-overlap subspace cos |')
    a('| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |')
    for name, d in sorted(b3_['datasets'].items()):
        full = d['full_7d']
        ev = full['loadings_50pct_overlap']['explained_variance_ratio']
        al = full['nonoverlap_vs_overlap_alignment']
        a(f'| {name} | {"yes" if name in g["applies_to"] else "comparator"} | {d["n_windows_50pct"]} / '
          f'{d["n_windows_0pct"]} | {fmt(ev[0])} / {fmt(ev[1])} | {fmt(full["F7_50pct_overlap"]["max_cv_r2"])} | '
          f'{fmt(full["F7_0pct_overlap"]["max_cv_r2"])} | {fmt(d["profile_only_4d"]["F7_50pct_overlap"]["max_cv_r2"])} | '
          f'{", ".join(d.get("nuisance_unavailable") or []) or "-"} | {fmt(full["F2_stability"]["pc1"]["p05"])} | '
          f'[{fmt(al["cos_theta_1"])}, {fmt(al["cos_theta_2"])}] |')
    a('')
    drv = []
    for name, d in sorted(b3_['datasets'].items()):
        f7_ = d['full_7d']['F7_50pct_overlap']
        top = max(sorted(f7_['single_nuisance_cv_r2'].items()),
                  key=lambda kv: max(kv[1]['cv_r2_pc1'], kv[1]['cv_r2_pc2']))
        noz = f7_['diagnostic_without_qa_z_thick']
        drv.append(f'{name}: strongest single nuisance {top[0]} (PC1 {fmt(top[1]["cv_r2_pc1"])}, PC2 '
                   f'{fmt(top[1]["cv_r2_pc2"])}); without qa_z_thick PC1 / PC2 = {fmt(noz["cv_r2_pc1"])} / '
                   f'{fmt(noz["cv_r2_pc2"])}')
    a('F7 drivers (diagnostic only; the gate uses the full set): ' + '; '.join(drv) + '.')
    a('')
    a('Congruence vs B = 500 feature-permuted nulls (empirical p for cos theta_1 / cos theta_2 under the '
      'feature-label and within-column nulls; F8 rows are segmentation-backbone robustness, not independent '
      'replication):')
    a('')
    a('| Comparison | Features | cos theta_1 | cos theta_2 | Tucker PC1 | Tucker PC2 | p (label) | p (column) | '
      'Rank-locked | 2D subspace |')
    a('| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |')
    for cname, d in sorted(b3_['comparisons'].items()):
        for fs, c in sorted(d.items()):
            o, n = c['observed'], c['nulls']
            a(f'| {cname} | {fs} | {fmt(o["cos_theta_1"])} | {fmt(o["cos_theta_2"])} | {fmt(o["tucker_pc1"])} | '
              f'{fmt(o["tucker_pc2"])} | {fmt(n["feature_label_permutation"]["cos_theta_1"]["empirical_p"])} / '
              f'{fmt(n["feature_label_permutation"]["cos_theta_2"]["empirical_p"])} | '
              f'{fmt(n["within_column_row_permutation"]["cos_theta_1"]["empirical_p"])} / '
              f'{fmt(n["within_column_row_permutation"]["cos_theta_2"]["empirical_p"])} | '
              f'{c["rank_locked_pc1_pc2_tucker_ge_0.85"]} | '
              f'{"exceeds both nulls (exploratory)" if c["subspace_2d_exceeds_both_nulls"] else "not above both nulls"} |')
    a('')
    a(b3_['rank_locked_gate_note'] + '. Missing sites: ' + '; '.join(
        f'{n}: {fmt(d["site_missing_bias"]["flank_nonfinite_fraction"])} of BM sites lack a finite flank asymmetry'
        for n, d in sorted(b3_['datasets'].items())) + '.')
    a('')
    b4_ = S['B4_discontinuity_triage']
    a('## B4: discontinuity QC uncertainty triage and exploratory 3D-bounded candidate openings')
    a('')
    a('Bulk `G_unresolved_other` gaps (QC uncertainty triage; gaps are segmentation dropouts by definition):')
    a('')
    a('| Arm | gaps | Feature | observed | circular-shift z | endpoint-matched z | endpoint bias |')
    a('| --- | --- | --- | --- | --- | --- | --- |')
    for arm, d in sorted(b4_['bulk_qc_uncertainty_triage']['arms'].items()):
        for k, f in sorted(d['features'].items()):
            if not f.get('observed_gap_window_mean') and not f.get('available', True):
                a(f'| {arm} | {d["n_gaps_anchored"]} | {k} | not available | - | - | - |')
                continue
            a(f'| {arm} | {d["n_gaps_anchored"]} | {k} | {fmt(f["observed_gap_window_mean"])} | '
              f'{fmt(f["circular_shift"]["z"], 2)} | {fmt(f["endpoint_matched"]["z"], 2)} | '
              f'{fmt(f["endpoint_bias_endpoint_minus_all_sites"])} |')
    a('')
    ex = b4_['exploratory_3d_bounded_candidate_openings']
    a('Exploratory 3D-bounded candidate openings (`G_unresolved_other`, closed on z-1 and z+1; unverified):')
    a('')
    a('| Arm | 3d_bounded_opening | multi_slice_gap | single_slice_or_edge | interior gaps analysed |')
    a('| --- | --- | --- | --- | --- |')
    for arm, d in sorted(ex['arms'].items()):
        c = d['counts']['unresolved_other_counts']
        a(f'| {arm} | {c["3d_bounded_opening"]} | {c["multi_slice_gap"]} | {c["single_slice_or_edge"]} | '
          f'{d["n_interior_unresolved_other_gaps"]} |')
    a('')
    a(ex['protocol_freeze_n_candidates_note'] + '.')
    a('')
    for arm, d in sorted(ex['arms'].items()):
        a(f'- {arm}: z+-1 selection: {d["z_pm1_flank_selection_bias"]}. Contour coupling: {d["contour_coupling"]}.')
    cr = b4_['crops']
    a('')
    a(f'Crops: {cr["n_crops"]} metadata-free `z-1 | z | z+1` triptychs ({CROP_PX} x {CROP_PX} px per panel = '
      f'{CROP_PX * SBF_PX_NM / 1000:.3f} um) of the top EM-DINO + SAM 2.1 candidates, '
      f'{sum(c["check_png_ok"] for c in cr["crops"])} / {cr["n_crops"]} `public_export.check_png` clean (receipt-'
      f'verified); R2 figure check: {cr["r2_figure_check"]["mode"]} ({cr["r2_figure_check"]["detail"]}); 0 reserved '
      'TEM frames opened.')
    a('')
    b5_ = S['B5_ultrastructural_taxonomy']
    rec = b5_['denominator_reconciliation']
    a('## B5: ultrastructural taxonomy and dual-lamina topology')
    a('')
    a(f'Denominators: {rec["tem_unlabelled_pool"]} unlabelled pool + {rec["tem_dev_cv"]} dev CV = '
      f'{rec["tem_all_legal"]} legal TEM; {rec["tem_high_mag_le_7.35"]} high-mag + {rec["tem_low_mag_gt_10.0"]} '
      f'low-mag = {rec["tem_all_legal"]}; {rec["measurable_tier_images"]} measurable-tier images '
      f'(+ {rec["tem_low_mag_gt_10.0"]} low-mag) = {rec["full_atlas_images"]} atlas images; '
      f'{rec["tem_high_mag_overlap_clusters"]} high-mag overlap clusters. Low-mag scope: ' + rec['low_mag_scope'] +
      '. ' + rec['junction_density_disclosure'] + '.')
    a('')
    a('| Backbone / scope | sites | BM sites | tau_densa valid | split-paired | fused-single | junctions / 10 um |')
    a('| --- | --- | --- | --- | --- | --- | --- |')
    for bb in ('dinov2', 'emdino'):
        t = rec['site_counts'][bb]['tem_high_mag_28']
        a(f'| {bb} TEM high-mag 28 | {t["n_sites"]} | {t["n_bm_sites"]} | {t["n_tau_densa_valid_sites"]} | '
          f'{t["n_split_paired_sites"]} | {t["n_fused_single_sites"]} | {fmt(t["pooled_junction_density_per_10um"])} |')
    for arm, t in sorted(rec['site_counts']['sbfsem'].items()):
        a(f'| {arm} SBF-SEM 7 | {t["n_sites"]} | {t["n_bm_sites"]} | {t["n_tau_densa_valid_sites"]} | '
          f'{t["n_split_paired_sites"]} | {t["n_fused_single_sites"]} | {fmt(t["pooled_junction_density_per_10um"])} |')
    a('')
    a('| Scope | Endpoint | pooled diff | LMM beta (p) | within-frame mean diff [95% CI] | n frames | same sign | '
      'Holm p | MDE | F2 | F3 | Framing |')
    a('| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |')
    for sname, res in sorted(b5_['associations'].items()):
        for ename, e in sorted(res.items()):
            if 'within_frame' not in e:
                continue
            w = e['within_frame']
            if 'mean_within_frame_diff' not in w:
                a(f'| {sname} | {ename} | {fmt(e.get("pooled_median_diff"))} | - | - | {w["n_informative_frames"]} | '
                  '- | - | - | - | - | too few informative frames |')
                continue
            lm_ = e['lmm_random_intercept_by_frame']
            ci = w['cluster_bootstrap_95ci']
            a(f'| {sname} | {ename} | {fmt(e["pooled_median_diff"])} | {fmt(lm_.get("beta"))} '
              f'({fmt(lm_.get("p_normal"))}) | {fmt(w["mean_within_frame_diff"])} [{fmt(ci[0])}, {fmt(ci[1])}] | '
              f'{w["n_informative_frames"]} | {fmt(w["fraction_frames_same_sign_as_pooled"])} | '
              f'{fmt(w["holm_sign_flip_p"])} | {fmt(w["mde_80pct_power_alpha_0.05"])} | '
              f'{w["F2_cross_frame_stability"]} | {w["F3_contrast_invariance"]} | {w["framing"]} |')
    a('')
    a(f'Post hoc power: {b5_["post_hoc_power_label"]}.')
    a('')
    f8 = b5_['F8_cross_backbone_within_frame']
    a('F8 (within-frame sign agreement EM-DINO vs DINOv2-base; segmentation-backbone robustness): ' + '; '.join(
        f'{m}: {d["n_same_sign"]} / {d["n_endpoints"]}' for m, d in sorted(f8.items())) + '. ' +
      b5_['methods']['ultrastructure_class_caveat'] + '.')
    a('')
    a('## Honesty disclosures (R-5, B-7, B-8)')
    a('')
    for h in S['honesty']:
        a(f'- {h}')
    a('')
    return '\n'.join(L) + '\n'


SCOPE_DISCLOSURES_R2 = (
    'qa_ensemble_std means a 3-seed within-fold SD on the 8 dev CV frames and a 12-checkpoint cross-fold SD on the 26 '
    'pool frames (two different estimators under one name); EM-DINO + SAM 2.1 has no ensemble SD',
    'low-magnification backbone comparison uses different decision routes: EM-DINO e3_postproc component hysteresis on '
    'the 12-checkpoint probability vs DINOv2-base C2 12-checkpoint mean-logit threshold (summary_f1_f2_atlas.json '
    'dual_backbone_concordance.tem_low_mag_6)',
    'F8 compares two segmentation backbones on the same images with the same morphometry code (high-mag TEM: the '
    'matched-site and site-class agreement above), so it is segmentation-backbone robustness, not independent '
    'replication',
    'operational criteria for F1, F2, F3 and F8 were defined in the F3 runner after the freeze (DEV-3); the freeze '
    'precedes the F1-F3 runs but not the data (DEV-4)')


def write_r2(out_dir: Path, name: str, data: bytes) -> str:
    side = R2_SIDECARS[name]
    if name in FROZEN_R1_NAMES or side in FROZEN_R1_NAMES:                        # pragma: no cover - constant guard
        raise SystemExit(f'HARD STOP (B-3): refusing to overwrite a Round-1 receipt {name}')
    sha = sha256_bytes(data)
    (out_dir / name).write_bytes(data)
    (out_dir / side).write_text(f'{sha}  {name}\n', encoding='utf-8')
    return sha


def figure_check(crops: dict[str, Any], led: Ledger) -> dict[str, Any]:
    """Workbench mode: every git-ignored crop PNG present must equal the recomputed bytes; clean export: none on disk,
    the receipt metadata (check_png per crop) is the evidence."""
    present, match = 0, 0
    for c in crops['crops']:
        if (REPO / c['path']).exists():
            present += 1
            got = sha256_bytes(led.read(c['path'], 'git-ignored crop PNG (R2 byte check, never rewritten)'))
            if got != c['png_sha256']:
                raise SystemExit(f'HARD STOP: crop {c["path"]} differs from its recomputed bytes')
            match += 1
    mode = 'workbench' if present else 'clean_export'
    return {'mode': mode, 'n_crops': len(crops['crops']), 'n_png_present': present, 'n_png_bytes_match': match,
            'detail': (f'{match} / {len(crops["crops"])} git-ignored PNGs present and byte-identical to the in-memory '
                       'recomputation' if present else 'no git-ignored PNG on disk; receipt metadata only')}


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    led = Ledger()
    pre = verify_upstream(led, 'pre', PINNED_R1, SIDECARS_R1)
    r1_sum = led.json(f'{OUT_DIR_REL}/summary_f3_patterns.json', 'frozen F3 Round-1 summary (reproduction check)')
    r1_led = led.json(f'{OUT_DIR_REL}/read_ledger.json', 'frozen F3 Round-1 read ledger (E2 comparator pins)')
    f2s = led.json(f'{OUT_DIR_REL}/summary_f1_f2_atlas.json', 'Stage F2 summary (F2 cache digests)')
    src_f2 = 'summary_f1_f2_atlas.json f2_read_ledger.per_frame_cache_sha256'
    src_e2 = 'read_ledger.json (F3 Round 1)'
    n_f2_pins = led.pin(F2_FRAMES_REL, f2s['f2_read_ledger']['per_frame_cache_sha256'], src_f2)
    n_e2_pins = led.pin(E2_FRAMES_REL, {f['path']: f['sha256'] for f in r1_led['files']}, src_e2)
    for p in REVIEW_R1_REL:
        led.read(p, 'Round-1 blind review text (requirements source)')
    data = load_all(led)
    print(f'[F3 R2] loaded inputs, F2 / E2 caches verified before use ({time.time() - t0:.1f} s)', flush=True)
    acf = b2_acf(data)
    axial = b2_axial(data, rng)
    modes = b3_modes(data, rng)
    tri = b4(data, rng)
    recs = tri.pop('_bounded_recs')
    crops = (make_crops(data, led, recs['emdino_sam2_q015'], write=False) if not args.no_crops else
             {'n_crops': 0, 'crops': [], 'skipped': True})
    tri['crops'] = crops
    tax = b5(data, rng)
    recap = recap_f1_f2(data)
    print(f'[F3 R2] B2-B5 recomputed ({time.time() - t0:.1f} s)', flush=True)
    # ---- every Round-1 value must be reproduced before any R2 overlay
    sections = {'B2_scale_resolution.acf': acf, 'B2_scale_resolution.axial': axial, 'B3_latent_modes': modes,
                'B4_discontinuity_triage': tri, 'B5_ultrastructural_taxonomy': tax, 'f1_f2_recap': recap}
    mism: list[str] = []
    for path, obj in sections.items():
        new = strip_private(json.loads(dumps(obj)))
        old = resolve_key_path(r1_sum, path)
        if args.no_crops and path == 'B4_discontinuity_triage':
            old = {k: v for k, v in old.items() if k != 'crops'}
        r1_subset_mismatches(old, new, path, mism)
    if mism:
        raise SystemExit(f'HARD STOP (B-3): R2 recomputation does not reproduce Round 1: {mism[:10]}')
    if not args.no_crops:
        crops['r2_figure_check'] = figure_check(crops, led)
    axial_r2_overlay(axial, args.seed)
    tax['post_hoc_power_label'] = ('post_hoc_power_at_observed_mean is descriptive only: a monotone function of the '
                                   'observed p-value that adds nothing beyond the MDE; kept for Round-1 field parity '
                                   'and never used for inference')
    addendum = parity_addendum(data, led)
    post = verify_upstream(led, 'post', PINNED_R1, SIDECARS_R1)
    heavy = sorted({m.split('.')[0] for m in sys.modules if m.split('.')[0] in BLOCKED_MODULES})
    if heavy:
        raise SystemExit(f'HARD STOP: forbidden module imported {heavy}')
    ledger = led.record()
    if ledger['n_reserved_frames_read'] or ledger['n_fold_locked_read'] or ledger['os80_iib_05_read'] or \
            ledger['refused_requests']:
        raise SystemExit('HARD STOP (B-1): firewall ledger is not clean')
    f2_used = sorted(p for p in led.files if p.startswith(F2_FRAMES_REL + '/'))
    e2_used = sorted(p for p in led.files if p.startswith(E2_FRAMES_REL + '/'))
    if len(led.pin_verified[src_f2]) != len(f2_used) or len(led.pin_verified[src_e2]) != len(e2_used):
        raise SystemExit('HARD STOP (B-2): a consumed cache file escaped digest verification')
    cache_ver = {
        'f2_cache': {'source': src_f2, 'n_pinned_in_source': n_f2_pins, 'n_consumed': len(f2_used),
                     'n_verified': len(led.pin_verified[src_f2]), 'n_mismatch': 0, 'enforced_before_use': True,
                     'on_mismatch_or_unpinned': 'ValueError (before the bytes are parsed)'},
        'e2_comparator': {'source': src_e2, 'n_pinned_in_source': n_e2_pins, 'n_consumed': len(e2_used),
                          'n_verified_against_r1_read_ledger': len(led.pin_verified[src_e2]),
                          'upstream_e2_hash_available': False,
                          'disclosure': 'no tracked E2 r2 receipt holds their SHA-256, so they were first pinned in '
                                        "F3's own Round-1 read_ledger.json; R2 enforces that pin before use"}}
    ledger_doc = {'schema_version': LEDGER_SCHEMA_R2, 'decision_id': DECISION_R2, 'parent_decision': DECISION,
                  'stage': 'F3 R2', 'date_jst': DATE_JST,
                  'evidence_split': 'dev only (single specimen Os80_IIb)',
                  'guard_rule': 'every path is checked for Os80_IIb_NN before any byte is read; reserved (03, 04, 09, '
                                '25, 27, 30, 34, 36), fold-locked (19, 20, 37) and Os80_IIb_05 paths are refused and '
                                'stop the run; F2 / E2 cache files must match their pinned SHA-256 before use',
                  'reserved_frames': list(RESERVED), 'fold_locked_frames': list(FOLD_LOCKED),
                  'upstream_verification_pre_all_match': pre['all_match'],
                  'upstream_verification_post_all_match': post['all_match'],
                  'cache_verification': cache_ver, **ledger}
    out_dir = REPO / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger_bytes = dumps(ledger_doc)
    add_bytes = dumps(addendum)
    S: dict[str, Any] = {
        'schema_version': SCHEMA_R2, 'decision_id': DECISION_R2, 'parent_decision': DECISION, 'stage': 'F3 R2',
        'date_jst': DATE_JST, 'evidence_split': 'dev only (single specimen Os80_IIb); no held-out or fresh data',
        'protocol_freeze_commit': FREEZE_COMMIT, 'protocol_freeze_sha256': PINNED_R1['protocol_freeze.json'],
        'f1_commit': F1_COMMIT, 'f1_custody_parity_sha256': PINNED_R1['f1_custody_parity.json'],
        'f2_commit': F2_COMMIT, 'summary_f1_f2_atlas_sha256': PINNED_R1['summary_f1_f2_atlas.json'],
        'atlas_frames_emdino_sha256': PINNED_R1['atlas_frames_emdino.csv'],
        'summary_f3_patterns_r1_sha256': PINNED_R1['summary_f3_patterns.json'],
        'read_ledger_r1_sha256': PINNED_R1['read_ledger.json'],
        'upstream_verification_pre': pre, 'upstream_verification_post': post,
        'r1_receipts_preserved': [{k: p[k] for k in ('file', 'expected', 'match')} for p in post['pinned_receipts']],
        'r1_reproduction': {'sections': sorted(sections), 'n_mismatches': len(mism),
                            'rule': 'every Round-1 key and value in these sections equals the R2 recomputation '
                                    '(same seed, same inputs); R2 adds keys and replaces verdict strings only'},
        'read_ledger_r2_sha256': sha256_bytes(ledger_bytes), 'f1_parity_addendum_r2_sha256': sha256_bytes(add_bytes),
        'read_ledger_summary': {k: ledger[k] for k in ('n_files', 'n_frames_read', 'n_reserved_frames_read',
                                                       'n_fold_locked_read', 'os80_iib_05_read', 'refused_requests')},
        'n_reserved_frames_read': ledger['n_reserved_frames_read'], 'n_fold_locked_read': ledger['n_fold_locked_read'],
        'os80_iib_05_read': ledger['os80_iib_05_read'],
        'f2_cache_verification': cache_ver,
        'attestations': {
            'n_reserved_frames_read': 'attested_and_guarded: computed from the R2 read ledger; Ledger.guard refuses a '
                                      'reserved path before any byte is read and a nonzero count stops the run',
            'n_fold_locked_read': 'attested_and_guarded (same mechanism)',
            'os80_iib_05_read': 'attested_and_guarded (same mechanism)',
            'loader_imports_or_code_from_PFM_Segmentation_main': 'attested (F1 runner literal; see '
                                                                 'f1_parity_addendum_r2.json attestations)',
            'pool_frames_never_training_input': "attested: rests on Member #1's firewall_audit.json (hashed read-only "
                                                'in Stage F1/F2, not re-derived)',
            'crop_hygiene': 'receipt-verified metadata; PNG bytes recomputed and compared in workbench mode only'},
        'compute': {'device': 'cpu', 'gpu_hours': 0.0, 'heavy_modules_imported': heavy, 'seed': args.seed,
                    'slice_bootstrap_seed': [args.seed, SLICE_BOOT_SEED_TAG, 'arm_index'],
                    'python': platform.python_version(), 'numpy': np.__version__,
                    'scipy': __import__('scipy').__version__},
        'f1_f2_recap': recap,
        'B2_scale_resolution': {'falsifiers': ['F1', 'F8'], 'acf': acf, 'axial': axial,
                                'tem_tier_counts_from_atlas': r1_sum['B2_scale_resolution']['tem_tier_counts_from_atlas'],
                                'tier_count_note': r1_sum['B2_scale_resolution']['tier_count_note'],
                                'r1_candid_notes_superseded': r1_sum['B2_scale_resolution']['candid_notes']},
        'B3_latent_modes': modes, 'B4_discontinuity_triage': tri, 'B5_ultrastructural_taxonomy': tax,
        'audit19_remediation_matrix': remediation_matrix_r2(r1_sum['audit19_remediation_matrix']),
        'protocol_deviations': protocol_deviations(data['freeze']),
        'honesty': list(HONESTY_R2), 'scope_disclosures': list(SCOPE_DISCLOSURES_R2),
        'commands': list(R2_COMMANDS), 'attribution': ATTRIBUTION_R2, 'r1_review_files': list(REVIEW_R1_REL),
        'stage_f4_review_status': 'Round 1 complete: blind dual-family review (gpt-6.3-astra, claude-fable-5-2) both '
                                  'REQUEST_CHANGES; DEC-41f.1 Round-2 remediation is additive; Round 2 review pending',
    }
    S['B2_scale_resolution']['candid_notes'] = candid_axial_notes_r2(axial, json.loads(dumps(acf)))
    S = strip_private(js(S))
    S['falsifier_summary'] = falsifier_summary_r2(S)
    for k, v in S['audit19_remediation_matrix'].items():
        for p in v['json_key_paths']:
            resolve_key_path(S, p)
    sb = dumps(S)
    S_doc = json.loads(sb)
    A_doc = json.loads(add_bytes)
    notes = notes_md_r2(S_doc, A_doc)
    hits = [(p, t) for p, s in walk_strings(S_doc) for t in find_forbidden(s)]
    hits += [(p, t) for p, s in walk_strings(A_doc) for t in find_forbidden(s)]
    hits += [('NOTES.md', t) for t in find_forbidden(notes)]
    if hits:
        raise SystemExit(f'HARD STOP (R-5): forbidden claim wording {hits[:5]}')
    sha_l = write_r2(out_dir, LEDGER_R2_NAME, ledger_bytes)
    sha_a = write_r2(out_dir, ADDENDUM_R2_NAME, add_bytes)
    sha_s = write_r2(out_dir, SUMMARY_R2_NAME, sb)
    sha_n = write_r2(out_dir, NOTES_NAME, notes.encode('utf-8'))
    owned = [f'{args.out_dir}/{n}' for n in sorted(R2_SIDECARS)] + \
        [f'{args.out_dir}/{s}' for s in sorted(R2_SIDECARS.values())] + \
        ['scripts/bm_1_11_biomedical_patterns.py', 'scripts/bm_1_11_emdino_f1_f2.py', 'tests/test_1_11_dec41f.py',
         MODEL_CARD_REL]
    sc = scan_outputs(owned)
    if sc['n_findings'] or sc['host_marker_hits']:
        raise SystemExit(f'HARD STOP (S-3): public_export scan {sc}')
    print(f'[F3 R2] done in {time.time() - t0:.1f} s: summary_r2 {sha_s}, read_ledger_r2 {sha_l}, addendum_r2 '
          f'{sha_a}, NOTES.md {sha_n}; {ledger["n_files"]} files read; F2 caches '
          f'{cache_ver["f2_cache"]["n_verified"]}/{cache_ver["f2_cache"]["n_consumed"]}, E2 '
          f'{cache_ver["e2_comparator"]["n_verified_against_r1_read_ledger"]}/{cache_ver["e2_comparator"]["n_consumed"]}; '
          f'public_export findings {sc["n_findings"]}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
