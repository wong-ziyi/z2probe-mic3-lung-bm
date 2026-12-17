#!/usr/bin/env python3
"""Evaluation harness, classical Sato ridge baseline, and 3D depth/tilt checks for Challenge 1.11 (lung BM).

    python scripts/mic_1_11_eval.py --manifest manifest.csv --split dev --method classical --out NEW_DIR

Supports per-image ``pixel_size_nm`` physical calibration, specimen/parent grouping across modalities (TEM, SBFSEM),
Z slices, format exports and augmentations, trinary reference masks (``1`` = reviewed BM foreground, ``0`` = confirmed
background, ``255`` = unreviewed/ignore), quarantine of ``label_status == "unknown"`` frames into ``exclusions.json``
(never scored as negative), classical Sato ridge segmentation without morphological gap closing, medial-axis physical
width matching with junction/endpoint/border/ignore exclusions, route continuity and 1-to-1 gap interval IoU matching,
3D Z-resolution veto screening, and synthetic 3D tilted-slab oblique-section verification.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image
from scipy.ndimage import convolve, distance_transform_edt, label, map_coordinates
from scipy.optimize import linear_sum_assignment
from scipy.special import erf
from skimage.filters import sato, threshold_local
from skimage.morphology import medial_axis

REPO_ROOT = Path(__file__).resolve().parents[1]
VALID_MODALITIES = {'TEM', 'SBFSEM'}
REVIEWED_STATUSES = {'reviewed', 'labelled', 'labeled'}
QUARANTINED_STATUSES = {'unknown', 'unverified', 'quarantined'}
ALLOWED_MASK_VALUES = {0, 1, 255}

_NEIGHBOR_KERNEL_8 = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=int)
_DILATE_KERNEL_3 = np.ones((3, 3), dtype=int)
_SHA256_HEX_RE = re.compile(r'^[0-9a-fA-F]{64}$')
_SPLIT_NAME_RE = re.compile(r'^[a-z0-9][a-z0-9_.-]*$')


# ================================================================ path & hash hygiene
def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fh:
        while chunk := fh.read(1 << 16):
            h.update(chunk)
    return h.hexdigest()


def _sha256_array(arr: np.ndarray) -> str:
    c_arr = np.ascontiguousarray(arr)
    header = f'{c_arr.dtype.str}:{c_arr.shape}:'.encode('utf-8')
    return hashlib.sha256(header + c_arr.tobytes()).hexdigest()


def _sanitize_path_label(raw: str | Path, base_dir: Path | None = None) -> str:
    """Convert any path into a clean relative POSIX label without host directories, usernames, or leaf stat calls."""
    p = Path(raw)
    if not p.is_absolute():
        parts = p.parts
        if '..' not in parts:
            return p.as_posix()
    abs_p = Path(os.path.abspath(p))
    if base_dir is not None:
        abs_base = Path(os.path.abspath(base_dir))
        try:
            return abs_p.relative_to(abs_base).as_posix()
        except ValueError:
            pass
    abs_repo = Path(os.path.abspath(REPO_ROOT))
    try:
        return abs_p.relative_to(abs_repo).as_posix()
    except ValueError:
        return p.name or '<path>'


def _sanitize_argv(argv: Sequence[str], manifest_dir: Path | None = None) -> list[str]:
    clean: list[str] = []
    path_flags = {'--manifest', '--out'}
    prev_flag = ''
    for idx, tok in enumerate(argv):
        if idx == 0 or prev_flag in path_flags or '/' in tok or '\\' in tok:
            if tok.startswith('--') and '=' in tok:
                k, v = tok.split('=', 1)
                clean.append(f'{k}={_sanitize_path_label(v, manifest_dir)}')
            elif tok.startswith('-'):
                clean.append(tok)
            else:
                clean.append(_sanitize_path_label(tok, manifest_dir))
        else:
            clean.append(tok)
        prev_flag = tok if tok.startswith('--') else ''
    return clean


def _git_commit() -> str:
    try:
        proc = subprocess.run(
            ['git', 'rev-parse', 'HEAD'],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except OSError:
        pass
    return 'unknown'


# ================================================================ file I/O & array checks
def load_array_2d(path: Path) -> np.ndarray:
    """Load a 2D grayscale image or mask array from .npy, .tif/.tiff, or .png without pickle."""
    if not path.is_file():
        raise FileNotFoundError(f'Missing input file: {_sanitize_path_label(path)}')
    suffix = path.suffix.lower()
    if suffix == '.npy':
        arr = np.load(path, allow_pickle=False)
    elif suffix in {'.tif', '.tiff', '.png'}:
        with Image.open(path) as im:
            arr = np.asarray(im)
    else:
        raise ValueError(f'Unsupported 2D array format {suffix!r} for {_sanitize_path_label(path)}')
    if arr.ndim == 3 and arr.shape[2] in (3, 4):
        rgb = arr[..., :3]
        if np.array_equal(rgb[..., 0], rgb[..., 1]) and np.array_equal(rgb[..., 0], rgb[..., 2]):
            arr = rgb[..., 0]
        else:
            raise ValueError(f'Expected 2D grayscale array, got colour shape {arr.shape}')
    if arr.ndim != 2:
        raise ValueError(f'Expected 2D array, got shape {arr.shape}')
    if arr.shape[0] < 2 or arr.shape[1] < 2:
        raise ValueError(f'2D array too small: {arr.shape}')
    if not np.all(np.isfinite(arr)):
        raise ValueError(f'Non-finite values in {_sanitize_path_label(path)}')
    return arr


def validate_trinary_mask(mask: np.ndarray, expected_shape: tuple[int, int] | None = None) -> np.ndarray:
    """Validate trinary mask values in {0, 1, 255} and return uint8 array."""
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f'Trinary mask must be 2D, got shape {arr.shape}')
    if expected_shape is not None and arr.shape != expected_shape:
        raise ValueError(f'Mask shape {arr.shape} does not match image shape {expected_shape}')
    if arr.dtype == bool:
        return arr.astype(np.uint8)
    if not np.all(np.isfinite(arr)):
        raise ValueError('Trinary mask contains non-finite values')
    rounded = np.rint(arr)
    if not np.all(np.abs(arr - rounded) <= 1e-6):
        raise ValueError('Trinary mask contains non-integer values')
    int_vals = set(np.unique(rounded.astype(np.int64)).tolist())
    bad = int_vals - ALLOWED_MASK_VALUES
    if bad:
        raise ValueError(f'Invalid trinary mask values {sorted(bad)}; allowed values are {sorted(ALLOWED_MASK_VALUES)}')
    return rounded.astype(np.uint8)


def load_route(path: Path, expected_shape: tuple[int, int]) -> list[np.ndarray]:
    """Load an expected BM route as one or more ordered (N, 2) float64 [row, col] polylines."""
    if not path.is_file():
        raise FileNotFoundError(f'Missing route file: {_sanitize_path_label(path)}')
    suffix = path.suffix.lower()
    if suffix == '.json':
        payload = json.loads(path.read_text(encoding='utf-8'))
        if isinstance(payload, dict):
            raw_lines = payload.get('polylines')
            if raw_lines is None:
                pts = payload.get('points')
                if pts is None:
                    raise ValueError('Route JSON dict must contain "points" or "polylines"')
                raw_lines = [pts]
        elif isinstance(payload, list) and payload:
            if isinstance(payload[0], list) and payload[0] and isinstance(payload[0][0], list):
                raw_lines = payload
            else:
                raw_lines = [payload]
        else:
            raise ValueError('Invalid route JSON structure')
        chains: list[np.ndarray] = []
        for line in raw_lines:
            arr = np.asarray(line, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 2:
                raise ValueError(f'Each route polyline must have shape (N>=2, 2), got {arr.shape}')
            chains.append(arr)
        return chains
    arr2d = load_array_2d(path)
    if arr2d.ndim == 2 and arr2d.shape[1] == 2 and arr2d.shape != expected_shape:
        if arr2d.shape[0] < 2:
            raise ValueError('Polyline route .npy must have at least 2 points')
        return [arr2d.astype(np.float64)]
    if arr2d.shape != expected_shape:
        raise ValueError(f'Route mask shape {arr2d.shape} does not match image shape {expected_shape}')
    skel = medial_axis(arr2d > 0, rng=0)
    return _trace_skeleton_chains(skel)


# ================================================================ manifest & specimen grouping
@dataclass
class ManifestRow:
    frame_id: str
    split: str
    modality: str
    specimen_id: str
    parent_id: str
    pixel_size_nm: float
    label_status: str
    image_path: Path
    mask_path: Path | None
    pred_path: Path | None
    route_path: Path | None
    z_index: str
    canonical_stem: str
    augmentation_of: str
    proven_independent: bool
    polarity_override: str
    group_id: str = ''
    image_file_sha256: str = ''
    image_array_sha256: str = ''
    preregistered_image_sha256: str = ''
    disk_status: str = 'unopened'


def _normalize_modality(raw: str) -> str:
    norm = raw.strip().upper().replace('-', '').replace('_', '')
    if norm not in VALID_MODALITIES:
        raise ValueError(f'Unsupported modality {raw!r}; expected TEM or SBFSEM')
    return norm


def _canonical_export_stem(image_rel: str, explicit_stem: str = '') -> str:
    """Collapse .tif/.tiff/.nxs/.npy/.png extensions so duplicate TIFF/NeXus exports share one stem."""
    if explicit_stem.strip():
        base = Path(explicit_stem.strip()).name
    else:
        base = Path(image_rel.strip()).name
    low = base.lower()
    for ext in ('.tiff', '.tif', '.nxs', '.npy', '.png'):
        if low.endswith(ext):
            base = base[: -len(ext)]
            low = base.lower()
            break
    for tag in ('_nexus', '_nxs', '_tiff', '_tif'):
        if low.endswith(tag):
            base = base[: -len(tag)]
            break
    return base.strip().lower()


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def validate_manifest_metadata(manifest_path: Path) -> list[ManifestRow]:
    """Validate manifest CSV schema, preregistered hashes, stems, and cross-split grouping with zero payload file reads."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f'Manifest not found: {_sanitize_path_label(manifest_path)}')
    base_dir = manifest_path.parent
    with manifest_path.open('r', encoding='utf-8', newline='') as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError('Manifest CSV is empty or missing header')
        required_cols = {'frame_id', 'split', 'modality', 'pixel_size_nm', 'label_status', 'image_path'}
        missing = required_cols - set(reader.fieldnames)
        if missing:
            raise ValueError(f'Manifest missing required columns: {sorted(missing)}')
        if 'specimen_id' not in reader.fieldnames and 'parent_id' not in reader.fieldnames:
            raise ValueError('Manifest must provide specimen_id and/or parent_id column')
        raw_rows = list(reader)

    if not raw_rows:
        raise ValueError('Manifest contains zero rows')

    rows: list[ManifestRow] = []
    seen_frame_ids: set[str] = set()
    seen_stems: dict[tuple[str, str], str] = {}
    seen_prereg_hashes: dict[str, str] = {}

    for idx, r in enumerate(raw_rows):
        frame_id = (r.get('frame_id') or '').strip()
        if not frame_id:
            raise ValueError(f'Row {idx + 1}: empty frame_id')
        if frame_id in seen_frame_ids:
            raise ValueError(f'Duplicate frame_id {frame_id!r} in manifest')
        seen_frame_ids.add(frame_id)

        split = (r.get('split') or '').strip().lower()
        if not split:
            raise ValueError(f'Frame {frame_id!r}: empty split')
        if not _SPLIT_NAME_RE.fullmatch(split):
            raise ValueError(f'Frame {frame_id!r}: invalid split {split!r}')

        modality = _normalize_modality(r.get('modality') or '')
        specimen_id = (r.get('specimen_id') or '').strip()
        parent_id = (r.get('parent_id') or '').strip()
        if not specimen_id and not parent_id:
            raise ValueError(f'Frame {frame_id!r}: both specimen_id and parent_id are empty')
        if not specimen_id:
            specimen_id = parent_id
        if not parent_id:
            parent_id = specimen_id

        try:
            px_nm = float((r.get('pixel_size_nm') or '').strip())
        except ValueError as exc:
            raise ValueError(f'Frame {frame_id!r}: non-numeric pixel_size_nm') from exc
        if not math.isfinite(px_nm) or px_nm <= 0.0:
            raise ValueError(f'Frame {frame_id!r}: pixel_size_nm must be finite > 0, got {px_nm}')

        raw_status = (r.get('label_status') or '').strip().lower()
        if raw_status in REVIEWED_STATUSES:
            label_status = 'reviewed'
        elif raw_status in QUARANTINED_STATUSES:
            label_status = raw_status
        else:
            raise ValueError(
                f'Frame {frame_id!r}: unsupported label_status {raw_status!r}; '
                f'expected one of {sorted(REVIEWED_STATUSES | QUARANTINED_STATUSES)}'
            )

        img_rel = (r.get('image_path') or '').strip()
        if not img_rel:
            raise ValueError(f'Frame {frame_id!r}: missing image_path')
        img_path = (base_dir / img_rel) if not Path(img_rel).is_absolute() else Path(img_rel)

        raw_prereg_sha = (r.get('image_sha256') or '').strip()
        prereg_sha = ''
        if raw_prereg_sha:
            if not _SHA256_HEX_RE.fullmatch(raw_prereg_sha):
                raise ValueError(
                    f'Frame {frame_id!r}: malformed preregistered image_sha256 {raw_prereg_sha!r}; '
                    'expected 64 hexadecimal characters'
                )
            prereg_sha = raw_prereg_sha.lower()
            if prereg_sha in seen_prereg_hashes:
                other = seen_prereg_hashes[prereg_sha]
                raise ValueError(f'Duplicate image SHA-256 hash between {other!r} and {frame_id!r}')
            seen_prereg_hashes[prereg_sha] = frame_id

        canonical_stem = _canonical_export_stem(img_rel, r.get('source_stem') or '')
        stem_key = (modality, canonical_stem)
        if canonical_stem and stem_key in seen_stems:
            other = seen_stems[stem_key]
            raise ValueError(
                f'Uncollapsed duplicate export stem {canonical_stem!r} between {other!r} and {frame_id!r}'
            )
        if canonical_stem:
            seen_stems[stem_key] = frame_id

        aug_of = (r.get('augmentation_of') or '').strip()
        if aug_of:
            aug_stem = '' if aug_of.endswith(('/', '\\')) else _canonical_export_stem(aug_of)
            if aug_of == frame_id or (
                canonical_stem and (aug_of.lower() == canonical_stem or (aug_stem and aug_stem == canonical_stem))
            ):
                raise ValueError(f'Frame {frame_id!r}: self-referential augmentation_of {aug_of!r}')

        mask_rel = (r.get('mask_path') or '').strip()
        mask_path = ((base_dir / mask_rel) if not Path(mask_rel).is_absolute() else Path(mask_rel)) if mask_rel else None

        pred_rel = (r.get('pred_path') or '').strip()
        pred_path = ((base_dir / pred_rel) if not Path(pred_rel).is_absolute() else Path(pred_rel)) if pred_rel else None

        route_rel = (r.get('route_path') or '').strip()
        route_path = (
            ((base_dir / route_rel) if not Path(route_rel).is_absolute() else Path(route_rel)) if route_rel else None
        )

        proven_indep = (r.get('proven_independent') or '').strip().lower() in {'1', 'true', 'yes'}
        polarity_override = (r.get('polarity') or '').strip().lower()
        if polarity_override and polarity_override not in {'auto', 'dark', 'bright'}:
            raise ValueError(f'Frame {frame_id!r}: invalid polarity {polarity_override!r}')

        unopened_tag = 'unopened_excluded' if split == 'exclude' else 'unopened_other_split'
        rows.append(
            ManifestRow(
                frame_id=frame_id,
                split=split,
                modality=modality,
                specimen_id=specimen_id,
                parent_id=parent_id,
                pixel_size_nm=px_nm,
                label_status=label_status,
                image_path=img_path,
                mask_path=mask_path,
                pred_path=pred_path,
                route_path=route_path,
                z_index=(r.get('z_index') or '').strip(),
                canonical_stem=canonical_stem,
                augmentation_of=aug_of,
                proven_independent=proven_indep,
                polarity_override=polarity_override,
                image_file_sha256=prereg_sha or unopened_tag,
                image_array_sha256=unopened_tag,
                preregistered_image_sha256=prereg_sha,
                disk_status='unopened',
            )
        )

    # Connected-component grouping across specimen_id, parent_id, SBFSEM Z stack, stems, and augmentations
    uf = _UnionFind(len(rows))
    by_specimen: dict[str, int] = {}
    by_parent: dict[str, int] = {}
    by_frame: dict[str, int] = {row.frame_id: i for i, row in enumerate(rows)}
    by_stem: dict[str, int] = {}
    first_unproven_sbfsem: int | None = None

    for i, row in enumerate(rows):
        if row.specimen_id in by_specimen:
            uf.union(i, by_specimen[row.specimen_id])
        else:
            by_specimen[row.specimen_id] = i

        if row.parent_id in by_parent:
            uf.union(i, by_parent[row.parent_id])
        else:
            by_parent[row.parent_id] = i

        if row.canonical_stem:
            if row.canonical_stem in by_stem:
                uf.union(i, by_stem[row.canonical_stem])
            else:
                by_stem[row.canonical_stem] = i

        if row.modality == 'SBFSEM' and not row.proven_independent:
            if first_unproven_sbfsem is not None:
                uf.union(i, first_unproven_sbfsem)
            else:
                first_unproven_sbfsem = i

    aug_parent_idx: dict[int, int] = {}
    for i, row in enumerate(rows):
        if row.augmentation_of:
            aug_stem = '' if row.augmentation_of.endswith(('/', '\\')) else _canonical_export_stem(row.augmentation_of)
            if row.augmentation_of in by_frame:
                target_idx = by_frame[row.augmentation_of]
            elif row.augmentation_of.lower() in by_stem:
                target_idx = by_stem[row.augmentation_of.lower()]
            elif aug_stem and aug_stem in by_stem:
                target_idx = by_stem[aug_stem]
            else:
                raise ValueError(
                    f'Frame {row.frame_id!r}: unresolved augmentation_of reference {row.augmentation_of!r}'
                )
            if target_idx == i:
                raise ValueError(f'Frame {row.frame_id!r}: self-referential augmentation_of {row.augmentation_of!r}')
            aug_parent_idx[i] = target_idx
            uf.union(i, target_idx)

    for start_idx in aug_parent_idx:
        seen_chain = {start_idx}
        curr_idx = aug_parent_idx[start_idx]
        while curr_idx in aug_parent_idx:
            if curr_idx in seen_chain:
                row = rows[start_idx]
                raise ValueError(
                    f'Frame {row.frame_id!r}: cyclic augmentation_of reference {row.augmentation_of!r}'
                )
            seen_chain.add(curr_idx)
            curr_idx = aug_parent_idx[curr_idx]

    comp_members: dict[int, list[int]] = {}
    for i in range(len(rows)):
        comp_members.setdefault(uf.find(i), []).append(i)

    for indices in comp_members.values():
        spec_names = sorted({rows[i].specimen_id for i in indices})
        group_id = spec_names[0] if len(spec_names) == 1 else '+'.join(spec_names)
        active_splits = sorted({rows[i].split for i in indices if rows[i].split != 'exclude'})
        if len(active_splits) > 1:
            involved = [f'{rows[i].frame_id}({rows[i].split})' for i in indices]
            raise ValueError(
                f'Cross-split specimen/parent collision in group {group_id!r} across splits {active_splits}: '
                f'{", ".join(involved)}'
            )
        for i in indices:
            rows[i].group_id = group_id

    return rows


def load_and_validate_manifest(
    manifest_path: Path,
    method: str,
    target_split: str | None = None,
) -> list[ManifestRow]:
    """Validate manifest metadata first, then open/hash payload files strictly within ``target_split``.

    ``target_split`` is mandatory; omitting it or passing ``None`` / ``'exclude'`` raises ``ValueError`` before any
    disk access. Rows with ``split == 'exclude'`` or ``split != target_split`` never have ``image_path``,
    ``mask_path``, ``pred_path``, or ``route_path`` opened, decoded, or hashed from disk. Authorized target-split
    rows decode and hash ``image_path`` (catching intra-split duplicates and preregistered ``image_sha256``
    mismatches across all rows) and open ``mask_path`` / ``pred_path`` / ``route_path`` only when
    ``label_status == 'reviewed'``.
    """
    if method not in {'classical', 'precomputed'}:
        raise ValueError(f'Unsupported --method {method!r}; expected classical or precomputed')
    if target_split is None or not isinstance(target_split, str):
        raise ValueError('Explicit target_split is required for load_and_validate_manifest')
    norm_target_split = target_split.strip().lower()
    if not norm_target_split or norm_target_split == 'exclude' or not _SPLIT_NAME_RE.fullmatch(norm_target_split):
        raise ValueError(f'Invalid target --split {target_split!r}')

    rows = validate_manifest_metadata(manifest_path)

    seen_file_hashes: dict[str, str] = {
        row.preregistered_image_sha256: row.frame_id
        for row in rows
        if row.preregistered_image_sha256
    }
    seen_array_hashes: dict[str, str] = {}

    for row in rows:
        if row.split == 'exclude':
            row.disk_status = 'unopened'
            row.image_file_sha256 = row.preregistered_image_sha256 or 'unopened_excluded'
            row.image_array_sha256 = 'unopened_excluded'
            continue
        if row.split != norm_target_split:
            row.disk_status = 'unopened'
            row.image_file_sha256 = row.preregistered_image_sha256 or 'unopened_other_split'
            row.image_array_sha256 = 'unopened_other_split'
            continue

        if row.label_status == 'reviewed':
            if row.mask_path is None:
                raise ValueError(f'Reviewed frame {row.frame_id!r} is missing mask_path')
            if method == 'precomputed' and row.pred_path is None:
                raise ValueError(f'Frame {row.frame_id!r}: --method precomputed requires pred_path')

        img_arr = load_array_2d(row.image_path)
        file_sha = _sha256_file(row.image_path)
        arr_sha = _sha256_array(img_arr)

        if row.preregistered_image_sha256 and file_sha != row.preregistered_image_sha256:
            raise ValueError(
                f'Frame {row.frame_id!r}: image file SHA-256 {file_sha} does not match '
                f'preregistered image_sha256 {row.preregistered_image_sha256}'
            )

        existing_owner = seen_file_hashes.get(file_sha)
        if existing_owner is not None and existing_owner != row.frame_id:
            raise ValueError(f'Duplicate image SHA-256 hash between {existing_owner!r} and {row.frame_id!r}')
        seen_file_hashes[file_sha] = row.frame_id

        if arr_sha in seen_array_hashes:
            other = seen_array_hashes[arr_sha]
            raise ValueError(f'Duplicate image pixel-content SHA-256 hash between {other!r} and {row.frame_id!r}')
        seen_array_hashes[arr_sha] = row.frame_id

        row.image_file_sha256 = file_sha
        row.image_array_sha256 = arr_sha
        row.disk_status = 'opened'

        if row.label_status == 'reviewed':
            assert row.mask_path is not None
            mask_arr = load_array_2d(row.mask_path)
            validate_trinary_mask(mask_arr, expected_shape=img_arr.shape)

            if method == 'precomputed':
                assert row.pred_path is not None
                pred_arr = load_array_2d(row.pred_path)
                if pred_arr.shape != img_arr.shape:
                    raise ValueError(
                        f'Frame {row.frame_id!r}: pred_path shape {pred_arr.shape} != image shape {img_arr.shape}'
                    )

            if row.route_path is not None:
                load_route(row.route_path, expected_shape=img_arr.shape)

    return rows


# ================================================================ classical Sato ridge baseline
def detect_polarity(image: np.ndarray, requested: str = 'auto') -> str:
    """Determine dark vs bright ridge polarity from image intensity quantiles (strictly label-free)."""
    mode = requested.strip().lower() if requested else 'auto'
    if mode in {'dark', 'bright'}:
        return mode
    if mode != 'auto':
        raise ValueError(f'Unsupported polarity mode {requested!r}')
    arr = np.asarray(image, dtype=np.float64)
    p5, p50, p95 = np.percentile(arr, [5.0, 50.0, 95.0])
    return 'dark' if (p50 - p5) >= (p95 - p50) else 'bright'


def segment_classical_sato(
    image: np.ndarray,
    pixel_size_nm: float,
    *,
    target_width_min_nm: float = 30.0,
    target_width_max_nm: float = 200.0,
    polarity: str = 'auto',
    n_sigmas: int = 6,
) -> tuple[np.ndarray, str]:
    """Segment BM ridge via physical-scale Sato filter + local mean-std thresholding without gap closing."""
    if not math.isfinite(pixel_size_nm) or pixel_size_nm <= 0.0:
        raise ValueError(f'pixel_size_nm must be finite > 0, got {pixel_size_nm}')
    if target_width_min_nm <= 0.0 or target_width_max_nm < target_width_min_nm:
        raise ValueError(f'Invalid target width bounds [{target_width_min_nm}, {target_width_max_nm}] nm')

    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError(f'Expected 2D image, got shape {img.shape}')
    if np.ptp(img) <= 1e-12:
        chosen_pol = 'dark' if polarity == 'auto' else polarity
        return np.zeros(img.shape, dtype=bool), chosen_pol

    chosen_polarity = detect_polarity(img, polarity)
    black_ridges = chosen_polarity == 'dark'

    med = float(np.median(img))
    mad = float(1.4826 * np.median(np.abs(img - med)))
    scale = mad if mad > 1e-9 else float(np.std(img))
    if scale <= 1e-12:
        return np.zeros(img.shape, dtype=bool), chosen_polarity

    oriented = (med - img) / scale if black_ridges else (img - med) / scale

    # Map physical target BM width bounds in nm to pixel sigmas via pixel_size_nm
    w_min_px = max(2.0, target_width_min_nm / pixel_size_nm)
    w_max_px = max(w_min_px + 1.0, target_width_max_nm / pixel_size_nm)
    sigma_min = max(0.8, 0.22 * w_min_px)
    sigma_max = max(sigma_min + 0.5, 0.40 * w_max_px)
    sigmas = np.linspace(sigma_min, sigma_max, max(2, int(n_sigmas)))

    resp = sato(img, sigmas=sigmas, black_ridges=black_ridges, mode='reflect')
    if float(np.max(resp)) <= 1e-12:
        return np.zeros(img.shape, dtype=bool), chosen_polarity

    resp_med = float(np.median(resp))
    resp_mad = float(1.4826 * np.median(np.abs(resp - resp_med)))
    resp_floor = max(resp_mad, float(np.std(resp)) * 0.25, 1e-12)

    h, w = img.shape
    max_odd = (min(h, w) - 1) | 1
    if max_odd < 3:
        max_odd = 3
    block = int(round(3.5 * w_max_px)) | 1
    block = max(min(15, max_odd), min(block, max_odd))
    if block % 2 == 0:
        block = max(3, block - 1)

    # Local window mean-std adaptive thresholding on Sato response and oriented intensity
    sato_mean = threshold_local(resp, block_size=block, method='gaussian', mode='reflect')
    sato_sq = threshold_local(resp * resp, block_size=block, method='gaussian', mode='reflect')
    sato_std = np.sqrt(np.maximum(0.0, sato_sq - sato_mean * sato_mean))

    int_mean = threshold_local(oriented, block_size=block, method='gaussian', mode='reflect')
    int_sq = threshold_local(oriented * oriented, block_size=block, method='gaussian', mode='reflect')
    int_std = np.sqrt(np.maximum(0.0, int_sq - int_mean * int_mean))

    sato_core = resp > np.maximum(sato_mean + 0.75 * sato_std, resp_med + 3.5 * resp_floor)
    ridge_band = (oriented > (int_mean + np.maximum(0.35 * int_std, 1.5))) & (resp > (resp_med + 1.0 * resp_floor))

    # Keep only candidate bands anchored by strong Sato ridge cores (strictly NO morphological closing)
    band_lbl, n_comp = label(ridge_band, structure=_DILATE_KERNEL_3)
    if n_comp == 0 or not np.any(sato_core):
        return np.zeros(img.shape, dtype=bool), chosen_polarity

    anchored_ids = np.unique(band_lbl[sato_core])
    anchored_ids = anchored_ids[anchored_ids > 0]
    if anchored_ids.size == 0:
        return np.zeros(img.shape, dtype=bool), chosen_polarity
    mask = np.isin(band_lbl, anchored_ids)

    # Remove tiny isolated noise speckles without morphological closing
    min_speckle_px = max(9, int(round(w_min_px * w_min_px)))
    clean_lbl, n_clean = label(mask, structure=_DILATE_KERNEL_3)
    if n_clean > 0:
        counts = np.bincount(clean_lbl.ravel())
        keep = counts >= min_speckle_px
        keep[0] = False
        mask = keep[clean_lbl]

    return mask.astype(bool), chosen_polarity


# ================================================================ skeleton tracing & medial width matching
def _prune_corner_bisector_spurs(skel: np.ndarray, edt_px: np.ndarray) -> np.ndarray:
    """Remove short medial-axis square-cap corner bisector spurs that taper to 1 px inside a junction disk."""
    cleaned = skel.astype(bool).copy()
    for _ in range(3):
        deg = convolve(cleaned.astype(int), _NEIGHBOR_KERNEL_8, mode='constant', cval=0) * cleaned
        junc = cleaned & (deg >= 3)
        if not np.any(junc):
            break
        branch_mask = cleaned & (~junc)
        b_lbl, n_b = label(branch_mask, structure=_DILATE_KERNEL_3)
        if n_b == 0:
            break
        junc_dil = convolve(junc.astype(int), _DILATE_KERNEL_3, mode='constant', cval=0) > 0
        pruned = False
        for bid in range(1, n_b + 1):
            comp = b_lbl == bid
            pts = np.argwhere(comp)
            pts_deg = deg[pts[:, 0], pts[:, 1]]
            if not np.any(pts_deg <= 1) or not np.any(junc_dil[pts[:, 0], pts[:, 1]]):
                continue
            comp_dil = convolve(comp.astype(int), _DILATE_KERNEL_3, mode='constant', cval=0) > 0
            adj_j = np.argwhere(junc & comp_dil)
            if adj_j.size == 0:
                continue
            r_attach = float(np.max(edt_px[adj_j[:, 0], adj_j[:, 1]]))
            # Check that every pixel of this spur lies within the diagonal corner reach of the junction disk
            # and tapers down to a 1-pixel corner tip (edt <= 1.5), distinguishing it from any real branch.
            d_to_j = np.min(
                np.sqrt(((pts[:, None, :] - adj_j[None, :, :]) ** 2).sum(axis=2)),
                axis=1,
            )
            tip_pts = pts[pts_deg <= 1]
            min_tip_edt = float(np.min(edt_px[tip_pts[:, 0], tip_pts[:, 1]]))
            if float(np.max(d_to_j)) <= (math.sqrt(2.0) * r_attach + 1.75) and min_tip_edt <= 1.6:
                cleaned[comp] = False
                pruned = True
        if not pruned:
            break
    return cleaned


def _order_chain_pixels(comp_mask: np.ndarray) -> np.ndarray:
    """Order an 8-connected degree<=2 skeleton branch component into an (N, 2) [row, col] sequence."""
    pts = np.argwhere(comp_mask)
    if len(pts) <= 1:
        return pts.astype(np.float64)
    deg = convolve(comp_mask.astype(int), _NEIGHBOR_KERNEL_8, mode='constant', cval=0) * comp_mask
    ends = np.argwhere(comp_mask & (deg <= 1))
    start = tuple(ends[0].tolist()) if len(ends) > 0 else tuple(pts[0].tolist())

    coord_set = {tuple(p.tolist()) for p in pts}
    visited = {start}
    ordered = [start]
    curr = start
    offsets_4 = ((-1, 0), (1, 0), (0, -1), (0, 1))
    offsets_diag = ((-1, -1), (-1, 1), (1, -1), (1, 1))

    while len(visited) < len(coord_set):
        nxt = None
        for dr, dc in offsets_4 + offsets_diag:
            cand = (curr[0] + dr, curr[1] + dc)
            if cand in coord_set and cand not in visited:
                nxt = cand
                break
        if nxt is None:
            # Fallback to nearest unvisited pixel if minor 2x2 skeleton clump remained
            rem = np.array(sorted(coord_set - visited), dtype=int)
            d2 = (rem[:, 0] - curr[0]) ** 2 + (rem[:, 1] - curr[1]) ** 2
            nxt = tuple(rem[int(np.argmin(d2))].tolist())
        visited.add(nxt)
        ordered.append(nxt)
        curr = nxt
    return np.asarray(ordered, dtype=np.float64)


def _trace_skeleton_chains(skel: np.ndarray) -> list[np.ndarray]:
    deg = convolve(skel.astype(int), _NEIGHBOR_KERNEL_8, mode='constant', cval=0) * skel
    branch_mask = skel & (deg < 3)
    lbl, n_b = label(branch_mask, structure=_DILATE_KERNEL_3)
    chains: list[np.ndarray] = []
    for bid in range(1, n_b + 1):
        chain = _order_chain_pixels(lbl == bid)
        if len(chain) >= 2:
            chains.append(chain)
    return chains


@dataclass
class SampledWidthSite:
    branch_id: int
    row: float
    col: float
    tangent_r: float
    tangent_c: float
    width_nm: float
    arc_weight_nm: float


def extract_medial_widths(
    binary_mask: np.ndarray,
    pixel_size_nm: float,
    *,
    ignore_mask: np.ndarray | None = None,
    ambiguous_mask: np.ndarray | None = None,
    arc_step_nm: float = 10.0,
    precomputed_skeleton: np.ndarray | None = None,
) -> dict[str, Any]:
    """Extract medial axis, apply exclusions (a)-(c), and sample physical widths (2 * edt_px * pixel_size_nm)."""
    if not math.isfinite(pixel_size_nm) or pixel_size_nm <= 0.0:
        raise ValueError(f'pixel_size_nm must be finite > 0, got {pixel_size_nm}')
    if arc_step_nm <= 0.0:
        raise ValueError(f'arc_step_nm must be > 0, got {arc_step_nm}')

    fg = np.asarray(binary_mask, dtype=bool)
    h, w = fg.shape
    ign = np.zeros((h, w), dtype=bool) if ignore_mask is None else np.asarray(ignore_mask, dtype=bool)
    amb = np.zeros((h, w), dtype=bool) if ambiguous_mask is None else np.asarray(ambiguous_mask, dtype=bool)
    if ign.shape != (h, w) or amb.shape != (h, w):
        raise ValueError('ignore_mask / ambiguous_mask shape mismatch')
    if precomputed_skeleton is not None:
        pre_skel = np.asarray(precomputed_skeleton, dtype=bool)
        if pre_skel.shape != (h, w):
            raise ValueError('precomputed_skeleton shape mismatch')
    else:
        pre_skel = None

    if not np.any(fg):
        empty = np.zeros((h, w), dtype=bool)
        return {
            'raw_skeleton': empty,
            'pruned_skeleton': empty,
            'valid_skeleton': empty,
            'edt_px': np.zeros((h, w), dtype=np.float64),
            'junction_mask': empty,
            'endpoint_mask': empty,
            'excluded_junction_or_endpoint': empty,
            'excluded_border_or_ignore': empty,
            'excluded_ambiguous': empty,
            'sites': [],
            'widths_nm': np.empty(0, dtype=np.float64),
            'eligible_length_nm': 0.0,
        }

    raw_skel = medial_axis(fg, rng=0) if pre_skel is None else pre_skel.copy()
    edt_px = distance_transform_edt(fg)
    skel = _prune_corner_bisector_spurs(raw_skel, edt_px)

    # Skeleton pixels lying directly inside ignore (255) are non-evaluable
    deg = convolve(skel.astype(int), _NEIGHBOR_KERNEL_8, mode='constant', cval=0) * skel
    junction_mask = skel & (deg >= 3)
    # Only interior free ends (not touching image border where continuation was simply cropped by FOV)
    # Wait: border touching is already excluded by (b) disk touches image border!
    # Any degree <= 1 pixel on skel is a skeleton endpoint.
    endpoint_mask = skel & (deg <= 1)

    skel_coords = np.argwhere(skel)
    junc_coords = np.argwhere(junction_mask)
    end_coords = np.argwhere(endpoint_mask)

    excl_junc_end = np.zeros((h, w), dtype=bool)
    excl_border_ign = np.zeros((h, w), dtype=bool)
    excl_ambig = np.zeros((h, w), dtype=bool)

    dist_ign = distance_transform_edt(~ign) if np.any(ign) else np.full((h, w), np.inf)
    dist_amb = distance_transform_edt(~amb) if np.any(amb) else np.full((h, w), np.inf)

    # Branch labels after removing junctions
    branch_only = skel & (~junction_mask)
    branch_lbl, n_branches = label(branch_only, structure=_DILATE_KERNEL_3)

    for r, c in skel_coords:
        rad = float(edt_px[r, c])
        # (a) Junctions (deg >= 3) and sites within 1 * local_radius of junctions or endpoints
        is_je = bool(junction_mask[r, c] or endpoint_mask[r, c])
        if not is_je and len(junc_coords) > 0:
            j_rads = edt_px[junc_coords[:, 0], junc_coords[:, 1]]
            d_j = np.sqrt((junc_coords[:, 0] - r) ** 2 + (junc_coords[:, 1] - c) ** 2)
            if bool(np.any(d_j <= np.maximum(rad, j_rads) + 1e-6)):
                is_je = True
        if not is_je and len(end_coords) > 0:
            e_rads = edt_px[end_coords[:, 0], end_coords[:, 1]]
            d_e = np.sqrt((end_coords[:, 0] - r) ** 2 + (end_coords[:, 1] - c) ** 2)
            if bool(np.any(d_e <= np.maximum(rad, e_rads) + 1e-6)):
                is_je = True
        if is_je:
            excl_junc_end[r, c] = True

        # (b) Disk touches image borders or 255 ignore pixels
        d_border = float(min(r + 1, h - r, c + 1, w - c))
        if ign[r, c] or d_border <= (rad + 0.5) or float(dist_ign[r, c]) <= (rad + 1.0):
            excl_border_ign[r, c] = True

        # (c) Ambiguous / multi-layer crossing regions
        if amb[r, c] or float(dist_amb[r, c]) <= (rad + 1.0):
            excl_ambig[r, c] = True
        elif branch_lbl[r, c] > 0:
            own_b = int(branch_lbl[r, c])
            r0 = max(0, int(math.floor(r - rad)))
            r1 = min(h, int(math.ceil(r + rad)) + 1)
            c0 = max(0, int(math.floor(c - rad)))
            c1 = min(w, int(math.ceil(c + rad)) + 1)
            sub_b = branch_lbl[r0:r1, c0:c1]
            other_pts = np.argwhere((sub_b > 0) & (sub_b != own_b))
            if len(other_pts) > 0:
                d_oth = np.sqrt((other_pts[:, 0] + r0 - r) ** 2 + (other_pts[:, 1] + c0 - c) ** 2)
                if bool(np.any(d_oth <= rad + 1e-6)):
                    excl_ambig[r, c] = True

    valid_skel = skel & (~excl_junc_end) & (~excl_border_ign) & (~excl_ambig)

    # Sample valid sites at equal physical arc steps along each branch
    sites: list[SampledWidthSite] = []
    eligible_length_nm = 0.0

    for bid in range(1, n_branches + 1):
        chain = _order_chain_pixels(branch_lbl == bid)
        n_pts = len(chain)
        if n_pts == 0:
            continue
        rows_i = chain[:, 0].astype(int)
        cols_i = chain[:, 1].astype(int)
        valid_flags = valid_skel[rows_i, cols_i]
        if not np.any(valid_flags):
            continue

        if n_pts == 1:
            if valid_flags[0]:
                w_nm = float(2.0 * edt_px[rows_i[0], cols_i[0]] * pixel_size_nm)
                seg_nm = float(pixel_size_nm)
                eligible_length_nm += seg_nm
                sites.append(SampledWidthSite(bid, float(rows_i[0]), float(cols_i[0]), 0.0, 1.0, w_nm, seg_nm))
            continue

        diffs = np.diff(chain, axis=0)
        step_nm = np.hypot(diffs[:, 0], diffs[:, 1]) * pixel_size_nm
        cum_s = np.concatenate(([0.0], np.cumsum(step_nm)))

        # Tangents along chain
        tangents = np.zeros_like(chain, dtype=np.float64)
        tangents[0] = chain[1] - chain[0]
        tangents[-1] = chain[-1] - chain[-2]
        if n_pts > 2:
            tangents[1:-1] = chain[2:] - chain[:-2]
        t_norm = np.hypot(tangents[:, 0], tangents[:, 1])
        t_norm = np.where(t_norm > 1e-12, t_norm, 1.0)
        tangents[:, 0] /= t_norm
        tangents[:, 1] /= t_norm

        # Extract contiguous valid runs along the branch
        idx = 0
        while idx < n_pts:
            if not valid_flags[idx]:
                idx += 1
                continue
            end_idx = idx
            while end_idx + 1 < n_pts and valid_flags[end_idx + 1]:
                end_idx += 1

            if end_idx == idx:
                run_len_nm = float(pixel_size_nm)
                eligible_length_nm += run_len_nm
                w_nm = float(2.0 * edt_px[rows_i[idx], cols_i[idx]] * pixel_size_nm)
                sites.append(
                    SampledWidthSite(
                        bid,
                        float(rows_i[idx]),
                        float(cols_i[idx]),
                        float(tangents[idx, 0]),
                        float(tangents[idx, 1]),
                        w_nm,
                        run_len_nm,
                    )
                )
            else:
                s0 = float(cum_s[idx])
                s1 = float(cum_s[end_idx])
                run_len_nm = max(float(pixel_size_nm), s1 - s0)
                eligible_length_nm += run_len_nm
                n_samples = max(1, int(round(run_len_nm / arc_step_nm)))
                site_weight_nm = run_len_nm / n_samples
                run_s = cum_s[idx : end_idx + 1]
                run_r = chain[idx : end_idx + 1, 0]
                run_c = chain[idx : end_idx + 1, 1]
                run_tr = tangents[idx : end_idx + 1, 0]
                run_tc = tangents[idx : end_idx + 1, 1]
                run_w = 2.0 * edt_px[rows_i[idx : end_idx + 1], cols_i[idx : end_idx + 1]] * pixel_size_nm

                if s1 > s0:
                    sample_s = s0 + (np.arange(n_samples, dtype=np.float64) + 0.5) * ((s1 - s0) / n_samples)
                    sr = np.interp(sample_s, run_s, run_r)
                    sc = np.interp(sample_s, run_s, run_c)
                    str_v = np.interp(sample_s, run_s, run_tr)
                    stc_v = np.interp(sample_s, run_s, run_tc)
                    sw = np.interp(sample_s, run_s, run_w)
                else:
                    sr = np.full(n_samples, run_r[0])
                    sc = np.full(n_samples, run_c[0])
                    str_v = np.full(n_samples, run_tr[0])
                    stc_v = np.full(n_samples, run_tc[0])
                    sw = np.full(n_samples, run_w[0])

                for k in range(n_samples):
                    tn = math.hypot(float(str_v[k]), float(stc_v[k])) or 1.0
                    sites.append(
                        SampledWidthSite(
                            bid,
                            float(sr[k]),
                            float(sc[k]),
                            float(str_v[k]) / tn,
                            float(stc_v[k]) / tn,
                            float(sw[k]),
                            float(site_weight_nm),
                        )
                    )
            idx = end_idx + 1

    widths_nm = np.array([s.width_nm for s in sites], dtype=np.float64)
    return {
        'raw_skeleton': raw_skel,
        'pruned_skeleton': skel,
        'valid_skeleton': valid_skel,
        'edt_px': edt_px,
        'junction_mask': junction_mask,
        'endpoint_mask': endpoint_mask,
        'excluded_junction_or_endpoint': excl_junc_end,
        'excluded_border_or_ignore': excl_border_ign,
        'excluded_ambiguous': excl_ambig,
        'sites': sites,
        'widths_nm': widths_nm,
        'eligible_length_nm': float(eligible_length_nm),
    }


def match_branch_widths(
    ref_width_info: dict[str, Any],
    pred_width_info: dict[str, Any],
    pixel_size_nm: float,
    *,
    match_tol_nm: float = 50.0,
) -> dict[str, Any]:
    """Match reference medial-axis sites 1-to-1 to the same branch's predicted medial axis within match_tol_nm."""
    if match_tol_nm <= 0.0:
        raise ValueError(f'match_tol_nm must be > 0, got {match_tol_nm}')

    ref_sites: list[SampledWidthSite] = ref_width_info['sites']
    pred_sites: list[SampledWidthSite] = pred_width_info['sites']
    ref_widths = ref_width_info['widths_nm']
    pred_widths = pred_width_info['widths_nm']
    eligible_len_nm = float(ref_width_info['eligible_length_nm'])

    def _med_iqr(vals: np.ndarray) -> tuple[float | None, float | None]:
        if vals.size == 0:
            return None, None
        q25, q50, q75 = np.percentile(vals, [25.0, 50.0, 75.0])
        return float(q50), float(q75 - q25)

    ref_med, ref_iqr = _med_iqr(ref_widths)
    pred_med, pred_iqr = _med_iqr(pred_widths)

    if not ref_sites or not pred_sites:
        return {
            'median_abs_paired_width_error_nm': None,
            'median_signed_paired_width_bias_nm': None,
            'paired_abs_errors_nm': [],
            'paired_signed_biases_nm': [],
            'pred_width_median_nm': pred_med,
            'pred_width_iqr_nm': pred_iqr,
            'ref_width_median_nm': ref_med,
            'ref_width_iqr_nm': ref_iqr,
            'matched_length_nm': 0.0,
            'eligible_length_nm': eligible_len_nm,
            'matched_fraction': (0.0 if eligible_len_nm > 0.0 else None),
            'missed_length_nm': eligible_len_nm,
            'matched_site_count': 0,
            'eligible_site_count': len(ref_sites),
            'matched_pairs': [],
        }

    # Group reference sites by reference branch_id
    ref_by_branch: dict[int, list[int]] = {}
    for idx, s in enumerate(ref_sites):
        ref_by_branch.setdefault(s.branch_id, []).append(idx)

    ref_coords = np.array([[s.row, s.col] for s in ref_sites], dtype=np.float64)
    ref_tang = np.array([[s.tangent_r, s.tangent_c] for s in ref_sites], dtype=np.float64)
    pred_coords = np.array([[s.row, s.col] for s in pred_sites], dtype=np.float64)
    pred_tang = np.array([[s.tangent_r, s.tangent_c] for s in pred_sites], dtype=np.float64)

    dist_mat_nm = (
        np.sqrt(((ref_coords[:, None, :] - pred_coords[None, :, :]) ** 2).sum(axis=2)) * pixel_size_nm
    )
    cos_align = np.abs((ref_tang[:, None, :] * pred_tang[None, :, :]).sum(axis=2))

    # Assign each predicted site exclusively to its nearest orientation-consistent reference branch
    pred_assigned_branch: dict[int, list[int]] = {}
    for j in range(len(pred_sites)):
        best_bid: int | None = None
        best_d = math.inf
        for bid, r_indices in ref_by_branch.items():
            # Allow orientation match (|cos| >= 0.5) so crossing perpendicular branches never steal sites
            d_col = dist_mat_nm[r_indices, j]
            c_col = cos_align[r_indices, j]
            ok = (d_col <= match_tol_nm) & (c_col >= 0.5)
            if np.any(ok):
                min_d = float(np.min(d_col[ok]))
                if min_d < best_d:
                    best_d = min_d
                    best_bid = bid
        if best_bid is not None:
            pred_assigned_branch.setdefault(best_bid, []).append(j)

    matched_pairs: list[tuple[int, int, float]] = []
    for bid, r_indices in ref_by_branch.items():
        p_indices = pred_assigned_branch.get(bid, [])
        if not p_indices:
            continue
        nr = len(r_indices)
        np_b = len(p_indices)
        sub_d = dist_mat_nm[np.ix_(r_indices, p_indices)]
        sub_c = cos_align[np.ix_(r_indices, p_indices)]

        # Maximum-cardinality, minimum-distance 1-to-1 assignment via per-row unmatched dummy columns
        unmatched_cost = match_tol_nm * (nr + 1) + 1000.0
        forbidden_cost = unmatched_cost * (nr + 2) * 100.0
        cost = np.full((nr, np_b + nr), forbidden_cost, dtype=np.float64)
        valid_pairs = (sub_d <= match_tol_nm) & (sub_c >= 0.5)
        cost[:, :np_b] = np.where(valid_pairs, sub_d, forbidden_cost)
        for local_i in range(nr):
            cost[local_i, np_b + local_i] = unmatched_cost

        row_ind, col_ind = linear_sum_assignment(cost)
        for li, lj in zip(row_ind.tolist(), col_ind.tolist()):
            if lj < np_b and valid_pairs[li, lj]:
                gi = r_indices[li]
                gj = p_indices[lj]
                matched_pairs.append((gi, gj, float(sub_d[li, lj])))

    if not matched_pairs:
        return {
            'median_abs_paired_width_error_nm': None,
            'median_signed_paired_width_bias_nm': None,
            'paired_abs_errors_nm': [],
            'paired_signed_biases_nm': [],
            'pred_width_median_nm': pred_med,
            'pred_width_iqr_nm': pred_iqr,
            'ref_width_median_nm': ref_med,
            'ref_width_iqr_nm': ref_iqr,
            'matched_length_nm': 0.0,
            'eligible_length_nm': eligible_len_nm,
            'matched_fraction': (0.0 if eligible_len_nm > 0.0 else None),
            'missed_length_nm': eligible_len_nm,
            'matched_site_count': 0,
            'eligible_site_count': len(ref_sites),
            'matched_pairs': [],
        }

    signed_biases = [pred_sites[gj].width_nm - ref_sites[gi].width_nm for gi, gj, _ in matched_pairs]
    abs_errors = [abs(b) for b in signed_biases]
    matched_len_nm = float(sum(ref_sites[gi].arc_weight_nm for gi, _, _ in matched_pairs))
    matched_len_nm = min(eligible_len_nm, matched_len_nm)
    missed_len_nm = max(0.0, eligible_len_nm - matched_len_nm)
    matched_frac = (matched_len_nm / eligible_len_nm) if eligible_len_nm > 0.0 else None

    return {
        'median_abs_paired_width_error_nm': float(np.median(abs_errors)),
        'median_signed_paired_width_bias_nm': float(np.median(signed_biases)),
        'paired_abs_errors_nm': abs_errors,
        'paired_signed_biases_nm': signed_biases,
        'pred_width_median_nm': pred_med,
        'pred_width_iqr_nm': pred_iqr,
        'ref_width_median_nm': ref_med,
        'ref_width_iqr_nm': ref_iqr,
        'matched_length_nm': matched_len_nm,
        'eligible_length_nm': eligible_len_nm,
        'matched_fraction': matched_frac,
        'missed_length_nm': missed_len_nm,
        'matched_site_count': len(matched_pairs),
        'eligible_site_count': len(ref_sites),
        'matched_pairs': matched_pairs,
    }


# ================================================================ Dice & bidirectional centerline F1
def compute_reviewed_dice(pred_mask: np.ndarray, trinary_ref_mask: np.ndarray) -> dict[str, float | None]:
    """Compute foreground Dice and background false-positive fraction strictly excluding 255 ignore pixels."""
    ref = validate_trinary_mask(trinary_ref_mask)
    pred = np.asarray(pred_mask, dtype=bool)
    if pred.shape != ref.shape:
        raise ValueError(f'Prediction shape {pred.shape} != reference mask shape {ref.shape}')

    reviewed = ref != 255
    ref_pos = (ref == 1) & reviewed
    ref_bg = (ref == 0) & reviewed
    pred_pos = pred & reviewed

    tp = int(np.logical_and(ref_pos, pred_pos).sum())
    fp = int(np.logical_and(ref_bg, pred_pos).sum())
    fn = int(np.logical_and(ref_pos, ~pred_pos).sum())
    bg_total = int(ref_bg.sum())
    bg_fp_frac = (fp / bg_total) if bg_total > 0 else None

    denom = 2 * tp + fp + fn
    # Do not award 1.0 when reference has zero positive pixels and prediction is empty
    if int(ref_pos.sum()) == 0 and int(pred_pos.sum()) == 0:
        dice = None
    elif denom == 0:
        dice = None
    else:
        dice = float((2.0 * tp) / denom)
    return {'dice': dice, 'bg_fp_fraction': bg_fp_frac, 'tp_px': float(tp), 'fp_px': float(fp), 'fn_px': float(fn)}


def _skeleton_arc_weights_nm(skel: np.ndarray, pixel_size_nm: float) -> np.ndarray:
    """Compute per-pixel physical arc-length weights (nm) on an 8-connected binary skeleton."""
    weights = np.zeros(skel.shape, dtype=np.float64)
    if not np.any(skel):
        return weights
    orth_k = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.float64)
    diag_k = np.array([[1, 0, 1], [0, 0, 0], [1, 0, 1]], dtype=np.float64)
    n_orth = convolve(skel.astype(np.float64), orth_k, mode='constant', cval=0.0)
    n_diag = convolve(skel.astype(np.float64), diag_k, mode='constant', cval=0.0)
    raw = 0.5 * (n_orth + math.sqrt(2.0) * n_diag) * pixel_size_nm
    # Isolated degree-0 skeleton pixels get 1 pixel width
    weights[skel] = np.where(raw[skel] > 0.0, raw[skel], pixel_size_nm)
    return weights


def compute_centerline_f1(
    pred_mask: np.ndarray,
    trinary_ref_mask: np.ndarray,
    pixel_size_nm: float,
    *,
    tol_nm: float = 50.0,
    ref_skeleton: np.ndarray | None = None,
    pred_skeleton: np.ndarray | None = None,
) -> dict[str, float | None]:
    """Compute arc-length-weighted bidirectional centerline precision, recall, and F1 within tol_nm."""
    ref = validate_trinary_mask(trinary_ref_mask)
    pred = np.asarray(pred_mask, dtype=bool)
    if pred.shape != ref.shape:
        raise ValueError(f'Prediction shape {pred.shape} != reference mask shape {ref.shape}')
    reviewed = ref != 255
    ref_fg = (ref == 1) & reviewed
    pred_fg = pred & reviewed

    if ref_skeleton is not None:
        ref_pre = np.asarray(ref_skeleton, dtype=bool)
        if ref_pre.shape != ref.shape:
            raise ValueError('ref_skeleton shape mismatch')
        ref_skel = (ref_pre & reviewed) if np.any(ref_fg) else np.zeros_like(reviewed)
    else:
        ref_skel = (medial_axis(ref_fg, rng=0) & reviewed) if np.any(ref_fg) else np.zeros_like(reviewed)

    if pred_skeleton is not None:
        pred_pre = np.asarray(pred_skeleton, dtype=bool)
        if pred_pre.shape != ref.shape:
            raise ValueError('pred_skeleton shape mismatch')
        pred_skel = (pred_pre & reviewed) if np.any(pred_fg) else np.zeros_like(reviewed)
    else:
        pred_skel = (medial_axis(pred_fg, rng=0) & reviewed) if np.any(pred_fg) else np.zeros_like(reviewed)

    ref_has = bool(np.any(ref_skel))
    pred_has = bool(np.any(pred_skel))

    if not ref_has and not pred_has:
        return {'precision': None, 'recall': None, 'f1': None}
    if ref_has and not pred_has:
        return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
    if not ref_has and pred_has:
        return {'precision': 0.0, 'recall': None, 'f1': 0.0}

    ref_w = _skeleton_arc_weights_nm(ref_skel, pixel_size_nm)
    pred_w = _skeleton_arc_weights_nm(pred_skel, pixel_size_nm)
    ref_total = float(ref_w[ref_skel].sum())
    pred_total = float(pred_w[pred_skel].sum())

    dist_to_ref_nm = distance_transform_edt(~ref_skel) * pixel_size_nm
    dist_to_pred_nm = distance_transform_edt(~pred_skel) * pixel_size_nm

    p = float(pred_w[pred_skel & (dist_to_ref_nm <= tol_nm + 1e-9)].sum() / pred_total)
    r = float(ref_w[ref_skel & (dist_to_pred_nm <= tol_nm + 1e-9)].sum() / ref_total)
    f1 = float(2.0 * p * r / (p + r)) if (p + r) > 0.0 else 0.0
    return {'precision': p, 'recall': r, 'f1': f1}


# ================================================================ expected route continuity & gap IoU matching
def _resample_polyline_nm(polyline: np.ndarray, pixel_size_nm: float, step_nm: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resample an ordered (N, 2) [row, col] polyline at uniform physical arc steps."""
    pts = np.asarray(polyline, dtype=np.float64)
    diffs = np.diff(pts, axis=0)
    seg_nm = np.hypot(diffs[:, 0], diffs[:, 1]) * pixel_size_nm
    keep = np.concatenate(([True], seg_nm > 1e-9))
    pts = pts[keep]
    if len(pts) < 2:
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)

    diffs = np.diff(pts, axis=0)
    seg_nm = np.hypot(diffs[:, 0], diffs[:, 1]) * pixel_size_nm
    cum_s = np.concatenate(([0.0], np.cumsum(seg_nm)))
    total_nm = float(cum_s[-1])
    if total_nm <= 0.0:
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)

    n_steps = max(2, int(math.ceil(total_nm / step_nm)))
    ds = total_nm / n_steps
    s_mid = (np.arange(n_steps, dtype=np.float64) + 0.5) * ds
    rr = np.interp(s_mid, cum_s, pts[:, 0])
    cc = np.interp(s_mid, cum_s, pts[:, 1])
    sampled = np.column_stack((rr, cc))

    # Unit tangents & normals
    grad_r = np.gradient(rr)
    grad_c = np.gradient(cc)
    gn = np.hypot(grad_r, grad_c)
    gn = np.where(gn > 1e-12, gn, 1.0)
    tr = grad_r / gn
    tc = grad_c / gn
    normals = np.column_stack((-tc, tr))
    weights = np.full(n_steps, ds, dtype=np.float64)
    return sampled, normals, weights


def _extract_uncovered_gaps(
    evaluable: np.ndarray,
    covered: np.ndarray,
    ds_nm: float,
    min_gap_nm: float,
    chain_id: int,
) -> list[tuple[int, float, float]]:
    """Extract contiguous uncovered intervals [start_nm, end_nm] >= min_gap_nm inside evaluable route spans."""
    gaps: list[tuple[int, float, float]] = []
    n = len(evaluable)
    i = 0
    while i < n:
        if not (evaluable[i] and not covered[i]):
            i += 1
            continue
        j = i
        while j + 1 < n and evaluable[j + 1] and not covered[j + 1]:
            j += 1
        start_nm = i * ds_nm
        end_nm = (j + 1) * ds_nm
        if (end_nm - start_nm) >= (min_gap_nm - 1e-9):
            gaps.append((chain_id, float(start_nm), float(end_nm)))
        i = j + 1
    return gaps


def _interval_iou(a: tuple[int, float, float], b: tuple[int, float, float]) -> float:
    if a[0] != b[0]:
        return 0.0
    inter = max(0.0, min(a[2], b[2]) - max(a[1], b[1]))
    if inter <= 0.0:
        return 0.0
    union = (a[2] - a[1]) + (b[2] - b[1]) - inter
    return float(inter / union) if union > 0.0 else 0.0


def evaluate_route_continuity_and_gaps(
    pred_mask: np.ndarray,
    trinary_ref_mask: np.ndarray,
    pixel_size_nm: float,
    *,
    expected_route: Sequence[np.ndarray] | np.ndarray | None = None,
    corridor_nm: float = 50.0,
    min_gap_nm: float = 50.0,
    gap_iou_threshold: float = 0.5,
    ref_skeleton: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute route continuity within transverse corridor_nm and 1-to-1 gap interval IoU matching."""
    if corridor_nm <= 0.0 or min_gap_nm <= 0.0:
        raise ValueError('corridor_nm and min_gap_nm must be > 0')
    if not (0.0 < gap_iou_threshold <= 1.0):
        raise ValueError(f'gap_iou_threshold must be in (0, 1], got {gap_iou_threshold}')

    ref = validate_trinary_mask(trinary_ref_mask)
    pred = np.asarray(pred_mask, dtype=bool)
    h, w = ref.shape
    if ref_skeleton is not None:
        ref_pre = np.asarray(ref_skeleton, dtype=bool)
        if ref_pre.shape != (h, w):
            raise ValueError('ref_skeleton shape mismatch')
    else:
        ref_pre = None

    event_labels_present = expected_route is not None
    if expected_route is None:
        # Derive conditional intact reference route for continuity only; gap event denominators remain NA
        ref_skel = medial_axis(ref == 1, rng=0) if ref_pre is None else ref_pre
        chains = _trace_skeleton_chains(ref_skel)
    elif isinstance(expected_route, np.ndarray):
        if expected_route.ndim == 2 and expected_route.shape[1] == 2 and expected_route.shape != (h, w):
            chains = [expected_route.astype(np.float64)]
        elif expected_route.shape == (h, w):
            chains = _trace_skeleton_chains(medial_axis(expected_route > 0, rng=0))
        else:
            raise ValueError(f'Invalid expected_route ndarray shape {expected_route.shape}')
    else:
        chains = [np.asarray(c, dtype=np.float64) for c in expected_route if len(c) >= 2]

    if not chains:
        return {
            'continuity': None,
            'covered_route_length_nm': 0.0,
            'evaluable_route_length_nm': 0.0,
            'event_labels_present': event_labels_present,
            'ref_gaps': [],
            'pred_gaps': [],
            'matched_gaps': [],
            'ref_gap_count': (0 if event_labels_present else None),
            'pred_gap_count': (0 if event_labels_present else None),
            'matched_gap_count': (0 if event_labels_present else None),
            'gap_precision': None,
            'gap_recall': None,
        }

    step_nm = min(max(0.25 * pixel_size_nm, 0.5), 2.5)
    corridor_px = corridor_nm / pixel_size_nm
    n_offsets = max(3, int(math.ceil(2.0 * corridor_px)) + 1)
    offsets_px = np.linspace(-corridor_px, corridor_px, n_offsets)

    evaluable_total_nm = 0.0
    covered_pred_nm = 0.0
    ref_gaps: list[tuple[int, float, float]] = []
    pred_gaps: list[tuple[int, float, float]] = []

    ref_fg = ref == 1
    ign = ref == 255

    for cid, chain in enumerate(chains):
        pts, normals, weights = _resample_polyline_nm(chain, pixel_size_nm, step_nm)
        if len(pts) == 0:
            continue
        ds_nm = float(weights[0])

        # Transverse normal cross-sections C_perp(s) = pts(s) + offsets * normal(s)
        rr = pts[:, 0:1] + offsets_px[None, :] * normals[:, 0:1]
        cc = pts[:, 1:2] + offsets_px[None, :] * normals[:, 1:2]
        rr_i = np.rint(rr).astype(int)
        cc_i = np.rint(cc).astype(int)

        in_frame = (rr_i >= 0) & (rr_i < h) & (cc_i >= 0) & (cc_i < w)
        center_r = np.rint(pts[:, 0]).astype(int)
        center_c = np.rint(pts[:, 1]).astype(int)
        center_in = (center_r >= 0) & (center_r < h) & (center_c >= 0) & (center_c < w)

        safe_r = np.clip(rr_i, 0, h - 1)
        safe_c = np.clip(cc_i, 0, w - 1)

        cross_ref_fg = in_frame & ref_fg[safe_r, safe_c]
        cross_ign = (~in_frame) | ign[safe_r, safe_c]
        cross_pred_fg = in_frame & pred[safe_r, safe_c] & (~ign[safe_r, safe_c])

        center_not_ign = np.zeros(len(pts), dtype=bool)
        center_not_ign[center_in] = ~ign[center_r[center_in], center_c[center_in]]

        has_ref_fg = np.any(cross_ref_fg, axis=1)
        has_unknown_in_corridor = np.any(cross_ign, axis=1)

        # Censor route positions on 255/out-of-frame or where BM absence cannot be confirmed due to 255/crop in corridor
        evaluable = center_in & center_not_ign & (has_ref_fg | (~has_unknown_in_corridor))
        pred_cov = evaluable & np.any(cross_pred_fg, axis=1)
        ref_cov = evaluable & has_ref_fg

        evaluable_total_nm += float(weights[evaluable].sum())
        covered_pred_nm += float(weights[pred_cov].sum())

        if event_labels_present:
            ref_gaps.extend(_extract_uncovered_gaps(evaluable, ref_cov, ds_nm, min_gap_nm, cid))
            pred_gaps.extend(_extract_uncovered_gaps(evaluable, pred_cov, ds_nm, min_gap_nm, cid))

    continuity = (covered_pred_nm / evaluable_total_nm) if evaluable_total_nm > 0.0 else None

    if not event_labels_present:
        return {
            'continuity': continuity,
            'covered_route_length_nm': covered_pred_nm,
            'evaluable_route_length_nm': evaluable_total_nm,
            'event_labels_present': False,
            'ref_gaps': [],
            'pred_gaps': [],
            'matched_gaps': [],
            'ref_gap_count': None,
            'pred_gap_count': None,
            'matched_gap_count': None,
            'gap_precision': None,
            'gap_recall': None,
        }

    matched_gaps: list[dict[str, Any]] = []
    if ref_gaps and pred_gaps:
        n_r = len(ref_gaps)
        n_p = len(pred_gaps)
        # Maximize total IoU across 1-to-1 pairs satisfying IoU >= gap_iou_threshold
        forbidden_weight = -1e9
        weights_mat = np.full((n_r, n_p + n_r), forbidden_weight, dtype=np.float64)
        iou_mat = np.zeros((n_r, n_p), dtype=np.float64)
        for ri, rg in enumerate(ref_gaps):
            weights_mat[ri, n_p + ri] = 0.0
            for pj, pg in enumerate(pred_gaps):
                iou = _interval_iou(rg, pg)
                iou_mat[ri, pj] = iou
                if iou >= gap_iou_threshold:
                    weights_mat[ri, pj] = iou

        r_ind, c_ind = linear_sum_assignment(-weights_mat)
        for ri, cj in zip(r_ind.tolist(), c_ind.tolist()):
            if cj < n_p and iou_mat[ri, cj] >= gap_iou_threshold:
                matched_gaps.append(
                    {
                        'ref_index': ri,
                        'pred_index': cj,
                        'chain_id': ref_gaps[ri][0],
                        'ref_interval_nm': [ref_gaps[ri][1], ref_gaps[ri][2]],
                        'pred_interval_nm': [pred_gaps[cj][1], pred_gaps[cj][2]],
                        'iou': float(iou_mat[ri, cj]),
                    }
                )

    tp_g = len(matched_gaps)
    gap_precision = (float(tp_g) / len(pred_gaps)) if len(pred_gaps) > 0 else None
    gap_recall = (float(tp_g) / len(ref_gaps)) if len(ref_gaps) > 0 else None

    return {
        'continuity': continuity,
        'covered_route_length_nm': covered_pred_nm,
        'evaluable_route_length_nm': evaluable_total_nm,
        'event_labels_present': True,
        'ref_gaps': ref_gaps,
        'pred_gaps': pred_gaps,
        'matched_gaps': matched_gaps,
        'ref_gap_count': len(ref_gaps),
        'pred_gap_count': len(pred_gaps),
        'matched_gap_count': tp_g,
        'gap_precision': gap_precision,
        'gap_recall': gap_recall,
    }


# ================================================================ full single-frame evaluation & overlay
def evaluate_frame(
    pred_mask: np.ndarray,
    trinary_ref_mask: np.ndarray,
    pixel_size_nm: float,
    *,
    expected_route: Sequence[np.ndarray] | np.ndarray | None = None,
    ambiguous_mask: np.ndarray | None = None,
    arc_step_nm: float = 10.0,
    match_tol_nm: float = 50.0,
    corridor_nm: float = 50.0,
    min_gap_nm: float = 50.0,
    gap_iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Evaluate one predicted 2D BM mask against a trinary (0/1/255) reference mask in physical nm."""
    ref = validate_trinary_mask(trinary_ref_mask)
    pred = np.asarray(pred_mask, dtype=bool)
    if pred.shape != ref.shape:
        raise ValueError(f'pred_mask shape {pred.shape} != trinary_ref_mask shape {ref.shape}')

    ign = ref == 255
    reviewed = ~ign
    dice_info = compute_reviewed_dice(pred, ref)

    ref_w_info = extract_medial_widths(
        ref == 1,
        pixel_size_nm,
        ignore_mask=ign,
        ambiguous_mask=ambiguous_mask,
        arc_step_nm=arc_step_nm,
    )
    pred_w_info = extract_medial_widths(
        pred,
        pixel_size_nm,
        ignore_mask=ign,
        ambiguous_mask=ambiguous_mask,
        arc_step_nm=arc_step_nm,
    )

    ref_raw_skel = ref_w_info['raw_skeleton']
    if np.any(ign):
        pred_reviewed = pred & reviewed
        pred_cl_skel = medial_axis(pred_reviewed, rng=0) if np.any(pred_reviewed) else np.zeros_like(reviewed)
    else:
        pred_cl_skel = pred_w_info['raw_skeleton']

    cl_50 = compute_centerline_f1(
        pred,
        ref,
        pixel_size_nm,
        tol_nm=50.0,
        ref_skeleton=ref_raw_skel,
        pred_skeleton=pred_cl_skel,
    )
    cl_25 = compute_centerline_f1(
        pred,
        ref,
        pixel_size_nm,
        tol_nm=25.0,
        ref_skeleton=ref_raw_skel,
        pred_skeleton=pred_cl_skel,
    )
    width_match = match_branch_widths(ref_w_info, pred_w_info, pixel_size_nm, match_tol_nm=match_tol_nm)
    route_info = evaluate_route_continuity_and_gaps(
        pred,
        ref,
        pixel_size_nm,
        expected_route=expected_route,
        corridor_nm=corridor_nm,
        min_gap_nm=min_gap_nm,
        gap_iou_threshold=gap_iou_threshold,
        ref_skeleton=ref_raw_skel,
    )

    return {
        'pixel_size_nm': float(pixel_size_nm),
        'dice': dice_info['dice'],
        'bg_fp_fraction': dice_info['bg_fp_fraction'],
        'centerline_f1_50nm': cl_50['f1'],
        'centerline_precision_50nm': cl_50['precision'],
        'centerline_recall_50nm': cl_50['recall'],
        'centerline_f1_25nm': cl_25['f1'],
        'centerline_precision_25nm': cl_25['precision'],
        'centerline_recall_25nm': cl_25['recall'],
        'median_abs_paired_width_error_nm': width_match['median_abs_paired_width_error_nm'],
        'median_signed_paired_width_bias_nm': width_match['median_signed_paired_width_bias_nm'],
        'pred_width_median_nm': width_match['pred_width_median_nm'],
        'pred_width_iqr_nm': width_match['pred_width_iqr_nm'],
        'ref_width_median_nm': width_match['ref_width_median_nm'],
        'ref_width_iqr_nm': width_match['ref_width_iqr_nm'],
        'matched_length_nm': width_match['matched_length_nm'],
        'eligible_length_nm': width_match['eligible_length_nm'],
        'matched_fraction': width_match['matched_fraction'],
        'missed_length_nm': width_match['missed_length_nm'],
        'matched_site_count': width_match['matched_site_count'],
        'eligible_site_count': width_match['eligible_site_count'],
        'continuity': route_info['continuity'],
        'covered_route_length_nm': route_info['covered_route_length_nm'],
        'evaluable_route_length_nm': route_info['evaluable_route_length_nm'],
        'ref_gap_count': route_info['ref_gap_count'],
        'pred_gap_count': route_info['pred_gap_count'],
        'matched_gap_count': route_info['matched_gap_count'],
        'gap_precision': route_info['gap_precision'],
        'gap_recall': route_info['gap_recall'],
        '_details': {
            'ref_width_info': ref_w_info,
            'pred_width_info': pred_w_info,
            'width_match': width_match,
            'route_info': route_info,
        },
    }


def render_overlay_png(
    out_png: Path,
    frame_id: str,
    image: np.ndarray,
    trinary_ref_mask: np.ndarray,
    pred_mask: np.ndarray,
    eval_result: dict[str, Any],
) -> None:
    """Render a headless 3-panel PNG review overlay strictly via FigureCanvasAgg (no pyplot)."""
    fig = Figure(figsize=(10.5, 3.6), dpi=130)
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 3)

    img = np.asarray(image, dtype=np.float64)
    vmin, vmax = np.percentile(img, [1.0, 99.0])
    if vmax <= vmin:
        vmax = vmin + 1.0

    # Panel 1: input micrograph
    axes[0].imshow(img, cmap='gray', vmin=vmin, vmax=vmax, interpolation='nearest')
    axes[0].set_title(f'{frame_id} ({eval_result["pixel_size_nm"]:.2f} nm/px)', fontsize=8)
    axes[0].axis('off')

    # Panel 2: trinary reference (0=dark, 1=green, 255=amber/gray ignore)
    ref_vis = np.zeros((*trinary_ref_mask.shape, 3), dtype=np.float32)
    ref_vis[trinary_ref_mask == 0] = (0.08, 0.09, 0.12)
    ref_vis[trinary_ref_mask == 1] = (0.15, 0.80, 0.45)
    ref_vis[trinary_ref_mask == 255] = (0.48, 0.44, 0.36)
    axes[1].imshow(ref_vis, interpolation='nearest')
    axes[1].set_title('Reference (1=BM, 0=BG, 255=ignore)', fontsize=8)
    axes[1].axis('off')

    # Panel 3: prediction & valid medial-axis overlay
    norm_img = np.clip((img - vmin) / (vmax - vmin), 0.0, 1.0)
    ov = np.stack([norm_img, norm_img, norm_img], axis=-1)
    pred_b = np.asarray(pred_mask, dtype=bool)
    ref_b = trinary_ref_mask == 1
    ign_b = trinary_ref_mask == 255

    ov[ref_b & (~pred_b)] = 0.5 * ov[ref_b & (~pred_b)] + np.array([0.0, 0.45, 0.15])
    ov[pred_b & (~ign_b)] = 0.5 * ov[pred_b & (~ign_b)] + np.array([0.45, 0.12, 0.38])
    ov[ign_b] = 0.65 * ov[ign_b] + np.array([0.20, 0.18, 0.10])

    details = eval_result.get('_details') or {}
    pred_wi = details.get('pred_width_info')
    if pred_wi is not None:
        v_skel = pred_wi['valid_skeleton']
        ov[v_skel] = np.array([0.98, 0.92, 0.15])

    axes[2].imshow(np.clip(ov, 0.0, 1.0), interpolation='nearest')

    def _fmt(val: float | None, unit: str = '') -> str:
        return 'NA' if val is None else f'{val:.3f}{unit}'

    axes[2].set_title(
        f'Dice={_fmt(eval_result["dice"])} CL50={_fmt(eval_result["centerline_f1_50nm"])} '
        f'wErr={_fmt(eval_result["median_abs_paired_width_error_nm"], "nm")}',
        fontsize=8,
    )
    axes[2].axis('off')
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, format='png')


# ================================================================ 3D Z-resolution veto & tilted-slab checks
def _estimate_face_crossing_1d(profile: np.ndarray, half_win: int = 2, win_shift: int = 0) -> tuple[float | None, float]:
    """Locate a unimodal transition peak on a 1D Z response profile with local window centroid & SNR."""
    p = np.asarray(profile, dtype=np.float64)
    n = len(p)
    if n < 4 or not np.all(np.isfinite(p)):
        return None, 0.0
    base = float(np.median(p))
    pos = np.maximum(0.0, p - base)
    peak_idx = int(np.argmax(pos))
    peak_val = float(pos[peak_idx])
    mad = float(1.4826 * np.median(np.abs(p - base)))
    # Exclude main peak neighborhood to estimate background floor
    outside = np.ones(n, dtype=bool)
    outside[max(0, peak_idx - 2) : min(n, peak_idx + 3)] = False
    bg_noise = max(mad, float(np.std(p[outside])) if np.any(outside) else 0.0, 1e-9)
    snr = peak_val / bg_noise
    if peak_val <= 1e-12:
        return None, 0.0

    # Reject truncated boundary peak sitting on z=0 or z=n-1
    if peak_idx == 0 or peak_idx == n - 1:
        return float(peak_idx), snr

    c_idx = peak_idx + win_shift
    lo = max(0, c_idx - half_win)
    hi = min(n, c_idx + half_win + 1)
    if hi - lo < 2:
        return None, snr
    sub = pos[lo:hi]
    total = float(sub.sum())
    if total <= 1e-12:
        return None, snr
    z_grid = np.arange(lo, hi, dtype=np.float64)
    return float(np.dot(z_grid, sub) / total), snr


def _parse_face_z_inputs(
    raw: Sequence[float] | np.ndarray,
    n_z: int,
    *,
    profile_mode: str = 'auto',
) -> tuple[str, np.ndarray]:
    """Classify face Z input as ('curves', (N_sites, N_z)) or ('positions', (N_sites,))."""
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 0 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError('Face Z profile input must be non-empty finite numeric array')
    if profile_mode == 'positions':
        if arr.ndim != 1:
            raise ValueError('positions mode requires 1D site Z coordinates')
        return 'positions', arr
    if arr.ndim == 2:
        if arr.shape[1] != n_z:
            raise ValueError(f'2D face Z profile array second axis {arr.shape[1]} != volume N_z {n_z}')
        return 'curves', arr
    if arr.ndim != 1:
        raise ValueError(f'Face Z profile array must be 1D or 2D, got {arr.ndim}D')
    if profile_mode == 'curves' or arr.shape[0] == n_z:
        return 'curves', arr[None, :]
    return 'positions', arr


def screen_z_resolution(
    volume: np.ndarray,
    xy_pitch_nm: float,
    z_step_nm: float,
    upper_face_z_profiles: Sequence[float] | np.ndarray,
    lower_face_z_profiles: Sequence[float] | np.ndarray,
    *,
    section_indices: Sequence[int] | None = None,
    min_z_intervals: float = 3.0,
    max_shift_drift_intervals: float = 0.5,
    min_face_snr: float = 2.5,
    shifted_upper_plus1: Sequence[float] | np.ndarray | None = None,
    shifted_lower_plus1: Sequence[float] | np.ndarray | None = None,
    shifted_upper_minus1: Sequence[float] | np.ndarray | None = None,
    shifted_lower_minus1: Sequence[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Screen a 3D stack for ordered non-empty sections, >=3 native Z-interval face separation, and +-1 shift stability."""
    reasons: list[str] = []

    if not (isinstance(xy_pitch_nm, (int, float)) and math.isfinite(xy_pitch_nm) and xy_pitch_nm > 0.0):
        reasons.append('invalid_xy_pitch_nm')
    if not (isinstance(z_step_nm, (int, float)) and math.isfinite(z_step_nm) and z_step_nm > 0.0):
        reasons.append('invalid_z_step_nm')

    vol = np.asarray(volume, dtype=np.float64)
    if vol.ndim != 3:
        reasons.append('volume_not_3d')
        return {
            'z_screen_passed': False,
            'claim_3d_vetoed': True,
            'n_sections': 0,
            'xy_pitch_nm': xy_pitch_nm,
            'z_step_nm': z_step_nm,
            'min_separation_intervals': None,
            'median_separation_intervals': None,
            'median_separation_nm': None,
            'max_shift_drift_intervals': None,
            'reasons': reasons,
        }

    n_z, h, w = vol.shape
    if n_z < max(4, int(math.ceil(min_z_intervals)) + 1) or h < 2 or w < 2:
        reasons.append('insufficient_sections')
    if not np.all(np.isfinite(vol)):
        reasons.append('non_finite_voxels')
    else:
        slice_stds = np.std(vol.reshape(n_z, -1), axis=1)
        slice_norms = np.linalg.norm(vol.reshape(n_z, -1), axis=1)
        if bool(np.any(slice_norms <= 1e-12)) or bool(np.any(slice_stds <= 1e-12)):
            reasons.append('empty_or_constant_section')

    if section_indices is not None:
        idx_arr = np.asarray(list(section_indices), dtype=np.int64)
        if len(idx_arr) != n_z:
            reasons.append('section_index_count_mismatch')
        elif len(idx_arr) >= 2:
            diffs = np.diff(idx_arr)
            if bool(np.any(diffs <= 0)):
                reasons.append('unordered_sections')
            if bool(np.any(diffs > 1)):
                reasons.append('missing_sections')

    try:
        u_mode, u_arr = _parse_face_z_inputs(upper_face_z_profiles, n_z)
        l_mode, l_arr = _parse_face_z_inputs(lower_face_z_profiles, n_z)
    except ValueError as exc:
        reasons.append(f'invalid_face_profiles:{exc}')
        return {
            'z_screen_passed': False,
            'claim_3d_vetoed': True,
            'n_sections': n_z,
            'xy_pitch_nm': float(xy_pitch_nm) if math.isfinite(xy_pitch_nm) else None,
            'z_step_nm': float(z_step_nm) if math.isfinite(z_step_nm) else None,
            'min_separation_intervals': None,
            'median_separation_intervals': None,
            'median_separation_nm': None,
            'max_shift_drift_intervals': None,
            'reasons': reasons,
        }

    if u_mode != l_mode or u_arr.shape != l_arr.shape:
        reasons.append('mismatched_upper_lower_profile_shapes')
        return {
            'z_screen_passed': False,
            'claim_3d_vetoed': True,
            'n_sections': n_z,
            'xy_pitch_nm': float(xy_pitch_nm),
            'z_step_nm': float(z_step_nm),
            'min_separation_intervals': None,
            'median_separation_intervals': None,
            'median_separation_nm': None,
            'max_shift_drift_intervals': None,
            'reasons': reasons,
        }

    separations: list[float] = []
    shift_drifts: list[float] = []

    if u_mode == 'curves':
        for k in range(u_arr.shape[0]):
            zu0, snr_u = _estimate_face_crossing_1d(u_arr[k], half_win=2, win_shift=0)
            zl0, snr_l = _estimate_face_crossing_1d(l_arr[k], half_win=2, win_shift=0)
            if zu0 is None or zl0 is None:
                reasons.append('unresolved_face_transition')
                continue
            if snr_u < min_face_snr or snr_l < min_face_snr:
                reasons.append('low_face_transition_snr')
            if zu0 <= 0.5 or zu0 >= (n_z - 1.5) or zl0 <= 0.5 or zl0 >= (n_z - 1.5):
                reasons.append('truncated_face_at_z_boundary')

            sep = zl0 - zu0
            if sep <= 0.0:
                reasons.append('non_ordered_upper_lower_faces')
            separations.append(abs(sep))

            # Check effective transition Z-blur width (FWHM in native Z intervals)
            half_peak = 0.5 * float(np.max(np.maximum(0.0, u_arr[k] - np.median(u_arr[k]))))
            u_fwhm = float(np.count_nonzero(np.maximum(0.0, u_arr[k] - np.median(u_arr[k])) >= half_peak))
            half_peak_l = 0.5 * float(np.max(np.maximum(0.0, l_arr[k] - np.median(l_arr[k]))))
            l_fwhm = float(np.count_nonzero(np.maximum(0.0, l_arr[k] - np.median(l_arr[k])) >= half_peak_l))
            if u_fwhm >= min_z_intervals or l_fwhm >= min_z_intervals:
                reasons.append('excessive_z_blur')

            # +-1 slice shift stability: (1) local window +-1 slice shift & (2) +-1 boundary slice crop/shift
            zu_m1, _ = _estimate_face_crossing_1d(u_arr[k], half_win=2, win_shift=-1)
            zu_p1, _ = _estimate_face_crossing_1d(u_arr[k], half_win=2, win_shift=+1)
            zl_m1, _ = _estimate_face_crossing_1d(l_arr[k], half_win=2, win_shift=-1)
            zl_p1, _ = _estimate_face_crossing_1d(l_arr[k], half_win=2, win_shift=+1)

            # Sub-stack drop first slice (+1 index shift) and drop last slice (-1 crop)
            zu_drop0, _ = _estimate_face_crossing_1d(u_arr[k, 1:], half_win=2, win_shift=0)
            zl_drop0, _ = _estimate_face_crossing_1d(l_arr[k, 1:], half_win=2, win_shift=0)
            zu_dropn, _ = _estimate_face_crossing_1d(u_arr[k, :-1], half_win=2, win_shift=0)
            zl_dropn, _ = _estimate_face_crossing_1d(l_arr[k, :-1], half_win=2, win_shift=0)

            candidates = [
                None if zu_m1 is None else abs(zu_m1 - zu0),
                None if zu_p1 is None else abs(zu_p1 - zu0),
                None if zl_m1 is None else abs(zl_m1 - zl0),
                None if zl_p1 is None else abs(zl_p1 - zl0),
                None if zu_drop0 is None else abs((zu_drop0 + 1.0) - zu0),
                None if zl_drop0 is None else abs((zl_drop0 + 1.0) - zl0),
                None if zu_dropn is None else abs(zu_dropn - zu0),
                None if zl_dropn is None else abs(zl_dropn - zl0),
            ]
            if any(c is None for c in candidates):
                reasons.append('unstable_under_slice_shift')
            else:
                local_max_drift = max(float(c) for c in candidates if c is not None)
                shift_drifts.append(local_max_drift)
                if local_max_drift > max_shift_drift_intervals:
                    reasons.append('unstable_under_slice_shift')
        if not shift_drifts:
            reasons.append('missing_slice_shift_evidence')
    else:
        # Scalar Z crossing coordinates per site in native Z slice units
        if bool(np.any((u_arr <= 0.5) | (u_arr >= n_z - 1.5) | (l_arr <= 0.5) | (l_arr >= n_z - 1.5))):
            reasons.append('truncated_face_at_z_boundary')
        if bool(np.any(l_arr <= u_arr)):
            reasons.append('non_ordered_upper_lower_faces')
        separations.extend(np.abs(l_arr - u_arr).tolist())

        # Require ALL FOUR explicit +-1 slice shifted readings (upper & lower in both +1 and -1 directions)
        shifted_quad = (
            (shifted_upper_plus1, u_arr, +1.0),
            (shifted_lower_plus1, l_arr, +1.0),
            (shifted_upper_minus1, u_arr, -1.0),
            (shifted_lower_minus1, l_arr, -1.0),
        )
        if any(shifted is None for shifted, _, _ in shifted_quad):
            reasons.append('missing_slice_shift_evidence')

        parsed_shifts: list[np.ndarray | None] = []
        for shifted, ref_pos, offset in shifted_quad:
            if shifted is None:
                parsed_shifts.append(None)
                continue
            try:
                s_arr = np.asarray(shifted, dtype=np.float64)
            except (TypeError, ValueError):
                reasons.append('invalid_shifted_positions')
                parsed_shifts.append(None)
                continue
            if s_arr.shape != ref_pos.shape or not np.all(np.isfinite(s_arr)):
                reasons.append('invalid_shifted_positions')
                parsed_shifts.append(None)
                continue
            parsed_shifts.append(s_arr)
            # Shifted stack coordinates either include the +-1 index offset or are already shift-compensated;
            # check residual separation drift and position drift after compensating index shift if present.
            raw_diff = np.max(np.abs(s_arr - ref_pos))
            comp_diff = np.max(np.abs((s_arr - offset) - ref_pos))
            drift = float(min(raw_diff, comp_diff))
            shift_drifts.append(drift)
            if drift > max_shift_drift_intervals:
                reasons.append('unstable_under_slice_shift')

        su_p1, sl_p1, su_m1, sl_m1 = parsed_shifts
        if su_p1 is not None and sl_p1 is not None:
            sep_p1 = np.abs(sl_p1 - su_p1)
            sep_drift = float(np.max(np.abs(sep_p1 - np.abs(l_arr - u_arr))))
            shift_drifts.append(sep_drift)
            if sep_drift > max_shift_drift_intervals or float(np.min(sep_p1)) < min_z_intervals or bool(np.any(sl_p1 <= su_p1)):
                reasons.append('unstable_under_slice_shift')

        if su_m1 is not None and sl_m1 is not None:
            sep_m1 = np.abs(sl_m1 - su_m1)
            sep_drift = float(np.max(np.abs(sep_m1 - np.abs(l_arr - u_arr))))
            shift_drifts.append(sep_drift)
            if sep_drift > max_shift_drift_intervals or float(np.min(sep_m1)) < min_z_intervals or bool(np.any(sl_m1 <= su_m1)):
                reasons.append('unstable_under_slice_shift')

    min_sep = float(np.min(separations)) if separations else None
    med_sep = float(np.median(separations)) if separations else None
    if min_sep is None or min_sep < min_z_intervals:
        reasons.append('insufficient_z_separation')

    unique_reasons = list(dict.fromkeys(reasons))
    reported_shift_drift = (
        None
        if (
            not shift_drifts
            or 'missing_slice_shift_evidence' in unique_reasons
            or 'invalid_shifted_positions' in unique_reasons
        )
        else float(max(shift_drifts))
    )
    passed = len(unique_reasons) == 0 and reported_shift_drift is not None
    return {
        'z_screen_passed': passed,
        'claim_3d_vetoed': not passed,
        'n_sections': n_z,
        'xy_pitch_nm': float(xy_pitch_nm),
        'z_step_nm': float(z_step_nm),
        'min_separation_intervals': min_sep,
        'median_separation_intervals': med_sep,
        'median_separation_nm': (med_sep * float(z_step_nm) if med_sep is not None and z_step_nm > 0 else None),
        'max_shift_drift_intervals': reported_shift_drift,
        'reasons': unique_reasons,
    }


def _fit_plane_svd(points_zyx_nm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit a 3D plane by total least squares (SVD) returning (centroid_nm, upward_unit_normal_zyx)."""
    pts = np.asarray(points_zyx_nm, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 3:
        raise ValueError('Need at least 3 non-collinear 3D points to fit a plane')
    centroid = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - centroid, full_matrices=False)
    normal = vt[-1]
    normal = normal / np.linalg.norm(normal)
    if normal[0] < 0.0:
        normal = -normal
    return centroid, normal


def _measure_reslice_width_blind(
    reslice_img: np.ndarray,
    reslice_px_nm: float,
    in_bounds_mask: np.ndarray,
) -> tuple[float | None, str | None]:
    """Measure apparent 2D slab thickness (nm) strictly blind to 3D tilt angle and true thickness."""
    img = np.asarray(reslice_img, dtype=np.float64)
    in_b = np.asarray(in_bounds_mask, dtype=bool)
    if not np.any(in_b):
        return None, 'truncated_slab_boundary'

    valid_vals = img[in_b]
    v_min = float(np.percentile(valid_vals, 2.0))
    v_max = float(np.percentile(valid_vals, 98.0))
    if (v_max - v_min) < 0.45 or v_min > 0.30:
        return None, 'truncated_slab_boundary'

    half_level = 0.5 * (v_min + v_max)

    # Estimate 2D band normal blindly via 2D gradient structure tensor inside valid bounds
    gr, gc = np.gradient(img)
    interior = in_b.copy()
    interior[0, :] = interior[-1, :] = interior[:, 0] = interior[:, -1] = False
    if not np.any(interior):
        return None, 'truncated_slab_boundary'

    gr_v = gr[interior]
    gc_v = gc[interior]
    j_rr = float(np.dot(gr_v, gr_v))
    j_rc = float(np.dot(gr_v, gc_v))
    j_cc = float(np.dot(gc_v, gc_v))
    eigvals, eigvecs = np.linalg.eigh(np.array([[j_rr, j_rc], [j_rc, j_cc]], dtype=np.float64))
    if float(eigvals[-1]) <= 1e-10:
        return None, 'truncated_slab_boundary'
    n2d = eigvecs[:, -1]  # unit normal in (row, col)
    t2d = np.array([-n2d[1], n2d[0]], dtype=np.float64)  # unit tangent in (row, col)

    h, w = img.shape
    center = np.array([(h - 1) * 0.5, (w - 1) * 0.5], dtype=np.float64)
    max_reach = 0.48 * min(h, w)
    ts = np.arange(-max_reach, max_reach + 1e-6, 0.5)

    widths_nm: list[float] = []
    truncated_profiles = 0
    tangent_offsets = np.linspace(-0.18 * min(h, w), 0.18 * min(h, w), 9)

    for s_off in tangent_offsets:
        base = center + s_off * t2d
        rs = base[0] + ts * n2d[0]
        cs = base[1] + ts * n2d[1]
        inside_2d = (rs >= 1.0) & (rs <= h - 2.0) & (cs >= 1.0) & (cs <= w - 2.0)
        if np.count_nonzero(inside_2d) < 8:
            truncated_profiles += 1
            continue
        rs_v = rs[inside_2d]
        cs_v = cs[inside_2d]
        ts_v = ts[inside_2d]

        # Check whether 3D volume stack clipped any part of the profile around the slab
        ib_line = map_coordinates(in_b.astype(np.float64), [rs_v, cs_v], order=0, mode='constant', cval=0.0) > 0.5
        prof = map_coordinates(img, [rs_v, cs_v], order=1, mode='nearest')

        above = np.where((prof >= half_level) & ib_line)[0]
        if above.size < 2:
            truncated_profiles += 1
            continue
        i_first = int(above[0])
        i_last = int(above[-1])

        # Require clean background flanks inside 3D stack bounds on BOTH sides of the slab
        if i_first <= 1 or i_last >= (len(prof) - 2):
            truncated_profiles += 1
            continue
        if not (ib_line[i_first - 1] and ib_line[i_first - 2] and ib_line[i_last + 1] and ib_line[i_last + 2]):
            truncated_profiles += 1
            continue
        low_thresh = v_min + 0.25 * (v_max - v_min)
        left_bg = prof[:i_first][ib_line[:i_first]]
        right_bg = prof[i_last + 1 :][ib_line[i_last + 1 :]]
        if left_bg.size == 0 or right_bg.size == 0 or float(np.min(left_bg)) > low_thresh or float(np.min(right_bg)) > low_thresh:
            truncated_profiles += 1
            continue

        # Sub-pixel linear interpolation of half-maximum crossings
        p0, p1 = float(prof[i_first - 1]), float(prof[i_first])
        frac_l = (half_level - p0) / (p1 - p0) if abs(p1 - p0) > 1e-12 else 0.5
        t_left = float(ts_v[i_first - 1]) + frac_l * float(ts_v[i_first] - ts_v[i_first - 1])

        q0, q1 = float(prof[i_last]), float(prof[i_last + 1])
        frac_r = (half_level - q0) / (q1 - q0) if abs(q1 - q0) > 1e-12 else 0.5
        t_right = float(ts_v[i_last]) + frac_r * float(ts_v[i_last + 1] - ts_v[i_last])

        if t_right > t_left:
            widths_nm.append((t_right - t_left) * reslice_px_nm)

    if len(widths_nm) < 5 or truncated_profiles > 4:
        return None, 'truncated_slab_boundary'
    return float(np.median(widths_nm)), None


def evaluate_tilted_slab(
    thickness_nm: float = 60.0,
    voxel_nm: float | Sequence[float] = 3.0,
    angles_deg: Sequence[float] = (0.0, 30.0, 45.0, 60.0),
    *,
    max_grazing_deg: float = 75.0,
    slab_tilt_deg: tuple[float, float] = (7.0, -5.0),
    volume_shape: tuple[int, int, int] | None = None,
    noise_std: float = 0.0,
    seed: int = 111,
) -> dict[str, Any]:
    """Build a synthetic 3D single-layer slab, fit 3D faces for normal thickness t, and test oblique reslices."""
    if not math.isfinite(thickness_nm) or thickness_nm <= 0.0:
        raise ValueError(f'thickness_nm must be finite > 0, got {thickness_nm}')

    if isinstance(voxel_nm, (int, float)):
        vz_nm = vy_nm = vx_nm = float(voxel_nm)
    else:
        v_list = [float(x) for x in voxel_nm]
        if len(v_list) != 3:
            raise ValueError('voxel_nm sequence must have 3 elements (vz_nm, vy_nm, vx_nm)')
        vz_nm, vy_nm, vx_nm = v_list
    if min(vz_nm, vy_nm, vx_nm) <= 0.0 or not all(math.isfinite(v) for v in (vz_nm, vy_nm, vx_nm)):
        raise ValueError('voxel_nm values must be finite > 0')

    if volume_shape is None:
        nz = max(48, int(math.ceil(max(5.5 * thickness_nm, 260.0) / vz_nm)))
        ny = max(64, int(math.ceil(max(7.5 * thickness_nm, 380.0) / vy_nm)))
        nx = max(64, int(math.ceil(max(7.5 * thickness_nm, 380.0) / vx_nm)))
    else:
        nz, ny, nx = (int(volume_shape[0]), int(volume_shape[1]), int(volume_shape[2]))
        if min(nz, ny, nx) < 8:
            raise ValueError(f'volume_shape too small: {volume_shape}')

    z_coords = np.arange(nz, dtype=np.float64) * vz_nm
    y_coords = np.arange(ny, dtype=np.float64) * vy_nm
    x_coords = np.arange(nx, dtype=np.float64) * vx_nm
    p0_nm = np.array([(nz - 1) * 0.5 * vz_nm, (ny - 1) * 0.5 * vy_nm, (nx - 1) * 0.5 * vx_nm], dtype=np.float64)

    tx = math.radians(float(slab_tilt_deg[0]))
    ty = math.radians(float(slab_tilt_deg[1]))
    n_true = np.array([math.cos(tx) * math.cos(ty), math.sin(ty), math.sin(tx) * math.cos(ty)], dtype=np.float64)
    n_true /= np.linalg.norm(n_true)

    zz, yy, xx = np.meshgrid(z_coords, y_coords, x_coords, indexing='ij')
    signed_d = (zz - p0_nm[0]) * n_true[0] + (yy - p0_nm[1]) * n_true[1] + (xx - p0_nm[2]) * n_true[2]
    blur_nm = 0.75 * max(vz_nm, vy_nm, vx_nm)
    vol = 0.5 * (1.0 - erf((np.abs(signed_d) - 0.5 * thickness_nm) / (math.sqrt(2.0) * blur_nm)))

    rng = np.random.default_rng(seed)
    if noise_std > 0.0:
        vol = np.clip(vol + rng.normal(0.0, noise_std, size=vol.shape), 0.0, 1.0)

    # Fit upper and lower local planes on smooth central patches in physical (Z, Y, X) nm
    y_lo, y_hi = max(1, int(0.30 * ny)), min(ny - 1, int(0.70 * ny))
    x_lo, x_hi = max(1, int(0.30 * nx)), min(nx - 1, int(0.70 * nx))
    y_step = max(1, (y_hi - y_lo) // 10)
    x_step = max(1, (x_hi - x_lo) // 10)

    upper_pts: list[list[float]] = []
    lower_pts: list[list[float]] = []
    for iy in range(y_lo, y_hi, y_step):
        for ix in range(x_lo, x_hi, x_step):
            z_prof = vol[:, iy, ix]
            p_min, p_max = float(np.min(z_prof)), float(np.max(z_prof))
            if (p_max - p_min) < 0.35:
                continue
            hm = 0.5 * (p_min + p_max)
            above = np.where(z_prof >= hm)[0]
            if above.size < 2 or int(above[0]) <= 0 or int(above[-1]) >= (nz - 1):
                continue
            i0 = int(above[0]) - 1
            d0 = float(z_prof[i0 + 1] - z_prof[i0])
            zu = z_coords[i0] + ((hm - float(z_prof[i0])) / d0 if abs(d0) > 1e-12 else 0.5) * vz_nm

            i1 = int(above[-1])
            d1 = float(z_prof[i1 + 1] - z_prof[i1])
            zl = z_coords[i1] + ((hm - float(z_prof[i1])) / d1 if abs(d1) > 1e-12 else 0.5) * vz_nm

            upper_pts.append([float(zu), float(y_coords[iy]), float(x_coords[ix])])
            lower_pts.append([float(zl), float(y_coords[iy]), float(x_coords[ix])])

    if len(upper_pts) < 6 or len(lower_pts) < 6:
        raise ValueError('Slab faces clipped in 3D volume; insufficient interior points for 3D plane fitting')

    c_upper, n_upper = _fit_plane_svd(np.asarray(upper_pts))
    c_lower, n_lower = _fit_plane_svd(np.asarray(lower_pts))
    n_fit = n_upper + n_lower
    n_fit /= np.linalg.norm(n_fit)

    # Normal intercept t along fitted mid-surface normal through patch center p0_nm
    s_upper = float(np.dot(c_upper - p0_nm, n_upper) / np.dot(n_fit, n_upper))
    s_lower = float(np.dot(c_lower - p0_nm, n_lower) / np.dot(n_fit, n_lower))
    t_fit_nm = abs(s_lower - s_upper)

    # Orthonormal tangent vectors u_vec, w_vec in fitted mid-surface plane
    ref_ax = np.array([0.0, 0.0, 1.0]) if abs(float(n_fit[2])) < 0.9 else np.array([0.0, 1.0, 0.0])
    u_vec = np.cross(n_fit, ref_ax)
    u_vec /= np.linalg.norm(u_vec)
    w_vec = np.cross(n_fit, u_vec)
    w_vec /= np.linalg.norm(w_vec)

    reslice_px_nm = 0.5 * min(vz_nm, vy_nm, vx_nm)
    half_extent_nm = max(2.4 * thickness_nm, 130.0)
    grid_1d = np.arange(-half_extent_nm, half_extent_nm + 1e-6, reslice_px_nm)
    rr_nm, cc_nm = np.meshgrid(grid_1d, grid_1d, indexing='ij')
    voxel_vec = np.array([vz_nm, vy_nm, vx_nm], dtype=np.float64)

    per_angle: list[dict[str, Any]] = []
    accepted_angles: list[float] = []
    rejected_angles: list[dict[str, Any]] = []
    biases_before: list[float] = []
    biases_after: list[float] = []
    ratio_errors: list[float] = []

    for idx_a, raw_deg in enumerate(angles_deg):
        ang = float(raw_deg)
        abs_ang = abs(ang)
        expected_ratio = (1.0 / math.cos(math.radians(ang))) if abs_ang < 89.9 else None

        if abs_ang >= max_grazing_deg:
            rejected_angles.append({'angle_deg': ang, 'reason': 'grazing_angle'})
            per_angle.append(
                {
                    'angle_deg': ang,
                    'accepted': False,
                    'rejection_reason': 'grazing_angle',
                    'expected_ratio': expected_ratio,
                    'apparent_thickness_nm': None,
                    'measured_ratio': None,
                    'corrected_thickness_nm': None,
                    'signed_bias_before_nm': None,
                    'signed_bias_after_nm': None,
                }
            )
            continue

        theta = math.radians(ang)
        v_vec = math.cos(theta) * n_fit + math.sin(theta) * w_vec

        # Rotate 2D reslice axes in-plane by deterministic angle so the 2D reader is blind to slice orientation
        phi = math.radians(17.0 + 29.0 * idx_a)
        e_row = math.cos(phi) * v_vec + math.sin(phi) * u_vec
        e_col = -math.sin(phi) * v_vec + math.cos(phi) * u_vec

        coords_nm = p0_nm[:, None, None] + e_row[:, None, None] * rr_nm[None] + e_col[:, None, None] * cc_nm[None]
        coords_idx = coords_nm / voxel_vec[:, None, None]

        in_bounds = (
            (coords_idx[0] >= 0.0)
            & (coords_idx[0] <= nz - 1.0)
            & (coords_idx[1] >= 0.0)
            & (coords_idx[1] <= ny - 1.0)
            & (coords_idx[2] >= 0.0)
            & (coords_idx[2] <= nx - 1.0)
        )
        reslice_img = map_coordinates(vol, coords_idx, order=1, mode='nearest')

        # Blind 2D measurement (does NOT see ang, theta, or t_fit_nm)
        t_app, rej_reason = _measure_reslice_width_blind(reslice_img, reslice_px_nm, in_bounds)
        if t_app is None or rej_reason is not None:
            reason = rej_reason or 'truncated_slab_boundary'
            rejected_angles.append({'angle_deg': ang, 'reason': reason})
            per_angle.append(
                {
                    'angle_deg': ang,
                    'accepted': False,
                    'rejection_reason': reason,
                    'expected_ratio': expected_ratio,
                    'apparent_thickness_nm': None,
                    'measured_ratio': None,
                    'corrected_thickness_nm': None,
                    'signed_bias_before_nm': None,
                    'signed_bias_after_nm': None,
                }
            )
            continue

        ratio = t_app / t_fit_nm
        t_corr = t_app * math.cos(theta)
        bias_before = t_app - t_fit_nm
        bias_after = t_corr - t_fit_nm

        accepted_angles.append(ang)
        biases_before.append(bias_before)
        biases_after.append(bias_after)
        if expected_ratio is not None:
            ratio_errors.append(abs(ratio - expected_ratio))

        per_angle.append(
            {
                'angle_deg': ang,
                'accepted': True,
                'rejection_reason': None,
                'expected_ratio': expected_ratio,
                'apparent_thickness_nm': t_app,
                'measured_ratio': ratio,
                'corrected_thickness_nm': t_corr,
                'signed_bias_before_nm': bias_before,
                'signed_bias_after_nm': bias_after,
            }
        )

    return {
        'true_thickness_nm': float(thickness_nm),
        'fitted_normal_thickness_nm': float(t_fit_nm),
        'plane_fit_abs_error_nm': abs(float(t_fit_nm) - float(thickness_nm)),
        'upper_plane_normal': [float(x) for x in n_upper],
        'lower_plane_normal': [float(x) for x in n_lower],
        'mid_plane_normal': [float(x) for x in n_fit],
        'accepted_angles_deg': accepted_angles,
        'rejected_angles': rejected_angles,
        'per_angle': per_angle,
        'median_signed_bias_before_nm': (float(np.median(biases_before)) if biases_before else None),
        'mean_abs_bias_before_nm': (float(np.mean(np.abs(biases_before))) if biases_before else None),
        'median_signed_bias_after_nm': (float(np.median(biases_after)) if biases_after else None),
        'mean_abs_bias_after_nm': (float(np.mean(np.abs(biases_after))) if biases_after else None),
        'max_ratio_abs_error': (float(max(ratio_errors)) if ratio_errors else None),
    }


# ================================================================ group aggregation & CLI runner
CSV_COLUMNS = (
    'frame_id',
    'group_id',
    'specimen_id',
    'parent_id',
    'modality',
    'split',
    'pixel_size_nm',
    'method',
    'polarity',
    'dice',
    'bg_fp_fraction',
    'centerline_f1_50nm',
    'centerline_precision_50nm',
    'centerline_recall_50nm',
    'centerline_f1_25nm',
    'centerline_precision_25nm',
    'centerline_recall_25nm',
    'median_abs_paired_width_error_nm',
    'median_signed_paired_width_bias_nm',
    'pred_width_median_nm',
    'pred_width_iqr_nm',
    'ref_width_median_nm',
    'ref_width_iqr_nm',
    'matched_length_nm',
    'eligible_length_nm',
    'matched_fraction',
    'missed_length_nm',
    'matched_site_count',
    'eligible_site_count',
    'continuity',
    'covered_route_length_nm',
    'evaluable_route_length_nm',
    'ref_gap_count',
    'pred_gap_count',
    'matched_gap_count',
    'gap_precision',
    'gap_recall',
    'overlay_file',
)


def _format_csv_val(val: Any) -> str:
    if val is None:
        return 'NA'
    if isinstance(val, bool):
        return 'true' if val else 'false'
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return f'{val:.6f}' if math.isfinite(val) else 'NA'
    return str(val)


def _median_defined(values: Sequence[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(np.median(clean)) if clean else None


def _iqr_defined(values: Sequence[float]) -> float | None:
    if not values:
        return None
    q25, q75 = np.percentile(values, [25.0, 75.0])
    return float(q75 - q25)


def _aggregate_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {
            'frame_count': 0,
            'median_abs_paired_width_error_nm': None,
            'median_signed_paired_width_bias_nm': None,
            'pred_width_median_nm': None,
            'pred_width_iqr_nm': None,
            'ref_width_median_nm': None,
            'ref_width_iqr_nm': None,
            'matched_length_nm': 0.0,
            'eligible_length_nm': 0.0,
            'matched_fraction': None,
            'missed_length_nm': 0.0,
            'dice': None,
            'centerline_f1_50nm': None,
            'centerline_f1_25nm': None,
            'continuity': None,
            'covered_route_length_nm': 0.0,
            'evaluable_route_length_nm': 0.0,
            'ref_gap_count': None,
            'pred_gap_count': None,
            'matched_gap_count': None,
            'gap_precision': None,
            'gap_recall': None,
        }

    pooled_abs_err: list[float] = []
    pooled_signed_bias: list[float] = []
    pooled_pred_w: list[float] = []
    pooled_ref_w: list[float] = []
    any_event_labels = False
    ref_gaps_sum = 0
    pred_gaps_sum = 0
    matched_gaps_sum = 0

    for rec in records:
        det = rec['_details']
        pooled_abs_err.extend(det['width_match']['paired_abs_errors_nm'])
        pooled_signed_bias.extend(det['width_match']['paired_signed_biases_nm'])
        pooled_pred_w.extend(det['pred_width_info']['widths_nm'].tolist())
        pooled_ref_w.extend(det['ref_width_info']['widths_nm'].tolist())
        if det['route_info']['event_labels_present']:
            any_event_labels = True
            ref_gaps_sum += int(rec['ref_gap_count'] or 0)
            pred_gaps_sum += int(rec['pred_gap_count'] or 0)
            matched_gaps_sum += int(rec['matched_gap_count'] or 0)

    matched_len = float(sum(float(r['matched_length_nm']) for r in records))
    eligible_len = float(sum(float(r['eligible_length_nm']) for r in records))
    missed_len = max(0.0, eligible_len - matched_len)
    cov_len = float(sum(float(r['covered_route_length_nm']) for r in records))
    eval_len = float(sum(float(r['evaluable_route_length_nm']) for r in records))

    return {
        'frame_count': len(records),
        'median_abs_paired_width_error_nm': (float(np.median(pooled_abs_err)) if pooled_abs_err else None),
        'median_signed_paired_width_bias_nm': (float(np.median(pooled_signed_bias)) if pooled_signed_bias else None),
        'pred_width_median_nm': (float(np.median(pooled_pred_w)) if pooled_pred_w else None),
        'pred_width_iqr_nm': _iqr_defined(pooled_pred_w),
        'ref_width_median_nm': (float(np.median(pooled_ref_w)) if pooled_ref_w else None),
        'ref_width_iqr_nm': _iqr_defined(pooled_ref_w),
        'matched_length_nm': matched_len,
        'eligible_length_nm': eligible_len,
        'matched_fraction': ((matched_len / eligible_len) if eligible_len > 0.0 else None),
        'missed_length_nm': missed_len,
        'dice': _median_defined([r['dice'] for r in records]),
        'centerline_f1_50nm': _median_defined([r['centerline_f1_50nm'] for r in records]),
        'centerline_f1_25nm': _median_defined([r['centerline_f1_25nm'] for r in records]),
        'continuity': ((cov_len / eval_len) if eval_len > 0.0 else None),
        'covered_route_length_nm': cov_len,
        'evaluable_route_length_nm': eval_len,
        'ref_gap_count': (ref_gaps_sum if any_event_labels else None),
        'pred_gap_count': (pred_gaps_sum if any_event_labels else None),
        'matched_gap_count': (matched_gaps_sum if any_event_labels else None),
        'gap_precision': ((matched_gaps_sum / pred_gaps_sum) if (any_event_labels and pred_gaps_sum > 0) else None),
        'gap_recall': ((matched_gaps_sum / ref_gaps_sum) if (any_event_labels and ref_gaps_sum > 0) else None),
    }


def run_evaluation(
    *,
    manifest_path: Path,
    split: str,
    method: str,
    out_dir: Path,
    seed: int = 111,
    target_width_min_nm: float = 30.0,
    target_width_max_nm: float = 200.0,
    polarity: str = 'auto',
    prob_threshold: float = 0.5,
    arc_step_nm: float = 10.0,
    match_tol_nm: float = 50.0,
    corridor_nm: float = 50.0,
    min_gap_nm: float = 50.0,
    gap_iou_threshold: float = 0.5,
    raw_argv: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run manifest validation, evaluate requested split, and write fail-closed output bundle."""
    if out_dir.exists() or out_dir.is_symlink():
        raise FileExistsError(f'Refusing existing --out directory fail-closed: {_sanitize_path_label(out_dir)}')
    if method not in {'classical', 'precomputed'}:
        raise ValueError(f'Unsupported --method {method!r}; expected classical or precomputed')
    if not (0.0 < prob_threshold < 1.0):
        raise ValueError(f'prob_threshold must be in (0, 1), got {prob_threshold}')

    target_split = split.strip().lower()
    if not target_split or target_split == 'exclude':
        raise ValueError(f'Invalid target --split {split!r}')

    rows = load_and_validate_manifest(manifest_path, method=method, target_split=target_split)
    manifest_dir = manifest_path.parent
    manifest_sha = _sha256_file(manifest_path)

    split_tuples = sorted(
        f'{r.frame_id}|{r.split}|{r.group_id}|{r.label_status}|{r.disk_status}|{r.image_file_sha256}' for r in rows
    )
    split_hash = _sha256_bytes('\n'.join(split_tuples).encode('utf-8'))

    # Pre-load and validate before creating out_dir so failures leave nothing on disk
    excluded_frames: list[dict[str, Any]] = []
    scored_records: list[dict[str, Any]] = []
    input_hashes: list[dict[str, str]] = []
    pending_overlays: list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]] = []
    used_overlay_names: set[str] = set()

    for row in rows:
        input_hashes.append(
            {
                'frame_id': row.frame_id,
                'split': row.split,
                'role': 'image',
                'file': _sanitize_path_label(row.image_path, manifest_dir),
                'sha256': row.image_file_sha256,
                'status': row.disk_status,
            }
        )
        if row.split == 'exclude':
            excluded_frames.append(
                {
                    'frame_id': row.frame_id,
                    'group_id': row.group_id,
                    'specimen_id': row.specimen_id,
                    'parent_id': row.parent_id,
                    'modality': row.modality,
                    'split': row.split,
                    'label_status': row.label_status,
                    'reason': 'split_exclude',
                }
            )
            continue

        if row.split != target_split:
            continue

        if row.label_status != 'reviewed':
            excluded_frames.append(
                {
                    'frame_id': row.frame_id,
                    'group_id': row.group_id,
                    'specimen_id': row.specimen_id,
                    'parent_id': row.parent_id,
                    'modality': row.modality,
                    'split': row.split,
                    'label_status': row.label_status,
                    'reason': f'label_status_{row.label_status}',
                }
            )
            continue

        assert row.mask_path is not None
        img = load_array_2d(row.image_path)
        ref_mask = validate_trinary_mask(load_array_2d(row.mask_path), expected_shape=img.shape)
        input_hashes.append(
            {
                'frame_id': row.frame_id,
                'split': row.split,
                'role': 'mask',
                'file': _sanitize_path_label(row.mask_path, manifest_dir),
                'sha256': _sha256_file(row.mask_path),
                'status': 'opened',
            }
        )

        # Quarantine frames whose entire mask is 255 ignore (zero reviewed area)
        if bool(np.all(ref_mask == 255)):
            excluded_frames.append(
                {
                    'frame_id': row.frame_id,
                    'group_id': row.group_id,
                    'specimen_id': row.specimen_id,
                    'parent_id': row.parent_id,
                    'modality': row.modality,
                    'split': row.split,
                    'label_status': row.label_status,
                    'reason': 'all_ignore_255',
                }
            )
            continue

        if method == 'classical':
            pol_req = row.polarity_override or polarity
            pred_bool, chosen_pol = segment_classical_sato(
                img,
                row.pixel_size_nm,
                target_width_min_nm=target_width_min_nm,
                target_width_max_nm=target_width_max_nm,
                polarity=pol_req,
            )
        else:
            assert row.pred_path is not None
            raw_pred = load_array_2d(row.pred_path)
            input_hashes.append(
                {
                    'frame_id': row.frame_id,
                    'split': row.split,
                    'role': 'prediction',
                    'file': _sanitize_path_label(row.pred_path, manifest_dir),
                    'sha256': _sha256_file(row.pred_path),
                    'status': 'opened',
                }
            )
            if raw_pred.dtype == bool:
                pred_bool = raw_pred
            elif float(np.max(raw_pred)) > 1.0 + 1e-6:
                pred_bool = raw_pred >= (0.5 * 255.0)
            else:
                pred_bool = raw_pred >= prob_threshold
            chosen_pol = 'precomputed'

        expected_route: list[np.ndarray] | None = None
        if row.route_path is not None:
            expected_route = load_route(row.route_path, expected_shape=img.shape)
            input_hashes.append(
                {
                    'frame_id': row.frame_id,
                    'split': row.split,
                    'role': 'route',
                    'file': _sanitize_path_label(row.route_path, manifest_dir),
                    'sha256': _sha256_file(row.route_path),
                    'status': 'opened',
                }
            )

        ev = evaluate_frame(
            pred_bool,
            ref_mask,
            row.pixel_size_nm,
            expected_route=expected_route,
            arc_step_nm=arc_step_nm,
            match_tol_nm=match_tol_nm,
            corridor_nm=corridor_nm,
            min_gap_nm=min_gap_nm,
            gap_iou_threshold=gap_iou_threshold,
        )

        safe_stem = re.sub(r'[^A-Za-z0-9._-]+', '_', row.frame_id).strip('_') or 'frame'
        cand_name = f'{safe_stem}.png'
        suffix_idx = 1
        while cand_name in used_overlay_names:
            cand_name = f'{safe_stem}_{suffix_idx}.png'
            suffix_idx += 1
        used_overlay_names.add(cand_name)
        overlay_rel = f'overlays/{cand_name}'

        record = {
            'frame_id': row.frame_id,
            'group_id': row.group_id,
            'specimen_id': row.specimen_id,
            'parent_id': row.parent_id,
            'modality': row.modality,
            'split': row.split,
            'method': method,
            'polarity': chosen_pol,
            'overlay_file': overlay_rel,
            **ev,
        }
        scored_records.append(record)
        pending_overlays.append((overlay_rel, row.frame_id, img, ref_mask, pred_bool, ev))

    # Materialize outputs fail-closed
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / 'overlays').mkdir(parents=True, exist_ok=False)

    for overlay_rel, fid, img, ref_mask, pred_bool, ev in pending_overlays:
        render_overlay_png(out_dir / overlay_rel, fid, img, ref_mask, pred_bool, ev)

    # Write per_frame.csv
    per_frame_path = out_dir / 'per_frame.csv'
    with per_frame_path.open('w', encoding='utf-8', newline='') as fh:
        writer = csv.writer(fh)
        writer.writerow(CSV_COLUMNS)
        for rec in scored_records:
            writer.writerow([_format_csv_val(rec[col]) for col in CSV_COLUMNS])

    # Aggregate groups & modalities
    by_group_records: dict[str, list[dict[str, Any]]] = {}
    by_mod_records: dict[str, list[dict[str, Any]]] = {}
    for rec in scored_records:
        by_group_records.setdefault(rec['group_id'], []).append(rec)
        by_mod_records.setdefault(rec['modality'], []).append(rec)

    groups_out: dict[str, Any] = {}
    for gid in sorted(by_group_records):
        g_recs = by_group_records[gid]
        groups_out[gid] = {
            'group_id': gid,
            'specimen_ids': sorted({r['specimen_id'] for r in g_recs}),
            'parent_ids': sorted({r['parent_id'] for r in g_recs}),
            'modalities': sorted({r['modality'] for r in g_recs}),
            'frame_ids': [r['frame_id'] for r in g_recs],
            **_aggregate_records(g_recs),
        }

    modalities_out: dict[str, Any] = {}
    for mod in sorted(by_mod_records):
        modalities_out[mod] = _aggregate_records(by_mod_records[mod])

    group_list = list(groups_out.values())
    macro_keys = (
        'median_abs_paired_width_error_nm',
        'median_signed_paired_width_bias_nm',
        'pred_width_median_nm',
        'ref_width_median_nm',
        'matched_fraction',
        'dice',
        'centerline_f1_50nm',
        'centerline_f1_25nm',
        'continuity',
        'gap_precision',
        'gap_recall',
    )
    macro_summary = {k: _median_defined([g[k] for g in group_list]) for k in macro_keys}

    group_summary = {
        'split': target_split,
        'method': method,
        'scored_frame_count': len(scored_records),
        'excluded_frame_count': len(excluded_frames),
        'group_count': len(groups_out),
        'descriptive_only_single_group': len(groups_out) <= 1,
        'macro_summary': macro_summary,
        'groups': groups_out,
        'by_modality': modalities_out,
    }
    (out_dir / 'group_summary.json').write_text(json.dumps(group_summary, indent=2) + '\n', encoding='utf-8')

    exclusions_payload = {
        'split': target_split,
        'excluded_count': len(excluded_frames),
        'excluded_frames': excluded_frames,
    }
    (out_dir / 'exclusions.json').write_text(json.dumps(exclusions_payload, indent=2) + '\n', encoding='utf-8')

    parameters = {
        'target_width_min_nm': float(target_width_min_nm),
        'target_width_max_nm': float(target_width_max_nm),
        'polarity': polarity,
        'prob_threshold': float(prob_threshold),
        'arc_step_nm': float(arc_step_nm),
        'match_tol_nm': float(match_tol_nm),
        'corridor_nm': float(corridor_nm),
        'min_gap_nm': float(min_gap_nm),
        'gap_iou_threshold': float(gap_iou_threshold),
    }
    clean_cmd = _sanitize_argv(
        raw_argv if raw_argv is not None else ['scripts/mic_1_11_eval.py'],
        manifest_dir=manifest_dir,
    )
    receipt = {
        'schema': 'mic_1_11_eval_receipt/v1',
        'command': clean_cmd,
        'git_commit': _git_commit(),
        'split': target_split,
        'method': method,
        'seed': int(seed),
        'manifest_file': _sanitize_path_label(manifest_path, manifest_dir),
        'manifest_sha256': manifest_sha,
        'split_hash': split_hash,
        'parameters': parameters,
        'counts': {
            'manifest_total_rows': len(rows),
            'scored_frames': len(scored_records),
            'excluded_frames': len(excluded_frames),
            'scored_groups': len(groups_out),
            'unopened_rows': sum(1 for r in rows if r.disk_status == 'unopened'),
        },
        'input_hashes': input_hashes,
    }
    (out_dir / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    return {
        'group_summary': group_summary,
        'exclusions': exclusions_payload,
        'receipt': receipt,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Challenge 1.11 lung basement membrane evaluation harness.')
    parser.add_argument('--manifest', required=True, type=Path, help='Path to manifest CSV')
    parser.add_argument('--split', default='dev', help='Target split to evaluate (default: dev)')
    parser.add_argument(
        '--method',
        required=True,
        choices=('classical', 'precomputed'),
        help='Segmentation method: classical Sato ridge baseline or precomputed array',
    )
    parser.add_argument('--out', required=True, type=Path, help='New output directory (must not exist)')
    parser.add_argument('--seed', type=int, default=111, help='Evaluation seed recorded in receipt (default: 111)')
    parser.add_argument('--target-width-min-nm', type=float, default=30.0, help='Lower physical BM width bound in nm')
    parser.add_argument('--target-width-max-nm', type=float, default=200.0, help='Upper physical BM width bound in nm')
    parser.add_argument(
        '--polarity',
        default='auto',
        choices=('auto', 'dark', 'bright'),
        help='Classical Sato ridge contrast polarity (default: auto)',
    )
    parser.add_argument('--prob-threshold', type=float, default=0.5, help='Probability cutoff for precomputed arrays')
    parser.add_argument('--arc-step-nm', type=float, default=10.0, help='Physical arc step for medial width sampling')
    parser.add_argument('--match-tol-nm', type=float, default=50.0, help='1-to-1 medial-axis matching tolerance in nm')
    parser.add_argument('--corridor-nm', type=float, default=50.0, help='Transverse route coverage half-width in nm')
    parser.add_argument('--min-gap-nm', type=float, default=50.0, help='Minimum physical gap length in nm')
    parser.add_argument('--gap-iou-threshold', type=float, default=0.5, help='Minimum interval IoU for 1-to-1 gap match')
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    parser = build_arg_parser()
    args = parser.parse_args(raw)
    try:
        run_evaluation(
            manifest_path=args.manifest,
            split=args.split,
            method=args.method,
            out_dir=args.out,
            seed=args.seed,
            target_width_min_nm=args.target_width_min_nm,
            target_width_max_nm=args.target_width_max_nm,
            polarity=args.polarity,
            prob_threshold=args.prob_threshold,
            arc_step_nm=args.arc_step_nm,
            match_tol_nm=args.match_tol_nm,
            corridor_nm=args.corridor_nm,
            min_gap_nm=args.min_gap_nm,
            gap_iou_threshold=args.gap_iou_threshold,
            raw_argv=['scripts/mic_1_11_eval.py', *raw],
        )
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
