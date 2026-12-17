"""SPEC-1.11-RD-01: deterministic, auditable split construction and verification for Challenge 1.11 (RD-M0).

Everything here is derived from three git-ignored index files under ``data/challenges_2026/1.11/index/``
(``manifest_mic_1_11.csv``, ``calibration_audit.csv``, ``tem_grouping_audit.json``) plus image headers. The only pixel
data read is (a) the decode-and-hash pass of the frozen ``scripts/mic_1_11_eval.py:load_and_validate_manifest`` and
(b) the painted-stroke count of the reviewed SBF-SEM slice ``0031`` used to check that both spatial halves hold
foreground. Raw ``.nxs`` ``axis_i`` arrays and TEM ``.TIF`` tag 40022 are read (headers / axes only, no image data)
to re-check every pitch independently of the cached ``calibration_audit.csv``. No unlabelled frame is looked at,
fitted or scored here.

Output paths are repo-relative POSIX strings only (S-3, G-5).
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from PIL import Image

from . import DATA_REL, REPO_ROOT, load_script_module

SCHEMA = 'split_1_11/v1'
SALT = 'mic3_1_11_rd_m0_v1:'
NCC_THRESHOLD = 0.45
PITCH_TOL_NM = 1e-4
THICKNESS_CUTOFF_NM = 7.35
DETECTION_ONLY_MIN_NM = 12.13
TEM_RAW_SHAPE_HW = (2099, 2048)
TEM_CLEAN_SHAPE_HW = (2048, 2048)
TRS_BAR_ROWS = 51
Z_PITCH_CANDIDATES_NM = (50.0, 70.0)

REVIEWED_TEM = ('Os80_IIb_05', 'Os80_IIb_11', 'Os80_IIb_17', 'Os80_IIb_26', 'Os80_IIb_28',
                'Os80_IIb_38', 'Os80_IIb_39', 'Os80_IIb_44', 'Os80_IIb_46')
DETECTION_ONLY_REVIEWED_TEM = ('Os80_IIb_05',)
# src/mic_agent/pilot_1_11/pipeline.py:128 (design_evidence): unlabelled TEM frames used to tune the pilot detector.
PILOT_DESIGN_TEM = ('Os80_IIb_08', 'Os80_IIb_18', 'Os80_IIb_22', 'Os80_IIb_24',
                    'Os80_IIb_29', 'Os80_IIb_37', 'Os80_IIb_43', 'Os80_IIb_45')
# Public handoff / Drive review run 20261215-1.11-tem02-blind touched this frame.
HANDOFF_TOUCHED_TEM = ('Os80_IIb_02',)
EXPECTED_CLUSTERS = (
    ('Os80_IIb_11', 'Os80_IIb_19', 'Os80_IIb_20'),
    ('Os80_IIb_12', 'Os80_IIb_13', 'Os80_IIb_14'),
    ('Os80_IIb_21', 'Os80_IIb_22', 'Os80_IIb_23'),
    ('Os80_IIb_37', 'Os80_IIb_38'),
)
RESERVED_QUOTA = {'3.37705': 1, '4.18787': 3, '5.51034': 3, '7.34515': 1}
RESERVED_LABEL = ('dev-prospective (unlabelled, non-strictly-fresh; zero prior design/tuning/label access)')

FOLDS: dict[str, dict[str, list[str]]] = {
    'F0': {'val': ['Os80_IIb_17', 'Os80_IIb_39'], 'overlap_neighbors': []},
    'F1': {'val': ['Os80_IIb_26', 'Os80_IIb_11'], 'overlap_neighbors': ['Os80_IIb_19', 'Os80_IIb_20']},
    'F2': {'val': ['Os80_IIb_44', 'Os80_IIb_28'], 'overlap_neighbors': []},
    'F3': {'val': ['Os80_IIb_46', 'Os80_IIb_38'], 'overlap_neighbors': ['Os80_IIb_37']},
}
MEMBER1_COMPAT_6_3 = {
    'train': ['Os80_IIb_17', 'Os80_IIb_39', 'Os80_IIb_26', 'Os80_IIb_11', 'Os80_IIb_44', 'Os80_IIb_28'],
    'val': ['Os80_IIb_46', 'Os80_IIb_38', 'Os80_IIb_05'],
}

SBF_LABELLED = '03_Image_sequence_sorted_Hackathon0031'
SBF_PX_NM = 7.0
SBF_GUARD_MIN_NM = 1000.0
SBF_MIN_FG_PER_HALF = 40_000


# ------------------------------------------------------------------------------------------------- small helpers --
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def salted_rank_key(frame_id: str, salt: str = SALT) -> str:
    return hashlib.sha256((salt + frame_id).encode('utf-8')).hexdigest()


def tier_key(pixel_size_nm: float) -> str:
    """Tier label as written in ``tem_grouping_audit.json`` (5 decimals, trailing zeros stripped)."""
    return f'{round(float(pixel_size_nm), 5):.5f}'.rstrip('0').rstrip('.')


def canonical_json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + '\n').encode('utf-8')


def rel(path: Path, repo: Path = REPO_ROOT) -> str:
    return path.resolve().relative_to(repo.resolve()).as_posix()


def data_root(repo: Path = REPO_ROOT) -> Path:
    return repo / DATA_REL


# ------------------------------------------------------------------------------------------------- manifest --
def load_manifest_rows(repo: Path = REPO_ROOT, open_payloads: bool = True) -> list[Any]:
    """Rows of the 1.11 manifest through the frozen evaluator (``scripts/mic_1_11_eval.py`` is never edited).

    ``open_payloads=True`` runs ``load_and_validate_manifest(..., method='classical', target_split='dev')``: it decodes
    and hashes every dev image against the preregistered ``image_sha256`` and validates reviewed trinary masks.
    ``open_payloads=False`` runs only the zero-payload metadata validation.
    """
    ev = load_script_module('mic_1_11_eval', repo)
    manifest = data_root(repo) / 'index' / 'manifest_mic_1_11.csv'
    if open_payloads:
        return ev.load_and_validate_manifest(manifest, method='classical', target_split='dev')
    return ev.validate_manifest_metadata(manifest)


def _row_dicts(rows: Iterable[Any]) -> dict[str, dict[str, Any]]:
    out = {}
    for r in rows:
        out[r.frame_id] = {'frame_id': r.frame_id, 'split': r.split, 'modality': r.modality,
                           'pixel_size_nm': float(r.pixel_size_nm), 'label_status': r.label_status,
                           'group_id': r.group_id, 'disk_status': r.disk_status,
                           'preregistered_image_sha256': r.preregistered_image_sha256,
                           'image_file_sha256': r.image_file_sha256}
    return out


# ------------------------------------------------------------------------------------------------- calibration --
def check_pitch(frame_id: str, manifest_px_nm: float, reference_px_nm: float, source: str,
                tol_nm: float = PITCH_TOL_NM) -> float:
    """Raise ``ValueError`` if a manifest pitch disagrees with a raw ``.nxs`` / ``.TIF`` pitch by more than ``tol_nm``.

    Catches the ``10x`` ``TEM_metadata.pdf`` locale bug and the Photoshop ``72 DPI`` overwrite (352777.8 nm/px).
    """
    if not (math.isfinite(manifest_px_nm) and math.isfinite(reference_px_nm)):
        raise ValueError(f'{frame_id}: non-finite pitch ({manifest_px_nm!r} vs {source} {reference_px_nm!r})')
    diff = abs(float(manifest_px_nm) - float(reference_px_nm))
    if diff > tol_nm:
        raise ValueError(f'{frame_id}: manifest pitch {manifest_px_nm} nm/px differs from {source} '
                         f'{reference_px_nm} nm/px by {diff:.6g} > {tol_nm} nm/px')
    return diff


def _parse_hw(text: str) -> tuple[int, int]:
    h, w = text.lower().split('x')
    return int(h), int(w)


def audit_calibration(manifest_px: Mapping[str, float], calibration_rows: Sequence[Mapping[str, str]],
                      tol_nm: float = PITCH_TOL_NM) -> dict[str, Any]:
    """Cross-check every manifest pitch against ``calibration_audit.csv`` (``.nxs`` and the raw TIFF vendor tag).

    The TEM vendor tag ``tiff_trs_pixel_size_nm`` is **required** for every TEM row (a missing tag raises; the rounded
    TIFF resolution is never substituted for TEM). SBF-SEM TIFFs carry no TRS tag, so only their second source is
    ``tiff_res_pixel_size_nm``. ``pdf_pixel_size_nm`` and the rounded resolution tag are reported but never used for
    scale. This audits the cached CSV only; ``audit_raw_calibration`` re-reads the raw ``.TIF`` / ``.nxs`` headers.
    """
    by_id = {r['frame_id']: r for r in calibration_rows}
    missing = sorted(set(manifest_px) - set(by_id))
    if missing:
        raise ValueError(f'calibration_audit.csv lacks frames {missing}')
    max_diff = 0.0
    per_frame = {}
    section_thickness = set()
    for fid in sorted(manifest_px):
        r = by_id[fid]
        px = float(manifest_px[fid])
        d_nxs = check_pitch(fid, px, float(r['nxs_pixel_size_nm']), 'nxs_pixel_size_nm', tol_nm)
        trs = (r.get('tiff_trs_pixel_size_nm') or '').strip()
        modality = (r.get('modality') or '').strip()
        if modality == 'TEM':
            if not trs:
                raise ValueError(f'{fid}: TEM row lacks tiff_trs_pixel_size_nm (the vendor TRS tag is required; the '
                                 'TIFF resolution tag is never substituted for TEM)')
            tiff_src, tiff_val = 'tiff_trs_pixel_size_nm', float(trs)
        elif modality == 'SBFSEM':
            tiff_src, tiff_val = 'tiff_res_pixel_size_nm', float(r['tiff_res_pixel_size_nm'])
        else:
            raise ValueError(f'{fid}: unknown modality {modality!r} in calibration_audit.csv')
        d_tif = check_pitch(fid, px, tiff_val, tiff_src, tol_nm)
        max_diff = max(max_diff, d_nxs, d_tif)
        pdf = (r.get('pdf_pixel_size_nm') or '').strip()
        per_frame[fid] = {'modality': r['modality'], 'raw_shape_hw': list(_parse_hw(r['raw_shape_hw'])),
                          'clean_shape_hw': list(_parse_hw(r['clean_shape_hw'])), 'tiff_source': tiff_src,
                          'pdf_abs_diff_nm': None if not pdf else round(abs(float(pdf) - px), 6)}
        section_thickness.add(round(float(r['nxs_section_thickness_nm']), 6))
    return {'n_frames': len(per_frame), 'max_abs_diff_nm_per_px': max_diff, 'tol_nm_per_px': tol_nm,
            'sources': ['nxs_pixel_size_nm', 'tiff_trs_pixel_size_nm (TEM, required) / tiff_res_pixel_size_nm '
                        '(SBF-SEM only)'],
            'never_used_for_scale': ['pdf_pixel_size_nm (TEM_metadata.pdf, 10x locale bug)',
                                     'annotated Photoshop export resolution (72 DPI overwrite)'],
            'nxs_section_thickness_nm_values': sorted(section_thickness), 'per_frame': per_frame}


TAG_TRS_PIXEL_MM = 40022           # raw TEM .TIF vendor tag: pixel size in mm (as in the frozen pilot calibration)
NXS_AXIS_I = 'entry1/measurement/event1/image1/image_2d/axis_i'
RAW_REL_TOL = 2e-3
_AXIS_UNIT_NM = {'nm': 1.0, 'um': 1e3, 'µm': 1e3, 'm': 1e9}


def raw_tif_trs_pixel_nm(path: Path) -> float:
    """Vendor TRS pixel size (nm) from tag 40022 of a raw TEM ``.TIF``. Header only; no pixel decode."""
    with Image.open(path) as im:
        v = im.tag_v2.get(TAG_TRS_PIXEL_MM)
    if isinstance(v, tuple):
        v = v[0] if v else None
    if v is None:
        raise ValueError(f'{path.name}: raw TIF lacks vendor tag {TAG_TRS_PIXEL_MM}')
    return float(v) * 1e6


def raw_nxs_pixel_nm(path: Path) -> float:
    """Median step (nm) of ``axis_i`` in a raw ``.nxs``. Reads the axis only; the image dataset is never read."""
    import h5py
    with h5py.File(path, 'r') as f:
        axis = f[NXS_AXIS_I]
        units = axis.attrs.get('units')
        units = units.decode() if isinstance(units, bytes) else str(units)
        vals = np.asarray(axis[()], dtype=np.float64)
    if units not in _AXIS_UNIT_NM:
        raise ValueError(f'{path.name}: unsupported axis_i units {units!r}')
    if vals.ndim != 1 or vals.size < 2:
        raise ValueError(f'{path.name}: axis_i is not a 1D axis')
    return float(np.median(np.diff(vals))) * _AXIS_UNIT_NM[units]


def _rel_diff(a: float, b: float) -> float:
    return abs(float(a) - float(b)) / abs(float(b))


def audit_raw_calibration(manifest_px: Mapping[str, float], modality: Mapping[str, str], repo: Path = REPO_ROOT,
                          rel_tol: float = RAW_REL_TOL) -> dict[str, Any]:
    """Independent check of every manifest pitch against the raw files, so ``calibration_audit.csv`` cannot be spoofed.

    Every frame: the ``.nxs`` ``axis_i`` step. Every TEM frame: also raw ``.TIF`` tag 40022. Relative tolerance
    ``rel_tol`` (2e-3, as in ``pilot_1_11.calibration``). Raises ``ValueError`` on any disagreement or missing file.
    """
    raw = data_root(repo) / 'raw'
    max_nxs = max_tif = 0.0
    n_tif = 0
    for fid in sorted(manifest_px):
        px = float(manifest_px[fid])
        if not (math.isfinite(px) and px > 0):
            raise ValueError(f'{fid}: manifest pitch {px!r} is not finite and > 0')
        mod = modality[fid]
        sub = {'TEM': 'TEM_nxs_files', 'SBFSEM': 'SEM_nxs_files'}.get(mod)
        if sub is None:
            raise ValueError(f'{fid}: unknown modality {mod!r}')
        nxs = raw_nxs_pixel_nm(raw / sub / f'{fid}.nxs')
        d = _rel_diff(nxs, px)
        if not d <= rel_tol:
            raise ValueError(f'{fid}: raw .nxs axis_i step {nxs} nm differs from manifest {px} nm/px (rel {d:.3g})')
        max_nxs = max(max_nxs, d)
        if mod == 'TEM':
            tif = raw_tif_trs_pixel_nm(raw / 'TEM_TIF_files' / f'{fid}.TIF')
            d = _rel_diff(tif, px)
            if not d <= rel_tol:
                raise ValueError(f'{fid}: raw TIF tag {TAG_TRS_PIXEL_MM} {tif} nm differs from manifest {px} nm/px '
                                 f'(rel {d:.3g})')
            max_tif, n_tif = max(max_tif, d), n_tif + 1
    return {'n_frames_nxs': len(manifest_px), 'n_tem_tif': n_tif, 'rel_tol': rel_tol,
            'max_rel_diff_nxs_axis_i': float(f'{max_nxs:.3g}'), 'max_rel_diff_tif_tag_40022': float(f'{max_tif:.3g}'),
            'sources': [f'raw .nxs {NXS_AXIS_I} median step (all frames)',
                        f'raw TEM .TIF tag {TAG_TRS_PIXEL_MM} (pixel size in mm, all TEM frames)'],
            'pixels_decoded': 0}


def read_calibration_rows(repo: Path = REPO_ROOT) -> list[dict[str, str]]:
    with (data_root(repo) / 'index' / 'calibration_audit.csv').open(newline='', encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


def z_pitch_record(repo: Path = REPO_ROOT) -> dict[str, Any]:
    align = json.loads((data_root(repo) / 'index' / 'sbfsem_alignment.json').read_text(encoding='utf-8'))
    disc = align.get('z_step_discrepancy', {})
    pair = sorted({float(disc['nxs_sample_thickness_nm']), float(disc['readme_approx_nm'])})
    if tuple(pair) != Z_PITCH_CANDIDATES_NM:
        raise ValueError(f'SBF-SEM Z-pitch candidates changed: {pair}')
    return {'status': 'UNRESOLVED', 'candidates_nm': list(Z_PITCH_CANDIDATES_NM),
            'sources': {'nxs_sample_thickness_nm': float(disc['nxs_sample_thickness_nm']),
                        'readme_approx_nm': float(disc['readme_approx_nm'])},
            'rule': 'every 3D thickness is emitted as the pair {50 nm, 70 nm}; never pick one silently'}


# ------------------------------------------------------------------------------------------------- image headers --
def image_shape_hw(path: Path) -> tuple[int, int]:
    """Header-only shape (PIL ``size`` is (W, H)); no pixel decode."""
    with Image.open(path) as im:
        w, h = im.size
    return int(h), int(w)


def verify_tem_shapes(frame_ids: Sequence[str], repo: Path = REPO_ROOT) -> dict[str, Any]:
    gray = data_root(repo) / 'preprocessed' / 'images_gray'
    bad = {}
    for fid in frame_ids:
        hw = image_shape_hw(gray / f'{fid}.png')
        if hw != TEM_CLEAN_SHAPE_HW:
            bad[fid] = list(hw)
    if bad:
        raise ValueError(f'TEM images not cropped to {TEM_CLEAN_SHAPE_HW}: {bad}')
    return {'n_tem': len(frame_ids), 'shape_hw': list(TEM_CLEAN_SHAPE_HW), 'raw_shape_hw': list(TEM_RAW_SHAPE_HW),
            'trs_bar_rows_cropped': TRS_BAR_ROWS}


# ------------------------------------------------------------------------------------------------- overlap clusters --
class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            lo, hi = sorted((ra, rb))
            self.parent[hi] = lo


def overlap_clusters(grouping_audit: Mapping[str, Any], threshold: float = NCC_THRESHOLD) -> list[list[str]]:
    pairs = grouping_audit['high_ncc_overlap_candidates_ge_0.45']
    uf = UnionFind()
    for p in pairs:
        if float(p['overlap_ncc']) >= threshold:
            uf.union(p['frame_a'], p['frame_b'])
    comps: dict[str, list[str]] = {}
    for f in list(uf.parent):
        comps.setdefault(uf.find(f), []).append(f)
    return sorted(sorted(c) for c in comps.values() if len(c) >= 2)


def read_grouping_audit(repo: Path = REPO_ROOT) -> dict[str, Any]:
    return json.loads((data_root(repo) / 'index' / 'tem_grouping_audit.json').read_text(encoding='utf-8'))


# ------------------------------------------------------------------------------------------------- selection --
def select_reserved(candidates_by_tier: Mapping[str, Sequence[str]], quota: Mapping[str, int] = RESERVED_QUOTA,
                    salt: str = SALT) -> dict[str, list[str]]:
    """Per tier, take the ``quota`` frames with the smallest ``sha256(salt + frame_id)`` hex digest."""
    out = {}
    for tier, n in quota.items():
        pool = sorted(candidates_by_tier.get(tier, ()), key=lambda f: (salted_rank_key(f, salt), f))
        if len(pool) < n:
            raise ValueError(f'tier {tier}: only {len(pool)} eligible frames for quota {n}')
        out[tier] = sorted(pool[:n])
    return out


def _cluster_of(frame_id: str, clusters: Sequence[Sequence[str]]) -> tuple[str, ...] | None:
    for c in clusters:
        if frame_id in c:
            return tuple(c)
    return None


def _group_name(members: Sequence[str]) -> str:
    return 'cluster_' + '_'.join(m.rsplit('_', 1)[-1] for m in sorted(members))


# ------------------------------------------------------------------------------------------------- SBF-SEM split --
def sbfsem_spatial_split(shape_hw: tuple[int, int], px_nm: float = SBF_PX_NM,
                         guard_min_nm: float = SBF_GUARD_MIN_NM) -> dict[str, Any]:
    h, w = shape_hw
    mid_x = w // 2
    guard_half_px = int(math.ceil(guard_min_nm / (2.0 * px_nm)))
    g0, g1 = mid_x - guard_half_px, mid_x + guard_half_px
    guard_nm = (g1 - g0) * px_nm
    if guard_nm < guard_min_nm:
        raise ValueError('guard band below 1 um')
    return {'shape_hw': [h, w], 'pixel_size_nm': px_nm, 'mid_x': mid_x, 'guard_half_px': guard_half_px,
            'guard_band_px': [g0, g1], 'guard_band_nm': guard_nm, 'guard_min_nm': guard_min_nm,
            'train_cols': [0, g0], 'val_cols': [g1, w], 'label': 'spatial_dev_validation',
            'note': 'left half trains, right half is spatial dev-validation; never held-out, no independent '
                    'generalization claim'}


def sbfsem_foreground_per_half(split: Mapping[str, Any], repo: Path = REPO_ROOT) -> dict[str, int]:
    """Count painted (==1) stroke pixels of the reviewed slice in each column range. Unpainted pixels are unknown."""
    path = data_root(repo) / 'annotations' / 'masks_trinary' / f'{SBF_LABELLED}_mask.png'
    with Image.open(path) as im:
        arr = np.asarray(im)
    if tuple(arr.shape) != tuple(split['shape_hw']):
        raise ValueError(f'SBF-SEM mask shape {arr.shape} != {split["shape_hw"]}')
    if not set(np.unique(arr).tolist()) <= {0, 1, 255}:
        raise ValueError('SBF-SEM mask is not trinary')
    fg = arr == 1
    (t0, t1), (v0, v1), (g0, g1) = split['train_cols'], split['val_cols'], split['guard_band_px']
    return {'train_fg_px': int(fg[:, t0:t1].sum()), 'val_fg_px': int(fg[:, v0:v1].sum()),
            'guard_fg_px': int(fg[:, g0:g1].sum())}


# ------------------------------------------------------------------------------------------------- build --
def build_split(rows: Sequence[Any], grouping_audit: Mapping[str, Any], calibration_rows: Sequence[Mapping[str, str]],
                repo: Path = REPO_ROOT, check_images: bool = True, check_raw: bool | None = None) -> dict[str, Any]:
    """Build and self-verify ``split_1_11_v1``. Raises on any violated RD-01 invariant (HARD STOP).

    ``check_raw`` (default: whenever the rows come from ``open_payloads=True`` and ``check_images``) re-reads every raw
    ``.nxs`` ``axis_i`` step and TEM ``.TIF`` tag 40022 against the manifest pitch (``audit_raw_calibration``).
    """
    info = _row_dicts(rows)
    payloads_opened = all(r['disk_status'] == 'opened' for r in info.values())
    if check_raw is None:
        check_raw = bool(check_images and payloads_opened)
    tem = {f: r for f, r in info.items() if r['modality'] == 'TEM'}
    sbf = {f: r for f, r in info.items() if r['modality'] == 'SBFSEM'}
    if len(tem) != 46 or len(sbf) != 7:
        raise ValueError(f'expected 46 TEM + 7 SBF-SEM frames, got {len(tem)} + {len(sbf)}')
    reviewed_tem = sorted(f for f, r in tem.items() if r['label_status'] == 'reviewed')
    if tuple(reviewed_tem) != REVIEWED_TEM:
        raise ValueError(f'reviewed TEM set changed: {reviewed_tem}')
    reviewed_sbf = sorted(f for f, r in sbf.items() if r['label_status'] == 'reviewed')
    if reviewed_sbf != [SBF_LABELLED]:
        raise ValueError(f'reviewed SBF-SEM set changed: {reviewed_sbf}')
    unlabelled_tem = sorted(f for f, r in tem.items() if r['label_status'] != 'reviewed')

    # Calibration provenance (raw .nxs / .TIF only) and TRS crop.
    calib = audit_calibration({f: r['pixel_size_nm'] for f, r in info.items()}, calibration_rows)
    calib_modality = {r['frame_id']: (r.get('modality') or '').strip() for r in calibration_rows}
    bad_mod = sorted(f for f, r in info.items() if calib_modality.get(f) != r['modality'])
    if bad_mod:
        raise ValueError(f'calibration_audit.csv modality disagrees with the manifest for {bad_mod}')
    raw_calib = audit_raw_calibration({f: r['pixel_size_nm'] for f, r in info.items()},
                                      {f: r['modality'] for f, r in info.items()}, repo) if check_raw else None
    for f in tem:
        pf = calib['per_frame'][f]
        if tuple(pf['raw_shape_hw']) != TEM_RAW_SHAPE_HW or tuple(pf['clean_shape_hw']) != TEM_CLEAN_SHAPE_HW:
            raise ValueError(f'{f}: TEM shapes {pf["raw_shape_hw"]} -> {pf["clean_shape_hw"]} are not the TRS crop')
    shapes = verify_tem_shapes(sorted(tem), repo) if check_images else None

    # Overlap clusters (Union-Find over NCC >= 0.45).
    clusters = overlap_clusters(grouping_audit)
    if clusters != sorted(sorted(c) for c in EXPECTED_CLUSTERS):
        raise ValueError(f'overlap clusters changed: {clusters}')
    pairs = grouping_audit['high_ncc_overlap_candidates_ge_0.45']
    pairs_touching_17 = sum(1 for p in pairs if 'Os80_IIb_17' in (p['frame_a'], p['frame_b']))
    if pairs_touching_17 != 0:
        raise ValueError('an overlap pair touches Os80_IIb_17')
    cluster_members = sorted({m for c in clusters for m in c})

    # Tiers from the audit and the manifest must agree.
    tiers = {k: sorted(v['frames']) for k, v in grouping_audit['tem_magnification_tiers_nm'].items()}
    for t, frames in tiers.items():
        for f in frames:
            if tier_key(tem[f]['pixel_size_nm']) != t:
                raise ValueError(f'{f}: manifest tier {tier_key(tem[f]["pixel_size_nm"])} != audit tier {t}')
    tier_of = {f: tier_key(r['pixel_size_nm']) for f, r in tem.items()}

    # Freshness eligibility audit.
    excluded = {
        'reviewed_tem': list(REVIEWED_TEM),
        'overlap_cluster_members': cluster_members,
        'pilot_1_11_design_unlabelled_tem': list(PILOT_DESIGN_TEM),
        'public_handoff_drive_review_tem': list(HANDOFF_TOUCHED_TEM),
    }
    excluded_all = set().union(*map(set, excluded.values()))
    untouched = sorted(f for f in unlabelled_tem if f not in excluded_all)
    eligible = sorted(f for f in untouched if tem[f]['pixel_size_nm'] <= THICKNESS_CUTOFF_NM)
    eligible_by_tier: dict[str, list[str]] = {}
    for f in eligible:
        eligible_by_tier.setdefault(tier_of[f], []).append(f)
    if len(eligible) != 15:
        raise ValueError(f'expected 15 untouched non-cluster singletons <= 7.35 nm/px, got {len(eligible)}')
    reserved_by_tier = select_reserved(eligible_by_tier)
    reserved = sorted(f for v in reserved_by_tier.values() for f in v)
    if len(reserved) != 8:
        raise ValueError('reserved pool must hold exactly 8 frames')

    # Folds: the locked table must equal the data-derived neighbour sets.
    fold_of_val = {f: k for k, v in FOLDS.items() for f in v['val']}
    cv_frames = sorted(fold_of_val)
    if sorted(set(REVIEWED_TEM) - set(DETECTION_ONLY_REVIEWED_TEM)) != cv_frames:
        raise ValueError('CV folds must cover exactly the 8 thickness-eligible reviewed TEM frames')
    for k, v in FOLDS.items():
        t = sorted(tier_of[f] for f in v['val'])
        if t != ['3.37705', '5.51034']:
            raise ValueError(f'{k}: not tier-stratified ({t})')
        derived = sorted({m for f in v['val'] for m in (_cluster_of(f, clusters) or ()) if m not in v['val']})
        if derived != sorted(v['overlap_neighbors']):
            raise ValueError(f'{k}: locked overlap neighbours {v["overlap_neighbors"]} != derived {derived}')
    fold_locked = {m: k for k, v in FOLDS.items() for m in v['overlap_neighbors']}

    # RD-M2 unlabelled pool: every unlabelled TEM frame not reserved and not fold-locked, grouped by cluster.
    pool = sorted(f for f in unlabelled_tem if f not in reserved and f not in fold_locked)
    if len(pool) != 26:
        raise ValueError(f'rd_m2 pool must hold 26 frames, got {len(pool)}')
    groups: dict[str, list[str]] = {}
    for f in pool:
        c = _cluster_of(f, clusters)
        name = _group_name(c) if c else f
        groups.setdefault(name, []).append(f)
    fold_names = sorted(FOLDS)
    pool_groups = []
    for name in sorted(groups):
        members = sorted(groups[name])
        c = _cluster_of(members[0], clusters)
        if c and sorted(c) != members:
            raise ValueError(f'cluster {c} split between the rd_m2 pool and another partition')
        alloc = fold_names[int(salted_rank_key(name), 16) % len(fold_names)]
        pool_groups.append({'group_id': name, 'members': members, 'allocated_fold': alloc,
                            'tiers_nm_per_px': sorted({tier_of[m] for m in members})})

    # SBF-SEM spatial dev-validation split.
    sbf_shape = image_shape_hw(data_root(repo) / 'preprocessed' / 'images_gray' / f'{SBF_LABELLED}.png') \
        if check_images else (4068, 4638)
    sbf_split = sbfsem_spatial_split(sbf_shape)
    if check_images:
        fg = sbfsem_foreground_per_half(sbf_split, repo)
        if fg['train_fg_px'] <= SBF_MIN_FG_PER_HALF or fg['val_fg_px'] <= SBF_MIN_FG_PER_HALF:
            raise ValueError(f'SBF-SEM halves lack foreground: {fg}')
        sbf_split['foreground_px'] = fg
        sbf_split['min_fg_px_per_half'] = SBF_MIN_FG_PER_HALF

    compat_ok = (sorted(MEMBER1_COMPAT_6_3['train']) == sorted(FOLDS['F0']['val'] + FOLDS['F1']['val'] + FOLDS['F2']['val'])
                 and sorted(MEMBER1_COMPAT_6_3['val']) == sorted(FOLDS['F3']['val'] + list(DETECTION_ONLY_REVIEWED_TEM)))
    if not compat_ok:
        raise ValueError('member1_compat_6_3 no longer equals F0+F1+F2 vs F3+05')

    manifest_path = data_root(repo) / 'index' / 'manifest_mic_1_11.csv'
    split = {
        'schema_version': SCHEMA,
        'challenge': '1.11',
        'date_jst': '2026-12-15',
        'specimen': 'Os80_IIb (single human lung specimen; all frames dev)',
        'spec': 'SPEC-1.11-RD-01 (knowledge/handoff/plan_1_11_redesigned_roadmap.md section 6.3)',
        'inputs': {
            'manifest': f'{DATA_REL}/index/manifest_mic_1_11.csv',
            'manifest_sha256': sha256_file(manifest_path),
            'calibration_audit_sha256': sha256_file(data_root(repo) / 'index' / 'calibration_audit.csv'),
            'tem_grouping_audit_sha256': sha256_file(data_root(repo) / 'index' / 'tem_grouping_audit.json'),
            'manifest_loader': 'scripts/mic_1_11_eval.py:load_and_validate_manifest(method=classical, target_split=dev)',
            'payloads_hash_verified': payloads_opened,
        },
        'calibration': {k: v for k, v in calib.items() if k != 'per_frame'},
        'calibration_raw': raw_calib,
        'tem_shapes': shapes,
        'z_pitch': z_pitch_record(repo),
        'overlap_clusters': {'threshold_ncc': NCC_THRESHOLD, 'clusters': clusters,
                             'n_pairs': len(pairs), 'pairs_touching_Os80_IIb_17': pairs_touching_17},
        'tem_tiers_nm_per_px': tiers,
        'freshness_audit': {
            'calibration_read_all_53': True,
            'calibration_read_all_53_source': 'bench/results/2026-12-15-pilot-1-11-dev/NOTES.md:80',
            'rd_m0_pixel_access': 'load_and_validate_manifest decodes and SHA-256-hashes all 53 grey images '
                                  '(no visual inspection, no fitting, no scoring); raw .nxs axis_i and TEM .TIF tag '
                                  '40022 headers are read for calibration only (no pixel decode); bg audit reads only '
                                  'the 10 reviewed frames',
            'excluded_from_reserved': excluded,
            'untouched_non_cluster_singletons': untouched,
            'eligible_le_7_35_nm_per_px': eligible_by_tier,
            'n_eligible_le_7_35_nm_per_px': len(eligible),
            'classification': RESERVED_LABEL,
        },
        'reserved_prospective_pool': {
            'label': RESERVED_LABEL,
            'selection': f'per tier, smallest sha256("{SALT}" + frame_id) hex digest',
            'salt': SALT,
            'quota_by_tier': dict(RESERVED_QUOTA),
            'frames_by_tier': reserved_by_tier,
            'frames': reserved,
            'rank_keys': {f: salted_rank_key(f) for f in reserved},
            'use': 'RD-M4 H1-2b only (and optional human blind review if newly authorized); excluded from RD-M2 '
                   'pseudo-labelling, L2 fitting, dev inference and model selection',
        },
        'tem_cv_folds': {k: {'val': list(v['val']), 'overlap_neighbors': list(v['overlap_neighbors']),
                             'val_tiers_nm_per_px': [tier_of[f] for f in v['val']]} for k, v in FOLDS.items()},
        'fold_locked_unlabelled': fold_locked,
        'detection_only_reviewed_tem': list(DETECTION_ONLY_REVIEWED_TEM),
        'detection_only_note': 'Os80_IIb_05 is 15.61 nm/px: cross-magnification detection stress only, never thickness',
        'rd_m2_unlabelled_pool': {
            'frames': pool,
            'groups': pool_groups,
            'rule': 'an unlabelled frame assigned to fold Fk (fold_locked_unlabelled or allocated_fold) is excluded '
                    'from training whenever Fk is the validation fold; overlap clusters move whole',
            'allocation': f'allocated_fold = sorted(folds)[int(sha256("{SALT}" + group_id), 16) % 4]',
        },
        'member1_compat_6_3': {**MEMBER1_COMPAT_6_3, 'role': 'secondary comparison bridge only (F0+F1+F2 vs F3+05); '
                                                             'promotion decisions use F0..F3'},
        'sbfsem_0031_spatial_split': sbf_split,
        'frame_counts': {'tem': len(tem), 'sbfsem': len(sbf), 'reviewed_tem': len(REVIEWED_TEM),
                         'unlabelled_tem': len(unlabelled_tem), 'reserved': len(reserved),
                         'fold_locked_unlabelled': len(fold_locked), 'rd_m2_pool': len(pool)},
    }
    verify_split(split)
    return split


def rd_m2_training_frames(split: Mapping[str, Any], val_fold: str) -> list[str]:
    """Unlabelled TEM frames a student for validation fold ``val_fold`` may pseudo-label (never reserved frames)."""
    out = [m for g in split['rd_m2_unlabelled_pool']['groups'] if g['allocated_fold'] != val_fold for m in g['members']]
    out += [f for f, k in split['fold_locked_unlabelled'].items() if k != val_fold]
    reserved = set(split['reserved_prospective_pool']['frames'])
    if reserved & set(out):
        raise ValueError('reserved frames leaked into an RD-M2 training set')
    return sorted(out)


def verify_split(split: Mapping[str, Any]) -> None:
    """Re-check RD-01 invariants on a split dict (built or loaded from the frozen JSON)."""
    clusters = [list(c) for c in split['overlap_clusters']['clusters']]
    reserved = set(split['reserved_prospective_pool']['frames'])
    pool = set(split['rd_m2_unlabelled_pool']['frames'])
    locked = dict(split['fold_locked_unlabelled'])
    folds = split['tem_cv_folds']
    fold_of: dict[str, str] = {}
    for k, v in folds.items():
        for f in v['val'] + v['overlap_neighbors']:
            if f in fold_of:
                raise ValueError(f'{f} appears in two folds')
            fold_of[f] = k
    # Partition: reserved / pool / fold-locked / reviewed are pairwise disjoint.
    parts = {'reserved': reserved, 'pool': pool, 'locked': set(locked), 'reviewed': set(REVIEWED_TEM)}
    names = list(parts)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if parts[a] & parts[b]:
                raise ValueError(f'{a} and {b} overlap: {sorted(parts[a] & parts[b])}')
    forbidden = (set(REVIEWED_TEM) | {m for c in clusters for m in c} | set(PILOT_DESIGN_TEM) | set(HANDOFF_TOUCHED_TEM))
    if reserved & forbidden:
        raise ValueError(f'reserved pool holds touched frames {sorted(reserved & forbidden)}')
    # Every cluster lives in exactly one place (one fold, or one rd_m2 group).
    group_of = {m: g['group_id'] for g in split['rd_m2_unlabelled_pool']['groups'] for m in g['members']}
    for c in clusters:
        homes = set()
        for m in c:
            if m in fold_of:
                homes.add(('fold', fold_of[m]))
            elif m in group_of:
                homes.add(('group', group_of[m]))
            else:
                homes.add(('other', m))
        if len(homes) != 1:
            raise ValueError(f'overlap cluster {c} is split across {sorted(homes)}')
    for f, k in locked.items():
        if f not in folds[k]['overlap_neighbors']:
            raise ValueError(f'{f} locked to {k} but not listed as its neighbour')
