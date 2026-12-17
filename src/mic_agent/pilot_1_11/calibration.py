"""Physical calibration, thickness eligibility and frame grouping for the 1.11 probe.

Pixel size comes only from the ``.nxs`` axes and the raw ``.TIF`` vendor tag. The annotated Photoshop exports carry an
overwritten 72 DPI tag and are never read for scale.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

THICKNESS_CUTOFF_NM = 7.35
TRS_BAR_ROWS = 51
ELIGIBLE_LABELLED = ('Os80_IIb_11', 'Os80_IIb_28', 'Os80_IIb_38', 'Os80_IIb_39',
                     'Os80_IIb_17', 'Os80_IIb_26', 'Os80_IIb_44', 'Os80_IIb_46')
CONTEXT_ONLY_LABELLED = ('Os80_IIb_05',)
TRUE_OVERLAP_GROUP = ('Os80_IIb_12', 'Os80_IIb_13', 'Os80_IIb_14')
SBF_PREFIX = '03_Image_sequence_sorted_Hackathon00'
SBF_LABELLED = SBF_PREFIX + '31'
SBF_FRAMES = tuple(f'{SBF_PREFIX}{i}' for i in range(25, 32))
TAG_TRS_PIXEL_MM = 40022            # vendor tag: pixel size in mm


def thickness_eligible(pixel_size_nm: float, cutoff_nm: float = THICKNESS_CUTOFF_NM) -> bool:
    return bool(np.isfinite(pixel_size_nm) and 0.0 < pixel_size_nm <= cutoff_nm)


def frame_group(frame_id: str) -> str:
    """CV group: 12/13/14 share tissue (M11) and always stay together; every other frame is its own field."""
    return 'overlap_12_13_14' if frame_id in TRUE_OVERLAP_GROUP else frame_id


def load_manifest(data_root: Path) -> dict[str, dict[str, Any]]:
    with open(data_root / 'index' / 'manifest_mic_1_11.csv', newline='') as fh:
        rows = {r['frame_id']: r for r in csv.DictReader(fh)}
    for r in rows.values():
        r['pixel_size_nm'] = float(r['pixel_size_nm'])
        r['thickness_eligible'] = thickness_eligible(r['pixel_size_nm'])
        r['group'] = frame_group(r['frame_id'])
        r['quarantined'] = r['label_status'] != 'reviewed'
    return rows


def load_gray(data_root: Path, frame_id: str) -> np.ndarray:
    with Image.open(data_root / 'preprocessed' / 'images_gray' / f'{frame_id}.png') as im:
        arr = np.asarray(im)
    if arr.ndim != 2:
        raise ValueError(f'{frame_id}: expected a gray image')
    return arr.astype(np.float32)


def load_stroke_mask(data_root: Path, frame_id: str) -> np.ndarray:
    """True where the reviewer painted. Everything else is IGNORE, never a negative."""
    with Image.open(data_root / 'annotations' / 'masks_trinary' / f'{frame_id}_mask.png') as im:
        arr = np.asarray(im)
    if not set(np.unique(arr)) <= {0, 1, 255}:
        raise ValueError(f'{frame_id}: mask is not trinary')
    return arr == 1


def crop_info_bar(raw: np.ndarray) -> np.ndarray:
    """2099x2048 TRS frame -> 2048x2048 image."""
    if raw.shape != (2048 + TRS_BAR_ROWS, 2048):
        raise ValueError(f'unexpected raw TEM shape {raw.shape}')
    return raw[:2048]


def _highpass(a: np.ndarray, sigma: float = 6.0) -> np.ndarray:
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(a, 1.0) - gaussian_filter(a, sigma)


def _overlap_ncc(a: np.ndarray, b: np.ndarray, dy: int, dx: int) -> float:
    h, w = a.shape
    ya, yb = max(0, dy), max(0, -dy)
    xa, xb = max(0, dx), max(0, -dx)
    hh, ww = h - abs(dy), w - abs(dx)
    if hh < 32 or ww < 32:
        return float('nan')
    p, q = a[ya:ya + hh, xa:xa + ww], b[yb:yb + hh, xb:xb + ww]
    return float(np.corrcoef(p.ravel(), q.ravel())[0, 1])


def highpass_pair_ncc(a: np.ndarray, b: np.ndarray, shift_512: tuple[int, int], slack: int = 3) -> float:
    """Best high-pass NCC of two 512-px frames near a listed shift (both sign conventions)."""
    best = -1.0
    for sign in (1, -1):
        for dy in range(-slack, slack + 1):
            for dx in range(-slack, slack + 1):
                v = _overlap_ncc(a, b, sign * shift_512[0] + dy, sign * shift_512[1] + dx)
                best = max(best, v) if np.isfinite(v) else best
    return best


def verify_calibration(data_root: Path, *, deep: bool = True) -> dict[str, Any]:
    """Cross-check index, ``.nxs`` and raw TIF scale for all 53 frames, the bar crop, and the overlap groups."""
    rows = load_manifest(data_root)
    with open(data_root / 'index' / 'calibration_audit.csv', newline='') as fh:
        audit = {r['frame_id']: r for r in csv.DictReader(fh)}
    frames: list[dict[str, Any]] = []
    for fid, r in rows.items():
        a, rec = audit[fid], {'frame_id': fid, 'modality': r['modality'], 'pixel_size_nm': r['pixel_size_nm'],
                              'thickness_eligible': r['thickness_eligible'], 'label_status': r['label_status'],
                              'group': r['group']}
        rec['index_matches_audit'] = abs(float(a['nxs_pixel_size_nm']) - r['pixel_size_nm']) < 1e-3
        rec['nxs_section_thickness_nm'] = round(float(a['nxs_section_thickness_nm']), 3)
        if deep:
            rec.update(_deep_check(data_root, fid, r))
        frames.append(rec)
    with open(data_root / 'index' / 'tem_grouping_audit.json') as fh:
        flags = json.load(fh)['high_ncc_overlap_candidates_ge_0.45']
    pairs = []
    if deep:
        from skimage.transform import resize
        small = {}
        for f in flags:
            for k in (f['frame_a'], f['frame_b']):
                if k not in small:
                    small[k] = _highpass(resize(load_gray(data_root, k), (512, 512), anti_aliasing=True))
            ncc = highpass_pair_ncc(small[f['frame_a']], small[f['frame_b']], tuple(f['shift_512_dy_dx']))
            pairs.append({'a': f['frame_a'], 'b': f['frame_b'], 'raw_ncc': f['overlap_ncc'],
                          'highpass_ncc': round(ncc, 3), 'true_overlap': bool(ncc >= 0.3)})
    tem = [f for f in frames if f['modality'] == 'TEM']
    labelled = [f['frame_id'] for f in tem if f['label_status'] == 'reviewed' and f['thickness_eligible']]
    true_pairs = {frozenset((p['a'], p['b'])) for p in pairs if p['true_overlap']}
    ok_frames = all(f['index_matches_audit'] and f.get('nxs_ok', True) and f.get('tif_ok', True) and
                    f.get('pixels_match_raw', True) for f in frames)
    groups_ok = (not deep) or (bool(true_pairs) and all(p <= set(TRUE_OVERLAP_GROUP) for p in true_pairs))
    return {
        'n_frames': len(frames), 'n_tem': len(tem), 'n_sbfsem': len(frames) - len(tem),
        'n_tem_thickness_eligible_pitch': sum(f['thickness_eligible'] for f in tem),
        'cutoff_nm_per_px': THICKNESS_CUTOFF_NM,
        'labelled_thickness_frames': sorted(labelled),
        'labelled_context_only': [f['frame_id'] for f in tem if f['label_status'] == 'reviewed' and not f['thickness_eligible']],
        'quarantined_unknown_tem': sum(f['label_status'] == 'unknown' for f in tem),
        'labelled_frames_in_distinct_groups': len({frame_group(f) for f in labelled}) == len(labelled),
        'overlap_pairs': pairs, 'true_overlap_group': list(TRUE_OVERLAP_GROUP),
        'calibration_ok': bool(ok_frames), 'grouping_ok': bool(groups_ok and set(labelled) == set(ELIGIBLE_LABELLED)),
        'section_thickness': {'nxs_nm': 50.0, 'readme_nm_approx': 70.0, 'resolved': False,
                              'note': 'The .nxs files say 50 nm and the README and .nxs description text say about 70 nm. '
                                      'Not resolved; neither value is used to correct a thickness.'},
        'frames': frames}


def _deep_check(data_root: Path, fid: str, row: dict[str, Any]) -> dict[str, Any]:
    import h5py
    out: dict[str, Any] = {}
    px = row['pixel_size_nm']
    sub = 'TEM_nxs_files' if row['modality'] == 'TEM' else 'SEM_nxs_files'
    with h5py.File(data_root / 'raw' / sub / f'{fid}.nxs', 'r') as f:
        axis = f['entry1/measurement/event1/image1/image_2d/axis_i']
        units = axis.attrs.get('units')
        units = units.decode() if isinstance(units, bytes) else str(units)
        step = float(np.median(np.diff(axis[()]))) * {'nm': 1.0, 'um': 1e3, 'm': 1e9}[units]
        real = f['entry1/measurement/event1/image1/image_2d/real'][()]
    out['nxs_axis_pixel_nm'] = round(step, 5)
    out['nxs_ok'] = abs(step - px) / px < 2e-3
    gray = load_gray(data_root, fid)
    if row['modality'] == 'TEM':
        raw, size_nm = _read_trs_tif(data_root / 'raw' / 'TEM_TIF_files' / f'{fid}.TIF')
        out['tif_vendor_pixel_nm'] = round(size_nm, 5)
        out['tif_ok'] = abs(size_nm - px) / px < 2e-3
        out['raw_shape'] = list(raw.shape)
        out['pixels_match_raw'] = bool(np.array_equal(crop_info_bar(raw), gray.astype(np.uint8)))
    else:
        out['pixels_match_raw'] = bool(np.array_equal(real, gray.astype(np.uint8)))
    return out


def _read_trs_tif(path: Path) -> tuple[np.ndarray, float]:
    """Uncompressed 8-bit TRS TIFF: pixels plus the vendor pixel size (mm). PIL reads the tags without the 72 DPI trap."""
    with Image.open(path) as im:
        size_mm = im.tag_v2.get(TAG_TRS_PIXEL_MM)
        arr = np.asarray(im)
    size_mm = size_mm[0] if isinstance(size_mm, tuple) else size_mm
    return arr, float(size_mm) * 1e6
