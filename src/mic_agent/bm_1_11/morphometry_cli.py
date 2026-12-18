# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""DEC-41e Phase A (E1): standalone end-to-end basement-membrane inference and apparent-width morphometry.

One micrograph (TEM or one SBF-SEM slice) or a folder of slices goes in; a probability map, a binary mask, a
centreline, a per-site table, a Goal 3 morphometry record, a Goal 4 irregularity catalogue and a QC overlay come out.

Original NumPy code (MIT). Importing this module pulls in only the standard library, ``numpy`` and the MIT sibling
modules ``correspondence_audit`` (``CA``), ``bio_morph_dec41d`` (``bio``), ``features_l1`` (``FL``) and ``sbfsem_3d``
(``S3``), which bring ``scipy`` and ``skimage.morphology`` (``scipy.ndimage`` is also used here). ``torch`` /
``transformers`` / ``vfm_lora`` are imported lazily and ONLY inside the ``--checkpoint`` branch; the image readers
(``skimage.io`` / ``PIL`` / ``tifffile``) are imported lazily inside ``read_image_gray``. No ``sklearn`` /
``matplotlib`` / ``timm`` / ``peft`` / ``ultralytics`` / ``bm3d`` / ``sam2`` / ``EM-DINO`` dependency (L-2). Every
measurement reuses the frozen ``CA`` / ``bio`` helpers verbatim; no threshold is tuned here (B-2 / B-3).

Inference modes
---------------
* ``--logits <.npy|.npz|dir>`` (CPU, zero ``torch`` imports): a 2D float array of logits (probabilities with
  ``--probs-input``); an ``.npz`` holding ``logit`` / ``logits`` / ``prob`` or several ``logit_*`` (``prob_*``) members
  whose mean is the prediction and whose per-pixel probability standard deviation is the ensemble uncertainty; a 3D
  ``(Z, H, W)`` array for a slice folder; or a folder of per-slice ``<stem>.npz`` / ``<stem>.npy`` files.
* ``--checkpoint <.pt|dir>``: the pinned offline ``facebook/dinov2-base`` backbone with the MIT LoRA segmenter of
  ``vfm_lora``; the mean float32 logit and the per-pixel probability standard deviation over the checkpoints.

Default logit thresholds (frozen, never tuned here): TEM ``4.32604325`` (DEC-41c, 12-checkpoint ``C2`` ensemble) and
SBF-SEM ``3.127776`` (RD-M3 Part B ``VFM_nnPU_L8``).

Per-site record (``sites.csv`` and the in-memory ``site_records``): two separate attribute groups plus the tags.
``physical_features`` holds the apparent lamina-densa width, the rail width, the flank asymmetry, the curvature, the
normalised contrast, the continuity run, the lamina-rara shoulder contrast and the paired-band proximity.
``biological_tags`` holds the ultrastructure class and the dual-lamina pairing. ``qa_covariates`` holds the site
class, the frame-robust ``z_thick``, the coherency, the ensemble uncertainty, the probability, the pixel size /
tier / frame identifiers, the frame intensity statistics, the tangent orientation and the border distance. QA /
confounder covariates are never mixed into the physical vector.

Site sampling: sites sit every 10 nm of centreline arc and are capped at ``--max-sites`` per image (the frozen
``CA.measure_mask_morphometry`` default, 1500). A longer centreline is subsampled evenly; once the mean spacing
exceeds 50 nm the curvature helper has no valid neighbours and ``morphometry.json`` says so (``sites.curvature_note``).

Archetype model file (``--archetype-model``, written by the E2 atlas): JSON with ``feature_names``, ``mean``,
``scale`` and ``components`` (top level or under ``pca``), optional ``transforms`` (``log`` / ``log1p`` /
``identity`` per feature; the name prefixes ``log_`` / ``log1p_`` mean the same), optional ``site_classes`` and
either ``gmm`` (``weights``, ``means``, ``covariances``, ``covariance_type`` in ``diag`` / ``full`` / ``spherical`` /
``tied``, optional ``space`` in ``pca`` / ``standardized``) or ``centroids``. Projection is pure NumPy.

DEC-41e v1.1 biology add-on (DEC-41e.1; thresholds pre-registered there, none tuned here)
-----------------------------------------------------------------------------------------
* ``dual_lamina_topology``: along both normals of every site the binary mask is walked outwards; a site is
  ``split_paired`` when the ray leaves its own band, crosses at least 30 nm of non-mask and re-enters a second band
  whose centre lies 100-600 nm from the site. Every other site is ``fused_single``. Skeleton pixels with three or
  more neighbours are counted as fusion / bifurcation junctions.
* ``ultrastructure_taxonomy`` (pixel size ``<= 7.35 nm`` only): ``lamina_rara_contrast`` is the bright shoulder next
  to the dark core minus the outer background, in ``level_mad`` units, read from the same 50 nm profile as the width.
  Sites are ``classic_trilaminar``, ``single_compact_dark_band``, ``broad_oblique_grazing_ramp`` or
  ``other_abstained``. The frozen ``regime_breakdown`` is reported unchanged beside it.
* ``triage`` in ``irregularities.json``: imaging / grazing abstentions, sharp-flanked focal discontinuities
  (``G_candidate`` only), unresolved residual discontinuities (``G_unresolved_other``, whose endpoints did not pass
  the sharp dual-flank test) and continuous structural irregularities in four separate buckets (DEC-41e.3). On an
  SBF-SEM slice folder each sharp discontinuity is compared with the slices above and below
  (``sbfsem_3d_discontinuity_crosscheck``); the unresolved gaps get the same comparison in a separate block
  (``unresolved_other_3d_crosscheck``).
* Resolution guard: ``is_measurable_pitch`` (``<= 7.35 nm/px``) and ``measurement_tier``. Above 10 nm/px the
  apparent-width aggregates, ``z_thick`` and the per-site ``tau_densa_nm`` / ``tau_rail_nm`` /
  ``flank_asymmetry_nm`` are abstained (``status = abstained_low_mag_pitch``; ``nan`` in the records, empty cells in
  ``sites.csv``); detection, continuity and the coarse dual-lamina topology stay populated.

Claim ceiling (DEC-39, unconditional): apparent 2D width (apparent in-plane width per SBF-SEM slice); never physical
thickness accuracy without independent width ground truth. Hotspots are candidates for visual review, not findings.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import struct
import zlib
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import ndimage as ndi

from . import bio_morph_dec41d as bio
from . import correspondence_audit as CA
from . import features_l1 as FL
from . import sbfsem_3d as S3

# ================================================================================================ constants ==
SCHEMA = 'dec41e_e1_morphometry_v1'
MODALITIES = ('tem', 'sbfsem')
FROZEN_LOGIT_THRESHOLDS = {'tem': 4.32604325, 'sbfsem': 3.127776}
THRESHOLD_SOURCES = {'tem': 'DEC-41c frozen C2 12-checkpoint ensemble logit cutoff',
                     'sbfsem': 'RD-M3 Part B frozen VFM_nnPU_L8 logit cutoff'}
LOW_MAG_OOD_PX_NM = 7.35
IMAGE_SUFFIXES = ('.png', '.tif', '.tiff', '.nxs')
NXS_IMAGE_DATASET = 'entry1/measurement/event1/image1/image_2d/real'
NXS_ANNOTATION_SUFFIXES = ('_basallamina', '_basalamina')
ATTRIBUTION = 'Os80_IIb (CC-BY-4.0, Charite & HU Berlin)'
CLAIM_NOTES = ('apparent 2D width only (apparent in-plane width per SBF-SEM slice); never physical thickness truth',
               'hotspots are ranked candidates for visual review; grazing / low-contrast sites are abstentions, never '
               'biological breaks')
Z_THICK_LOW = bio.DEFAULT_Z_THICK_LOW                 # -1.5
Z_THICK_HIGH = bio.DEFAULT_Z_THICK_HIGH               # +2.0
Z_THICK_REFERENCE_CLASSES = bio.UNFILTERED_SITE_CLASSES
MAX_HOTSPOTS = 50
MAX_CURVATURE_HOTSPOTS = 20
MAX_OVERLAY_MARKERS = 12                              # per category, top-ranked first
DEFAULT_MAX_SITES = 1500                              # frozen default of CA.measure_mask_morphometry
CURVATURE_MAX_EDGE_NM = 50.0                          # frozen default of bio.compute_branch_curvature_rad_per_um
INFERENCE_BATCH = {'tem': 4, 'sbfsem': 8}             # RD-M2b / RD-M3 inference batch sizes
PHYSICAL_FEATURES = ('tau_densa_nm', 'tau_rail_nm', 'flank_asymmetry_nm', 'curvature_rad_per_um',
                     'normalized_contrast', 'continuity_run_nm', 'lamina_rara_contrast', 'paired_band_proximity')
BIO_COLUMNS = ('ultrastructure_class', 'is_paired_interstitial', 'inter_lamina_sep_nm')
QA_COVARIATES = ('site_class', 'z_thick', 'coherency', 'ensemble_std', 'prob_mean', 'pixel_size_nm', 'tier',
                 'frame_id', 'frame_median', 'frame_mad', 'tangent_angle_0_180_deg', 'border_distance_nm')
SITE_ID_COLUMNS = ('site_index', 'r_px', 'c_px', 'x_nm', 'y_nm', 'branch_id')
ARCHETYPE_COLUMNS = ('archetype_cluster', 'archetype_posterior')
# DEC-41e v1.1 biology add-on (pre-registered in DEC-41e.1; never tuned here)
SCHEMA_ADDENDUM = 'dec41e_v1_1_biology'
MEASURABLE_PITCH_PX_NM = LOW_MAG_OOD_PX_NM            # <= 7.35 nm/px: widths + ultrastructure + topology
LOW_MAG_ABSTAIN_PX_NM = 10.0                          # > 10 nm/px: detection + continuity + coarse topology only
LOW_MAG_STATUS = 'abstained_low_mag_pitch'
MEASUREMENT_TIERS = ('full_thickness_ultrastructure_topology', 'borderline_7_to_10nm',
                     'detection_macro_continuity_only')
PAIR_WINDOW_NM = (100.0, 600.0)                       # centre-to-centre separation of a paired second band
MIN_INTERSTITIAL_GAP_NM = 30.0                        # non-mask run between the two bands
PAIR_RAY_MAX_NM = 800.0                               # ray length: the far band may be centred at 600 nm
PAIR_PROXIMITY_SCALE_NM = 200.0                       # paired_band_proximity = 1 / (1 + sep / 200)
RARA_SHOULDER_WINDOW_NM = (5.0, 65.0)                 # beyond the half width of the dark core
RARA_OUTER_WINDOW_NM = (80.0, 160.0)
RARA_DEFAULT_HALF_CORE_NM = 25.0                      # when the site has no finite positive tau_densa
RARA_TRILAMINAR_MIN_MAD = 0.50
BROAD_RAMP_MAX_NM = 75.0
ULTRA_ACTIVE_CLASSES = ('classic_trilaminar', 'single_compact_dark_band', 'broad_oblique_grazing_ramp')
ULTRA_OTHER = 'other_abstained'
ULTRA_LOW_MAG = 'abstained_low_mag'
ULTRA_CLASSES = (*ULTRA_ACTIVE_CLASSES, ULTRA_OTHER)
ULTRA_BM_SITE_CLASSES = ('M_dual', 'M_single', 'M_grazing')
TRIAGE_BUCKETS = ('imaging_grazing_abstentions', 'sharp_flanked_focal_discontinuities',
                  'unresolved_other_discontinuities', 'continuous_structural_irregularities')
# DEC-41e.3 (MF-1): only G_candidate passed the sharp dual-flank test of CA.classify_gap_6class; G_unresolved_other is
# the residual class and is never counted, listed or drawn as a sharp-flanked discontinuity.
SHARP_GAP_CLASSES = ('G_candidate',)
UNRESOLVED_GAP_CLASSES = ('G_unresolved_other',)
EVIDENCE_SHARP_CRITERIA = ('G_candidate only (verified sharp dual flanks, abrupt longitudinal termination, non-BM '
                           'tissue fill)')
UNRESOLVED_CRITERIA = ('G_unresolved_other only (residual non-grazing, non-fade gaps without verified sharp dual '
                       'flanks / abrupt termination)')
UNRESOLVED_NOTE = ('excluded from sharp_flanked_focal_discontinuities; listed separately for visual inspection under '
                   'frozen w_sharp')
UNRESOLVED_CROSSCHECK_NOTE = ('G_unresolved_other residual gaps (endpoints do NOT satisfy verified sharp-flank '
                              'G_candidate criteria under frozen w_sharp); listed separately for visual review, '
                              'never called sharp-flanked discontinuities or confirmed pores')
LOW_MAG_ABSTAINED_SITE_FEATURES = ('tau_densa_nm', 'tau_rail_nm', 'flank_asymmetry_nm')   # nan above 10 nm/px (MF-2)
CROSSCHECK_CLASSES = ('3d_bounded_opening', 'multi_slice_gap', 'single_slice_or_edge')
CROSSCHECK_GAP_MATCH_NM = 50.0                        # lateral (x, y) match of a gap in the slice above / below
CROSSCHECK_MASK_RADIUS_NM = 25.0                      # mask present within this radius on both neighbours
PNG_SIGNATURE = b'\x89PNG\r\n\x1a\n'
PNG_MAX_BYTES = 4 * (1 << 20) - 4096                  # below the 4 MiB per-image limit of the public audit
PNG_MAX_SIDE = 2048
OVERLAY_COLOURS = {'contour': (40, 220, 90), 'centreline': (170, 255, 190), 'irregularity': (255, 225, 30),
                   'discontinuity': (255, 45, 45)}
OVERLAY_LEGEND = {'green': 'predicted mask contour (bright green: centreline)',
                  'yellow': 'apparent-width / curvature hotspots at M_dual sites (curvature may include M_grazing)',
                  'red': 'verified sharp-flanked candidate discontinuities (G_candidate only)',
                  'not_drawn': 'abstained grazing / low-contrast sites and gaps; unresolved residual gaps '
                               '(G_unresolved_other)'}
_PROB_STOPS = ((0.0, (6, 8, 26)), (0.25, (62, 22, 112)), (0.5, (172, 42, 100)), (0.75, (242, 124, 40)),
               (1.0, (252, 250, 182)))


# ================================================================================================ small helpers ==
def _f(v: Any) -> float | None:
    """Finite float or ``None``."""
    return bio._f(v)


def _nan(v: Any) -> float:
    x = _f(v)
    return math.nan if x is None else x


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Overflow-safe logistic function (float32)."""
    x = np.asarray(z, np.float32)
    out = np.empty(x.shape, np.float32)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    e = np.exp(x[~pos])
    out[~pos] = e / (1.0 + e)
    return out


def logit_of(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    q = np.clip(np.asarray(p, np.float64), eps, 1.0 - eps)
    return np.log(q / (1.0 - q)).astype(np.float32)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def default_threshold(modality: str) -> float:
    if modality not in FROZEN_LOGIT_THRESHOLDS:
        raise ValueError(f'modality must be one of {MODALITIES}, got {modality!r}')
    return FROZEN_LOGIT_THRESHOLDS[modality]


def _dist_stats(vals: Any) -> dict[str, Any]:
    v = np.asarray(vals, np.float64).ravel()
    v = v[np.isfinite(v)]
    if not v.size:
        return {'n': 0, 'mean': None, 'median': None, 'q25': None, 'q75': None, 'iqr': None}
    q25, med, q75 = (float(t) for t in np.percentile(v, (25, 50, 75)))
    return {'n': int(v.size), 'mean': float(v.mean()), 'median': med, 'q25': q25, 'q75': q75, 'iqr': q75 - q25}


def measurement_tier(px_nm: float) -> str:
    """Resolution tier of DEC-41e v1.1: full (``<= 7.35``), borderline (``<= 10``) or detection only (nm/px)."""
    px = float(px_nm)
    if px <= MEASURABLE_PITCH_PX_NM:
        return MEASUREMENT_TIERS[0]
    return MEASUREMENT_TIERS[1] if px <= LOW_MAG_ABSTAIN_PX_NM else MEASUREMENT_TIERS[2]


def width_status(px_nm: float) -> str:
    """``measured``, ``borderline_7_to_10nm`` or ``abstained_low_mag_pitch`` for the apparent-width aggregates."""
    tier = measurement_tier(px_nm)
    return {MEASUREMENT_TIERS[0]: 'measured', MEASUREMENT_TIERS[1]: MEASUREMENT_TIERS[1]}.get(tier, LOW_MAG_STATUS)


# ================================================================================================ PNG (stdlib) ==
def _png_chunk(kind: bytes, body: bytes) -> bytes:
    return struct.pack('>I', len(body)) + kind + body + struct.pack('>I', zlib.crc32(kind + body) & 0xFFFFFFFF)


def png_bytes_rgb(rgb: np.ndarray, level: int = 6) -> bytes:
    """8-bit RGB PNG holding exactly ``IHDR``, one ``IDAT`` and ``IEND`` (no text / EXIF / ICC / DPI chunk), encoded
    with ``zlib`` + ``struct`` only (Sub row filter)."""
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f'expected HxWx3 RGB, got {arr.shape}')
    arr = np.ascontiguousarray(arr.astype(np.uint8))
    h, w = arr.shape[:2]
    raw = arr.reshape(h, w * 3)
    rows = np.empty((h, 1 + w * 3), np.uint8)
    rows[:, 0] = 1                                                       # filter type 1 (Sub), bytes-per-pixel 3
    rows[:, 1:4] = raw[:, :3]
    rows[:, 4:] = raw[:, 3:] - raw[:, :-3]                               # uint8 arithmetic wraps modulo 256
    ihdr = struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)
    return (PNG_SIGNATURE + _png_chunk(b'IHDR', ihdr) + _png_chunk(b'IDAT', zlib.compress(rows.tobytes(), level))
            + _png_chunk(b'IEND', b''))


def write_png_rgb(path: Path, rgb: np.ndarray) -> dict[str, Any]:
    """Write ``png_bytes_rgb`` and verify the chunk set ``{IHDR, IDAT, IEND}`` on the written bytes."""
    data = png_bytes_rgb(rgb)
    chunks = S3.png_chunk_types(data)
    if set(chunks) != {b'IHDR', b'IDAT', b'IEND'}:
        raise RuntimeError(f'unexpected PNG chunks {sorted(set(chunks))}')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data), 'height': int(np.shape(rgb)[0]),
            'width': int(np.shape(rgb)[1]), 'chunks': [c.decode('ascii') for c in chunks], 'metadata_stripped': True}


def read_png_stdlib(path: Path) -> np.ndarray | None:
    """Decode a non-interlaced 8 / 16-bit grey, grey+alpha, RGB or RGBA PNG with ``zlib`` + NumPy only.

    Returns ``None`` (the caller then falls back to an imaging library) for palette / interlaced / low-bit-depth files
    and for files that use the Average or Paeth row filters, which need a sequential decoder."""
    data = Path(path).read_bytes()
    if data[:8] != PNG_SIGNATURE:
        raise ValueError(f'{Path(path).name}: not a PNG')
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
        raise ValueError(f'{Path(path).name}: PNG without IHDR / IDAT')
    w, h, depth, colour, _comp, _filt, interlace = head
    channels = {0: 1, 2: 3, 4: 2, 6: 4}.get(colour)
    if channels is None or interlace or depth not in (8, 16):
        return None
    bpp = channels * depth // 8
    stride = w * bpp
    raw = zlib.decompress(b''.join(idat))
    if len(raw) != h * (stride + 1):
        raise ValueError(f'{Path(path).name}: PNG pixel data does not match the header')
    rows = np.frombuffer(raw, np.uint8).reshape(h, stride + 1)
    ftype = rows[:, 0]
    if np.any(ftype > 2):
        return None
    out = rows[:, 1:].copy()
    sub = np.flatnonzero(ftype == 1)
    if sub.size:
        out[sub] = np.cumsum(out[sub].reshape(sub.size, w, bpp), axis=1, dtype=np.uint8).reshape(sub.size, stride)
    for i in np.flatnonzero(ftype == 2):
        if i:
            out[i] += out[i - 1]
    px = out.view('>u2') if depth == 16 else out
    arr = px.reshape(h, w, channels)
    return arr[..., 0] if channels == 1 else arr


# ================================================================================================ image input ==
def to_luminance(arr: np.ndarray) -> np.ndarray:
    """2D float32 grey image; 3 / 4-channel inputs become Rec. 601 luminance (alpha dropped), and an RGB image whose
    three channels are equal returns that channel unchanged."""
    a = np.asarray(arr)
    if a.ndim == 3 and a.shape[2] == 2:
        a = a[..., 0]
    if a.ndim == 3 and a.shape[2] in (3, 4):
        rgb = a[..., :3]
        if np.array_equal(rgb[..., 0], rgb[..., 1]) and np.array_equal(rgb[..., 0], rgb[..., 2]):
            a = rgb[..., 0]
        else:
            a = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    if a.ndim != 2:
        raise ValueError(f'expected a 2D grey or an RGB image, got shape {np.shape(arr)}')
    out = np.ascontiguousarray(a, dtype=np.float32)
    if not np.all(np.isfinite(out)):
        raise ValueError('image holds non-finite values')
    return out


def _imread_any(path: Path) -> np.ndarray:
    """Lazy imaging-library read: ``skimage.io`` first, then ``PIL`` and ``tifffile``."""
    errors = []
    try:
        from skimage import io as skio
        return np.asarray(skio.imread(str(path)))
    except Exception as exc:                                             # noqa: BLE001 - try the next reader
        errors.append(f'skimage.io: {exc}')
    try:
        from PIL import Image
        with Image.open(path) as im:
            return np.asarray(im)
    except Exception as exc:                                             # noqa: BLE001
        errors.append(f'PIL: {exc}')
    try:
        import tifffile
        return np.asarray(tifffile.imread(str(path)))
    except Exception as exc:                                             # noqa: BLE001
        errors.append(f'tifffile: {exc}')
    raise RuntimeError(f'cannot read image {path.name}: ' + '; '.join(errors))


def _is_nxs_annotation(path: Path) -> bool:
    """True for NOMAD ``*_Basallamina.nxs`` / ``*_Basalamina.nxs`` manual annotation masks."""
    p = Path(path)
    return p.suffix.lower() == '.nxs' and any(p.stem.lower().endswith(s) for s in NXS_ANNOTATION_SUFFIXES)


def _read_nxs_gray(path: Path) -> np.ndarray:
    """Read a 2D micrograph from a NOMAD NeXus HDF5 ``.nxs`` file (lazy ``h5py`` import)."""
    path = Path(path)
    if _is_nxs_annotation(path):
        raise ValueError(f'{path.name}: looks like a NOMAD annotation mask (*_Basal[l]amina.nxs), not a micrograph')
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError(f'reading .nxs files ({path.name}) requires h5py; install it with `pip install h5py` '
                           'or convert to .tif / .png') from exc
    try:
        with h5py.File(path, 'r') as f:
            if NXS_IMAGE_DATASET not in f:
                found: list[str] = []

                def _collect(name: str, obj: Any) -> None:
                    if isinstance(obj, h5py.Dataset) and len(found) < 8:
                        found.append(name)

                f.visititems(_collect)
                raise KeyError(f'{path.name}: missing dataset {NXS_IMAGE_DATASET!r} (found: {found})')
            arr = np.asarray(f[NXS_IMAGE_DATASET])
    except (KeyError, ValueError):
        raise
    except OSError as exc:
        raise RuntimeError(f'cannot read NeXus/HDF5 file {path.name}: {exc}') from exc
    if arr.size == 0:
        raise ValueError(f'{path.name}: dataset {NXS_IMAGE_DATASET!r} is empty')
    if arr.dtype.kind not in ('u', 'i', 'f'):
        raise ValueError(f'{path.name}: unsupported NeXus dataset dtype {arr.dtype}')
    while arr.ndim > 2 and 1 in arr.shape:
        arr = np.squeeze(arr, axis=arr.shape.index(1))
    if arr.ndim != 2:
        raise ValueError(f'{path.name}: expected a 2D micrograph at {NXS_IMAGE_DATASET!r}, got shape {arr.shape}')
    return to_luminance(arr)


def _read_tiff_frames(path: Path) -> tuple[list[np.ndarray], bool]:
    """Read a 2D TIFF or a 3D multi-page ``(Z, H, W)`` grayscale TIFF stack using ``tifffile`` metadata first."""
    path = Path(path)
    try:
        import tifffile
        with tifffile.TiffFile(str(path)) as tf:
            series = tf.series[0] if tf.series else None
            axes = (series.axes or '').upper() if series is not None else ''
            n_pages = len(tf.pages)
            arr = np.asarray(series.asarray() if series is not None else tf.asarray())
    except Exception as tiff_exc:                                        # noqa: BLE001 - single-frame fallback
        try:
            return [to_luminance(_imread_any(path))], False
        except Exception as exc:                                         # noqa: BLE001
            raise RuntimeError(f'cannot read TIFF {path.name}: tifffile: {tiff_exc}; fallback: {exc}') from exc
    if arr.ndim == 2:
        return [to_luminance(arr)], False
    if arr.ndim == 3:
        if 'S' in axes:
            s_idx = axes.index('S')
            if s_idx != 2:
                arr = np.moveaxis(arr, s_idx, 2)
            return [to_luminance(arr)], False
        if any(ax in axes for ax in ('Z', 'I', 'Q', 'T', 'C')) or n_pages > 1:
            if arr.shape[0] == 1 and n_pages == 1:
                return [to_luminance(arr[0])], False
            return [to_luminance(arr[z]) for z in range(arr.shape[0])], True
        if arr.shape[2] in (2, 3, 4):
            return [to_luminance(arr)], False
        return [to_luminance(arr[z]) for z in range(arr.shape[0])], True
    raise ValueError(f'{path.name}: unsupported {arr.ndim}D TIFF layout {arr.shape} (axes={axes!r}); '
                     'pass a 2D grey/RGB image or a 3D (Z, H, W) greyscale stack')


def read_image_gray(path: Path) -> np.ndarray:
    """One ``.png`` / ``.tif`` / ``.tiff`` / ``.nxs`` (or ``.npy``) image as 2D float32 luminance on its native grid."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == '.nxs':
        return _read_nxs_gray(path)
    if suffix == '.npy':
        return to_luminance(np.load(path, allow_pickle=False))
    arr = read_png_stdlib(path) if suffix == '.png' else None
    if arr is None:
        arr = _imread_any(path)
    return to_luminance(arr)


def read_image_frames(path: Path) -> tuple[list[np.ndarray], bool]:
    """Load one file as ``([frame_0, ...], is_volume)``; supports 2D images and 3D ``(Z, H, W)`` TIFF/NPY stacks."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == '.nxs':
        return [_read_nxs_gray(path)], False
    if suffix == '.png':
        return [read_image_gray(path)], False
    if suffix in ('.tif', '.tiff'):
        return _read_tiff_frames(path)
    if suffix == '.npy':
        arr = np.load(path, allow_pickle=False)
        if arr.ndim == 2 or (arr.ndim == 3 and arr.shape[2] in (2, 3, 4)):
            return [to_luminance(arr)], False
        if arr.ndim == 3:
            if arr.shape[0] == 1:
                return [to_luminance(arr[0])], False
            return [to_luminance(arr[z]) for z in range(arr.shape[0])], True
        raise ValueError(f'{path.name}: expected 2D image or 3D (Z, H, W) stack, got shape {arr.shape}')
    return [read_image_gray(path)], False


def list_slice_images(folder: Path) -> list[Path]:
    """Lexicographically sorted ``*.tif`` / ``*.tiff`` / ``*.png`` / ``*.nxs`` micrographs of a slice folder
    (NOMAD ``*_Basallamina.nxs`` / ``*_Basalamina.nxs`` annotation masks are excluded)."""
    candidates = [p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
    files = sorted((p for p in candidates if not _is_nxs_annotation(p)), key=lambda p: p.name)
    if not files:
        if candidates:
            raise FileNotFoundError(f'no raw micrograph in {Path(folder).name} '
                                    '(NOMAD *_Basal[l]amina.nxs annotation masks are skipped)')
        raise FileNotFoundError(f'no {" / ".join(IMAGE_SUFFIXES)} image in {Path(folder).name}')
    stems = [p.stem for p in files]
    if len(set(stems)) != len(stems):
        raise ValueError('slice folder holds two images with the same stem')
    return files


# ================================================================================================ predictions ==
def ensemble_from_members(members: Sequence[np.ndarray], *, probs_input: bool = False,
                          keys: Sequence[str] | None = None) -> dict[str, Any]:
    """Mean prediction and per-pixel probability standard deviation of one or more 2D member maps.

    Logit members: ``logit = mean(logit_k)``, ``prob = sigmoid(logit)``, ``ensemble_std = std(sigmoid(logit_k))``.
    Probability members: ``prob = mean(prob_k)``, ``logit = logit(prob)``, ``ensemble_std = std(prob_k)``.
    ``ensemble_std`` is ``None`` for a single member."""
    arrs = [np.asarray(m, np.float32) for m in members]
    if not arrs:
        raise ValueError('no prediction member')
    shape = arrs[0].shape
    if len(shape) != 2 or any(a.shape != shape for a in arrs):
        raise ValueError(f'prediction members must share one 2D shape, got {[a.shape for a in arrs]}')
    if not all(np.all(np.isfinite(a)) for a in arrs):
        raise ValueError('prediction holds non-finite values')
    n = len(arrs)
    if probs_input:
        if any(a.min() < 0.0 or a.max() > 1.0 for a in arrs):
            raise ValueError('--probs-input values must lie in [0, 1]')
        prob = np.mean(arrs, axis=0, dtype=np.float64).astype(np.float32) if n > 1 else arrs[0]
        logit = logit_of(prob)
        std = np.std(arrs, axis=0, dtype=np.float64).astype(np.float32) if n > 1 else None
    else:
        logit = np.mean(arrs, axis=0, dtype=np.float64).astype(np.float32) if n > 1 else arrs[0]
        prob = sigmoid(logit)
        std = np.std([sigmoid(a) for a in arrs], axis=0, dtype=np.float64).astype(np.float32) if n > 1 else None
    return {'logit': logit, 'prob': prob, 'ensemble_std': std, 'n_models': n,
            'members': list(keys) if keys is not None else [f'member_{i}' for i in range(n)],
            'input_kind': 'prob' if probs_input else 'logit'}


def _npz_members(z: Mapping[str, np.ndarray], probs_input: bool) -> tuple[list[str], bool]:
    """Member keys of one ``.npz`` and whether they hold probabilities."""
    names = list(z.keys())
    for single in (('prob',) if probs_input else ('logit', 'logits', 'prob')):
        if single in names:
            return [single], single == 'prob'
    for prefix in (('prob_',) if probs_input else ('logit_', 'prob_')):
        multi = sorted(k for k in names if k.startswith(prefix))
        if multi:
            return multi, prefix == 'prob_'
    if probs_input and names:
        for single in ('logit', 'logits'):
            if single in names:
                return [single], True
        multi = sorted(k for k in names if k.startswith('logit_'))
        if multi:
            return multi, True
    raise KeyError(f'npz holds none of logit / logits / prob / logit_* / prob_* (keys: {names[:8]})')


def load_prediction(path: Path, *, probs_input: bool = False, index: int | None = None) -> dict[str, Any]:
    """Load one precomputed prediction (``.npy`` or ``.npz``); ``index`` selects a slice of ``(Z, H, W)`` members."""
    path = Path(path)
    suffix = path.suffix.lower()

    def pick(a: np.ndarray) -> np.ndarray:
        if a.ndim == 3:
            if index is None:
                raise ValueError(f'{path.name}: 3D (Z, H, W) prediction needs a slice folder as --image')
            if not 0 <= index < a.shape[0]:
                raise IndexError(f'{path.name}: slice {index} outside the {a.shape[0]} prediction slices')
            a = a[index]
        if a.ndim != 2:
            raise ValueError(f'{path.name}: expected a 2D prediction, got shape {a.shape}')
        return np.asarray(a, np.float32)

    if suffix == '.npy':
        return ensemble_from_members([pick(np.load(path, mmap_mode='r', allow_pickle=False))],
                                     probs_input=probs_input, keys=[path.stem])
    if suffix == '.npz':
        with np.load(path, allow_pickle=False) as z:
            keys, is_prob = _npz_members(z, probs_input)
            return ensemble_from_members([pick(z[k]) for k in keys], probs_input=is_prob, keys=keys)
    raise ValueError(f'--logits must be a .npy or .npz file (or a folder of them), got {path.name}')


def prediction_stack_len(path: Path, *, probs_input: bool = False) -> int | None:
    """Number of slices of a ``(Z, H, W)`` ``.npy`` / ``.npz`` prediction, ``None`` for a 2D one."""
    path = Path(path)
    if path.suffix.lower() == '.npy':
        a = np.load(path, mmap_mode='r', allow_pickle=False)
        return int(a.shape[0]) if a.ndim == 3 else None
    with np.load(path, allow_pickle=False) as z:
        keys, _ = _npz_members(z, probs_input)
        shapes = [z[k].shape for k in keys]
        if len(set(shapes)) != 1:
            raise ValueError(f'{path.name}: ensemble members disagree in shape ({shapes[:4]})')
        return int(shapes[0][0]) if len(shapes[0]) == 3 else None


def _slice_prediction_path(folder: Path, stem: str) -> Path:
    for suffix in ('.npz', '.npy'):
        p = Path(folder) / f'{stem}{suffix}'
        if p.is_file():
            return p
    raise FileNotFoundError(f'no {stem}.npz / {stem}.npy in the --logits folder')


# ================================================================================================ checkpoints ==
def list_checkpoints(checkpoint: Path) -> list[Path]:
    """``[file]`` for one ``.pt`` checkpoint, or the sorted ``*.pt`` files of a folder."""
    p = Path(checkpoint)
    if p.is_dir():
        cks = sorted(p.glob('*.pt'), key=lambda q: q.name)
        if not cks:
            raise FileNotFoundError(f'no *.pt checkpoint in {p.name}')
        return cks
    if not p.is_file():
        raise FileNotFoundError(f'checkpoint {p.name} does not exist')
    return [p]


def normalize_for_vfm(img: np.ndarray, modality: str) -> np.ndarray:
    """``(1, H, W)`` model input: the frame-MAD z-score used in training (TEM: ``features_l1.mad_normalize``, clip 8,
    as in ``bm_1_11_m4_morph``; SBF-SEM: ``sbfsem_3d.normalize``, clip 6, as in ``bm_1_11_m3_sbfsem``)."""
    if modality == 'sbfsem':
        return S3.normalize(img, S3.mad_stats(img))[None]
    return FL.mad_normalize(img, stats=FL.mad_stats(img))[None]


class CheckpointEnsemble:
    """Offline DINOv2-base + MIT LoRA segmenter ensemble. ``torch`` and ``vfm_lora`` are imported here, lazily.

    One segmenter is built on the pinned backbone; each checkpoint (LoRA + stem + decoder + BN buffers) is loaded into
    it in turn, which is equivalent to a fresh model per checkpoint because the backbone weights are frozen."""

    def __init__(self, checkpoint: Path, modality: str = 'tem', device: str = 'auto') -> None:
        try:
            import torch
            from mic_agent.bm_1_11 import vfm_lora as VL
        except ImportError as exc:
            raise RuntimeError('--checkpoint needs PyTorch and transformers; install them or pass precomputed '
                               '--logits for the CPU path') from exc
        self.torch, self.VL = torch, VL
        self.modality = modality
        self.paths = list_checkpoints(checkpoint)
        self.device = ('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device
        try:
            pristine = VL.load_dinov2_base()
        except Exception as exc:                                         # noqa: BLE001 - any cache / config failure
            raise RuntimeError(f'offline {VL.VFM_BASE_ID} weights (revision {VL.VFM_BASE_REVISION}) are unavailable '
                               f'in artifacts/weights/external/dinov2-base/ or the local Hugging Face cache; '
                               f'run `python scripts/fetch_artifacts.py --tier eval` first ({exc})') from exc
        self.backbone_source = getattr(pristine, '_mic_backbone_source', 'hf_cache')
        self.model = VL.Dinov2LoRASegmenter(stem_in_channels=1, backbone=pristine)
        self.states = [self._load_state(p) for p in self.paths]
        self.model.eval()
        self.model.to(self.device)

    @staticmethod
    def _remap_lora_keys(state: dict[str, Any], own: Mapping[str, Any]) -> dict[str, Any]:
        """Bridge transformers 4.x (``attention.attention.{query,key,value}``) and 5.x (``attention.{q,k,v}_proj``)."""
        pairs = (('.attention.q_proj.', '.attention.attention.query.'),
                 ('.attention.k_proj.', '.attention.attention.key.'),
                 ('.attention.v_proj.', '.attention.attention.value.'))
        remapped: dict[str, Any] = {}
        for k, v in state.items():
            nk = k
            if k not in own:
                for a, b in pairs:
                    if a in k and k.replace(a, b) in own:
                        nk = k.replace(a, b)
                        break
                    if b in k and k.replace(b, a) in own:
                        nk = k.replace(b, a)
                        break
            remapped[nk] = v
        return remapped

    def _load_state(self, path: Path) -> dict[str, Any]:
        ck = self.torch.load(path, map_location='cpu', weights_only=True)
        state = ck.get('state_dict') if isinstance(ck, dict) and 'state_dict' in ck else ck
        if not isinstance(state, dict) or not state:
            raise RuntimeError(f'{path.name}: checkpoint holds no state_dict')
        own = self.model.state_dict()
        state = self._remap_lora_keys(state, own)
        unexpected = sorted(k for k in state if k not in own)
        missing = sorted(k for k in own if k not in state and (not k.startswith('backbone.') or '.lora_' in k))
        bad_shape = sorted(k for k in state if k in own and tuple(state[k].shape) != tuple(own[k].shape))
        if unexpected or missing or bad_shape:
            raise RuntimeError(f'{path.name}: checkpoint keys do not match the DINOv2-LoRA segmenter (unexpected '
                               f'{unexpected[:3]}, missing {missing[:3]}, shape mismatch {bad_shape[:3]})')
        return state

    def predict(self, img: np.ndarray, px_nm: float) -> dict[str, Any]:
        """Mean float32 logit and per-pixel probability standard deviation over the checkpoints (native grid)."""
        x = normalize_for_vfm(img, self.modality)
        acc = np.zeros(img.shape, np.float64)
        p_sum = np.zeros(img.shape, np.float64)
        p_sq = np.zeros(img.shape, np.float64)
        for state in self.states:
            self.model.load_state_dict(state, strict=False)
            self.model.eval()
            z = self.VL.predict_logits_sliding_window_native(self.model, x, float(px_nm), self.device,
                                                             batch=INFERENCE_BATCH[self.modality])
            p = sigmoid(z).astype(np.float64)
            acc += z
            p_sum += p
            p_sq += p * p
        n = len(self.states)
        logit = (acc / n).astype(np.float32)
        std = None
        if n > 1:
            std = np.sqrt(np.maximum(p_sq / n - (p_sum / n) ** 2, 0.0)).astype(np.float32)
        return {'logit': logit, 'prob': sigmoid(logit), 'ensemble_std': std, 'n_models': n,
                'members': [p.name for p in self.paths], 'input_kind': 'logit'}

    def provenance(self) -> dict[str, Any]:
        return {'mode': 'checkpoint', 'device': str(self.device), 'n_checkpoints': len(self.paths),
                'checkpoints': [{'name': p.name, 'sha256': sha256_file(p)} for p in self.paths],
                'backbone': {'model_id': self.VL.VFM_BASE_ID, 'revision': self.VL.VFM_BASE_REVISION,
                             'licence': self.VL.VFM_BASE_LICENCE, 'local_files_only': True,
                             'source': self.backbone_source},
                'target_px_nm': self.VL.TARGET_PX_NM, 'batch': INFERENCE_BATCH[self.modality],
                'ensemble': 'mean float32 logit over the checkpoints (Hann sliding window, native grid)'}


# ================================================================================================ per-site ==
def tangent_angle_0_180_deg(normal: Sequence[float]) -> float:
    """Local BM tangent orientation in ``[0, 180)`` degrees from the site normal ``[nr, nc]``: the tangent is
    ``(t_r, t_c) = (-nc, nr)`` and the angle is measured from the +column axis towards the +row axis."""
    nr, nc = float(normal[0]), float(normal[1])
    ang = math.degrees(math.atan2(-nc, nr)) % 180.0
    return 0.0 if ang >= 180.0 else ang


def flank_asymmetry_nm(site: Mapping[str, Any]) -> float:
    """``|w_L - w_R|`` from ``half_width_lower_bound_nm``; falls back to ``|ramp_L - ramp_R|`` from ``edge_ramps_nm``
    when a half width is missing; ``nan`` when neither pair is finite."""
    for key in ('half_width_lower_bound_nm', 'edge_ramps_nm'):
        pair = site.get(key) or ()
        if len(pair) == 2:
            a, b = _f(pair[0]), _f(pair[1])
            if a is not None and b is not None:
                return abs(a - b)
    return math.nan


def _masked_median(values: np.ndarray, sel: np.ndarray) -> np.ndarray:
    """Row-wise median of ``values`` over the boolean ``sel`` (``nan`` for an empty or non-finite row)."""
    cnt = sel.sum(1)
    cnt = np.where((sel & ~np.isfinite(values)).any(1), 0, cnt)
    v = np.sort(np.where(sel & np.isfinite(values), values, np.inf), axis=1)
    lo = np.clip((cnt - 1) // 2, 0, v.shape[1] - 1)[:, None]
    hi = np.clip(cnt // 2, 0, v.shape[1] - 1)[:, None]
    med = 0.5 * (np.take_along_axis(v, lo, 1) + np.take_along_axis(v, hi, 1))[:, 0]
    return np.where((cnt > 0) & np.isfinite(med), med, np.nan)


def lamina_rara_contrast(profiles: Any, basin_nm: Any, tau_densa_nm: Any, level_mad: float,
                         step_nm: float = CA.PROFILE_STEP_NM) -> np.ndarray:
    """Bright-shoulder prominence next to the dark core, in ``level_mad`` units, for ``(N, n)`` normal profiles.

    With ``d`` the distance from the basin on one side and ``half_d = tau_densa / 2`` (25 nm when the site has no
    finite positive width): ``peak = max(p)`` over ``half_d + [5, 65] nm``, ``bg = median(p)`` over
    ``half_d + [80, 160] nm`` and ``prominence = (peak - bg) / level_mad``. The result is the larger of the two
    sides; ``nan`` when no side has both windows inside a finite profile. The dark core is the intensity minimum, so
    a positive value is a bright lamina-rara-like shoulder above the outer background."""
    p = np.atleast_2d(np.asarray(profiles, np.float64))
    n_sites, n = p.shape
    lvl = float(level_mad)
    if not math.isfinite(lvl) or lvl <= 0:
        raise ValueError('level_mad must be finite and > 0')
    basin = np.broadcast_to(np.asarray(basin_nm, np.float64).ravel(), (n_sites,))
    basin = np.where(np.isfinite(basin), basin, 0.0)
    tau = np.broadcast_to(np.asarray(tau_densa_nm, np.float64).ravel(), (n_sites,))
    half = np.where(np.isfinite(tau) & (tau > 0), 0.5 * tau, RARA_DEFAULT_HALF_CORE_NM)[:, None]
    x = (np.arange(n) - (n - 1) / 2.0) * float(step_nm)
    best = np.full(n_sites, np.nan)
    for side in (-1.0, 1.0):
        d = (x[None, :] - basin[:, None]) * side
        sh = (d >= half + RARA_SHOULDER_WINDOW_NM[0]) & (d <= half + RARA_SHOULDER_WINDOW_NM[1])
        bg = (d >= half + RARA_OUTER_WINDOW_NM[0]) & (d <= half + RARA_OUTER_WINDOW_NM[1])
        peak = np.where(sh, p, -np.inf).max(1) if n else np.full(n_sites, np.nan)
        peak = np.where(sh.any(1) & np.isfinite(peak), peak, np.nan)
        prom = (peak - _masked_median(p, bg)) / lvl
        best = np.where(np.isfinite(prom) & ~(best >= prom), prom, best)
    return best


def classify_ultrastructure(site_class: str, coherency: Any, edge_ramps_nm: Sequence[Any], flank_z: Sequence[Any],
                            rara_contrast: Any, px_nm: float) -> str:
    """Ultrastructure class of one site (DEC-41e v1.1 as amended by DEC-41e.2), in this precedence order:

    1. pixel size ``> 7.35 nm``: ``abstained_low_mag``;
    2. site class outside ``M_dual`` / ``M_single`` / ``M_grazing``: ``other_abstained``;
    3. coherency missing or ``< 0.25``, no finite flank ramp, or the mean of the finite flank ramps ``> 75 nm``:
       ``broad_oblique_grazing_ramp``;
    4. finite ``lamina_rara_contrast >= 0.50``: ``classic_trilaminar``;
    5. otherwise ``single_compact_dark_band``.

    DEC-41e.2: rule 3 is physical geometry only. ``M_grazing`` no longer short-circuits to the broad class and the
    flank prominence is not gated, because the frame-global ``level_mad`` is inflated by airspace on real frames.
    ``flank_z`` stays in the signature for backwards compatibility and is unused."""
    if float(px_nm) > MEASURABLE_PITCH_PX_NM:
        return ULTRA_LOW_MAG
    if site_class not in ULTRA_BM_SITE_CLASSES:
        return ULTRA_OTHER
    coh = _f(coherency)
    fin_ramps = [v for v in (_f(x) for x in edge_ramps_nm) if v is not None]
    if (coh is None or coh < CA.C_MIN_COHERENCY or not fin_ramps
            or (sum(fin_ramps) / len(fin_ramps)) > BROAD_RAMP_MAX_NM):
        return ULTRA_ACTIVE_CLASSES[2]
    rara = _f(rara_contrast)
    return ULTRA_ACTIVE_CLASSES[0] if rara is not None and rara >= RARA_TRILAMINAR_MIN_MAD else ULTRA_ACTIVE_CLASSES[1]


def _ray_pair_sep_nm(mask: np.ndarray, rc: np.ndarray, normals: np.ndarray, px_nm: float, sign: float,
                     step_nm: float) -> np.ndarray:
    """Centre-to-centre distance (nm) from each site to a second mask band along ``sign * normal``; ``nan`` when the
    ray finds none inside the pairing window. Nearest-pixel sampling; a sample outside the image is non-mask."""
    h, w = mask.shape
    s = np.arange(0.0, PAIR_RAY_MAX_NM + 0.5 * step_nm, step_nm)
    k = np.arange(s.size)[None, :]
    rr = np.rint(rc[:, :1] + sign * normals[:, :1] * s[None, :] / px_nm).astype(np.int64)
    cc = np.rint(rc[:, 1:] + sign * normals[:, 1:] * s[None, :] / px_nm).astype(np.int64)
    inside = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
    m = mask[np.clip(rr, 0, h - 1), np.clip(cc, 0, w - 1)] & inside
    k_exit = np.argmax(~m, axis=1)                               # first non-mask sample: the own band ends
    has_exit = m[:, 0] & (~m).any(1)
    after = m & (k > k_exit[:, None])
    k_in = np.argmax(after, axis=1)                              # first sample of the second band
    has_in = has_exit & after.any(1)
    beyond = ~m & (k > k_in[:, None])
    k_out = np.where(beyond.any(1), np.argmax(beyond, axis=1) - 1, s.size - 1)       # its last sample
    gap_nm = (k_in - k_exit) * step_nm
    sep_nm = 0.5 * (k_in + k_out) * step_nm
    ok = has_in & (gap_nm >= MIN_INTERSTITIAL_GAP_NM) & (sep_nm >= PAIR_WINDOW_NM[0]) & (sep_nm <= PAIR_WINDOW_NM[1])
    return np.where(ok, sep_nm, np.nan)


def compute_dual_lamina_topology(mask: np.ndarray, skeleton: np.ndarray, sites: Sequence[Mapping[str, Any]],
                                 px_nm: float, length_um: float) -> dict[str, Any]:
    """Fused single band against split paired bands, read from the binary mask only.

    From every site (``pts_rc``, ``normals``) the mask is sampled along ``+normal`` and ``-normal`` in steps of
    ``min(max(px / 2, 4), 8) nm`` out to 800 nm. Walking outwards, the first non-mask sample ends the site's own
    band; the non-mask run that follows is the interstitial gap; the next mask run is the second band and its
    midpoint gives the centre-to-centre separation. The site is ``split_paired`` when the gap is ``>= 30 nm`` and
    the separation lies in ``[100, 600] nm`` in at least one direction (the smaller separation is kept), else
    ``fused_single``. Only the first exit of each ray is used. Junctions are 8-connected groups of skeleton pixels
    with three or more skeleton neighbours; the density is per 10 um of centreline ``length_um``.

    Returns ``{'per_site': {'is_paired_interstitial', 'inter_lamina_sep_nm', 'paired_band_proximity'},
    'summary': {...}}`` with one array entry per site. An apparent 2D reading of the predicted mask."""
    m = np.asarray(mask, bool)
    sk = np.asarray(skeleton, bool)
    px = float(px_nm)
    n = len(sites)
    step = min(max(0.5 * px, 4.0), 8.0)
    if n:
        rc = np.asarray([s['pts_rc'] for s in sites], np.float64).reshape(n, 2)
        nrm = np.asarray([s['normals'] for s in sites], np.float64).reshape(n, 2)
        both = np.stack([_ray_pair_sep_nm(m, rc, nrm, px, sign, step) for sign in (1.0, -1.0)])
        paired = np.isfinite(both).any(0)
        sep = np.where(paired, np.where(np.isfinite(both), both, np.inf).min(0), np.nan)
    else:
        paired, sep = np.zeros(0, bool), np.zeros(0)
    prox = np.where(paired, 1.0 / (1.0 + np.where(paired, sep, 0.0) / PAIR_PROXIMITY_SCALE_NM), 0.0)
    deg = ndi.convolve(sk.astype(np.int32), np.ones((3, 3), np.int32), mode='constant') - 1
    n_junc = int(ndi.label(sk & (deg >= 3), structure=np.ones((3, 3), int))[1])
    length = float(length_um)
    n_split = int(paired.sum())
    fused_frac = (n - n_split) / n if n else None
    split_frac = n_split / n if n else None
    fused_um = length * fused_frac if n else None
    split_um = length * split_frac if n else None
    seps = sep[paired]
    stats = dict(_dist_stats(seps), min=float(seps.min()) if n_split else None,
                 max=float(seps.max()) if n_split else None)
    summary = {
        'pair_window_nm': list(PAIR_WINDOW_NM), 'min_interstitial_gap_nm': MIN_INTERSTITIAL_GAP_NM,
        'ray_step_nm': float(step), 'ray_max_nm': PAIR_RAY_MAX_NM, 'n_sites': int(n),
        'n_split_paired_sites': n_split, 'n_fused_single_sites': int(n - n_split),
        'fused_site_frac': fused_frac, 'split_paired_site_frac': split_frac,
        'fused_length_um': fused_um, 'split_paired_length_um': split_um,
        'fused_vs_split_length_ratio': (fused_um / split_um) if n and split_um > 0 else None,
        'inter_lamina_sep_nm': stats,
        'fusion_bifurcation_junctions': {'n_junctions': n_junc,
                                         'density_per_10um': (n_junc / (length / 10.0)) if length > 0 else None},
        'low_mag_coarse_topology': bool(px > LOW_MAG_ABSTAIN_PX_NM),
        'separation_definition': 'site centreline to the midpoint of the second mask band along the site normal',
        'note': 'topology of the predicted mask: split_paired is a candidate thick-side interstitial dual lamina, '
                'fused_single a candidate thin-side fused barrier; an apparent 2D reading, not a tissue finding'}
    return {'per_site': {'is_paired_interstitial': paired, 'inter_lamina_sep_nm': sep,
                         'paired_band_proximity': prox}, 'summary': summary}


def _at(arr: np.ndarray | None, r: float, c: float) -> float | None:
    if arr is None:
        return None
    ri = min(max(int(round(r)), 0), arr.shape[0] - 1)
    ci = min(max(int(round(c)), 0), arr.shape[1] - 1)
    return _f(arr[ri, ci])


def build_site_records(img: np.ndarray, morph: Mapping[str, Any], graph: Mapping[str, Any], px_nm: float, *,
                       prob: np.ndarray | None = None, ensemble_std: np.ndarray | None = None,
                       frame_id: str = '', topology: Mapping[str, Any] | None = None
                       ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Per-site records with the separate groups ``physical_features``, ``biological_tags`` and ``qa_covariates``.

    ``topology`` is the ``per_site`` block of ``compute_dual_lamina_topology``; without it the pairing entries are
    missing (``nan`` / ``None``). ``lamina_rara_contrast`` and ``ultrastructure_class`` reuse the profile of the
    width measurement and are abstained above 7.35 nm/px; above 10 nm/px ``z_thick`` and the per-site sub-lamina
    widths ``tau_densa_nm`` / ``tau_rail_nm`` / ``flank_asymmetry_nm`` are abstained as well (``nan``; DEC-41e.3),
    while curvature, contrast, the continuity run and the coarse pairing stay populated.

    Reuses ``bio.compute_branch_curvature_rad_per_um``, ``bio.compute_z_thick`` (frame-robust, over the finite positive
    ``tau_densa_nm`` of the ``M_dual`` / ``M_grazing`` sites, as in DEC-41d), ``CA.line_profile_50nm`` and
    ``CA.measure_profile_pair`` (``contrast_z`` at ``morph['level_mad']``) and the per-component skeleton arc length
    of ``CA._skeleton_graph``. Returns the records and the ``z_thick`` reference summary."""
    px = float(px_nm)
    sites = morph['sites']
    lvl = float(morph['level_mad'])
    im = np.asarray(img, float)
    kappa = bio.compute_branch_curvature_rad_per_um(sites, px)
    tau_ref = [s['tau_densa_nm'] if (s['site_class'] in Z_THICK_REFERENCE_CLASSES
                                     and _f(s['tau_densa_nm']) is not None and s['tau_densa_nm'] > 0) else None
               for s in sites]
    zt = bio.compute_z_thick(tau_ref)
    arc_px = graph['arc_px']
    med, mad = FL.mad_stats(img)
    tier = CA.format_tier_key(px)
    measurable = px <= MEASURABLE_PITCH_PX_NM
    low_mag = px > LOW_MAG_ABSTAIN_PX_NM
    profiles = [CA.line_profile_50nm(im, [float(s['pts_rc'][0]), float(s['pts_rc'][1])], s['normals'], px)
                for s in sites]
    measured = [CA.measure_profile_pair(q, CA.PROFILE_STEP_NM, lvl) for q in profiles]
    rara = (lamina_rara_contrast(np.stack(profiles), [m['basin_nm'] for m in measured],
                                 [m['tau_densa_nm'] for m in measured], lvl)
            if measurable and sites else np.full(len(sites), np.nan))
    top = topology or {}
    records: list[dict[str, Any]] = []
    for i, s in enumerate(sites):
        r, c = float(s['pts_rc'][0]), float(s['pts_rc'][1])
        nrm = s['normals']
        b = int(s['branch_id'])
        meas = measured[i]
        paired = bool(top['is_paired_interstitial'][i]) if top else None
        physical = {'tau_densa_nm': _nan(s['tau_densa_nm']), 'tau_rail_nm': _nan(s['tau_rail_nm']),
                    'flank_asymmetry_nm': flank_asymmetry_nm(s), 'curvature_rad_per_um': _nan(kappa[i]),
                    'normalized_contrast': _nan(meas['contrast_z']),
                    'continuity_run_nm': float(arc_px[b - 1]) * px if 1 <= b <= len(arc_px) else math.nan,
                    'lamina_rara_contrast': _nan(rara[i]),
                    'paired_band_proximity': _nan(top['paired_band_proximity'][i]) if top else math.nan}
        if low_mag:                                              # > 10 nm/px: no per-site sub-lamina width (MF-2)
            physical.update({k: math.nan for k in LOW_MAG_ABSTAINED_SITE_FEATURES})
        tags = {'ultrastructure_class': classify_ultrastructure(s['site_class'], s['coherency'], s['edge_ramps_nm'],
                                                                s['flank_z'], rara[i], px),
                'is_paired_interstitial': paired,
                'inter_lamina_sep_nm': _nan(top['inter_lamina_sep_nm'][i]) if top else math.nan}
        qa = {'site_class': s['site_class'], 'z_thick': math.nan if low_mag else _nan(zt['z_thick'][i]),
              'coherency': float(s['coherency']),
              'ensemble_std': _at(ensemble_std, r, c), 'prob_mean': _at(prob, r, c), 'pixel_size_nm': px,
              'tier': tier, 'frame_id': str(frame_id), 'frame_median': float(med), 'frame_mad': float(mad),
              'tangent_angle_0_180_deg': tangent_angle_0_180_deg(nrm),
              'border_distance_nm': float(s['dist_to_edge_nm'])}
        records.append({'site_index': i, 'r_px': r, 'c_px': c, 'x_nm': c * px, 'y_nm': r * px, 'branch_id': b,
                        'physical_features': physical, 'biological_tags': tags, 'qa_covariates': qa})
    ref = {'reference_site_classes': list(Z_THICK_REFERENCE_CLASSES),
           'median_nm': None if low_mag else zt['median_nm'],
           'scaled_mad_nm': None if low_mag else zt['scaled_mad_nm'], 'valid': bool(zt['valid']) and not low_mag,
           'n_reference_sites': int(sum(v is not None for v in tau_ref)),
           'thinning_lt': Z_THICK_LOW, 'thickening_gt': Z_THICK_HIGH, 'status': width_status(px)}
    return records, ref


def ultrastructure_taxonomy(records: Sequence[Mapping[str, Any]], px_nm: float) -> dict[str, Any]:
    """Per-frame counts and fractions of the ultrastructure classes (pixel size ``<= 7.35 nm`` only).
    ``fractions`` is over every site, ``valid_bm_fractions`` over the sites of the three active classes."""
    px = float(px_nm)
    if px > MEASURABLE_PITCH_PX_NM:
        return {'available': False, 'is_measurable_pitch': False, 'reason': LOW_MAG_STATUS, 'pixel_size_nm': px}
    counts = {k: 0 for k in ULTRA_CLASSES}
    rara = []
    for r in records:
        cls = r['biological_tags']['ultrastructure_class']
        counts[cls] += 1
        if cls in ULTRA_ACTIVE_CLASSES:
            rara.append(r['physical_features']['lamina_rara_contrast'])
    n = len(records)
    n_bm = sum(counts[k] for k in ULTRA_ACTIVE_CLASSES)
    return {'available': True, 'is_measurable_pitch': True, 'pixel_size_nm': px, 'classes': list(ULTRA_CLASSES),
            'n_sites': n, 'n_valid_bm_sites': int(n_bm), 'counts': counts,
            'fractions': {k: (counts[k] / n if n else 0.0) for k in ULTRA_CLASSES},
            'valid_bm_fractions': {k: (counts[k] / n_bm if n_bm else None) for k in ULTRA_ACTIVE_CLASSES},
            'lamina_rara_contrast_summary': _dist_stats(rara),
            'lamina_rara_contrast_basis': 'sites of the three active classes with a finite value',
            'criteria': {'trilaminar_min_lamina_rara_contrast_mad': RARA_TRILAMINAR_MIN_MAD,
                         'broad_ramp_metric': 'mean_finite_edge_ramp_nm',
                         'broad_ramp_max_nm': BROAD_RAMP_MAX_NM, 'coherency_min': CA.C_MIN_COHERENCY,
                         'flank_z_min_mad': None,
                         'rule': 'DEC-41e.2 physical geometry without M_grazing short-circuit or '
                                 'airspace-inflated flank_z gate; frozen regime_breakdown w_sharp unchanged',
                         'shoulder_window_nm': list(RARA_SHOULDER_WINDOW_NM),
                         'outer_window_nm': list(RARA_OUTER_WINDOW_NM),
                         'bm_site_classes': list(ULTRA_BM_SITE_CLASSES)},
            'note': 'apparent 2D profile classes for visual review; the frozen regime_breakdown is reported '
                    'unchanged beside this block'}


# ================================================================================================ archetypes ==
def _model_block(model: Mapping[str, Any], key: str) -> Any:
    pca = model.get('pca') if isinstance(model.get('pca'), Mapping) else {}
    return model.get(key, pca.get(key))


def _feature_column(records: Sequence[Mapping[str, Any]], name: str, transform: str | None) -> tuple[np.ndarray, str]:
    """One model feature over the records; returns the values and the group the raw feature came from."""
    base, tf = name, transform
    if tf is None:
        for prefix, t in (('log1p_', 'log1p'), ('log_', 'log')):
            if name.startswith(prefix):
                base, tf = name[len(prefix):], t
                break
    if base in PHYSICAL_FEATURES:
        group = 'physical_features'
    elif base in QA_COVARIATES and base not in ('site_class', 'tier', 'frame_id'):
        group = 'qa_covariates'
    else:
        raise KeyError(f'archetype feature {name!r} is not a per-site feature of this tool')
    v = np.asarray([_nan(r[group][base]) for r in records], np.float64)
    with np.errstate(invalid='ignore', divide='ignore'):
        if tf == 'log':
            v = np.where(v > 0, np.log(np.where(v > 0, v, 1.0)), np.nan)
        elif tf == 'log1p':
            v = np.where(v >= 0, np.log1p(np.where(v >= 0, v, 0.0)), np.nan)
        elif tf not in (None, 'identity'):
            raise ValueError(f'unknown archetype transform {tf!r} for {name!r}')
    return v, group


def gmm_log_posterior(y: np.ndarray, weights: Any, means: Any, covariances: Any,
                      covariance_type: str = 'diag') -> np.ndarray:
    """``(N, K)`` log posterior responsibilities of a Gaussian mixture in pure NumPy."""
    y = np.asarray(y, np.float64)
    w = np.asarray(weights, np.float64).ravel()
    mu = np.asarray(means, np.float64)
    cov = np.asarray(covariances, np.float64)
    k, d = mu.shape
    if y.ndim != 2 or y.shape[1] != d or w.size != k or np.any(w <= 0):
        raise ValueError(f'GMM shapes do not match: data {y.shape}, means {mu.shape}, weights {w.shape}')
    logp = np.empty((y.shape[0], k))
    for j in range(k):
        diff = y - mu[j]
        if covariance_type in ('diag', 'spherical'):
            var = np.broadcast_to(cov[j] if cov.ndim else cov, (d,)).astype(np.float64)
            if np.any(var <= 0):
                raise ValueError('GMM variances must be positive')
            maha, logdet = (diff * diff / var).sum(1), float(np.log(var).sum())
        elif covariance_type in ('full', 'tied'):
            chol = np.linalg.cholesky(cov if covariance_type == 'tied' else cov[j])
            sol = np.linalg.solve(chol, diff.T)
            maha, logdet = (sol * sol).sum(0), 2.0 * float(np.log(np.diag(chol)).sum())
        else:
            raise ValueError(f'unknown covariance_type {covariance_type!r}')
        logp[:, j] = math.log(w[j] / w.sum()) - 0.5 * (d * math.log(2.0 * math.pi) + logdet + maha)
    top = logp.max(1, keepdims=True)
    return logp - (top + np.log(np.exp(logp - top).sum(1, keepdims=True)))


def project_archetypes(records: Sequence[dict[str, Any]], model: Mapping[str, Any], px_nm: float) -> dict[str, Any]:
    """Project sites onto saved eigenmodes / archetypes: z-score with the saved ``mean`` / ``scale``, PCA scores on the
    saved ``components`` and a GMM posterior (or nearest centroid) assignment. Each projected record gains an
    ``archetype`` entry; the summary reports per-cluster counts and fractions."""
    names = list(_model_block(model, 'feature_names') or ())
    mean = np.asarray(_model_block(model, 'mean'), np.float64).ravel()
    scale = np.asarray(_model_block(model, 'scale'), np.float64).ravel()
    comps = np.atleast_2d(np.asarray(_model_block(model, 'components'), np.float64))
    d = len(names)
    if not d or mean.size != d or scale.size != d or comps.shape[1] != d:
        raise ValueError(f'archetype model: feature_names ({d}), mean ({mean.size}), scale ({scale.size}) and '
                         f'components {comps.shape} do not agree')
    transforms = model.get('transforms') or {}
    classes = tuple(model.get('site_classes') or bio.UNFILTERED_SITE_CLASSES)
    cols, groups = [], {}
    for n in names:
        v, g = _feature_column(records, n, transforms.get(n))
        cols.append(v)
        groups[n] = g
    x = np.column_stack(cols) if records else np.zeros((0, d))
    in_class = np.asarray([r['qa_covariates']['site_class'] in classes for r in records], bool)
    ok = in_class & np.all(np.isfinite(x), axis=1) if len(records) else np.zeros(0, bool)
    z = (x[ok] - mean) / np.where(np.abs(scale) <= 1e-12, 1.0, scale)
    scores = z @ comps.T
    gmm = model.get('gmm')
    cents = model.get('centroids')
    post = None
    labels = np.zeros(0, int)
    n_clusters = 0
    method = None
    if isinstance(gmm, Mapping):
        mu = np.atleast_2d(np.asarray(gmm['means'], np.float64))
        space = gmm.get('space') or ('standardized' if mu.shape[1] == d and mu.shape[1] != comps.shape[0] else 'pca')
        y = z if space == 'standardized' else scores[:, :mu.shape[1]]
        post = np.exp(gmm_log_posterior(y, gmm['weights'], mu, gmm['covariances'],
                                        gmm.get('covariance_type', 'diag')))
        labels = post.argmax(1) if len(y) else labels
        n_clusters, method = mu.shape[0], f'gmm_{gmm.get("covariance_type", "diag")}_{space}'
    elif cents is not None:
        mu = np.atleast_2d(np.asarray(cents, np.float64))
        space = 'standardized' if mu.shape[1] == d and mu.shape[1] != comps.shape[0] else 'pca'
        y = z if space == 'standardized' else scores[:, :mu.shape[1]]
        labels = ((y[:, None, :] - mu[None]) ** 2).sum(-1).argmin(1) if len(y) else labels
        n_clusters, method = mu.shape[0], f'nearest_centroid_{space}'
    idx = np.flatnonzero(ok)
    for j, i in enumerate(idx):
        entry: dict[str, Any] = {'pc_scores': [float(t) for t in scores[j]]}
        if n_clusters:
            entry['cluster'] = int(labels[j])
            entry['posterior'] = float(post[j, labels[j]]) if post is not None else None
        records[int(i)]['archetype'] = entry
    counts = [int((labels == k).sum()) for k in range(n_clusters)]
    n_proj = int(len(idx))
    return {'available': True, 'method': method, 'feature_names': names, 'feature_groups': groups,
            'qa_covariate_features_used': [n for n in names if groups[n] == 'qa_covariates'],
            'site_classes': list(classes), 'n_components': int(comps.shape[0]), 'n_clusters': int(n_clusters),
            'n_sites_total': len(records), 'n_sites_in_classes': int(in_class.sum()), 'n_projected': n_proj,
            'n_skipped_non_finite': int(in_class.sum()) - n_proj, 'cluster_counts': counts,
            'cluster_fractions': [(c / n_proj if n_proj else 0.0) for c in counts],
            'pc_score_mean': [float(t) for t in scores.mean(0)] if n_proj else None,
            'pc_score_std': [float(t) for t in scores.std(0)] if n_proj else None,
            'low_mag_ood_flag': bool(float(px_nm) > LOW_MAG_OOD_PX_NM), 'low_mag_ood_px_nm': LOW_MAG_OOD_PX_NM}


# ================================================================================================ Goal 3 ==
def _tau_summary(records: Sequence[Mapping[str, Any]], key: str, classes: Sequence[str], min_n: int) -> dict[str, Any]:
    """``CA.robust_summary`` (median / IQR / raw MAD, gated at ``min_n`` sites) plus p10 / p90 under the same gate."""
    vals = [r['physical_features'][key] for r in records if r['qa_covariates']['site_class'] in classes]
    rec = CA.robust_summary(vals, min_n=min_n)
    v = np.asarray([x for x in vals if _f(x) is not None], float)
    p10, p90 = ((float(t) for t in np.percentile(v, (10, 90))) if v.size else (None, None))
    gate = rec['aggregate_ok']
    return {'site_classes': list(classes), 'n_sites': rec['n_sites'], 'min_sites_for_agg': rec['min_sites_for_agg'],
            'aggregate_ok': gate, 'median_nm': rec['median_nm'], 'iqr_nm': rec['iqr_nm'],
            'p10_nm': p10 if gate else None, 'p90_nm': p90 if gate else None, 'mad_nm': rec['mad_nm'],
            'descriptive_median_nm': rec['descriptive_median_nm'], 'descriptive_iqr_nm': rec['descriptive_iqr_nm'],
            'descriptive_p10_nm': p10, 'descriptive_p90_nm': p90, 'descriptive_mad_nm': rec['descriptive_mad_nm']}


_TAU_VALUE_KEYS = ('median_nm', 'iqr_nm', 'p10_nm', 'p90_nm', 'mad_nm', 'descriptive_median_nm',
                   'descriptive_iqr_nm', 'descriptive_p10_nm', 'descriptive_p90_nm', 'descriptive_mad_nm')


def _tau_guard(rec: dict[str, Any], px_nm: float | None) -> dict[str, Any]:
    """Resolution guard of one apparent-width summary: ``status`` and ``measurable_median_nm`` (the gated median
    at ``<= 7.35 nm/px``, else ``None``); above 10 nm/px every width statistic is ``None`` and the gate is off."""
    status = 'measured' if px_nm is None else width_status(px_nm)
    rec['status'] = status
    if status == LOW_MAG_STATUS:
        rec['aggregate_ok'] = False
        for k in _TAU_VALUE_KEYS:
            rec[k] = None
    rec['measurable_median_nm'] = rec['median_nm'] if status == 'measured' else None
    return rec


def _tau_block(records: Sequence[Mapping[str, Any]], key: str, px_nm: float | None = None) -> dict[str, Any]:
    """``M_dual`` summary plus the unfiltered ``M_dual + M_grazing`` comparator; ``px_nm`` applies the resolution
    guard (``None``: no guard)."""
    out = _tau_guard(_tau_summary(records, key, ('M_dual',), CA.MIN_SITES_FOR_AGG), px_nm)
    out['unfiltered_dual_plus_grazing'] = _tau_guard(_tau_summary(records, key, bio.UNFILTERED_SITE_CLASSES, 0),
                                                     px_nm)
    out['mad_convention'] = 'raw MAD median(|x - median|) (CA.robust_summary)'
    return out


def regime_breakdown(morph: Mapping[str, Any]) -> dict[str, Any]:
    fr = morph['site_fractions']
    return {'site_classes': list(CA.SITE_CLASSES), 'n_total_sites': int(morph['n_total_sites']),
            'site_counts': {k: int(morph['site_counts'][k]) for k in CA.SITE_CLASSES},
            'site_fractions': {k: float(fr[k]) for k in CA.SITE_CLASSES},
            'sharp_M_dual_frac': float(fr['M_dual']), 'single_flank_frac': float(fr['M_single']),
            'grazing_frac': float(fr['M_grazing']),
            'low_contrast_or_unmeasurable_frac': float(fr['M_low_contrast_or_unmeasurable']),
            'excluded_tier_fov_collagen_frac': float(fr['X_tier'] + fr['X_fov'] + fr['X_collagen']),
            'abstain_frac': float(sum(fr[k] for k in CA.ABSTAIN_CLASSES)), 'w_sharp_nm': float(morph['w_sharp_nm'])}


def continuity_block(gaps: Mapping[str, Any], graph: Mapping[str, Any], px_nm: float) -> dict[str, Any]:
    cont = gaps['continuity']
    lengths = gaps['lengths_nm']
    runs_um = np.asarray(graph['arc_px'], float) * float(px_nm) * 1e-3
    l_eval_um = float(cont['L_eval']) * 1e-3
    counts = {k: int(gaps['gap_counts'][k]) for k in CA.GAP_CLASSES}
    n_breaks = int(sum(counts[k] for k in CA.NONCONTINUOUS_GAP_CLASSES))
    return {'L_res_um': float(lengths['L_res']) * 1e-3, 'L_eval_um': l_eval_um,
            'L_total_um': float(cont['L_total']) * 1e-3, 'C_lo': cont['C_lo'], 'C_hi': cont['C_hi'],
            'continuity_status': cont['continuity_status'],
            'lengths_um': {k: float(lengths[k]) * 1e-3 for k in CA.GAP_LENGTH_KEYS},
            'n_branches': int(graph['n_components']),
            'median_run_um': float(np.median(runs_um)) if runs_um.size else None,
            'max_run_um': float(runs_um.max()) if runs_um.size else None,
            'gap_classes': list(CA.GAP_CLASSES), 'gap_counts': counts, 'n_gaps': int(gaps['n_gaps']),
            'min_gap_nm': float(gaps['min_gap_nm']), 'subthreshold': dict(gaps['subthreshold']),
            'noncontinuous_gap_classes': list(CA.NONCONTINUOUS_GAP_CLASSES), 'n_noncontinuous_breaks': n_breaks,
            'fragmentation_per_10um': (n_breaks / (l_eval_um / 10.0)) if l_eval_um > 0 else None,
            'no_silent_bridge': bool(gaps['no_silent_bridge']['no_silent_bridge'])}


def uncertainty_block(ensemble_std: np.ndarray | None, mask: np.ndarray, skeleton: np.ndarray,
                      n_models: int) -> dict[str, Any]:
    if ensemble_std is None:
        return {'available': False, 'n_models': int(n_models), 'mask': None, 'centerline': None,
                'note': 'single model: no cross-model probability standard deviation'}
    return {'available': True, 'n_models': int(n_models), 'statistic': 'per-pixel std of the member probabilities',
            'mask': _dist_stats(ensemble_std[mask]), 'centerline': _dist_stats(ensemble_std[skeleton])}


# ================================================================================================ Goal 4 ==
def _site_entry(rec: Mapping[str, Any], score_key: str) -> dict[str, Any]:
    ph, qa = rec['physical_features'], rec['qa_covariates']
    score = qa['z_thick'] if score_key == 'z_thick' else ph[score_key]
    return {'frame_id': qa['frame_id'], 'r_px': rec['r_px'], 'c_px': rec['c_px'], 'x_nm': rec['x_nm'],
            'y_nm': rec['y_nm'], 'site_or_gap_class': qa['site_class'], 'severity_score': float(score),
            'severity_metric': score_key, 'uncertainty_std': qa['ensemble_std'], 'site_index': rec['site_index'],
            'tau_densa_nm': _f(ph['tau_densa_nm']), 'curvature_rad_per_um': _f(ph['curvature_rad_per_um'])}


def _ranked_sites(records: Sequence[Mapping[str, Any]], classes: Sequence[str], score_key: str, keep,
                  descending: bool, limit: int) -> tuple[list[dict[str, Any]], int]:
    rows = [_site_entry(r, score_key) for r in records if r['qa_covariates']['site_class'] in classes
            and _f(r['qa_covariates']['z_thick'] if score_key == 'z_thick'
                   else r['physical_features'][score_key]) is not None]
    rows = [e for e in rows if keep(e['severity_score'])]
    rows.sort(key=lambda e: (-e['severity_score'] if descending else e['severity_score'], e['site_index']))
    for k, e in enumerate(rows, start=1):
        e['rank'] = k
    return rows[:limit], len(rows)


def _ranked_gaps(gaps: Sequence[Mapping[str, Any]], classes: Sequence[str], norm: np.ndarray, px_nm: float,
                 frame_id: str, ensemble_std: np.ndarray | None, limit: int) -> tuple[list[dict[str, Any]], int, int]:
    flat = [dict(g, frame_id=frame_id, decay_len_nm=(g.get('features') or {}).get('decay_len_nm')) for g in gaps]
    ranked = bio.rank_gaps_by_contrast_drop(flat, norm, px_nm, classes=tuple(classes))
    rows = []
    for k, g in enumerate(ranked['ranked'], start=1):
        r, c = float(g['mid_rc'][0]), float(g['mid_rc'][1])
        rows.append({'frame_id': frame_id, 'r_px': r, 'c_px': c, 'x_nm': c * float(px_nm), 'y_nm': r * float(px_nm),
                     'site_or_gap_class': g['gap_class'], 'severity_score': float(g['core_contrast_drop_mad']),
                     'severity_metric': 'core_contrast_drop_mad', 'uncertainty_std': _at(ensemble_std, r, c),
                     'sep_nm': g['sep_nm'], 'decay_len_nm': g['decay_len_nm'], 'rank': k})
    return rows[:limit], len(rows), int(ranked['n_candidates'])


def build_irregularities(records: Sequence[Mapping[str, Any]], gaps: Mapping[str, Any], norm: np.ndarray,
                         px_nm: float, frame_id: str, ensemble_std: np.ndarray | None,
                         z_ref: Mapping[str, Any]) -> dict[str, Any]:
    """Goal 4 hotspot catalogue in four categories. High-confidence candidates (``M_dual`` sites, ``G_candidate``
    gaps) are listed apart from the abstained grazing sites and gaps and from the unresolved residual gaps
    (``G_unresolved_other``), which are never called sharp-flanked (DEC-41e.3)."""
    thin, n_thin = _ranked_sites(records, ('M_dual',), 'z_thick', lambda z: z < Z_THICK_LOW, False, MAX_HOTSPOTS)
    thin_g, n_thin_g = _ranked_sites(records, ('M_grazing',), 'z_thick', lambda z: z < Z_THICK_LOW, False,
                                     MAX_HOTSPOTS)
    thick, n_thick = _ranked_sites(records, ('M_dual',), 'z_thick', lambda z: z > Z_THICK_HIGH, True, MAX_HOTSPOTS)
    thick_g, n_thick_g = _ranked_sites(records, ('M_grazing',), 'z_thick', lambda z: z > Z_THICK_HIGH, True,
                                       MAX_HOTSPOTS)
    curv, n_curv = _ranked_sites(records, bio.UNFILTERED_SITE_CLASSES, 'curvature_rad_per_um', lambda k: True, True,
                                 MAX_CURVATURE_HOTSPOTS)
    cand, n_cand, n_cand_all = _ranked_gaps(gaps['gaps'], SHARP_GAP_CLASSES, norm, px_nm, frame_id, ensemble_std,
                                            MAX_HOTSPOTS)
    unres, n_unres, n_unres_all = _ranked_gaps(gaps['gaps'], UNRESOLVED_GAP_CLASSES, norm, px_nm, frame_id,
                                               ensemble_std, MAX_HOTSPOTS)
    graz, n_graz, n_graz_all = _ranked_gaps(gaps['gaps'], ('G_grazing',), norm, px_nm, frame_id, ensemble_std,
                                            MAX_HOTSPOTS)
    triage = {
        'buckets': list(TRIAGE_BUCKETS),
        'imaging_grazing_abstentions': {
            'n_grazing_gaps': n_graz_all, 'n_grazing_gaps_ranked': n_graz,
            'n_grazing_widening_thinning_sites': n_thin_g + n_thick_g,
            'note': 'oblique-section or low-contrast imaging artifacts, never biological breaks'},
        'sharp_flanked_focal_discontinuities': {
            'n_gaps': n_cand, 'n_gaps_in_classes': n_cand_all, 'gaps': cand,
            'criteria': EVIDENCE_SHARP_CRITERIA,
            'note': 'candidates for visual review; on an SBF-SEM slice folder see '
                    'sbfsem_3d_discontinuity_crosscheck in morphometry_stack.json'},
        'unresolved_other_discontinuities': {
            'n_gaps': n_unres, 'n_gaps_in_classes': n_unres_all, 'gaps': unres,
            'criteria': UNRESOLVED_CRITERIA, 'note': UNRESOLVED_NOTE},
        'continuous_structural_irregularities': {
            'strict_M_dual': {'n_attenuation': n_thin, 'n_thickening': n_thick},
            'unfiltered_dual_plus_grazing_companion': {'n_attenuation': n_thin + n_thin_g,
                                                       'n_thickening': n_thick + n_thick_g,
                                                       'n_curvature': n_curv}}}
    return {
        'schema': SCHEMA, 'schema_addendum': SCHEMA_ADDENDUM, 'frame_id': frame_id,
        'pixel_size_nm': float(px_nm), 'is_measurable_pitch': bool(float(px_nm) <= MEASURABLE_PITCH_PX_NM),
        'measurement_tier': measurement_tier(px_nm), 'width_hotspot_status': width_status(px_nm),
        'z_thick_reference': dict(z_ref), 'triage': triage,
        'max_listed_per_category': MAX_HOTSPOTS,
        'categories': ['attenuation_thinning', 'focal_thickening', 'high_curvature_folding',
                       'candidate_discontinuities'],
        'attenuation_thinning': {
            'criterion': f'M_dual sites with z_thick < {Z_THICK_LOW} (most negative first)', 'n_total': n_thin,
            'hotspots': thin, 'n_abstained_grazing': n_thin_g, 'abstained_grazing': thin_g,
            'abstained_note': 'M_grazing sites below the cutoff are oblique / blurred sections: tagged, not counted'},
        'focal_thickening': {
            'criterion': f'M_dual sites with z_thick > +{Z_THICK_HIGH} (highest first)', 'n_total': n_thick,
            'hotspots': thick, 'n_abstained_grazing': n_thick_g, 'abstained_grazing': thick_g,
            'abstained_note': 'M_grazing sites above the cutoff are widened by oblique blur: tagged, not counted'},
        'high_curvature_folding': {
            'criterion': f'top {MAX_CURVATURE_HOTSPOTS} finite curvature_rad_per_um over M_dual + M_grazing sites '
                         '(each entry carries its site class)', 'n_total': n_curv, 'hotspots': curv},
        'candidate_discontinuities': {
            'criterion': 'G_candidate gaps only (verified sharp dual flanks) ranked by core_contrast_drop_mad '
                         '(highest first)',
            'n_total': n_cand, 'n_gaps_in_classes': n_cand_all, 'hotspots': cand,
            'n_unresolved_other_gaps': n_unres, 'n_unresolved_other_in_class': n_unres_all,
            'unresolved_other_gaps': unres,
            'unresolved_other_note': f'{UNRESOLVED_CRITERIA}; {UNRESOLVED_NOTE}',
            'n_abstained_grazing_gaps': n_graz, 'n_grazing_gaps_in_class': n_graz_all,
            'abstained_grazing_gaps': graz,
            'abstained_note': 'G_grazing gaps are oblique-section fades: listed apart, never called a break',
            'gap_counts': {k: int(gaps['gap_counts'][k]) for k in CA.GAP_CLASSES}},
        'claim_ceiling': CA.DEC39_CLAIM_CEILING, 'claim_notes': list(CLAIM_NOTES), 'attribution': ATTRIBUTION}


# ================================================================================================ frame analysis ==
def _curvature_note(spacing: float | None, subsampled: bool) -> str | None:
    """Why curvature is missing, or coarser than at the 10 nm arc step, once the site cap subsamples the sites."""
    if spacing is None or not subsampled:
        return None
    if spacing > CURVATURE_MAX_EDGE_NM:
        return (f'sites were subsampled to a mean spacing of {spacing:.1f} nm, above the '
                f'{CURVATURE_MAX_EDGE_NM:.0f} nm neighbour limit of the curvature helper: curvature is unavailable at '
                'most sites; raise --max-sites to keep the 10 nm arc step')
    return (f'sites were subsampled to a mean spacing of {spacing:.1f} nm: curvature uses a longer chord than at the '
            '10 nm arc step, so compare it across images with care (or raise --max-sites)')


def analyze_frame(img: np.ndarray, px_nm: float, prediction: Mapping[str, Any], *, modality: str = 'tem',
                  threshold: float | None = None, frame_id: str = '',
                  archetype_model: Mapping[str, Any] | None = None,
                  max_sites: int = DEFAULT_MAX_SITES) -> dict[str, Any]:
    """Mask, centreline, per-site records, Goal 3 morphometry and the Goal 4 catalogue of one 2D image.

    ``prediction`` comes from ``ensemble_from_members`` / ``load_prediction`` / ``CheckpointEnsemble.predict``. The
    mask is ``logit >= threshold`` (default: the frozen cutoff of ``modality``). ``max_sites`` is the site cap of
    ``CA.measure_mask_morphometry`` (frozen default 1500): a longer centreline is subsampled evenly, which widens
    the site spacing; the curvature helper needs neighbours within 50 nm, so curvature is then unavailable."""
    im = to_luminance(img)
    px = float(px_nm)
    if not math.isfinite(px) or px <= 0:
        raise ValueError(f'px_nm must be finite and > 0, got {px_nm!r}')
    logit = np.asarray(prediction['logit'], np.float32)
    if logit.shape != im.shape:
        raise ValueError(f'prediction shape {logit.shape} != image shape {im.shape}')
    prob = np.asarray(prediction['prob'], np.float32)
    std = prediction.get('ensemble_std')
    thr = default_threshold(modality) if threshold is None else float(threshold)
    mask = logit >= thr
    fid = str(frame_id)

    if int(max_sites) < 1:
        raise ValueError(f'max_sites must be >= 1, got {max_sites!r}')
    morph = CA.measure_mask_morphometry(im, mask, px, frame_id=fid, max_sites=int(max_sites))
    gaps = CA.extract_gaps_and_continuity(im, mask, px, level_mad=morph['level_mad'])
    graph = CA._skeleton_graph(mask)
    skeleton = np.asarray(graph['skeleton'], bool)
    n_candidate = len(CA._sample_sites(graph, px, CA.ARC_STEP_NM))
    n_kept = int(morph['n_total_sites'])
    spacing = float(morph['arc_step_nm']) * n_candidate / n_kept if n_kept else None
    length_um = float(morph['L_res_skeleton_nm']) * 1e-3
    topology = compute_dual_lamina_topology(mask, skeleton, morph['sites'], px, length_um)
    records, z_ref = build_site_records(im, morph, graph, px, prob=prob, ensemble_std=std, frame_id=fid,
                                        topology=topology['per_site'])
    arch = ({'available': False, 'note': 'no --archetype-model given',
             'low_mag_ood_flag': bool(px > LOW_MAG_OOD_PX_NM), 'low_mag_ood_px_nm': LOW_MAG_OOD_PX_NM}
            if archetype_model is None else project_archetypes(records, archetype_model, px))
    stats = FL.mad_stats(im)
    norm = FL.mad_normalize(im, stats=stats)
    irregular = build_irregularities(records, gaps, norm, px, fid, std, z_ref)
    h, w = im.shape
    morphometry = {
        'schema': SCHEMA, 'schema_addendum': SCHEMA_ADDENDUM, 'frame_id': fid, 'modality': modality,
        'pixel_size_nm': px, 'tier': CA.format_tier_key(px), 'shape_hw': [int(h), int(w)],
        'field_of_view_um': [h * px * 1e-3, w * px * 1e-3],
        'low_mag_ood_flag': bool(px > LOW_MAG_OOD_PX_NM),
        'is_measurable_pitch': bool(px <= MEASURABLE_PITCH_PX_NM), 'measurement_tier': measurement_tier(px),
        'measurement_tier_thresholds_px_nm': {'measurable_max': MEASURABLE_PITCH_PX_NM,
                                              'width_abstain_above': LOW_MAG_ABSTAIN_PX_NM},
        'frame_intensity': {'median': float(stats[0]), 'mad_scaled': float(stats[1]),
                            'level_mad': float(morph['level_mad'])},
        'segmentation': {'threshold_logit': thr, 'threshold_prob': 1.0 / (1.0 + math.exp(-thr)),
                         'threshold_source': (THRESHOLD_SOURCES[modality] if threshold is None
                                              else 'user --threshold'),
                         'n_models': int(prediction.get('n_models', 1)),
                         'members': list(prediction.get('members', ())),
                         'input_kind': prediction.get('input_kind', 'logit'),
                         'mask_px': int(mask.sum()), 'mask_area_frac': float(mask.mean()),
                         'centerline_px': int(skeleton.sum()),
                         'centerline_length_um': length_um},
        'tau_densa': _tau_block(records, 'tau_densa_nm', px), 'tau_rail': _tau_block(records, 'tau_rail_nm', px),
        'regime_breakdown': regime_breakdown(morph), 'continuity': continuity_block(gaps, graph, px),
        'dual_lamina_topology': topology['summary'],
        'ultrastructure_taxonomy': ultrastructure_taxonomy(records, px),
        'irregularity_triage_counts': {
            'imaging_grazing_abstentions':
                irregular['triage']['imaging_grazing_abstentions']['n_grazing_gaps']
                + irregular['triage']['imaging_grazing_abstentions']['n_grazing_widening_thinning_sites'],
            'sharp_flanked_focal_discontinuities':
                irregular['triage']['sharp_flanked_focal_discontinuities']['n_gaps'],
            'unresolved_other_discontinuities':
                irregular['triage']['unresolved_other_discontinuities']['n_gaps'],
            'continuous_structural_irregularities':
                sum(irregular['triage']['continuous_structural_irregularities']['strict_M_dual'].values())},
        'uncertainty': uncertainty_block(std, mask, skeleton, int(prediction.get('n_models', 1))),
        'z_thick_reference': z_ref, 'archetype_projection': arch,
        'irregularity_counts': {k: int(irregular[k]['n_total']) for k in irregular['categories']},
        'sites': {'n_sites': len(records), 'arc_step_nm': float(morph['arc_step_nm']),
                  'max_sites': int(max_sites), 'n_candidate_sites': int(n_candidate),
                  'subsampled': bool(n_candidate > n_kept), 'mean_site_spacing_nm': spacing,
                  'curvature_available': bool(spacing is not None and spacing <= CURVATURE_MAX_EDGE_NM),
                  'curvature_note': _curvature_note(spacing, bool(n_candidate > n_kept)),
                  'physical_features': list(PHYSICAL_FEATURES), 'biological_tags': list(BIO_COLUMNS),
                  'qa_covariates': list(QA_COVARIATES), 'csv_columns': site_csv_columns(),
                  'note': 'QA / confounder covariates (qa_ columns) are never part of the physical feature vector'},
        'claim_ceiling': CA.DEC39_CLAIM_CEILING, 'claim_notes': list(CLAIM_NOTES), 'attribution': ATTRIBUTION}
    gap_list = [{'r_px': float(g['mid_rc'][0]), 'c_px': float(g['mid_rc'][1]), 'gap_class': g['gap_class'],
                 'sep_nm': float(g['sep_nm'])} for g in gaps['gaps']]
    return {'frame_id': fid, 'px_nm': px, 'image': im, 'prob': prob, 'mask': mask, 'skeleton': skeleton,
            'ensemble_std': std, 'site_records': records, 'morphometry': morphometry, 'irregularities': irregular,
            'gaps': gap_list}


# ================================================================================================ outputs ==
def site_csv_columns() -> list[str]:
    return [*SITE_ID_COLUMNS, *PHYSICAL_FEATURES, *BIO_COLUMNS, *(f'qa_{k}' for k in QA_COVARIATES),
            *ARCHETYPE_COLUMNS]


def _cell(v: Any) -> Any:
    if v is None:
        return ''
    if isinstance(v, (float, np.floating)):
        return repr(float(v)) if math.isfinite(float(v)) else ''
    return v


def write_sites_csv(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    with Path(path).open('w', newline='', encoding='utf-8') as stream:
        wr = csv.writer(stream, lineterminator='\n')
        wr.writerow(site_csv_columns())
        for r in records:
            a = r.get('archetype') or {}
            tags = r.get('biological_tags') or {}
            wr.writerow([_cell(v) for v in (
                *(r[k] for k in SITE_ID_COLUMNS), *(r['physical_features'].get(k) for k in PHYSICAL_FEATURES),
                *(tags.get(k) for k in BIO_COLUMNS),
                *(r['qa_covariates'][k] for k in QA_COVARIATES), a.get('cluster'), a.get('posterior'))])


def _block_reduce(a: np.ndarray, k: int, how: str) -> np.ndarray:
    if k <= 1:
        return np.asarray(a)
    h, w = (a.shape[0] // k) * k, (a.shape[1] // k) * k
    if h == 0 or w == 0:
        return np.asarray(a)
    v = np.asarray(a)[:h, :w].reshape(h // k, k, w // k, k)
    return v.max(axis=(1, 3)) if how == 'max' else v.mean(axis=(1, 3))


def prob_to_rgb(prob: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(prob, np.float32), 0.0, 1.0)
    xs = [s[0] for s in _PROB_STOPS]
    return np.stack([np.interp(p, xs, [s[1][ch] for s in _PROB_STOPS]) for ch in range(3)], axis=-1
                    ).round().astype(np.uint8)


def _draw_box(rgb: np.ndarray, r: float, c: float, half: int, colour: Sequence[int], thick: int = 2) -> None:
    h, w = rgb.shape[:2]
    r0, r1 = int(round(r)) - half, int(round(r)) + half
    c0, c1 = int(round(c)) - half, int(round(c)) + half
    for t in range(thick):
        ra, rb, ca, cb = r0 + t, r1 - t, c0 + t, c1 - t
        cs = slice(max(ca, 0), min(cb, w - 1) + 1)
        rs = slice(max(ra, 0), min(rb, h - 1) + 1)
        for rr in (ra, rb):
            if 0 <= rr < h:
                rgb[rr, cs] = colour
        for cc in (ca, cb):
            if 0 <= cc < w:
                rgb[rs, cc] = colour


def render_qc_overlay(result: Mapping[str, Any], k: int = 1) -> np.ndarray:
    """Raw grey + green mask contour / centreline + yellow (width / curvature) and red (verified sharp-flanked
    ``G_candidate`` discontinuity) hotspot boxes (the ``MAX_OVERLAY_MARKERS`` top-ranked per category),
    block-reduced by ``k``. Unresolved residual gaps (``G_unresolved_other``) are not drawn."""
    rgb = S3.gray_u8(_block_reduce(result['image'], k, 'mean'))
    mask = _block_reduce(result['mask'], k, 'max').astype(bool)
    skel = _block_reduce(result['skeleton'], k, 'max').astype(bool)
    rgb = S3.tint(rgb, S3.contour(mask), OVERLAY_COLOURS['contour'], 0.9)
    rgb = S3.tint(rgb, skel, OVERLAY_COLOURS['centreline'], 0.9)
    half = max(5, int(round(max(rgb.shape[:2]) / 160)))
    irr = result['irregularities']
    for cat in ('high_curvature_folding', 'focal_thickening', 'attenuation_thinning'):
        dual = [e for e in irr[cat]['hotspots'] if e['site_or_gap_class'] == 'M_dual']
        for e in dual[:MAX_OVERLAY_MARKERS]:
            _draw_box(rgb, e['r_px'] / k, e['c_px'] / k, half, OVERLAY_COLOURS['irregularity'])
    for e in irr['candidate_discontinuities']['hotspots'][:MAX_OVERLAY_MARKERS]:
        _draw_box(rgb, e['r_px'] / k, e['c_px'] / k, half + 2, OVERLAY_COLOURS['discontinuity'])
    return rgb


def _write_png_within_limit(path: Path, render, shape_hw: Sequence[int]) -> dict[str, Any]:
    """Render at the smallest block-reduction factor whose PNG has no side above ``PNG_MAX_SIDE`` and stays below
    ``PNG_MAX_BYTES``."""
    k = max(1, int(math.ceil(max(shape_hw) / PNG_MAX_SIDE)))
    while True:
        rgb = render(k)
        data = png_bytes_rgb(rgb)
        if len(data) <= PNG_MAX_BYTES or min(rgb.shape[:2]) <= 64:
            break
        k += 1
    info = write_png_rgb(path, rgb)
    info['downsample'] = int(k)
    return info


def write_frame_outputs(result: Mapping[str, Any], out_dir: Path, provenance: Mapping[str, Any] | None = None
                        ) -> dict[str, Any]:
    """Write ``prob_map.png``, ``prob_map.npz``, ``morphometry.json``, ``sites.csv``, ``irregularities.json`` and
    ``qc_overlay.png`` into ``out_dir``; returns the morphometry record (with the output inventory)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    shape = result['mask'].shape
    arrays = {'prob': np.asarray(result['prob'], np.float16), 'mask': np.asarray(result['mask'], bool),
              'skeleton': np.asarray(result['skeleton'], bool)}
    if result['ensemble_std'] is not None:
        arrays['ensemble_std'] = np.asarray(result['ensemble_std'], np.float16)
    np.savez_compressed(out / 'prob_map.npz', **arrays)
    prob_png = _write_png_within_limit(out / 'prob_map.png',
                                       lambda k: prob_to_rgb(_block_reduce(result['prob'], k, 'mean')), shape)
    qc_png = _write_png_within_limit(out / 'qc_overlay.png', lambda k: render_qc_overlay(result, k), shape)
    write_sites_csv(out / 'sites.csv', result['site_records'])
    morph = dict(result['morphometry'])
    morph['provenance'] = dict(provenance or {})
    morph['outputs'] = {'prob_map.png': prob_png, 'qc_overlay.png': dict(qc_png, legend=OVERLAY_LEGEND),
                        'prob_map.npz': {'arrays': sorted(arrays), 'prob_dtype': 'float16'},
                        'sites.csv': {'rows': len(result['site_records'])}, 'irregularities.json': {},
                        'morphometry.json': {}}
    for name, payload in (('irregularities.json', result['irregularities']), ('morphometry.json', morph)):
        (out / name).write_text(json.dumps(S3.json_safe(payload), indent=1, allow_nan=False) + '\n',
                                encoding='utf-8')
    return morph


def _mask_within(mask: np.ndarray, r: float, c: float, radius_px: float) -> bool:
    """True when ``mask`` holds a pixel within ``radius_px`` of ``(r, c)``."""
    h, w = mask.shape
    rad = int(math.ceil(radius_px))
    ri, ci = int(round(r)), int(round(c))
    r0, r1, c0, c1 = max(ri - rad, 0), min(ri + rad + 1, h), max(ci - rad, 0), min(ci + rad + 1, w)
    if r0 >= r1 or c0 >= c1:
        return False
    rr, cc = np.ogrid[r0:r1, c0:c1]
    return bool(np.any(mask[r0:r1, c0:c1] & ((rr - r) ** 2 + (cc - c) ** 2 <= radius_px ** 2)))


def _frame_gaps(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every classified gap of one frame result (``analyze_frame`` keeps them under ``gaps``); falls back to the
    gaps listed in the irregularity catalogue."""
    if result.get('gaps') is not None:
        return list(result['gaps'])
    cd = result['irregularities']['candidate_discontinuities']
    return [{'r_px': e['r_px'], 'c_px': e['c_px'], 'gap_class': e['site_or_gap_class'], 'sep_nm': e.get('sep_nm')}
            for e in (*cd['hotspots'], *cd.get('unresolved_other_gaps', ()), *cd['abstained_grazing_gaps'])]


def sbfsem_3d_discontinuity_crosscheck(results: Sequence[Mapping[str, Any]], px_nm: float,
                                       modality: str) -> dict[str, Any]:
    """Compare every sharp-flanked discontinuity (``G_candidate`` only) of slice ``z`` with slices ``z - 1`` and
    ``z + 1`` (SBF-SEM slice folder, slices as given, no registration).

    * ``multi_slice_gap``: a sharp, unresolved or grazing gap (``G_candidate`` / ``G_unresolved_other`` /
      ``G_grazing``) lies within 50 nm laterally on ``z - 1`` or ``z + 1``.
    * ``3d_bounded_opening``: an interior slice, no gap of any class within 50 nm on either neighbour and mask
      within 25 nm on both: a candidate focal opening closed above and below, for visual review.
    * ``single_slice_or_edge``: everything else, including a first / last slice without a matching neighbour gap.

    The primary ``counts`` / ``per_slice`` / ``gaps`` / ``n_sharp_discontinuities`` cover ``SHARP_GAP_CLASSES``
    only. ``unresolved_other_3d_crosscheck`` holds the same comparison for the residual ``G_unresolved_other`` gaps
    (``n_unresolved_discontinuities``): their endpoints did not pass the sharp dual-flank test, so they are listed
    apart and never called sharp-flanked (DEC-41e.3). Neighbour matching uses the same three gap classes in both
    blocks."""
    px = float(px_nm)
    classes = list(CROSSCHECK_CLASSES)
    matching = [*SHARP_GAP_CLASSES, *UNRESOLVED_GAP_CLASSES, 'G_grazing']
    base = {'classes': classes, 'gap_match_nm': CROSSCHECK_GAP_MATCH_NM, 'mask_radius_nm': CROSSCHECK_MASK_RADIUS_NM,
            'sharp_gap_classes': list(SHARP_GAP_CLASSES), 'matching_gap_classes': matching}
    unres_base = {'classes': classes, 'gap_match_nm': CROSSCHECK_GAP_MATCH_NM,
                  'mask_radius_nm': CROSSCHECK_MASK_RADIUS_NM, 'target_gap_classes': list(UNRESOLVED_GAP_CLASSES),
                  'matching_gap_classes': matching}

    def unavailable(reason: str) -> dict[str, Any]:
        return dict(base, available=False, reason=reason,
                    unresolved_other_3d_crosscheck=dict(unres_base, available=False, reason=reason,
                                                        note=UNRESOLVED_CROSSCHECK_NOTE))

    if modality != 'sbfsem':
        return unavailable('sbfsem_slice_folder_only')
    if len(results) < 2 or len({r['mask'].shape for r in results}) != 1:
        return unavailable('needs_two_or_more_slices_of_one_shape')
    frame_gaps = [_frame_gaps(r) for r in results]
    last = len(results) - 1
    tol_px = CROSSCHECK_GAP_MATCH_NM / px
    rad_px = CROSSCHECK_MASK_RADIUS_NM / px

    def near(z: int, r: float, c: float, wanted: Sequence[str] | None) -> bool:
        return any(math.hypot(g['r_px'] - r, g['c_px'] - c) <= tol_px
                   for g in frame_gaps[z] if wanted is None or g['gap_class'] in wanted)

    def crosscheck(targets: Sequence[str], count_key: str) -> dict[str, Any]:
        total = {k: 0 for k in classes}
        per_slice, rows = [], []
        for z, res in enumerate(results):
            counts = {k: 0 for k in classes}
            nbrs = [j for j in (z - 1, z + 1) if 0 <= j <= last]
            for g in frame_gaps[z]:
                if g['gap_class'] not in targets:
                    continue
                r, c = float(g['r_px']), float(g['c_px'])
                if any(near(j, r, c, matching) for j in nbrs):
                    cls = classes[1]
                elif (len(nbrs) == 2 and not any(near(j, r, c, None) for j in nbrs)
                      and all(_mask_within(np.asarray(results[j]['mask'], bool), r, c, rad_px) for j in nbrs)):
                    cls = classes[0]
                else:
                    cls = classes[2]
                counts[cls] += 1
                total[cls] += 1
                rows.append({'frame_id': res['frame_id'], 'slice_index': z, 'r_px': r, 'c_px': c, 'x_nm': c * px,
                             'y_nm': r * px, 'gap_class': g['gap_class'], 'sep_nm': g.get('sep_nm'),
                             'crosscheck_class': cls, 'neighbour_slices_checked': nbrs})
            per_slice.append({'frame_id': res['frame_id'], 'slice_index': z,
                              'position': 'interior' if 0 < z < last else 'boundary',
                              count_key: int(sum(counts.values())), 'counts': counts})
        return {'available': True, 'n_slices': len(results), count_key: len(rows), 'counts': total,
                'per_slice': per_slice, 'gaps': rows}

    unresolved = dict(unres_base, **crosscheck(UNRESOLVED_GAP_CLASSES, 'n_unresolved_discontinuities'),
                      note=UNRESOLVED_CROSSCHECK_NOTE)
    return dict(base, **crosscheck(SHARP_GAP_CLASSES, 'n_sharp_discontinuities'),
                unresolved_other_3d_crosscheck=unresolved,
                note='slices are compared as given (no registration, lateral match only); the primary block holds '
                     'G_candidate gaps only; every class is a candidate for visual review, never a confirmed pore '
                     'or break')


def stack_summary(results: Sequence[Mapping[str, Any]], px_nm: float, modality: str,
                  *, slice_order: str = 'lexicographic file name') -> dict[str, Any]:
    """Z-stack summary over the per-slice results: one row per slice, pooled apparent widths and, when every slice
    has the same shape, the inter-slice mask IoU (qualitative continuity QC only)."""
    rows = []
    for r in results:
        m = r['morphometry']
        rows.append({'frame_id': r['frame_id'], 'n_sites': m['sites']['n_sites'],
                     'mask_area_frac': m['segmentation']['mask_area_frac'],
                     'centerline_length_um': m['segmentation']['centerline_length_um'],
                     'tau_densa_median_nm': m['tau_densa']['median_nm'],
                     'tau_densa_descriptive_median_nm': m['tau_densa']['descriptive_median_nm'],
                     'tau_rail_median_nm': m['tau_rail']['median_nm'],
                     'sharp_M_dual_frac': m['regime_breakdown']['sharp_M_dual_frac'],
                     'grazing_frac': m['regime_breakdown']['grazing_frac'],
                     'C_lo': m['continuity']['C_lo'], 'C_hi': m['continuity']['C_hi'],
                     'fragmentation_per_10um': m['continuity']['fragmentation_per_10um'],
                     'uncertainty_centerline_mean': (m['uncertainty']['centerline'] or {}).get('mean'),
                     'irregularity_counts': m['irregularity_counts'],
                     'split_paired_site_frac': m['dual_lamina_topology']['split_paired_site_frac'],
                     'n_junctions': m['dual_lamina_topology']['fusion_bifurcation_junctions']['n_junctions']})
    pooled = [s for r in results for s in r['site_records']]
    shapes = {r['mask'].shape for r in results}
    iou = S3.inter_slice_iou(np.stack([r['mask'] for r in results])) if len(shapes) == 1 and len(results) > 1 else None
    return {'schema': SCHEMA, 'schema_addendum': SCHEMA_ADDENDUM, 'modality': modality,
            'pixel_size_nm': float(px_nm), 'is_measurable_pitch': bool(float(px_nm) <= MEASURABLE_PITCH_PX_NM),
            'measurement_tier': measurement_tier(px_nm), 'n_slices': len(results),
            'slice_order': slice_order, 'per_slice': rows,
            'pooled': {'n_sites': len(pooled), 'tau_densa': _tau_block(pooled, 'tau_densa_nm', px_nm),
                       'tau_rail': _tau_block(pooled, 'tau_rail_nm', px_nm)},
            'inter_slice_mask_iou': iou,
            'sbfsem_3d_discontinuity_crosscheck': sbfsem_3d_discontinuity_crosscheck(results, px_nm, modality),
            'inter_slice_note': 'slices are compared as given (no registration here); qualitative continuity QC only',
            'claim_ceiling': CA.DEC39_CLAIM_CEILING, 'claim_notes': list(CLAIM_NOTES), 'attribution': ATTRIBUTION}


# ================================================================================================ CLI ==
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog='bm_1_11_predict_morphometry.py',
        description=(
            'Segment the basement membrane and measure apparent in-plane width, '
            'continuity and candidate interruptions in a micrograph or a folder '
            'of slices. Measurements do not establish physical membrane thickness.'
        ))
    ap.add_argument('--image', required=True,
                    help='input .nxs / .tif / .tiff / .png / .npy image, 3D (Z, H, W) TIFF/NPY stack, '
                         'or a single-pitch folder of slices')
    ap.add_argument('--px-nm', required=True, type=float, help='pixel size in nm (e.g. 5.510343 or 7.0)')
    ap.add_argument('--modality', choices=MODALITIES, default='tem')
    ap.add_argument('--checkpoint', default=None, help='.pt checkpoint or a folder of *.pt (needs PyTorch)')
    ap.add_argument('--logits', default=None, help='precomputed .npy / .npz logits (CPU path, no PyTorch)')
    ap.add_argument('--probs-input', action='store_true', help='--logits holds probabilities, not logits')
    ap.add_argument('--threshold', type=float, default=None,
                    help='logit threshold (default: frozen cutoff of the modality)')
    ap.add_argument('--archetype-model', default=None, help='optional JSON model for structural archetype projection')
    ap.add_argument('--frame-id', default=None, help='frame identifier (default: input stem)')
    ap.add_argument('--device', default='auto', help='auto / cpu / cuda (only with --checkpoint)')
    ap.add_argument('--max-sites', type=int, default=DEFAULT_MAX_SITES,
                    help='site cap per image (default: the frozen 1500); raise it for long centrelines')
    ap.add_argument('--out', required=True, help='output folder')
    return ap


def run(image: str | os.PathLike, px_nm: float, out: str | os.PathLike, *, modality: str = 'tem',
        checkpoint: str | os.PathLike | None = None, logits: str | os.PathLike | None = None,
        probs_input: bool = False, threshold: float | None = None,
        archetype_model: str | os.PathLike | None = None, frame_id: str | None = None,
        device: str = 'auto', max_sites: int = DEFAULT_MAX_SITES) -> dict[str, Any]:
    """Programmatic entry point of the CLI. Returns ``{'frames': [morphometry, ...], 'site_records': [...],
    'stack': summary | None, 'out': folder}``. Precomputed ``logits`` take precedence over ``checkpoint``."""
    if logits is None and checkpoint is None:
        raise ValueError('give --logits (CPU path) and / or --checkpoint (model inference)')
    if probs_input and logits is None:
        raise ValueError('--probs-input needs --logits')
    if int(max_sites) < 1:
        raise ValueError(f'--max-sites must be >= 1, got {max_sites!r}')
    image, out = Path(image), Path(out)
    is_dir_stack = image.is_dir()
    if is_dir_stack:
        files = list_slice_images(image)
        entries: list[tuple[Path, str, np.ndarray | None, str | None]] = [(p, p.stem, None, None) for p in files]
        is_stack = True
        slice_order = 'lexicographic file name'
        vol_sha = None
    else:
        if not image.is_file():
            raise FileNotFoundError(f'image {image.name} does not exist')
        frames, is_volume = read_image_frames(image)
        vol_sha = sha256_file(image)
        if is_volume:
            entries = [(image, f'slice_{z:04d}', img_z, vol_sha) for z, img_z in enumerate(frames)]
            is_stack = True
            slice_order = 'volume z-axis order'
        else:
            entries = [(image, image.stem, frames[0], vol_sha)]
            is_stack = False
            slice_order = 'lexicographic file name'
    arch = None
    arch_prov = None
    if archetype_model is not None:
        ap = Path(archetype_model)
        arch = json.loads(ap.read_text(encoding='utf-8'))
        arch_prov = {'name': ap.name, 'sha256': sha256_file(ap)}

    ensemble = None
    logit_path = Path(logits) if logits is not None else None
    if logit_path is not None:
        if logit_path.is_dir():
            if not is_stack:
                raise ValueError('a --logits folder needs a slice folder or 3D stack as --image')
            pred_prov = {'mode': 'precomputed', 'source': logit_path.name, 'layout': 'per-slice files'}
        else:
            n_z = prediction_stack_len(logit_path, probs_input=probs_input)
            if is_stack and n_z is not None and n_z != len(entries):
                raise ValueError(f'{logit_path.name} holds {n_z} slices but the input holds {len(entries)} slices')
            if is_stack and n_z is None and len(entries) != 1:
                raise ValueError('a multi-slice input needs a (Z, H, W) prediction or a --logits folder')
            pred_prov = {'mode': 'precomputed', 'source': logit_path.name, 'sha256': sha256_file(logit_path),
                         'layout': '2D' if n_z is None else '(Z, H, W)'}
        pred_prov['probs_input'] = bool(probs_input)
        pred_prov['torch_imported'] = False
        if checkpoint is not None:
            pred_prov['checkpoint_ignored'] = 'precomputed --logits take precedence over --checkpoint'
    else:
        ensemble = CheckpointEnsemble(Path(checkpoint), modality=modality, device=device)
        pred_prov = ensemble.provenance()

    results = []
    for i, (path, stem, preloaded, pre_sha) in enumerate(entries):
        fid = stem if (is_stack or frame_id is None) else str(frame_id)
        if is_stack and frame_id is not None:
            fid = f'{frame_id}_{stem}'
        img = read_image_gray(path) if preloaded is None else preloaded
        if ensemble is not None:
            pred = ensemble.predict(img, px_nm)
        elif logit_path.is_dir():
            pred = load_prediction(_slice_prediction_path(logit_path, stem), probs_input=probs_input)
        else:
            pred = load_prediction(logit_path, probs_input=probs_input, index=i if is_stack else None)
        res = analyze_frame(img, px_nm, pred, modality=modality, threshold=threshold, frame_id=fid,
                            archetype_model=arch, max_sites=max_sites)
        img_sha = pre_sha if pre_sha is not None else sha256_file(path)
        prov = {'image': {'name': path.name, 'sha256': img_sha}, 'prediction': pred_prov,
                'archetype_model': arch_prov, 'slice_index': i if is_stack else None}
        res['morphometry'] = write_frame_outputs(res, out / stem if is_stack else out, prov)
        results.append(res)

    stack = None
    if is_stack:
        stack = stack_summary(results, px_nm, modality, slice_order=slice_order)
        if is_dir_stack:
            stack['provenance'] = {'folder': image.name, 'prediction': pred_prov, 'archetype_model': arch_prov,
                                   'slices': [e[0].name for e in entries]}
        else:
            stack['provenance'] = {'file': image.name, 'sha256': vol_sha, 'prediction': pred_prov,
                                   'archetype_model': arch_prov, 'slices': [e[1] for e in entries]}
        out.mkdir(parents=True, exist_ok=True)
        (out / 'morphometry_stack.json').write_text(
            json.dumps(S3.json_safe(stack), indent=1, allow_nan=False) + '\n', encoding='utf-8')
    return {'frames': [r['morphometry'] for r in results],
            'site_records': [s for r in results for s in r['site_records']], 'stack': stack, 'out': out}


def _nm_text(block: Mapping[str, Any], key: str) -> str:
    """A width for the console line: the value in nm, or why there is none."""
    v = _f(block.get(key))
    if v is not None:
        return f'{v:.4g} nm'
    return LOW_MAG_STATUS if block.get('status') == LOW_MAG_STATUS else 'n/a'


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        rep = run(args.image, args.px_nm, args.out, modality=args.modality, checkpoint=args.checkpoint,
                  logits=args.logits, probs_input=args.probs_input, threshold=args.threshold,
                  archetype_model=args.archetype_model, frame_id=args.frame_id, device=args.device,
                  max_sites=args.max_sites)
    except (ValueError, KeyError, IndexError, FileNotFoundError, RuntimeError) as exc:
        raise SystemExit(f'bm_1_11_predict_morphometry: {exc}') from exc
    for m in rep['frames']:
        td, c, dl = m['tau_densa'], m['continuity'], m['dual_lamina_topology']
        un = td['unfiltered_dual_plus_grazing']
        print(f'{m["frame_id"]}: {m["sites"]["n_sites"]} sites | {m["measurement_tier"]} | apparent tau_densa '
              f'median: M_dual {_nm_text(td, "descriptive_median_nm")} (n = {td["n_sites"]}), M_dual + M_grazing '
              f'{_nm_text(un, "median_nm")} (n = {un["n_sites"]}) | C = [{c["C_lo"]}, {c["C_hi"]}] | split-paired '
              f'sites {dl["n_split_paired_sites"]} / {dl["n_sites"]} | hotspots {m["irregularity_counts"]}')
    print(f'wrote {Path(rep["out"]).name}/ ({len(rep["frames"])} frame(s)); {CA.DEC39_CLAIM_CEILING}')
    return 0
