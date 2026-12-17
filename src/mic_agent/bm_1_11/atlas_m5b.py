# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""DEC-41e v1.1 Phase B (E2, RD-M5b): 41-image specimen atlas helpers and Level-3 confounder-audited eigenmodes.

Library half of ``scripts/bm_1_11_e2_atlas.py``. Original NumPy / SciPy code (MIT). Importing this module pulls in
only the standard library, ``numpy``, ``scipy.special.logsumexp`` and the MIT sibling modules ``bio_morph_dec41d``
(``bio``), ``correspondence_audit`` (``CA``) and ``morphometry_cli`` (``MC``; its ``sbfsem_3d`` import is reused as
``S3``). No ``torch`` / ``transformers`` / ``vfm_lora`` / ``sklearn`` / ``PIL`` import at module level; the image
decoder is ``MC.read_image_gray`` (stdlib PNG reader first).

What is here
------------
* ``load_verified_split`` / ``verify_legal_frames_only`` / ``AtlasReadLedger``: the read ledger guard. The legal TEM
  pool is exactly ``dev_cv`` (8) + ``rd_m2_unlabelled_pool`` (26) = 34 frames of ``split_1_11_v1.json``. Any frame
  of ``reserved_prospective_pool`` (8), ``fold_locked_unlabelled`` (3) or ``detection_only_reviewed_tem``
  (``Os80_IIb_05``) raises ``PermissionError`` before a byte is read.
* ``fit_level3_eigenmodes``: PCA (SVD, deterministic sign) + a pure NumPy / SciPy full-covariance Gaussian mixture
  (EM, ``K`` in 3..5 by lowest BIC) on the 7 standardised physical features of the high-magnification TEM sites
  (``<= 7.35 nm/px``). ``ensemble_std`` and every other QA covariate stay outside the feature vector (Anti-Confounder
  Fix #2) and are audited as covariates (``ensemble_std`` itself is a continuous covariate of both the TEM and the
  SBF-SEM audit, DEC-41e.3). Low-magnification sites (``> 7.35 nm/px``; the legal frames start at
  ``12.13 nm/px``) are counted in ``low_mag_ood`` and never projected. The SBF-SEM slices get their own 9-feature
  model (the 7 features plus ``z_persistence_slices`` and ``log1p_lateral_z_drift_nm``).
* ``confounder_falsification_matrix``: continuous PC scores, the discrete GMM cluster and the 3-class
  ``ultrastructure_class`` against every imaging / cohort covariate, with ``bio.anova_eta_squared``,
  ``bio.pearson_r2`` and ``bio.cramers_v_bias_corrected``. Label: ``CONFOUNDER_WEAK`` iff ``max V < 0.25`` and
  ``max eta^2 < 0.10``, else ``CONFOUNDER_TRACKED``.
* Atlas aggregation: one flat row per image (``atlas_frames.csv``), the resolution-stratified specimen summary and
  the four-bucket irregularity catalogue. Sharp-flanked focal discontinuities are ``G_candidate`` gaps only; the
  residual ``G_unresolved_other`` gaps have their own bucket and their own 3D cross-check block (DEC-41e.3).
* ``AtlasReadLedger.note_derived``: every consumed logit cache is hashed (SHA-256) and, where the inference manifest
  holds a digest, compared with it before the cache is opened (DEC-41e.3).

Claim ceiling (DEC-39, unconditional): apparent 2D width (apparent in-plane width per SBF-SEM slice), one human lung
specimen (``Os80_IIb``); clusters are exploratory descriptions of the measured features, not tissue classes.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from scipy.special import logsumexp

from . import bio_morph_dec41d as bio
from . import correspondence_audit as CA
from . import morphometry_cli as MC

S3 = MC.S3

# ================================================================================================ constants ==
SCHEMA = 'dec41e_e2_atlas_m5b_v1'
DECISIONS = ('DEC-41e', 'DEC-41e.1', 'DEC-41e.2', 'DEC-41e.3')
FRAME_PREFIX = 'Os80_IIb_'


def _ids(nums: Iterable[int]) -> tuple[str, ...]:
    return tuple(f'{FRAME_PREFIX}{int(i):02d}' for i in nums)


LEGAL_DEV_CV = _ids((11, 17, 26, 28, 38, 39, 44, 46))
LEGAL_POOL26 = _ids((1, 2, 6, 7, 8, 10, 12, 13, 14, 15, 16, 18, 21, 22, 23, 24, 29, 31, 32, 33, 35, 40, 41, 42, 43,
                     45))
LEGAL_TEM = tuple(sorted(LEGAL_DEV_CV + LEGAL_POOL26))
RESERVED_FRAMES = _ids((3, 4, 9, 25, 27, 30, 34, 36))
FOLD_LOCKED_FRAMES = _ids((19, 20, 37))
DETECTION_ONLY_FRAMES = _ids((5,))
SBFSEM_FRAMES = tuple(S3.SBF_FRAMES)
N_LEGAL_TEM = 34
ROLE_DEV = 'dev_cv'
ROLE_POOL = 'rd_m2_unlabelled_pool'
ROLE_SBF = 'sbfsem_part_b'

HIGH_MAG_MAX_PX_NM = MC.MEASURABLE_PITCH_PX_NM          # 7.35
LOW_MAG_MIN_LEGAL_PX_NM = 12.13                         # smallest low-magnification tier of the legal frames
PHYS_FEATURES_TEM = ('log_tau_densa_nm', 'log1p_flank_asymmetry_nm', 'lamina_rara_contrast',
                     'paired_band_proximity', 'log1p_curvature_rad_per_um', 'normalized_contrast',
                     'log1p_continuity_run_nm')
Z_FEATURES = ('z_persistence_slices', 'log1p_lateral_z_drift_nm')
PHYS_FEATURES_SBFSEM_3D = (*PHYS_FEATURES_TEM, *Z_FEATURES)
# feature -> (raw source name, record group, transform)
FEATURE_SOURCES = {
    'log_tau_densa_nm': ('tau_densa_nm', 'physical_features', 'log_floor_1nm'),
    'log1p_flank_asymmetry_nm': ('flank_asymmetry_nm', 'physical_features', 'log1p'),
    'lamina_rara_contrast': ('lamina_rara_contrast', 'physical_features', 'identity'),
    'paired_band_proximity': ('paired_band_proximity', 'physical_features', 'identity'),
    'log1p_curvature_rad_per_um': ('curvature_rad_per_um', 'physical_features', 'log1p'),
    'normalized_contrast': ('normalized_contrast', 'physical_features', 'identity'),
    'log1p_continuity_run_nm': ('continuity_run_nm', 'physical_features', 'log1p'),
    'z_persistence_slices': ('z_persistence_slices', 'physical_features_3d', 'identity'),
    'log1p_lateral_z_drift_nm': ('lateral_z_drift_nm', 'physical_features_3d', 'log1p'),
}
EXCLUDED_FROM_FEATURES = ('ensemble_std', 'within_fold_3seed_std', 'cross_fold_12ckpt_std')
SITE_CLASSES = (*bio.UNFILTERED_SITE_CLASSES, 'M_single')        # same set as MC.ULTRA_BM_SITE_CLASSES
GMM_KS = (3, 4, 5)
GMM_SEED = 42
GMM_REG_COVAR = 1e-5
GMM_MAX_ITER = 300
GMM_TOL = 1e-5
GMM_MIN_SITES_PER_K = 20
PCA_EVR_TARGET = 0.90
N_AUDIT_PCS = 3
CONFOUNDER_V_MAX = 0.25
CONFOUNDER_ETA2_MAX = 0.10
WEAK, TRACKED, NOT_AUDITED = 'CONFOUNDER_WEAK', 'CONFOUNDER_TRACKED', 'NOT_AUDITED'
COV_CATEGORICAL = ('tier', 'frame_id')
COV_CONTINUOUS = ('pixel_size_nm', 'frame_mad', 'frame_median', 'tangent_angle_0_180_deg', 'border_distance_nm',
                  'ensemble_std', 'within_fold_3seed_std', 'cross_fold_12ckpt_std')
COV_SBFSEM_CATEGORICAL = ('frame_id',)
COV_SBFSEM_CONTINUOUS = ('slice_index', 'registration_shift_norm_px', 'frame_mad', 'frame_median',
                         'tangent_angle_0_180_deg', 'border_distance_nm', 'ensemble_std', 'within_fold_3seed_std')
ENSEMBLE_STD_COVARIATE_NOTE = (
    'ensemble_std is the per-site probability spread of the prediction that made the mask (MC QA covariate). In the '
    'E2 atlas it is the 3-seed out-of-fold spread on dev CV frames, the 12-checkpoint cross-fold spread on pool '
    'frames and the 3-seed Part B spread on SBF-SEM slices, so on TEM it mixes two estimators and on SBF-SEM it '
    'equals within_fold_3seed_std; it is audited as its own covariate and never enters the PCA / GMM features')
ANGLE_COVARIATES = ('tangent_angle_0_180_deg',)
ANGLE_BIN_DEG = 30.0
N_QUANTILE_BINS = 5
MAX_UNIQUE_AS_CATEGORY = 10
Z_TOL_NM = S3.Z_MATCH_NM                                # 50 nm
Z_PITCHES_NM = tuple(S3.Z_PITCHES_NM)                   # (50, 70)
MAX_SITES = {'tem': MC.DEFAULT_MAX_SITES, 'sbfsem': 20000}
MAX_SITES_NOTE = ('TEM keeps the frozen cap of 1500 sites per frame (CA.measure_mask_morphometry default); SBF-SEM '
                  'uses 20000 so that the ~125 um centreline of a slice keeps the 10 nm arc step and the curvature '
                  'helper finds neighbours within 50 nm')
TOP_CROPS = 12
CROP_KINDS = ('sharp_flanked_focal_discontinuity', 'attenuation_thinning', 'focal_thickening',
              'high_curvature_folding')
CROP_MODALITY_QUOTA = (('tem', 8), ('sbfsem', 4))
MAX_LISTED = 60
CAVEATS = (
    'single human lung specimen Os80_IIb (CC-BY-4.0); every image is a development image, the 26 pool frames are '
    'unlabelled and non-strictly-fresh; nothing here is a held-out or fresh result',
    'apparent 2D width only (apparent in-plane width per SBF-SEM slice); never physical thickness truth (DEC-39)',
    'eigenmodes and clusters are exploratory descriptions of the measured features; a cluster is not a tissue class',
    'hotspots and discontinuities are ranked candidates for visual review, never confirmed pores or breaks',
    'low-magnification frames (> 10 nm/px) carry detection, macro-continuity and coarse dual-lamina topology only; '
    'their sub-lamina widths and ultrastructure classes are abstained (null)')


# ================================================================================================ small helpers ==
def _f(v: Any) -> float | None:
    return bio._f(v)


def _nan(v: Any) -> float:
    x = _f(v)
    return math.nan if x is None else x


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return MC.sha256_file(Path(path))


def json_dumps(obj: Any) -> str:
    """Strict JSON text (``allow_nan=False``) of the ``S3.json_safe`` form of ``obj``."""
    return json.dumps(S3.json_safe(obj), indent=1, allow_nan=False) + '\n'


def write_json_with_sidecar(path: Path, obj: Any) -> dict[str, Any]:
    """Write ``path`` and ``<stem>.sha256`` (``<hex>  <name>\\n``, the format of ``split_1_11_v1.sha256``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json_dumps(obj).encode('utf-8')
    path.write_bytes(data)
    digest = sha256_bytes(data)
    path.with_suffix('.sha256').write_text(f'{digest}  {path.name}\n', encoding='utf-8')
    return {'name': path.name, 'sha256': digest, 'bytes': len(data), 'sidecar': path.with_suffix('.sha256').name}


def dist_stats(vals: Any) -> dict[str, Any]:
    """``n`` / mean / median / q25 / q75 / IQR / p10 / p90 over the finite values (all ``None`` when empty)."""
    v = bio._finite(vals)
    out = MC._dist_stats(v)
    p10, p90 = ((float(t) for t in np.percentile(v, (10, 90))) if v.size else (None, None))
    return dict(out, p10=p10, p90=p90)


# ================================================================================================ read ledger ==
def load_verified_split(split_path: Path, sha_path: Path | None = None) -> tuple[dict[str, Any], str]:
    """``split_1_11_v1.json`` verified byte-for-byte against its ``.sha256`` sidecar. Returns ``(split, sha256)``."""
    split_path = Path(split_path)
    sha_path = split_path.with_suffix('.sha256') if sha_path is None else Path(sha_path)
    payload = split_path.read_bytes()
    digest = sha256_bytes(payload)
    want = sha_path.read_text(encoding='utf-8')
    if want != f'{digest}  {split_path.name}\n':
        raise ValueError(f'{split_path.name}: SHA-256 {digest} does not match the frozen sidecar {sha_path.name}')
    return json.loads(payload), digest


def split_pools(split: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
    """The five TEM pools of the split, checked against the DEC-41e frame lists hard-coded in this module."""
    pools = {
        ROLE_DEV: tuple(sorted({f for v in split['tem_cv_folds'].values() for f in v['val']})),
        ROLE_POOL: tuple(sorted(split['rd_m2_unlabelled_pool']['frames'])),
        'reserved_prospective_pool': tuple(sorted(split['reserved_prospective_pool']['frames'])),
        'fold_locked_unlabelled': tuple(sorted(split['fold_locked_unlabelled'])),
        'detection_only_reviewed_tem': tuple(sorted(split['detection_only_reviewed_tem']))}
    expected = {ROLE_DEV: LEGAL_DEV_CV, ROLE_POOL: LEGAL_POOL26, 'reserved_prospective_pool': RESERVED_FRAMES,
                'fold_locked_unlabelled': FOLD_LOCKED_FRAMES, 'detection_only_reviewed_tem': DETECTION_ONLY_FRAMES}
    for name, want in expected.items():
        if pools[name] != tuple(sorted(want)):
            raise ValueError(f'split pool {name} = {list(pools[name])} differs from the DEC-41e ledger '
                             f'{sorted(want)}')
    legal = set(pools[ROLE_DEV]) | set(pools[ROLE_POOL])
    if len(pools[ROLE_DEV]) != 8 or len(pools[ROLE_POOL]) != 26 or len(legal) != N_LEGAL_TEM:
        raise ValueError('legal TEM pool must be exactly 8 dev CV + 26 unlabelled pool = 34 frames')
    for name in ('reserved_prospective_pool', 'fold_locked_unlabelled', 'detection_only_reviewed_tem'):
        if legal & set(pools[name]):
            raise ValueError(f'legal TEM pool overlaps {name}: {sorted(legal & set(pools[name]))}')
    return pools


def frame_role(fid: str, pools: Mapping[str, Sequence[str]]) -> str:
    """Role of one frame id; ``PermissionError`` for every frame outside the 34 legal TEM + 7 SBF-SEM images."""
    fid = str(fid)
    if fid in pools['reserved_prospective_pool']:
        raise PermissionError(f'DEC-41e read ledger: refusing {fid} (reserved_prospective_pool, sealed)')
    if fid in pools['fold_locked_unlabelled']:
        raise PermissionError(f'DEC-41e read ledger: refusing {fid} (fold_locked_unlabelled)')
    if fid in pools['detection_only_reviewed_tem']:
        raise PermissionError(f'DEC-41e read ledger: refusing {fid} (detection_only_reviewed_tem)')
    if fid in pools[ROLE_DEV]:
        return ROLE_DEV
    if fid in pools[ROLE_POOL]:
        return ROLE_POOL
    if fid in SBFSEM_FRAMES:
        return ROLE_SBF
    raise PermissionError(f'DEC-41e read ledger: refusing {fid} (not one of the 34 legal TEM / 7 SBF-SEM images)')


def verify_legal_frames_only(frame_ids: Iterable[str], split: Mapping[str, Any]) -> dict[str, Any]:
    """Check a list of TEM frame ids against the split before anything is opened.

    The split pools must equal the DEC-41e lists (8 dev CV + 26 unlabelled pool = 34 legal TEM frames). A requested
    frame of ``reserved_prospective_pool``, ``fold_locked_unlabelled`` or ``detection_only_reviewed_tem``, or any
    other id outside the 34 legal frames (SBF-SEM ids included: this guard is for TEM lists), raises
    ``PermissionError``. Returns the legal pool, the role of every requested frame and an empty violation record."""
    pools = split_pools(split)
    requested = [str(f) for f in frame_ids]
    if len(set(requested)) != len(requested):
        raise ValueError('duplicate frame id in the request')
    roles = {}
    for fid in requested:
        role = frame_role(fid, pools)
        if role == ROLE_SBF:
            raise PermissionError(f'DEC-41e read ledger: {fid} is not a TEM frame')
        roles[fid] = role
    return {'legal_tem_frames': sorted(set(pools[ROLE_DEV]) | set(pools[ROLE_POOL])), 'n_legal_tem_frames': N_LEGAL_TEM,
            'dev_cv': list(pools[ROLE_DEV]), 'rd_m2_unlabelled_pool': list(pools[ROLE_POOL]),
            'prohibited': {k: list(pools[k]) for k in ('reserved_prospective_pool', 'fold_locked_unlabelled',
                                                       'detection_only_reviewed_tem')},
            'requested': requested, 'roles': roles, 'n_requested': len(requested),
            'reserved_frames_requested': [], 'fold_locked_frames_requested': [], 'os80_iib_05_requested': False}


class AtlasReadLedger:
    """Every frame-derived file of the E2 atlas goes through this object.

    ``read_image`` decodes one grey PNG after the frame id passed ``frame_role`` and the payload SHA-256 equalled the
    manifest value; ``note_derived`` hashes and records a logit cache that belongs to a frame (same guard) and
    compares the digest with the expected one when given. ``report`` returns the ``read_ledger`` block and raises
    ``PermissionError`` if a prohibited frame was ever recorded."""

    def __init__(self, split: Mapping[str, Any], repo: Path | None = None) -> None:
        self.pools = split_pools(split)
        self.repo = Path(repo).resolve() if repo is not None else None
        self.images: dict[str, dict[str, Any]] = {}
        self.derived: dict[str, list[dict[str, Any]]] = {}
        self.refused: list[str] = []

    def _rel(self, path: Path) -> str:
        p = Path(path)
        if self.repo is not None:
            try:
                return p.resolve().relative_to(self.repo).as_posix()
            except ValueError:
                pass
        return p.name

    def check(self, fid: str) -> str:
        try:
            return frame_role(fid, self.pools)
        except PermissionError:
            self.refused.append(str(fid))
            raise

    def _check_path(self, fid: str, path: Path, shared: bool = False) -> None:
        stem = Path(path).name
        banned = [b for b in (*self.pools['reserved_prospective_pool'], *self.pools['fold_locked_unlabelled'],
                              *self.pools['detection_only_reviewed_tem']) if stem.startswith(b)]
        if banned or not (shared or stem.startswith(str(fid))):
            self.refused.append(f'{fid}:{stem}')
            raise PermissionError(f'DEC-41e read ledger: file {stem} does not belong to the legal frame {fid}')

    def read_image(self, fid: str, path: Path, expected_sha256: str | None) -> np.ndarray:
        """2D float32 grey image of a legal frame; the payload SHA-256 must equal ``expected_sha256``."""
        role = self.check(fid)
        self._check_path(fid, path)
        if not expected_sha256:
            raise PermissionError(f'{fid}: a grey image is decoded only with its manifest image_sha256')
        got = sha256_file(Path(path))
        if got != expected_sha256:
            raise ValueError(f'{fid}: payload sha256 {got} != manifest {expected_sha256}')
        img = MC.read_image_gray(Path(path))
        rec = self.images.setdefault(fid, {'path': self._rel(path), 'role': role, 'sha256': got,
                                           'expected_sha256': expected_sha256, 'verified': True, 'n_reads': 0})
        rec['n_reads'] += 1
        return img

    def note_derived(self, fid: str, path: Path, kind: str, *, expected_sha256: str | None = None,
                     require_hash: bool = False, shared: bool = False) -> str:
        """Hash and record a frame-derived file (cached logits) before it is opened; the frame must be legal.

        The file must exist; its payload SHA-256 is always computed and stored. With ``expected_sha256`` (the digest
        of the inference manifest) a different payload raises ``ValueError`` and nothing is recorded.
        ``require_hash`` makes a missing ``expected_sha256`` an error. ``shared`` is for one file that holds
        several legal frames (the SBF-SEM seed-mean stack): its name need not start with the frame id, while a name
        of a prohibited frame is still refused. Returns the payload SHA-256."""
        self.check(fid)
        self._check_path(fid, path, shared=shared)
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f'{fid}: derived file {path.name} does not exist')
        if require_hash and not expected_sha256:
            raise ValueError(f'{fid}: derived file {path.name} needs an expected SHA-256')
        got = sha256_file(path)
        if expected_sha256 and got != expected_sha256:
            raise ValueError(f'{fid}: derived file {path.name} sha256 {got} != expected {expected_sha256}')
        rows = self.derived.setdefault(fid, [])
        rec = {'path': self._rel(path), 'kind': str(kind), 'sha256': got, 'expected_sha256': expected_sha256,
               'verified_against_manifest': bool(expected_sha256 and got == expected_sha256)}
        if rec not in rows:
            rows.append(rec)
        return got

    def report(self) -> dict[str, Any]:
        touched = set(self.images) | set(self.derived)
        reserved = sorted(touched & set(self.pools['reserved_prospective_pool']))
        locked = sorted(touched & set(self.pools['fold_locked_unlabelled']))
        det = sorted(touched & set(self.pools['detection_only_reviewed_tem']))
        legal = set(self.pools[ROLE_DEV]) | set(self.pools[ROLE_POOL]) | set(SBFSEM_FRAMES)
        stray = sorted(touched - legal)
        if reserved or locked or det or stray:
            raise PermissionError(f'DEC-41e read ledger violated: reserved {reserved}, fold-locked {locked}, '
                                  f'detection-only {det}, other {stray}')
        if not all(r['verified'] and r['sha256'] == r['expected_sha256'] for r in self.images.values()):
            raise PermissionError('DEC-41e read ledger: an image was decoded without SHA-256 verification')
        return {
            'frames_read': sorted(self.images), 'n_frames_read': len(self.images),
            'tem_frames_read': sorted(f for f in self.images if f not in SBFSEM_FRAMES),
            'dev_cv_frames_read': sorted(set(self.images) & set(self.pools[ROLE_DEV])),
            'rd_m2_unlabelled_pool_frames_read': sorted(set(self.images) & set(self.pools[ROLE_POOL])),
            'sbfsem_frames_read': sorted(set(self.images) & set(SBFSEM_FRAMES)),
            'reserved_frames_read': reserved, 'n_reserved_frames_read': len(reserved),
            'fold_locked_frames_read': locked, 'os80_iib_05_read': bool(det),
            'n_png_sha256_verified': len(self.images),
            'png_sha256': {f: dict(r) for f, r in sorted(self.images.items())},
            'derived_files': dict(sorted((f, list(v)) for f, v in self.derived.items())),
            'n_derived_files': int(sum(len(v) for v in self.derived.values())),
            'n_derived_sha256_recorded': int(sum(bool(r.get('sha256')) for v in self.derived.values() for r in v)),
            'n_derived_sha256_verified': int(sum(bool(r.get('verified_against_manifest'))
                                                 for v in self.derived.values() for r in v)),
            'refused_requests': list(self.refused),
            'legal_tem_pool': {'n': N_LEGAL_TEM, 'dev_cv': list(self.pools[ROLE_DEV]),
                               'rd_m2_unlabelled_pool': list(self.pools[ROLE_POOL])},
            'audit': 'observed ledger: every grey PNG is decoded only after the frame id passed the split guard and '
                     'its payload SHA-256 equalled the manifest image_sha256; every cached logit file is hashed '
                     '(SHA-256) and recorded as a derived file of a legal frame, and compared with the inference '
                     'manifest digest where one exists (verified_against_manifest); reserved, fold-locked and '
                     'Os80_IIb_05 requests raise PermissionError'}


# ================================================================================================ features ==
def feature_matrix(records: Sequence[Mapping[str, Any]], feature_names: Sequence[str]) -> np.ndarray:
    """``(N, D)`` transformed feature matrix (``nan`` where a raw value is missing or outside the transform domain).

    Only the physical features of ``FEATURE_SOURCES`` are accepted. A QA covariate such as ``ensemble_std`` raises
    ``ValueError``: it is never part of the biological feature vector. ``log_tau_densa_nm`` is
    ``log(max(tau_densa_nm, 1.0))`` on finite positive widths; ``log1p`` features need a finite value ``>= 0``."""
    names = list(feature_names)
    for nm in names:
        base = nm.split('log1p_')[-1].split('log_')[-1]
        if nm in EXCLUDED_FROM_FEATURES or base in EXCLUDED_FROM_FEATURES or nm in MC.QA_COVARIATES \
                or base in MC.QA_COVARIATES:
            raise ValueError(f'{nm!r} is a QA / confounder covariate and cannot enter the biological feature vector')
        if nm not in FEATURE_SOURCES:
            raise ValueError(f'unknown Level-3 feature {nm!r}')
    out = np.full((len(records), len(names)), np.nan)
    for j, nm in enumerate(names):
        raw_name, group, tf = FEATURE_SOURCES[nm]
        if group == 'physical_features' and raw_name not in MC.PHYSICAL_FEATURES:
            raise ValueError(f'{raw_name!r} is not one of MC.PHYSICAL_FEATURES')
        v = np.asarray([_nan((r.get(group) or {}).get(raw_name)) for r in records], np.float64)
        with np.errstate(invalid='ignore', divide='ignore'):
            if tf == 'log_floor_1nm':
                v = np.where(v > 0, np.log(np.maximum(np.where(v > 0, v, 1.0), 1.0)), np.nan)
            elif tf == 'log1p':
                v = np.where(v >= 0, np.log1p(np.where(v >= 0, v, 0.0)), np.nan)
        out[:, j] = v
    return out


def pca_full_svd(X: np.ndarray) -> dict[str, Any]:
    """Z-scored PCA of all-finite rows with the full component basis.

    Mean, scale (``std <= 1e-12 -> 1``) and the standardised matrix come from ``bio.pca_2d_svd``; the thin SVD is
    repeated here for every component with the same sign rule (the largest absolute loading of each component is
    non-negative), and the first two components are checked against ``bio.pca_2d_svd``."""
    x = np.asarray(X, np.float64)
    if x.ndim != 2 or x.shape[0] < 2 or not np.all(np.isfinite(x)):
        raise ValueError('pca_full_svd needs an all-finite (N >= 2, D) matrix')
    ref = bio.pca_2d_svd(x)
    z = ref['X_std']
    _, s, vt = np.linalg.svd(z, full_matrices=False)
    comps = vt.copy()
    for j in range(comps.shape[0]):
        if comps[j, int(np.argmax(np.abs(comps[j])))] < 0:
            comps[j] *= -1.0
    var = s ** 2
    evr = var / var.sum() if var.sum() > 0 else np.zeros_like(var)
    nc = ref['components_2d'].shape[0]
    if not np.allclose(comps[:nc], ref['components_2d'], atol=1e-9):
        raise RuntimeError('full-basis PCA disagrees with bio.pca_2d_svd on the first two components')
    return {'mean': np.asarray(ref['mean'], float), 'scale': np.asarray(ref['scale'], float), 'components': comps,
            'explained_variance_ratio': evr, 'X_std': z, 'scores': z @ comps.T}


def retained_components(evr: Sequence[float], target: float = PCA_EVR_TARGET) -> int:
    """Smallest number of leading components whose cumulative explained variance reaches ``target`` (at least 2)."""
    cum = np.cumsum(np.asarray(evr, float))
    m = int(np.searchsorted(cum, float(target) - 1e-12) + 1)
    return int(min(max(2, m), len(cum)))


# ================================================================================================ GMM (EM) ==
def gmm_log_joint(y: np.ndarray, weights: np.ndarray, means: np.ndarray, covs: np.ndarray) -> np.ndarray:
    """``(N, K)`` ``log(w_k) + log N(y | mu_k, Sigma_k)`` for full covariances (Cholesky)."""
    y = np.asarray(y, np.float64)
    k, d = means.shape
    out = np.empty((y.shape[0], k))
    for j in range(k):
        chol = np.linalg.cholesky(covs[j])
        sol = np.linalg.solve(chol, (y - means[j]).T)
        out[:, j] = (math.log(weights[j]) - 0.5 * (d * math.log(2.0 * math.pi)
                                                   + 2.0 * float(np.log(np.diag(chol)).sum()) + (sol * sol).sum(0)))
    return out


def _m_step(y: np.ndarray, resp: np.ndarray, reg_covar: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, d = y.shape
    nk = resp.sum(0) + 10.0 * np.finfo(np.float64).eps
    means = (resp.T @ y) / nk[:, None]
    covs = np.empty((resp.shape[1], d, d))
    for j in range(resp.shape[1]):
        diff = y - means[j]
        covs[j] = (resp[:, j, None] * diff).T @ diff / nk[j]
        covs[j].flat[::d + 1] += reg_covar
    return nk / n, means, covs


def gmm_n_params(k: int, d: int) -> int:
    """Free parameters of a full-covariance mixture: means, covariances and ``k - 1`` weights."""
    return int(k * d + k * d * (d + 1) // 2 + (k - 1))


def fit_gmm_em(y: np.ndarray, k: int, *, seed: int = GMM_SEED, reg_covar: float = GMM_REG_COVAR,
               max_iter: int = GMM_MAX_ITER, tol: float = GMM_TOL) -> dict[str, Any]:
    """Full-covariance Gaussian mixture by EM in NumPy / SciPy (deterministic).

    Start: hard labels of ``bio.kmeans_deterministic(y, k, seed)``. Each iteration is one M-step (weights, means,
    covariances ``+ reg_covar * I``) and one E-step (``scipy.special.logsumexp``); it stops when the mean
    log-likelihood changes by less than ``tol``. Returns the parameters, the hard labels, the responsibilities and
    the total log-likelihood with BIC / AIC (``gmm_n_params``)."""
    y = np.asarray(y, np.float64)
    n, d = y.shape
    k = int(k)
    km = bio.kmeans_deterministic(y, k, seed=seed) if k > 1 else {'valid': True, 'labels': np.zeros(n, int)}
    if not km.get('valid'):
        raise ValueError(f'k-means start failed: {km.get("reason")}')
    resp = np.zeros((n, k))
    resp[np.arange(n), km['labels']] = 1.0
    prev, ll, converged, n_iter = -np.inf, -np.inf, False, 0
    weights = means = covs = None
    for it in range(1, int(max_iter) + 1):
        n_iter = it
        weights, means, covs = _m_step(y, resp, float(reg_covar))
        logj = gmm_log_joint(y, weights, means, covs)
        norm = logsumexp(logj, axis=1)
        resp = np.exp(logj - norm[:, None])
        ll = float(norm.mean())
        if abs(ll - prev) < float(tol):
            converged = True
            break
        prev = ll
    total = ll * n
    p = gmm_n_params(k, d)
    return {'k': k, 'd': int(d), 'n': int(n), 'weights': weights, 'means': means, 'covariances': covs,
            'labels': resp.argmax(1), 'resp': resp, 'log_likelihood': float(total), 'mean_log_likelihood': float(ll),
            'n_params': p, 'bic': float(-2.0 * total + p * math.log(n)), 'aic': float(-2.0 * total + 2.0 * p),
            'n_iter': int(n_iter), 'converged': bool(converged), 'seed': int(seed), 'reg_covar': float(reg_covar)}


def relabel_by_tau(gmm: dict[str, Any], tau_densa_nm: np.ndarray) -> dict[str, Any]:
    """Reorder the mixture so that cluster ``0..K-1`` has ascending mean ``tau_densa_nm`` (hard-label mean; the
    responsibility-weighted mean for a cluster without a hard member). Ties keep the earlier cluster first."""
    tau = np.asarray(tau_densa_nm, np.float64)
    k = gmm['k']
    lab, resp = gmm['labels'], gmm['resp']
    key = np.empty(k)
    for j in range(k):
        sel = lab == j
        key[j] = tau[sel].mean() if sel.any() else float((resp[:, j] * tau).sum() / max(resp[:, j].sum(), 1e-300))
    order = np.argsort(key, kind='stable')
    remap = np.empty(k, np.int64)
    remap[order] = np.arange(k)
    out = dict(gmm)
    out.update(weights=gmm['weights'][order], means=gmm['means'][order], covariances=gmm['covariances'][order],
               labels=remap[lab], resp=resp[:, order], cluster_mean_tau_densa_nm=key[order],
               relabel_rule='clusters ordered by ascending mean tau_densa_nm (cluster 0 = thinnest apparent width)')
    return out


def select_gmm(y: np.ndarray, tau_densa_nm: np.ndarray, *, ks: Sequence[int] = GMM_KS, seed: int = GMM_SEED,
               reg_covar: float = GMM_REG_COVAR) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit every ``K`` of ``ks`` and keep the lowest BIC (ties: the smaller ``K``). Returns the relabelled winner and
    the selection table (BIC, AIC, silhouette on ``<= 1500`` equidistant rows, sizes), plus ``K = 1, 2`` and a
    k-means partition at the selected ``K`` as plain reference baselines (never selectable)."""
    y = np.asarray(y, np.float64)
    ks = [int(k) for k in ks]
    fits = {k: relabel_by_tau(fit_gmm_em(y, k, seed=seed, reg_covar=reg_covar), tau_densa_nm) for k in ks}

    def row(g: Mapping[str, Any]) -> dict[str, Any]:
        return {'k': g['k'], 'bic': g['bic'], 'aic': g['aic'], 'log_likelihood': g['log_likelihood'],
                'n_params': g['n_params'], 'n_iter': g['n_iter'], 'converged': g['converged'],
                'silhouette_subsample': bio._silhouette_subsample(y, g['labels']),
                'cluster_sizes': [int(t) for t in np.bincount(g['labels'], minlength=g['k'])]}

    table = {f'k{k}': row(fits[k]) for k in ks}
    best_k = min(ks, key=lambda k: (fits[k]['bic'], k))
    best = fits[best_k]
    ref = {f'k{k}': {kk: v for kk, v in row(fit_gmm_em(y, k, seed=seed, reg_covar=reg_covar)).items()
                     if kk != 'silhouette_subsample'} for k in (1, 2) if k not in ks}
    km = bio.kmeans_deterministic(y, best_k, seed=seed)
    selection = {
        'criterion': 'lowest BIC over K in ' + str(ks) + ' (AIC and silhouette logged, not used)',
        'ks': ks, 'selected_k': int(best_k), 'candidates': table,
        'silhouette_method': f'exact silhouette on <= {bio.SILHOUETTE_MAX_N} equidistant rows (deterministic)',
        'reference_only_not_selectable': ref,
        'simple_baseline_kmeans': {
            'k': int(best_k), 'inertia': km['inertia'], 'cluster_sizes': km['cluster_sizes'],
            'silhouette_subsample': km['silhouette_approx'],
            'adjusted_rand_index_vs_gmm': bio.adjusted_rand_index(km['labels'], best['labels']),
            'note': 'bio.kmeans_deterministic at the selected K (labels ordered by the first score, not by width)'}}
    return best, selection


# ================================================================================================ confounders ==
def _as_categories(values: Any, name: str) -> tuple[list[Any], str] | tuple[None, str]:
    """Categories of a continuous covariate: its own values when it has ``<= 10`` distinct ones, 30-degree bins for
    an orientation, else quantile bins (5). Missing values stay ``None``. Returns ``(None, reason)`` when fewer than
    two categories result."""
    v = bio._aligned(values)
    fin = np.isfinite(v)
    if fin.sum() < 3:
        return None, 'fewer than 3 finite values'
    uniq = np.unique(v[fin])
    if len(uniq) < 2:
        return None, 'constant'
    if len(uniq) <= MAX_UNIQUE_AS_CATEGORY:
        return [float(t) if ok else None for t, ok in zip(v, fin)], 'distinct values'
    if name in ANGLE_COVARIATES:
        code = np.floor(np.where(fin, v, 0.0) / ANGLE_BIN_DEG).astype(int)
        return [int(c) if ok else None for c, ok in zip(code, fin)], f'{ANGLE_BIN_DEG:g} degree bins'
    edges = np.unique(np.quantile(v[fin], np.linspace(0.0, 1.0, N_QUANTILE_BINS + 1)[1:-1]))
    code = np.searchsorted(edges, np.where(fin, v, 0.0), side='right')
    if len(np.unique(code[fin])) < 2:
        return None, 'quantile bins collapse'
    return [int(c) if ok else None for c, ok in zip(code, fin)], f'{N_QUANTILE_BINS} quantile bins'


def _pair_rows(a: Sequence[Any], b: Sequence[Any]) -> tuple[list[Any], list[Any]]:
    """Rows where both sides are present (not ``None`` / non-finite)."""
    def ok(v: Any) -> bool:
        if v is None:
            return False
        return not (isinstance(v, (float, np.floating)) and not math.isfinite(float(v)))
    keep = [i for i, (x, y) in enumerate(zip(a, b)) if ok(x) and ok(y)]
    return [a[i] for i in keep], [b[i] for i in keep]


def confounder_verdict(max_cramers_v: float | None, max_eta2: float | None, n_tests: int) -> str:
    """``CONFOUNDER_WEAK`` iff ``max_cramers_v < 0.25 and max_eta2 < 0.10`` (a missing family counts as 0), else
    ``CONFOUNDER_TRACKED``; ``NOT_AUDITED`` when no test could be computed."""
    if n_tests <= 0:
        return NOT_AUDITED
    v = 0.0 if max_cramers_v is None else float(max_cramers_v)
    e = 0.0 if max_eta2 is None else float(max_eta2)
    return WEAK if (v < CONFOUNDER_V_MAX and e < CONFOUNDER_ETA2_MAX) else TRACKED


def confounder_falsification_matrix(targets_continuous: Mapping[str, Sequence[float]],
                                    targets_discrete: Mapping[str, Sequence[Any]],
                                    covariates_categorical: Mapping[str, Sequence[Any]],
                                    covariates_continuous: Mapping[str, Sequence[Any]]) -> dict[str, Any]:
    """Every target against every covariate. All sequences are row-aligned; rows with a missing value are dropped per
    pair and the pair's ``n`` is reported.

    * continuous target (PC score) x categorical covariate: ``eta2 = bio.anova_eta_squared(target, covariate)``;
    * continuous target x continuous covariate: ``pearson_r2 = bio.pearson_r2`` and ``eta2_binned`` (the target
      against the covariate's categories, see ``_as_categories``), which also catches a non-linear or circular
      dependence;
    * discrete target (cluster / class) x categorical covariate: ``cramers_v = bio.cramers_v_bias_corrected``;
    * discrete target x continuous covariate: ``eta2 = bio.anova_eta_squared(covariate, target)`` (share of the
      covariate variance explained by the class) and ``cramers_v_binned``.

    Per target: ``max_cramers_v`` over its V values, ``max_eta2`` over its eta^2 and r^2 values, the label of
    ``confounder_verdict``, ``n_tests`` (statistics computed) and ``n_effective`` (smallest / largest per-test
    ``n``). ``overall`` repeats this over all targets. ``n_rows`` is the number of aligned rows and
    ``n_present_by_covariate`` the rows on which each covariate has a value."""
    n_rows = {len(v) for v in (*targets_continuous.values(), *targets_discrete.values(),
                               *covariates_categorical.values(), *covariates_continuous.values())}
    if len(n_rows) > 1:
        raise ValueError(f'confounder matrix: sequences are not row-aligned ({sorted(n_rows)})')
    cats = {k: list(v) for k, v in covariates_categorical.items()}
    conts = {k: bio._aligned(v) for k, v in covariates_continuous.items()}
    binned = {k: _as_categories(v, k) for k, v in conts.items()}
    targets: dict[str, Any] = {}

    def finish(kind: str, tests: dict[str, Any]) -> dict[str, Any]:
        vs = [(t[m], f'{m}:{c}') for c, t in tests.items() for m in ('cramers_v', 'cramers_v_binned')
              if t.get(m) is not None]
        es = [(t[m], f'{m}:{c}') for c, t in tests.items() for m in ('eta2', 'pearson_r2', 'eta2_binned')
              if t.get(m) is not None]
        mv = max(vs)[0] if vs else None
        me = max(es)[0] if es else None
        ratios = [(v / CONFOUNDER_V_MAX, nm, v) for v, nm in vs] + [(e / CONFOUNDER_ETA2_MAX, nm, e) for e, nm in es]
        top = max(ratios) if ratios else None
        ns = [int(t['n']) for t in tests.values()]
        return {'kind': kind, 'tests': tests, 'max_cramers_v': mv, 'max_eta2': me, 'n_tests': len(vs) + len(es),
                'n_effective': {'min': min(ns), 'max': max(ns)} if ns else None,
                'verdict': confounder_verdict(mv, me, len(vs) + len(es)),
                'dominant_confounder': ({'test': top[1], 'value': top[2], 'ratio_to_threshold': top[0]}
                                        if top else None)}

    for name, vals in targets_continuous.items():
        t = bio._aligned(vals)
        tests: dict[str, Any] = {}
        for c, cv in cats.items():
            a, b = _pair_rows(t.tolist(), cv)
            tests[c] = {'covariate_kind': 'categorical', 'n': len(a),
                        'eta2': bio.anova_eta_squared(a, b) if len(a) >= 3 else None}
        for c, cv in conts.items():
            ok = np.isfinite(t) & np.isfinite(cv)
            rec = {'covariate_kind': 'continuous', 'n': int(ok.sum()),
                   'pearson_r2': bio.pearson_r2(t[ok], cv[ok]) if ok.sum() >= 3 else None,
                   'eta2_binned': None, 'binning': binned[c][1]}
            if binned[c][0] is not None:
                a, b = _pair_rows(t.tolist(), binned[c][0])
                rec['eta2_binned'] = bio.anova_eta_squared(a, b) if len(a) >= 3 else None
            tests[c] = rec
        targets[name] = finish('continuous', tests)
    for name, vals in targets_discrete.items():
        g = list(vals)
        tests = {}
        for c, cv in cats.items():
            a, b = _pair_rows(g, cv)
            tests[c] = {'covariate_kind': 'categorical', 'n': len(a),
                        'cramers_v': bio.cramers_v_bias_corrected(a, b) if len(a) >= 3 else None}
        for c, cv in conts.items():
            a, b = _pair_rows(g, cv.tolist())
            rec = {'covariate_kind': 'continuous', 'n': len(a),
                   'eta2': bio.anova_eta_squared(b, a) if len(a) >= 3 else None,
                   'cramers_v_binned': None, 'binning': binned[c][1]}
            if binned[c][0] is not None:
                a2, b2 = _pair_rows(g, binned[c][0])
                rec['cramers_v_binned'] = bio.cramers_v_bias_corrected(a2, b2) if len(a2) >= 3 else None
            tests[c] = rec
        targets[name] = finish('discrete', tests)

    def overall(names: Sequence[str]) -> dict[str, Any]:
        sel = [targets[n] for n in names if n in targets]
        vs = [t['max_cramers_v'] for t in sel if t['max_cramers_v'] is not None]
        es = [t['max_eta2'] for t in sel if t['max_eta2'] is not None]
        n_tests = sum(t['n_tests'] for t in sel)
        dom = max((t['dominant_confounder'] | {'target': n} for n, t in targets.items()
                   if n in names and t['dominant_confounder']), key=lambda r: r['ratio_to_threshold'], default=None)
        ns = [t['n_effective'][k] for t in sel if t['n_effective'] for k in ('min', 'max')]
        return {'targets': [n for n in names if n in targets], 'max_cramers_v': max(vs) if vs else None,
                'max_eta2': max(es) if es else None, 'n_tests': n_tests,
                'n_effective': {'min': min(ns), 'max': max(ns)} if ns else None,
                'verdict': confounder_verdict(max(vs) if vs else None, max(es) if es else None, n_tests),
                'dominant_confounder': dom}

    return {'thresholds': {'max_cramers_v_lt': CONFOUNDER_V_MAX, 'max_eta2_lt': CONFOUNDER_ETA2_MAX},
            'rule': f'{WEAK} iff max_cramers_v < {CONFOUNDER_V_MAX} and max_eta2 < {CONFOUNDER_ETA2_MAX}, else '
                    f'{TRACKED}',
            'statistics': {'eta2': 'bio.anova_eta_squared', 'pearson_r2': 'bio.pearson_r2',
                           'cramers_v': 'bio.cramers_v_bias_corrected (bias-corrected, Bergsma 2013)'},
            'covariates': {'categorical': list(cats), 'continuous': list(conts)},
            'n_rows': int(next(iter(n_rows))) if n_rows else 0,
            'n_present_by_covariate': {**{k: int(sum(v is not None for v in cv)) for k, cv in cats.items()},
                                       **{k: int(np.isfinite(cv).sum()) for k, cv in conts.items()}},
            'targets': targets,
            'overall': overall(list(targets))}


def _qa_column(records: Sequence[Mapping[str, Any]], key: str) -> list[Any]:
    return [r['qa_covariates'].get(key) for r in records]


def _covariates(records: Sequence[Mapping[str, Any]], categorical: Sequence[str], continuous: Sequence[str]
                ) -> tuple[dict[str, list[Any]], dict[str, list[Any]]]:
    return ({k: _qa_column(records, k) for k in categorical}, {k: _qa_column(records, k) for k in continuous})


# ================================================================================================ Level-3 fit ==
def _cluster_table(labels: np.ndarray, k: int, gmm: Mapping[str, Any], names: Sequence[str], x: np.ndarray,
                   records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    out = []
    n = len(labels)
    for c in range(k):
        sel = np.flatnonzero(labels == c)
        recs = [records[i] for i in sel]
        raw = {nm: dist_stats([r['physical_features'].get(nm) for r in recs])
               for nm in ('tau_densa_nm', 'tau_rail_nm', 'flank_asymmetry_nm', 'lamina_rara_contrast',
                          'paired_band_proximity', 'curvature_rad_per_um', 'normalized_contrast',
                          'continuity_run_nm')}
        ultra: dict[str, int] = {}
        for r in recs:
            cls = (r.get('biological_tags') or {}).get('ultrastructure_class')
            if cls is not None:
                ultra[cls] = ultra.get(cls, 0) + 1
        paired = [bool((r.get('biological_tags') or {}).get('is_paired_interstitial')) for r in recs]
        sites = {}
        for r in recs:
            sc = r['qa_covariates']['site_class']
            sites[sc] = sites.get(sc, 0) + 1
        out.append({'cluster': int(c), 'n': int(len(sel)), 'frac': (len(sel) / n if n else 0.0),
                    'mixture_weight': float(gmm['weights'][c]),
                    'mean_tau_densa_nm': float(gmm['cluster_mean_tau_densa_nm'][c]),
                    'feature_medians': {nm: (float(np.median(x[sel, j])) if len(sel) else None)
                                        for j, nm in enumerate(names)},
                    'raw_feature_stats': raw, 'ultrastructure_class_counts': dict(sorted(ultra.items())),
                    'site_class_counts': dict(sorted(sites.items())),
                    'split_paired_frac': (float(np.mean(paired)) if paired else None),
                    'n_frames': len({r['qa_covariates']['frame_id'] for r in recs})})
    return out


def _fit_block(records: Sequence[Mapping[str, Any]], names: Sequence[str], *, site_classes: Sequence[str],
               ks: Sequence[int], seed: int, reg_covar: float, n_components: int | None
               ) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """PCA + GMM of one record set. Returns the JSON block and the row-level arrays (``None`` when not fitted)."""
    names = list(names)
    x_all = feature_matrix(records, names)
    in_class = np.asarray([r['qa_covariates']['site_class'] in site_classes for r in records], bool)
    finite = np.all(np.isfinite(x_all), axis=1) if len(records) else np.zeros(0, bool)
    ok = in_class & finite
    idx = np.flatnonzero(ok)
    tau = np.asarray([_nan(records[i]['physical_features'].get('tau_densa_nm')) for i in idx], np.float64)
    missing = {nm: int((in_class & ~np.isfinite(x_all[:, j])).sum()) for j, nm in enumerate(names)}
    by_frame: dict[str, dict[str, int]] = {}
    for i, r in enumerate(records):
        f = by_frame.setdefault(str(r['qa_covariates']['frame_id']), {'n_sites': 0, 'n_in_classes': 0, 'n_fit': 0})
        f['n_sites'] += 1
        f['n_in_classes'] += int(in_class[i])
        f['n_fit'] += int(ok[i])
    base = {'feature_names': names, 'n_features': len(names),
            'transforms': {nm: FEATURE_SOURCES[nm][2] for nm in names},
            'raw_sources': {nm: f'{FEATURE_SOURCES[nm][1]}.{FEATURE_SOURCES[nm][0]}' for nm in names},
            'site_classes': list(site_classes), 'n_sites_total': len(records),
            'n_sites_in_classes': int(in_class.sum()), 'n_sites': int(len(idx)),
            'n_excluded_non_finite': int(in_class.sum() - len(idx)), 'n_missing_by_feature': missing,
            'n_tau_densa_below_1nm_floor': int((tau < 1.0).sum()),
            'sites_by_frame': dict(sorted(by_frame.items())),
            'n_frames_with_fit_sites': int(sum(v['n_fit'] > 0 for v in by_frame.values())),
            'excluded_qa_covariates': list(EXCLUDED_FROM_FEATURES)}
    need = GMM_MIN_SITES_PER_K * max(int(k) for k in ks)
    if len(idx) < need:
        return dict(base, valid=False, reason=f'{len(idx)} valid sites < {need} needed for K = {max(ks)}'), None
    x = x_all[idx]
    pca = pca_full_svd(x)
    d = len(names)
    m = retained_components(pca['explained_variance_ratio']) if n_components is None else int(n_components)
    if not 2 <= m <= d:
        raise ValueError(f'n_components must lie in [2, {d}], got {m}')
    y = pca['scores'][:, :m]
    best, selection = select_gmm(y, tau, ks=ks, seed=seed, reg_covar=reg_covar)
    k = best['k']
    labels = best['labels']
    recs = [records[i] for i in idx]
    evr = pca['explained_variance_ratio']
    zero_share = {nm: float((np.asarray([_nan(r[FEATURE_SOURCES[nm][1]].get(FEATURE_SOURCES[nm][0])) for r in recs])
                            == 0.0).mean()) for nm in names}
    block = dict(
        base, valid=True, mean=pca['mean'].tolist(), scale=pca['scale'].tolist(),
        share_of_exact_zeros_by_feature=zero_share,
        zero_inflation_note='a feature with a large share of exact zeros (no paired band; three collinear '
                            'centreline points) lies on a hyperplane, which a full-covariance mixture can fit '
                            'with a very narrow component; such a component raises the likelihood and lowers '
                            'the BIC without describing a separate tissue population',
        components=pca['components'].tolist(), explained_variance_ratio=[float(t) for t in evr],
        cumulative_explained_variance=[float(t) for t in np.cumsum(evr)], n_components=int(m),
        n_components_rule=(f'smallest number of leading components with cumulative explained variance >= '
                           f'{PCA_EVR_TARGET} (at least 2)' if n_components is None else 'given by the caller'),
        sign_convention='largest absolute loading of each component is non-negative (as bio.pca_2d_svd)',
        loadings={f'PC{j + 1}': {nm: float(w) for nm, w in zip(names, pca['components'][j])} for j in range(d)},
        gmm={'weights': best['weights'].tolist(), 'means': best['means'].tolist(),
             'covariances': best['covariances'].tolist(), 'covariance_type': 'full', 'space': 'pca',
             'n_components': int(m), 'k': int(k), 'seed': int(seed), 'reg_covar': float(reg_covar),
             'n_iter': best['n_iter'], 'converged': best['converged'], 'log_likelihood': best['log_likelihood'],
             'bic': best['bic'], 'aic': best['aic'], 'n_params': best['n_params'],
             'init': 'hard labels of bio.kmeans_deterministic at the same seed',
             'relabel_rule': best['relabel_rule']},
        model_selection=selection, clusters=_cluster_table(labels, k, best, names, x, recs))
    rows = {'row_index': idx, 'X': x, 'scores': pca['scores'], 'labels': labels,
            'posterior': best['resp'].max(1), 'records': recs}
    return block, rows


def _archetype_audit(rows: Mapping[str, Any], categorical: Sequence[str], continuous: Sequence[str]
                     ) -> dict[str, Any]:
    recs = rows['records']
    n_pc = min(N_AUDIT_PCS, rows['scores'].shape[1])
    cat, cont = _covariates(recs, categorical, continuous)
    return confounder_falsification_matrix({f'PC{j + 1}': rows['scores'][:, j] for j in range(n_pc)},
                                           {'cluster_id': rows['labels'].tolist()}, cat, cont)


def _ultra_audit(records: Sequence[Mapping[str, Any]], categorical: Sequence[str], continuous: Sequence[str]
                 ) -> dict[str, Any]:
    act = [r for r in records
           if (r.get('biological_tags') or {}).get('ultrastructure_class') in MC.ULTRA_ACTIVE_CLASSES]
    counts = {c: sum(r['biological_tags']['ultrastructure_class'] == c for r in act)
              for c in MC.ULTRA_ACTIVE_CLASSES}
    if len(act) < 3:
        return {'n_active_sites': len(act), 'class_counts': counts, 'verdict': NOT_AUDITED,
                'reason': 'fewer than 3 sites with an active ultrastructure class'}
    cat, cont = _covariates(act, categorical, continuous)
    cont = dict(cont, normalized_contrast=[r['physical_features'].get('normalized_contrast') for r in act])
    mat = confounder_falsification_matrix({}, {'ultrastructure_class': [r['biological_tags']['ultrastructure_class']
                                                                        for r in act]}, cat, cont)
    return dict(mat, n_active_sites=len(act), class_counts=counts,
                verdict=mat['targets']['ultrastructure_class']['verdict'],
                active_classes=list(MC.ULTRA_ACTIVE_CLASSES),
                note='sites whose ultrastructure_class is one of the three active classes (DEC-41e.2 rule); '
                     'normalized_contrast is listed as the contrast covariate of DEC-41e.1')


def _low_mag_block(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    frames: dict[str, dict[str, Any]] = {}
    for r in records:
        qa = r['qa_covariates']
        f = frames.setdefault(str(qa['frame_id']), {'pixel_size_nm': float(qa['pixel_size_nm']), 'n_sites': 0})
        f['n_sites'] += 1
    return {'held_separate': True, 'projected': False, 'used_in_fit': False,
            'criterion': f'pixel_size_nm > {HIGH_MAG_MAX_PX_NM} (legal low-magnification frames start at '
                         f'{LOW_MAG_MIN_LEGAL_PX_NM} nm/px)',
            'n_sites': len(records), 'n_frames': len(frames), 'frames': dict(sorted(frames.items())),
            'sub_lamina_thickness': None, 'ultrastructure_class': None, 'archetype_cluster': None,
            'policy': 'low-magnification sites are counted only; they never enter the PCA / GMM fit, the '
                      'sub-lamina width statistics or the ultrastructure taxonomy, and are not projected'}


def projection_parity(payload: Mapping[str, Any], records: Sequence[Mapping[str, Any]], rows: Mapping[str, Any],
                      px_nm: float = 5.0) -> dict[str, Any]:
    """Re-project the fitted sites with ``MC.project_archetypes`` from the serialised model and compare the cluster
    labels and PC scores with the fit (the model file is what the E1 CLI loads with ``--archetype-model``)."""
    import copy
    recs = copy.deepcopy(list(records))
    out = MC.project_archetypes(recs, payload, px_nm)
    idx = rows['row_index']
    got = [i for i, r in enumerate(recs) if 'archetype' in r]
    same_rows = got == [int(i) for i in idx]
    mism, dmax = None, None
    if same_rows:
        lab = np.asarray([recs[i]['archetype']['cluster'] for i in got], int)
        sc = np.asarray([recs[i]['archetype']['pc_scores'] for i in got], float)
        mism = int((lab != rows['labels']).sum())
        dmax = float(np.abs(sc - rows['scores']).max()) if len(got) else 0.0
    return {'method': out['method'], 'n_projected': out['n_projected'], 'n_fit': int(len(idx)),
            'same_rows': bool(same_rows), 'n_label_mismatch': mism, 'max_abs_pc_score_diff': dmax,
            'qa_covariate_features_used': out['qa_covariate_features_used'],
            'ok': bool(same_rows and mism == 0 and dmax is not None and dmax < 1e-6
                       and not out['qa_covariate_features_used'])}


def fit_level3_eigenmodes(tem_records: Sequence[Mapping[str, Any]],
                          sbfsem_records: Sequence[Mapping[str, Any]] | None = None, *,
                          sbfsem_crosscheck: Mapping[str, Any] | None = None,
                          ks: Sequence[int] = GMM_KS, seed: int = GMM_SEED, reg_covar: float = GMM_REG_COVAR,
                          n_components: int | None = None, site_classes: Sequence[str] = SITE_CLASSES,
                          return_assignments: bool = False) -> Any:
    """Level-3 eigenmodes (RD-M5b) from per-site records (``MC.build_site_records`` layout).

    ``tem_records``: TEM sites of any pixel size. Sites at ``<= 7.35 nm/px`` whose class is in ``site_classes`` and
    whose seven ``PHYS_FEATURES_TEM`` are finite are standardised, rotated by PCA and clustered (``select_gmm``);
    sites above ``7.35 nm/px`` go to ``low_mag_ood`` (counted, never fitted or projected). ``sbfsem_records``: sites
    of the aligned SBF-SEM slices that carry ``physical_features_3d`` and the QA covariates ``slice_index`` /
    ``registration_shift_norm_px`` (``attach_sbfsem_3d_features``); they get their own nine-feature model with the
    ``{50, 70} nm`` Z-pitch 3D-normal width per cluster. ``sbfsem_crosscheck`` is stored as given (the output of
    ``MC.sbfsem_3d_discontinuity_crosscheck``).

    Returns the ``eigenmodes_m5b.json`` payload. Its top level (``feature_names``, ``mean``, ``scale``,
    ``components``, ``transforms``, ``site_classes``, ``gmm``) is the high-magnification TEM model in the layout of
    ``MC.project_archetypes``; ``tem_high_mag``, ``low_mag_ood``, ``sbfsem_3d`` and ``confounder_audit`` hold the
    details. With ``return_assignments`` the row-level arrays are returned as well."""
    tem = list(tem_records)
    px = np.asarray([float(r['qa_covariates']['pixel_size_nm']) for r in tem], float)
    high = [r for r, p in zip(tem, px) if p <= HIGH_MAG_MAX_PX_NM]
    low = [r for r, p in zip(tem, px) if not p <= HIGH_MAG_MAX_PX_NM]
    block, rows = _fit_block(high, PHYS_FEATURES_TEM, site_classes=site_classes, ks=ks, seed=seed,
                             reg_covar=reg_covar, n_components=n_components)
    audit: dict[str, Any] = {
        'rule': f'{WEAK} iff max_cramers_v < {CONFOUNDER_V_MAX} and max_eta2 < {CONFOUNDER_ETA2_MAX}, else {TRACKED}',
        'uncertainty_covariates': {'tem_high_mag': [c for c in COV_CONTINUOUS if c in EXCLUDED_FROM_FEATURES],
                                   'sbfsem_3d': [c for c in COV_SBFSEM_CONTINUOUS if c in EXCLUDED_FROM_FEATURES],
                                   'ensemble_std_note': ENSEMBLE_STD_COVARIATE_NOTE},
        'tem_high_mag': {'archetypes': {'verdict': NOT_AUDITED},
                         'ultrastructure_class': _ultra_audit(high, COV_CATEGORICAL, COV_CONTINUOUS)}}
    payload: dict[str, Any] = {
        'schema': SCHEMA, 'decisions': list(DECISIONS), 'model': 'RD-M5b Level-3 eigenmodes (PCA + GMM)',
        'feature_names': list(PHYS_FEATURES_TEM), 'mean': None, 'scale': None, 'components': None,
        # MC.project_archetypes reads the log / log1p transform from the feature-name prefix; an explicit entry is
        # allowed only for a raw (unprefixed) feature name, so the prefixed features are documented in
        # ``transform_by_feature`` instead.
        'transforms': {nm: 'identity' for nm in PHYS_FEATURES_TEM if FEATURE_SOURCES[nm][2] == 'identity'},
        'transform_by_feature': {nm: FEATURE_SOURCES[nm][2] for nm in PHYS_FEATURES_TEM},
        'site_classes': list(site_classes), 'gmm': None,
        'top_level_model': 'tem_high_mag (pixel size <= 7.35 nm); load with --archetype-model',
        'excluded_qa_covariates': list(EXCLUDED_FROM_FEATURES),
        'anti_confounder_fix_2': 'ensemble_std and the two ensemble-spread maps are QA covariates: audited, never '
                                 'part of the PCA / GMM feature vector',
        'tem_high_mag': block, 'low_mag_ood': _low_mag_block(low), 'sbfsem_3d': None, 'confounder_audit': audit,
        'claim_ceiling': CA.DEC39_CLAIM_CEILING, 'caveats': list(CAVEATS), 'attribution': MC.ATTRIBUTION}
    assignments: dict[str, Any] = {'tem_high_mag': rows, 'sbfsem_3d': None}
    if rows is not None:
        payload.update(mean=block['mean'], scale=block['scale'], components=block['components'],
                       gmm={k: block['gmm'][k] for k in ('weights', 'means', 'covariances', 'covariance_type',
                                                         'space')})
        arch = _archetype_audit(rows, COV_CATEGORICAL, COV_CONTINUOUS)
        arch['verdict'] = arch['overall']['verdict']
        audit['tem_high_mag']['archetypes'] = arch
        ultra_fit = [r['biological_tags'].get('ultrastructure_class') if r.get('biological_tags') else None
                     for r in rows['records']]
        a, b = _pair_rows(rows['labels'].tolist(), ultra_fit)
        audit['tem_high_mag']['cluster_vs_ultrastructure_class'] = {
            'cramers_v': bio.cramers_v_bias_corrected(a, b) if len(a) >= 3 else None, 'n': len(a),
            'note': 'association between two biological read-outs of the same profile; information only, not a '
                    'confounder test'}
        payload['tem_high_mag']['projection_parity'] = projection_parity(payload, high, rows)
    if sbfsem_records is not None:
        sbf = list(sbfsem_records)
        sblock, srows = _fit_block(sbf, PHYS_FEATURES_SBFSEM_3D, site_classes=site_classes, ks=ks, seed=seed,
                                   reg_covar=reg_covar, n_components=n_components)
        sblock['slices'] = sorted({str(r['qa_covariates']['frame_id']) for r in sbf})
        sblock['z_tol_nm'] = Z_TOL_NM
        sblock['z_feature_definition'] = Z_FEATURE_DEFINITION
        s_audit: dict[str, Any] = {'archetypes': {'verdict': NOT_AUDITED},
                                   'ultrastructure_class': _ultra_audit(sbf, COV_SBFSEM_CATEGORICAL,
                                                                        COV_SBFSEM_CONTINUOUS)}
        if srows is not None:
            arch = _archetype_audit(srows, COV_SBFSEM_CATEGORICAL, COV_SBFSEM_CONTINUOUS)
            arch['verdict'] = arch['overall']['verdict']
            arch['structural_coupling_note'] = (
                'z_persistence_slices is a model feature, and it is bounded by the slice position in the 7-slice '
                'stack only through the stack ends; slice_index and registration_shift_norm_px are audited '
                'explicitly')
            s_audit['archetypes'] = arch
            tau = np.asarray([_nan(r['physical_features'].get('tau_densa_nm')) for r in srows['records']], float)
            drift = np.asarray([_nan(r['physical_features_3d'].get('lateral_z_drift_nm'))
                                for r in srows['records']], float)
            widths = {'all': {'thickness_3d_normal': {'z_pitch_pair_nm': bio._zpitch_pair(tau, drift, Z_PITCHES_NM),
                                                      'disclosure': S3.DEC39_DISCLOSURE},
                              'in_plane_width_nm': S3.robust_stats(tau)},
                      'clusters': [{'cluster': int(c), 'in_plane_width_nm': S3.robust_stats(tau[srows['labels'] == c]),
                                    'thickness_3d_normal': {
                                        'z_pitch_pair_nm': bio._zpitch_pair(tau[srows['labels'] == c],
                                                                            drift[srows['labels'] == c],
                                                                            Z_PITCHES_NM),
                                        'disclosure': S3.DEC39_DISCLOSURE}}
                                   for c in range(sblock['gmm']['k'])],
                      'definition': 'w_3D = tau_densa_nm / sqrt(1 + (lateral_z_drift_nm / z_pitch)^2), reported '
                                    'at both Z pitches (50 nm and 70 nm); apparent, diagnostic only'}
            sblock['z_pitch_widths'] = widths
        sblock['focal_discontinuity_crosscheck_3d'] = (dict(sbfsem_crosscheck) if sbfsem_crosscheck is not None
                                                       else {'available': False, 'reason': 'not supplied'})
        payload['sbfsem_3d'] = sblock
        audit['sbfsem_3d'] = s_audit
        assignments['sbfsem_3d'] = srows
    payload = S3.json_safe(payload)
    S3.validate_zpitch_pair(payload)
    return (payload, assignments) if return_assignments else payload


# ================================================================================================ SBF-SEM 3D ==
Z_FEATURE_DEFINITION = {
    'z_persistence_slices': '1 + the number of consecutive slices below and above the site slice whose mask lies '
                            f'within {Z_TOL_NM:g} nm of the site (S3.z_runs on the aligned stack)',
    'lateral_z_drift_nm': 'mean absolute lateral offset (nm, along the site normal) of the mask in the adjacent '
                          'slices z - 1 and z + 1 (S3.track_offsets_nm); missing when neither neighbour has mask '
                          f'within {Z_TOL_NM:g} nm along the normal',
    'registration_shift_norm_px': 'Euclidean norm of the registration shift applied to the slice to put it on the '
                                  'grid of slice 0031 (S3.relative_shift)'}


def normals_from_tangent_deg(angle_deg: Any) -> np.ndarray:
    """Unit normals ``(N, 2)`` (row, col) from ``tangent_angle_0_180_deg`` (inverse of
    ``MC.tangent_angle_0_180_deg`` up to the sign of the normal)."""
    th = np.radians(np.asarray(angle_deg, np.float64).ravel())
    return np.stack([np.cos(th), -np.sin(th)], 1)


def attach_sbfsem_3d_features(masks: np.ndarray, records_per_slice: Sequence[Sequence[dict[str, Any]]],
                              shift_norm_px: Sequence[float], px_nm: float = S3.PX_NM,
                              tol_nm: float = Z_TOL_NM) -> dict[str, Any]:
    """Add ``physical_features_3d`` (``z_persistence_slices``, ``lateral_z_drift_nm``) and the QA covariates
    ``slice_index`` / ``registration_shift_norm_px`` to the site records of an aligned ``(Z, H, W)`` mask stack.
    Records are modified in place; a per-slice summary is returned."""
    m = np.asarray(masks, bool)
    nz = m.shape[0]
    if len(records_per_slice) != nz or len(shift_norm_px) != nz:
        raise ValueError('one record list and one registration shift per slice')
    tol_px = float(tol_nm) / float(px_nm)
    dists = S3.distance_maps_px(m)
    summary = []
    for z, recs in enumerate(records_per_slice):
        n = len(recs)
        pts = np.asarray([[r['r_px'], r['c_px']] for r in recs], np.float64).reshape(n, 2)
        down = S3.z_runs(dists[z - 1::-1] if z > 0 else [], pts, tol_px) if n else np.zeros(0, int)
        up = S3.z_runs(dists[z + 1:], pts, tol_px) if n else np.zeros(0, int)
        pers = 1 + down + up
        nbrs = [j for j in (z - 1, z + 1) if 0 <= j < nz]
        if n and nbrs:
            nrm = normals_from_tangent_deg([r['qa_covariates']['tangent_angle_0_180_deg'] for r in recs])
            off = np.abs(S3.track_offsets_nm(m, pts, nrm, nbrs, float(px_nm), tol_nm=float(tol_nm)))
            cnt = np.isfinite(off).sum(1)
            drift = np.where(cnt > 0, np.nansum(off, axis=1) / np.maximum(cnt, 1), np.nan)
        else:
            drift = np.full(n, np.nan)
        for i, r in enumerate(recs):
            r['physical_features_3d'] = {'z_persistence_slices': float(pers[i]), 'lateral_z_drift_nm': float(drift[i])}
            r['qa_covariates']['slice_index'] = int(z)
            r['qa_covariates']['registration_shift_norm_px'] = float(shift_norm_px[z])
        summary.append({'slice_index': int(z), 'n_sites': int(n), 'neighbour_slices': nbrs,
                        'registration_shift_norm_px': float(shift_norm_px[z]),
                        'z_persistence_slices': dist_stats(pers),
                        'share_persistence_ge_3': (float((pers >= 3).mean()) if n else None),
                        'lateral_z_drift_nm': dist_stats(drift),
                        'n_without_adjacent_track': int((~np.isfinite(drift)).sum())})
    return {'px_nm': float(px_nm), 'z_tol_nm': float(tol_nm), 'n_slices': int(nz), 'per_slice': summary,
            'definition': dict(Z_FEATURE_DEFINITION), 'qualitative_continuity_qc_only': True}


# ================================================================================================ atlas rows ==
ATLAS_COLUMNS = (
    'frame_id', 'modality', 'role', 'fold', 'pixel_size_nm', 'tier', 'is_measurable_pitch', 'measurement_tier',
    'logit_source', 'threshold_logit', 'n_models', 'mask_area_pct', 'centerline_length_um', 'n_sites',
    'n_candidate_sites', 'max_sites', 'mean_site_spacing_nm', 'curvature_available',
    'within_fold_3seed_std_centerline_mean', 'within_fold_3seed_std_centerline_median',
    'within_fold_3seed_std_centerline_iqr', 'cross_fold_12ckpt_std_centerline_mean',
    'cross_fold_12ckpt_std_centerline_median', 'cross_fold_12ckpt_std_centerline_iqr',
    'width_status', 'tau_densa_n_sites_M_dual', 'tau_densa_median_nm', 'tau_densa_iqr_nm', 'tau_densa_p10_nm',
    'tau_densa_p90_nm', 'tau_densa_unfiltered_n_sites', 'tau_densa_unfiltered_median_nm',
    'tau_densa_unfiltered_iqr_nm', 'tau_densa_unfiltered_p10_nm', 'tau_densa_unfiltered_p90_nm',
    'tau_rail_median_nm', 'tau_rail_unfiltered_median_nm', 'w_sharp_nm', 'sharp_M_dual_frac', 'grazing_frac',
    'single_flank_frac', 'low_contrast_or_unmeasurable_frac', 'excluded_tier_fov_collagen_frac',
    'ultra_available', 'ultra_n_valid_bm_sites', 'ultra_classic_trilaminar_frac',
    'ultra_single_compact_dark_band_frac', 'ultra_broad_oblique_grazing_ramp_frac',
    'C_lo', 'C_hi', 'continuity_status', 'n_branches', 'median_run_um', 'max_run_um', 'fragmentation_per_10um',
    'n_gaps', 'split_paired_site_frac', 'fused_site_frac', 'fused_vs_split_length_ratio',
    'inter_lamina_sep_median_nm', 'inter_lamina_sep_iqr_nm', 'n_junctions', 'junction_density_per_10um',
    'triage_imaging_grazing_abstentions', 'triage_sharp_flanked_focal_discontinuities',
    'triage_unresolved_other_discontinuities', 'triage_continuous_structural_irregularities',
    'n_attenuation_thinning', 'n_focal_thickening', 'n_high_curvature_folding', 'n_candidate_discontinuities',
    'archetype_n_projected', 'archetype_fractions', 'slice_index', 'registration_shift_norm_px',
    'crosscheck_3d_bounded_opening', 'crosscheck_multi_slice_gap', 'crosscheck_single_slice_or_edge',
    'crosscheck_unresolved_other_3d_bounded_opening', 'crosscheck_unresolved_other_multi_slice_gap',
    'crosscheck_unresolved_other_single_slice_or_edge', 'image_sha256')
_WIDTH_COLUMNS = tuple(c for c in ATLAS_COLUMNS if c.startswith(('tau_densa_', 'tau_rail_')) and c.endswith('_nm'))
_ULTRA_COLUMNS = ('ultra_n_valid_bm_sites', 'ultra_classic_trilaminar_frac', 'ultra_single_compact_dark_band_frac',
                  'ultra_broad_oblique_grazing_ramp_frac')


def frame_atlas_row(morph: Mapping[str, Any], meta: Mapping[str, Any]) -> dict[str, Any]:
    """One flat ``atlas_frames.csv`` row from an E1 ``morphometry`` record and the runner's ``meta`` (role, fold,
    logit source, uncertainty statistics, image hash, SBF-SEM extras). ``n_candidate_discontinuities``,
    ``triage_sharp_flanked_focal_discontinuities`` and the ``crosscheck_*`` columns count ``G_candidate`` gaps only;
    the ``G_unresolved_other`` gaps are in ``triage_unresolved_other_discontinuities`` and the
    ``crosscheck_unresolved_other_*`` columns (``meta['crosscheck_unresolved_other']``).

    Resolution guard: above 10 nm/px every sub-lamina width column and every ultrastructure column must be empty;
    a populated one raises ``ValueError`` (the E1 record already abstains them)."""
    td, tr = morph['tau_densa'], morph['tau_rail']
    un, unr = td['unfiltered_dual_plus_grazing'], tr['unfiltered_dual_plus_grazing']
    rb, co, dl = morph['regime_breakdown'], morph['continuity'], morph['dual_lamina_topology']
    ut, sg, st = morph['ultrastructure_taxonomy'], morph['segmentation'], morph['sites']
    tri, irr = morph['irregularity_triage_counts'], morph['irregularity_counts']
    arch = morph.get('archetype_projection') or {}
    vf = ut.get('valid_bm_fractions') or {}
    sep = dl['inter_lamina_sep_nm']
    unc = meta.get('uncertainty') or {}

    def u(kind: str, key: str) -> Any:
        return (unc.get(kind) or {}).get(key)

    row = {
        'frame_id': morph['frame_id'], 'modality': morph['modality'], 'role': meta.get('role'),
        'fold': meta.get('fold'), 'pixel_size_nm': morph['pixel_size_nm'], 'tier': morph['tier'],
        'is_measurable_pitch': morph['is_measurable_pitch'], 'measurement_tier': morph['measurement_tier'],
        'logit_source': meta.get('logit_source'), 'threshold_logit': sg['threshold_logit'],
        'n_models': sg['n_models'], 'mask_area_pct': 100.0 * sg['mask_area_frac'],
        'centerline_length_um': sg['centerline_length_um'], 'n_sites': st['n_sites'],
        'n_candidate_sites': st['n_candidate_sites'], 'max_sites': st['max_sites'],
        'mean_site_spacing_nm': st['mean_site_spacing_nm'], 'curvature_available': st['curvature_available'],
        'within_fold_3seed_std_centerline_mean': u('within_fold_3seed_std', 'mean'),
        'within_fold_3seed_std_centerline_median': u('within_fold_3seed_std', 'median'),
        'within_fold_3seed_std_centerline_iqr': u('within_fold_3seed_std', 'iqr'),
        'cross_fold_12ckpt_std_centerline_mean': u('cross_fold_12ckpt_std', 'mean'),
        'cross_fold_12ckpt_std_centerline_median': u('cross_fold_12ckpt_std', 'median'),
        'cross_fold_12ckpt_std_centerline_iqr': u('cross_fold_12ckpt_std', 'iqr'),
        'width_status': td['status'], 'tau_densa_n_sites_M_dual': td['n_sites'],
        'tau_densa_median_nm': td['descriptive_median_nm'], 'tau_densa_iqr_nm': td['descriptive_iqr_nm'],
        'tau_densa_p10_nm': td['descriptive_p10_nm'], 'tau_densa_p90_nm': td['descriptive_p90_nm'],
        'tau_densa_unfiltered_n_sites': un['n_sites'], 'tau_densa_unfiltered_median_nm': un['median_nm'],
        'tau_densa_unfiltered_iqr_nm': un['iqr_nm'], 'tau_densa_unfiltered_p10_nm': un['p10_nm'],
        'tau_densa_unfiltered_p90_nm': un['p90_nm'], 'tau_rail_median_nm': tr['descriptive_median_nm'],
        'tau_rail_unfiltered_median_nm': unr['median_nm'], 'w_sharp_nm': rb['w_sharp_nm'],
        'sharp_M_dual_frac': rb['sharp_M_dual_frac'], 'grazing_frac': rb['grazing_frac'],
        'single_flank_frac': rb['single_flank_frac'],
        'low_contrast_or_unmeasurable_frac': rb['low_contrast_or_unmeasurable_frac'],
        'excluded_tier_fov_collagen_frac': rb['excluded_tier_fov_collagen_frac'],
        'ultra_available': bool(ut.get('available')), 'ultra_n_valid_bm_sites': ut.get('n_valid_bm_sites'),
        'ultra_classic_trilaminar_frac': vf.get('classic_trilaminar'),
        'ultra_single_compact_dark_band_frac': vf.get('single_compact_dark_band'),
        'ultra_broad_oblique_grazing_ramp_frac': vf.get('broad_oblique_grazing_ramp'),
        'C_lo': co['C_lo'], 'C_hi': co['C_hi'], 'continuity_status': co['continuity_status'],
        'n_branches': co['n_branches'], 'median_run_um': co['median_run_um'], 'max_run_um': co['max_run_um'],
        'fragmentation_per_10um': co['fragmentation_per_10um'], 'n_gaps': co['n_gaps'],
        'split_paired_site_frac': dl['split_paired_site_frac'], 'fused_site_frac': dl['fused_site_frac'],
        'fused_vs_split_length_ratio': dl['fused_vs_split_length_ratio'],
        'inter_lamina_sep_median_nm': sep['median'], 'inter_lamina_sep_iqr_nm': sep['iqr'],
        'n_junctions': dl['fusion_bifurcation_junctions']['n_junctions'],
        'junction_density_per_10um': dl['fusion_bifurcation_junctions']['density_per_10um'],
        'triage_imaging_grazing_abstentions': tri['imaging_grazing_abstentions'],
        'triage_sharp_flanked_focal_discontinuities': tri['sharp_flanked_focal_discontinuities'],
        'triage_unresolved_other_discontinuities': tri['unresolved_other_discontinuities'],
        'triage_continuous_structural_irregularities': tri['continuous_structural_irregularities'],
        'n_attenuation_thinning': irr['attenuation_thinning'], 'n_focal_thickening': irr['focal_thickening'],
        'n_high_curvature_folding': irr['high_curvature_folding'],
        'n_candidate_discontinuities': irr['candidate_discontinuities'],
        'archetype_n_projected': arch.get('n_projected') if arch.get('available') else None,
        'archetype_fractions': (';'.join(f'{t:.4f}' for t in arch['cluster_fractions'])
                                if arch.get('available') and arch.get('n_projected') else None),
        'slice_index': meta.get('slice_index'), 'registration_shift_norm_px': meta.get('registration_shift_norm_px'),
        'crosscheck_3d_bounded_opening': (meta.get('crosscheck') or {}).get('3d_bounded_opening'),
        'crosscheck_multi_slice_gap': (meta.get('crosscheck') or {}).get('multi_slice_gap'),
        'crosscheck_single_slice_or_edge': (meta.get('crosscheck') or {}).get('single_slice_or_edge'),
        **{f'crosscheck_unresolved_other_{k}': (meta.get('crosscheck_unresolved_other') or {}).get(k)
           for k in MC.CROSSCHECK_CLASSES},
        'image_sha256': meta.get('image_sha256')}
    if float(morph['pixel_size_nm']) > MC.LOW_MAG_ABSTAIN_PX_NM:
        filled = [c for c in (*_WIDTH_COLUMNS, *_ULTRA_COLUMNS, 'archetype_n_projected', 'archetype_fractions')
                  if row[c] is not None]
        if filled or row['ultra_available'] or row['width_status'] != MC.LOW_MAG_STATUS:
            raise ValueError(f'{morph["frame_id"]}: low-magnification frame carries sub-lamina values {filled}')
    if set(row) != set(ATLAS_COLUMNS):
        raise RuntimeError('atlas row does not match ATLAS_COLUMNS')
    return row


def write_atlas_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as stream:
        wr = csv.writer(stream, lineterminator='\n')
        wr.writerow(ATLAS_COLUMNS)
        for r in rows:
            wr.writerow([MC._cell(r[c]) for c in ATLAS_COLUMNS])
    return {'name': path.name, 'rows': len(rows), 'columns': len(ATLAS_COLUMNS), 'sha256': sha256_file(path)}


def _sum(rows: Sequence[Mapping[str, Any]], key: str) -> float:
    return float(sum(_f(r[key]) or 0.0 for r in rows))


def _site_pool(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Pooled site-level apparent widths of one stratum (measurable pitch only)."""
    out = {}
    for label, classes in (('M_dual', ('M_dual',)), ('unfiltered_dual_plus_grazing', bio.UNFILTERED_SITE_CLASSES)):
        sel = [r for r in records if r['qa_covariates']['site_class'] in classes]
        out[label] = {'tau_densa_nm': dist_stats([r['physical_features']['tau_densa_nm'] for r in sel]),
                      'tau_rail_nm': dist_stats([r['physical_features']['tau_rail_nm'] for r in sel])}
    return out


def _ultra_pool(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    counts = {c: 0 for c in MC.ULTRA_CLASSES}
    for r in records:
        cls = r['biological_tags']['ultrastructure_class']
        if cls in counts:
            counts[cls] += 1
    n_bm = sum(counts[c] for c in MC.ULTRA_ACTIVE_CLASSES)
    return {'n_sites': len(records), 'n_valid_bm_sites': int(n_bm), 'counts': counts,
            'valid_bm_fractions': {c: (counts[c] / n_bm if n_bm else None) for c in MC.ULTRA_ACTIVE_CLASSES}}


def _topology_pool(rows: Sequence[Mapping[str, Any]], records: Sequence[Mapping[str, Any]],
                   morphs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    fused = sum(_f(m['dual_lamina_topology']['fused_length_um']) or 0.0 for m in morphs)
    split = sum(_f(m['dual_lamina_topology']['split_paired_length_um']) or 0.0 for m in morphs)
    length = _sum(rows, 'centerline_length_um')
    n_j = int(_sum(rows, 'n_junctions'))
    n_sites = len(records)
    n_split = sum(bool(r['biological_tags']['is_paired_interstitial']) for r in records)
    return {'n_images': len(rows), 'n_sites': n_sites, 'n_split_paired_sites': int(n_split),
            'split_paired_site_frac': (n_split / n_sites if n_sites else None),
            'fused_length_um': fused, 'split_paired_length_um': split,
            'fused_vs_split_length_ratio': (fused / split if split > 0 else None),
            'inter_lamina_sep_nm': dist_stats([r['biological_tags']['inter_lamina_sep_nm'] for r in records]),
            'n_junctions': n_j, 'centerline_length_um': length,
            'junction_density_per_10um': (n_j / (length / 10.0) if length > 0 else None),
            'per_image_split_paired_site_frac': dist_stats([r['split_paired_site_frac'] for r in rows]),
            'note': 'topology of the predicted masks (apparent 2D): split_paired = candidate thick-side '
                    'interstitial dual lamina, fused_single = candidate thin-side fused barrier'}


def _stratum(rows: Sequence[Mapping[str, Any]], records: Sequence[Mapping[str, Any]],
             morphs: Sequence[Mapping[str, Any]], *, measurable: bool) -> dict[str, Any]:
    """Summary of one resolution / modality stratum. Detection-only strata carry ``None`` for every sub-lamina
    width and ultrastructure entry."""
    length = _sum(rows, 'centerline_length_um')
    n_breaks = sum(int(m['continuity']['n_noncontinuous_breaks']) for m in morphs)
    l_eval = sum(_f(m['continuity']['L_eval_um']) or 0.0 for m in morphs)
    out: dict[str, Any] = {
        'n_images': len(rows), 'frames': [r['frame_id'] for r in rows],
        'pixel_sizes_nm': sorted({float(r['pixel_size_nm']) for r in rows}), 'n_sites': len(records),
        'detection': {'centerline_length_um_total': length,
                      'centerline_length_um_per_image': dist_stats([r['centerline_length_um'] for r in rows]),
                      'mask_area_pct_per_image': dist_stats([r['mask_area_pct'] for r in rows])},
        'uncertainty_centerline': {
            'within_fold_3seed_std_mean_per_image': dist_stats([r['within_fold_3seed_std_centerline_mean']
                                                                for r in rows]),
            'cross_fold_12ckpt_std_mean_per_image': dist_stats([r['cross_fold_12ckpt_std_centerline_mean']
                                                                for r in rows])},
        'continuity': {'C_lo_per_image': dist_stats([r['C_lo'] for r in rows]),
                       'C_hi_per_image': dist_stats([r['C_hi'] for r in rows]),
                       'median_run_um_per_image': dist_stats([r['median_run_um'] for r in rows]),
                       'max_run_um': max((_f(r['max_run_um']) or 0.0 for r in rows), default=None),
                       'n_noncontinuous_breaks': int(n_breaks), 'L_eval_um_total': l_eval,
                       'fragmentation_per_10um_pooled': (n_breaks / (l_eval / 10.0) if l_eval > 0 else None),
                       'fragmentation_per_10um_per_image': dist_stats([r['fragmentation_per_10um'] for r in rows])},
        'dual_lamina_topology': _topology_pool(rows, records, morphs),
        'irregularity_triage_counts': {b: int(_sum(rows, f'triage_{b}')) for b in MC.TRIAGE_BUCKETS}}
    if measurable:
        out['sub_lamina_thickness'] = {
            'status': 'measured', 'pooled_sites': _site_pool(records),
            'per_image_median_nm': {'tau_densa_M_dual': dist_stats([r['tau_densa_median_nm'] for r in rows]),
                                    'tau_densa_unfiltered': dist_stats([r['tau_densa_unfiltered_median_nm']
                                                                        for r in rows]),
                                    'tau_rail_M_dual': dist_stats([r['tau_rail_median_nm'] for r in rows])},
            'claim_ceiling': CA.DEC39_CLAIM_CEILING}
        out['ultrastructure_taxonomy'] = dict(
            _ultra_pool(records),
            per_image_valid_bm_frac={c: dist_stats([r[f'ultra_{c}_frac'] for r in rows])
                                     for c in MC.ULTRA_ACTIVE_CLASSES},
            frozen_regime_shares_beside={'sharp_M_dual_frac': dist_stats([r['sharp_M_dual_frac'] for r in rows]),
                                         'grazing_frac': dist_stats([r['grazing_frac'] for r in rows])},
            rule='DEC-41e.2 physical-geometry rule; the frozen RD-M4 regime_breakdown is reported unchanged beside')
    else:
        out['sub_lamina_thickness'] = None
        out['ultrastructure_taxonomy'] = None
        out['abstained'] = {'status': MC.LOW_MAG_STATUS, 'sub_lamina_thickness': None, 'ultrastructure': None,
                            'reason': 'pixel size > 10 nm: detection, macro-continuity and coarse dual-lamina '
                                      'topology only'}
    return out


def summarize_atlas(rows: Sequence[Mapping[str, Any]], morphs: Mapping[str, Mapping[str, Any]],
                    records_by_frame: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """Resolution-stratified specimen summary. ``measurable_pitch_le_7_35`` holds the full morphometry of the
    high-magnification TEM frames and (separately) the SBF-SEM slices; ``detection_only_gt_10`` holds detection,
    macro-continuity and dual-lamina topology with ``None`` for every sub-lamina width and ultrastructure entry.
    TEM and SBF-SEM are never pooled."""
    def pick(pred) -> tuple[list, list, list]:
        sel = [r for r in rows if pred(r)]
        recs = [s for r in sel for s in records_by_frame[r['frame_id']]]
        return sel, recs, [morphs[r['frame_id']] for r in sel]

    tem_hi = pick(lambda r: r['modality'] == 'tem' and r['is_measurable_pitch'])
    tem_lo = pick(lambda r: r['modality'] == 'tem' and float(r['pixel_size_nm']) > MC.LOW_MAG_ABSTAIN_PX_NM)
    sbf = pick(lambda r: r['modality'] == 'sbfsem')
    other = [r['frame_id'] for r in rows if r['modality'] == 'tem' and not r['is_measurable_pitch']
             and not float(r['pixel_size_nm']) > MC.LOW_MAG_ABSTAIN_PX_NM]
    by_tier = {}
    for tier in sorted({r['tier'] for r in tem_hi[0]}, key=float):
        t = pick(lambda r, tier=tier: r['modality'] == 'tem' and r['tier'] == tier)
        by_tier[tier] = {'n_images': len(t[0]), 'n_sites': len(t[1]),
                         'tau_densa_per_image_median_nm': dist_stats([r['tau_densa_median_nm'] for r in t[0]]),
                         'tau_densa_unfiltered_per_image_median_nm':
                             dist_stats([r['tau_densa_unfiltered_median_nm'] for r in t[0]]),
                         'ultrastructure': _ultra_pool(t[1])}
    all_tem = pick(lambda r: r['modality'] == 'tem')
    return {
        'n_images': len(rows), 'n_tem': len(all_tem[0]), 'n_sbfsem': len(sbf[0]),
        'n_sites_total': sum(len(v) for v in records_by_frame.values()),
        'stratification': {'key': 'is_measurable_pitch', 'measurable_max_px_nm': MC.MEASURABLE_PITCH_PX_NM,
                           'abstain_above_px_nm': MC.LOW_MAG_ABSTAIN_PX_NM,
                           'borderline_7_to_10nm_frames': other},
        'measurable_pitch_le_7_35': {
            'tem': dict(_stratum(*tem_hi, measurable=True), by_tier=by_tier),
            'sbfsem': _stratum(*sbf, measurable=True)},
        'detection_only_gt_10': {'tem': _stratum(*tem_lo, measurable=False)},
        'specimen_wide': {
            'dual_lamina_topology': {'tem_all_legal': _topology_pool(*all_tem),
                                     'tem_measurable_pitch': _topology_pool(*tem_hi),
                                     'tem_detection_only': _topology_pool(*tem_lo),
                                     'sbfsem_7_slices': _topology_pool(*sbf),
                                     'note': 'TEM and SBF-SEM are separate modalities and are never pooled; the '
                                             'low-magnification topology is coarse'},
            'ultrastructure_taxonomy': {'tem_measurable_pitch': _ultra_pool(tem_hi[1]),
                                        'sbfsem_7_slices': _ultra_pool(sbf[1]),
                                        'tem_detection_only': None}}}


# ================================================================================================ catalogue ==
_CROSS_KEYS = ('available', 'classes', 'counts', 'per_slice', 'gap_match_nm', 'mask_radius_nm', 'n_slices')
UNRESOLVED_CROSS_LABEL = 'G_unresolved_other residual gaps, not verified sharp-flanked'


def _cross_index(block: Mapping[str, Any] | None) -> dict[tuple[str, float, float], str]:
    """``(frame_id, r, c) -> crosscheck_class`` of one 3D cross-check block."""
    out = {}
    if block and block.get('available'):
        for g in block['gaps']:
            out[(g['frame_id'], round(float(g['r_px']), 2), round(float(g['c_px']), 2))] = g['crosscheck_class']
    return out


def _cross_summary(block: Mapping[str, Any] | None, extra: Sequence[str]) -> dict[str, Any]:
    """The cross-check block without its per-gap rows (they are attached to the listed gaps)."""
    if not block:
        return {'available': False}
    return {k: block[k] for k in (*_CROSS_KEYS, *extra) if k in block}


def build_irregularity_catalogue(per_image: Sequence[Mapping[str, Any]], crosscheck: Mapping[str, Any] | None
                                 ) -> dict[str, Any]:
    """Specimen-wide four-bucket triage from the per-image E1 catalogues.

    ``per_image``: ``{'frame_id', 'modality', 'pixel_size_nm', 'irregularities'}`` per image. Bucket (a) keeps the
    imaging / grazing abstentions as counts. Bucket (b) merges the sharp-flanked focal discontinuities, which are
    ``G_candidate`` gaps only (ranked by ``core_contrast_drop_mad``; SBF-SEM entries carry their 3D cross-check
    class). Bucket (b') ``unresolved_other_discontinuities`` merges the residual ``G_unresolved_other`` gaps the
    same way, with the companion cross-check ``unresolved_other_3d_crosscheck``; they are never listed as
    sharp-flanked (DEC-41e.3). Bucket (c) merges the strict ``M_dual`` thinning / thickening hotspots (ranked by
    ``|z_thick|``, a within-image score) and the curvature peaks of the ``M_dual`` + ``M_grazing`` sites (each
    tagged with its class). Every list is a mapping ``{modality: entries}`` ranked inside the modality (at most
    ``MAX_LISTED`` each): TEM and SBF-SEM are never ranked against each other."""
    unres_cross = (crosscheck or {}).get('unresolved_other_3d_crosscheck')
    cross_by, unres_by = _cross_index(crosscheck), _cross_index(unres_cross)
    per, sharp, unres, thin, thick, curv, graz = [], [], [], [], [], [], []
    for im in per_image:
        irr, fid, mod, px = im['irregularities'], im['frame_id'], im['modality'], float(im['pixel_size_nm'])
        tri = irr['triage']
        tag = {'modality': mod, 'pixel_size_nm': px, 'is_measurable_pitch': bool(px <= MC.MEASURABLE_PITCH_PX_NM)}
        for bucket, name, dest, index, classes in (
                ('sharp_flanked_focal_discontinuities', 'sharp_flanked_focal_discontinuity', sharp, cross_by,
                 MC.SHARP_GAP_CLASSES),
                ('unresolved_other_discontinuities', 'unresolved_other_discontinuity', unres, unres_by,
                 MC.UNRESOLVED_GAP_CLASSES)):
            for g in tri[bucket]['gaps']:
                if g['site_or_gap_class'] not in classes:
                    raise ValueError(f'{fid}: {g["site_or_gap_class"]} gap listed in {bucket}')
                e = dict(g, **tag, bucket=name, rank_in_image=g.get('rank'))
                if mod == 'sbfsem':
                    e['crosscheck_class'] = index.get((fid, round(float(g['r_px']), 2), round(float(g['c_px']), 2)))
                dest.append(e)
        for cat, dest in (('attenuation_thinning', thin), ('focal_thickening', thick),
                          ('high_curvature_folding', curv)):
            for h in irr[cat]['hotspots']:
                dest.append(dict(h, **tag, bucket=cat, rank_in_image=h.get('rank')))
        for cat in ('attenuation_thinning', 'focal_thickening'):
            for h in irr[cat]['abstained_grazing']:
                graz.append(dict(h, **tag, bucket=f'abstained_grazing_{cat}', rank_in_image=h.get('rank')))
        ia, sf, uo, cs = (tri[b] for b in MC.TRIAGE_BUCKETS)
        per.append({'frame_id': fid, **tag, 'width_hotspot_status': irr['width_hotspot_status'],
                    'imaging_grazing_abstentions': {'n_grazing_gaps': ia['n_grazing_gaps'],
                                                    'n_grazing_widening_thinning_sites':
                                                        ia['n_grazing_widening_thinning_sites']},
                    'sharp_flanked_focal_discontinuities': {'n_gaps': sf['n_gaps']},
                    'unresolved_other_discontinuities': {'n_gaps': uo['n_gaps']},
                    'continuous_structural_irregularities': {
                        'n_attenuation_M_dual': cs['strict_M_dual']['n_attenuation'],
                        'n_thickening_M_dual': cs['strict_M_dual']['n_thickening'],
                        'n_curvature_sites': irr['high_curvature_folding']['n_total'],
                        'n_curvature_listed': len(irr['high_curvature_folding']['hotspots'])}})

    def ranked(rows: list[dict[str, Any]], key) -> dict[str, list[dict[str, Any]]]:
        out: dict[str, list[dict[str, Any]]] = {}
        for mod in sorted({e['modality'] for e in rows}):
            sel = sorted((e for e in rows if e['modality'] == mod),
                         key=lambda e: (-key(e), e['frame_id'], e['r_px'], e['c_px']))
            for i, e in enumerate(sel, start=1):
                e['rank'] = i
            out[mod] = sel[:MAX_LISTED]
        return out

    sharp = ranked(sharp, lambda e: float(e['severity_score']))
    unres = ranked(unres, lambda e: float(e['severity_score']))
    thin = ranked(thin, lambda e: abs(float(e['severity_score'])))
    thick = ranked(thick, lambda e: abs(float(e['severity_score'])))
    curv = ranked(curv, lambda e: float(e['severity_score']))
    graz = ranked(graz, lambda e: abs(float(e['severity_score'])))

    def tot(bucket: str, key: str) -> int:
        return int(sum(p[bucket][key] for p in per))

    by_mod = {}
    for mod in sorted({p['modality'] for p in per}):
        sel = [p for p in per if p['modality'] == mod]
        by_mod[mod] = {'n_images': len(sel),
                       'imaging_grazing_abstentions': int(sum(sum(p['imaging_grazing_abstentions'].values())
                                                              for p in sel)),
                       'sharp_flanked_focal_discontinuities':
                           int(sum(p['sharp_flanked_focal_discontinuities']['n_gaps'] for p in sel)),
                       'unresolved_other_discontinuities':
                           int(sum(p['unresolved_other_discontinuities']['n_gaps'] for p in sel)),
                       'continuous_structural_irregularities':
                           int(sum(p['continuous_structural_irregularities']['n_attenuation_M_dual']
                                   + p['continuous_structural_irregularities']['n_thickening_M_dual'] for p in sel))}
    return {
        'schema': SCHEMA, 'buckets': list(MC.TRIAGE_BUCKETS), 'n_images': len(per), 'counts_by_modality': by_mod,
        'imaging_grazing_abstentions': {
            'n_grazing_gaps': tot('imaging_grazing_abstentions', 'n_grazing_gaps'),
            'n_grazing_widening_thinning_sites': tot('imaging_grazing_abstentions',
                                                     'n_grazing_widening_thinning_sites'),
            'top_grazing_width_outliers': graz,
            'note': 'oblique-section or low-contrast imaging abstentions; counted and listed apart (|z_thick| of '
                    'M_grazing sites, largest first), never called a biological break or a structural hotspot'},
        'sharp_flanked_focal_discontinuities': {
            'n_total': tot('sharp_flanked_focal_discontinuities', 'n_gaps'),
            'gap_classes': list(MC.SHARP_GAP_CLASSES), 'criteria': MC.EVIDENCE_SHARP_CRITERIA,
            'n_listed_by_modality': {m: len(v) for m, v in sharp.items()},
            'ranking': 'core_contrast_drop_mad, highest first, inside each modality', 'gaps': sharp,
            'sbfsem_3d_crosscheck': _cross_summary(crosscheck, ('sharp_gap_classes', 'matching_gap_classes',
                                                                'n_sharp_discontinuities', 'note')),
            'note': 'G_candidate gaps only (sharp dual flanks verified by the frozen CA gap classifier): candidates '
                    'for visual review, never confirmed pores; G_unresolved_other gaps are in '
                    'unresolved_other_discontinuities'},
        'unresolved_other_discontinuities': {
            'n_total': tot('unresolved_other_discontinuities', 'n_gaps'),
            'gap_classes': list(MC.UNRESOLVED_GAP_CLASSES), 'criteria': MC.UNRESOLVED_CRITERIA,
            'n_listed_by_modality': {m: len(v) for m, v in unres.items()},
            'ranking': 'core_contrast_drop_mad, highest first, inside each modality', 'gaps': unres,
            'sbfsem_3d_crosscheck': dict(_cross_summary(unres_cross, ('target_gap_classes', 'matching_gap_classes',
                                                                      'n_unresolved_discontinuities', 'note')),
                                         **({'label': UNRESOLVED_CROSS_LABEL} if unres_cross else {})),
            'note': 'residual G_unresolved_other gaps: the frozen CA gap classifier did not verify sharp dual '
                    'flanks / an abrupt termination at their endpoints, so they are not sharp-flanked focal '
                    'discontinuities and get no sharp_flanked_focal_discontinuity crop card; listed apart for '
                    'visual review under the frozen w_sharp gate, never confirmed pores or breaks'},
        'continuous_structural_irregularities': {
            'n_attenuation_M_dual': tot('continuous_structural_irregularities', 'n_attenuation_M_dual'),
            'n_thickening_M_dual': tot('continuous_structural_irregularities', 'n_thickening_M_dual'),
            'n_curvature_listed': tot('continuous_structural_irregularities', 'n_curvature_listed'),
            'ranking': '|z_thick| (frame-robust, within-image score), largest first; curvature in rad/um; '
                       'ranked inside each modality',
            'attenuation_thinning': thin, 'focal_thickening': thick, 'high_curvature_folding': curv,
            'curvature_note': 'three-point curvature at the 10 nm arc step of a pixel skeleton is quantised, so '
                              'equal top values are common; a peak is a candidate fold for visual review',
            'note': 'width hotspots: strict M_dual sites only (M_grazing width outliers are bucket (a)); '
                    'curvature peaks: the per-image top list over M_dual + M_grazing sites, each entry carrying '
                    'its site class (curvature is a centreline property); z_thick is standardised inside each '
                    'image, so the pooled order compares within-image extremeness; width hotspots are abstained '
                    'above 10 nm/px'},
        'per_image': per, 'claim_ceiling': CA.DEC39_CLAIM_CEILING, 'claim_notes': list(MC.CLAIM_NOTES),
        'attribution': MC.ATTRIBUTION}


def select_top_crops(catalogue: Mapping[str, Any], n: int = TOP_CROPS,
                     modality_quota: Sequence[tuple[str, int]] = CROP_MODALITY_QUOTA) -> list[dict[str, Any]]:
    """The ``n`` hotspots that get a crop card. Each modality has a share (TEM 8, SBF-SEM 4). Inside a modality
    the cards are taken one at a time, round-robin over the kinds ``CROP_KINDS`` and top-ranked first, with at most
    two cards per image and kind while other candidates remain. SBF-SEM discontinuities whose 3D cross-check class is
    ``3d_bounded_opening`` come before the other SBF-SEM discontinuities. Places a modality cannot fill go to the
    other one. Only ``G_candidate`` gaps can become a ``sharp_flanked_focal_discontinuity`` card: the
    ``unresolved_other_discontinuities`` bucket is never a card source, and an empty kind is skipped."""
    cs = catalogue['continuous_structural_irregularities']
    sources = {CROP_KINDS[0]: {m: [e for e in v if e['site_or_gap_class'] in MC.SHARP_GAP_CLASSES]
                               for m, v in catalogue['sharp_flanked_focal_discontinuities']['gaps'].items()},
               **{k: cs[k] for k in CROP_KINDS[1:]}}
    chosen: list[dict[str, Any]] = []
    used: set[tuple[str, str, float, float]] = set()

    def fill(mod: str, target: int) -> None:
        pools = {k: list(sources[k].get(mod, [])) for k in CROP_KINDS}
        if mod == 'sbfsem':
            pools[CROP_KINDS[0]].sort(key=lambda e: (e.get('crosscheck_class') != '3d_bounded_opening', e['rank']))

        def have() -> int:
            return sum(c['modality'] == mod for c in chosen)

        for cap in (2, None):
            progress = True
            while progress and have() < target and len(chosen) < n:
                progress = False
                for kind in CROP_KINDS:
                    if have() >= target or len(chosen) >= n:
                        break
                    per_image: dict[str, int] = {}
                    for c in chosen:
                        if c['kind'] == kind and c['modality'] == mod:
                            per_image[c['frame_id']] = per_image.get(c['frame_id'], 0) + 1
                    for e in pools[kind]:
                        key = (kind, e['frame_id'], float(e['r_px']), float(e['c_px']))
                        if key in used or (cap is not None and per_image.get(e['frame_id'], 0) >= cap):
                            continue
                        used.add(key)
                        chosen.append({'kind': kind, 'frame_id': e['frame_id'], 'modality': e['modality'],
                                       'pixel_size_nm': e['pixel_size_nm'], 'r_px': float(e['r_px']),
                                       'c_px': float(e['c_px']), 'severity_score': float(e['severity_score']),
                                       'severity_metric': e['severity_metric'],
                                       'site_or_gap_class': e['site_or_gap_class'],
                                       'rank_in_kind_and_modality': e['rank'],
                                       'crosscheck_class': e.get('crosscheck_class')})
                        progress = True
                        break

    for mod, share in modality_quota:
        fill(mod, share)
    for mod, _ in modality_quota:
        fill(mod, n)
    return chosen[:n]
