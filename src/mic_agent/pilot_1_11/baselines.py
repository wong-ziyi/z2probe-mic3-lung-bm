"""CPU baselines (B-5): raw brush, constant median, Sato ridge and a two-stage random forest, leave one frame out."""
from __future__ import annotations

import importlib.util
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
from skimage.filters import sato
from skimage.morphology import skeletonize

CANONICAL_NM = 5.0
NOT_RUN = 'not_run_dec35a_0_gpu_cap'


@dataclass(frozen=True)
class ForestConfig:
    scales_nm: tuple[float, ...] = (10.0, 25.0, 50.0)
    lowpass_nm: float = 4.0
    trees: int = 40
    depth: int = 12
    min_leaf: int = 20
    per_class_per_frame: int = 2500
    collar_nm: float = 100.0
    background_nm: tuple[float, float] = (200.0, 450.0)
    predict_within_nm: float = 900.0
    threshold: float = 0.5
    seed: int = 111

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def constant_loo(medians: dict[str, float], groups: dict[str, str]) -> dict[str, float]:
    """For each frame, the median of the other frames' medians. No frame of the same group contributes."""
    out = {}
    for f in medians:
        rest = [v for g, v in medians.items() if groups[g] != groups[f] and np.isfinite(v)]
        out[f] = float(np.median(rest)) if rest else float('nan')
    return out


def trinary_supervision(shape: tuple[int, int], pts: np.ndarray, nrm: np.ndarray, left_nm: np.ndarray, right_nm: np.ndarray,
                        dual: np.ndarray, painted: np.ndarray, px_nm: float, cfg: ForestConfig) -> np.ndarray:
    """1 = central half of accepted bands, 0 = presumed background 200-450 nm away, 255 = everything else.

    "Background" is tissue nobody reviewed, so the zeros are presumed negatives for training only, never for scoring.
    """
    out = np.full(shape, 255, np.uint8)
    if not dual.any():
        return out
    centre = pts[dual] + nrm[dual] * (0.5 * (left_nm + right_nm)[dual] / px_nm)[:, None]
    half = 0.25 * (right_nm - left_nm)[dual]
    far = cfg.background_nm[1] / px_nm
    lo = np.maximum(np.floor(centre.min(0) - far).astype(int), 0)
    hi = np.minimum(np.ceil(centre.max(0) + far).astype(int) + 1, shape)
    rr, cc = np.mgrid[lo[0]:hi[0], lo[1]:hi[1]]
    d, idx = cKDTree(centre).query(np.c_[rr.ravel(), cc.ravel()], distance_upper_bound=far)
    d = d.reshape(rr.shape) * px_nm
    idx = idx.reshape(rr.shape)
    sub = np.full(rr.shape, 255, np.uint8)
    clear = distance_transform_edt(~painted)[lo[0]:hi[0], lo[1]:hi[1]] * px_nm > cfg.collar_nm
    sub[(d >= cfg.background_nm[0]) & (d <= cfg.background_nm[1]) & clear] = 0
    ok = np.isfinite(d)
    sub[ok & (d <= half[np.minimum(idx, len(half) - 1)])] = 1
    out[lo[0]:hi[0], lo[1]:hi[1]] = sub
    return out


def canonical(img: np.ndarray, px_nm: float, cfg: ForestConfig, order: int = 1) -> np.ndarray:
    """Common low-pass, then resampling to 5.0 nm/px. Model input only; no thickness is read on this grid."""
    src = gaussian_filter(img, cfg.lowpass_nm / px_nm) if order else img
    n = [int(np.floor((s - 1) * px_nm / CANONICAL_NM)) + 1 for s in img.shape]
    r, c = np.meshgrid(np.arange(n[0]) * CANONICAL_NM / px_nm, np.arange(n[1]) * CANONICAL_NM / px_nm, indexing='ij')
    return map_coordinates(src, [r, c], order=order, mode='nearest')


def base_features(can: np.ndarray, level: float, scale: float, cfg: ForestConfig) -> np.ndarray:
    x = ((can - level) / scale).astype(np.float32)
    out = []
    for s in cfg.scales_nm:
        g = gaussian_filter(x, s / CANONICAL_NM)
        gr, gc = np.gradient(g)
        hrr, hrc = np.gradient(gr)
        _, hcc = np.gradient(gc)
        tr, det = hrr + hcc, np.sqrt(((hrr - hcc) / 2) ** 2 + hrc ** 2)
        sd = np.sqrt(np.maximum(gaussian_filter(x * x, s / CANONICAL_NM) - g * g, 0))
        out += [g, np.hypot(gr, gc), tr / 2 + det, tr / 2 - det, sd]
    return np.stack(out, -1).astype(np.float32)


def prob_features(prob: np.ndarray, cfg: ForestConfig) -> np.ndarray:
    return np.stack([prob] + [gaussian_filter(prob, s / CANONICAL_NM) for s in cfg.scales_nm], -1).astype(np.float32)


def _fit(x: np.ndarray, y: np.ndarray, cfg: ForestConfig, seed: int):
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(cfg.trees, max_depth=cfg.depth, min_samples_leaf=cfg.min_leaf, class_weight='balanced',
                                  random_state=seed, n_jobs=1).fit(x, y)


def _coarse_prob(model, feat: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Stage-1 probability on every second canonical pixel of ``region``, interpolated back (a speed shortcut)."""
    sub = np.zeros(feat.shape[:2], np.float32)
    f2, r2 = feat[::2, ::2], region[::2, ::2]
    p = np.zeros(r2.shape, np.float32)
    if r2.any():
        p[r2] = model.predict_proba(f2[r2])[:, 1]
    r, c = np.indices(sub.shape) / 2.0
    return map_coordinates(p, [r, c], order=1, mode='nearest', output=np.float32)


def forest_fold(feats: dict[str, np.ndarray], labels: dict[str, np.ndarray], regions: dict[str, np.ndarray], test: str,
                train: list[str], cfg: ForestConfig) -> np.ndarray:
    """RFS1 then RFS2 for one held-out frame. RFS2 only ever sees stage-1 maps of frames that stage 1 was not fitted on."""
    if test in train:
        raise ValueError('the held-out frame is in the training set')
    rng = np.random.default_rng([cfg.seed, sum(map(ord, test))])
    pick = {}
    for f in train:
        idx = []
        for k in (0, 1):
            w = np.flatnonzero(labels[f].ravel() == k)
            idx.append(rng.choice(w, min(len(w), cfg.per_class_per_frame), replace=False))
        pick[f] = np.concatenate(idx)
    flat = lambda a: a.reshape(-1, a.shape[-1])
    halves = [sorted(train)[::2], sorted(train)[1::2]]
    stage1 = [_fit(np.concatenate([flat(feats[f])[pick[f]] for f in h]),
                   np.concatenate([labels[f].ravel()[pick[f]] for f in h]), cfg, cfg.seed + i) for i, h in enumerate(halves)]
    xs, ys = [], []
    for i, h in enumerate(halves):
        for f in h:
            prob = _coarse_prob(stage1[1 - i], feats[f], regions[f])
            xs.append(np.concatenate([flat(feats[f])[pick[f]], flat(prob_features(prob, cfg))[pick[f]]], 1))
            ys.append(labels[f].ravel()[pick[f]])
    stage2 = _fit(np.concatenate(xs), np.concatenate(ys), cfg, cfg.seed + 2)
    prob = 0.5 * (_coarse_prob(stage1[0], feats[test], regions[test]) + _coarse_prob(stage1[1], feats[test], regions[test]))
    return _coarse_prob(stage2, np.concatenate([feats[test], prob_features(prob, cfg)], -1), regions[test])


def to_native(can: np.ndarray, shape: tuple[int, int], px_nm: float) -> np.ndarray:
    r, c = np.indices(shape) * (px_nm / CANONICAL_NM)
    return map_coordinates(can, [r, c], order=1, mode='nearest', output=np.float32)


def width_at_sites(mask: np.ndarray, pts: np.ndarray, px_nm: float, match_nm: float = 50.0) -> np.ndarray:
    """2 x EDT at the nearest skeleton pixel within 50 nm; NaN where the baseline found nothing."""
    out = np.full(len(pts), np.nan)
    sk = np.argwhere(skeletonize(mask))
    if len(sk):
        edt = distance_transform_edt(mask)
        d, i = cKDTree(sk).query(pts)
        ok = d * px_nm <= match_nm
        out[ok] = 2.0 * edt[sk[i[ok], 0], sk[i[ok], 1]] * px_nm
    return out


def load_sato_module(repo: Path):
    spec = importlib.util.spec_from_file_location('_mic_1_11_eval_for_pilot', repo / 'scripts' / 'mic_1_11_eval.py')
    mod = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def sato_baseline(img: np.ndarray, px_nm: float, repo: Path, polarity: str) -> tuple[np.ndarray, np.ndarray]:
    """(mask from the existing calibrated Sato + adaptive threshold, ridge response at the same physical scales)."""
    mask, _ = load_sato_module(repo).segment_classical_sato(img, px_nm, polarity=polarity)
    sig = np.linspace(max(0.8, 0.22 * max(2.0, 30.0 / px_nm)), 0.40 * 200.0 / px_nm, 6)
    return mask, sato(img, sigmas=sig, black_ridges=polarity == 'dark', mode='reflect').astype(np.float32)


def response_at_sites(resp: np.ndarray, pts: np.ndarray, nrm: np.ndarray, px_nm: float, reach_nm: float = 50.0) -> np.ndarray:
    o = np.arange(-reach_nm, reach_nm + 1e-6, 5.0) / px_nm
    v = map_coordinates(resp, [pts[:, :1] + nrm[:, :1] * o, pts[:, 1:] + nrm[:, 1:] * o], order=1, mode='nearest')
    return v.max(1)
