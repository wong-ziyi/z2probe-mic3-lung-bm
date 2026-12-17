"""SPEC-1.11-RD-04 Level-2 compartment prior: frozen DINOv2 patch tokens -> fold-safe PCA / spherical k-means -> B(x).

Plan: ``knowledge/handoff/plan_1_11_redesigned_roadmap.md`` section 3.2 (Level 2), authorization ``DEC-41``.

* **Backbone (Tier-1, Apache-2.0).** ``facebook/dinov2-small`` at the pinned revision, loaded offline
  (``local_files_only=True``, no download). Optional backbones are recorded, not run: ``H-optimus-0`` (``timm`` is
  absent) and ``EM-DINO`` (external Drive weights, ``UNVERIFIED_EXTERNAL_WEIGHT_LICENCE``, DEC-39a).
* **Constant physical field of view.** Tiles of ``FOV_NM = 1750 nm`` (native ``tile = clip(round(FOV_NM / px), 64,
  min(H, W))`` px, stride ``tile // 2``) are resized to ``224 x 224`` strictly as DINOv2 input; the patch tokens
  (CLS excluded: ``last_hidden_state[:, 1:, :]``, ``16 x 16 x 384``) are L2-normalised. Nothing morphometric is ever read
  from the resized grid: ``B(x)`` is projected back to the native tile grid and Hann-blended.
* **Grey-to-RGB.** The DINOv2 input is ``g = clip((img - p1) / (p99 - p1), 0, 1)`` replicated to ``(g, g, g)`` and
  ImageNet-normalised, where ``p1 / p99`` are the frame's 1st / 99th intensity percentiles (a crop of a frame uses the
  whole frame's percentiles). This is exactly invariant to a global gain / offset, not to a gamma change.
* **Fold-safe fit.** ``fit_fold_l2_model`` fits a 32-component PCA and an L2-normalised spherical k-means (``k = 4``)
  on an equal number of token samples per frame, **only** on the training-fold reviewed frames; it raises if a
  validation frame, a fold-locked overlap neighbour (``19, 20, 37``) or a reserved prospective frame is offered.
  Validation / ``05`` / unlabelled frames are transformed with the fitted model, never refitted.
* **Interface prior.** Soft memberships ``P_k = softmax(cos(f, mu_k) / 0.1)``; on each tile's token grid
  ``B = sqrt(sum_k |grad_nm P_k|^2)`` (gradient in physical units, reported per micrometre), bilinearly projected to the
  native tile grid and Hann-blended over tiles.
* **Nuisance audit.** ``audit_l2_nuisance`` correlates per-frame and per-tile ``B`` summaries (mean, p95, SD) with
  ``log(pixel_size_nm)``, frame / tile MAD and the tile-seam discontinuity ratio; ``max |r| > 0.50`` flags nuisance
  clustering (a B3 kill switch).
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np

VFM_ID = 'facebook/dinov2-small'
VFM_REVISION = 'ed25f3a31f01632728cabb09d1542f84ab7b0056'
VFM_LICENCE = 'Apache-2.0'
OPTIONAL_BACKBONES = {
    'H-optimus-0': 'SKIPPED_OPTIONAL: timm absent',
    'EM-DINO': 'SKIPPED_OPTIONAL: UNVERIFIED_EXTERNAL_WEIGHT_LICENCE per DEC-39a',
}
FOV_NM = 1750.0
MIN_TILE_PX = 64
VFM_INPUT_PX = 224
VFM_PATCH_PX = 14
TOKEN_GRID = VFM_INPUT_PX // VFM_PATCH_PX          # 16
TOKEN_DIM = 384
N_PCA = 32
K_CLUSTERS = 4
SOFTMAX_TAU = 0.1
TOKENS_PER_FRAME = 4096
KMEANS_N_INIT = 8
KMEANS_MAX_ITER = 100
GREY_PERCENTILES = (1.0, 99.0)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
NUISANCE_R_MAX = 0.50
B_UNIT = 'per micrometre (|grad P| summed over k, gradient in 1/um)'
FIT_SEED = 2026


# ================================================================================================ backbone ==
def vfm_provenance() -> dict[str, Any]:
    return {'model_id': VFM_ID, 'revision': VFM_REVISION, 'licence': VFM_LICENCE, 'local_files_only': True,
            'downloads': 0, 'token_source': 'last_hidden_state[:, 1:, :] (CLS excluded; dinov2-small has no '
            'register tokens)', 'token_grid': [TOKEN_GRID, TOKEN_GRID], 'token_dim': TOKEN_DIM,
            'input_px': VFM_INPUT_PX, 'optional_backbones': dict(OPTIONAL_BACKBONES)}


def load_dinov2(device):
    """Pinned ``facebook/dinov2-small`` from the local Hugging Face cache only (offline; raises if absent)."""
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    from transformers import AutoModel
    model = AutoModel.from_pretrained(VFM_ID, revision=VFM_REVISION, local_files_only=True)
    cfg = model.config
    if (cfg.hidden_size, cfg.patch_size, getattr(cfg, 'num_register_tokens', 0) or 0) != (TOKEN_DIM, VFM_PATCH_PX, 0):
        raise RuntimeError(f'unexpected DINOv2 config: hidden {cfg.hidden_size}, patch {cfg.patch_size}')
    return model.to(device).eval()


# ================================================================================================ tiling ==
def tile_size_px(shape_hw: Sequence[int], px_nm: float, fov_nm: float = FOV_NM) -> int:
    px = float(px_nm)
    if not math.isfinite(px) or px <= 0:
        raise ValueError(f'px_nm must be finite and > 0, got {px_nm!r}')
    return int(np.clip(round(fov_nm / px), MIN_TILE_PX, min(int(shape_hw[0]), int(shape_hw[1]))))


def tile_starts(n: int, tile: int, stride: int) -> list[int]:
    if n <= tile:
        return [0]
    out = list(range(0, n - tile + 1, stride))
    if out[-1] != n - tile:
        out.append(n - tile)
    return out


def tile_boxes(shape_hw: Sequence[int], px_nm: float, fov_nm: float = FOV_NM) -> tuple[int, list[tuple[int, int]]]:
    """``(tile_px, [(r0, c0), ...])``: constant-physical-FOV tiles with stride ``tile // 2`` covering the frame."""
    h, w = int(shape_hw[0]), int(shape_hw[1])
    t = tile_size_px((h, w), px_nm, fov_nm)
    s = max(1, t // 2)
    return t, [(r, c) for r in tile_starts(h, t, s) for c in tile_starts(w, t, s)]


def grey_stats(img: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(np.asarray(img, dtype=np.float64), GREY_PERCENTILES)
    return float(lo), float(max(hi, lo + 1e-6))


def grey_unit(img: np.ndarray, stats: tuple[float, float] | None = None) -> np.ndarray:
    lo, hi = grey_stats(img) if stats is None else stats
    return np.clip((np.asarray(img, dtype=np.float32) - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def hann2d(tile: int, floor: float = 1e-3) -> np.ndarray:
    w = np.hanning(tile + 2)[1:-1]
    return (np.outer(w, w) + floor).astype(np.float32)


# ================================================================================================ tokens ==
def iter_tile_tokens(model, img: np.ndarray, px_nm: float, device, stats: tuple[float, float] | None = None,
                     batch: int = 64) -> Iterator[tuple[list[tuple[int, int]], int, Any]]:
    """Yield ``(boxes, tile_px, tokens)``; ``tokens`` is a torch tensor ``(b, 16, 16, 384)`` of unit vectors (device)."""
    import torch
    import torch.nn.functional as F
    g = grey_unit(img, stats)
    t, boxes = tile_boxes(g.shape, px_nm)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    gt = torch.from_numpy(g).to(device)
    for i in range(0, len(boxes), batch):
        bb = boxes[i:i + batch]
        x = torch.stack([gt[r:r + t, c:c + t] for r, c in bb])[:, None]
        x = F.interpolate(x, size=(VFM_INPUT_PX, VFM_INPUT_PX), mode='bilinear', align_corners=False,
                          antialias=t > VFM_INPUT_PX)
        x = (x.expand(-1, 3, -1, -1) - mean) / std
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=torch.device(device).type == 'cuda'):
            hs = model(pixel_values=x).last_hidden_state
        if hs.shape[1] != TOKEN_GRID * TOKEN_GRID + 1:
            raise RuntimeError(f'unexpected token count {hs.shape[1]}')
        tok = hs[:, 1:, :].float().reshape(len(bb), TOKEN_GRID, TOKEN_GRID, -1)
        yield bb, t, F.normalize(tok, dim=-1)


def sample_frame_tokens(model, img: np.ndarray, px_nm: float, device, n: int, rng: np.random.Generator,
                        stats: tuple[float, float] | None = None) -> np.ndarray:
    """``n`` token vectors (float32, unit) drawn uniformly without replacement from every tile of one frame."""
    chunks = [tok.reshape(-1, tok.shape[-1]).cpu().numpy().astype(np.float16)
              for _, _, tok in iter_tile_tokens(model, img, px_nm, device, stats)]
    allt = np.concatenate(chunks)
    if len(allt) < n:
        raise ValueError(f'frame yields {len(allt)} tokens < {n} requested')
    return allt[np.sort(rng.choice(len(allt), n, replace=False))].astype(np.float32)


# ================================================================================================ fit ==
@dataclass
class L2Model:
    fold: str
    fit_frames: list[str]
    tokens_per_frame: int
    seed: int
    pca_mean: np.ndarray
    pca_components: np.ndarray          # (N_PCA, TOKEN_DIM)
    pca_explained_variance_ratio: np.ndarray
    centroids: np.ndarray               # (K, N_PCA), unit rows
    kmeans_objective: float
    cluster_share_fit: list[float] = field(default_factory=list)

    def record(self) -> dict[str, Any]:
        return {'fold': self.fold, 'fit_frames': list(self.fit_frames), 'tokens_per_frame': self.tokens_per_frame,
                'n_tokens_fit': self.tokens_per_frame * len(self.fit_frames), 'seed': self.seed,
                'pca_components': int(self.pca_components.shape[0]),
                'pca_explained_variance_ratio_sum': round(float(self.pca_explained_variance_ratio.sum()), 4),
                'k': int(self.centroids.shape[0]), 'spherical_kmeans_mean_cosine': round(self.kmeans_objective, 4),
                'cluster_share_fit': [round(v, 4) for v in self.cluster_share_fit]}


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def spherical_kmeans(x: np.ndarray, k: int, seed: int, n_init: int = KMEANS_N_INIT,
                     max_iter: int = KMEANS_MAX_ITER) -> tuple[np.ndarray, np.ndarray, float]:
    """Cosine k-means on unit rows (k-means++ seeding on ``1 - cos``); returns (centroids, labels, mean cosine)."""
    x = _unit(np.asarray(x, dtype=np.float64))
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        c = [x[rng.integers(len(x))]]
        for _ in range(1, k):
            d = np.clip(1.0 - np.max(x @ np.array(c).T, axis=1), 0.0, None)
            p = d / d.sum() if d.sum() > 0 else np.full(len(x), 1.0 / len(x))
            c.append(x[rng.choice(len(x), p=p)])
        c = np.array(c)
        lab = None
        for _ in range(max_iter):
            sim = x @ c.T
            new = sim.argmax(1)
            if lab is not None and np.array_equal(new, lab):
                break
            lab = new
            for j in range(k):
                m = x[lab == j]
                c[j] = _unit(m.sum(0)) if len(m) else x[rng.integers(len(x))]
        obj = float((x @ c.T).max(1).mean())
        if best is None or obj > best[2]:
            best = (c.copy(), (x @ c.T).argmax(1), obj)
    return best


def fit_fold_l2_model(tokens_by_frame: Mapping[str, np.ndarray], train_ids: Sequence[str], *, fold: str,
                      val_ids: Iterable[str], locked_ids: Iterable[str], reserved_ids: Iterable[str],
                      tokens_per_frame: int = TOKENS_PER_FRAME, seed: int = FIT_SEED) -> L2Model:
    """Fit PCA(32) + spherical k-means(4) on the training-fold reviewed frames only (equal samples per frame).

    Raises ``ValueError`` if ``train_ids`` (or the frames offered in ``tokens_by_frame``) touch a validation frame, a
    fold-locked overlap neighbour or a reserved prospective frame, or if the offered frames differ from ``train_ids``.
    """
    from sklearn.decomposition import PCA
    train = list(train_ids)
    offered = set(tokens_by_frame)
    for name, bad in (('validation', set(val_ids)), ('fold-locked neighbour', set(locked_ids)),
                      ('reserved prospective', set(reserved_ids))):
        leak = sorted((set(train) | offered) & bad)
        if leak:
            raise ValueError(f'L2 fit for {fold} would touch {name} frames {leak}')
    if offered != set(train) or len(train) != len(set(train)) or not train:
        raise ValueError(f'L2 fit frames {sorted(offered)} != train_ids {sorted(train)}')
    rng = np.random.default_rng([seed, sum(map(ord, fold))])
    xs = []
    for f in sorted(train):
        t = np.asarray(tokens_by_frame[f], dtype=np.float32)
        if len(t) < tokens_per_frame:
            raise ValueError(f'{f}: {len(t)} tokens < {tokens_per_frame}')
        xs.append(t[rng.choice(len(t), tokens_per_frame, replace=False)])
    x = np.concatenate(xs)
    pca = PCA(n_components=N_PCA, random_state=seed).fit(x)
    z = _unit(pca.transform(x))
    cents, lab, obj = spherical_kmeans(z, K_CLUSTERS, seed)
    share = [float((lab == j).mean()) for j in range(K_CLUSTERS)]
    return L2Model(fold, sorted(train), int(tokens_per_frame), int(seed), pca.mean_.astype(np.float32),
                   pca.components_.astype(np.float32), pca.explained_variance_ratio_.astype(np.float32),
                   cents.astype(np.float32), obj, share)


def soft_memberships_np(model: L2Model, tokens: np.ndarray) -> np.ndarray:
    """``(..., K)`` softmax(cos(PCA(token), centroid) / tau) for unit tokens ``(..., 384)``."""
    z = _unit((np.asarray(tokens, dtype=np.float32) - model.pca_mean) @ model.pca_components.T)
    s = z @ model.centroids.T / SOFTMAX_TAU
    s -= s.max(-1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(-1, keepdims=True)


# ================================================================================================ prior ==
def _torch_model_tensors(models: Mapping[str, L2Model], device):
    import torch
    return {k: (torch.from_numpy(m.pca_mean).to(device), torch.from_numpy(m.pca_components).to(device),
                torch.from_numpy(m.centroids).to(device)) for k, m in models.items()}


def prior_maps(vfm, models: Mapping[str, L2Model], img: np.ndarray, px_nm: float, device,
               stats: tuple[float, float] | None = None) -> dict[str, dict[str, Any]]:
    """Interface prior ``B(x)`` (native grid, float32, per micrometre) for every fitted fold model in one token pass.

    Returns ``{fold: {'B': (H, W), 'tile_px', 'tile_boxes', 'tile_b_mean', 'tile_b_p95', 'tile_b_sd',
    'cluster_share'}}``; per-tile statistics are taken on the token-grid ``B`` of that tile.
    """
    import torch
    import torch.nn.functional as F
    h, w = np.asarray(img).shape
    tens = _torch_model_tensors(models, device)
    acc = {k: torch.zeros((h, w), device=device) for k in models}
    wsum = torch.zeros((h, w), device=device)
    tiles: dict[str, dict[str, list]] = {k: {'mean': [], 'p95': [], 'sd': []} for k in models}
    share = {k: torch.zeros(K_CLUSTERS, device=device) for k in models}
    n_tok = 0
    win = None
    t_px = None
    all_boxes: list[tuple[int, int]] = []
    for boxes, t, tok in iter_tile_tokens(vfm, img, px_nm, device, stats):
        if win is None:
            t_px = t
            win = torch.from_numpy(hann2d(t)).to(device)
        all_boxes += boxes
        spacing_um = t * float(px_nm) / TOKEN_GRID / 1000.0
        for i, (r, c) in enumerate(boxes):
            wsum[r:r + t, c:c + t] += win
        n_tok += tok.shape[0] * TOKEN_GRID * TOKEN_GRID
        for k, (mu, comp, cen) in tens.items():
            z = F.normalize((tok - mu) @ comp.T, dim=-1)
            p = torch.softmax(z @ cen.T / SOFTMAX_TAU, dim=-1)              # (b, 16, 16, K)
            share[k] += p.sum((0, 1, 2))
            gr, gc = torch.gradient(p, spacing=spacing_um, dim=(1, 2))
            b = torch.sqrt((gr * gr + gc * gc).sum(-1))                      # (b, 16, 16) per um
            flat = b.reshape(b.shape[0], -1)
            tiles[k]['mean'] += flat.mean(1).tolist()
            tiles[k]['p95'] += torch.quantile(flat, 0.95, dim=1).tolist()
            tiles[k]['sd'] += flat.std(1, unbiased=False).tolist()
            up = F.interpolate(b[:, None], size=(t, t), mode='bilinear', align_corners=False)[:, 0]
            for i, (r, c) in enumerate(boxes):
                acc[k][r:r + t, c:c + t] += up[i] * win
    out = {}
    for k in models:
        bmap = (acc[k] / wsum).cpu().numpy().astype(np.float32)
        out[k] = {'B': bmap, 'tile_px': int(t_px), 'tile_boxes': list(all_boxes),
                  'tile_b_mean': tiles[k]['mean'], 'tile_b_p95': tiles[k]['p95'], 'tile_b_sd': tiles[k]['sd'],
                  'cluster_share': (share[k] / max(n_tok, 1)).cpu().numpy().round(4).tolist()}
    return out


def predict_l2_interface_prior(vfm, model: L2Model, img: np.ndarray, px_nm: float, device,
                               stats: tuple[float, float] | None = None) -> np.ndarray:
    """``B(x)`` of one image under one fitted fold model (no refit)."""
    return prior_maps(vfm, {model.fold: model}, img, px_nm, device, stats)[model.fold]['B']


# ================================================================================================ nuisance ==
def seam_discontinuity_ratio(bmap: np.ndarray, tile_px: int, boxes: Sequence[tuple[int, int]]) -> float | None:
    """Mean |first difference| of ``B`` across tile edges / mean |first difference| everywhere (rows and columns).

    1.0 means tile edges are indistinguishable from the rest of the map; >> 1 means visible tile seams.
    """
    b = np.asarray(bmap, dtype=np.float64)
    h, w = b.shape
    rows = sorted({r for r, _ in boxes} | {r + tile_px for r, _ in boxes}) if boxes else []
    cols = sorted({c for _, c in boxes} | {c + tile_px for _, c in boxes}) if boxes else []
    rows = [r for r in rows if 0 < r < h]
    cols = [c for c in cols if 0 < c < w]
    dr = np.abs(np.diff(b, axis=0))          # dr[i] = |b[i+1] - b[i]|, edge at row r -> dr[r - 1]
    dc = np.abs(np.diff(b, axis=1))
    base = 0.5 * (dr.mean() + dc.mean())
    if not (rows or cols) or base <= 0:
        return None
    seam = np.concatenate([dr[[r - 1 for r in rows]].ravel(), dc[:, [c - 1 for c in cols]].ravel()])
    return float(seam.mean() / base)


def b_summary(bmap: np.ndarray) -> dict[str, float]:
    b = np.asarray(bmap, dtype=np.float64)
    return {'b_mean': float(b.mean()), 'b_p95': float(np.percentile(b, 95)), 'b_sd': float(b.std())}


def _pearson(x: Sequence[float], y: Sequence[float]) -> float | None:
    a, b = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 3 or a.std() < 1e-12 or b.std() < 1e-12:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def audit_l2_nuisance(frame_rows: Sequence[Mapping[str, Any]], tile_rows: Sequence[Mapping[str, Any]],
                      r_max: float = NUISANCE_R_MAX) -> dict[str, Any]:
    """Pearson ``r`` of B summaries against nuisance covariates; ``flag`` when any ``|r| > r_max``.

    ``frame_rows``: one per OOF validation frame with ``b_mean, b_p95, b_sd, log_px, frame_mad, seam_ratio``.
    ``tile_rows``: one per tile with ``b_mean, b_p95, b_sd, log_px, tile_mad``. A constant covariate (e.g. a single
    pixel-size tier) yields ``r = None`` (not evaluable), which never counts as passing evidence by itself.
    """
    summ = ('b_mean', 'b_p95', 'b_sd')
    levels = {'per_frame': (frame_rows, ('log_px', 'frame_mad', 'seam_ratio')),
              'per_tile': (tile_rows, ('log_px', 'tile_mad'))}
    out: dict[str, Any] = {'r_max': r_max}
    worst = []
    for lvl, (rows, cov) in levels.items():
        tab = {}
        for s in summ:
            for c in cov:
                r = _pearson([row[s] for row in rows], [row[c] for row in rows])
                tab[f'{s}~{c}'] = None if r is None else round(r, 4)
                if r is not None:
                    worst.append((abs(r), f'{lvl}:{s}~{c}'))
        out[lvl] = {'n': len(rows), 'pearson_r': tab}
    worst.sort(reverse=True)
    out['max_abs_r'] = round(worst[0][0], 4) if worst else None
    out['max_abs_r_term'] = worst[0][1] if worst else None
    out['n_terms_not_evaluable'] = sum(v is None for lvl in levels for v in out[lvl]['pearson_r'].values())
    out['flag'] = bool(worst and worst[0][0] > r_max)
    out['rule'] = (f'nuisance clustering flagged when max |Pearson r| over per-frame and per-tile B summaries '
                   f'(mean, p95, SD) vs log(pixel_size_nm), MAD and tile-seam ratio exceeds {r_max}')
    out['per_frame_chance_reference'] = per_frame_max_r_null_rate(frame_rows, levels['per_frame'][1], r_max)
    return out


def per_frame_max_r_null_rate(frame_rows: Sequence[Mapping[str, Any]], covariates: Sequence[str],
                              r_max: float = NUISANCE_R_MAX, n_perm: int = 2000, seed: int = FIT_SEED) -> dict:
    """Diagnostic only (never changes ``flag``): share of covariate-row permutations whose per-frame max |r| exceeds
    ``r_max``, i.e. how often the frozen rule fires by chance with this few frames and this many terms."""
    summ = ('b_mean', 'b_p95', 'b_sd')
    if len(frame_rows) < 3:
        return {'n_perm': 0, 'rate': None}
    b = np.array([[float(r[s]) for s in summ] for r in frame_rows])
    c = np.array([[np.nan if r[k] is None else float(r[k]) for k in covariates] for r in frame_rows])
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_perm):
        cp = c[rng.permutation(len(c))]
        m = 0.0
        for i in range(b.shape[1]):
            for j in range(cp.shape[1]):
                r = _pearson(b[:, i], cp[:, j])
                if r is not None:
                    m = max(m, abs(r))
        hits += m > r_max
    return {'n_perm': n_perm, 'seed': seed, 'n_frames': len(frame_rows), 'n_terms': b.shape[1] * c.shape[1],
            'rate': round(hits / n_perm, 4),
            'note': 'diagnostic only: chance rate of the per-frame max |r| > r_max trigger under row permutation of '
                    'the covariates; the frozen flag is unchanged (B-3)'}
