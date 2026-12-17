"""SPEC-1.11-RD-03 Level-1 geometry: physical-scale structure-tensor / Hessian channels and double-angle orientation.

Plan: ``knowledge/handoff/plan_1_11_redesigned_roadmap.md`` section 3.1. Everything runs on the native pixel grid; a
scale whose pixel sigma ``s / pixel_size_nm`` falls below ``min_sigma_px`` is disabled (4 zero channels), never
upsampled.

Orientation convention (used by every function here). A unit tangent is ``t = (t_r, t_c)`` in (row, col) pixel axes,
``theta`` is measured from the column axis, and the pi-periodic double-angle vector is::

    u = (cos 2 theta, sin 2 theta) = (t_c**2 - t_r**2, 2 * t_r * t_c)

so ``u(t) == u(-t)``. Under ``np.rot90(k=1)`` a vector ``(dr, dc)`` maps to ``(-dc, dr)`` and ``u -> -u``; under
``np.fliplr`` it maps to ``(dr, -dc)`` and ``u -> (u0, -u1)``.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

DEFAULT_SCALES_NM = (20.0, 40.0, 80.0)
MIN_SIGMA_PX = 0.8
HESS_TANH_SCALE = 4.0
COHERENCY_EPS = 1e-6
END_MARGIN_NM = 30.0
EIGHT = np.ones((3, 3), dtype=int)


# ------------------------------------------------------------------------------------------------- normalisation --
def mad_stats(img: np.ndarray) -> tuple[float, float]:
    """Frame median and robust scale ``max(1.4826 * MAD, 1e-6)``."""
    x = np.asarray(img, dtype=np.float64)
    med = float(np.median(x))
    return med, float(max(1.4826 * np.median(np.abs(x - med)), 1e-6))


def mad_normalize(img: np.ndarray, clip: float = 8.0, stats: tuple[float, float] | None = None) -> np.ndarray:
    """Per-frame ``(img - median) / max(1.4826 * MAD, 1e-6)``, polarity preserving, clipped to ``[-clip, clip]``.

    ``stats`` (median, scale) lets a crop of a frame be normalised with the whole frame's statistics.
    """
    x = np.asarray(img, dtype=np.float32)
    med, scale = mad_stats(x) if stats is None else (float(stats[0]), float(stats[1]))
    return np.clip((x - med) / scale, -clip, clip).astype(np.float32)


# ------------------------------------------------------------------------------------------------- L1 channels --
def n_l1_channels(scales_nm: Sequence[float] = DEFAULT_SCALES_NM) -> int:
    return 1 + 4 * len(scales_nm)


def orientation_channel_pairs(scales_nm: Sequence[float] = DEFAULT_SCALES_NM) -> tuple[tuple[int, int], ...]:
    """Channel index pairs holding double-angle vectors (they must be transformed under D4 like ``ori_uv``)."""
    return tuple((1 + 4 * i + 1, 1 + 4 * i + 2) for i in range(len(scales_nm)))


def compute_l1_channels(img: np.ndarray, pixel_size_nm: float, scales_nm: tuple[float, ...] = DEFAULT_SCALES_NM,
                        min_sigma_px: float = MIN_SIGMA_PX,
                        norm_stats: tuple[float, float] | None = None) -> np.ndarray:
    """``(1 + 4 * len(scales_nm), H, W)`` float32: ``[norm_img] + [c_s, c_s cos 2theta_s, c_s sin 2theta_s, hess_s]``.

    * ``I_s = G_sigma * norm_img`` with ``sigma = s / pixel_size_nm`` (native px).
    * Structure tensor ``J_s = G_{2 sigma} * (g g^T)`` with the scale-normalised gradient ``g = sigma * grad(I_s)``
      (the ``sigma**2`` factor leaves the eigenvectors and coherency unchanged and keeps ``eps`` scale-free).
      Coherency ``c = (l1 - l2) / (l1 + l2 + eps)``; the tangent is the eigenvector of ``l2``, whose double angle is
      ``((J_rr - J_cc), -2 J_rc) / sqrt((J_rr - J_cc)**2 + 4 J_rc**2)``.
    * Signed Hessian channel = the **compressed scale-normalised Laplacian trace**
      ``tanh(sigma**2 * (H_rr + H_cc) / HESS_TANH_SCALE)`` with ``HESS_TANH_SCALE = 4.0`` (plan section 3.1). It is the
      trace, not the transverse principal curvature: across a straight band the longitudinal curvature is ~0, so the
      trace equals the transverse curvature and keeps the dark-vs-bright polarity (positive across a dark / valley
      band, negative across a pale / ridge band). It cancels on a pure saddle (``H_rr = -H_cc``, e.g.
      ``z = x**2 - y**2``) and it does **not** guarantee the transverse polarity where a strong longitudinal curvature
      (tight bends, blob ends, junctions) dominates or cancels the transverse one. This exact formula is what the
      trained ``B1_L1geom`` models saw; it is documented, not changed, so those checkpoints stay reproducible.
    * Equivariance: the channels are D4-equivariant (``transform_dihedral_sample`` with ``orientation_channel_pairs``)
      up to floating-point tolerance (~1e-4), because Gaussian derivatives on the native grid commute with the 8
      dihedral operations.
    """
    px = float(pixel_size_nm)
    if not math.isfinite(px) or px <= 0:
        raise ValueError(f'pixel_size_nm must be finite and > 0, got {pixel_size_nm!r}')
    x = np.asarray(img)
    if x.ndim != 2:
        raise ValueError('img must be 2D')
    norm = mad_normalize(x, stats=norm_stats)
    out = np.zeros((n_l1_channels(scales_nm), *norm.shape), dtype=np.float32)
    out[0] = norm
    for i, s in enumerate(scales_nm):
        sigma = float(s) / px
        if sigma < min_sigma_px:
            continue                                     # disabled scale: 4 zero channels, never upsampled
        i_s = ndi.gaussian_filter(norm.astype(np.float64), sigma, mode='reflect')
        gr, gc = np.gradient(i_s)
        hrr, hrc = np.gradient(gr)
        _, hcc = np.gradient(gc)
        gr, gc = sigma * gr, sigma * gc
        jrr = ndi.gaussian_filter(gr * gr, 2.0 * sigma, mode='reflect')
        jcc = ndi.gaussian_filter(gc * gc, 2.0 * sigma, mode='reflect')
        jrc = ndi.gaussian_filter(gr * gc, 2.0 * sigma, mode='reflect')
        diff = jrr - jcc
        root = np.sqrt(diff * diff + 4.0 * jrc * jrc)        # = l1 - l2
        trace = jrr + jcc                                     # = l1 + l2
        coh = root / (trace + COHERENCY_EPS)
        ok = root > 1e-12
        cos2 = np.where(ok, diff / np.where(ok, root, 1.0), 0.0)
        sin2 = np.where(ok, -2.0 * jrc / np.where(ok, root, 1.0), 0.0)
        hess = np.tanh((sigma ** 2) * (hrr + hcc) / HESS_TANH_SCALE)
        b = 1 + 4 * i
        out[b] = coh
        out[b + 1] = coh * cos2
        out[b + 2] = coh * sin2
        out[b + 3] = hess
    return out


# ------------------------------------------------------------------------------------------------- orientation target --
def _order_branch(pixels: np.ndarray) -> np.ndarray:
    """Order the pixels of one unbranched 8-connected chain from one end to the other (4-neighbours first)."""
    index = {tuple(p): i for i, p in enumerate(pixels)}
    nb = [[index[q] for dr in (-1, 0, 1) for dc in (-1, 0, 1)
           if (dr or dc) and (q := (p[0] + dr, p[1] + dc)) in index] for p in map(tuple, pixels)]
    ends = [i for i in range(len(nb)) if len(nb[i]) <= 1]
    start = min(ends, key=lambda i: (pixels[i][0], pixels[i][1])) if ends else 0
    seen, path, cur = {start}, [start], start
    while True:
        cand = [j for j in nb[cur] if j not in seen]
        if not cand:
            break
        cur = min(cand, key=lambda j: (int(np.abs(pixels[j] - pixels[cur]).sum()), j))
        seen.add(cur)
        path.append(cur)
    return pixels[path]


def double_angle(t_r: np.ndarray, t_c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return t_c * t_c - t_r * t_r, 2.0 * t_r * t_c


def build_orientation_target(brush_mask: np.ndarray, target_mask: np.ndarray, px_nm: float,
                             smooth_sigma_sites: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(u, w)``: ``u`` ``(2, H, W)`` float32 double-angle tangent, ``w`` ``(H, W)`` float32 validity weight.

    The painted brush is skeletonised; branch points (8-degree ``>= 3``) and endpoints (``<= 1``) are removed, each
    remaining branch is ordered, its ``(r, c)`` path smoothed along the arc (Gaussian, ``smooth_sigma_sites``) and
    differentiated into unit tangents. Every ``target_mask == 1`` pixel takes the tangent of its nearest branch pixel.

    ``w == 1`` only where ``target_mask == 1`` AND the pixel is more than 1.5 px from a removed branch point /
    endpoint AND its nearest skeleton pixel holds a well-defined tangent: a branch pixel more than 1.5 px from a
    branch point / endpoint, at least ``max(3 * smooth_sigma_sites, 30 nm)`` from either branch end (smoothing bias,
    skeleton hooks), on a branch of ``>= 3`` px and ``>= 20 nm``. ``w == 0`` on ``255`` ignore, ``0`` background,
    branch points, endpoints and isotropic (short / degenerate) sites; ``u`` is 0 wherever ``w`` is 0.

    D4 scope (exactness claim narrowed, RD-M1 review round 1). This function is **not** exactly D4-equivariant:
    ``skimage.morphology.skeletonize`` thins in a fixed scan order, so on an even-width axis-aligned band the 1-px
    centreline (and with it the branch ends, the ``trim`` margins and the validity weight ``w``) can land one pixel
    differently after a rotation / flip. Example: a ``[40:48, 10:86]`` brush in a 96 x 96 frame at 3 nm/px, used as
    its own target and rebuilt from scratch on each transformed mask, disagrees with the transformed ``w`` on
    ``0, 8, 16, 8, 16, 8, 0, 8`` pixels for D4 ops ``0..7``; the tangents on pixels valid in both agree (cosine ~1).
    The exact D4 statement holds for ``transform_dihedral_sample`` / ``transform_orientation_uv`` instead, so training
    computes ``(u, w)`` **once on the native frame** and moves it with ``transform_dihedral_sample`` for each sampled
    crop; it never re-skeletonises a rotated or flipped mask.
    """
    brush = np.asarray(brush_mask).astype(bool)
    tgt = np.asarray(target_mask)
    fg = tgt == 1
    if brush.shape != fg.shape:
        raise ValueError(f'brush shape {brush.shape} != target shape {fg.shape}')
    px = float(px_nm)
    if not math.isfinite(px) or px <= 0:
        raise ValueError(f'px_nm must be finite and > 0, got {px_nm!r}')
    h, w = fg.shape
    u = np.zeros((2, h, w), dtype=np.float32)
    wt = np.zeros((h, w), dtype=np.float32)
    if not brush.any() or not fg.any():
        return u, wt
    skel = skeletonize(brush)
    deg = ndi.convolve(skel.astype(int), EIGHT, mode='constant') - 1
    special = skel & ((deg >= 3) | (deg <= 1))
    branch = skel & ~special
    lab, n = ndi.label(branch, structure=EIGHT)
    if not n:
        return u, wt
    tan_r = np.zeros((h, w), dtype=np.float64)
    tan_c = np.zeros((h, w), dtype=np.float64)
    good = np.zeros((h, w), dtype=bool)
    min_len_px = max(3, int(math.ceil(20.0 / px)))
    # Branch ends (next to an endpoint or a removed branch point) carry smoothing bias and skeleton hooks: their
    # tangent is not well defined, so max(3 sigma sites, 30 nm) at each end is left invalid (pilot END_MARGIN_NM).
    trim = max(int(math.ceil(3.0 * smooth_sigma_sites)), int(math.ceil(END_MARGIN_NM / px)))
    rc = np.argwhere(lab)
    ids = lab[rc[:, 0], rc[:, 1]]
    order = np.argsort(ids, kind='stable')
    for part in np.split(rc[order], np.flatnonzero(np.diff(ids[order])) + 1):
        if len(part) < max(min_len_px, 2 * trim + 1):
            continue
        path = _order_branch(part).astype(np.float64)
        sm = ndi.gaussian_filter1d(path, smooth_sigma_sites, axis=0, mode='nearest') if smooth_sigma_sites > 0 else path
        t = np.gradient(sm, axis=0)
        norm = np.hypot(t[:, 0], t[:, 1])
        ok = norm > 1e-6
        ok[:trim] = False
        ok[len(ok) - trim:] = False
        pr, pc = path[:, 0].astype(int), path[:, 1].astype(int)
        tan_r[pr[ok], pc[ok]] = t[ok, 0] / norm[ok]
        tan_c[pr[ok], pc[ok]] = t[ok, 1] / norm[ok]
        good[pr[ok], pc[ok]] = True
    near_special = (ndi.distance_transform_edt(~special) <= 1.5) if special.any() else np.zeros((h, w), dtype=bool)
    good &= ~near_special
    if not good.any():
        return u, wt
    # Each target pixel takes its nearest *skeleton* pixel (branch, end or branch point); it is valid only when that
    # pixel holds a well-defined tangent.
    _, (ri, ci) = ndi.distance_transform_edt(~skel, return_indices=True)
    valid = fg & ~near_special & good[ri, ci]
    tr, tc = tan_r[ri, ci], tan_c[ri, ci]
    c2, s2 = double_angle(tr, tc)
    u[0][valid] = c2[valid]
    u[1][valid] = s2[valid]
    wt[valid] = 1.0
    return u, wt


# ------------------------------------------------------------------------------------------------- D4 symmetries --
def transform_orientation_uv(uv: np.ndarray, op: int) -> np.ndarray:
    """Double-angle vectors under ``op`` (see ``transform_dihedral_sample``); ``uv`` is ``(2, ...)``."""
    if op not in range(8):
        raise ValueError(f'op must be in 0..7, got {op!r}')
    k, flip = op % 4, op >= 4
    u0, u1 = uv[0], uv[1]
    if flip:
        u1 = -u1
    if k % 2 == 1:
        u0, u1 = -u0, -u1
    return np.stack([u0, u1])


def _spatial(a: np.ndarray, op: int) -> np.ndarray:
    k, flip = op % 4, op >= 4
    if flip:
        a = np.flip(a, axis=-1)
    return np.ascontiguousarray(np.rot90(a, k=k, axes=(-2, -1)))


def transform_dihedral_sample(img_chw: np.ndarray, target_hw: np.ndarray, ori_uv: np.ndarray, ori_w: np.ndarray,
                              op: int, ori_channel_pairs: Sequence[tuple[int, int]] = ()
                              ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply one of the 8 exact D4 symmetries: ``fliplr`` (if ``op >= 4``) then ``rot90(k=op % 4)``.

    Pixel arrays move spatially; ``ori_uv`` and any double-angle input channels listed in ``ori_channel_pairs``
    (e.g. the L1 ``c cos 2theta / c sin 2theta`` channels) are also re-expressed in the new axes:
    ``rot90`` odd ``k`` -> ``(-u0, -u1)``; ``fliplr`` -> ``(u0, -u1)``.

    This is the **exact** algebraic D4 action on the given arrays ``(img, tgt, uv, w)`` (pure index permutation plus
    sign changes; bit-exact, no resampling). ``compute_l1_channels`` commutes with it up to floating-point tolerance
    (~1e-4). ``build_orientation_target`` does not commute with it exactly (discrete skeletonisation, see its
    docstring), which is why ``(u, w)`` are built once on the native frame and then moved only by this function.
    """
    if op not in range(8):
        raise ValueError(f'op must be in 0..7, got {op!r}')
    img = _spatial(np.asarray(img_chw), op)
    if ori_channel_pairs:
        img = img.copy()
        for a, b in ori_channel_pairs:
            img[[a, b]] = transform_orientation_uv(img[[a, b]], op)
    tgt = _spatial(np.asarray(target_hw), op)
    uv = transform_orientation_uv(_spatial(np.asarray(ori_uv), op), op).astype(np.float32)
    w = _spatial(np.asarray(ori_w), op)
    return img, tgt, uv, w


# ------------------------------------------------------------------------------------------------- loss --
def orientation_cosine_loss_torch(v_pred, u_target, w_mask, eps: float = 1e-6):
    """``sum(w (1 - v.u / (|v| + eps))) / (sum(w) + eps)``; pi-periodic because ``u`` is a double-angle vector.

    ``v_pred`` and ``u_target`` are ``(B, 2, H, W)``, ``w_mask`` is ``(B, H, W)``. Returns an exact (graph-connected)
    0.0 when ``w_mask.sum() == 0``.
    """
    v = v_pred.float()
    u = u_target.float()
    w = w_mask.float()
    if float(w.sum().detach()) == 0.0:
        return (v * 0.0).sum()
    cos = (v * u).sum(1) / (torch_norm(v) + eps)
    return (w * (1.0 - cos)).sum() / (w.sum() + eps)


def torch_norm(v):
    return (v * v).sum(1).clamp_min(0.0).sqrt()
