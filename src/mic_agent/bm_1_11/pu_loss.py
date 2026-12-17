"""DEC-41a (RD-M2b) supervision for Challenge 1.11: imbalanced nnPU + lumen negatives + uniform-patch area prior +
phase-randomised contrast null, the authorised dense-0 ablation loss, and zero-leakage two-sided per-fold calibration
(DEC-41b fix #1: each outer fold is calibrated on its own model's training-frame logits, ``fold_cal``).

Original pure-PyTorch / NumPy code (MIT). No ``timm`` / ``peft`` / ``ultralytics`` / ``bm3d`` dependency (L-2).
Authorisation: ``LLM-Wiki/decisions.md`` DEC-41a + DEC-41b (frozen 2026-12-16). Briefs:
``runs/1_11_rd/briefs/rd_m2b_dec41a_author.md``, ``runs/1_11_rd/briefs/rd_m2b_dec41b_patch_and_run.md``.

RD-02 trinary partition (never creates a synthetic ``0``):

* ``P`` = ``target == 1`` (eroded brush core),
* ``N`` = ``target == 0`` (audited empty lumen ``bg0``, >= 450 nm from any brush),
* ``U`` = ``target == 255`` outside the brush (unlabelled tissue); the brush rim (``target == 255 & brush``) is in no
  set at all (ignored),
* ``non_lumen`` = ``target != 0`` (the area-prior domain).

Imbalanced nnPU (Kiryo et al. 2017 non-negative risk; Su et al. 2021 imbalanced re-weighting) with class prior
``pi_u`` inside ``U`` and re-balanced positive weight ``pi_b``::

    R = pi_b * R_P^+ + w_u * max(0, R_U^- - pi_u * R_P^-),   w_u = (1 - pi_b) / (1 - pi_u)

and, when ``R_U^- - pi_u R_P^- < -beta``, the defitting step ``-gamma * w_u * (R_U^- - pi_u R_P^-)`` (Kiryo Alg. 1).
"""
from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

TRINARY_VALUES = (0, 1, 255)
SURROGATES = ('bce', 'sigmoid')

# Calibration candidate grids (brief section 1.7; frozen before the run, B-2).
CAL_REFERENCE_P = 0.5
CAL_GLOBAL_P = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.98, 0.99)
CAL_QUANTILE_PI = (0.0075, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12)
CAL_TIEBREAK_FG = 0.025
CAL_MIN_FG = 0.005
CAL_MAX_FG = 0.12


# ================================================================================================ partition ==
def partition_dec41a_masks(target_trinary: torch.Tensor, brush_mask: torch.Tensor) -> dict[str, torch.Tensor]:
    """Return boolean ``p_mask``, ``n_mask``, ``u_mask``, ``non_lumen_mask`` (RD-02; brush rim in no set)."""
    t = torch.as_tensor(target_trinary)
    b = torch.as_tensor(brush_mask)
    if t.shape != b.shape:
        raise ValueError(f'target shape {tuple(t.shape)} != brush shape {tuple(b.shape)}')
    vals = torch.unique(t)
    bad = [int(v) for v in vals.tolist() if int(v) not in TRINARY_VALUES]
    if bad or (t.is_floating_point() and not torch.equal(t, t.round())):
        raise ValueError(f'target values must be in {TRINARY_VALUES}; found {bad or "non-integer"}')
    brush = b.bool()
    return {'p_mask': t == 1, 'n_mask': t == 0, 'u_mask': (t == 255) & ~brush, 'non_lumen_mask': t != 0}


# ================================================================================================ surrogates ==
def _flat_logits(logits: torch.Tensor) -> torch.Tensor:
    z = logits
    if z.dim() == 4:
        if z.shape[1] != 1:
            raise ValueError('4-D logits must be (B, 1, H, W)')
        z = z[:, 0]
    if z.dim() != 3:
        raise ValueError('logits must be (B, H, W) or (B, 1, H, W)')
    return z.float()


def _surrogate(z: torch.Tensor, surrogate: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-pixel ``(l_pos, l_neg)``: loss of calling the pixel positive / negative."""
    if surrogate == 'bce':
        return F.softplus(-z), F.softplus(z)
    if surrogate == 'sigmoid':
        return torch.sigmoid(-z), torch.sigmoid(z)
    raise ValueError(f'surrogate must be one of {SURROGATES}')


def _masked_mean(v: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    return v[m].mean() if bool(m.any()) else v.new_zeros(())


# ================================================================================================ nnPU ==
def imbalanced_nnpu_loss(logits: torch.Tensor, p_mask: torch.Tensor, u_mask: torch.Tensor, pi_b: float = 0.5,
                         pi_u: float = 0.025, beta: float = 0.0, gamma: float = 1.0, surrogate: str = 'bce'
                         ) -> tuple[torch.Tensor, dict[str, Any]]:
    """Imbalanced non-negative PU risk. Returns ``(loss, meta)``; ``meta['defit']`` marks the Kiryo defitting step."""
    if not (0.0 < pi_u < 1.0) or not (0.0 < pi_b < 1.0):
        raise ValueError('pi_u and pi_b must lie in (0, 1)')
    z = _flat_logits(logits)
    p, u = p_mask.to(z.device).bool(), u_mask.to(z.device).bool()
    if p.shape != z.shape or u.shape != z.shape:
        raise ValueError('masks must match the logits shape (B, H, W)')
    n_p, n_u = int(p.sum()), int(u.sum())
    if n_p == 0 and n_u == 0:
        return 0.0 * logits.sum(), {'defit': False, 'raw_neg': 0.0, 'n_p': 0, 'n_u': 0}
    l_pos, l_neg = _surrogate(z, surrogate)
    r_p_pos = _masked_mean(l_pos, p)
    r_p_neg = _masked_mean(l_neg, p)
    r_u_neg = _masked_mean(l_neg, u)
    w_u = (1.0 - pi_b) / (1.0 - pi_u)
    raw_neg = r_u_neg - pi_u * r_p_neg
    meta = {'raw_neg': float(raw_neg.detach()), 'n_p': n_p, 'n_u': n_u, 'w_u': w_u,
            'r_p_pos': float(r_p_pos.detach()), 'r_u_neg': float(r_u_neg.detach())}
    if float(raw_neg.detach()) < -beta and n_p > 0 and n_u > 0:
        return -gamma * w_u * raw_neg, {**meta, 'defit': True}
    r_p_term = pi_b * r_p_pos if n_p > 0 else z.new_zeros(())
    u_term = w_u * F.relu(raw_neg) if n_u > 0 else z.new_zeros(())
    return r_p_term + u_term + 0.0 * z.sum(), {**meta, 'defit': False}


# ================================================================================================ area prior ==
def area_prior_loss(logits: torch.Tensor, non_lumen_mask: torch.Tensor, is_uniform: torch.Tensor,
                    pi_max: float = 0.06) -> torch.Tensor:
    """Mean over eligible **uniformly sampled** patches of ``relu(mean_{non-lumen} sigmoid(z) - pi_max) ** 2``.

    Foreground-centred and bg0-centred patches never contribute (``is_uniform[i] == False``)."""
    z = _flat_logits(logits)
    m = non_lumen_mask.to(z.device).bool()
    uni = torch.as_tensor(is_uniform, device=z.device).bool().reshape(-1)
    if uni.numel() != z.shape[0]:
        raise ValueError('is_uniform must have one flag per batch item')
    terms = [F.relu(torch.sigmoid(z[i])[m[i]].mean() - pi_max).pow(2)
             for i in range(z.shape[0]) if bool(uni[i]) and bool(m[i].any())]
    if not terms:
        return 0.0 * logits.sum()
    return torch.stack(terms).mean()


# ================================================================================================ contrast null ==
def phase_randomize_patch(patch_2d: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Hermitian phase randomisation: keep ``|rfft2|`` (power spectrum) and the DC term, draw phases from the rfft2 of
    white noise (Hermitian by construction), invert, then affinely match the input mean and SD exactly."""
    x = np.asarray(patch_2d, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError('patch_2d must be 2-D')
    spec = np.fft.rfft2(x)
    phase = np.angle(np.fft.rfft2(rng.standard_normal(x.shape)))
    f_null = np.abs(spec) * np.exp(1j * phase)
    f_null[0, 0] = spec[0, 0]
    y = np.fft.irfft2(f_null, s=x.shape)
    mu, sd = float(x.mean()), float(x.std())
    ysd = float(y.std())
    if sd < 1e-8 or ysd < 1e-8:
        return np.full(x.shape, mu, dtype=np.float32)
    return ((y - y.mean()) / ysd * sd + mu).astype(np.float32)


# ================================================================================================ composite ==
def dec41a_composite_loss(logits: torch.Tensor, target_trinary: torch.Tensor, brush_mask: torch.Tensor,
                          is_uniform: torch.Tensor, null_logits: torch.Tensor | None = None, *, pi_b: float = 0.5,
                          pi_u: float = 0.025, pi_max: float = 0.06, w_n: float = 0.5, w_a: float = 1.0,
                          w_null: float = 0.1, w_dice: float = 0.0, surrogate: str = 'bce'
                          ) -> tuple[torch.Tensor, dict[str, Any]]:
    """``L_PU + w_n L_N + w_a L_A + w_null L_null (+ w_dice soft-Dice on P)``; returns ``(total, components)``."""
    z = _flat_logits(logits)
    m = partition_dec41a_masks(target_trinary.to(z.device), brush_mask.to(z.device))
    l_pu, meta = imbalanced_nnpu_loss(z, m['p_mask'], m['u_mask'], pi_b=pi_b, pi_u=pi_u, surrogate=surrogate)
    _, l_neg = _surrogate(z, surrogate)
    l_n = _masked_mean(l_neg, m['n_mask'])
    l_a = area_prior_loss(z, m['non_lumen_mask'], is_uniform, pi_max=pi_max)
    total = l_pu + w_n * l_n + w_a * l_a
    l_null = z.new_zeros(())
    if null_logits is not None and w_null:
        l_null = contrast_null_loss(null_logits, surrogate)
        total = total + w_null * l_null
    l_dice = z.new_zeros(())
    if w_dice and bool(m['p_mask'].any()):
        valid = m['p_mask'] | m['n_mask'] | m['u_mask']
        pr = torch.sigmoid(z)[valid]
        y = m['p_mask'][valid].float()
        l_dice = 1.0 - (2.0 * (pr * y).sum() + 1e-5) / (pr.sum() + y.sum() + 1e-5)
        total = total + w_dice * l_dice
    comps = {'L_PU': float(l_pu.detach()), 'L_N': float(l_n.detach()), 'L_A': float(l_a.detach()),
             'L_null': float(l_null.detach()), 'L_dice': float(l_dice.detach()), 'defit': bool(meta['defit']),
             'raw_neg': meta['raw_neg']}
    return total, comps


def contrast_null_loss(null_logits: torch.Tensor, surrogate: str = 'bce') -> torch.Tensor:
    """Unweighted ``L_null``: mean negative-class surrogate loss (``softplus(z)`` for ``bce``) over contrast-null
    patches. The caller applies ``w_null`` exactly once per optimiser update (DEC-41b fix #2)."""
    return _surrogate(_flat_logits(null_logits), surrogate)[1].mean()


def dense0_bce_dice_loss(logits: torch.Tensor, target_dense0: torch.Tensor) -> torch.Tensor:
    """``C3_dense0_ablation`` only (DEC-41a item 4): ``core = 1``, ``brush_rim = 255`` (ignored), ``non_brush = 0``.

    Always ``0.5 * BCE + 0.5 * (1 - soft Dice)`` over the valid pixels, including all-negative microbatches (R1 review
    MUST_FIX 1). The historical ``C3_dense0_ablation`` run (``1f587f8``) was trained with an earlier version that returned
    ``1.0 * BCE`` on microbatches with zero positive pixels; it was not retrained (B-2 / B-3)."""
    z = _flat_logits(logits)
    t = target_dense0.to(z.device)
    if t.shape != z.shape:
        raise ValueError('target_dense0 must match the logits shape')
    valid = t != 255
    if not bool(valid.any()):
        return 0.0 * logits.sum()
    y = (t == 1).float()
    bce = F.binary_cross_entropy_with_logits(z[valid], y[valid])
    p = torch.sigmoid(z) * valid.float()
    dice = (2.0 * (p * y)[valid].sum() + 1e-5) / (p[valid].sum() + y[valid].sum() + 1e-5)
    return 0.5 * bce + 0.5 * (1.0 - dice)


# ================================================================================================ calibration ==
def candidate_rules() -> list[dict[str, Any]]:
    """Fixed reference ``global@0.5`` first, then the global-threshold grid (0.5 not repeated) and the per-frame
    upper-quantile grid ``q_full@pi``."""
    rules = [{'name': 'global@0.5', 'kind': 'global', 'p': CAL_REFERENCE_P}]
    rules += [{'name': f'global@{p:g}', 'kind': 'global', 'p': p} for p in CAL_GLOBAL_P if p != CAL_REFERENCE_P]
    rules += [{'name': f'q_full@{pi:g}', 'kind': 'q_full', 'pi': pi} for pi in CAL_QUANTILE_PI]
    return rules


def rule_logit_threshold(rule: Mapping[str, Any], logits: np.ndarray) -> float:
    """Logit-space threshold of ``rule`` on one full frame (``mask = logits >= t``). ``global@p`` -> ``logit(p)``;
    ``q_full@pi`` -> the frame's ``1 - pi`` quantile of its logits (same ordering as the probability quantile, without
    float32 sigmoid saturation ties)."""
    if rule['kind'] == 'global':
        p = float(rule['p'])
        return float(math.log(p / (1.0 - p)))
    if rule['kind'] == 'q_full':
        return float(np.quantile(np.asarray(logits, np.float32), 1.0 - float(rule['pi'])))
    raise ValueError(f'unknown rule kind {rule["kind"]!r}')


def _select_rule(train_scores: Mapping[str, Mapping[str, float]], rules: Sequence[Mapping[str, Any]],
                 min_fg: float, max_fg: float, target_fg: float) -> tuple[str, str]:
    """``train_scores[rule] = {'f1': macro F1@50, 'fg': macro pred_fg_frac}`` -> ``(rule name, status)``."""
    names = [r['name'] for r in rules]
    feas = [n for n in names if min_fg <= train_scores[n]['fg'] <= max_fg and train_scores[n]['f1'] > 0]
    if feas:
        return min(feas, key=lambda n: (-train_scores[n]['f1'], abs(train_scores[n]['fg'] - target_fg),
                                        names.index(n))), 'FEASIBLE'
    nonempty = [n for n in names if train_scores[n]['fg'] > 0]
    if not nonempty:
        return names[0], 'INFEASIBLE'

    def gap(n):
        fg = train_scores[n]['fg']
        return max(min_fg - fg, fg - max_fg, 0.0)
    return min(nonempty, key=lambda n: (gap(n), -train_scores[n]['f1'], names.index(n))), 'INFEASIBLE'


def calibrate_from_fold_train_logits(train_logits_by_seed_fold: Mapping[Any, Mapping[str, Mapping[str, np.ndarray]]],
                                     eval_at_mask_fn: Callable[[str, np.ndarray], Mapping[str, float]],
                                     folds: Mapping[str, Sequence[str]], min_fg_frac: float = CAL_MIN_FG,
                                     max_fg_frac: float = CAL_MAX_FG, *, target_fg: float = CAL_TIEBREAK_FG,
                                     precomputed: Mapping[tuple, Mapping[str, float]] | None = None) -> dict[str, Any]:
    """Zero-leakage two-sided choice of a decision rule per (seed, outer fold) (DEC-41b fix #1, ``fold_cal``).

    ``train_logits_by_seed_fold[seed][k][fid]`` holds float32 native-grid logits that fold ``k``'s **own** model
    produced on fold ``k``'s training frames ``fid`` (the frames of every other fold). ``folds[k]`` lists fold ``k``'s
    validation frames. The rule for outer fold ``k`` is chosen on those training-frame logits only, so no label of a
    fold-``k`` validation frame ever touches the model **or** the threshold choice -- unlike OOF stacking, where the
    other folds' OOF logits come from models that were trained on fold ``k``'s labels (indirect outer-fold leakage,
    rejected here: a fold-``k`` validation frame among fold ``k``'s calibration logits raises ``ValueError``).

    Two-sided feasible rules (``min_fg_frac <= macro train pred_fg_frac <= max_fg_frac`` and macro train
    ``centerline_f1_50nm > 0``) are ranked by macro train F1@50 (tie-break: train fg closest to ``target_fg``, then the
    candidate order). If none is feasible the fold is ``INFEASIBLE`` and the non-empty rule closest to the band is used
    (never an empty mask by choice). ``eval_at_mask_fn(frame, mask) -> {'centerline_f1_50nm', 'pred_fg_frac'}``;
    ``precomputed[(seed, k, frame, rule)]`` may hold the same dicts (computed in parallel by the caller). Applying the
    chosen rule to fold ``k``'s validation frames / detection-only frame / gap crops is done by the caller with
    ``rule_logit_threshold``.
    """
    rules = candidate_rules()
    by_name = {r['name']: r for r in rules}
    cache: dict[tuple, Mapping[str, float]] = dict(precomputed or {})
    all_val = {f for v in folds.values() for f in v}

    def score(seed, k, fid, name):
        key = (seed, k, fid, name)
        if key not in cache:
            lg = train_logits_by_seed_fold[seed][k][fid]
            cache[key] = eval_at_mask_fn(fid, lg >= rule_logit_threshold(by_name[name], lg))
        return cache[key]

    out: dict[str, Any] = {'rules': [dict(r) for r in rules], 'min_fg_frac': min_fg_frac, 'max_fg_frac': max_fg_frac,
                           'target_fg_tiebreak': target_fg, 'mode': 'fold_cal',
                           'leakage': 'zero outer-fold leakage: fold k\'s rule is chosen on fold k\'s own model\'s '
                                      'logits of its 6 training frames; no fold-k validation label touches the model '
                                      'or the threshold choice', 'per_seed': {}}
    for seed in train_logits_by_seed_fold:
        per_fold = {}
        for k in sorted(folds):
            if k not in train_logits_by_seed_fold[seed]:
                raise ValueError(f'seed {seed}: no training-frame logits for fold {k}')
            val = set(folds[k])
            train = sorted(train_logits_by_seed_fold[seed][k])
            if val & set(train):
                raise ValueError(f'fold {k}: validation frames {sorted(val & set(train))} among its calibration '
                                 f'logits (outer-fold leakage)')
            expect = all_val - val
            if set(train) != expect:
                raise ValueError(f'fold {k}: calibration frames {train} != the other folds\' frames {sorted(expect)}')
            ts = {}
            for r in rules:
                rows = [score(seed, k, f, r['name']) for f in train]
                ts[r['name']] = {'f1': float(np.mean([x['centerline_f1_50nm'] or 0.0 for x in rows])),
                                 'fg': float(np.mean([x['pred_fg_frac'] for x in rows]))}
            name, status = _select_rule(ts, rules, min_fg_frac, max_fg_frac, target_fg)
            per_fold[k] = {'rule': dict(by_name[name]), 'status': status, 'train_frames': train,
                           'val_frames': sorted(val), 'logits_source': f'fold {k} own model (seed {seed})',
                           'train_macro_f1_50nm': round(ts[name]['f1'], 6),
                           'train_macro_pred_fg_frac': round(ts[name]['fg'], 6),
                           'n_feasible_rules': sum(1 for n in ts if min_fg_frac <= ts[n]['fg'] <= max_fg_frac
                                                   and ts[n]['f1'] > 0)}
        out['per_seed'][str(seed)] = per_fold
    out['n_infeasible_folds'] = sum(1 for s in out['per_seed'].values() for v in s.values()
                                    if v['status'] == 'INFEASIBLE')
    return out
