"""SPEC-1.11-RD-04 bounded one-cycle teacher-student protocol for Challenge 1.11 (RD-M2, dev only).

Plan: ``knowledge/handoff/plan_1_11_redesigned_roadmap.md`` section 4.3 (single-cycle flywheel), authorization
``DEC-41``. Every rule here is fixed before the RD-M2 run (B-2):

* **Pool guard** (``validate_semisup_pool``): the unlabelled frames used are exactly ``split['rd_m2_unlabelled_pool']
  ['frames']`` (26 TEM frames), disjoint from the 8 reserved prospective frames, the fold-locked overlap neighbours
  ``19, 20, 37``, the reviewed TEM frames and every SBF-SEM frame. Per validation fold the student may pseudo-label
  only pool groups allocated to another fold (``splits.rd_m2_training_frames``, fold-locked frames removed).
* **Pseudo targets** (``build_pseudo_trinary_target``): from a multi-seed x 4-op D4 TTA ensemble ``(mean_p, std_p)``
  of one unlabelled frame, ``1`` strictly where ``mean_p >= 0.95`` and ``std_p <= 0.05``; an explicit ``255`` collar
  of ``>= 15 nm`` (the RD-02 core half-width) around it; ``0`` only through the pre-registered audited empty-lumen
  rule (``targets.audit_empty_lumen_bg``) AND ``>= 450 nm`` from pseudo-foreground, checked with
  ``targets.validate_trinary_target_contract``; every other pixel ``255``. Reviewed masks are never altered.
* **Student objective**: ``L = L_reviewed + 0.2 * L_pseudo`` (``255`` contributes zero gradient in both terms).
* **Hard rollback** (``evaluate_student_rollback``): dev grouped CV only (never the reserved pool / ``H1-2b``); reject
  the student if dev-CV macro ``centerline_f1_50nm`` drops vs the teacher, ``distractor_fp_pct`` or insertion
  ``false_bridge_rate`` worsens, or ``>= 50 %`` of admitted pseudo-foreground sits in one tier or one overlap cluster.
  At most one cycle.
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from scipy import ndimage as ndi

from . import splits, targets
from .eval_metrics import FORBIDDEN_HEADLINE_SUBSTRINGS, validate_rd_m1_report_separation

P_MIN = 0.95
SD_MAX = 0.05
COLLAR_NM = targets.CORE_HALF_NM            # 15 nm, the RD-02 core erosion collar
PSEUDO_WEIGHT = 0.2
MAX_CYCLES = 1
CONCENTRATION_MAX = 0.50
TTA_OPS = (0, 1, 2, 3)                      # rot90 k = 0..3 (4-op D4 subset)
TEACHER_SEEDS = (42, 137, 2026)
PSEUDO_FG_SATURATION_FRAC = 0.10            # a thin BM band cannot cover > 10 % of a frame
BG0_SATURATION_FRAC = 0.50
OVERLAP_CLUSTERS_IN_POOL = (('Os80_IIb_12', 'Os80_IIb_13', 'Os80_IIb_14'), ('Os80_IIb_21', 'Os80_IIb_22', 'Os80_IIb_23'))
EQUAL_BUDGET_KEYS = ('patch_size', 'batch_size', 'steps', 'lr', 'seeds')
EQUAL_BUDGET = {'patch_size': 384, 'batch_size': 8, 'steps': 320, 'lr': 2e-3, 'seeds': [42, 137, 2026]}
DEV_GATE_LABEL = 'descriptive_dev_gate'
ROLLBACK_SPLIT = 'dev_cv'
FORBIDDEN_ROLLBACK_SOURCES = ('reserved', 'prospective', 'h1-2b', 'h1_2b', 'held-out', 'held_out', 'fresh')


# ================================================================================================ pool guard ==
def validate_semisup_pool(unlabelled_ids: Iterable[str], split: Mapping[str, Any],
                          sbfsem_ids: Iterable[str] = ()) -> list[str]:
    """Raise ``ValueError`` unless ``unlabelled_ids`` is exactly the frozen 26-frame RD-M2 pool and touches no
    reserved prospective, fold-locked (``19, 20, 37``), reviewed TEM or SBF-SEM frame. Returns the sorted ids."""
    ids = list(unlabelled_ids)
    got = set(ids)
    if len(ids) != len(got):
        raise ValueError('duplicate frames in the unlabelled pool')
    checks = (('reserved prospective', set(split['reserved_prospective_pool']['frames'])),
              ('fold-locked neighbour', set(split['fold_locked_unlabelled'])),
              ('reviewed TEM', set(splits.REVIEWED_TEM)),
              ('SBF-SEM', set(sbfsem_ids)))
    for name, bad in checks:
        if got & bad:
            raise ValueError(f'semi-supervised pool touches {name} frames {sorted(got & bad)}')
    want = set(split['rd_m2_unlabelled_pool']['frames'])
    if got != want:
        raise ValueError(f'semi-supervised pool differs from rd_m2_unlabelled_pool: missing '
                         f'{sorted(want - got)}, extra {sorted(got - want)}')
    if len(want) != split['frame_counts']['rd_m2_pool']:
        raise ValueError('rd_m2_unlabelled_pool size disagrees with frame_counts')
    return sorted(got)


def fold_pseudo_frames(split: Mapping[str, Any], val_fold: str) -> list[str]:
    """Pool frames a student for ``val_fold`` may pseudo-label: ``splits.rd_m2_training_frames`` minus the
    fold-locked neighbours (never opened in RD-M2), i.e. pool groups allocated to another fold."""
    locked = set(split['fold_locked_unlabelled'])
    out = [f for f in splits.rd_m2_training_frames(split, val_fold) if f not in locked]
    pool = set(split['rd_m2_unlabelled_pool']['frames'])
    if not set(out) <= pool:
        raise ValueError(f'fold {val_fold} pseudo frames outside the pool: {sorted(set(out) - pool)}')
    return sorted(out)


# ================================================================================================ targets ==
def tta_forward(predict, x_chw: np.ndarray, ops: Sequence[int] = TTA_OPS) -> list[np.ndarray]:
    """``predict(x_chw) -> (H, W)`` under each rot90 op, mapped back to the original frame."""
    out = []
    for op in ops:
        if op not in range(4):
            raise ValueError('TTA uses rot90 ops 0..3 only')
        xt = np.ascontiguousarray(np.rot90(x_chw, k=op, axes=(-2, -1)))
        out.append(np.ascontiguousarray(np.rot90(np.asarray(predict(xt)), k=-op, axes=(-2, -1))))
    return out


def ensemble_mean_sd(probs: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    a = np.stack([np.asarray(p, dtype=np.float32) for p in probs])
    return a.mean(0), a.std(0)


def build_pseudo_trinary_target(mean_p: np.ndarray, std_p: np.ndarray, img: np.ndarray, px_nm: float, *,
                                p_min: float = P_MIN, sd_max: float = SD_MAX, collar_nm: float = COLLAR_NM,
                                modality: str = 'TEM', return_masks: bool = False):
    """Trinary pseudo target of one unlabelled frame (see the module docstring); returns ``(target, record)``.

    The record carries the pseudo-background confirmation provenance (RD-M2 review round 1, MUST_FIX #1): the
    ``targets.mask_sha256`` digests of the audited lumen mask and of the admitted ``bg0`` mask, the audit ``criteria``
    and the observed minimum ``bg0`` distance to pseudo-foreground. With ``return_masks=True`` it returns
    ``(target, record, {'lumen': lumen, 'bg0': bg0})`` so the caller can persist the two masks
    (``build_pseudo_bg_manifest_entry``).
    """
    mp_, sp_ = np.asarray(mean_p, dtype=np.float32), np.asarray(std_p, dtype=np.float32)
    if mp_.shape != sp_.shape or mp_.ndim != 2 or np.asarray(img).shape != mp_.shape:
        raise ValueError('mean_p, std_p and img must share one 2D shape')
    if p_min < P_MIN or sd_max > SD_MAX or collar_nm < COLLAR_NM:
        raise ValueError('pseudo-label admission rules may be tightened, never loosened (B-3)')
    px = float(px_nm)
    fg = (mp_ >= p_min) & (sp_ <= sd_max)
    collar = np.zeros_like(fg)
    if fg.any():
        collar = (ndi.distance_transform_edt(~fg) * px <= collar_nm) & ~fg
    lumen, lrec = targets.audit_empty_lumen_bg(img, fg, px, modality)
    dist = targets.brush_distance_nm(fg, px)
    bg0 = lumen & ~fg & (dist >= targets.BG_MIN_DIST_NM)
    tgt = np.full(fg.shape, targets.IGNORE, dtype=np.uint8)
    tgt[bg0] = 0
    tgt[fg] = 1
    if (tgt[collar] != targets.IGNORE).any():
        raise ValueError('pseudo-foreground collar is not 255')
    counts = targets.validate_trinary_target_contract(tgt, fg, lumen, px)
    n = fg.size
    rec = {'n_px': int(n), 'pseudo_fg_px': int(fg.sum()), 'pseudo_fg_frac': round(float(fg.mean()), 6),
           'pseudo_fg_area_um2': round(float(fg.sum()) * px * px / 1e6, 4),
           'teacher_fg_frac_p05': round(float((mp_ >= 0.5).mean()), 6),
           'collar_px': int(collar.sum()), 'collar_nm': float(collar_nm),
           'bg0_px': int(bg0.sum()), 'bg0_frac': round(float(bg0.sum()) / n, 6),
           'audited_lumen_px': int(lumen.sum()), 'ignore_frac': round(float((tgt == targets.IGNORE).mean()), 6),
           'pseudo_fg_saturated': bool(fg.mean() > PSEUDO_FG_SATURATION_FRAC),
           'bg0_saturated': bool(bg0.sum() / n > BG0_SATURATION_FRAC),
           'mean_p_mean': round(float(mp_.mean()), 4), 'std_p_mean': round(float(sp_.mean()), 4),
           'lumen_audit_fail_closed': lrec['criteria'].get('fail_closed'),
           'min_bg0_pseudo_fg_dist_nm': counts['min_bg0_brush_dist_nm'],
           'confirmed_lumen_mask_sha256': targets.mask_sha256(lumen), 'bg0_mask_sha256': targets.mask_sha256(bg0),
           'criteria': dict(lrec['criteria']), 'min_brush_dist_nm_observed': counts['min_bg0_brush_dist_nm']}
    if return_masks:
        return tgt, rec, {'lumen': lumen, 'bg0': bg0}
    return tgt, rec


# ======================================================================================= pseudo-bg provenance ==
PSEUDO_BG_METHOD = ('pseudo_bg0 = targets.audit_empty_lumen_bg(img, pseudo_fg) AND >= 450 nm from pseudo-fg AND not '
                    'pseudo-fg (build_pseudo_trinary_target); fold teacher ensemble per (fold, frame)')
PSEUDO_BG_PROVENANCE_KEYS = ('confirmed_lumen_mask_sha256', 'bg0_mask_sha256', 'lumen_mask_path', 'bg0_mask_path',
                             'criteria', 'bg0_px', 'min_bg0_pseudo_fg_dist_nm')
_HEX64 = frozenset('0123456789abcdef')
# Per-frame record keys that only carry provenance; ``summary_m2.json['pseudo_labels']['per_frame']`` keeps the
# counts, the provenance lives in ``pseudo_labels['bg_confirmation_manifest']``.
PROVENANCE_ONLY_KEYS = ('confirmed_lumen_mask_sha256', 'bg0_mask_sha256', 'criteria', 'min_brush_dist_nm_observed')


def _is_sha256(v: Any) -> bool:
    return isinstance(v, str) and len(v) == 64 and set(v) <= _HEX64


def build_pseudo_bg_manifest_entry(key: str, rec: Mapping[str, Any], masks: Mapping[str, np.ndarray],
                                   out_dir=None, rel_root=None) -> dict[str, Any]:
    """One ``bg_confirmation_manifest.json`` entry for a pseudo-labelled (fold, frame) ``key`` (``'F0:Os80_IIb_01'``).

    Re-hashes both masks (they must match the record), and when ``out_dir`` is given writes them as 0/255 PNGs
    ``<fold>_<frame>_{lumen,bg0}.png`` (git-ignored ``runs/1_11_rd/m2/pseudo_bg/``) with their file SHA-256; paths are
    stored relative to ``rel_root`` when given. No pixel data enters the entry.
    """
    import hashlib
    from pathlib import Path
    lumen = np.asarray(masks['lumen'], dtype=bool)
    bg0 = np.asarray(masks['bg0'], dtype=bool)
    if targets.mask_sha256(lumen) != rec['confirmed_lumen_mask_sha256'] or \
            targets.mask_sha256(bg0) != rec['bg0_mask_sha256']:
        raise ValueError(f'{key}: masks do not match the record digests')
    if int(bg0.sum()) != int(rec['bg0_px']) or (bg0 & ~lumen).any():
        raise ValueError(f'{key}: bg0 mask disagrees with bg0_px or leaves the audited lumen')
    fold, frame = key.split(':', 1)
    ent = {'key': key, 'fold': fold, 'frame_id': frame, 'method': PSEUDO_BG_METHOD,
           'confirmed_lumen_mask_sha256': rec['confirmed_lumen_mask_sha256'],
           'bg0_mask_sha256': rec['bg0_mask_sha256'], 'criteria': dict(rec['criteria']),
           'bg0_px': int(rec['bg0_px']), 'confirmed_lumen_px': int(lumen.sum()),
           'min_bg0_pseudo_fg_dist_nm': rec['min_bg0_pseudo_fg_dist_nm'],
           'bg_min_dist_nm': targets.BG_MIN_DIST_NM, 'shape_hw': list(lumen.shape),
           'lumen_mask_path': None, 'bg0_mask_path': None, 'lumen_png_sha256': None, 'bg0_png_sha256': None}
    if out_dir is not None:
        from PIL import Image
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for name, m in (('lumen', lumen), ('bg0', bg0)):
            p = out / f'{fold}_{frame}_{name}.png'
            Image.fromarray((m.astype(np.uint8) * 255)).save(p, format='PNG')
            ent[f'{name}_mask_path'] = str(p.relative_to(rel_root)) if rel_root is not None else str(p)
            ent[f'{name}_png_sha256'] = hashlib.sha256(p.read_bytes()).hexdigest()
    return ent


def validate_pseudo_bg_provenance(entries, mask_loader=None) -> int:
    """Raise ``ValueError`` unless every pseudo-background assignment carries auditable provenance (RD-02, plan 4.3).

    ``entries`` is a mapping ``key -> entry`` or a sequence of entries. Every entry with ``bg0_px > 0`` needs valid
    64-hex ``confirmed_lumen_mask_sha256`` and ``bg0_mask_sha256``, a non-empty ``criteria`` mapping and a finite
    ``min_bg0_pseudo_fg_dist_nm >= 450``. With ``mask_loader(path) -> array``, both saved masks are loaded and must
    re-hash to the recorded digests, ``bg0`` must count ``bg0_px`` pixels and lie inside the lumen. Returns the number
    of entries with ``bg0_px > 0``.
    """
    items = list(entries.items()) if isinstance(entries, Mapping) else [(e.get('key', i), e)
                                                                       for i, e in enumerate(entries)]
    if not items:
        raise ValueError('no pseudo-bg provenance entries')
    n_pos = 0
    for key, e in items:
        if not isinstance(e, Mapping):
            raise ValueError(f'{key}: provenance entry is not a mapping')
        bg0_px = e.get('bg0_px')
        if not isinstance(bg0_px, (int, np.integer)) or isinstance(bg0_px, bool) or bg0_px < 0:
            raise ValueError(f'{key}: bg0_px {bg0_px!r} is not a non-negative integer')
        if bg0_px == 0:
            continue
        n_pos += 1
        for k in ('confirmed_lumen_mask_sha256', 'bg0_mask_sha256'):
            if not _is_sha256(e.get(k)):
                raise ValueError(f'{key}: pseudo-bg assignment lacks a valid {k}')
        if not isinstance(e.get('criteria'), Mapping) or not e['criteria']:
            raise ValueError(f'{key}: pseudo-bg assignment lacks the audit criteria')
        d = e.get('min_bg0_pseudo_fg_dist_nm')
        if d is None or not math.isfinite(float(d)) or float(d) < targets.BG_MIN_DIST_NM:
            raise ValueError(f'{key}: min_bg0_pseudo_fg_dist_nm {d!r} < {targets.BG_MIN_DIST_NM} nm (or missing)')
        if mask_loader is not None:
            if not e.get('lumen_mask_path') or not e.get('bg0_mask_path'):
                raise ValueError(f'{key}: saved mask paths missing')
            lumen = np.asarray(mask_loader(e['lumen_mask_path'])) > 0
            bg0 = np.asarray(mask_loader(e['bg0_mask_path'])) > 0
            if targets.mask_sha256(lumen) != e['confirmed_lumen_mask_sha256']:
                raise ValueError(f'{key}: saved lumen mask fails hash verification')
            if targets.mask_sha256(bg0) != e['bg0_mask_sha256']:
                raise ValueError(f'{key}: saved bg0 mask fails hash verification')
            if int(bg0.sum()) != int(bg0_px) or (bg0 & ~lumen).any():
                raise ValueError(f'{key}: saved bg0 mask disagrees with bg0_px or leaves the lumen')
    return n_pos


def cluster_name(members: Sequence[str]) -> str:
    return 'cluster_' + '_'.join(m.rsplit('_', 1)[-1] for m in members)


def concentration_diagnostics(records: Mapping[str, Mapping[str, Any]], tier_of: Mapping[str, str],
                              clusters: Sequence[Sequence[str]] = OVERLAP_CLUSTERS_IN_POOL,
                              max_share: float = CONCENTRATION_MAX, key: str = 'pseudo_fg_px') -> dict[str, Any]:
    """Share of admitted pseudo-foreground (pixels, as the loss sees it) per tier and per overlap cluster."""
    tot = float(sum(r[key] for r in records.values()))
    by_tier: dict[str, float] = {}
    for f, r in records.items():
        by_tier[tier_of[f]] = by_tier.get(tier_of[f], 0.0) + r[key]
    by_cluster = {cluster_name(c): float(sum(records[m][key] for m in c if m in records)) for c in clusters}
    by_frame = {f: float(r[key]) for f, r in records.items()}
    share = lambda d: {k: (round(v / tot, 4) if tot > 0 else None) for k, v in sorted(d.items())}
    st, sc, sf = share(by_tier), share(by_cluster), share(by_frame)
    mt = max((v for v in st.values() if v is not None), default=None)
    mc = max((v for v in sc.values() if v is not None), default=None)
    top_t = max(st, key=lambda k: st[k] or 0) if st else None
    top_c = max(sc, key=lambda k: sc[k] or 0) if sc else None
    flag = bool(tot <= 0 or (mt is not None and mt >= max_share) or (mc is not None and mc >= max_share))
    return {'measure': f'{key} share (admitted pseudo-foreground pixels)', 'total': tot,
            'share_by_tier': st, 'share_by_overlap_cluster': sc, 'share_by_frame': sf,
            'max_tier_share': mt, 'max_tier': top_t, 'max_cluster_share': mc, 'max_cluster': top_c,
            'max_frame_share': max((v for v in sf.values() if v is not None), default=None),
            'threshold': max_share, 'concentrated': flag,
            'rule': f'concentrated when total admitted pseudo-fg is 0 or one tier / overlap cluster holds >= '
                    f'{max_share:.0%} of it'}


# ================================================================================================ student ==
def student_loss(crit, logits_rev, y_rev, logits_ps, y_ps, weight: float = PSEUDO_WEIGHT):
    """``L_reviewed + weight * L_pseudo``; a term whose batch is all ``255`` (registry returns ``None``) is dropped.
    Returns ``(loss or None, parts)``."""
    l_rev = crit(logits_rev, y_rev)
    l_ps = crit(logits_ps, y_ps) if logits_ps is not None else None
    parts = {'reviewed': None if l_rev is None else float(l_rev.detach()),
             'pseudo': None if l_ps is None else float(l_ps.detach())}
    if l_rev is None and l_ps is None:
        return None, parts
    if l_rev is None:
        return weight * l_ps, parts
    if l_ps is None:
        return l_rev, parts
    return l_rev + weight * l_ps, parts


def assert_equal_budget(configs: Mapping[str, Mapping[str, Any]], reference: Mapping[str, Any] = EQUAL_BUDGET) -> None:
    """Raise ``ValueError`` unless every trained arm uses the reference patch / batch / steps / lr / seeds."""
    for arm, cfg in configs.items():
        for k in EQUAL_BUDGET_KEYS:
            got, want = cfg.get(k), reference[k]
            if k == 'seeds':
                ok = list(got or []) == list(want)
            elif k == 'lr':
                ok = got is not None and math.isclose(float(got), float(want), rel_tol=0, abs_tol=1e-12)
            else:
                ok = got == want
            if not ok:
                raise ValueError(f'arm {arm}: {k} = {got!r} != equal budget {want!r}')


FACTORIAL_LOSSES = ('L1', 'L4', 'L6')
FACTORIAL_TARGETS = ('rough_brush', 'eroded_rim_255')
# plan section 5.2 (RD-M2 row): supervised-only, same budget and seeds, {L1, L4, L6} x {rough_brush, eroded_rim_255}.
SUPERVISED_FACTORIAL = {'A0_rough_L1': ('L1', 'rough_brush'), 'A1_eroded_L1': ('L1', 'eroded_rim_255'),
                        'A4_rough_L4': ('L4', 'rough_brush'), 'A2_eroded_L4': ('L4', 'eroded_rim_255'),
                        'A5_rough_L6': ('L6', 'rough_brush'), 'A3_eroded_L6': ('L6', 'eroded_rim_255')}
CV_FOLDS = ('F0', 'F1', 'F2', 'F3')
FACTORIAL_PROVENANCE = ('RD-M1 reused verbatim', 'RD-M2 trained')


def validate_supervised_factorial(table: Mapping[str, Mapping[str, Any]], reference: Mapping[str, Any] = EQUAL_BUDGET,
                                  folds: Sequence[str] = CV_FOLDS) -> dict[tuple[str, str], str]:
    """Raise ``ValueError`` unless ``table`` holds all six ``{L1, L4, L6} x {rough_brush, eroded_rim_255}`` supervised
    cells exactly once, each a 1-channel grayscale arm with the equal budget (``assert_equal_budget``), the ``F0..F3``
    folds, the reference seeds and an explicit provenance tag. Returns ``{(loss_id, target): arm}``."""
    cells: dict[tuple[str, str], str] = {}
    for arm, rec in table.items():
        if not isinstance(rec, Mapping) or 'factorial_cell' not in rec:
            continue
        pair = (rec.get('loss_id'), rec.get('target'))
        if pair != tuple(rec['factorial_cell']):
            raise ValueError(f'{arm}: factorial_cell {rec["factorial_cell"]!r} != (loss_id, target) {pair!r}')
        if pair[0] not in FACTORIAL_LOSSES or pair[1] not in FACTORIAL_TARGETS:
            raise ValueError(f'{arm}: {pair!r} is not a {FACTORIAL_LOSSES} x {FACTORIAL_TARGETS} cell')
        if pair in cells:
            raise ValueError(f'factorial cell {pair!r} appears twice ({cells[pair]}, {arm})')
        if SUPERVISED_FACTORIAL.get(arm) not in (None, pair):
            raise ValueError(f'{arm}: expected cell {SUPERVISED_FACTORIAL[arm]!r}, got {pair!r}')
        if rec.get('input') != 'gray':
            raise ValueError(f'{arm}: input {rec.get("input")!r} is not 1-ch normalised grayscale')
        if rec.get('provenance') not in FACTORIAL_PROVENANCE:
            raise ValueError(f'{arm}: provenance {rec.get("provenance")!r} not in {FACTORIAL_PROVENANCE}')
        if list(rec.get('folds') or []) != list(folds):
            raise ValueError(f'{arm}: folds {rec.get("folds")!r} != {list(folds)}')
        if list(rec.get('seeds') or []) != list(reference['seeds']):
            raise ValueError(f'{arm}: seeds {rec.get("seeds")!r} != {list(reference["seeds"])}')
        assert_equal_budget({arm: rec.get('budget') or {}}, reference)
        cells[pair] = arm
    want = {(l, t) for l in FACTORIAL_LOSSES for t in FACTORIAL_TARGETS}
    if set(cells) != want:
        raise ValueError(f'supervised factorial incomplete: missing cells {sorted(want - set(cells))}')
    return cells


def _worse(student: float | None, teacher: float | None) -> bool | None:
    """Lower-is-better metric: True if the student is worse; None if the comparison is not evaluable."""
    if student is None or teacher is None:
        return None
    return bool(student > teacher)


def evaluate_student_rollback(teacher: Mapping[str, Any], student: Mapping[str, Any],
                              concentration: Mapping[str, Any], *, cycle: int = 1) -> dict[str, Any]:
    """Hard rollback on dev grouped CV only (plan section 4.3).

    ``teacher`` / ``student`` carry ``split`` (must be ``'dev_cv'``), ``centerline_f1_50nm``, ``distractor_fp_pct`` and
    ``false_bridge_rate``. A non-evaluable comparison (``None`` on either side) counts against the student (the
    criterion cannot be verified), never for it.
    """
    if cycle > MAX_CYCLES:
        raise ValueError(f'at most {MAX_CYCLES} teacher-student cycle(s)')
    for name, rec in (('teacher', teacher), ('student', student)):
        src = str(rec.get('split', '')).lower()
        if src != ROLLBACK_SPLIT or any(s in src for s in FORBIDDEN_ROLLBACK_SOURCES):
            raise ValueError(f'{name} rollback metrics must come from dev CV only (got split {rec.get("split")!r})')
    reasons = []
    f1s, f1t = student.get('centerline_f1_50nm'), teacher.get('centerline_f1_50nm')
    if f1s is None or f1t is None or f1s < f1t:
        reasons.append(f'dev-CV macro centerline_f1_50nm {f1s} < teacher {f1t} (or not evaluable)')
    for k in ('distractor_fp_pct', 'false_bridge_rate'):
        w = _worse(student.get(k), teacher.get(k))
        if w is None or w:
            reasons.append(f'{k} student {student.get(k)} worse than teacher {teacher.get(k)} (or not evaluable)')
    if concentration.get('concentrated'):
        folds = concentration.get('concentrated_folds')
        reasons.append(f'pseudo-labels concentrated (>= {concentration.get("threshold", CONCENTRATION_MAX)} in one tier '
                       f'or overlap cluster): pooled max tier share {concentration.get("max_tier_share")} '
                       f'({concentration.get("max_tier")}), pooled max cluster share '
                       f'{concentration.get("max_cluster_share")} ({concentration.get("max_cluster")})'
                       + (f'; concentrated fold teachers {folds}' if folds else ''))
    return {'rolled_back': bool(reasons), 'reasons': reasons, 'cycle': cycle, 'max_cycles': MAX_CYCLES,
            'metric_source': ROLLBACK_SPLIT, 'reserved_pool_used': False,
            'teacher': {k: teacher.get(k) for k in ('centerline_f1_50nm', 'distractor_fp_pct', 'false_bridge_rate')},
            'student': {k: student.get(k) for k in ('centerline_f1_50nm', 'distractor_fp_pct', 'false_bridge_rate')},
            'rule': 'reject the student if dev-CV macro F1@50 drops, distractor FP or insertion FBR worsens (or is '
                    'not evaluable), or >= 50 % of admitted pseudo-fg concentrates in one tier / overlap cluster; '
                    'max 1 cycle; dev CV only (never the reserved pool / H1-2b)'}


# ================================================================================================ report ==
M2_TABLES = ('autonomous_b5_baselines', 'supervised_and_vfm_arms', 'semisup_arms', 'prompted_diagnostics')


def _walk(obj: Any, path: str = ''):
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            p = f'{path}.{k}' if path else str(k)
            yield p, k, v
            yield from _walk(v, p)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from _walk(v, f'{path}[{i}]')


def _has_fgdice(name: Any) -> bool:
    s = str(name).lower().replace('-', '_')
    return any(f in s or f in s.replace('_', '') for f in FORBIDDEN_HEADLINE_SUBSTRINGS)


def validate_rd_m2_report(report: Mapping[str, Any], split: Mapping[str, Any] | None = None) -> None:
    """Raise ``ValueError`` unless the RD-M2 report keeps its tables apart and its headlines clean (SPEC-1.11-RD-04).

    * the four tables ``M2_TABLES`` exist as distinct mappings with pairwise-disjoint method keys, and the RD-M1
      separation validator passes with the supervised / VFM / semi-supervised arms as the neural tables;
    * ``headline_metrics`` and every ``headline`` block anywhere in the report omit rough-brush fgDice, which appears
      only under ``ablation_diagnostics`` keys;
    * every promotion gate (``promotion_gates``) is labelled ``descriptive_dev_gate``.
    """
    for t in M2_TABLES + ('headline_metrics', 'promotion_gates'):
        if t not in report:
            raise ValueError(f'report lacks top-level key {t!r}')
    tabs = {t: report[t] for t in M2_TABLES}
    for t, v in tabs.items():
        if not isinstance(v, Mapping):
            raise ValueError(f'{t} must be a mapping')
    keys = {t: set(v.get('methods', v)) if t == 'prompted_diagnostics' else set(v) for t, v in tabs.items()}
    names = list(keys)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if keys[a] & keys[b] - {'source', 'note', 'split', 'role', 'source_sha256'}:
                raise ValueError(f'methods {sorted(keys[a] & keys[b])} appear in both {a!r} and {b!r}')
    view = {'autonomous_b5_baselines': report['autonomous_b5_baselines'],
            'prompted_diagnostics': report['prompted_diagnostics'], 'headline_metrics': report['headline_metrics'],
            'tier1_neural_arms': {**report['supervised_and_vfm_arms'], **report['semisup_arms']}}
    validate_rd_m1_report_separation(view, split)
    for h in report['headline_metrics']:
        if _has_fgdice(h):
            raise ValueError(f'rough-brush fgDice {h!r} appears in headline_metrics')
    for path, k, v in _walk(report):
        if str(k) == 'headline' and isinstance(v, Mapping):
            bad = [m for m in v if _has_fgdice(m)]
            if bad:
                raise ValueError(f'rough-brush fgDice {bad} appears in a headline block at {path}')
        if _has_fgdice(k) and 'ablation_diagnostics' not in path:
            raise ValueError(f'rough-brush fgDice key outside ablation_diagnostics at {path}')
    gates = report['promotion_gates']
    if not isinstance(gates, Mapping) or not gates:
        raise ValueError('promotion_gates must be a non-empty mapping')
    for name, g in gates.items():
        if not isinstance(g, Mapping) or g.get('label') != DEV_GATE_LABEL:
            raise ValueError(f'promotion gate {name!r} is not labelled {DEV_GATE_LABEL!r}')
