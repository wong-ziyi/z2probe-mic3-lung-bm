# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""Standalone offline CPU replay for Challenge 1.11 (target < 5 s, 0 GPU-h).

Re-runs the torch-free NumPy helpers of ``mic_agent.bm_1_11`` on small synthetic inputs and checks the committed
release JSON (and their ``.sha256`` sidecars) in the seven ``bench/results/*-1-11-rd-*`` folders for parity with the
frozen code constants. No tissue image is opened, no model is loaded, ``torch`` is never imported and nothing is
written. CPU target: well under 5 s, 0 GPU-h.

Fail-closed by default: a missing release artifact or sidecar is a FAILURE, so a clean run means every check executed
and passed (0 skipped). ``--allow-partial`` is an explicit opt-in for partial standalone trees: a missing artifact or
sidecar is then reported as ``skipped: absent`` (never as a pass) and does not fail the run. A malformed sidecar or a
SHA-256 mismatch fails the run in both modes.

DEC-41f / DEC-41f.1 (five ``artifact/dec41f_*`` checks) read the ten receipts and ``.sha256`` sidecars in
``bench/results/2026-12-17-1-11-dec41f-emdino-v2``. They are fail-closed in both modes: a missing DEC-41f file is a
FAILURE even with ``--allow-partial``. They never import ``torch``, ``omniem``, ``monai``, ``transformers`` or ``timm``.

DEC-41g / DEC-41g.1 (four ``artifact/dec41g_*`` checks) read the six receipts and ``.sha256`` sidecars in
``bench/results/2026-12-17-1-11-dec41g-discrepancy`` (freeze, preserved Round-1 summary / ledger, additive Round-2
summary / ledger, NOTES.md). They are fail-closed in both modes, like the DEC-41f checks.

Usage::

    python scripts/bm_1_11_replay.py                    # concise PASS / FAIL lines, strict
    python scripts/bm_1_11_replay.py --json             # machine-readable report, strict
    python scripts/bm_1_11_replay.py --allow-partial    # tolerate absent artifacts (reported as SKIP)
    python scripts/bm_1_11_replay.py --root PATH        # read bench/results under PATH instead of this repo

Exit code 0 when every check passes (strict: and none was skipped), 1 otherwise.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO / 'src') not in sys.path:
    sys.path.insert(0, str(REPO / 'src'))

import numpy as np  # noqa: E402

from mic_agent.bm_1_11 import correspondence_audit as CA  # noqa: E402
from mic_agent.bm_1_11 import features_l1, m0_phantoms, sbfsem_3d, targets  # noqa: E402

RESULTS_REL = Path('bench') / 'results'
M0 = '2026-12-15-1-11-rd-m0'
M1 = '2026-12-15-1-11-rd-m1'
M2 = '2026-12-15-1-11-rd-m2'
M2B = '2026-12-16-1-11-rd-m2b-dec41a'
M3 = '2026-12-16-1-11-rd-m3-sbfsem'
M4 = '2026-12-16-1-11-rd-m4-morph'
M4D = '2026-12-16-1-11-rd-m4d-bio-morph'
RELEASE_DIRS = (M0, M1, M2, M2B, M3, M4, M4D)
MIN_RELEASE_JSON = 12                                     # 4 (M0) + 1 (M1) + 1 (M2) + 1 (M2b) + 1 (M3) + 3 (M4) + 1 (M4D)
_SHA256_HEX_RE = re.compile(r'^[0-9a-fA-F]{64}$')


def release_dir(root: Path, name: str) -> Path:
    return Path(root) / RESULTS_REL / name


class CheckError(AssertionError):
    pass


class Absent(Exception):
    """A release artifact or sidecar is missing and ``--allow-partial`` was given: reported as a skip, never a pass."""


def need(cond: bool, msg: str) -> None:
    if not cond:
        raise CheckError(msg)


def raises_value_error(fn) -> bool:
    try:
        fn()
    except ValueError:
        return True
    return False


_JSON_CACHE: dict[tuple[str, int, int], object] = {}


def load_json(p: Path):
    """Parse ``p`` once per process (keyed on path, mtime and size, so an edited file is parsed again)."""
    st = p.stat()
    key = (str(p), st.st_mtime_ns, st.st_size)
    if key not in _JSON_CACHE:
        _JSON_CACHE[key] = json.loads(p.read_text(encoding='utf-8'))
    return _JSON_CACHE[key]


def _rel(p: Path, root: Path) -> str:
    try:
        return p.relative_to(root).as_posix()
    except ValueError:
        return p.name


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sidecar_for(p: Path) -> Path | None:
    """``x.json.sha256`` or ``x.sha256`` next to ``x.json`` (the committed M0 / M4 sidecars use ``x.sha256``)."""
    for c in (p.with_name(p.name + '.sha256'), p.with_suffix('.sha256')):
        if c.is_file():
            return c
    return None


def expected_target_for_sidecar(sc: Path) -> str:
    return sc.name[:-7] if sc.name.endswith('.json.sha256') else sc.with_suffix('.json').name


def parse_sidecar(sc: Path, expected_name: str | None = None) -> tuple[str, str]:
    """Parse and validate a canonical single-record ``<64-hex>  [*]<filename>`` sidecar."""
    raw = sc.read_text(encoding='utf-8')
    lines = raw.splitlines()
    need(len(lines) == 1 and lines[0].strip() != '', f'{sc.name}: expected a single checksum record line')
    parts = lines[0].split()
    need(len(parts) == 2, f'{sc.name}: expected exactly 2 fields (digest filename), got {len(parts)}')
    digest, raw_name = parts
    need(bool(_SHA256_HEX_RE.fullmatch(digest)), f'{sc.name}: malformed non-hex or wrong-length sha256 digest')
    target_name = raw_name[1:] if raw_name.startswith('*') else raw_name
    need(bool(target_name) and '/' not in target_name and '\\' not in target_name
         and target_name not in ('.', '..') and Path(target_name).name == target_name,
         f'{sc.name}: invalid target filename {raw_name!r}')
    want_name = expected_name if expected_name is not None else expected_target_for_sidecar(sc)
    need(target_name == want_name, f'{sc.name}: names {target_name!r}, expected {want_name!r}')
    return digest.lower(), target_name


def verify_sidecar(p: Path, allow_partial: bool) -> str:
    """SHA-256 of ``p`` checked against its sidecar. A missing sidecar fails (strict) or is ``Absent``
    (``allow_partial``); a malformed sidecar (see ``parse_sidecar``) or a digest mismatch always fails."""
    sc = sidecar_for(p)
    if sc is None:
        msg = f'{p.name}: .sha256 sidecar missing'
        if allow_partial:
            raise Absent(msg)
        raise CheckError(msg)
    expected_digest, _ = parse_sidecar(sc, expected_name=p.name)
    digest = sha256_file(p)
    need(digest == expected_digest, f'{p.name}: sha256 {digest[:12]} != sidecar {expected_digest[:12]}')
    return digest


def flatten_ids(v) -> set[str]:
    """Every string frame id inside a list / dict / nested structure."""
    out: set[str] = set()
    if isinstance(v, str):
        out.add(v)
    elif isinstance(v, dict):
        for x in v.values():
            out |= flatten_ids(x)
    elif isinstance(v, (list, tuple)):
        for x in v:
            out |= flatten_ids(x)
    return out


# ============================================================================================== synthetic checks ==
def check_m0_phantoms() -> dict:
    ow = m0_phantoms.operational_w_sharp_nm
    need(ow(3.37705) == 10.0, 'operational_w_sharp_nm(3.37705) != 10.0')
    need(abs(ow(5.510343) - 11.020686) < 1e-6, 'operational_w_sharp_nm(5.510343) != 11.020686')
    need(m0_phantoms.grazing_flag(10.5, 3.37705) is True, 'grazing_flag(10.5, 3.37705) is not True')
    need(m0_phantoms.grazing_flag(10.5, 5.510343) is False, 'grazing_flag(10.5, 5.510343) is not False')
    # frozen_thresholds() runs slab_calibration() internally (it raises on any calibration failure); reuse its result
    # instead of a second slab projection to stay inside the time budget.
    th = m0_phantoms.frozen_thresholds(include_registry_phantoms=False)
    gg = th['grazing_guaranteed_deg']
    need(gg['tiers_le_5.51034_nm_per_px'] == 15.0, f'grazing_guaranteed_deg tiers_le_5.51034 = {gg}')
    need(gg['all_tiers'] == 18.0, f'grazing_guaranteed_deg all_tiers = {gg}')
    by_tier = th['operational_w_sharp_nm_by_tier']
    need(len(by_tier) == 6, f'operational_w_sharp_nm_by_tier has {len(by_tier)} tiers, expected 6')
    cal = th['slab_calibration']
    for k in ('passes_0_to_8_deg', 'flags_ge_15_deg_at_tiers_le_5_510343', 'flags_ge_18_deg_at_all_tiers'):
        need(cal.get(k) is True, f'slab_calibration[{k!r}] is not True')
    need(cal['max_abs_err_support_nm'] <= cal['tolerance_nm'] and cal['max_abs_err_ramp_nm'] <= cal['tolerance_nm'],
         'slab projection error exceeds tolerance')
    return {'n_tiers': len(by_tier), 'grazing_guaranteed_deg': gg,
            'max_abs_err_support_nm': cal['max_abs_err_support_nm'], 'max_abs_err_ramp_nm': cal['max_abs_err_ramp_nm']}


def check_targets() -> dict:
    px = 4.0
    brush = np.zeros((300, 500), bool)
    brush[144:157, :] = True
    bg0 = np.zeros((300, 500), bool)
    bg0[0:20, :] = True                                  # row 19 -> row 144: 125 px = 500 nm >= 450 nm
    tgt = targets.build_trinary_target(brush, px, confirmed_bg_mask=bg0)
    counts = targets.validate_trinary_target_contract(tgt, brush, bg0, px)
    need(set(np.unique(tgt).tolist()) <= {0, 1, 255}, 'target values outside {0, 1, 255}')
    need(bool((tgt == 1).any()), 'no foreground pixel')
    need(int(((tgt == 1) & ~brush).sum()) == 0, 'foreground outside brush')
    need(int((tgt == 0).sum()) == int(bg0.sum()), f'n_bg0 {(tgt == 0).sum()} != confirmed {bg0.sum()}')
    return {k: counts[k] for k in ('n_fg', 'n_bg0', 'n_ignore', 'n_brush', 'min_bg0_brush_dist_nm')}


def _smooth_rows(img: np.ndarray, passes: int = 2) -> np.ndarray:
    """Subtle separable [1, 2, 1] / 4 blur along rows (edge-replicated), NumPy only."""
    x = img.astype(np.float64)
    for _ in range(passes):
        p = np.pad(x, ((1, 1), (0, 0)), mode='edge')
        x = 0.25 * p[:-2] + 0.5 * p[1:-1] + 0.25 * p[2:]
    return x


def check_features_l1() -> dict:
    img = np.full((64, 64), 0.5)
    img[30:35, :] = 0.2                                  # dark row 32 +- 2
    img = _smooth_rows(img).astype(np.float32)
    ch = features_l1.compute_l1_channels(img, 4.0)
    exp = 1 + 4 * len(features_l1.DEFAULT_SCALES_NM)
    need(ch.shape == (13, 64, 64) and exp == 13, f'channel shape {ch.shape} (expected (13, 64, 64))')
    need(bool(np.all(np.isfinite(ch))), 'non-finite channel values')
    return {'shape': list(ch.shape), 'dtype': str(ch.dtype)}


def check_sbfsem_3d() -> dict:
    rng = np.random.default_rng(0)
    vol = np.full((7, 64, 64), 0.5) + rng.normal(0.0, 0.01, (7, 64, 64))
    vol[:, 30:35, :] -= 0.3                              # dark horizontal band in every slice
    vol = vol.astype(np.float32)
    core = np.zeros((64, 64), bool)
    core[31:34, :] = True
    stats = sbfsem_3d.mad_stats(vol[0])
    need(all(math.isfinite(v) for v in stats) and stats[1] > 0, f'mad_stats {stats}')
    norm = sbfsem_3d.normalize(vol[0], stats)
    need(norm.shape == vol[0].shape and bool(np.all(np.isfinite(norm))), 'normalize output bad')
    need(float(np.median(norm[core])) < 0, 'dark core not negative after normalisation')
    blk = sbfsem_3d.block_scramble_patch(norm, np.random.default_rng(0))
    need(blk.shape == norm.shape, f'block_scramble shape {blk.shape}')
    need(np.allclose(np.sort(blk.ravel()), np.sort(norm.ravel())), 'block scramble changed grey values')
    perm_vol, order = sbfsem_3d.permute_z_order(vol, seed=1, n_fixed_tail=1)
    need(order[-1] == 6, f'tail slice moved: {order}')
    lead = order[:6]
    need(sorted(lead) == list(range(6)), f'leading order not a permutation of 0..5: {lead}')
    need(all(lead[i] != i for i in range(6)), f'leading order is not a derangement: {lead}')
    need(np.array_equal(perm_vol, vol[order]), 'perm_vol != vol[order]')
    pol = sbfsem_3d.raw_tiff_polarity_stats(vol[0], vol[0], core)
    need(pol['pixel_identical_to_png'] is True and pol['polarity'] == 'dark', f'raw_tiff_polarity_stats {pol}')
    mad_core = pol['mad_core_full_frame']
    need(mad_core is not None and math.isfinite(float(mad_core)) and float(mad_core) < 0,
         f'mad_core_full_frame {mad_core}')
    pc = sbfsem_3d.polarity_check(vol[0], core, stats)
    need(math.isfinite(float(pc['mad_core'])) and float(pc['mad_core']) < 0, f'polarity_check {pc}')
    return {'z_order': order, 'mad_core_full_frame': mad_core, 'polarity_check_mad_core': pc['mad_core']}


def _bm_band(shape, px_nm, row, *, core_nm=40.0, rail_nm=16.0, noise=0.01, seed=0):
    """Horizontal BM band: dark 0.1 core flanked by bright 0.9 rails on 0.5 (mask = core + rails)."""
    rng = np.random.default_rng(seed)
    img = np.full(shape, 0.5)
    r = np.arange(shape[0])[:, None]
    c = np.arange(shape[1])[None, :]
    inc = (c >= 20) & (c < shape[1] - 20)
    d = np.abs(r - row) * px_nm
    img = np.where(inc & (d < core_nm / 2), 0.1, np.where(inc & (d < core_nm / 2 + rail_nm), 0.9, img))
    mask = np.broadcast_to(inc & (d < core_nm / 2 + rail_nm), shape).copy()
    return img + rng.normal(0.0, noise, shape), mask


def _h1_frames(shifts, n_common=40):
    return {f'F{i:02d}': {'n_common': n_common, 'n_base_sites': n_common, 'widths_complete': True,
                          'tau_rail': {'width_shift_nm': s}, 'tau_densa': {'width_shift_nm': 1.0}}
            for i, s in enumerate(shifts)}


def _forge_pass(h):
    fids = sorted(h['audits'])
    for tk in ('tau_rail', 'tau_densa'):
        h[tk].update(status='PASS', per_frame_shift_nm={f: 0.0 for f in fids}, failing_frames=[],
                     n_eligible=len(fids), max_shift_nm_unrounded=0.0)
    h.update(status='PASS', eligible_frames=fids, ineligible_frames={})


def check_correspondence_audit() -> dict:
    out: dict = {}
    # --- F-03-R2: every 8-connected skeleton edge (T-junction + chamfered ring)
    t = np.zeros((60, 60), bool)
    t[20, 5:36] = True
    t[21:41, 20] = True
    ring = np.zeros((60, 60), bool)
    ring[10, 10:31] = ring[30, 10:31] = ring[10:31, 10] = ring[10:31, 30] = True
    ring[10, 10] = ring[10, 30] = ring[30, 10] = ring[30, 30] = False
    for name, mask, n_edges, arc in (('t_junction', t, 52, 50.0 + 2.0 * math.sqrt(2.0)),
                                     ('ring', ring, 76, 72.0 + 4.0 * math.sqrt(2.0))):
        pts = {(int(r), int(c)) for r, c in np.argwhere(mask)}
        edges = CA._component_edges(pts)
        got = math.fsum(math.hypot(q[0] - p[0], q[1] - p[1]) for p, q in edges)
        need(len(edges) == n_edges, f'{name}: {len(edges)} edges, expected {n_edges}')
        need(abs(got - arc) < 1e-9, f'{name}: arc {got} != {arc}')
        out[f'{name}_edges'] = len(edges)

    # --- F-01-R2: mask-only cut on an intact BM image is never a G_candidate
    px = 4.0
    img, mask = _bm_band((300, 500), px, 150)
    ev = mask.copy()
    ev[:, 225:276] = False
    g = CA.extract_gaps_and_continuity(img, ev, px)
    need(g['n_gaps'] == 1, f'mask-only cut: {g["n_gaps"]} gaps ({g["gap_counts"]})')
    f = g['gaps'][0]['features']
    need(g['gaps'][0]['gap_class'] != 'G_candidate', 'mask-only cut classified G_candidate')
    need(f['abrupt_ends'] is False and f['non_bm_tissue_fill'] is False,
         f'mask-only cut: abrupt_ends={f["abrupt_ends"]} non_bm_tissue_fill={f["non_bm_tissue_fill"]}')
    out['mask_only_gap_class'] = g['gaps'][0]['gap_class']
    # genuinely interrupted, tissue-filled gap (span extended to the skeleton endpoints, as in the unit test)
    ends = CA._skeleton_graph(ev)['endpoints_rc']
    left = [int(c) for r, c in ends if 100 <= r <= 200 and 150 <= c < 250]
    right = [int(c) for r, c in ends if 100 <= r <= 200 and 250 < c <= 350]
    c0 = min(226, max(left, default=225) + 1)
    c1 = max(276, min(right, default=276))
    tis = img.copy()
    tis[100:201, c0:c1] = np.random.default_rng(7).normal(float(np.median(img)), 0.025, (101, c1 - c0))
    gt = CA.extract_gaps_and_continuity(tis, ev, px)
    need(gt['gap_counts'].get('G_candidate') == 1, f'tissue gap: gap_counts {gt["gap_counts"]}')
    out['tissue_gap_counts'] = {k: v for k, v in gt['gap_counts'].items() if v}

    # --- no silent bridge
    r = CA.assert_no_silent_bridge(ev, None, ev.copy())
    need(r['no_silent_bridge'] is True and r['bridge_px_added_to_L_res'] == 0, f'assert_no_silent_bridge {r}')
    leaked = ev.copy()
    leaked[150, 250] = True
    need(raises_value_error(lambda: CA.assert_no_silent_bridge(ev, None, leaked)), '1 bridge px did not raise')

    # --- F-05-R2: unrounded H1-2b
    st = {k: CA.evaluate_h1_2b_unrounded(_h1_frames(v))['status']
          for k, v in (('8x5.0', [5.0] * 8), ('7x5.0+5.0001', [5.0] * 7 + [5.0001]), ('7_frames', [5.0] * 7))}
    need(st == {'8x5.0': 'PASS', '7x5.0+5.0001': 'FAIL', '7_frames': 'UNRESOLVED'}, f'h1_2b statuses {st}')
    out['h1_2b_statuses'] = st
    zero = {k: 0 for k in CA.SITE_CLASSES}
    rt = CA.summarize_width_retention({'f': {44: {**zero, 'M_grazing': 5}}}, {'f': {'n_common': 0}})
    row = rt['per_width']['44']
    need(row['n_m_dual'] == 0 and row['attrition'] is None, f'n_m_dual=0 retention row {row}')

    # --- validate_summary_m4 on a valid synthetic UNRESOLVED summary + corruption gates
    empty = {w: {'sites': []} for w in CA.H1_2B_WIDTHS_NM}
    audits = {f'R{i}': CA.audit_brush_correspondence(empty, 4.0) for i in range(8)}
    need(all(a['n_base_sites'] >= a['n_common'] for a in audits.values()), 'n_base_sites < n_common')
    h = CA.evaluate_h1_2b_unrounded(audits)
    h['audits'] = audits
    need(h['status'] == 'UNRESOLVED', f'synthetic h1_2b status {h["status"]}')
    sc = dict(zero, M_grazing=10)
    summ = {'site_taxonomy': {'classes': list(CA.SITE_CLASSES), 'site_counts': sc, 'n_total_sites': 10},
            'gap_taxonomy': {'classes': list(CA.GAP_CLASSES), 'gap_counts': {k: 0 for k in CA.GAP_CLASSES}},
            'continuity': CA.compute_continuity_interval(100.0, 0, 0, 0, 0, 0),
            'no_silent_bridge': {'no_silent_bridge': True, 'bridge_px_added_to_L_res': 0},
            'profile_width_nm': 50.0, 'claim_ceiling': CA.DEC39_CLAIM_CEILING, 'h1_2b': h,
            'gap_insertion': {'false_bridge_rate': 0.02, 'ok': True}}
    need(CA.validate_summary_m4(copy.deepcopy(summ)) is True, 'valid synthetic summary rejected')
    s_ok = copy.deepcopy(summ)
    s_ok['gap_insertion'].pop('ok')
    s_aud = copy.deepcopy(summ)
    _forge_pass(s_aud['h1_2b'])
    s_aud['h1_2b'].pop('audits')
    s_cnt = copy.deepcopy(summ)
    for a in s_cnt['h1_2b']['audits'].values():
        a['n_base_sites'], a['n_common'] = 0, 30
        for tk in ('tau_rail', 'tau_densa'):
            if isinstance(a.get(tk), dict):
                a[tk]['width_shift_nm'] = 0.0
            else:
                a[tk] = {'width_shift_nm': 0.0}
    _forge_pass(s_cnt['h1_2b'])
    for name, bad in (('no_gap_insertion_ok', s_ok), ('no_h1_2b_audits', s_aud), ('n_common_gt_n_base', s_cnt)):
        need(raises_value_error(lambda b=bad: CA.validate_summary_m4(b)), f'validate_summary_m4 accepted {name}')
    out['validate_summary_m4_gates'] = 3
    return out


# ============================================================================================== artifact checks ==
# Every artifact check takes ``(root, allow_partial)``. Strict (default): a missing artifact is a CheckError.
# ``allow_partial``: a missing artifact raises Absent (reported as a skip, never as a pass).
def require(p: Path, root: Path, allow_partial: bool) -> Path:
    if not p.is_file():
        rel = _rel(p, root)
        if allow_partial:
            raise Absent(rel)
        raise CheckError(f'{rel}: required artifact missing')
    return p


def reserved_frames(root: Path, allow_partial: bool) -> set[str] | None:
    """The 8 reserved prospective frames from ``split_1_11_v1.json``; None only when it is absent under
    ``allow_partial`` (the caller then reports its disjointness assertion as not verified)."""
    p = release_dir(root, M0) / 'split_1_11_v1.json'
    if not p.is_file():
        if allow_partial:
            return None
        raise CheckError(f'{_rel(p, root)}: required artifact missing (reserved prospective frames)')
    frames = load_json(p)['reserved_prospective_pool']['frames']
    need(len(frames) == 8 and len(set(frames)) == 8, f'reserved pool has {len(set(frames))} frames, expected 8')
    return set(frames)


def _ledger_disjoint(s: dict, label: str, reserved: set[str] | None) -> int:
    """``set(frame_read_ledger)`` must not touch the reserved pool. Run after every other assertion of a check, so a
    missing split (``allow_partial`` only) turns the check into a skip, never into a pass."""
    ledger = s['frame_read_ledger']
    need(isinstance(ledger, dict) and len(ledger) > 0, f'{label}: frame_read_ledger is empty or not a mapping')
    need(s.get('reserved_frames_read', []) == [], f'{label}: reserved_frames_read {s.get("reserved_frames_read")}')
    if reserved is None:
        raise Absent(f'split_1_11_v1.json absent: {label} reserved-frame disjointness not verified')
    overlap = set(ledger) & reserved
    need(not overlap, f'{label}: frame_read_ledger reads reserved frames {sorted(overlap)}')
    return len(ledger)


def check_pilot_replay_parity(root: Path, allow_partial: bool) -> dict:
    j = load_json(require(release_dir(root, M0) / 'pilot_replay_parity.json', root, allow_partial))
    need(j['all_match'] is True, f'pilot_replay_parity all_match = {j["all_match"]!r}')
    need(j['tissue_pixels_read'] == 0, f'pilot_replay_parity tissue_pixels_read = {j["tissue_pixels_read"]!r}')
    return {'all_match': True, 'tissue_pixels_read': 0}


def check_summary_m1(root: Path, allow_partial: bool) -> dict:
    s = load_json(require(release_dir(root, M1) / 'summary_m1.json', root, allow_partial))
    need(len(s['cv_frames']) == 8 and len(set(s['cv_frames'])) == 8, f'summary_m1 cv_frames {s["cv_frames"]}')
    need(s['best_grayscale_arm'] == 'A1_eroded_L1', f'summary_m1 best_grayscale_arm {s["best_grayscale_arm"]!r}')
    n = _ledger_disjoint(s, 'summary_m1', reserved_frames(root, allow_partial))
    return {'n_cv_frames': 8, 'best_grayscale_arm': s['best_grayscale_arm'], 'n_ledger_frames': n}


def check_summary_m2(root: Path, allow_partial: bool) -> dict:
    s = load_json(require(release_dir(root, M2) / 'summary_m2.json', root, allow_partial))
    killed = s['b3_kill_switch']['killed']
    need(killed is True, f'summary_m2 b3_kill_switch.killed = {killed!r}')
    n = _ledger_disjoint(s, 'summary_m2', reserved_frames(root, allow_partial))
    return {'b3_killed': True, 'n_ledger_frames': n}


def check_summary_m2b(root: Path, allow_partial: bool) -> dict:
    s = load_json(require(release_dir(root, M2B) / 'summary_m2b.json', root, allow_partial))
    g = s['dec41a_gates']
    need(g['status'] == 'C2_WINNING_BAR', f'dec41a_gates.status {g["status"]!r}')
    need(g['selected_dec41a_arm'] == 'C2_dinov2b_lora_nnPU', f'dec41a_gates.selected {g["selected_dec41a_arm"]!r}')
    need(g['unlock_rd_m3'] is True, f'dec41a_gates.unlock_rd_m3 = {g["unlock_rd_m3"]!r}')
    f1 = round(s['dec41a_arms']['C2_dinov2b_lora_nnPU']['fold_cal']['headline']['centerline_f1_50nm'], 4)
    need(f1 == 0.8303, f'C2 fold_cal headline centerline_f1_50nm {f1} != 0.8303')
    n = _ledger_disjoint(s, 'summary_m2b', reserved_frames(root, allow_partial))
    return {'status': g['status'], 'selected_dec41a_arm': g['selected_dec41a_arm'],
            'c2_fold_cal_centerline_f1_50nm': f1, 'n_ledger_frames': n}


def check_m0_frozen_thresholds(root: Path, allow_partial: bool) -> dict:
    j = load_json(require(release_dir(root, M0) / 'm0_frozen_thresholds.json', root, allow_partial))
    by_tier = j['operational_w_sharp_nm_by_tier']
    exp_keys = {repr(float(px)) for px in m0_phantoms.TIERS_NM_PER_PX}
    need(set(by_tier) == exp_keys, f'tier keys {sorted(by_tier)} != {sorted(exp_keys)}')
    for k, v in by_tier.items():
        need(abs(float(v) - m0_phantoms.operational_w_sharp_nm(float(k))) < 1e-9, f'tier {k}: {v} != code')
    gg = j['grazing_guaranteed_deg']
    need(gg.get('tiers_le_5.51034_nm_per_px') == 15.0 and gg.get('all_tiers') == 18.0, f'grazing_guaranteed {gg}')
    return {'n_tiers': len(by_tier), 'min_tier_nm_per_px': min(map(float, by_tier)),
            'max_tier_nm_per_px': max(map(float, by_tier))}


def check_split(root: Path, allow_partial: bool) -> dict:
    p = require(release_dir(root, M0) / 'split_1_11_v1.json', root, allow_partial)
    digest = verify_sidecar(p, allow_partial)
    s = load_json(p)
    folds = s['tem_cv_folds']
    need(len(folds) == 4, f'{len(folds)} tem_cv_folds, expected 4')
    reserved = set(s['reserved_prospective_pool']['frames'])
    need(len(s['reserved_prospective_pool']['frames']) == 8 and len(reserved) == 8, 'reserved pool is not 8 frames')
    fold_ids = flatten_ids({k: v.get('val', v) if isinstance(v, dict) else v for k, v in folds.items()})
    pool = s['rd_m2_unlabelled_pool']
    pool_ids = set(pool['frames']) if isinstance(pool, dict) and 'frames' in pool else flatten_ids(pool)
    locked = flatten_ids(s['fold_locked_unlabelled'])
    for name, other in (('tem_cv_folds', fold_ids), ('rd_m2_unlabelled_pool', pool_ids),
                        ('fold_locked_unlabelled', locked)):
        need(not reserved & other, f'reserved pool overlaps {name}: {sorted(reserved & other)}')
    return {'sha256': digest, 'n_folds': len(folds), 'n_reserved': len(reserved)}


def check_bg_manifest(root: Path, allow_partial: bool) -> dict:
    j = load_json(require(release_dir(root, M0) / 'bg_confirmation_manifest.json', root, allow_partial))
    tot = j['totals']['final_bg0_px']
    need(tot == 4151474, f'totals.final_bg0_px {tot} != 4151474')
    return {'final_bg0_px': tot}


def check_summary_m3(root: Path, allow_partial: bool) -> dict:
    s = load_json(require(release_dir(root, M3) / 'summary_m3.json', root, allow_partial))
    arm = 'VFM_nnPU_L8'
    g = s['part_a']['arms'][arm]['train_half_cal']['two_sided_guard']['pass']
    need(g is True, f'part_a {arm} train_half_cal two_sided_guard.pass = {g}')
    zp = s['part_b']['arms'][arm]['z_persistence']['persist_ge3_slices']
    need(float(zp) >= 0.60, f'part_b {arm} persist_ge3_slices {zp} < 0.60')
    dc = s['part_b']['shuffled_z']['arms'][arm]['drop']['continuity_drops_cleanly']
    need(dc is True, f'shuffled_z {arm} continuity_drops_cleanly = {dc}')
    return {'two_sided_guard_pass': g, 'persist_ge3_slices': zp, 'shuffled_z_drops_cleanly': dc}


def check_freeze_manifest(root: Path, allow_partial: bool) -> dict:
    p = require(release_dir(root, M4) / 'h1_2b_freeze_manifest_dec41c1.json', root, allow_partial)
    digest = verify_sidecar(p, allow_partial)
    j = load_json(p)
    # the committed schema (v2) lists the locked ensemble as c2_checkpoints[*].sha256 (+ n_c2_checkpoints)
    if 'checkpoint_sha256' in j:
        shas = list(j['checkpoint_sha256'].values() if isinstance(j['checkpoint_sha256'], dict)
                    else j['checkpoint_sha256'])
    else:
        shas = [c['sha256'] for c in j['c2_checkpoints']]
        need(j.get('n_c2_checkpoints') == len(shas), f'n_c2_checkpoints {j.get("n_c2_checkpoints")} != {len(shas)}')
    need(len(shas) == 12, f'{len(shas)} checkpoint sha256, expected 12')
    need(all(isinstance(h, str) and len(h) == 64 for h in shas), 'malformed checkpoint sha256')
    need(len(set(shas)) == 12, 'duplicate checkpoint sha256')
    return {'sha256': digest, 'n_checkpoints': len(shas)}


def check_summary_m4(root: Path, allow_partial: bool) -> dict:
    s = load_json(require(release_dir(root, M4) / 'summary_m4.json', root, allow_partial))
    need(CA.validate_summary_m4(s) is True, 'validate_summary_m4 returned non-True')
    h = s['h1_2b']
    need(h['status'] == 'UNRESOLVED', f'h1_2b.status {h["status"]}')
    need(h['eligible_frames'] == [], f'h1_2b.eligible_frames {h["eligible_frames"]}')
    need(s['gap_insertion']['ok'] is True, 'gap_insertion.ok is not True')
    need(s['claim_ceiling'] == CA.DEC39_CLAIM_CEILING, 'claim_ceiling differs from DEC-39 wording')
    return {'h1_2b_status': h['status'], 'n_frames': h.get('n_frames'),
            'false_bridge_rate': s['gap_insertion'].get('false_bridge_rate')}


def check_summary_m4d_bio(root: Path, allow_partial: bool) -> dict:
    s = load_json(require(release_dir(root, M4D) / 'summary_m4d_bio.json', root, allow_partial))
    need(sbfsem_3d.validate_zpitch_pair(s) >= 1, 'missing z-pitch pair')
    need(s['gpu_hours'] == 0.0, 'expected CPU-only analysis')
    need(s['n_reserved_frames_read'] == 0, 'reserved frames read')
    need(s['os80_iib_05_read'] is False, 'os80_iib_05 read')
    need(s['h1_2b_status_unchanged'] == 'UNRESOLVED', 'H1.2b status changed')
    need(s['claim_ceiling'] == CA.DEC39_CLAIM_CEILING, 'claim_ceiling differs from DEC-39 wording')
    need(s['exploratory_framing'] == 'post_hoc_exploratory_single_specimen_dev_only', 'exploratory framing changed')
    need(len(s['statistical_caveats']) >= 2, 'missing statistical caveats')
    medians = s['cross_modality']['tem_frame_medians_nm']
    need({'pooled', '3.38_nm_per_px', '5.51_nm_per_px'} <= set(medians), 'missing TEM frame medians')
    comparisons = s['tem']['goal3']['comparisons']['roughness_iqr_over_med']
    need(bool(comparisons), 'missing roughness comparisons')
    for pair, rough in comparisons.items():
        need(rough['dimensionless'] is True, f'{pair}: roughness must be dimensionless')
        need(rough['tost_applicable'] is False and rough['tost'] is None, f'{pair}: unexpected roughness TOST')
        need(rough['equivalent_at_alpha_0_05'] is None, f'{pair}: unexpected roughness equivalence')
    need(s.get('code_clean') is True, 'code_clean is not True')
    return {'gpu_hours': s['gpu_hours'], 'n_reserved_frames_read': s['n_reserved_frames_read'],
            'h1_2b_status_unchanged': s['h1_2b_status_unchanged']}


def check_dev_grazing(root: Path, allow_partial: bool) -> dict:
    j = load_json(require(release_dir(root, M4) / 'dev_grazing_diagnostic.json', root, allow_partial))
    pc = j['pooled_cv']
    fc = pc['m_grazing_failure_counts']
    exp = {'broad_ramp_only': 27300, 'coherency_only': 118, 'both': 2544, 'n_m_grazing': 29962}
    need({k: fc[k] for k in exp} == exp, f'pooled_cv failure counts {fc}')
    rb = j['raw_brush_comparator']['pooled']
    fr = rb['m_grazing_failure_counts']
    exp_r = {'broad_ramp_only': 8756, 'n_m_grazing': 9789}
    need({k: fr[k] for k in exp_r} == exp_r, f'raw_brush_comparator failure counts {fr}')
    t_cv = round(pc['unfiltered_dual_plus_grazing']['tau_densa']['median_nm'], 2)
    t_rb = round(rb['unfiltered_dual_plus_grazing']['tau_densa']['median_nm'], 2)
    need(t_cv == 61.17, f'pooled_cv tau_densa median {t_cv} != 61.17')
    need(t_rb == 48.71, f'raw_brush tau_densa median {t_rb} != 48.71')
    return {'pooled_cv_tau_densa_median_nm': t_cv, 'raw_brush_tau_densa_median_nm': t_rb}


def check_all_sidecars(root: Path, allow_partial: bool) -> dict:
    """Every ``*.sha256`` sidecar in the seven release folders is well formed and matches its JSON. Each sidecar is
    parsed strictly (``parse_sidecar``) BEFORE its target is looked up, so a malformed sidecar always fails, even under
    ``allow_partial`` and even when its target JSON is absent. A well-formed sidecar whose target JSON is missing
    fails (strict) or is listed under ``absent_targets`` (``allow_partial``); a digest mismatch always fails."""
    checked, absent_targets = [], []
    for name in RELEASE_DIRS:
        d = release_dir(root, name)
        if not d.is_dir():
            continue
        for sc in sorted(d.glob('*.sha256')):
            try:
                expected_digest, target_name = parse_sidecar(sc)
            except CheckError as e:
                raise CheckError(f'{name}/{e}') from None
            target = d / target_name
            if not target.is_file():
                need(allow_partial, f'{name}/{sc.name}: target {target_name} missing')
                absent_targets.append(f'{name}/{target_name}')
                continue
            need(sha256_file(target) == expected_digest, f'{name}/{target_name}: sha256 != {sc.name}')
            checked.append(f'{name}/{target.name}')
    if not checked:
        if allow_partial:
            raise Absent('no complete .sha256 sidecar pairs present')
        raise CheckError('no .sha256 sidecar pair verified in the release folders')
    return {'n_verified': len(checked), 'files': checked, 'absent_targets': absent_targets}


def check_all_json_parse(root: Path, allow_partial: bool) -> dict:
    """Every ``*.json`` in the seven release folders parses; strict mode needs at least ``MIN_RELEASE_JSON``."""
    n = 0
    for name in RELEASE_DIRS:
        d = release_dir(root, name)
        if d.is_dir():
            for p in sorted(d.glob('*.json')):
                load_json(p)
                n += 1
    if allow_partial:
        if not n:
            raise Absent('no release JSON')
    else:
        need(n >= MIN_RELEASE_JSON, f'{n} release JSON parsed, expected >= {MIN_RELEASE_JSON}')
    return {'n_json_parsed': n}


# ===================================================================================== DEC-41f / DEC-41f.1 checks ==
# The ten DEC-41f receipts are always required: a missing file or sidecar is a FAILURE even under ``--allow-partial``
# (never ``Absent``), so these checks can never be skipped. They read the committed receipts only (no torch / omniem).
DEC41F = '2026-12-17-1-11-dec41f-emdino-v2'
DEC41F_PAIRS = (('protocol_freeze.json', 'protocol_freeze.sha256'),
                ('f1_custody_parity.json', 'f1_custody_parity.sha256'),
                ('f1_parity_addendum_r2.json', 'f1_parity_addendum_r2.sha256'),
                ('summary_f1_f2_atlas.json', 'summary_f1_f2_atlas.sha256'),
                ('atlas_frames_emdino.csv', 'atlas_frames_emdino.sha256'),
                ('summary_f3_patterns.json', 'summary_f3_patterns.sha256'),
                ('summary_f3_patterns_r2.json', 'summary_f3_patterns_r2.sha256'),
                ('read_ledger.json', 'read_ledger.sha256'),
                ('read_ledger_r2.json', 'read_ledger_r2.sha256'),
                ('NOTES.md', 'NOTES.sha256'))
DEC41F_FREEZE_CARRIERS = ('f1_custody_parity.json', 'summary_f1_f2_atlas.json', 'summary_f3_patterns.json',
                          'summary_f3_patterns_r2.json')
DEC41F_PARITY_GATE = 1e-4
DET05 = 'Os80_IIb_05'


def _dec41f_file(root: Path, name: str) -> Path:
    p = release_dir(root, DEC41F) / name
    need(p.is_file(), f'{DEC41F}/{name}: required DEC-41f receipt missing (never skipped)')
    return p


def _dec41f_json(root: Path, name: str) -> dict:
    return load_json(_dec41f_file(root, name))


def _no_sealed_reads(rec: dict, label: str, *, det05: bool = True) -> None:
    need(rec.get('n_reserved_frames_read') == 0, f'{label}: n_reserved_frames_read {rec.get("n_reserved_frames_read")!r}')
    need(rec.get('n_fold_locked_read') == 0, f'{label}: n_fold_locked_read {rec.get("n_fold_locked_read")!r}')
    if det05:
        need(rec.get('os80_iib_05_read') is False, f'{label}: os80_iib_05_read {rec.get("os80_iib_05_read")!r}')


def check_dec41f_sidecars(root: Path, allow_partial: bool) -> dict:
    """All 10 DEC-41f ``<stem>.sha256`` sidecars are canonical single records and match their targets bit-exact."""
    digests = {}
    for target, sidecar in DEC41F_PAIRS:
        sc, tp = _dec41f_file(root, sidecar), _dec41f_file(root, target)
        expected, _ = parse_sidecar(sc, expected_name=target)
        got = sha256_file(tp)
        need(got == expected, f'{DEC41F}/{target}: sha256 {got[:12]} != {sidecar} {expected[:12]}')
        digests[target] = got
    return {'n_verified': len(digests), 'notes_md_sha256': digests['NOTES.md']}


def check_dec41f_freeze_parity(root: Path, allow_partial: bool) -> dict:
    """``protocol_freeze_sha256`` in every carrying receipt equals the freeze sidecar, and the R2 chain pins the R1
    receipts (``r1_receipts_preserved``, ``read_ledger_r*_sha256``, ``f1_parity_addendum_r2_sha256``) bit-exact."""
    freeze, _ = parse_sidecar(_dec41f_file(root, 'protocol_freeze.sha256'), expected_name='protocol_freeze.json')
    need(sha256_file(_dec41f_file(root, 'protocol_freeze.json')) == freeze, 'protocol_freeze.json != its sidecar')
    for name in DEC41F_FREEZE_CARRIERS:
        need(_dec41f_json(root, name).get('protocol_freeze_sha256') == freeze, f'{name}: protocol_freeze_sha256 drift')
    c = _dec41f_json(root, 'f1_custody_parity.json')['protocol_freeze']
    need(c['protocol_freeze_sha256'] == freeze and c['protocol_freeze_sha256_file_ok'] is True,
         'f1_custody_parity.protocol_freeze block does not match the freeze sidecar')
    r2 = _dec41f_json(root, 'summary_f3_patterns_r2.json')
    sha = {t: sha256_file(_dec41f_file(root, t)) for t, _ in DEC41F_PAIRS}
    pres = r2['r1_receipts_preserved']
    need(len(pres) == 6 and all(r['match'] is True and r['expected'] == sha[r['file']] for r in pres),
         f'r1_receipts_preserved does not pin the 6 R1 receipts: {[r["file"] for r in pres]}')
    for key, target in (('read_ledger_r1_sha256', 'read_ledger.json'), ('read_ledger_r2_sha256', 'read_ledger_r2.json'),
                        ('f1_parity_addendum_r2_sha256', 'f1_parity_addendum_r2.json'),
                        ('summary_f3_patterns_r1_sha256', 'summary_f3_patterns.json'),
                        ('summary_f1_f2_atlas_sha256', 'summary_f1_f2_atlas.json'),
                        ('f1_custody_parity_sha256', 'f1_custody_parity.json'),
                        ('atlas_frames_emdino_sha256', 'atlas_frames_emdino.csv')):
        need(r2[key] == sha[target], f'summary_f3_patterns_r2.{key} != sha256({target})')
    add = _dec41f_json(root, 'f1_parity_addendum_r2.json')
    need(add['f1_custody_parity_sha256'] == sha['f1_custody_parity.json'] and add['f1_custody_parity_unchanged'] is True,
         'f1_parity_addendum_r2 does not pin the unchanged f1_custody_parity.json')
    return {'protocol_freeze_sha256': freeze, 'n_carriers': len(DEC41F_FREEZE_CARRIERS), 'n_r1_pinned': len(pres)}


def check_dec41f_f1_custody_parity(root: Path, allow_partial: bool) -> dict:
    """F1: 15/15 staged adapters (12 TEM + 3 SBF-SEM) are 104-key LoRA + D0 with ``non_lora_pfm_keys == []`` and 0
    base-weight bytes; the < 1e-4 parity gate is recorded as failed in R1 and R2 with both modes above it; the R2
    addendum keeps architectural equivalence unverified and the 1/15 loader scope; 0 sealed reads."""
    c = _dec41f_json(root, 'f1_custody_parity.json')
    ac = c['adapter_custody']
    ads = ac['adapters']
    kinds = sorted(a['kind'] for a in ads)
    need(len(ads) == 15 and kinds == ['sbfsem'] * 3 + ['tem'] * 12, f'staged adapters {kinds}')
    for a in ads:
        need(a['n_keys'] == 104 and a['non_lora_pfm_keys'] == [] and a['ok'] is True,
             f'{a.get("staged_as")}: n_keys {a["n_keys"]}, non_lora_pfm_keys {a["non_lora_pfm_keys"]}')
    need(ac['n_staged_non_lora_pfm_clean'] == 15 and ac['base_weight_files_in_staging'] == [], 'staging not clean')
    need(ac['base_weight_bytes_redistributed'] == 0 and c['base_weight_bytes_redistributed'] == 0,
         'base_weight_bytes_redistributed != 0')
    _no_sealed_reads(c, 'f1_custody_parity', det05=False)
    _no_sealed_reads(c['f1_read_ledger'], 'f1_custody_parity.f1_read_ledger', det05=False)
    g = c['gpu_parity']
    need(g['gate'] == {'metric': 'max_abs_diff', 'pass': False, 'pass_if': '< 0.0001', 'status': 'FAIL_NUMERIC_ONLY'},
         f'R1 parity gate {g["gate"]}')
    diffs = {m: g['modes'][m]['max_abs_diff'] for m in ('bf16', 'fp32')}
    need(all(v > DEC41F_PARITY_GATE and g['modes'][m]['gate_pass'] is False for m, v in diffs.items()),
         f'R1 max_abs_diff {diffs} not above the 1e-4 gate')
    a = _dec41f_json(root, 'f1_parity_addendum_r2.json')
    need(a['decision_id'] == 'DEC-41f.1' and a['gate']['status'] == 'FAIL'
         and a['gate']['historical_r1_status'] == 'FAIL_NUMERIC_ONLY' and a['gate']['pass_if'] == '< 0.0001',
         f'R2 parity gate {a["gate"]}')
    for m, v in diffs.items():
        obs = a['observed'][m]['max_abs_diff']
        need(obs > DEC41F_PARITY_GATE and abs(obs - v) < 1e-6, f'R2 observed {m} max_abs_diff {obs} vs R1 {v}')
    need('unverified' in a['interpretation']['r2'], 'R2 interpretation no longer keeps architectural equivalence '
                                                    'unverified')
    sc = a['loader_execution_scope']
    lr = sc['loader_runs']
    need((lr['n_adapters'], lr['n_adapters_total'], lr['n_frames']) == (1, 15, 1)
         and (sc['n_tem_adapters'], sc['n_tem_adapters_never_run_through_loader']) == (12, 11)
         and (sc['n_sbfsem_adapters'], sc['n_sbfsem_adapters_run_through_loader']) == (3, 0),
         f'loader execution scope {sc}')
    return {'n_adapters': 15, 'n_tem': 12, 'n_sbfsem': 3, 'parity_status_r1': g['gate']['status'],
            'parity_status_r2': a['gate']['status'], 'max_abs_diff': diffs, 'loader_scope': '1/15'}


def check_dec41f_f2_atlas(root: Path, allow_partial: bool) -> dict:
    """F2: 41 dev images (34 TEM + 7 SBF-SEM), 0 sealed reads, Os80_IIb_05 unread, SBF-SEM q_full@0.015 locked primary
    beside q_full@0.010; the atlas CSV holds exactly the 41 ledger frames."""
    s = _dec41f_json(root, 'summary_f1_f2_atlas.json')
    need((s['n_images'], s['n_tem'], s['n_sbfsem']) == (41, 34, 7), f'F2 images {s["n_images"]}/{s["n_tem"]}/'
                                                                     f'{s["n_sbfsem"]}')
    _no_sealed_reads(s, 'summary_f1_f2_atlas')
    led = s['f2_read_ledger']
    _no_sealed_reads(led, 'summary_f1_f2_atlas.f2_read_ledger')
    need((led['n_images'], led['n_tem'], led['n_sbfsem']) == (41, 34, 7), 'f2_read_ledger image counts')
    lock = s['sbfsem_threshold_lock']
    need(lock['locked_primary'] == 'q_full@0.015' and lock['secondary'] == 'q_full@0.010', f'threshold lock {lock}')
    th = s['thresholds']['sbf_part_b_ens3']
    need(set(th) == {'q_full@0.015', 'q_full@0.010'}, f'sbf_part_b_ens3 thresholds {sorted(th)}')
    heads = s['f1_verified']['sbfsem_part_b_ens3_headlines']
    need({'q_full@0.015', 'q_full@0.010'} <= set(heads), 'q_full@0.015 / @0.010 headlines not side by side')
    with _dec41f_file(root, 'atlas_frames_emdino.csv').open(newline='', encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    ids = [r['frame_id'] for r in rows]
    need(len(rows) == 41 and len(set(ids)) == 41 and DET05 not in ids, f'atlas_frames_emdino.csv {len(rows)} rows')
    need(sorted(r['modality'] for r in rows) == ['sbfsem'] * 7 + ['tem'] * 34, 'atlas CSV modality split')
    sealed = set(_dec41f_json(root, 'protocol_freeze.json')['firewall']['reserved_frames'])
    sealed |= set(_dec41f_json(root, 'protocol_freeze.json')['firewall']['fold_locked_frames'])
    need(len(sealed) == 11 and not sealed & set(ids), 'atlas CSV touches a sealed frame')
    return {'n_images': 41, 'n_tem': 34, 'n_sbfsem': 7, 'locked_primary': lock['locked_primary'],
            'secondary': lock['secondary'], 'os80_iib_05_read': False}


def check_dec41f_f3_patterns(root: Path, allow_partial: bool) -> dict:
    """F3 R1 + R2: 0 sealed reads and Os80_IIb_05 unread in both summaries and ledgers, B = 500 feature-permuted null,
    strict F7 < 0.10 fails 6/6, the frozen cyclic axial test is INCONCLUSIVE (0/27) and the exploratory 5,040-ordering
    counts stay 6/3/18; zero heavy modules and 0 GPU-h."""
    fw = _dec41f_json(root, 'protocol_freeze.json')['firewall']
    sealed = set(fw['reserved_frames']) | set(fw['fold_locked_frames']) | {DET05}
    for name in ('summary_f3_patterns.json', 'summary_f3_patterns_r2.json', 'read_ledger.json', 'read_ledger_r2.json'):
        rec = _dec41f_json(root, name)
        _no_sealed_reads(rec, name)
        if name.startswith('read_ledger'):
            need(rec['n_frames_read'] == len(rec['frames_read']) == 41 and rec['refused_requests'] == [],
                 f'{name}: frames_read {rec["n_frames_read"]}')
            need(not sealed & set(rec['frames_read']), f'{name}: reads a sealed frame')
        else:
            need(rec['compute']['gpu_hours'] == 0.0 and rec['compute']['heavy_modules_imported'] == [],
                 f'{name}: compute {rec["compute"]}')
            _no_sealed_reads(rec['read_ledger_summary'], f'{name}.read_ledger_summary')
    r2 = _dec41f_json(root, 'summary_f3_patterns_r2.json')
    need(r2['decision_id'] == 'DEC-41f.1' and r2['parent_decision'] == 'DEC-41f', 'R2 decision ids')
    b3 = r2['B3_latent_modes']
    bs = {f'{k}.{v}': d['B'] for k, c in b3['comparisons'].items() for v, d in c.items()
          if isinstance(d, dict) and 'B' in d}
    need(len(bs) == 8 and set(bs.values()) == {500}, f'B3 null B {bs}')
    f7 = b3['F7_gate']
    r2max = f7['max_cv_r2_full_7d']
    need(f7['strict'] is True and f7['threshold'] == 0.1 and f7['verdict'] == 'FAIL', f'F7 gate {f7["verdict"]}')
    need(len(r2max) == 6 and all(v >= 0.1 for v in r2max.values()), f'F7 not 6/6 failing: {r2max}')
    ax = r2['B2_scale_resolution']['axial']
    need(ax['frozen_cyclic_verdict'].startswith('INCONCLUSIVE') and '0/27' in ax['frozen_cyclic_verdict'],
         f'frozen cyclic verdict {ax["frozen_cyclic_verdict"]!r}')
    need(ax['n_features_available'] == 27 and ax['n_slices'] == 7, 'axial feature / slice counts')
    counts = ax['exploratory_verdict_counts']
    need(counts == {'ci_excludes_zero': 6, 'suggestive_ci_includes_zero': 3, 'not_detected': 18},
         f'exploratory 5,040-ordering counts {counts}')
    need('exploratory' in ax['inference_hierarchy']['exploratory'], '5,040-ordering test not labelled exploratory')
    need(ax['z_pitch_nm'] == [50.0, 70.0] and ax['z_pitch_status'] == 'UNRESOLVED', 'dual Z-pitch not kept')
    return {'B': 500, 'f7_failing': f'{sum(v >= 0.1 for v in r2max.values())}/{len(r2max)}',
            'frozen_cyclic_verdict': ax['frozen_cyclic_verdict'], 'exploratory_counts': counts}


# ===================================================================================== DEC-41g / DEC-41g.1 checks ==
# The six DEC-41g receipts (freeze, historical R1 summary + ledger, additive R2 summary + ledger, NOTES.md) and their
# ``.sha256`` sidecars are always required: a missing file is a FAILURE even under ``--allow-partial`` (never
# ``Absent``). They read the committed JSON / Markdown only (no image, no logit, no torch / omniem / scipy call).
DEC41G = '2026-12-17-1-11-dec41g-discrepancy'
DEC41G_PAIRS = (('protocol_freeze_dec41g.json', 'protocol_freeze_dec41g.sha256'),
                ('summary_dec41g.json', 'summary_dec41g.sha256'),
                ('read_ledger_dec41g.json', 'read_ledger_dec41g.sha256'),
                ('summary_dec41g_r2.json', 'summary_dec41g_r2.sha256'),
                ('read_ledger_dec41g_r2.json', 'read_ledger_dec41g_r2.sha256'),
                ('NOTES.md', 'NOTES.sha256'))
DEC41G_FAMILIES = ('A', 'B')
DEC41G_N_PRIMARY = 6
DEC41G_WILCOXON = 'scipy.stats.wilcoxon exact two-sided'
DEC41G_TEM_COUNTS = {'Human_intersect_DualAI': 9490, 'DualAI_minus_Human': 1110, 'Human_minus_DualAI': 807,
                     'SingleAI_only_EMDINO': 263, 'SingleAI_only_DINOv2': 444}
DEC41G_SBF_COUNTS = {'Human_intersect_DualAI': 673, 'DualAI_minus_Human': 598, 'Human_minus_DualAI': 1515}
# any key naming a p-value, a Holm / Wilcoxon / sign-flip test result (SBF-SEM 0031 is descriptive only)
_P_KEY_RE = re.compile(r'(^|_)p(_|$)|p_?val|holm|wilcoxon|signflip|sign_flip', re.IGNORECASE)


def _dec41g_file(root: Path, name: str) -> Path:
    p = release_dir(root, DEC41G) / name
    need(p.is_file(), f'{DEC41G}/{name}: required DEC-41g receipt missing (never skipped)')
    return p


def _dec41g_json(root: Path, name: str) -> dict:
    return load_json(_dec41g_file(root, name))


def _p_value_keys(obj, path: str = '') -> list[str]:
    """Every key path inside ``obj`` (recursive over dicts and lists) whose key names a p-value or test result."""
    out: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            kp = f'{path}/{k}'
            if _P_KEY_RE.search(str(k)):
                out.append(kp)
            out += _p_value_keys(v, kp)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out += _p_value_keys(v, f'{path}/{i}')
    return out


def check_dec41g_sidecars(root: Path, allow_partial: bool) -> dict:
    """All 6 DEC-41g ``<stem>.sha256`` sidecars are canonical single records and match their targets bit-exact."""
    digests = {}
    for target, sidecar in DEC41G_PAIRS:
        sc, tp = _dec41g_file(root, sidecar), _dec41g_file(root, target)
        expected, _ = parse_sidecar(sc, expected_name=target)
        got = sha256_file(tp)
        need(got == expected, f'{DEC41G}/{target}: sha256 {got[:12]} != {sidecar} {expected[:12]}')
        digests[target] = got
    return {'n_verified': len(digests), 'protocol_freeze_dec41g_sha256': digests['protocol_freeze_dec41g.json'],
            'notes_md_sha256': digests['NOTES.md']}


def check_dec41g_freeze_r1_preservation(root: Path, allow_partial: bool) -> dict:
    """R1 and R2 receipts reference the freeze sidecar digest; the R2 chain pins the preserved R1 summary and ledger
    bit-exact; R2 reproduces every R1 primary delta set, primary p and Holm p (12 each, 0 diffs, compared here
    directly), the SBF-SEM block and both INCONCLUSIVE verdicts."""
    freeze, _ = parse_sidecar(_dec41g_file(root, 'protocol_freeze_dec41g.sha256'),
                              expected_name='protocol_freeze_dec41g.json')
    need(sha256_file(_dec41g_file(root, 'protocol_freeze_dec41g.json')) == freeze,
         'protocol_freeze_dec41g.json != its sidecar')
    r1, r2 = _dec41g_json(root, 'summary_dec41g.json'), _dec41g_json(root, 'summary_dec41g_r2.json')
    l1, l2 = _dec41g_json(root, 'read_ledger_dec41g.json'), _dec41g_json(root, 'read_ledger_dec41g_r2.json')
    for name, s in (('summary_dec41g.json', r1), ('summary_dec41g_r2.json', r2)):
        need(s.get('protocol_freeze_dec41g_sha256') == freeze and s['protocol_freeze']['sha256'] == freeze,
             f'{name}: protocol_freeze_dec41g_sha256 drift')
    for name, led in (('read_ledger_dec41g.json', l1), ('read_ledger_dec41g_r2.json', l2)):
        pf = led['protocol_freeze']
        need(pf['sha256'] == freeze and pf['sidecar_verified'] is True, f'{name}: protocol_freeze block drift')
    need(r2['round'] == 'R2' and l2['round'] == 'R2' and r2['decision_id'] == 'DEC-41g', 'R2 round / decision ids')
    sha_s1 = sha256_file(_dec41g_file(root, 'summary_dec41g.json'))
    sha_l1 = sha256_file(_dec41g_file(root, 'read_ledger_dec41g.json'))
    rep = r2['r1_reproduction']
    need(rep['r1_summary_sha256'] == sha_s1 and rep['r1_ledger_sha256'] == sha_l1,
         'summary_dec41g_r2.r1_reproduction does not pin the preserved R1 summary / ledger')
    chk = l2['r1_receipt_check']
    need(chk['all_match_sidecars'] is True and chk['r1_files_written'] == 0, f'R2 ledger r1_receipt_check {chk}')
    pinned = {Path(f['path']).name: f['sha256'] for f in chk['files'] if f['role'] == 'Round-1 receipt'}
    need(pinned == {'summary_dec41g.json': sha_s1, 'read_ledger_dec41g.json': sha_l1},
         f'R2 ledger pins {sorted(pinned)} instead of the preserved R1 receipts')
    n_sets = n_diff = 0
    for fam in DEC41G_FAMILIES:
        f1, f2 = r1['tem']['families'][fam]['primary_features'], r2['tem']['families'][fam]['primary_features']
        need(set(f1) == set(f2) and len(f2) == DEC41G_N_PRIMARY, f'family {fam}: primary features differ')
        for feat in sorted(f2):
            n_sets += 1
            n_diff += sum(f1[feat][k] != f2[feat][k] for k in ('deltas', 'primary_p', 'holm_p'))
        v = rep['families'][fam]
        need(v['r1_verdict'] == v['r2_verdict'] == 'INCONCLUSIVE' and v['verdict_identical'] is True,
             f'family {fam}: verdict R1 {v["r1_verdict"]} / R2 {v["r2_verdict"]}')
    need(n_sets == 12 and n_diff == 0, f'R1 vs R2: {n_diff} differing delta / p / Holm values over {n_sets} sets')
    need((rep['n_primary_delta_sets'], rep['n_primary_p_values'], rep['n_holm_p_values']) == (12, 12, 12)
         and (rep['n_primary_delta_sets_differing'], rep['n_primary_p_values_differing'],
              rep['n_holm_p_values_differing']) == (0, 0, 0) and rep['verdicts_identical'] is True,
         'r1_reproduction counters')
    need(r1['sbfsem_0031']['block'] == r2['sbfsem_0031']['block'] and rep['sbfsem_block_identical'] is True,
         'SBF-SEM 0031 block differs between R1 and R2')
    need(r1['tem']['site_counts_total'] == r2['tem']['site_counts_total'] and rep['site_counts_identical'] is True,
         'TEM site counts differ between R1 and R2')
    return {'protocol_freeze_dec41g_sha256': freeze, 'r1_summary_sha256': sha_s1, 'r1_ledger_sha256': sha_l1,
            'n_sets_compared': n_sets, 'n_diffs': n_diff, 'verdicts': 'INCONCLUSIVE/INCONCLUSIVE'}


def check_dec41g_custody(root: Path, allow_partial: bool) -> dict:
    """R1 and R2 ledgers and summaries: 0 reserved / fold-locked reads, Os80_IIb_05 unread, 0 SSD writes, 0 refusals,
    8 frames read outside the frozen firewall; R2 ledger 65 opened = 63 pinned + 2 self-checked, ssd_writes_scope."""
    fw = _dec41g_json(root, 'protocol_freeze_dec41g.json')['firewall']
    need(len(fw['reserved_frames']) == 8 and len(fw['fold_locked_frames']) == 3, 'freeze firewall lists')
    sealed = set(fw['reserved_frames']) | set(fw['fold_locked_frames']) | {fw['detection_stress_frame'], DET05}
    recs = {name: _dec41g_json(root, name) for name in ('read_ledger_dec41g.json', 'read_ledger_dec41g_r2.json')}
    for name in ('summary_dec41g.json', 'summary_dec41g_r2.json'):
        s = _dec41g_json(root, name)
        recs[f'{name}.custody'] = s['custody']
        c = s['compute']
        need(c['gpu_h'] == 0.0 and c['torch_imported'] is False and c['training_runs'] == 0
             and c['inference_runs'] == 0, f'{name}: compute {c}')
    for name, rec in recs.items():
        _no_sealed_reads(rec, name)
        need(rec.get('ssd_writes') == 0 and rec.get('n_refused') == 0,
             f'{name}: ssd_writes {rec.get("ssd_writes")!r}, n_refused {rec.get("n_refused")!r}')
        need(len(rec['frames_read']) == 8 and not sealed & set(rec['frames_read']), f'{name}: frames_read')
    l2 = recs['read_ledger_dec41g_r2.json']
    need((l2['n_files_opened'], l2['n_pinned_inputs_matched'], l2['n_unpinned_freeze_self_checked'])
         == (65, 63, 2) and len(l2['files']) == 65 and len(l2['unpinned_freeze_self_checked']) == 2,
         f'R2 ledger custody counts {l2["n_files_opened"]}/{l2["n_pinned_inputs_matched"]}/'
         f'{l2["n_unpinned_freeze_self_checked"]}')
    need((l2['n_pinned_repo_inputs_matched'], l2['n_pinned_ssd_inputs_matched']) == (36, 27), 'R2 pinned split')
    need(l2.get('n_symlink_refused') == 0, f'R2 ledger n_symlink_refused {l2.get("n_symlink_refused")!r}')
    scope = l2.get('ssd_writes_scope')
    need(isinstance(scope, str) and 'application-level' in scope, f'R2 ledger ssd_writes_scope {scope!r}')
    need(all(f['sha256_matches_freeze'] is True for f in l2['files']
             if f['path'] not in set(l2['unpinned_freeze_self_checked'])), 'an R2 pinned input does not match')
    return {'n_files_opened': 65, 'n_pinned_inputs_matched': 63, 'n_unpinned_freeze_self_checked': 2,
            'n_reserved_frames_read': 0, 'n_fold_locked_read': 0, 'os80_iib_05_read': False, 'ssd_writes': 0}


def check_dec41g_statistics(root: Path, allow_partial: bool) -> dict:
    """6 pre-registered primary features, exploratory_secondary quarantined outside Holm, Families A and B on
    n_frames_eligible = 4 (underpowered, 0/6 Holm, INCONCLUSIVE) in R1 and R2, 0 R2 Wilcoxon substitutions, the
    frozen TEM / SBF-SEM site counts, zero p-value keys anywhere in the descriptive SBF-SEM 0031 section, and
    NOTES.sha256 == sha256(NOTES.md)."""
    fz = _dec41g_json(root, 'protocol_freeze_dec41g.json')
    prim = fz['primary_features']
    expl = fz['exploratory_secondary_quarantined']['features']
    need(len(prim) == len(set(prim)) == DEC41G_N_PRIMARY and not set(prim) & set(expl), f'frozen features {prim}')
    need(fz['statistical_plan']['sbfsem_0031']['descriptive_only'] is True
         and fz['statistical_plan']['sbfsem_0031']['zero_p_values'] is True, 'freeze: SBF-SEM not descriptive only')
    r1, r2 = _dec41g_json(root, 'summary_dec41g.json'), _dec41g_json(root, 'summary_dec41g_r2.json')
    need(r2['design']['primary_features'] == prim and r2['design']['exploratory_secondary_quarantined'] == expl,
         'R2 design features differ from the freeze')
    for label, s in (('R1', r1), ('R2', r2)):
        for fam in DEC41G_FAMILIES:
            f = s['tem']['families'][fam]
            tag = f'{label} family {fam}'
            need(set(f['primary_features']) == set(prim), f'{tag}: primary features {sorted(f["primary_features"])}')
            need(f['n_frames_eligible'] == 4 and len(f['frames_eligible']) == 4 and f['underpowered_for_holm'] is True,
                 f'{tag}: n_frames_eligible {f["n_frames_eligible"]}, underpowered {f["underpowered_for_holm"]}')
            need(f['n_holm_rejections'] == 0 and f['n_signflip_holm_rejections'] == 0
                 and not any(v['holm_reject_at_0_05'] for v in f['primary_features'].values()),
                 f'{tag}: Holm rejections {f["n_holm_rejections"]}')
            ex = f['exploratory_secondary']
            need(ex['in_holm_family'] is False and ex['quarantined'] is True and set(ex['features']) == set(expl),
                 f'{tag}: exploratory_secondary not quarantined')
            need(not [k for k in _p_value_keys(ex['features']) if 'holm' in k.lower()],
                 f'{tag}: exploratory feature carries a Holm value')
    for fam in DEC41G_FAMILIES:
        methods = {v['primary_p_method'] for v in r2['tem']['families'][fam]['primary_features'].values()}
        subs = [k for k, v in r2['tem']['families'][fam]['primary_features'].items() if v.get('wilcoxon_substituted')]
        need(methods == {DEC41G_WILCOXON} and not subs, f'R2 family {fam}: methods {methods}, substituted {subs}')
    rep = r2['r1_reproduction']
    need(rep['n_r2_substitutions'] == 0 and rep['r2_substituted_features'] == [], 'R2 Wilcoxon substitutions')
    tot = r2['tem']['site_counts_total']
    tem = {k: tot[k]['n_measurable'] for k in DEC41G_TEM_COUNTS}
    need(tem == DEC41G_TEM_COUNTS, f'TEM measurable site counts {tem}')
    sb = r2['sbfsem_0031']
    need(sb['descriptive_only'] is True and sb['px_nm'] == 7.0 and sb['z_pitch_nm'] == 'UNRESOLVED {50, 70}',
         'SBF-SEM 0031 block not descriptive / dual Z-pitch')
    sbf = {k: sb['block']['strata'][k]['n_measurable'] for k in DEC41G_SBF_COUNTS}
    need(sbf == DEC41G_SBF_COUNTS, f'SBF-SEM 0031 measurable site counts {sbf}')
    for label, s in (('R1', r1), ('R2', r2)):
        pk = _p_value_keys(s['sbfsem_0031'])
        need(not pk, f'{label} sbfsem_0031 carries p-value keys {pk[:5]}')
    notes, _ = parse_sidecar(_dec41g_file(root, 'NOTES.sha256'), expected_name='NOTES.md')
    need(sha256_file(_dec41g_file(root, 'NOTES.md')) == notes, 'NOTES.md != NOTES.sha256')
    return {'n_primary': DEC41G_N_PRIMARY, 'n_exploratory_quarantined': len(expl), 'n_frames_eligible': {'A': 4, 'B': 4},
            'holm_rejections': '0/6 + 0/6', 'verdict': 'INCONCLUSIVE', 'n_r2_substitutions': 0,
            'tem_measurable': tem, 'sbfsem_measurable': sbf, 'sbfsem_p_value_keys': 0}


# ============================================================ DEC-41h Member #1 closeout receipt mirror checks ==
M1_CLOSEOUT = '2026-12-17-1-11-m1-closeout-receipts'
M1_CLOSEOUT_FILES = (
    'cavity_bracketed_proto/cavity_bracketed_summary.json',
    'cavity_bracketed_proto/firewall_audit.json',
    'dual_model_robustness/dual_model_cluster_summary.json',
    'dual_model_robustness/firewall_audit.json',
    'dual_model_robustness/pairing_radius_sensitivity.csv',
    'gap_pattern_discovery/firewall_audit.json',
    'gap_pattern_discovery/sbfsem_3d_pattern_stats.json',
    'gap_pattern_discovery/tem28_pattern_stats.json',
    'kidney_transfer/README.md',
    'kidney_transfer/kidney_transfer_metrics.csv',
)


def _m1_file(root: Path, subdir: str, rel: str, label: str) -> Path:
    p = release_dir(root, subdir) / rel
    need(p.is_file(), f'{subdir}/{rel}: required {label} receipt missing (never skipped)')
    return p


def _verify_m1_sha256sums(root: Path, subdir: str, expected_files: tuple[str, ...], label: str) -> dict[str, str]:
    sums_path = _m1_file(root, subdir, 'SHA256SUMS.txt', label)
    notes_path = _m1_file(root, subdir, 'NOTES.md', label)
    need(bool(notes_path.read_text(encoding='utf-8').strip()), f'{subdir}/NOTES.md is empty')
    raw_sums = sums_path.read_text(encoding='utf-8')
    need(raw_sums.endswith('\n'), f'{subdir}/SHA256SUMS.txt missing trailing newline')
    digests: dict[str, str] = {}
    for line in raw_sums[:-1].split('\n'):
        need(bool(line) and line == line.strip(), f'{subdir}/SHA256SUMS.txt malformed whitespace line: {line!r}')
        parts = line.split()
        need(len(parts) == 2 and bool(_SHA256_HEX_RE.fullmatch(parts[0])) and parts[1] not in digests,
             f'{subdir}/SHA256SUMS.txt bad line: {line!r}')
        digests[parts[1]] = parts[0].lower()
    need(tuple(sorted(digests)) == expected_files,
         f'{subdir}/SHA256SUMS.txt files {sorted(digests)} != {list(expected_files)}')
    for rel, want in digests.items():
        got = sha256_file(_m1_file(root, subdir, rel, label))
        need(got == want, f'{subdir}/{rel}: sha256 {got[:12]} != {want[:12]}')
    return digests


def _m1c_file(root: Path, rel: str) -> Path:
    return _m1_file(root, M1_CLOSEOUT, rel, 'Member #1 closeout')


def check_m1_closeout_sha256_and_firewall(root: Path, allow_partial: bool) -> dict:
    """All 10 mirrored Member #1 receipts match ``SHA256SUMS.txt`` bit-exact, ``NOTES.md`` exists, and all audited
    firewall records report 0 reserved / fold-locked / Os80_IIb_05 reads and ``torch_imported is False``."""
    digests = _verify_m1_sha256sums(root, M1_CLOSEOUT, M1_CLOSEOUT_FILES, 'Member #1 closeout')
    audits = {}
    for fw_rel in ('dual_model_robustness/firewall_audit.json',
                   'cavity_bracketed_proto/firewall_audit.json',
                   'gap_pattern_discovery/firewall_audit.json'):
        doc = load_json(_m1c_file(root, fw_rel))
        need(doc.get('n_reserved_frames_read') == 0 and doc.get('n_fold_locked_read') == 0
             and doc.get('n_os80_iib_05_read') == 0 and doc.get('torch_imported') is False,
             f'{M1_CLOSEOUT}/{fw_rel}: firewall/torch violation {doc}')
        audits[fw_rel] = doc.get('n_legal_frames_read', doc.get('n_tem_frames_read', doc.get('n_tem_highmag_frames_read')))
    dm_fw = load_json(_m1c_file(root, 'dual_model_robustness/dual_model_cluster_summary.json')).get('firewall', {})
    need(dm_fw.get('n_legal_tem_frames') == 34 and dm_fw.get('n_high_mag_frames') == 28
         and dm_fw.get('n_high_mag_clusters') == 24 and dm_fw.get('n_reserved_frames_read') == 0
         and dm_fw.get('n_fold_locked_read') == 0 and dm_fw.get('n_os80_iib_05_read') == 0,
         f'{M1_CLOSEOUT}/dual_model_robustness/dual_model_cluster_summary.json: firewall violation {dm_fw}')
    audits['dual_model_robustness/dual_model_cluster_summary.json'] = dm_fw['n_legal_tem_frames']
    return {'n_verified': len(digests), 'audits': audits, 'n_reserved_frames_read': 0, 'torch_imported': False}


def check_m1_closeout_key_metrics(root: Path, allow_partial: bool) -> dict:
    """Verify key parsed invariants across the mirrored cluster CCC, pairing-radius, cavity, TEM/SBF-SEM gap, and kidney files."""
    dm = load_json(_m1c_file(root, 'dual_model_robustness/dual_model_cluster_summary.json'))
    hm = dm['high_mag_28frames_24clusters']
    tau = hm['tau_densa_unfiltered_median_nm']
    frag = hm['fragmentation_per_10um']
    need(tau['n_clusters'] == 24 and tau['n_frames'] == 28 and frag['n_clusters'] == 24 and frag['n_frames'] == 28,
         f'dual_model_cluster_summary counts tau=({tau["n_clusters"]},{tau["n_frames"]}) frag=({frag["n_clusters"]},{frag["n_frames"]})')
    tau_ccc = float(tau['cluster_diff_m1_minus_m2']['lins_ccc'])
    frag_ccc = float(frag['cluster_diff_m1_minus_m2']['lins_ccc'])
    need(0.779 <= tau_ccc <= 0.783 and 0.178 <= frag_ccc <= 0.182,
         f'24-cluster Lin CCC out of range: tau={tau_ccc:.4f}, frag={frag_ccc:.4f}')

    with _m1c_file(root, 'dual_model_robustness/pairing_radius_sensitivity.csv').open(encoding='utf-8', newline='') as f:
        pr_rows = [r for r in csv.DictReader(f) if r.get('scope') == 'pooled_28_frames']
    r1500 = [r for r in pr_rows if float(r['sep_max_nm']) == 1500.0]
    need(len(r1500) == 1, f'pairing_radius_sensitivity missing pooled_28_frames 1500 nm row')
    flip_1500 = float(r1500[0]['base_fused_flip_to_split_pct'])
    need(19.5 <= flip_1500 <= 20.5, f'1500 nm flip_to_split {flip_1500}%')

    tem = load_json(_m1c_file(root, 'gap_pattern_discovery/tem28_pattern_stats.json'))
    rr600 = float(tem['pattern4_compartment_density']['sep_600nm']['split_paired_vs_single_band_rate_ratio'])
    rr1500 = float(tem['pattern4_compartment_density']['sep_1500nm']['split_paired_vs_single_band_rate_ratio'])
    need(0.53 <= rr600 <= 0.56 and 1.70 <= rr1500 <= 1.76, f'rate ratio 600={rr600}, 1500={rr1500}')
    need(tem['corpus']['n_paired_gaps'] == 147, f'n_paired_gaps {tem["corpus"]["n_paired_gaps"]}')
    p1 = tem['pattern1_size_distribution']
    sharp_med = float(p1['by_subtype']['sharp_clean_opening']['median_nm'])
    graz_med = float(p1['by_subtype']['grazing_attenuated_fade']['median_nm'])
    tem_p = float(p1['sharp_vs_grazing_mwu_p'])
    need(477.0 <= sharp_med <= 478.2 and 144.2 <= graz_med <= 145.2 and tem_p < 1e-6,
         f'TEM gaps {sharp_med}/{graz_med} p={tem_p}')

    cav = load_json(_m1c_file(root, 'cavity_bracketed_proto/cavity_bracketed_summary.json'))['nominal']
    need(float(cav['direct_swap_rate_all_bm']) == 0.0 and float(cav['direct_swap_rate_both_resolved']) == 0.0
         and 0.105 <= float(cav['coverage_resolved']) <= 0.115, f'cavity nominal {cav}')

    sbf = load_json(_m1c_file(root, 'gap_pattern_discovery/sbfsem_3d_pattern_stats.json'))
    sam_t = sbf['sam2_tracks']['n_transient_1slice'] / sbf['sam2_tracks']['n_tracks']
    em_t = sbf['independent_emdino_tracks']['n_transient_1slice'] / sbf['independent_emdino_tracks']['n_tracks']
    need(0.70 <= sam_t <= 0.71 and 0.80 <= em_t <= 0.815, f'SBF transients sam2={sam_t:.4f}, emdino={em_t:.4f}')
    sbf_l = sbf['independent_emdino_ge3_vs_transient_1slice']['L_gap_nm']
    ge3_med, tr_med, sbf_p = float(sbf_l['ge3_median']), float(sbf_l['transient1_median']), float(sbf_l['mwu_p'])
    need(359.0 <= ge3_med <= 361.0 and 146.0 <= tr_med <= 147.0 and 0.006 <= sbf_p <= 0.007,
         f'SBF >=3 vs 1-slice {ge3_med}/{tr_med} p={sbf_p}')

    with _m1c_file(root, 'kidney_transfer/kidney_transfer_metrics.csv').open(encoding='utf-8', newline='') as f:
        k_rows = list(csv.DictReader(f))
    need(len(k_rows) == 38, f'kidney rows {len(k_rows)}')
    cross_org = [float(r['dice']) for r in k_rows
                 if r['method'].startswith('forknetv5_') or r['method'] == 'gbmseg_kidney1shot_full560']
    need(bool(cross_org) and max(cross_org) <= 0.11, f'kidney cross-organ max Dice {max(cross_org):.4f}')
    return {'dual_model_24cluster_ccc': {'tau_densa': round(tau_ccc, 4), 'fragmentation': round(frag_ccc, 4)},
            'flip_1500_pct': round(flip_1500, 2), 'rate_ratio_600_1500': [round(rr600, 3), round(rr1500, 3)],
            'cavity_resolved': float(cav['coverage_resolved']), 'tem_sharp_vs_grazing_p': tem_p,
            'sbf_transients': [round(sam_t, 4), round(em_t, 4)], 'sbf_ge3_vs_1_p': sbf_p,
            'kidney_cross_organ_max_dice': round(max(cross_org), 4)}


# ============================================================ DEC-41i Member #1 density-physics & SAM2 cycle checks ==
M1_DENSITY_PHYSICS = '2026-12-18-1-11-m1-density-physics-receipts'
M1_DENSITY_PHYSICS_FILES = (
    'bm_followup/emdino_lora_a1_cnull_summary.csv',
    'bm_followup/gaussian_phantom.csv',
    'bm_followup/sam2_cycle_brush_reference.csv',
    'bm_followup/sam2_cycle_metrics.csv',
    'density_geometry/density_agreement.csv',
    'density_geometry/density_sbf_planes.csv',
    'density_geometry/density_shared_agreement.csv',
    'density_geometry/density_tem_by_pitch.csv',
    'density_geometry/density_tem_clusters.csv',
    'density_geometry/dinov2_geometry_all_layers.csv',
    'density_geometry/emdino_geometry_all_layers.csv',
    'density_geometry/firewall_audit.json',
)
_M1DP_BLOCKED_IDS = frozenset({'03', '04', '05', '09', '19', '20', '25', '27', '30', '34', '36', '37'})
_M1DP_BLOCKED_FRAMES = frozenset(f'Os80_IIb_{i}' for i in _M1DP_BLOCKED_IDS)


def _m1dp_file(root: Path, rel: str) -> Path:
    return _m1_file(root, M1_DENSITY_PHYSICS, rel, 'Member #1 density-physics')


def check_m1_density_physics_sha256_and_firewall(root: Path, allow_partial: bool) -> dict:
    """All 12 mirrored density-physics / SAM2 cycle receipts match ``SHA256SUMS.txt`` bit-exact, ``NOTES.md`` exists,
    and ``density_geometry/firewall_audit.json`` confirms 0 reserved / fold-locked / Os80_IIb_05 reads."""
    digests = _verify_m1_sha256sums(root, M1_DENSITY_PHYSICS, M1_DENSITY_PHYSICS_FILES, 'Member #1 density-physics')
    fw = load_json(_m1dp_file(root, 'density_geometry/firewall_audit.json'))
    need(fw.get('n_reserved_frames_read') == 0 and fw.get('n_fold_locked_read') == 0,
         f'{M1_DENSITY_PHYSICS}/density_geometry/firewall_audit.json: firewall violation {fw}')
    need(fw.get('tem_clusters') == 24 and fw.get('sbf_layers') == [25, 26, 27, 28, 29, 30, 31],
         f'{M1_DENSITY_PHYSICS}/density_geometry/firewall_audit.json: unexpected cluster/sbf scope')
    need(set(fw.get('blocked_ids', [])) == _M1DP_BLOCKED_IDS,
         f'{M1_DENSITY_PHYSICS}/density_geometry/firewall_audit.json: blocked_ids mismatch')
    tem_frames = fw.get('tem_frames', [])
    need(len(tem_frames) == 28 and len(set(tem_frames)) == 28 and not (set(tem_frames) & _M1DP_BLOCKED_FRAMES),
         f'{M1_DENSITY_PHYSICS}/density_geometry/firewall_audit.json: invalid or blocked tem_frames')
    return {'n_verified': len(digests), 'n_tem_frames': len(tem_frames), 'tem_clusters': fw['tem_clusters'],
            'n_sbf_layers': len(fw['sbf_layers']), 'n_reserved_frames_read': 0, 'n_fold_locked_read': 0}


def check_m1_density_physics_key_metrics(root: Path, allow_partial: bool) -> dict:
    """Verify key parsed invariants across density decoupling, Gaussian phantom, degradation, and SAM 2.1 cycle CSVs."""
    with _m1dp_file(root, 'density_geometry/density_agreement.csv').open(encoding='utf-8', newline='') as f:
        da_rows = list(csv.DictReader(f))
    need(len(da_rows) == 28, f'density_agreement rows {len(da_rows)}')
    da = {(r['modality'], r['scale_nm'], r['metric']): r for r in da_rows}
    mw = da[('TEM', '80', 'mask_width_nm')]
    fwhm = da[('TEM', '80', 'band_fwhm_nm')]
    integ = da[('TEM', '80', 'integral_nm')]
    need(int(mw['n_pairs']) == 24 and 83.5 <= float(mw['emdino']) <= 83.8 and 51.8 <= float(mw['dinov2']) <= 52.2
         and 0.020 <= float(mw['ccc']) <= 0.026, f'TEM mask_width_nm {mw}')
    need(int(fwhm['n_pairs']) == 24 and 29.4 <= float(fwhm['emdino']) <= 29.7 and 28.7 <= float(fwhm['dinov2']) <= 29.1
         and 0.875 <= float(fwhm['ccc']) <= 0.885, f'TEM band_fwhm_nm {fwhm}')
    need(int(integ['n_pairs']) == 24 and 20.3 <= float(integ['emdino']) <= 20.6 and 21.0 <= float(integ['dinov2']) <= 21.4
         and 0.780 <= float(integ['ccc']) <= 0.788, f'TEM integral_nm {integ}')
    het_ccc = float(da[('TEM', '80', 'heterogeneity')]['ccc'])
    tort_ccc = float(da[('TEM', '80', 'tortuosity')]['ccc'])
    tilt50_ccc = float(da[('SBF-SEM', '50', 'tilt_deg')]['ccc'])
    tilt70_ccc = float(da[('SBF-SEM', '70', 'tilt_deg')]['ccc'])
    need(0.320 <= het_ccc <= 0.327 and 0.534 <= tort_ccc <= 0.541
         and 0.065 <= tilt50_ccc <= 0.072 and 0.094 <= tilt70_ccc <= 0.102,
         f'non-confirmatory bounds het={het_ccc}, tort={tort_ccc}, tilt={tilt50_ccc}/{tilt70_ccc}')

    with _m1dp_file(root, 'bm_followup/gaussian_phantom.csv').open(encoding='utf-8', newline='') as f:
        gp_rows = list(csv.DictReader(f))
    need(len(gp_rows) == 21, f'gaussian_phantom rows {len(gp_rows)}')
    gp_max_err = max(abs(float(r['error'])) for r in gp_rows)
    need(0.480 <= gp_max_err <= 0.482, f'gaussian_phantom max error {gp_max_err}')

    with _m1dp_file(root, 'bm_followup/emdino_lora_a1_cnull_summary.csv').open(encoding='utf-8', newline='') as f:
        deg_rows = list(csv.DictReader(f))
    need(len(deg_rows) == 9, f'degradation rows {len(deg_rows)}')
    need(all(int(r['n_dual']) == 0 for r in deg_rows), 'expected n_dual == 0 across all 9 degradation rows')
    ds_551 = [float(r['rematched_medae_nm']) for r in deg_rows
              if float(r['pitch_nm']) == 5.51 and float(r['blur_fwhm_nm']) == 0 and float(r['noise']) == 0]
    ds_700 = [float(r['rematched_medae_nm']) for r in deg_rows
              if float(r['pitch_nm']) == 7.0 and float(r['blur_fwhm_nm']) == 0 and float(r['noise']) == 0]
    blur_only = [float(r['rematched_medae_nm']) for r in deg_rows
                 if float(r['blur_fwhm_nm']) in (20.0, 40.0) and float(r['noise']) == 0]
    need(len(ds_551) == 1 and 1.96 <= ds_551[0] <= 2.00 and len(ds_700) == 1 and 2.55 <= ds_700[0] <= 2.60,
         f'downsample medae shift {ds_551}/{ds_700}')
    need(len(blur_only) == 4 and 12.05 <= min(blur_only) <= 12.10 and 27.84 <= max(blur_only) <= 27.89,
         f'defocus blur medae range {blur_only}')

    with _m1dp_file(root, 'bm_followup/sam2_cycle_metrics.csv').open(encoding='utf-8', newline='') as f:
        sam_rows = list(csv.DictReader(f))
    need(len(sam_rows) == 45, f'sam2_cycle_metrics rows {len(sam_rows)}')
    sam = {(r['arm'], r['region'], r['z'], r['ref']): r for r in sam_rows}
    mf = sam[('model', 'full', '31', 'outbound')]
    bf = sam[('brush', 'full', '31', 'outbound')]
    ma = sam[('model', 'arc', '31', 'outbound')]
    mt = sam[('model', 'turn', '31', 'outbound')]
    need(0.665 <= float(mf['f1_50nm']) <= 0.670 and 0.434 <= float(mf['iou']) <= 0.440, f'SAM2 model full {mf}')
    need(0.508 <= float(bf['f1_50nm']) <= 0.514 and 0.231 <= float(bf['iou']) <= 0.237, f'SAM2 brush full {bf}')
    need(0.904 <= float(ma['f1_50nm']) <= 0.909 and int(sam[('model', 'arc', '31', 'brush')]['reference_px']) == 0,
         f'SAM2 model arc {ma}')
    need(0.170 <= float(mt['f1_50nm']) <= 0.176, f'SAM2 model turn {mt}')
    with _m1dp_file(root, 'bm_followup/sam2_cycle_brush_reference.csv').open(encoding='utf-8', newline='') as f:
        bref_rows = list(csv.DictReader(f))
    need(len(bref_rows) == 2 and {r['stage'] for r in bref_rows} == {'initial', 'return'},
         f'sam2_cycle_brush_reference rows {bref_rows}')

    return {'tem80_ccc': {'mask_width_nm': round(float(mw['ccc']), 4),
                          'band_fwhm_nm': round(float(fwhm['ccc']), 4),
                          'integral_nm': round(float(integ['ccc']), 4)},
            'gaussian_phantom_max_err_nm': round(gp_max_err, 4),
            'downsample_medae_nm': [round(ds_551[0], 2), round(ds_700[0], 2)],
            'defocus_medae_range_nm': [round(min(blur_only), 2), round(max(blur_only), 2)],
            'degradation_n_dual_all_9': 0,
            'sam2_cycle_z31': {'model_full': [round(float(mf['f1_50nm']), 3), round(float(mf['iou']), 3)],
                               'brush_full': [round(float(bf['f1_50nm']), 3), round(float(bf['iou']), 3)],
                               'model_arc_f1': round(float(ma['f1_50nm']), 3),
                               'model_turn_f1': round(float(mt['f1_50nm']), 3)}}


CHECKS = [
    ('synthetic/m0_phantoms', check_m0_phantoms),
    ('synthetic/targets', check_targets),
    ('synthetic/features_l1', check_features_l1),
    ('synthetic/sbfsem_3d', check_sbfsem_3d),
    ('synthetic/correspondence_audit', check_correspondence_audit),
    ('artifact/m0_frozen_thresholds', check_m0_frozen_thresholds),
    ('artifact/split_1_11_v1', check_split),
    ('artifact/bg_confirmation_manifest', check_bg_manifest),
    ('artifact/summary_m3', check_summary_m3),
    ('artifact/h1_2b_freeze_manifest_dec41c1', check_freeze_manifest),
    ('artifact/summary_m4', check_summary_m4),
    ('artifact/dev_grazing_diagnostic', check_dev_grazing),
    ('artifact/pilot_replay_parity', check_pilot_replay_parity),
    ('artifact/summary_m1', check_summary_m1),
    ('artifact/summary_m2', check_summary_m2),
    ('artifact/summary_m2b', check_summary_m2b),
    ('artifact/all_sha256_sidecars', check_all_sidecars),
    ('artifact/all_json_parse', check_all_json_parse),
    ('artifact/summary_m4d_bio', check_summary_m4d_bio),
    ('artifact/dec41f_sidecars', check_dec41f_sidecars),
    ('artifact/dec41f_freeze_parity', check_dec41f_freeze_parity),
    ('artifact/dec41f_f1_custody_parity', check_dec41f_f1_custody_parity),
    ('artifact/dec41f_f2_atlas', check_dec41f_f2_atlas),
    ('artifact/dec41f_f3_patterns', check_dec41f_f3_patterns),
    ('artifact/dec41g_sidecars', check_dec41g_sidecars),
    ('artifact/dec41g_freeze_r1_preservation', check_dec41g_freeze_r1_preservation),
    ('artifact/dec41g_custody', check_dec41g_custody),
    ('artifact/dec41g_statistics', check_dec41g_statistics),
    ('artifact/m1_closeout_sha256_and_firewall', check_m1_closeout_sha256_and_firewall),
    ('artifact/m1_closeout_key_metrics', check_m1_closeout_key_metrics),
    ('artifact/m1_density_physics_sha256_and_firewall', check_m1_density_physics_sha256_and_firewall),
    ('artifact/m1_density_physics_key_metrics', check_m1_density_physics_key_metrics),
]


def run(root: Path = REPO, *, allow_partial: bool = False) -> dict:
    """Run every check. ``all_ok`` needs 0 failures and, unless ``allow_partial``, 0 skips."""
    root = Path(root)
    t0 = time.perf_counter()
    rows = []
    for name, fn in CHECKS:
        t1 = time.perf_counter()
        row: dict = {'check': name}
        try:
            row['detail'] = fn(root, allow_partial) if name.startswith('artifact/') else fn()
            row['ok'] = True
        except Absent as e:
            row['ok'] = True
            row['skipped'] = 'absent'
            row['detail'] = {'missing': str(e)}
        except Exception as e:                             # noqa: BLE001 - every failure is reported, never hidden
            row['ok'] = False
            row['error'] = f'{type(e).__name__}: {e}'
        row['seconds'] = round(time.perf_counter() - t1, 3)
        rows.append(row)
    n_fail = sum(not r['ok'] for r in rows)
    n_skip = sum('skipped' in r for r in rows)
    all_ok = (n_fail == 0) and (allow_partial or n_skip == 0)
    return {'replay': 'bm_1_11_replay', 'device': 'cpu', 'gpu_hours': 0.0,
            'mode': 'allow_partial' if allow_partial else 'strict',
            'n_checks': len(rows), 'n_passed': len(rows) - n_fail - n_skip, 'n_skipped': n_skip,
            'n_failed': n_fail, 'all_ok': all_ok, 'seconds_total': round(time.perf_counter() - t0, 3),
            'checks': rows}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='Offline CPU replay of the Challenge 1.11 helpers and release JSON '
                                             '(fail-closed: every release artifact must be present).')
    ap.add_argument('--json', action='store_true', help='print the full report as JSON')
    ap.add_argument('--allow-partial', action='store_true',
                    help='report absent release artifacts / sidecars as SKIP instead of FAIL (partial trees only)')
    ap.add_argument('--root', type=Path, default=REPO, metavar='PATH',
                    help='tree whose bench/results is checked (default: this repository)')
    args = ap.parse_args(argv)
    rep = run(args.root, allow_partial=args.allow_partial)
    if args.json:
        print(json.dumps(rep, indent=2, sort_keys=False, default=str))
    else:
        for r in rep['checks']:
            tag = 'SKIP' if 'skipped' in r else 'PASS' if r['ok'] else 'FAIL'
            extra = f" ({r['detail']['missing']})" if 'skipped' in r else f" -- {r['error']}" if not r['ok'] else ''
            print(f"{tag}  {r['check']:<44s} {r['seconds']:6.3f} s{extra}")
        print(f"{'OK' if rep['all_ok'] else 'FAILED'}: {rep['n_passed']} passed, {rep['n_skipped']} skipped, "
              f"{rep['n_failed']} failed in {rep['seconds_total']:.2f} s (CPU, 0 GPU-h)")
    return 0 if rep['all_ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
