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
