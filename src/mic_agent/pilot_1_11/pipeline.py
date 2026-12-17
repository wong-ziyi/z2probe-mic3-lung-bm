"""End-to-end 1.11 probe: frozen scoring manifest, binding evaluation, gates, B-5 baselines, Q9 panel and blind packet."""
from __future__ import annotations

import hashlib
import json
import os
import resource
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from . import baselines as B
from . import blind_packet as BP
from . import calibration as C
from . import q9_diagnostics as Q
from . import strokes as ST
from .dual_rail_dp import DUAL_RAIL, NO_RAIL, ONE_RAIL, STATE_NAMES, RailConfig, auc, frame_noise, snap_chain, window_starts
from .sbfsem_band import SBF_CONFIG, check_sbf_config, load_shifts, z_persistence

REPO = Path(__file__).resolve().parents[3]
PROTOCOL = 'knowledge/selection/pilot_protocol_1_19_1_11_v1.md'
PROTOCOL_SHA256 = '75117f61184dff7c94ae4f0056601712b8de1fc00ace0b856fc94f716450656f'
TRACKED = 'bench/results/2026-12-15-pilot-1-11-dev'
OUT = 'runs/pilot_1_19_1_11/track_b_1_11'
DATA = 'data/challenges_2026/1.11'
TEM_CONFIG = RailConfig()
FOREST = B.ForestConfig()
P: dict[str, Any] = {
    'window_sites': 20, 'null_shifts_nm': [-750, -600, -450, 450, 600, 750], 'null_clear_of_paint_nm': 210.0,
    'brush_widths_nm': [44, 65, 90, 120, 144], 'brush_jitter_fraction': 0.10, 'brush_jitter_corr_nm': 150.0,
    'brush_match_nm': 50.0, 'seed': 111,
    'gate_frame_auc': 0.75, 'gate_frames_needed': 6, 'gate_pooled_auc': 0.75, 'gate_sbf_auc': 0.65,
    'gate_brush_nm': 5.0, 'gate_dual_fraction': 0.50,
    'floor_pos_windows_per_frame': 10, 'floor_null_windows_per_frame': 30, 'floor_pos_windows_sbf': 30,
    'floor_null_windows_sbf': 60, 'floor_common_sites_brush': 30, 'floor_common_sites_baseline': 30,
    'crop_positive_stride_sites': 20, 'crop_positive_min_sites': 50, 'control_grid_px': 40, 'control_stride_px': 128,
    'control_min_points': 3, 'control_clear_of_paint_nm': 300.0, 'auto_window_evidence': 3.8,
}


# ------------------------------------------------------------------------------------------------------ data access --
class RealData:
    name = 'Os80_IIb'

    def __init__(self, root: Path) -> None:
        self.root = root
        self.rows = C.load_manifest(root)

    def px(self, fid: str) -> float:
        return float(self.rows[fid]['pixel_size_nm'])

    def gray(self, fid: str) -> np.ndarray:
        return C.load_gray(self.root, fid)

    def painted(self, fid: str) -> np.ndarray:
        return C.load_stroke_mask(self.root, fid)

    def shifts(self) -> dict[str, tuple[float, float]]:
        return load_shifts(self.root)

    def calibration(self) -> dict[str, Any]:
        return C.verify_calibration(self.root)


class SyntheticData:
    """Phantom stand-ins under the same frame names: dry runs and tests exercise every step without a labelled frame."""
    name = 'synthetic'

    def __init__(self, size: int = 900, seed: int = 5) -> None:
        self.size, self.seed, self.cache = size, seed, {}

    def px(self, fid: str) -> float:
        return 7.0 if fid.startswith('03_') else 3.37705 if fid[-2:] in ('17', '26', '44', '46') else 5.510343

    def _make(self, fid: str) -> tuple[np.ndarray, np.ndarray]:
        from . import phantoms as PH
        if fid not in self.cache:
            px, sbf = self.px(fid), fid.startswith('03_')
            key = 31 if sbf else int(fid[-2:])
            rng = np.random.default_rng([self.seed, key])
            img, chains = PH.clutter_background((self.size, self.size), px, rng), []
            for _ in range(5):
                p = PH.random_curve(img.shape, px, 1500.0, rng, margin_nm=260.0)
                if p is None:
                    continue
                img = PH.implant_band(img, p, np.full(len(p), rng.uniform(50, 110)), px, rng, band=100.0 if sbf else 150.0,
                                      membrane=150.0 if sbf else 108.0, cytoplasm_nm=0.0 if sbf else 60.0)
                chains.append(PH.make_chain(p, px))
            mask = ST.rasterise_brush(chains, img.shape, px, 60.0 + 5 * (key % 13), 6.0, 150.0, rng)
            self.cache[fid] = (np.clip(img, 0, 255).astype(np.float32), mask)
        return self.cache[fid]

    def gray(self, fid: str) -> np.ndarray:
        return self._make(fid)[0]

    def painted(self, fid: str) -> np.ndarray:
        return self._make(fid)[1]

    def shifts(self) -> dict[str, tuple[float, float]]:
        return {f: (0.0, 0.0) for f in C.SBF_FRAMES}

    def calibration(self) -> dict[str, Any]:
        return {'calibration_ok': True, 'grouping_ok': True, 'frames': [], 'synthetic': True}


# ------------------------------------------------------------------------------------------------- frozen manifest --
def code_hashes(repo: Path = REPO) -> dict[str, str]:
    files = sorted((repo / 'src/mic_agent/pilot_1_11').glob('*.py')) + [repo / 'scripts/pilot_1_11_cli.py',
                                                                      repo / 'scripts/mic_1_11_eval.py']
    return {str(f.relative_to(repo)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def build_scoring_manifest(salt_sha256: str, repo: Path = REPO) -> dict[str, Any]:
    if hashlib.sha256((repo / PROTOCOL).read_bytes()).hexdigest() != PROTOCOL_SHA256:
        raise RuntimeError('the protocol file does not match the frozen SHA-256')
    return {
        'schema': 'pilot_1_11_scoring_manifest/v1', 'protocol': PROTOCOL, 'protocol_sha256': PROTOCOL_SHA256,
        'amendment': 'Amendment 1, sections 10.2, 10.6, 10.7', 'track': '1.11', 'date': '2026-12-15',
        'binding': 'The first run of this manifest on the 8 labelled TEM frames and slice 0031 is binding.',
        'design_evidence': 'Detector settings were chosen on synthetic bands implanted in unlabelled frames '
                           '(TEM 08, 18, 22, 24, 29, 37, 43, 45; SBF-SEM 0025, 0028) and on the published protocol facts M9-M11. '
                           'No labelled frame was scored, and no labelled stroke was read, before this file was committed. The '
                           'calibration check did read all 53 grey images (pixel equality, overlap NCC). Dry runs used phantoms '
                           'that borrow the real frame names. '
                           'PE-2 revision count before the freeze: 1 (phantom and unlabelled design).',
        'human_release_clearance': BP.CLEARANCE, 'single_specimen_descriptive_only': True,
        'evidence_label': 'within-specimen development evidence (all 8 labelled frames informed M9-M11)',
        'frames': {'tem': list(C.ELIGIBLE_LABELLED), 'sbfsem': C.SBF_LABELLED,
                   'context_only': list(C.CONTEXT_ONLY_LABELLED), 'cutoff_nm_per_px': C.THICKNESS_CUTOFF_NM},
        'detector_tem': {
            'config': TEM_CONFIG.as_dict(),
            'edge_strength': 'Arc-averaged native profile, Gaussian-derivative along the normal, divided by 1.4826 x MAD of '
                             'the same filter on 400 random segments of the frame (label-free). A rail needs >= 2.',
            'polarity_choice': 'Per unbranched chain. Pale band is kept while its dual-rail path covers >= 25 % of the chain; '
                               'otherwise dark is taken if it covers more. Polarity totals are stored.',
            'path_cost': 'minus (edge excess L + R, each capped) minus band-flank contrast plus inner-edge cost plus '
                         '0.005/nm centre cost; 0.02/nm shift cost per rail; 1.5 per state switch; one-rail and no-rail states',
            'tie_denominator': 'Summed evidence of the accepted pair over +-5 sites. A tie is another pair, moved by >= 25 nm on '
                               'either side, with >= 90 % of it. Ties become no-rail.',
            'thickness': 'right rail minus left rail along the normal, parabola-refined, native grid'},
        'detector_sbfsem': {'config': check_sbf_config(SBF_CONFIG).as_dict(), 'polarity_choice': 'dark centre only',
                            'z_persistence': 'aligned slices 0030 down to 0025, +-50 nm common move, one-sided, diagnostic'},
        'auc': {'score': 'mean dual-rail evidence over a 200 nm window (20 sites); higher means band',
                'window_weighting': 'every window counts once', 'missing_path': 'one-rail, no-rail and tied sites score 0',
                'null': 'centre line shifted in parallel by each listed distance and passed through the identical detector; '
                        'windows need the full corridor in the frame and >= 210 nm from any painted pixel',
                'null_shifts_nm': P['null_shifts_nm'], 'pooling': 'raw scores pooled over frames, per-frame AUC beside it',
                'ties': 'count one half',
                'known_limits': 'Null windows may cross unpainted BM (lowers the AUC) or blank lumen (raises it); an AUC without '
                                'blank-lumen nulls is reported as secondary.'},
        'brush_test': {'widths_nm': P['brush_widths_nm'], 'recentring': 'painted centre line plus smooth lateral jitter, '
                       'SD 10 % of the width, 150 nm correlation, clipped at 2.5 SD',
                       'rasterisation': 'round brush on the native grid (distance <= width/2)', 'seed': P['seed'],
                       'sites': 'painted eligible sites; the nearest re-seeded site within 50 nm must be eligible and dual at '
                                'every width', 'statistic': 'per frame max - min of the median width; gate uses the largest'},
        'coverage': {'eligible': 'sites on unbranched stroke pieces >= 200 nm long, at least max(30 nm, half the brush width) '
                                 'from ends and branch points, with the +-230 nm corridor inside the frame',
                     'statistic': 'dual sites / eligible sites, pooled over the 8 frames by length; per frame beside it',
                     'ignore': 'pen-lift gaps and unpainted tissue are never scored as negatives'},
        'primary_population': 'all eligible sites, including oblique_grazing_suspect; the filtered summary is secondary',
        'baselines': {'scoring': 'strict leave one frame out for constant median and RFS1/RFS2',
                      'reference': 'No human edge reference exists yet, so width differences are agreement with the snapped '
                                   'width, not error.',
                      'sato': 'segment_classical_sato of scripts/mic_1_11_eval.py, bright ridge on TEM, 30-200 nm',
                      'forest': FOREST.as_dict(), 'forest_width': '2 x width of the P >= 0.5 band on the native grid, because '
                      'the training label is the central half', 'unet_raw_mask': B.NOT_RUN, 'unet_partial_ce': B.NOT_RUN},
        'q9': {'grazing_flag': 'mean 10-90 % edge ramp >= 40 nm (TEM) or >= 50 nm (SBF-SEM)',
               'collagen': '>= 3 consecutive 67 +- 10 nm periods along the fibril axis; never removes a BM site'},
        'blind_packet': {
            'crop_px': BP.CROP_PX, 'unique': 8, 'repeats': 2,
            'positive_candidates': 'every 20th eligible site of each chain whose centred crop lies in the frame and holds '
                                   '>= 50 eligible sites',
            'control_candidates': 'crops on a 128 px grid, >= 300 nm from paint, with >= 3 grid points of >= 3 D-periods',
            'control_region': 'the whole crop', 'control_detector': 'Sato-seeded centre lines, same snapper; a 200 nm window '
            'is accepted at mean evidence >= 3.8 (95th percentile of nulls on unlabelled frames)',
            'control_status': 'candidate only; unpainted tissue is not a confirmed negative until #2 reads it',
            'readability_consequence': 'with one control per tier only 6 crops are positive, so >= 6/8 needs all 6',
            'blind_salt_sha256': salt_sha256},
        'parameters': P, 'code_sha256': code_hashes(repo)}


def committed_bytes(rel: str, repo: Path = REPO) -> bytes | None:
    res = subprocess.run(['git', '-C', str(repo), 'show', f'HEAD:{rel}'], capture_output=True)
    return res.stdout if res.returncode == 0 else None


def require_frozen(repo: Path = REPO) -> tuple[dict[str, Any], str]:
    """The scoring manifest must be committed, unchanged, and describe the code that is about to run."""
    rel = f'{TRACKED}/scoring_manifest.json'
    here = (repo / rel).read_bytes()
    if committed_bytes(rel, repo) != here:
        raise RuntimeError('scoring_manifest.json is not committed as it stands; freeze it before any gate score')
    man = json.loads(here)
    if man['protocol_sha256'] != PROTOCOL_SHA256 or man['code_sha256'] != code_hashes(repo):
        raise RuntimeError('the code or protocol differs from the frozen scoring manifest')
    if man != json.loads(json.dumps(build_scoring_manifest(man['blind_packet']['blind_salt_sha256'], repo))):
        raise RuntimeError('the parameters differ from the frozen scoring manifest')
    return man, hashlib.sha256(here).hexdigest()


# ------------------------------------------------------------------------------------------------- one TEM or SEM frame --
def _windows(snaps: list[dict], key: str = 'evidence') -> list[float]:
    w = P['window_sites']
    return [float(s['snap'][key][i:i + w].mean()) for s in snaps for i in window_starts(s['ok'], w)]


def snap_strokes(img, mask, px, noise, cfg) -> tuple[list[dict], dict[str, float]]:
    chains, stats = ST.trace_mask(mask, px)
    out = []
    for c in chains:
        out.append({'chain': c, 'snap': snap_chain(img, c, px, noise, cfg),
                    'ok': ST.eligible_sites(c, img.shape, px, cfg.search_nm, cfg.flank_nm)})
    return out, stats


def null_strokes(img, snaps, mask, px, noise, cfg) -> list[dict]:
    far = distance_transform_edt(~mask) * px
    out = []
    for s in snaps:
        for d in P['null_shifts_nm']:
            q = ST.shift_chain(s['chain'], d, px)
            if q is None:
                continue
            rc = np.clip(np.rint(q.pts).astype(int), 0, np.array(img.shape) - 1)
            ok = ST.eligible_sites(q, img.shape, px, cfg.search_nm, cfg.flank_nm) & (
                far[rc[:, 0], rc[:, 1]] > P['null_clear_of_paint_nm'])
            if ok.sum() >= P['window_sites']:
                out.append({'chain': q, 'snap': snap_chain(img, q, px, noise, cfg), 'ok': ok})
    return out


def _blank(img, nulls, level_mad) -> list[bool]:
    """Null windows on featureless ground: local SD along the corridor centre below a quarter of the frame level scale."""
    from scipy.ndimage import uniform_filter
    m = uniform_filter(img, 31)
    sd = np.sqrt(np.maximum(uniform_filter(img * img, 31) - m * m, 0))
    w = P['window_sites']
    out = []
    for s in nulls:
        rc = np.clip(np.rint(s['chain'].pts).astype(int), 0, np.array(img.shape) - 1)
        v = sd[rc[:, 0], rc[:, 1]]
        out += [bool(np.median(v[i:i + w]) < 0.5 * level_mad) for i in window_starts(s['ok'], w)]
    return out


def brush_stress(img, snaps, px, noise, cfg, fid: str) -> dict[str, Any]:
    """Re-seed with synthetic brushes and compare the median snapped width on the sites resolved at every width."""
    base = np.concatenate([s['chain'].pts[s['ok']] for s in snaps]) if snaps else np.zeros((0, 2))
    widths, raw = [], []
    for w in P['brush_widths_nm']:
        rng = np.random.default_rng([P['seed'], int(fid[-2:]), w])
        mask = ST.rasterise_brush([s['chain'] for s in snaps], img.shape, px, w, P['brush_jitter_fraction'] * w,
                                  P['brush_jitter_corr_nm'], rng)
        res, _ = snap_strokes(img, mask, px, noise, cfg)
        t, b = np.full(len(base), np.nan), np.full(len(base), np.nan)
        if res and len(base):
            d, i = cKDTree(np.concatenate([r['chain'].pts for r in res])).query(base)
            near = (d * px <= P['brush_match_nm']) & np.concatenate([r['ok'] for r in res])[i]
            t[near] = np.concatenate([r['snap']['thickness_nm'] for r in res])[i[near]]
            b[near] = np.concatenate([r['chain'].brush_nm for r in res])[i[near]]
        widths.append(t)
        raw.append(b)
    t, b = np.array(widths), np.array(raw)
    common = np.isfinite(t).all(0) & np.isfinite(b).all(0)
    enough = int(common.sum()) >= P['floor_common_sites_brush']
    med = np.median(t[:, common], 1) if common.any() else np.full(len(widths), np.nan)
    mr = np.median(b[:, common], 1) if common.any() else np.full(len(widths), np.nan)
    per_site = np.ptp(t[:, common], axis=0) if common.any() else np.array([np.nan])
    return {'widths_nm': P['brush_widths_nm'], 'median_snapped_nm': [round(float(v), 3) for v in med],
            'median_raw_brush_nm': [round(float(v), 3) for v in mr], 'range_nm': round(float(np.ptp(med)), 3),
            'raw_brush_range_nm': round(float(np.ptp(mr)), 3), 'n_base_sites': int(len(base)), 'n_common': int(common.sum()),
            'lost_fraction': round(1 - float(common.mean()), 4) if len(common) else None, 'enough_sites': enough,
            'median_per_site_range_nm': round(float(np.median(per_site)), 3),
            'resolved_fraction_per_width': [round(float(np.isfinite(v).mean()), 4) for v in t]}


def auto_detect(img, px, noise, cfg, repo: Path, polarity: str = 'bright', box=None) -> list[dict]:
    """Unprompted mode: Sato-seeded centre lines, snapped, then accepted only at the frozen evidence level."""
    r0, c0, r1, c1 = box or (0, 0, *img.shape)
    pad = int(400 / px)
    a, b = max(0, r0 - pad), max(0, c0 - pad)
    sub = img[a:min(img.shape[0], r1 + pad), b:min(img.shape[1], c1 + pad)]
    mask, _ = B.load_sato_module(repo).segment_classical_sato(sub, px, polarity=polarity)
    snaps, _ = snap_strokes(sub, mask, px, noise, cfg)
    w, out = P['window_sites'], []
    for s in snaps:
        pts = s['chain'].pts + np.array([a, b])
        acc = np.zeros(len(pts), bool)
        for i in window_starts(s['ok'], w):
            if s['snap']['evidence'][i:i + w].mean() >= P['auto_window_evidence']:
                acc[i:i + w] = s['snap']['state'][i:i + w] == DUAL_RAIL
        inside = (pts[:, 0] >= r0) & (pts[:, 1] >= c0) & (pts[:, 0] < r1) & (pts[:, 1] < c1)
        out.append({'pts': pts, 'normal': s['chain'].normal, 'left': s['snap']['left_nm'], 'right': s['snap']['right_nm'],
                    'accepted': acc & inside})
    return out


def process_tem(args) -> dict[str, Any]:
    ds, fid, repo = args
    cfg = TEM_CONFIG
    px, img, mask = ds.px(fid), ds.gray(fid), ds.painted(fid)
    if not C.thickness_eligible(px):
        raise ValueError(f'{fid} is above the thickness cutoff')
    noise = frame_noise(img, px, cfg, P['seed'])
    snaps, stats = snap_strokes(img, mask, px, noise, cfg)
    nulls = null_strokes(img, snaps, mask, px, noise, cfg)
    smask, sresp = B.sato_baseline(img, px, repo, 'bright')
    for s in snaps + nulls:
        s['sato'] = B.response_at_sites(sresp, s['chain'].pts, s['chain'].normal, px)
    w = P['window_sites']
    sato_w = lambda ss: [float(s['sato'][i:i + w].mean()) for s in ss for i in window_starts(s['ok'], w)]
    for s in snaps:
        s['sato_width'] = B.width_at_sites(smask, s['chain'].pts, px)
        s['kappa'] = Q.curvature_per_um(s['chain'].pts, px)
    grid_pts, grid_n = Q.collagen_grid(img, px, noise['level_mad'], P['control_grid_px'])
    ok_all = [s['ok'] & (s['snap']['state'] == DUAL_RAIL) for s in snaps]
    per = [Q.band_periodicity(img, s['chain'].pts[s['ok']], s['chain'].normal[s['ok']], px, noise['level_mad'])
           for s in snaps if s['ok'].any()]
    return {'frame': fid, 'px': px, 'shape': img.shape, 'noise': noise, 'stroke_stats': stats, 'snaps': snaps, 'nulls': nulls,
            'pos': _windows(snaps), 'neg': _windows(nulls), 'blank': _blank(img, nulls, noise['level_mad']),
            'sato_pos': sato_w(snaps), 'sato_neg': sato_w(nulls), 'brush': brush_stress(img, snaps, px, noise, cfg, fid),
            'band_periodicity': {k: int(sum(p[k] for p in per)) for k in (per[0] if per else {})},
            'collagen_points': int((grid_n >= Q.MIN_PERIODS).sum()), 'collagen_grid_n': int(len(grid_n)),
            'candidates': crop_candidates(img.shape, mask, snaps, grid_pts, grid_n, px),
            'n_dual': int(sum(a.sum() for a in ok_all))}


def crop_candidates(shape, mask, snaps, grid_pts, grid_n, px) -> dict[str, list[dict]]:
    h, half = BP.CROP_PX, BP.CROP_PX // 2
    allp = np.concatenate([s['chain'].pts[s['ok']] for s in snaps]) if snaps else np.zeros((0, 2))
    pos = []
    for k, s in enumerate(snaps):
        for i in range(0, s['chain'].n, P['crop_positive_stride_sites']):
            if not s['ok'][i]:
                continue
            r, c = (np.rint(s['chain'].pts[i]).astype(int) - half).tolist()
            if min(r, c) < 0 or r + h > shape[0] or c + h > shape[1]:
                continue
            n = int(((allp >= [r, c]) & (allp < [r + h, c + h])).all(1).sum())
            if n >= P['crop_positive_min_sites']:
                pos.append({'id': f'{k:02d}_{i:04d}', 'row': r, 'col': c, 'eligible_sites': n})
    far = distance_transform_edt(~mask) * px
    hits = grid_pts[grid_n >= Q.MIN_PERIODS]
    ctrl = []
    for r in range(0, shape[0] - h + 1, P['control_stride_px']):
        for c in range(0, shape[1] - h + 1, P['control_stride_px']):
            if far[r:r + h, c:c + h].min() < P['control_clear_of_paint_nm']:
                continue
            n = int(((hits >= [r, c]) & (hits < [r + h, c + h])).all(1).sum())
            if n >= P['control_min_points']:
                ctrl.append({'id': f'{r:04d}_{c:04d}', 'row': r, 'col': c, 'score': n})
    return {'positive': sorted(pos, key=lambda d: d['id']), 'control': sorted(ctrl, key=lambda d: d['id'])}


def process_sbf(args) -> dict[str, Any]:
    ds, repo = args
    cfg, fid = check_sbf_config(SBF_CONFIG), C.SBF_LABELLED
    px, img, mask = ds.px(fid), ds.gray(fid), ds.painted(fid)
    noise = frame_noise(img, px, cfg, P['seed'])
    snaps, stats = snap_strokes(img, mask, px, noise, cfg)
    nulls = null_strokes(img, snaps, mask, px, noise, cfg)
    sh = ds.shifts()
    order = list(C.SBF_FRAMES[:-1])[::-1]                                           # 0030, 0029, ... 0025: one-sided
    slices = [ds.gray(f) for f in order]
    ns = [frame_noise(s, px, cfg, P['seed']) for s in slices]
    for s in snaps + nulls:
        dual = s['ok'] & (s['snap']['state'] == DUAL_RAIL)
        s['z_run'] = z_persistence(slices, [sh[f] for f in order], sh[fid], s['chain'], s['snap']['left_nm'],
                                   s['snap']['right_nm'], dual, px, ns, cfg)
        s['dual_ok'] = dual
    run = lambda ss: np.concatenate([s['z_run'][s['dual_ok']] for s in ss]) if ss else np.zeros(0)
    a, b = run(snaps), run(nulls)
    frac = lambda v, k: round(float((v >= k).mean()), 4) if len(v) else None
    return {'frame': fid, 'px': px, 'noise': noise, 'stroke_stats': stats, 'snaps': snaps, 'nulls': nulls,
            'pos': _windows(snaps), 'neg': _windows(nulls), 'blank': _blank(img, nulls, noise['level_mad']),
            'z': {'slices': order, 'one_sided': True, 'note': '0031 is the stack end, so context exists on one side only',
                  'n_sites': int(len(a)), 'n_null_sites': int(len(b)), 'median_run': float(np.median(a)) if len(a) else None,
                  'null_median_run': float(np.median(b)) if len(b) else None,
                  'share_run_ge': {str(k): {'stroke': frac(a, k), 'null': frac(b, k)} for k in range(1, 7)}}}


# ---------------------------------------------------------------------------------------------------------- forest --
_G: dict[str, Any] = {}


def _prepare_forest(ds, tem: dict[str, dict]) -> None:
    feats, labels, regions = {}, {}, {}
    for f, r in tem.items():
        px, img, mask = r['px'], ds.gray(f), ds.painted(f)
        cat = lambda k: np.concatenate([s['snap'][k] for s in r['snaps']])
        dual = np.concatenate([s['ok'] & (s['snap']['state'] == DUAL_RAIL) for s in r['snaps']])
        tri = B.trinary_supervision(img.shape, np.concatenate([s['chain'].pts for s in r['snaps']]),
                                    np.concatenate([s['chain'].normal for s in r['snaps']]), cat('left_nm'), cat('right_nm'),
                                    dual, mask, px, FOREST)
        feats[f] = B.base_features(B.canonical(img, px, FOREST), r['noise']['level_median'], r['noise']['level_mad'], FOREST)
        labels[f] = np.rint(B.canonical(tri.astype(np.float32), px, FOREST, order=0)).astype(np.uint8)
        near = distance_transform_edt(~mask) * px <= FOREST.predict_within_nm
        regions[f] = B.canonical(near.astype(np.float32), px, FOREST, order=0) > 0.5
    _G.update(feats=feats, labels=labels, regions=regions, tem=tem)


def _forest_frame(f: str) -> dict[str, Any]:
    r = _G['tem'][f]
    train = [g for g in _G['feats'] if C.frame_group(g) != C.frame_group(f)]
    prob = B.to_native(B.forest_fold(_G['feats'], _G['labels'], _G['regions'], f, train, FOREST), r['shape'], r['px'])
    w = P['window_sites']

    def score(ss):
        out = []
        for s in ss:
            v = B.response_at_sites(prob, s['chain'].pts, s['chain'].normal, r['px'])
            out += [float(v[i:i + w].mean()) for i in window_starts(s['ok'], w)]
        return out
    mask = prob >= FOREST.threshold
    return {'frame': f, 'train': train, 'pos': score(r['snaps']), 'neg': score(r['nulls']),
            'width': [2.0 * B.width_at_sites(mask, s['chain'].pts, r['px']) for s in r['snaps']]}


# ---------------------------------------------------------------------------------------------------------- summary --
def _r(v, n=4):
    return None if v is None or not np.isfinite(v) else round(float(v), n)


def _cluster_ci(frames: list[dict], key=('pos', 'neg'), reps: int = 500) -> list[float] | None:
    """Percentile interval of the pooled AUC when whole frames are resampled."""
    if len(frames) < 3:
        return None
    rng = np.random.default_rng(P['seed'])
    v = []
    for _ in range(reps):
        k = rng.integers(len(frames), size=len(frames))
        v.append(auc(np.concatenate([frames[i][key[0]] for i in k]), np.concatenate([frames[i][key[1]] for i in k])))
    return [_r(np.percentile(v, 2.5)), _r(np.percentile(v, 97.5))]


def frame_summary(r: dict[str, Any], floors: tuple[int, int]) -> dict[str, Any]:
    ok = np.concatenate([s['ok'] for s in r['snaps']])
    cat = lambda k: np.concatenate([s['snap'][k] for s in r['snaps']])
    state, gz, thick = cat('state')[ok], cat('grazing')[ok], cat('thickness_nm')[ok]
    brush = np.concatenate([s['chain'].brush_nm for s in r['snaps']])[ok]
    n = max(len(state), 1)
    keep = np.array(r['neg'])[~np.array(r['blank'], bool)]
    enough = len(r['pos']) >= floors[0] and len(r['neg']) >= floors[1]
    site = auc(np.concatenate([s['snap']['evidence'][s['ok']] for s in r['snaps']]),
               np.concatenate([s['snap']['evidence'][s['ok']] for s in r['nulls']]) if r['nulls'] else np.zeros(0))
    null_state = np.concatenate([s['snap']['state'][s['ok']] for s in r['nulls']]) if r['nulls'] else np.zeros(0)
    return {'frame': r['frame'], 'pixel_size_nm': r['px'], 'auc': _r(auc(r['pos'], r['neg'])) if enough else None,
            'auc_unfloored': _r(auc(r['pos'], r['neg'])), 'n_stroke_windows': len(r['pos']), 'n_null_windows': len(r['neg']),
            'auc_without_blank_nulls': _r(auc(r['pos'], keep)), 'n_null_windows_not_blank': int(len(keep)),
            'auc_per_site_secondary': _r(site), 'total_stroke_um': _r(r['stroke_stats']['total_skeleton_nm'] / 1000, 2),
            'eligible_um': _r(len(state) * ST.ARC_STEP_NM / 1000, 2), 'n_eligible_sites': int(len(state)),
            'dual_rail_fraction': _r((state == DUAL_RAIL).sum() / n), 'one_rail_fraction': _r((state == ONE_RAIL).sum() / n),
            'no_rail_fraction': _r((state == NO_RAIL).sum() / n), 'grazing_fraction_of_eligible': _r(gz.sum() / n),
            'tie_fraction_of_eligible': _r(cat('tie')[ok].sum() / n),
            'null_dual_rail_fraction': _r((null_state == DUAL_RAIL).mean()) if len(null_state) else None,
            'pale_fraction': _r((cat('polarity')[ok] > 0).mean()) if len(state) else None,
            'raw_brush_median_nm': _r(np.median(brush), 2) if len(brush) else None,
            'snapped_all': Q.biomarkers(thick), 'snapped_without_grazing': Q.biomarkers(thick[~gz])}


def width_rows(tem: dict[str, dict], forest: dict[str, dict]) -> tuple[list[dict], dict[str, Any]]:
    """B-5 table. Differences are agreement with the snapped width; no human width reference exists yet."""
    data = {}
    for f, r in tem.items():
        ok = np.concatenate([s['ok'] for s in r['snaps']])
        t = np.concatenate([s['snap']['thickness_nm'] for s in r['snaps']])[ok]
        data[f] = {'snap': t, 'raw': np.concatenate([s['chain'].brush_nm for s in r['snaps']])[ok],
                   'sato': np.concatenate([s['sato_width'] for s in r['snaps']])[ok],
                   'rfs': np.concatenate(forest[f]['width'])[ok] if f in forest else np.full(len(t), np.nan)}
    med = {f: float(np.nanmedian(d['snap'])) if np.isfinite(d['snap']).any() else float('nan') for f, d in data.items()}
    const = B.constant_loo(med, {f: C.frame_group(f) for f in med})
    for f, d in data.items():
        d['const'] = np.full(len(d['snap']), const[f])
    names = [('snap', 'Dual-rail DP (this work, stroke-seeded)'), ('raw', 'Raw Photoshop brush width'),
             ('const', 'Constant median width (leave one frame out)'), ('sato', 'Sato ridge + adaptive threshold'),
             ('rfs', 'RFS1/RFS2 random forest (leave one frame out)')]
    pooled = lambda k: np.concatenate([d[k] for d in data.values()])
    rows = []
    for k, name in names:
        v, ref = pooled(k), pooled('snap')
        ok = np.isfinite(v)
        both = ok & np.isfinite(ref)
        q = np.percentile(v[ok], [25, 50, 75]) if ok.any() else [np.nan] * 3
        rows.append({'method': name, 'split': 'dev (8 labelled frames, one specimen)', 'n': int(ok.sum()),
                     'median_nm': _r(q[1], 2), 'iqr_nm': _r(q[2] - q[0], 2), 'coverage': _r(ok.mean()),
                     'median_abs_diff_vs_snapped_nm': None if k == 'snap' or both.sum() < P['floor_common_sites_baseline']
                     else _r(np.median(np.abs(v - ref)[both]), 2), 'n_common': int(both.sum()), 'status': 'INFO'})
    pf, nf = list(tem.values()), list(forest.values())
    cat = lambda rs, k: np.concatenate([r[k] for r in rs])
    rows[0]['window_auc'] = _r(auc(cat(pf, 'pos'), cat(pf, 'neg')))
    rows[3]['window_auc'] = _r(auc(cat(pf, 'sato_pos'), cat(pf, 'sato_neg')))
    if nf:
        rows[4]['window_auc'] = _r(auc(cat(nf, 'pos'), cat(nf, 'neg')))
    for name in ('2D U-Net (raw mask)', '2D U-Net (Partial CE + Skeleton Recall)'):
        rows.append({'method': name, 'split': 'none', 'n': 0, 'median_nm': None, 'iqr_nm': None, 'status': 'SKIPPED',
                     'note': B.NOT_RUN})
    per = {f: {'raw_brush_nm': _r(np.median(d['raw']), 2), 'constant_loo_nm': _r(const[f], 2),
               'snapped_nm': _r(med[f], 2), 'sato_nm': _r(np.nanmedian(d['sato']), 2) if np.isfinite(d['sato']).any() else None,
               'rfs_nm': _r(np.nanmedian(d['rfs']), 2) if np.isfinite(d['rfs']).any() else None} for f, d in data.items()}
    return rows, per


def site_records(r: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for k, s in enumerate(r['snaps']):
        sn, c = s['snap'], s['chain']
        for i in np.flatnonzero(s['ok']):
            rec = {'frame': r['frame'], 'chain': k, 'site': int(i), 'row_px': _r(c.pts[i, 0], 2), 'col_px': _r(c.pts[i, 1], 2),
                   'normal_row': _r(c.normal[i, 0]), 'normal_col': _r(c.normal[i, 1]), 'state': STATE_NAMES[int(sn['state'][i])],
                   'tie': bool(sn['tie'][i]), 'polarity': 'pale' if sn['polarity'][i] > 0 else 'dark',
                   'left_nm': _r(sn['left_nm'][i], 2), 'right_nm': _r(sn['right_nm'][i], 2),
                   'thickness_nm': _r(sn['thickness_nm'][i], 2), 'raw_brush_nm': _r(c.brush_nm[i], 2),
                   'evidence': _r(sn['evidence'][i], 3), 'w_blur_nm': _r(sn['w_blur_nm'][i], 2),
                   'edge_contrast': _r(sn['contrast'][i], 3), 'oblique_grazing_suspect': bool(sn['grazing'][i])}
            if 'kappa' in s:
                rec['kappa_per_um'] = _r(s['kappa'][i], 3)
            if 'z_run' in s:
                rec['z_run_slices'] = int(s['z_run'][i])
            out.append(rec)
    return out


def crop_predictions(ds, tem: dict[str, dict], plan: dict[str, Any], repo: Path) -> dict[str, Any]:
    """Frozen answers for the 10 items: dual-edge traces in crop pixels, or the unprompted result on a control."""
    out = {}
    cache: dict[tuple, dict] = {}
    for it in plan['items']:
        f, r0, c0 = it['frame'], it['row'], it['col']
        r, h = tem[f], BP.CROP_PX
        rec: dict[str, Any] = {'kind': it['kind']}
        if it['kind'] == 'control_candidate':
            det = auto_detect(ds.gray(f), r['px'], r['noise'], TEM_CONFIG, repo, box=(r0, c0, r0 + h, c0 + h))
            rec.update(accepted_dual_sites=int(sum(d['accepted'].sum() for d in det)), seeds=len(det))
            rec['false_positive_if_confirmed_negative'] = rec['accepted_dual_sites'] > 0
        else:
            key = (f, r0, c0, it['rotate180'])
            if key not in cache:
                tr, t, n = [], [], 0
                for s in r['snaps']:
                    p, sn = s['chain'].pts, s['snap']
                    inside = s['ok'] & (p >= [r0, c0]).all(1) & (p < [r0 + h, c0 + h]).all(1)
                    n += int(inside.sum())
                    d = inside & (sn['state'] == DUAL_RAIL)
                    if not d.any():
                        continue
                    e = [p[d] + s['chain'].normal[d] * (sn[k][d] / r['px'])[:, None] for k in ('left_nm', 'right_nm')]
                    e = [BP.to_crop_xy(x, r0, c0, it['rotate180']).round(2).tolist() for x in e]
                    tr.append({'edge_1': e[0], 'edge_2': e[1]})
                    t.append(sn['thickness_nm'][d])
                t = np.concatenate(t) if t else np.zeros(0)
                cache[key] = {'dual_edge_traces_px': tr, 'n_eligible_sites': n, 'n_dual_sites': int(len(t)),
                              'median_width_nm': _r(np.median(t), 2) if len(t) else None}
            rec.update(cache[key])
        out[it['item_id']] = rec
    return out


def evaluate(ds, salt_hex: str, repo: Path = REPO, workers: int = 9, log=print) -> dict[str, Any]:
    """The whole evaluation. Deterministic for a given data set, code and salt."""
    t0 = time.time()
    cal = ds.calibration()
    log(f'calibration checked ({time.time() - t0:.0f} s)')
    ctx = get_context('fork')
    with ProcessPoolExecutor(workers, mp_context=ctx) as ex:
        sbf_job = ex.submit(process_sbf, (ds, repo))
        tem = {r['frame']: r for r in ex.map(process_tem, [(ds, f, repo) for f in C.ELIGIBLE_LABELLED])}
        sbf = sbf_job.result()
    tem = {f: tem[f] for f in sorted(tem)}
    log(f'snapping, nulls and brush test done ({time.time() - t0:.0f} s)')
    _prepare_forest(ds, tem)
    with ProcessPoolExecutor(min(workers, 8), mp_context=ctx) as ex:
        forest = {r['frame']: r for r in ex.map(_forest_frame, list(tem))}
    _G.clear()
    log(f'random forest done ({time.time() - t0:.0f} s)')

    floors = (P['floor_pos_windows_per_frame'], P['floor_null_windows_per_frame'])
    fs = {f: frame_summary(r, floors) for f, r in tem.items()}
    frames = list(tem.values())
    cat = lambda k: np.concatenate([r[k] for r in frames])
    pooled = auc(cat('pos'), cat('neg'))
    keep = ~cat('blank').astype(bool)
    n_ok = sum(1 for s in fs.values() if s['auc'] is not None and s['auc'] >= P['gate_frame_auc'])
    n_unres = sum(s['auc'] is None for s in fs.values())
    tem_gate = ('PASS' if n_ok >= P['gate_frames_needed'] and pooled >= P['gate_pooled_auc'] else
                'UNRESOLVED' if n_ok + n_unres >= P['gate_frames_needed'] and pooled >= P['gate_pooled_auc'] else 'FAIL')
    ss = frame_summary(sbf, (P['floor_pos_windows_sbf'], P['floor_null_windows_sbf']))
    sbf_gate = 'UNRESOLVED' if ss['auc'] is None else 'PASS' if ss['auc'] >= P['gate_sbf_auc'] else 'FAIL'
    cal_gate = 'PASS' if cal['calibration_ok'] and cal['grouping_ok'] else 'FAIL'
    worst = lambda v: 'FAIL' if 'FAIL' in v else 'UNRESOLVED' if 'UNRESOLVED' in v else 'PASS'

    brush = {f: r['brush'] for f, r in tem.items()}
    max_range = max((b['range_nm'] for b in brush.values()), default=float('nan'))
    brush_gate = ('FAIL' if any(b['enough_sites'] and not b['range_nm'] <= P['gate_brush_nm'] for b in brush.values()) else
                  'UNRESOLVED' if not all(b['enough_sites'] for b in brush.values()) else 'PASS')
    n_el = sum(s['n_eligible_sites'] for s in fs.values())
    share = lambda k: _r(sum((s[k] or 0) * s['n_eligible_sites'] for s in fs.values()) / max(n_el, 1))
    dual_gate = 'PASS' if share('dual_rail_fraction') >= P['gate_dual_fraction'] else 'FAIL'

    sites = [x for r in frames for x in site_records(r)]
    thick = np.array([s['thickness_nm'] if s['thickness_nm'] is not None else np.nan for s in sites])
    gz = np.array([s['oblique_grazing_suspect'] for s in sites])
    kappa = np.array([s['kappa_per_um'] for s in sites])
    allb, nogz = Q.biomarkers(thick), Q.biomarkers(thick[~gz])
    rows, per_frame_widths = width_rows(tem, forest)
    plan = BP.plan_packet({f: r['candidates']['positive'] for f, r in tem.items()},
                          {f: r['candidates']['control'] for f, r in tem.items()}, {f: r['px'] for f, r in tem.items()}, salt_hex)
    crops = crop_predictions(ds, tem, plan, repo)
    predictions = {'schema': 'pilot_1_11_predictions/v1', 'tem_sites': sites, 'sbfsem_sites': site_records(sbf),
                   'constant_width_loo_nm': {f: w['constant_loo_nm'] for f, w in per_frame_widths.items()}, 'crops': crops}
    num = lambda s: int(s[-2:])
    summary = {
        'calibration': {k: v for k, v in cal.items() if k != 'frames'},
        'H0_1': {'objective': worst([cal_gate, tem_gate, sbf_gate]), 'calibration_and_grouping': cal_gate,
                 'tem': {'status': tem_gate, 'frames_at_or_above_0.75': n_ok, 'frames_unresolved': n_unres, 'n_frames': len(fs),
                         'pooled_auc': _r(pooled), 'pooled_auc_frame_bootstrap_95': _cluster_ci(frames),
                         'pooled_auc_without_blank_nulls': _r(auc(cat('pos'), cat('neg')[keep])),
                         'n_stroke_windows': len(cat('pos')), 'n_null_windows': len(cat('neg')), 'per_frame': fs},
                 'sbfsem_0031': {'status': sbf_gate, **ss, 'z_persistence': sbf['z']}},
        'H1_2': {'objective': worst([brush_gate, dual_gate]),
                 'brush_invariance': {'status': brush_gate, 'largest_range_nm': _r(max_range, 3), 'per_frame': brush},
                 'same_pitch_control_11_vs_28': {
                     f'Os80_IIb_{n}': {'raw_brush_median_nm': fs[f'Os80_IIb_{n}']['raw_brush_median_nm'],
                                       'snapped_median_nm': fs[f'Os80_IIb_{n}']['snapped_all']['median_nm']} for n in (11, 28)},
                 'resolution': {'status': dual_gate, 'n_eligible_sites': n_el, 'eligible_um': _r(n_el / 100, 2),
                                'dual_rail': share('dual_rail_fraction'), 'one_rail': share('one_rail_fraction'),
                                'no_rail': share('no_rail_fraction'),
                                'oblique_grazing_suspect': share('grazing_fraction_of_eligible'),
                                'dual_rail_on_shifted_nulls_mean_of_frames': _r(np.mean(
                                    [s['null_dual_rail_fraction'] for s in fs.values() if s['null_dual_rail_fraction'] is not None]))}},
        'q9_diagnostic_only': {
            'with_grazing_sites': allb, 'without_grazing_sites': nogz,
            'excluded_fraction_of_dual_sites': _r(gz.sum() / max(np.isfinite(thick).sum(), 1)),
            'harmonic_label': 'BM-only harmonic thickness; not the whole air-blood barrier',
            'iur_reference': Q.iur_reference(allb),
            'curvature_per_um': {'median': _r(np.median(kappa), 3), 'p90': _r(np.percentile(kappa, 90), 3)},
            'collagen_67nm': {f: {'grid_points_with_3_periods': r['collagen_points'], 'grid_points': r['collagen_grid_n'],
                                  'band_sites': r['band_periodicity']} for f, r in tem.items()},
            'sbfsem_0031_thickness': {'with_grazing_sites': ss['snapped_all'], 'without_grazing_sites': ss['snapped_without_grazing']}},
        'b5_baselines': rows, 'per_frame_widths_nm': per_frame_widths,
        'control_crops': {k: v for k, v in (('n', sum(c['kind'] == 'control_candidate' for c in crops.values())),
                                            ('n_with_accepted_dual_sites', sum(bool(c.get('false_positive_if_confirmed_negative'))
                                                                               for c in crops.values())),
                                            ('shortage', plan['shortage']))},
        'brush_chart': [{'frame': f[-2:], 'brush_nm': w, 'shift_nm': round(v - b['median_snapped_nm'][0], 3), 'split': 'dev'}
                        for f, b in sorted(brush.items(), key=lambda kv: num(kv[0]))
                        for w, v in zip(b['widths_nm'], b['median_snapped_nm'])]}
    return {'summary': summary, 'predictions': predictions, 'plan': plan, 'tem': tem, 'sbf': sbf, 'wall_s': time.time() - t0}


def cpu_seconds() -> float:
    a, b = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return a.ru_utime + a.ru_stime + b.ru_utime + b.ru_stime


def clean_json(obj: Any) -> Any:
    """JSON-safe copy: NumPy scalars become Python ones and non-finite numbers become null."""
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj) if np.isfinite(obj) else None
    return obj


def worker_count() -> int:
    return min(9, os.cpu_count() or 1)
