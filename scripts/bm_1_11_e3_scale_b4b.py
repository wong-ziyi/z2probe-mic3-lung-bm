#!/usr/bin/env python3
# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""DEC-41e v1.1 Phase C for Challenge 1.11: ``E3.0 -> E3.1 -> E3.2`` (clean-room, pure MIT + Apache-2.0 backbone).

Authorisation: ``LLM-Wiki/decisions.md`` DEC-41e / DEC-41e.1 (plan v1.1 ``34443d3``). All numbers are **dev** (grouped
4-fold CV ``F0..F3`` over the 8 reviewed TEM frames of one specimen; ``Os80_IIb_05`` is detection stress only).

* ``e30`` (0 GPU-h): the saved frozen ``C2_dinov2b_lora_nnPU`` float32 logits are re-scored on the frozen evaluator as
  per-seed (parity with the committed summary), ``C2_ens3_raw`` (3-seed probability mean at the mean ``fold_cal``
  probability cutoff and at 0.5) and ``C2_ens3_hyst`` (the same, with component-only hysteresis above 10 nm/px).
* ``e31`` ``C2_ms_cnull``: the frozen ``VFM_TRAIN`` protocol (``dinov2-base`` + MIT LoRA + nnPU + ``w_null = 0.10``
  contrast null with frozen BatchNorm statistics) plus ``--lowmag-prob 0.5`` LANCZOS/BICUBIC scale degradation.
* ``e32`` ``C2_ms_B4b``: one cycle of fold-safe self-training. Fold ``k`` reads only its **own** 3-seed teacher
  statistics (``fold_Fk_mean_p`` / ``fold_Fk_std_p``) of the pool frames the frozen split lets fold ``k`` train on.

``torch``, ``PIL`` and the frozen RD-M2b runner are imported inside functions only. Nothing under
``bench/results/2026-12-15-*`` / ``2026-12-16-*`` or ``runs/1_11_rd/m2b`` is written; GPU time goes to the additive
``runs/1_11_rd/dec41e_gpu_ledger.json``.

Usage::

    ~/.venvs/mic_toolcards/bin/python scripts/bm_1_11_e3_scale_b4b.py --step e30
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ~/.venvs/mic_toolcards/bin/python \\
        scripts/bm_1_11_e3_scale_b4b.py --step e31          # or e32 / all; --smoke: 3 updates, seed 42
    ... --step e31 --eval-only                              # no GPU: re-score the saved logits; the first run's
                                                            # timestamps, command and read ledger are kept
    ... --report-only                                       # rebuild summary_e3.json / NOTES_e3.md from saved steps
"""
from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import math
import multiprocessing as mp
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO / 'src') not in sys.path:
    sys.path.insert(0, str(REPO / 'src'))

os.environ['USE_HUB_KERNELS'] = '0'
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')

from mic_agent.bm_1_11 import DATA_REL  # noqa: E402
from mic_agent.bm_1_11 import e3_postproc as E3  # noqa: E402

DATE_JST = '2026-12-17'
OUT_REL = 'bench/results/2026-12-17-1-11-dec41e-ext'
RUNS_REL = 'runs/1_11_rd/dec41e_e3'
SMOKE_SUB = 'smoke'
M2B_SUMMARY = 'bench/results/2026-12-16-1-11-rd-m2b-dec41a/summary_m2b.json'
M1_SUMMARY = 'bench/results/2026-12-15-1-11-rd-m1/summary_m1.json'
M2B_RUNS = 'runs/1_11_rd/m2b'
E2_RUN = 'runs/1_11_rd/dec41e_e2'
LEDGER_REL = 'runs/1_11_rd/dec41e_gpu_ledger.json'
FROZEN_LEDGER_REL = 'runs/1_11_rd/gpu_budget_ledger.json'
BASE_ARM = E3.BASELINE_ARM
ARM_OF = {'e30': BASE_ARM, 'e31': 'C2_ms_cnull', 'e32': 'C2_ms_B4b'}
LEDGER_KEY = {'e30': 'E3.0', 'e31': 'E3.1', 'e32': 'E3.2'}
ARM_ROLES = {
    'C2_ms_cnull': 'E3.1 controlled ablation: frozen C2 protocol + LANCZOS/BICUBIC scale degradation (p = 0.5)',
    'C2_ms_B4b': 'E3.2 controlled ablation: C2_ms_cnull + 1-cycle fold-safe pseudo-labels (65 % reviewed / 35 % pool)'}
STEPS = ('e30', 'e31', 'e32')
SEEDS = (42, 137, 2026)
STEP_GPU_CAP_H = 1.75                       # per training step (E3.1, E3.2)
NO_LAUNCH_AFTER_JST = '2026-12-17 06:30'    # DEC-41e: no new GPU launch after this time
MIN_FREE_VRAM_GIB = 5.0
PARITY_TOL = 1.5e-4                         # the committed summary rounds to 4 decimals
VARIANTS = ('per_seed_raw', 'per_seed_hyst', 'ens3_raw', 'ens3_hyst')
MODES = E3.DECISION_MODES                   # ('fold_cal', 'fixed_p05')
GATE_CANDIDATE = 'ens3_hyst'
GATE_MODE = 'fold_cal'
PROTECTED = ('bench/results/2026-12-15-1-11-rd-m0', 'bench/results/2026-12-15-1-11-rd-m1',
             'bench/results/2026-12-15-1-11-rd-m2', 'bench/results/2026-12-16-1-11-rd-m2b-dec41a',
             'bench/results/2026-12-16-1-11-rd-m4-morph', 'bench/results/2026-12-16-1-11-rd-m4d-bio-morph',
             'bench/results/2026-12-17-1-11-dec41e-atlas', 'bench/results/2026-12-17-1-11-dec41e-atlas-r2',
             'submission/challenge_1_11', 'knowledge/strategy_1_11')
R1_COMMIT = 'e30e96ffcc3b'                  # Round 1 commit of this step (blind review: MF-1, MF-2, SF-1, SF-2)
R1_REVIEW = 'runs/1_11_rd/reviews/dec41e_p1_e3_r1_gpt63.md'
RUNNER_REL = 'scripts/bm_1_11_e3_scale_b4b.py'
MODULE_REL = 'src/mic_agent/bm_1_11/e3_postproc.py'
SUMMARY_REL = f'{OUT_REL}/summary_e3.json'
LAUNCH_SNAPSHOT_REL = f'{RUNS_REL}/launch_snapshot/bm_1_11_e3_scale_b4b.launch.py'
LAUNCH_SNAPSHOT_DIFF_REL = f'{RUNS_REL}/launch_snapshot/launch_to_{R1_COMMIT}.diff'
GATE_DEFINITION = (
    'promotion_gate_passed = (CV F1@50 >= 0.825 AND distFP <= 0.50 % AND FBR <= 0.05 on >= 20 of 32 evaluable gaps) '
    'for BOTH the per-seed record (frozen evaluator: mean over the 3 seeds) AND the ens3 record, all at the '
    'zero-leakage fold_cal rule, AND zero single-seed bridging regression (every seed\'s own fold_cal FBR <= the '
    'same seed\'s FBR in the frozen baseline; a missing or unmatched seed fails), AND (Os80_IIb_05 F1@50 of the '
    'candidate >= frozen baseline + 0.05 OR CV F1@50 of the '
    'candidate >= frozen baseline + 0.015). Candidate = ens3 with the pitch-routed decision rule (plain cutoff at '
    '<= 10 nm/px, component hysteresis above). The frozen baseline is the per-seed fold_cal C2 record read from '
    'summary_m2b.json at run time. Requiring both records to clear the absolute bars is the strictest reading of the '
    'pre-registered text; fixed_p05 results are reported and never decide the gate.')
CLEAN_ROOM = ('original MIT code in mic_agent.bm_1_11 (e3_postproc, vfm_lora, pu_loss, eval_metrics, features_l1) and '
              'the frozen RD-M2b runner; no merge of another branch, no code copied from another branch; no EM-DINO, '
              'PFM D0, ultralytics, bm3d, timm, peft or sam2')

class _StopTraining(Exception):
    """Raised inside the model loop when the launch cutoff or the GPU cap is reached."""


_MODS: dict[str, Any] = {}
_EV: dict[str, Any] = {}
_RUN_SOURCES: dict[str, str] = {}           # source hashes read once when this process started
_DERIVED: list[dict[str, Any]] = []


def log(*a: Any) -> None:
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def now_jst() -> str:
    return time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime(time.time() + 9 * 3600))


def r6(v: Any) -> Any:
    return None if v is None else round(float(v), 6)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def rel(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(REPO.resolve()).as_posix()
    except ValueError:
        return Path(path).as_posix()


def json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, sort_keys=True, indent=1, ensure_ascii=True, allow_nan=False) + '\n').encode('utf-8')


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json_bytes(obj))


def git(*args: str) -> str | None:
    try:
        r = subprocess.run(['git', '-C', str(REPO), *args], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def command_string(argv: Sequence[str]) -> str:
    exe = Path(sys.executable)
    interp = f'~/.venvs/{exe.parents[1].name}/bin/python' if '.venvs' in exe.parts else 'python'
    return ' '.join([interp, 'scripts/bm_1_11_e3_scale_b4b.py', *argv])


def json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items() if not str(k).startswith('_')}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    return obj


def sigmoid32(z: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))).astype(np.float32)


def expit_scalar(t: float) -> float:
    return 1.0 / (1.0 + math.exp(-float(t)))


# ================================================================================================ frozen modules ==
def frozen():
    """The frozen RD-M2b runner (imports ``torch``; lazy). The E3 arms are registered in its in-memory arm table with
    the frozen ``C2`` specification (family, input, loss, ``pi_u = selected``); no file is changed."""
    if 'M2B' not in _MODS:
        from mic_agent.bm_1_11 import load_script_module
        m2b = load_script_module('bm_1_11_m2b_dec41a', REPO)
        for arm, role in ARM_ROLES.items():
            m2b.ARMS.setdefault(arm, {**m2b.ARMS[BASE_ARM], 'role': role})
        _MODS['M2B'] = m2b
    return _MODS['M2B']


def protected_dirty() -> str | None:
    return git('status', '--porcelain', '--', *PROTECTED)


def assert_protected_clean(when: str, fatal: bool = True) -> bool:
    """Frozen receipts and never-touch folders have no uncommitted change. This runner never writes them; a change
    found after the run is reported (``protected_paths_clean`` in the summary) instead of discarding the run."""
    st = protected_dirty()
    clean = st is not None and not st.strip()
    if not clean:
        if fatal:
            raise SystemExit(f'HARD STOP ({when}): frozen receipts are not clean: {st!r}')
        log(f'WARNING ({when}): frozen receipts are not clean: {st!r}')
    return clean


def resolve_dirs(smoke: bool) -> tuple[Path, Path]:
    runs = REPO / RUNS_REL
    if smoke:
        return runs / SMOKE_SUB, runs / SMOKE_SUB / 'report'
    return runs, REPO / OUT_REL


def note_derived(fid: str, path: Path, kind: str, expected: str | None = None) -> str:
    """Hash and record a frame-derived cache before it is opened; reserved and fold-locked frames are refused."""
    E3.assert_legal_pool_frame(fid)
    got = sha256_file(path)
    if expected is not None and got != expected:
        raise SystemExit(f'HARD STOP: {rel(path)} sha256 {got} != manifest {expected}')
    _DERIVED.append({'frame_id': fid, 'path': rel(path), 'kind': kind, 'sha256': got,
                     'verified_against_manifest': expected is not None})
    return got


# ================================================================================================ context ==
def build_context(args: argparse.Namespace) -> dict[str, Any]:
    """Split, the 9 reviewed frames, geometry, the shared gap plans and distractor sites (the RD-M2b step 0 / 1)."""
    M2B = frozen()
    M1, M2, G, FL = M2B.M1, M2B.M2, M2B.G, M2B.FL
    if args.data_root:
        want = Path(args.data_root).resolve()
        if want != (REPO / DATA_REL).resolve():
            relp = os.path.relpath(want, REPO)
            M1.DATA_REL = relp
            M2.DATA_REL = relp
            log(f'data root override: {relp}')
    sp = M1.verify_split()
    split = sp['split']
    log(f'split verified sha256={sp["sha256"]}')
    assert_protected_clean('start')
    baseline = E3.read_frozen_c2_baseline(REPO / M2B_SUMMARY)
    baseline['source'] = M2B_SUMMARY
    m2b_doc = json.loads((REPO / M2B_SUMMARY).read_text(encoding='utf-8'))
    if m2b_doc['split']['sha256'] != sp['sha256']:
        raise SystemExit('HARD STOP: summary_m2b.json was built on another split')
    M2B._STATE['selected_pi_u'] = m2b_doc['selected_pi_u']
    if baseline['pi_u'] != M2B._STATE['selected_pi_u']:
        raise SystemExit('HARD STOP: frozen C2 pi_u differs from selected_pi_u')
    G['split'] = split
    folds = split['tem_cv_folds']
    G['cv_frames'] = [f for k in sorted(folds) for f in folds[k]['val']]
    bg_manifest = json.loads((REPO / M1.BG_MANIFEST).read_text(encoding='utf-8'))
    frames = M1.load_frames(split, bg_manifest)
    G['frames'] = frames
    ctx_mp = mp.get_context('fork')
    with ctx_mp.Pool(min(args.workers, 9)) as pool:
        res = pool.map(M1._geom_worker, list(frames))
    G['geom'] = {fid: g for fid, g, _, _ in res}
    G['plans'] = {fid: p for fid, _, p, _ in res if fid != M2B.DET05}
    gap_plan_info = {fid: i for fid, _, _, i in res if i is not None}
    m1s = json.loads((REPO / M1_SUMMARY).read_text(encoding='utf-8'))
    if json.loads(json.dumps(gap_plan_info)) != m1s['gap_plan_info']:
        raise SystemExit('HARD STOP: gap-insertion plans differ from RD-M1 (shared plans required)')
    with ctx_mp.Pool(min(args.workers, 8)) as pool:
        G['distractors'] = dict(pool.map(M2._distractor_worker, G['cv_frames']))
    G['feats_gray'] = {f: FL.mad_normalize(frames[f]['img'], stats=frames[f]['norm_stats'])[None] for f in frames}
    n_gaps = sum(len(p) for p in G['plans'].values())
    log(f'frames, geometry, {n_gaps} shared gap plans and distractor sites ready')
    return {'args': args, 'M2B': M2B, 'split': split, 'split_sha': sp['sha256'], 'folds': folds,
            'baseline': baseline, 'n_gaps_inserted': n_gaps, 'pi_u': M2B._STATE['selected_pi_u']}


def read_ledger_block(ctx: Mapping[str, Any]) -> dict[str, Any]:
    """Observed frame reads of this process (images through the RD-M1 read ledger, caches through ``note_derived``)."""
    M1, split = ctx['M2B'].M1, ctx['split']
    opened = set(M1._OPENED_FRAMES) | {d['frame_id'] for d in _DERIVED}
    reserved = set(split['reserved_prospective_pool']['frames'])
    locked = set(split['fold_locked_unlabelled'])
    pool = set(split['rd_m2_unlabelled_pool']['frames'])
    reviewed = {f for v in split['tem_cv_folds'].values() for f in v['val']} | {ctx['M2B'].DET05}
    blk = {'frames_read': sorted(opened), 'n_frames_read': len(opened),
           'reserved_frames_read': sorted(opened & reserved), 'n_reserved_frames_read': len(opened & reserved),
           'fold_locked_unlabelled_read': sorted(opened & locked),
           'n_fold_locked_unlabelled_read': len(opened & locked),
           'reviewed_frames_read': sorted(opened & reviewed), 'pool_frames_read': sorted(opened & pool),
           'n_pool_frames_read': len(opened & pool), 'other_frames_read': sorted(opened - reviewed - pool),
           'image_payload_sha256_verified': sorted(M1._PAYLOAD_VERIFIED),
           'image_paths': {f: sorted(set(p)) for f, p in sorted(M1._OPENED_FRAMES.items())},
           'derived_caches': sorted(_DERIVED, key=lambda d: (d['frame_id'], d['path']))}
    if blk['n_reserved_frames_read'] or blk['n_fold_locked_unlabelled_read'] or blk['other_frames_read']:
        raise SystemExit(f'HARD STOP: prohibited frames were read: {blk["reserved_frames_read"]} '
                         f'{blk["fold_locked_unlabelled_read"]} {blk["other_frames_read"]}')
    if set(M1._OPENED_FRAMES) != set(M1._PAYLOAD_VERIFIED):
        raise SystemExit('HARD STOP: an opened frame image was not payload-verified')
    return blk


# ================================================================================================ evaluation ==
def threshold_prob(mode: str, fold: str, seeds: Sequence[int], fid: str) -> float:
    """``fixed_p05``: 0.5. ``fold_cal``: mean over ``seeds`` of each seed's own fold-``fold`` probability cutoff
    (one seed: that seed's cutoff; three seeds: the ``ens3`` mean probability cutoff)."""
    if mode == 'fixed_p05':
        return 0.5
    return float(np.mean([expit_scalar(_EV['thr'][(fold, s)][fid]) for s in seeds]))


def decide(members: np.ndarray, px: float, t: float, hyst: bool) -> np.ndarray:
    """Decision score map (``>= 0.5`` is the mask). ``hyst``: the pitch-routed rule; otherwise the plain cutoff."""
    mean = np.mean(members, axis=0, dtype=np.float32)
    if hyst or px <= E3.PITCH_ROUTE_NM:
        mask = E3.pitch_routed_ens3_mask(members, px, t)
    else:
        mask = mean >= t
    t_eff = E3.T_LO if (hyst and px > E3.PITCH_ROUTE_NM) else t
    return E3.decision_probability(mean, mask, t_eff)


def _rep_seeds(kind: str, rep: Any) -> list[int]:
    return [int(rep)] if kind == 'seed' else list(_EV['seeds'])


def _frame_job(key):
    kind, rep, mode, fold, fid, hyst = key
    M2B = frozen()
    G = M2B.G
    seeds = _rep_seeds(kind, rep)
    px = G['frames'][fid]['px']
    members = np.stack([sigmoid32(_EV['store'][(fold, s, fid)]) for s in seeds])
    d = decide(members, px, threshold_prob(mode, fold, seeds, fid), hyst)
    return key, {'row': M2B.M1._eval_frame(d, fid), 'fg': float(np.mean(d >= 0.5)),
                 'dist': None if fid == M2B.DET05 else M2B.M2.distractor_counts(d, fid)}


def _gap_job(key):
    kind, rep, mode, fold, fid, hyst = key
    M2B = frozen()
    seeds = _rep_seeds(kind, rep)
    px = M2B.G['frames'][fid]['px']
    t = threshold_prob(mode, fold, seeds, fid)
    n = len(M2B.G['plans'][fid])
    pre, post = [], []
    for i in range(n):
        pre.append(decide(np.stack([sigmoid32(_EV['crops'][(fold, s, fid)][0][i]) for s in seeds]), px, t, hyst))
        post.append(decide(np.stack([sigmoid32(_EV['crops'][(fold, s, fid)][1][i]) for s in seeds]), px, t, hyst))
    recs = M2B.M1._gap_records_from_crops(fid, pre, post)
    return key, [{**r, 'frame_id': fid, 'fold': fold, 'rep': str(rep)} for r in recs]


def exact_thresholds(M2B, cal_per_seed: Mapping[str, Any], store: Mapping[tuple, np.ndarray], seeds) -> dict:
    """Unrounded logit thresholds of the per-(seed, fold) ``fold_cal`` rules on fold ``k``'s validation frames + 05."""
    return {(k, s): M2B.fold_cal_thresholds({'per_seed': cal_per_seed}, store, k, s)
            for k in sorted(M2B.G['split']['tem_cv_folds']) for s in seeds}


def evaluate_variants(M2B, store: dict, crops: dict, thr: dict, seeds, workers: int, role: str) -> dict:
    """Every (variant, decision mode) record of one arm on the frozen evaluator (CPU only)."""
    G, M1, M2, DET05 = M2B.G, M2B.M1, M2B.M2, M2B.DET05
    folds = G['split']['tem_cv_folds']
    cv = G['cv_frames']
    px_of = {f: G['frames'][f]['px'] for f in G['frames']}
    _EV.update({'store': store, 'crops': crops, 'thr': thr, 'seeds': list(seeds)})

    def canon(kind, rep, mode, fold, fid, hyst):          # the hysteresis route only differs above 10 nm/px
        return (kind, rep, mode, fold, fid, bool(hyst and px_of[fid] > E3.PITCH_ROUTE_NM))

    reps = {'seed': list(seeds), 'ens3': ['ens3']}
    fkeys, gkeys = set(), set()
    for kind, rl in reps.items():
        for rep in rl:
            for mode in MODES:
                for fold in sorted(folds):
                    for hyst in (False, True):
                        for fid in list(folds[fold]['val']) + [DET05]:
                            fkeys.add(canon(kind, rep, mode, fold, fid, hyst))
                        for fid in folds[fold]['val']:
                            gkeys.add(canon(kind, rep, mode, fold, fid, hyst))
    ctx_mp = mp.get_context('fork')
    try:
        with ctx_mp.Pool(min(workers, len(fkeys))) as pool:
            fres = dict(pool.map(_frame_job, sorted(fkeys, key=str), chunksize=1))
        with ctx_mp.Pool(min(workers, len(gkeys))) as pool:
            gres = dict(pool.map(_gap_job, sorted(gkeys, key=str), chunksize=1))
    finally:
        for k in ('store', 'crops', 'thr', 'seeds'):
            _EV.pop(k, None)
    out: dict[str, dict] = {}
    for variant in VARIANTS:
        kind = 'seed' if variant.startswith('per_seed') else 'ens3'
        hyst = variant.endswith('hyst')
        out[variant] = {}
        for mode in MODES:
            rows_by, gaps_by, det05, dist, fg, fg05, recs05 = {}, {}, [], {}, {}, [], []
            for fold in sorted(folds):
                for rep in reps[kind]:
                    for fid in folds[fold]['val']:
                        r = fres[canon(kind, rep, mode, fold, fid, hyst)]
                        rows_by.setdefault(rep, {})[fid] = r['row']
                        fg.setdefault(rep, {})[fid] = r['fg']
                        dist.setdefault(str(rep), {})[fid] = r['dist']
                        gaps_by.setdefault(rep, []).extend(gres[canon(kind, rep, mode, fold, fid, hyst)])
                    r05 = fres[canon(kind, rep, mode, fold, DET05, hyst)]
                    det05.append(r05['row'])
                    fg05.append(r05['fg'])
                    h05 = r05['row']['headline']
                    recs05.append({'fold': fold, 'replicate': str(rep), 'f1_50nm': h05['centerline_f1_50nm'],
                                   'cldice': h05['cldice'], 'auc': h05['window_roc_auc_all'],
                                   'pred_fg_frac': r6(r05['fg'])})
            rec = M1.method_record(rows_by, gaps_by, role)
            rec['detection_stress_05'] = {
                'note': 'Os80_IIb_05 scored by every (fold, replicate) model or fold ensemble (mean); detection stress '
                        'only, never in any selection', **M1.frame_table({DET05: det05})[DET05],
                'pred_fg_frac': r6(np.mean(fg05)),
                'per_fold_replicate_f1_50nm': [d['headline']['centerline_f1_50nm'] for d in det05],
                'per_fold_replicate_records': recs05}
            if kind == 'seed':                           # each seed's mean over its 4 fold models
                rec['detection_stress_05']['per_seed_summary'] = {
                    str(sd): {**{k: M2B.EM.mean_of([r for r in recs05 if r['replicate'] == str(sd)], k)
                                 for k in ('f1_50nm', 'cldice', 'auc')},
                              'pred_fg_frac': r6(np.mean([r['pred_fg_frac'] for r in recs05
                                                          if r['replicate'] == str(sd)])),
                              'n_fold_models': sum(1 for r in recs05 if r['replicate'] == str(sd))}
                    for sd in reps[kind]}
            rec['distractor_fp'] = M2.summarize_distractors(dist)
            rec['distractor_fp_per_replicate'] = {rep: {k: v for k, v in M2.summarize_distractors({rep: d}).items()
                                                       if k.endswith('_pct')} for rep, d in dist.items()}
            rec['pred_fg_frac'] = {'macro_mean': r6(np.mean([np.mean([fg[s][f] for f in cv]) for s in fg]))}
            rec['gate_metrics'] = M2B.gate_metrics_of(rec, rows_by, fg)
            out[variant][mode] = rec
    return out


def compact(rec: Mapping[str, Any]) -> dict[str, Any]:
    """Report block of one (variant, mode) record."""
    c, d05 = rec['cohort_tem8'], rec['detection_stress_05']
    dist = rec['distractor_fp']
    per_rep = {}
    for rep, pc in rec['per_replicate_cohort'].items():
        gaps = [g for g in rec.get('gap_insertion_records', []) if str(g.get('rep')) == str(rep)]
        dr = rec['distractor_fp_per_replicate'].get(str(rep), {})
        per_rep[str(rep)] = {
            'cv_f1_50nm': pc.get('mean_centerline_f1_50nm'), 'cv_cldice': pc.get('mean_cldice'),
            'false_bridge_rate': pc.get('false_bridge_rate'), 'n_gaps_evaluable': pc.get('n_gaps_evaluable'),
            'n_gaps_inserted': pc.get('n_gaps_inserted'),
            'n_gaps_bridged_among_evaluable': sum(1 for g in gaps if g['evaluable'] and g['bridged']),
            'distractor_fp_pct': dr.get('distractor_fp_pct'), 'collagen_fp_pct': dr.get('collagen_fp_pct')}
    return {'cv_f1_50nm': c.get('mean_centerline_f1_50nm'), 'cv_f1_25nm': c.get('mean_centerline_f1_25nm'),
            'cv_cldice': c.get('mean_cldice'), 'cv_window_roc_auc_all': c.get('mean_window_roc_auc_all'),
            'false_bridge_rate': c.get('false_bridge_rate'), 'n_gaps_evaluable': c.get('n_gaps_evaluable'),
            'n_gaps_inserted': c.get('n_gaps_inserted'), 'gap_recall': c.get('gap_recall'),
            'distractor_fp_pct': dist.get('distractor_fp_pct'), 'collagen_fp_pct': dist.get('collagen_fp_pct'),
            'membrane_fp_pct': dist.get('membrane_fp_pct'), 'pred_fg_frac': rec['pred_fg_frac']['macro_mean'],
            'n_replicates': c.get('n_replicates'), 'per_replicate': per_rep,
            'max_single_replicate_fbr': max([v['false_bridge_rate'] for v in per_rep.values()
                                             if v['false_bridge_rate'] is not None], default=None),
            'per_frame_f1_50nm': {f: v['headline']['centerline_f1_50nm'] for f, v in rec['per_frame'].items()},
            'os80_iib_05': {'f1_50nm': d05['headline']['centerline_f1_50nm'], 'cldice': d05['headline']['cldice'],
                            'auc': d05['headline']['window_roc_auc_all'], 'pred_fg_frac': d05['pred_fg_frac'],
                            'precision_50nm': d05['diagnostics'].get('centerline_prec_50nm'),
                            'recall_50nm': d05['diagnostics'].get('centerline_rec_50nm'),
                            'n_replicates': d05['n_replicates'], 'px_nm': d05['px_nm'],
                            'per_fold_replicate_f1_50nm': d05['per_fold_replicate_f1_50nm'],
                            'per_fold_replicate_records': d05['per_fold_replicate_records'],
                            **({'per_seed_summary': d05['per_seed_summary']} if 'per_seed_summary' in d05 else {})}}


def gate_inputs(block: Mapping[str, Any]) -> dict[str, Any]:
    return {k: block.get(k) for k in ('cv_f1_50nm', 'distractor_fp_pct', 'false_bridge_rate', 'n_gaps_evaluable')}


def gate_for(variants: Mapping[str, Any], baseline: Mapping[str, Any]) -> dict[str, Any]:
    b = baseline['modes'][GATE_MODE]
    per_seed, cand = variants['per_seed_hyst'][GATE_MODE], variants[GATE_CANDIDATE][GATE_MODE]
    per_seed_fbr = {str(s): pc.get('false_bridge_rate') for s, pc in per_seed['per_replicate'].items()}
    baseline_per_seed_fbr = {str(s): pb.get('false_bridge_rate') for s, pb in b['per_seed'].items()}
    g = E3.evaluate_promotion_gate(per_seed=gate_inputs(per_seed), ens3=gate_inputs(cand),
                                   det05_f1_candidate=cand['os80_iib_05']['f1_50nm'],
                                   baseline_cv_f1=b['cv_f1_50nm'], baseline_det05_f1=b['det05_f1_50nm'],
                                   per_seed_fbr=per_seed_fbr, baseline_per_seed_fbr=baseline_per_seed_fbr)
    g.update({'definition': GATE_DEFINITION, 'decision_mode': GATE_MODE, 'candidate_variant': GATE_CANDIDATE,
              'per_seed_inputs': gate_inputs(per_seed), 'ens3_inputs': gate_inputs(cand),
              'per_seed_fbr_inputs': per_seed_fbr, 'baseline_per_seed_fbr_inputs': baseline_per_seed_fbr,
              'single_seed_bridging_rule': 'gate term per_seed_zero_bridging_regression: each seed\'s fold_cal FBR '
                                           '(per_seed_hyst = per_seed_raw on the CV frames) <= the same seed\'s '
                                           'frozen-baseline FBR read from summary_m2b.json',
              'strict_every_single_seed_fbr_le_0.05_note': 'secondary diagnostic only (an absolute per-seed ceiling '
                                                           'is not the pre-registered condition; the frozen '
                                                           'baseline itself does not meet it)',
              'strict_every_single_seed_fbr_le_0.05': bool(
                  per_seed['max_single_replicate_fbr'] is not None
                  and per_seed['max_single_replicate_fbr'] <= E3.GATE['fbr_max']),
              'diagnostic_gains_by_variant': {
                  v: {'cv_f1_gain': r6(variants[v][GATE_MODE]['cv_f1_50nm'] - b['cv_f1_50nm']),
                      'det05_f1_gain': r6(variants[v][GATE_MODE]['os80_iib_05']['f1_50nm'] - b['det05_f1_50nm'])}
                  for v in VARIANTS}})
    return g


def parity_with_committed(ev: Mapping[str, Any], baseline: Mapping[str, Any]) -> dict[str, Any]:
    """E3.0: the re-scored frozen per-seed C2 record against the values of the committed summary (4 decimals)."""
    rows, ok = {}, True
    for mode in MODES:
        b = baseline['modes'][mode]
        c, d05, dist = ev[mode]['cohort_tem8'], ev[mode]['detection_stress_05'], ev[mode]['distractor_fp']
        pairs = {'cv_f1_50nm': (c['mean_centerline_f1_50nm'], b['cv_f1_50nm']),
                 'cv_cldice': (c['mean_cldice'], b['cv_cldice']),
                 'false_bridge_rate': (c['false_bridge_rate'], b['false_bridge_rate']),
                 'n_gaps_evaluable': (c['n_gaps_evaluable'], b['n_gaps_evaluable']),
                 'distractor_fp_pct': (dist['distractor_fp_pct'], b['distractor_fp_pct']),
                 'collagen_fp_pct': (dist['collagen_fp_pct'], b['collagen_fp_pct']),
                 'det05_f1_50nm': (d05['headline']['centerline_f1_50nm'], b['det05_f1_50nm']),
                 'det05_cldice': (d05['headline']['cldice'], b['det05_cldice']),
                 'det05_auc': (d05['headline']['window_roc_auc_all'], b['det05_auc']),
                 'det05_pred_fg_frac': (d05['pred_fg_frac'], b['det05_pred_fg_frac'])}
        for s, pb in b['per_seed'].items():
            pc = ev[mode]['per_replicate_cohort'][str(s)]
            pairs[f'seed_{s}_cv_f1_50nm'] = (pc['mean_centerline_f1_50nm'], pb['cv_f1_50nm'])
            pairs[f'seed_{s}_false_bridge_rate'] = (pc['false_bridge_rate'], pb['false_bridge_rate'])
            pairs[f'seed_{s}_n_gaps_evaluable'] = (pc['n_gaps_evaluable'], pb['n_gaps_evaluable'])
        rows[mode] = {}
        for k, (got, want) in pairs.items():
            same = (got is None and want is None) or (got is not None and want is not None
                                                      and abs(float(got) - float(want)) <= PARITY_TOL)
            rows[mode][k] = {'rescored': got, 'committed': want, 'match': bool(same)}
            ok &= bool(same)
    return {'passed': bool(ok), 'tolerance': PARITY_TOL, 'committed_source': M2B_SUMMARY, 'rows': rows}


def self_consistency(variants_full: Mapping[str, Any], ev: Mapping[str, Any]) -> dict[str, Any]:
    """The ``per_seed_raw`` record of this runner against the frozen ``evaluate_store`` record of the same logits."""
    worst = 0.0
    for mode in MODES:
        a, b = variants_full['per_seed_raw'][mode]['gate_metrics'], ev[mode]['gate_metrics']
        for k in a:
            if a[k] is None or b[k] is None:
                if a[k] != b[k]:
                    worst = float('inf')
                continue
            worst = max(worst, abs(float(a[k]) - float(b[k])))
    return {'max_abs_gate_metric_diff_vs_frozen_evaluate_store': worst, 'passed': bool(worst <= PARITY_TOL)}


def score_arm(ctx: Mapping[str, Any], step: str, store: dict, crops: dict, train_store: dict, seeds,
              runs_dir: Path) -> dict[str, Any]:
    """Frozen ``evaluate_store`` (per-seed record + zero-leakage ``fold_cal`` rules), then every E3 variant."""
    M2B, arm, workers = ctx['M2B'], ARM_OF[step], ctx['args'].workers
    t0 = time.time()
    ev = M2B.evaluate_store(arm, store, crops, train_store, workers)
    M2B.drop_eval_state()
    cal = ev['calibration']['per_seed']
    rules = {s: {k: dict(v['rule']) for k, v in f.items()} for s, f in cal.items()}
    out: dict[str, Any] = {'fold_cal_rules': {s: {k: v['name'] for k, v in f.items()} for s, f in rules.items()},
                           'n_infeasible_folds': ev['calibration']['n_infeasible_folds']}
    if step == 'e30':
        committed = ctx['baseline']['fold_cal_rules']
        if len(seeds) == len(SEEDS) and rules != committed:
            raise SystemExit('HARD STOP: recomputed fold_cal rules of the frozen C2 differ from summary_m2b.json')
        out['fold_cal_rules_equal_committed'] = rules == committed
        out['parity_per_seed_vs_committed'] = (parity_with_committed(ev, ctx['baseline'])
                                               if len(seeds) == len(SEEDS) else {'passed': None, 'note': 'smoke'})
    thr = exact_thresholds(M2B, cal, store, seeds)
    full = evaluate_variants(M2B, store, crops, thr, seeds, workers, M2B.arm_spec(arm)['role'])
    out['self_consistency'] = self_consistency(full, ev)
    if not out['self_consistency']['passed']:
        raise SystemExit(f'HARD STOP: per_seed_raw differs from the frozen evaluator: {out["self_consistency"]}')
    out['variants'] = {v: {m: compact(full[v][m]) for m in MODES} for v in VARIANTS}
    out['ens3_threshold_prob'] = {
        k: {'fold_cal_mean_prob_cutoff': r6(np.mean([expit_scalar(thr[(k, s)][ctx['M2B'].DET05]) for s in seeds])),
            'per_seed_prob_cutoff': {str(s): r6(expit_scalar(thr[(k, s)][ctx['M2B'].DET05])) for s in seeds}}
        for k in sorted(ctx['folds'])}
    out['promotion_gate'] = gate_for(out['variants'], ctx['baseline'])
    out['eval_cpu_wall_s'] = round(time.time() - t0, 1)
    write_json(runs_dir / 'eval' / f'full_{step}_{arm}.json', json_safe({'frozen_evaluate_store': ev, 'variants': full}))
    return out


# ================================================================================================ GPU ledger ==
def update_gpu_ledger(key: str, delta_parts: Mapping[str, float], extra: Mapping[str, Any]) -> dict[str, Any]:
    """Additive DEC-41e ledger: only entry ``key`` is rewritten (cumulative over attempts) under an exclusive lock;
    every other entry is kept as found. The frozen RD-M0..M4 ledger is never opened for writing."""
    path = REPO / LEDGER_REL
    lock = path.with_suffix('.lock')
    with lock.open('w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        led = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {
            'schema': 'dec41e_gpu_ledger_v1', 'decision': 'DEC-41e', 'entries': {},
            'note': 'additive ledger of the DEC-41e extension; runs/1_11_rd/gpu_budget_ledger.json stays frozen'}
        entries = led.setdefault('entries', {})
        old = entries.get(key) or {}
        merged = dict(old.get('parts_s') or {})
        for k, v in delta_parts.items():
            merged[k] = round(float(merged.get(k, 0.0)) + float(v), 2)
        gpu_s = float(sum(v for k, v in merged.items() if k.startswith('gpu_')))
        entries[key] = {**old, **dict(extra), 'parts_s': dict(sorted(merged.items())),
                        'gpu_wall_s': round(gpu_s, 2), 'gpu_hours': round(gpu_s / 3600.0, 4),
                        'measure': 'gpu_* parts: torch.cuda.synchronize()-bracketed wall time of training + '
                                   'inference on a GPU shared with other jobs (smoke runs included); cpu_* parts: '
                                   'CPU wall time; cumulative over every attempt', 'updated_jst': now_jst()}
        led['total_gpu_hours'] = round(sum(float(e.get('gpu_hours') or 0.0) for e in entries.values()), 4)
        path.write_text(json.dumps(led, indent=1, ensure_ascii=True) + '\n', encoding='utf-8')
        fcntl.flock(lk, fcntl.LOCK_UN)
    return led


# ================================================================================================ training ==
def verify_frozen_bn(M2B, device) -> dict[str, Any]:
    """``_FrozenBNStats`` on a throw-away segmenter: a train-mode forward inside the context leaves every
    ``BatchNorm2d`` running mean / variance bit-identical; the same forward outside it changes them (control)."""
    import torch
    import torch.nn as nn

    torch.manual_seed(0)
    model = M2B.VL.Dinov2LoRASegmenter(stem_in_channels=1, backbone=copy.deepcopy(M2B.G['dinov2_pristine'])).to(device)
    model.train()
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    if not bns:
        raise SystemExit('HARD STOP: the segmenter has no BatchNorm2d module to freeze')
    x = torch.randn(1, 1, M2B.VL.PATCH_PX, M2B.VL.PATCH_PX, device=device)

    def snap():
        return [(m.running_mean.clone(), m.running_var.clone()) for m in bns]

    before = snap()
    with torch.no_grad(), M2B._FrozenBNStats(model), M2B._autocast(device):
        model(x)
    frozen_same = all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) for a, b in zip(before, snap()))
    momenta_restored = all(m.momentum not in (0, 0.0) for m in bns)
    with torch.no_grad(), M2B._autocast(device):
        model(x)
    control_changed = any(not torch.equal(a[0], b[0]) for a, b in zip(before, snap()))
    out = {'n_batchnorm2d': len(bns), 'running_stats_unchanged_inside_frozen_null_forward': bool(frozen_same),
           'momentum_restored_after_context': bool(momenta_restored),
           'control_forward_outside_context_changes_stats': bool(control_changed)}
    if not (frozen_same and momenta_restored and control_changed):
        raise SystemExit(f'HARD STOP: _FrozenBNStats verification failed: {out}')
    del model
    return out


def train_one(M2B, arm: str, fold_idx: int, seed: int, sampler, device, updates: int):
    """The frozen ``train_vfm`` loop (same model, optimiser, schedule, gradient clip and
    ``vfm_accumulate_update``: 2 x 4 real patches + 1 contrast-null forward with frozen BN statistics and
    ``w_null = 0.10``) with an injected sampler."""
    import torch
    VL, VT = M2B.VL, M2B.VFM_TRAIN
    pi_u = M2B.resolve_pi_u(arm)
    torch.manual_seed(seed)
    model = VL.Dinov2LoRASegmenter(stem_in_channels=1, backbone=copy.deepcopy(M2B.G['dinov2_pristine'])).to(device)
    params = model.trainable_parameters()
    opt = torch.optim.AdamW(params, lr=VT['lr'], weight_decay=VT['weight_decay'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=updates, eta_min=VT['lr_min'])
    mb, acc = VT['micro_batch'], VT['grad_accum']
    stats: dict = {}
    model.train()
    for _ in range(updates):
        opt.zero_grad(set_to_none=True)
        r = M2B.vfm_accumulate_update(model, sampler, arm, pi_u, device, mb, acc, True)
        if not r['ok']:
            stats['nonfinite'] = stats.get('nonfinite', 0) + 1
            opt.zero_grad(set_to_none=True)
            sched.step()
            continue
        torch.nn.utils.clip_grad_norm_(params, VT['grad_clip'])
        opt.step()
        sched.step()
        M2B._track(stats, r['loss'], r['comps'], r['n_defit_micro'], r['n_micro'])
    return model, M2B._train_info(stats, updates)


def _pseudo_job(key):
    fold, fid = key
    p = _EV['pool'][fid]
    mean_p, std_p = E3.load_fold_teacher(_EV['teacher_dir'] / f'{fid}.npz', fold, fid, _EV['pool_ids'])
    tgt, fg, rec = E3.build_fold_safe_pseudo_target(mean_p, std_p, p['img'], p['px'])
    return key, tgt, fg, rec


def prepare_pool(ctx: dict[str, Any]) -> dict[str, Any]:
    """Pool images (through the read ledger, payload SHA-256 verified) and the fold-safe pseudo targets (CPU)."""
    M2B, split, args = ctx['M2B'], ctx['split'], ctx['args']
    M2, VL, FL = M2B.M2, M2B.VL, M2B.FL
    from mic_agent.bm_1_11 import semisup as SS
    pool_ids = sorted(split['rd_m2_unlabelled_pool']['frames'])
    man = json.loads((REPO / E2_RUN / 'infer_manifest.json').read_text(encoding='utf-8'))['pool26']
    teacher_dir = REPO / E2_RUN / 'pool26_logits'
    per_fold_ids = {k: SS.fold_pseudo_frames(split, k) for k in sorted(ctx['folds'])}
    if args.smoke:
        per_fold_ids = {k: v[:3] for k, v in per_fold_ids.items()}
    used = sorted({f for v in per_fold_ids.values() for f in v})
    for k, ids in per_fold_ids.items():
        alloc = {m for g in split['rd_m2_unlabelled_pool']['groups'] if g['allocated_fold'] == k for m in g['members']}
        if set(ids) & alloc or not set(ids) <= set(pool_ids):
            raise SystemExit(f'HARD STOP: fold {k} pseudo frames break the frozen split allocation')
    for fid in used:
        E3.assert_legal_pool_frame(fid, pool_ids)
    pool = M2.read_pool_frames(split, used)                # RD-M1 read ledger; payload SHA-256 verified before decode
    for fid in used:
        note_derived(fid, teacher_dir / f'{fid}.npz', 'E2 fold-safe teacher cache (fold_Fk_mean_p / fold_Fk_std_p)',
                     expected=man[fid]['sha256'])
    jobs = [(k, fid) for k, ids in per_fold_ids.items() for fid in ids]
    _EV.update({'pool': pool, 'teacher_dir': teacher_dir, 'pool_ids': pool_ids})
    try:
        with mp.get_context('fork').Pool(min(args.workers, len(jobs))) as p:
            res = p.map(_pseudo_job, jobs, chunksize=1)
    finally:
        for k in ('pool', 'teacher_dir', 'pool_ids'):
            _EV.pop(k, None)
    targets_by = {key: (tgt, fg) for key, tgt, fg, _ in res}
    records = {k: {} for k in per_fold_ids}
    for (k, fid), _, _, rec in res:
        records[k][fid] = rec
    x5 = {fid: VL.resample_image(FL.mad_normalize(pool[fid]['img'], stats=pool[fid]['norm_stats'])[None],
                                 pool[fid]['px']) for fid in used}
    log(f'pool: {len(used)} frames read, {len(jobs)} fold-safe pseudo targets built')
    return {'pool': pool, 'x5': x5, 'targets': targets_by, 'records': records, 'per_fold_ids': per_fold_ids,
            'pool_ids': pool_ids, 'teacher_keys': {k: list(E3.fold_teacher_keys(k)) for k in per_fold_ids}}


def fold_pool_data(M2B, pp: Mapping[str, Any], fold: str) -> tuple[dict, list[str]]:
    """Fold ``fold``'s pool training dict on the 5.510343 nm/px grid; frames without any pseudo core are left out."""
    VL = M2B.VL
    data, ids = {}, []
    for fid in pp['per_fold_ids'][fold]:
        tgt, fg = pp['targets'][(fold, fid)]
        if not (tgt == 1).any():
            continue
        px = pp['pool'][fid]['px']
        data[fid] = {'x': pp['x5'][fid], 'tgt': VL.resample_labels(tgt, px),
                     'brush': VL.resample_labels(fg.astype(np.uint8), px).astype(bool),
                     'dense0': VL.resample_labels(M2B.dense0_target(tgt, fg), px), 'px': px,
                     'stats': pp['pool'][fid]['norm_stats'], 'raw': None, 'ori': None}
        if not (data[fid]['tgt'] == 1).any():
            del data[fid]
            continue
        ids.append(fid)
    return data, ids


def past_launch_cutoff(cutoff: str) -> bool:
    return bool(cutoff) and now_jst()[:16] >= cutoff


def run_training_step(ctx: dict[str, Any], step: str, runs_dir: Path) -> dict[str, Any]:
    """Train + infer the 12 models of ``step`` (``F0..F3`` x seeds); returns the logit stores and the run record."""
    import torch
    M2B, args, arm = ctx['M2B'], ctx['args'], ARM_OF[step]
    G, VL, VT = M2B.G, M2B.VL, M2B.VFM_TRAIN
    seeds = (42,) if args.smoke else SEEDS
    updates = 3 if args.smoke else VT['updates']
    if not torch.cuda.is_available():
        raise SystemExit('HARD STOP: no CUDA device')
    device = torch.device('cuda')
    free_b, total_b = torch.cuda.mem_get_info()
    free_gib = free_b / 2 ** 30
    log(f'{arm}: GPU {torch.cuda.get_device_name(0)}, free VRAM {free_gib:.1f} of {total_b / 2 ** 30:.1f} GiB')
    if free_gib < MIN_FREE_VRAM_GIB:
        raise SystemExit(f'HARD STOP: only {free_gib:.1f} GiB VRAM free (< {MIN_FREE_VRAM_GIB})')
    if 'dinov2_pristine' not in G:
        G['dinov2_pristine'] = VL.load_dinov2_base()
    bn = verify_frozen_bn(M2B, device)
    log(f'_FrozenBNStats verified on {bn["n_batchnorm2d"]} BatchNorm2d modules')
    pp = prepare_pool(ctx) if step == 'e32' else None
    clock = M2B.GpuClock(STEP_GPU_CAP_H)
    part = f'gpu_{"smoke_" if args.smoke else ""}train_infer_{arm}'
    ledger_extra = {'device': torch.cuda.get_device_name(0), 'arm': arm, 'colab_cu': 0.0,
                    'where': 'local GPU shared with another job (no Colab runtime started)',
                    'micro_batch': VT['micro_batch'], 'updates': VT['updates']}
    folds = ctx['folds']
    store, crops, train_store, info = {}, {}, {}, {}
    status, reason = 'COMPLETED', None
    partial_dir = runs_dir / 'partial' / arm
    peak_gib = 0.0
    pool_used: dict[str, list[str]] = {}
    try:
        for fi, fold in enumerate(sorted(folds)):
            train_ids = M2B.fold_train_ids(fold)
            data = M2B.build_train_data('vfm', 'gray', train_ids)
            pool_sampler = None
            if pp is not None:
                pdata, pids = fold_pool_data(M2B, pp, fold)
                pool_used[fold] = pids
                if not pids:
                    raise SystemExit(f'HARD STOP: fold {fold} has no pool frame with a pseudo core')
                pool_sampler = M2B.Sampler(pdata, pids, VT['patch_size'], VT['sampling'],
                                           np.random.default_rng([0, fi, 41, 1]), 'gray', 'vfm')
            for seed in seeds:
                tag = f'{fold}_s{seed}'
                pfile, ck = partial_dir / f'{tag}.npz', runs_dir / 'ckpt' / arm / f'{tag}.pt'
                tfile = runs_dir / 'train_oof' / arm / f'{tag}.npz'
                meta = runs_dir / 'partial' / arm / f'{tag}.json'
                if args.resume and pfile.is_file() and tfile.is_file() and meta.is_file():
                    z = np.load(pfile)
                    val = list(folds[fold]['val'])
                    for fid in val + [M2B.DET05]:
                        store[(fold, seed, fid)] = z[f'logit__{fid}'].astype(np.float32)
                    for fid in val:
                        n = len(G['plans'][fid])
                        crops[(fold, seed, fid)] = ([z[f'pre__{fid}__{i}'] for i in range(n)],
                                                    [z[f'post__{fid}__{i}'] for i in range(n)])
                    t = np.load(tfile)
                    for fid in train_ids:
                        train_store[(fold, seed, fid)] = t[fid].astype(np.float32)
                    info[tag] = {**json.loads(meta.read_text(encoding='utf-8')), 'resumed_from_partial': True}
                    log(f'  {arm} {tag}: resumed from saved logits')
                    continue
                if not args.smoke and past_launch_cutoff(args.no_launch_after):
                    status, reason = 'ABORTED_DEADLINE', f'no new model after {args.no_launch_after} JST (DEC-41e)'
                    raise _StopTraining
                if not clock.fits('vfm', 1):
                    status, reason = 'ABORTED_BUDGET', f'next model would exceed {STEP_GPU_CAP_H} GPU-h'
                    raise _StopTraining
                base = M2B.Sampler(data, train_ids, VT['patch_size'], VT['sampling'],
                                   np.random.default_rng([seed, fi, 41]), 'gray', 'vfm')
                inner, mixed = base, None
                if pool_sampler is not None:
                    pool_sampler.rng = np.random.default_rng([seed, fi, 41, 1])
                    mixed = E3.MixedSampler(base, pool_sampler, np.random.default_rng([seed, fi, 41, 2]),
                                            args.pool_fraction)
                    inner = mixed
                sampler = E3.ScaleDegradeSampler(inner, VL.TARGET_PX_NM, np.random.default_rng([seed, fi, 41, 3]),
                                                 lowmag_prob=args.lowmag_prob)
                torch.cuda.reset_peak_memory_stats()
                with clock.section(part) as sec:
                    model, tinfo = train_one(M2B, arm, fi, seed, sampler, device, updates)
                    logits, cr, tl = M2B.infer_model(arm, model, fold, device)
                clock.est['vfm'] = max(clock.est['vfm'] if info else 0.0, sec.dt)
                peak_gib = max(peak_gib, torch.cuda.max_memory_allocated() / 2 ** 30)
                ck.parent.mkdir(parents=True, exist_ok=True)
                torch.save({'state_dict': M2B.trainable_state(model), 'arm': arm, 'fold': fold, 'seed': seed,
                            'train_frames': train_ids, 'pool_frames': pool_used.get(fold), 'family': 'vfm',
                            'input': 'gray', 'pi_u': M2B.resolve_pi_u(arm), 'vfm': VL.vfm_provenance(),
                            'lowmag_prob': args.lowmag_prob, 'lowmag_pitches_nm': list(E3.LOWMAG_PITCHES_NM),
                            'note': 'LoRA + stem + decoder (+ BN buffers) only; the frozen dinov2-base weights come '
                                    'from the pinned local cache'}, ck)
                M2B._keep_model(arm, fold, seed, logits, cr, tl, store, crops, train_store, runs_dir)
                arrs = {f'logit__{fid}': z for fid, z in logits.items()}
                for fid, (pre, post) in cr.items():
                    for i, (a, b) in enumerate(zip(pre, post)):
                        arrs[f'pre__{fid}__{i}'], arrs[f'post__{fid}__{i}'] = a, b
                partial_dir.mkdir(parents=True, exist_ok=True)
                np.savez(pfile, **{k: np.asarray(v, np.float32) for k, v in arrs.items()})
                info[tag] = {**tinfo, 'gpu_wall_s': round(sec.dt, 2), 'train_frames': train_ids,
                             'scale_degradation': sampler.stats(), **({'mixing': mixed.stats()} if mixed else {})}
                write_json(meta, info[tag])
                update_gpu_ledger(LEDGER_KEY[step], {part: sec.dt}, ledger_extra)
                log(f'  {arm} {tag}: {sec.dt:.1f}s loss {tinfo["loss_first10"]} -> {tinfo["loss_last10"]} defit '
                    f'{tinfo.get("n_defit_steps")} degraded {sampler.n_degraded}/{sampler.n_patches} | step GPU '
                    f'{clock.hours:.3f} h')
                del model
                torch.cuda.empty_cache()
            del data
    except _StopTraining:
        log(f'{arm}: {status} ({reason})')
    finally:
        if store:
            M2B.save_logits(arm, store, crops, runs_dir)
    run = {'status': status, 'reason': reason, 'arm': arm, 'seeds': list(seeds), 'updates': updates,
           'n_models_done': len(info), 'n_models_planned': len(folds) * len(seeds), 'train_info': info,
           'gpu_wall_s': round(clock.s, 1), 'gpu_hours': round(clock.hours, 4),
           'gpu_note': 'wall time on a GPU shared with another job; this attempt only (the ledger is cumulative)',
           'device': torch.cuda.get_device_name(0), 'torch': torch.__version__,
           'free_vram_gib_at_start': round(free_gib, 2), 'peak_vram_allocated_gib': round(peak_gib, 2),
           'frozen_bn_verification': bn, 'pi_u': M2B.resolve_pi_u(arm), 'lowmag_prob': args.lowmag_prob,
           'lowmag_pitches_nm': list(E3.LOWMAG_PITCHES_NM), 'native_px_nm_of_training_grid': VL.TARGET_PX_NM,
           'pool_fraction': args.pool_fraction if step == 'e32' else None, 'vfm': VL.vfm_provenance(),
           'protocol': {k: VT[k] for k in ('patch_size', 'micro_batch', 'grad_accum', 'effective_batch', 'updates',
                                           'lr', 'weight_decay', 'lr_min', 'optimizer', 'schedule', 'amp',
                                           'grad_clip', 'sampling', 'update_composition')},
           'loss': {**{k: M2B.LOSS[k] for k in M2B.LOSS}, 'pi_u': M2B.resolve_pi_u(arm)},
           'forbidden_modules_absent': {m: m not in sys.modules for m in
                                        ('timm', 'peft', 'ultralytics', 'bm3d', 'sam2')}}
    if pp is not None:
        run['pseudo_labels'] = {
            'teacher_keys_by_fold': pp['teacher_keys'], 'frames_by_fold': pp['per_fold_ids'],
            'frames_with_pseudo_core_by_fold': pool_used, 'records': pp['records'],
            'n_pool_frames_by_fold': {k: len(v) for k, v in pp['per_fold_ids'].items()},
            'rule': {'p_min': E3.PSEUDO_P_MIN, 'std_max': E3.PSEUDO_STD_MAX, 'bg_p_max': E3.PSEUDO_BG_P_MAX,
                     'bg_min_dist_nm': E3.PSEUDO_BG_MIN_DIST_NM, 'low_mag_hysteresis': {
                         't_lo': E3.T_LO, 't_hi': E3.T_HI, 'min_skeleton_len_nm': E3.MIN_SKELETON_LEN_NM,
                         'applies_above_nm_per_px': E3.PITCH_ROUTE_NM}},
            'fold_allocation_note': 'fold k uses the rd_m2_unlabelled_pool frames whose allocated_fold != k (the '
                                    'frozen split rule; semisup.fold_pseudo_frames): a subset of the 26 legal pool '
                                    'frames, never a fold-locked or reserved frame'}
    return {'run': run, 'store': store, 'crops': crops, 'train_store': train_store, 'seeds': seeds}


# ================================================================================================ steps ==
def load_frozen_c2(ctx: Mapping[str, Any], seeds) -> tuple[dict, dict, dict]:
    """Saved frozen C2 logits (read only). Every opened cache is hashed into the read ledger first."""
    M2B = ctx['M2B']
    base = REPO / M2B_RUNS
    for fid in M2B.G['cv_frames'] + [M2B.DET05]:
        note_derived(fid, base / 'oof' / BASE_ARM / f'{fid}.npz', 'frozen C2 OOF float32 logits')
    for fid in M2B.G['cv_frames']:
        note_derived(fid, base / 'crops' / BASE_ARM / f'{fid}.npz', 'frozen C2 gap-crop logits')
    return M2B.load_logits(BASE_ARM, base, seeds)


def saved_run_record(runs_dir: Path, step: str) -> dict[str, Any]:
    """Run record of a trained step for ``--eval-only``: the saved step file, else the record written right after
    training, else a minimal record rebuilt from the per-model metadata files (no number is invented)."""
    for name in (f'step_{step}.json', f'run_{step}.json'):
        p = runs_dir / 'eval' / name
        if p.is_file():
            doc = json.loads(p.read_text(encoding='utf-8'))
            return doc['run'] if name.startswith('step_') else doc
    arm = ARM_OF[step]
    info = {m.stem: json.loads(m.read_text(encoding='utf-8'))
            for m in sorted((runs_dir / 'partial' / arm).glob('*.json'))}
    seeds = [s for s in SEEDS if any(t.endswith(f'_s{s}') for t in info)]
    planned = len(E3.FOLDS) * len(seeds)
    gpu_s = sum(float(v.get('gpu_wall_s') or 0.0) for v in info.values())
    return {'status': 'COMPLETED' if info and len(info) == planned else 'INCOMPLETE', 'reason': None, 'arm': arm,
            'seeds': seeds, 'n_models_done': len(info), 'n_models_planned': planned, 'train_info': info,
            'updates': next(iter(info.values()))['steps'] if info else None, 'gpu_wall_s': round(gpu_s, 1),
            'gpu_hours': round(gpu_s / 3600.0, 4), 'rebuilt_from_per_model_metadata': True}


def run_step(ctx: dict[str, Any], step: str, runs_dir: Path) -> dict[str, Any]:
    M2B, args = ctx['M2B'], ctx['args']
    t0 = time.time()
    blk: dict[str, Any] = {'step': step, 'ledger_key': LEDGER_KEY[step], 'arm': ARM_OF[step], 'smoke': bool(args.smoke),
                           'started_jst': now_jst(), 'command': command_string(ctx['argv'])}
    step_file = runs_dir / 'eval' / f'step_{step}.json'
    prior = (json.loads(step_file.read_text(encoding='utf-8'))
             if args.eval_only and step_file.is_file() else None)       # read once, before anything is overwritten
    if step == 'e30':
        if args.eval_only and prior is None:
            raise SystemExit('--step e30 --eval-only re-scores an existing E3.0 record; run --step e30 first')
        seeds = (42,) if args.smoke else SEEDS
        store, crops, tstore = load_frozen_c2(ctx, seeds)
        blk['run'] = {'status': 'COMPLETED', 'gpu_hours': 0.0, 'seeds': list(seeds),
                      'source_logits': f'{M2B_RUNS}/oof/{BASE_ARM} (read only)', 'training': None}
        if prior is not None:
            blk['run'] = {**prior['run'], 'rescored_eval_only_jst': now_jst()}
    elif args.eval_only:
        run = saved_run_record(runs_dir, step)
        seeds = tuple(run['seeds'])
        if run['status'] == 'COMPLETED':
            for fid in M2B.G['cv_frames'] + [M2B.DET05]:
                note_derived(fid, runs_dir / 'oof' / ARM_OF[step] / f'{fid}.npz', f'{ARM_OF[step]} OOF float32 logits')
            for fid in M2B.G['cv_frames']:
                note_derived(fid, runs_dir / 'crops' / ARM_OF[step] / f'{fid}.npz', f'{ARM_OF[step]} gap-crop logits')
        store, crops, tstore = ({}, {}, {}) if run['status'] != 'COMPLETED' else M2B.load_logits(
            ARM_OF[step], runs_dir, seeds)
        blk['run'] = {**run, 'rescored_eval_only_jst': now_jst()}
    else:
        tr = run_training_step(ctx, step, runs_dir)
        store, crops, tstore, seeds = tr['store'], tr['crops'], tr['train_store'], tr['seeds']
        blk['run'] = tr['run']
        write_json(runs_dir / 'eval' / f'run_{step}.json', json_safe(tr['run']))     # kept even if scoring fails
    blk['seeds'] = list(seeds)
    if blk['run']['status'] == 'COMPLETED':
        blk.update(score_arm(ctx, step, store, crops, tstore, seeds, runs_dir))
        blk['promotion_gate_passed'] = blk['promotion_gate']['promotion_gate_passed']
        blk['status'] = blk['promotion_gate']['status'] if not args.smoke else 'SMOKE_ONLY_NOT_A_RESULT'
    else:
        blk.update({'promotion_gate_passed': False, 'status': f'INCOMPLETE_{blk["run"]["status"]}',
                    'promotion_gate': None, 'variants': None})
    blk['read_ledger'] = read_ledger_block(ctx)
    blk['n_reserved_frames_read'] = blk['read_ledger']['n_reserved_frames_read']
    blk['finished_jst'] = now_jst()
    blk['wall_s'] = round(time.time() - t0, 1)
    blk['sources_sha256_at_scoring'] = dict(_RUN_SOURCES)
    if args.eval_only:
        # A re-score never replaces the record of the run that produced the logits: the first run's start / finish
        # times, wall time, command and read ledger stay at the top level; this CPU-only pass is described beside
        # them. A step file that was itself re-scored already carries the first run's values, so they survive.
        rescored = {'started_jst': blk['started_jst'], 'finished_jst': blk['finished_jst'], 'wall_s': blk['wall_s'],
                    'command': blk['command'], 'read_ledger': blk['read_ledger'], 'gpu_hours': 0.0,
                    'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
                    'sources_sha256': dict(_RUN_SOURCES),
                    'n_rescores': int(((prior or {}).get('rescored_eval_only') or {}).get('n_rescores', 0)) + 1,
                    'note': 'CPU-only re-scoring of the saved float32 logits (no training, no inference, no GPU '
                            'ledger entry)'}
        blk['rescored_eval_only'] = rescored
        blk['rescored_eval_only_jst'] = rescored['finished_jst']
        if prior is not None:
            for k in ('started_jst', 'finished_jst', 'wall_s', 'command', 'read_ledger'):
                blk[k] = prior[k]
            blk['n_reserved_frames_read'] = (int(prior['n_reserved_frames_read'])
                                             + rescored['read_ledger']['n_reserved_frames_read'])
            blk['first_run_record_preserved'] = True
        else:
            blk['first_run_record_preserved'] = False
    elif step == 'e30' and not args.smoke:
        update_gpu_ledger(LEDGER_KEY[step], {'cpu_rescore_wall': blk['wall_s']},
                          {'arm': BASE_ARM, 'where': 'CPU only (saved frozen logits)', 'colab_cu': 0.0})
    write_json(step_file, json_safe(blk))
    if blk.get('variants'):
        for v in VARIANTS:
            c = blk['variants'][v][GATE_MODE]
            log(f'  {step} {v} [{GATE_MODE}]: F1@50 {c["cv_f1_50nm"]} clDice {c["cv_cldice"]} FBR '
                f'{c["false_bridge_rate"]} ({c["n_gaps_evaluable"]}/{c["n_gaps_inserted"]}) distFP '
                f'{c["distractor_fp_pct"]} collFP {c["collagen_fp_pct"]} | 05 F1 {c["os80_iib_05"]["f1_50nm"]} '
                f'fg {c["os80_iib_05"]["pred_fg_frac"]}')
        log(f'  {step}: promotion_gate_passed = {blk["promotion_gate_passed"]} ({blk["status"]})')
    return blk


# ================================================================================================ report ==
def source_hashes() -> dict[str, str]:
    files = ('src/mic_agent/bm_1_11/e3_postproc.py', 'scripts/bm_1_11_e3_scale_b4b.py',
             'scripts/bm_1_11_m2b_dec41a.py', 'src/mic_agent/bm_1_11/vfm_lora.py', 'src/mic_agent/bm_1_11/pu_loss.py',
             'src/mic_agent/bm_1_11/eval_metrics.py', 'src/mic_agent/bm_1_11/targets.py')
    return {f: sha256_file(REPO / f) for f in files}


def lenient_reading(step_blk: Mapping[str, Any], baseline: Mapping[str, Any]) -> dict[str, Any] | None:
    """Diagnostic only (never the verdict): the most permissive reading of the pre-registered text. CV F1@50 and
    distFP are required of the ens3 candidate alone, FBR <= 0.05 on >= 20 gaps of both records, and the improvement
    clause is met by the best of the four variants. It shows whether the verdict depends on how the gate is read."""
    v = step_blk.get('variants')
    if not v:
        return None
    g, b = E3.GATE, baseline['modes'][GATE_MODE]
    ps, en = v['per_seed_hyst'][GATE_MODE], v[GATE_CANDIDATE][GATE_MODE]

    def fbr_ok(c):
        return (c['false_bridge_rate'] is not None and c['false_bridge_rate'] <= g['fbr_max']
                and c['n_gaps_evaluable'] is not None and c['n_gaps_evaluable'] >= g['n_gaps_evaluable_min'])
    best05 = max(v[x][GATE_MODE]['os80_iib_05']['f1_50nm'] for x in VARIANTS)
    bestcv = max(v[x][GATE_MODE]['cv_f1_50nm'] for x in VARIANTS)
    terms = {'ens3_cv_f1_50nm': en['cv_f1_50nm'] >= g['cv_f1_50nm_min'],
             'ens3_distractor_fp_pct': en['distractor_fp_pct'] is not None
             and en['distractor_fp_pct'] <= g['distractor_fp_pct_max'],
             'per_seed_fbr_on_ge_20_gaps': fbr_ok(ps), 'ens3_fbr_on_ge_20_gaps': fbr_ok(en),
             'per_seed_zero_bridging_regression': bool(
                 (step_blk.get('promotion_gate') or {}).get('single_seed_bridging_regression_passed')),
             'improvement_best_of_four_variants': round(best05 - b['det05_f1_50nm'], 6) >= g['det05_f1_gain_min']
             or round(bestcv - b['cv_f1_50nm'], 6) >= g['cv_f1_gain_min']}
    terms = {k: bool(x) for k, x in terms.items()}
    return {'would_pass': all(terms.values()), 'terms': terms, 'failed_terms': [k for k, x in terms.items() if not x],
            'note': 'diagnostic only; the verdict is promotion_gate_passed under promotion_gate_definition'}


def execution_schedule(steps: Mapping[str, Any]) -> dict[str, Any]:
    """Start / finish of every step's first run (from the step records, never typed in) and how they overlap."""
    from datetime import datetime

    def ts(v: str) -> datetime:
        return datetime.strptime(v, '%Y-%m-%d %H:%M:%S')

    rows = [{'step': LEDGER_KEY[k], 'started_jst': steps[k]['started_jst'], 'finished_jst': steps[k]['finished_jst'],
             'wall_s': steps[k].get('wall_s'), 'rescored_eval_only_jst': steps[k].get('rescored_eval_only_jst')}
            for k in STEPS if k in steps]
    out: dict[str, Any] = {
        'steps': rows, 'source': 'started_jst / finished_jst of each step record: the first run (training + '
                                 'inference + scoring; E3.0: CPU scoring); --eval-only re-scoring keeps them',
        'timestamp_meaning': 'started_jst = start of the step inside its process, after the shared frame / geometry '
                             'set-up; finished_jst = end of its scoring'}
    if all(k in steps for k in STEPS):
        a, b = ({k: ts(steps[k][f]) for k in STEPS} for f in ('started_jst', 'finished_jst'))

        def overlap(x: str, y: str) -> float:
            return max(0.0, (min(b[x], b[y]) - max(a[x], a[y])).total_seconds())

        gap01 = (a['e31'] - b['e30']).total_seconds()
        gap12 = (a['e32'] - b['e31']).total_seconds()
        seq = bool(gap01 >= 0 and gap12 >= 0)
        out.update({
            'e30_to_e31_gap_s': gap01, 'e31_to_e32_gap_s': gap12, 'e30_e31_overlap_s': overlap('e30', 'e31'),
            'e30_e32_overlap_s': overlap('e30', 'e32'), 'e31_e32_overlap_s': overlap('e31', 'e32'),
            'launch_order_e30_e31_e32': bool(a['e30'] <= a['e31'] <= a['e32']), 'strictly_sequential': seq,
            'deviation_from_dec41e_1': None if seq else (
                'DEC-41e.1 specifies E3.0 -> E3.1 -> E3.2 in strict sequence. The launch order was kept, but the '
                'steps did not complete one after another: a negative gap means the later step started before the '
                'earlier one finished, and E3.1 and E3.2 trained at the same time on the shared GPU.'),
            'data_dependency': 'none between E3.1 and E3.2: the E3.2 pseudo-labels come from the frozen C2 teacher '
                               'statistics cached by E2 (fold_Fk_mean_p / fold_Fk_std_p), never from an E3.1 model; '
                               'E3.0 only re-scores frozen C2 logits and feeds neither training step',
            'effect_of_overlap': 'GPU wall seconds per model are inflated by sharing; no step read another step\'s '
                                 'output, so no result depends on the order of completion'})
    return out


def _git_blob(commit: str, rel_path: str) -> bytes | None:
    try:
        r = subprocess.run(['git', '-C', str(REPO), 'show', f'{commit}:{rel_path}'], capture_output=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


def _toplevel_dump_except(src: str, skip_function: str) -> list[str]:
    """``ast.dump`` of every top-level statement except the module docstring and one named function."""
    import ast

    body = ast.parse(src).body
    if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], 'value', None), ast.Constant):
        body = body[1:]
    return [ast.dump(n) for n in body if not (isinstance(n, ast.FunctionDef) and n.name == skip_function)]


def provenance_block(runs_dir: Path, launch: Mapping[str, Any] | None, now_src: Mapping[str, str]) -> dict[str, Any]:
    """What can and cannot be established about the sources that ran (Round 1 review, MF-2). Every statement is
    computed from hashes, git blobs and the syntax tree; nothing is asserted from memory."""
    lh = dict((launch or {}).get('sha256') or {})
    unchanged = sorted(f for f, h in lh.items() if now_src.get(f) == h)
    changed = sorted(f for f, h in lh.items() if now_src.get(f) not in (None, h))
    r1 = {f: (hashlib.sha256(blob).hexdigest() if (blob := _git_blob(R1_COMMIT, f)) is not None else None)
          for f in (RUNNER_REL, MODULE_REL)}
    module_r1 = _git_blob(R1_COMMIT, MODULE_REL)
    confined = None
    if module_r1 is not None:
        confined = (_toplevel_dump_except(module_r1.decode('utf-8'), 'evaluate_promotion_gate')
                    == _toplevel_dump_except((REPO / MODULE_REL).read_text(encoding='utf-8'),
                                             'evaluate_promotion_gate'))
    runner_same = bool(lh) and now_src.get(RUNNER_REL) == lh.get(RUNNER_REL)
    snap, recon = REPO / LAUNCH_SNAPSHOT_REL, None
    if snap.is_file():
        got = sha256_file(snap)
        recon = {'path': LAUNCH_SNAPSHOT_REL, 'sha256': got, 'matches_launch_hash': got == lh.get(RUNNER_REL),
                 'diff_to_round1_commit': LAUNCH_SNAPSHOT_DIFF_REL if (REPO / LAUNCH_SNAPSHOT_DIFF_REL).is_file()
                 else None, 'tracked_in_git': False, 'independently_reviewed': False,
                 'origin': 'rebuilt in Round 2 by the author of the runner by undoing its own post-launch edits on '
                           f'the {R1_COMMIT} file; it is not a copy taken at launch time'}
    equivalence = 'IDENTICAL' if runner_same else 'UNVERIFIED'
    note = []
    if runner_same:
        note.append(f'{RUNNER_REL} equals its launch-time hash.')
    else:
        note.append(f'{RUNNER_REL} differs from its launch-time hash ({lh.get(RUNNER_REL)} in '
                    f'{RUNS_REL}/launch_sources.json). No copy of the runner was kept in git or on disk when it was '
                    f'edited in place before {R1_COMMIT} (git holds only the committed file), so training, inference, '
                    f'calibration and scoring equivalence of {RUNNER_REL} between launch and commit is UNVERIFIED. '
                    'The earlier statement that the edits were confined to report / --eval-only code is withdrawn as '
                    'established provenance.')
        if recon is not None:
            note.append(f'Author-side evidence, not independently reviewed and not tracked: {recon["path"]} was '
                        f'rebuilt in Round 2 by undoing the author\'s post-launch edits on the {R1_COMMIT} runner; '
                        f'its SHA-256 {"equals" if recon["matches_launch_hash"] else "does NOT equal"} the launch '
                        'hash. It does not change the UNVERIFIED status of this receipt.')
    others = [f for f in unchanged if f not in (RUNNER_REL, MODULE_REL)]
    note.append(f'Still bit-identical to {RUNS_REL}/launch_sources.json: {", ".join(others) or "none"}.')
    if MODULE_REL in lh:
        at_r1 = r1.get(MODULE_REL) == lh.get(MODULE_REL)
        if now_src.get(MODULE_REL) == lh.get(MODULE_REL):
            note.append(f'{MODULE_REL} equals its launch-time hash.')
        else:
            note.append(f'{MODULE_REL} {"matched" if at_r1 else "did NOT match"} its launch-time hash '
                        f'({lh.get(MODULE_REL)}) at commit {R1_COMMIT} and was changed afterwards for the Round 2 CPU '
                        'gate re-scoring (--eval-only); a syntax-tree comparison with the committed file shows the '
                        f'change is {"confined to" if confined else "NOT confined to"} evaluate_promotion_gate and '
                        f'the module docstring (git diff {R1_COMMIT} -- {MODULE_REL}).')
    note.append(f'The Round 2 re-scoring ran with the sources hashed in steps[*].rescored_eval_only.sources_sha256; '
                f'their difference from {R1_COMMIT} is inspectable with git diff.')
    return {'launch_runner_equivalence': equivalence, 'sources_while_steps_ran': launch,
            'sources_changed_after_steps_ran': changed, 'sources_unchanged_since_launch': unchanged,
            'sha256_at_round1_commit': {'commit': R1_COMMIT, **r1},
            'module_matched_launch_hash_at_round1_commit': (r1.get(MODULE_REL) == lh.get(MODULE_REL)) if lh else None,
            'module_change_confined_to_evaluate_promotion_gate_and_docstring': confined,
            'launch_runner_reconstruction': recon, 'sources_changed_note': ' '.join(note)}


def _numeric_leaves(obj: Any, path: str = ''):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _numeric_leaves(v, f'{path}/{k}')
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _numeric_leaves(v, f'{path}/{i}')
    else:
        yield path, obj


def round1_reproduction(steps: Mapping[str, Any]) -> dict[str, Any]:
    """Every variant value of the Round 1 summary (read from git) against the re-scored value of the same key."""
    blob = _git_blob(R1_COMMIT, SUMMARY_REL)
    if blob is None:
        return {'compared_against': f'git show {R1_COMMIT}:{SUMMARY_REL}', 'available': False}
    old = json.loads(blob)['steps']
    out: dict[str, Any] = {'compared_against': f'git show {R1_COMMIT}:{SUMMARY_REL}', 'available': True, 'steps': {}}
    for k in STEPS:
        if k not in steps or k not in old or not old[k].get('variants') or not steps[k].get('variants'):
            continue
        new_leaves = dict(_numeric_leaves(steps[k]['variants']))
        diffs, n = [], 0
        for path, v in _numeric_leaves(old[k]['variants']):
            n += 1
            if path not in new_leaves or new_leaves[path] != v:
                diffs.append({'key': path, 'round1': v, 'rescored': new_leaves.get(path)})
        g_old, g_new = old[k]['promotion_gate'], steps[k]['promotion_gate']
        out['steps'][LEDGER_KEY[k]] = {
            'n_values_compared': n, 'n_different': len(diffs), 'identical': not diffs, 'differences': diffs[:20],
            'round1_gate_terms_unchanged': all(g_new['terms'].get(t) == v for t, v in g_old['terms'].items()),
            'round1_promotion_gate_passed': g_old['promotion_gate_passed'],
            'promotion_gate_passed': g_new['promotion_gate_passed'],
            'gate_terms_added_in_round2': sorted(set(g_new['terms']) - set(g_old['terms']))}
    out['all_identical'] = bool(out['steps']) and all(v['identical'] for v in out['steps'].values())
    return out


def build_summary(runs_dir: Path, smoke: bool, argv: Sequence[str]) -> dict[str, Any]:
    steps = {}
    for s in STEPS:
        p = runs_dir / 'eval' / f'step_{s}.json'
        if p.is_file():
            steps[s] = json.loads(p.read_text(encoding='utf-8'))
    baseline = E3.read_frozen_c2_baseline(REPO / M2B_SUMMARY)
    baseline['source'] = M2B_SUMMARY
    led_path = REPO / LEDGER_REL
    led = json.loads(led_path.read_text(encoding='utf-8')) if led_path.is_file() else {'entries': {}}
    done = [s for s in STEPS if s in steps and steps[s]['run']['status'] == 'COMPLETED']
    passed = {LEDGER_KEY[s]: bool(steps[s]['promotion_gate_passed']) for s in steps}
    n_res = sum(int(steps[s]['n_reserved_frames_read']) for s in steps)
    if smoke:
        status = 'SMOKE_ONLY_NOT_A_RESULT'
    elif len(done) < len(STEPS):
        status = 'INCOMPLETE_' + '_'.join(s for s in STEPS if s not in done) + '_NOT_PROMOTED'
    else:
        status = E3.STATUS_PROMOTED if any(passed.values()) else E3.STATUS_NOT_PROMOTED
    frozen_ledger = REPO / FROZEN_LEDGER_REL
    prot = protected_dirty()
    launch_p = runs_dir / 'launch_sources.json'
    launch = json.loads(launch_p.read_text(encoding='utf-8')) if launch_p.is_file() else None
    now_src = source_hashes()
    prov = provenance_block(runs_dir, launch, now_src)
    sched = execution_schedule(steps)
    rescored = {LEDGER_KEY[k]: steps[k].get('rescored_eval_only') for k in steps}
    scoring_match = {LEDGER_KEY[k]: (steps[k].get('sources_sha256_at_scoring') == now_src
                                     if steps[k].get('sources_sha256_at_scoring') else None) for k in steps}
    return json_safe({
        'schema_version': 'bm_1_11_dec41e_e3_scale_b4b/v1', 'challenge': '1.11', 'date_jst': DATE_JST,
        'generated_jst': now_jst(), 'smoke': bool(smoke),
        'authorization': 'LLM-Wiki/decisions.md DEC-41e, DEC-41e.1 (plan v1.1 34443d3, Wheel-Controller Addenda #20, '
                         '#20b, #20c)',
        'split_label': 'dev (grouped 4-fold CV F0..F3 on the 8 reviewed TEM frames of one specimen, Os80_IIb; '
                       'Os80_IIb_05 is detection stress only and never enters a selection)',
        'status': status, 'promotion_gate_passed': bool(any(passed.values())) and not smoke,
        'promotion_gate_passed_by_step': passed, 'promotion_gate_definition': GATE_DEFINITION,
        'most_permissive_gate_reading_diagnostic': {LEDGER_KEY[k]: lenient_reading(steps[k], baseline) for k in steps},
        'promotion_gate': dict(E3.GATE), 'promotion_note': 'a passed gate only makes an arm eligible for an additive '
                                                           'v1.1 promotion; v0.1 receipts stay frozen either way',
        'n_reserved_frames_read': n_res, 'reserved_frames_sealed': list(E3.RESERVED_FRAMES),
        'fold_locked_unlabelled_never_read': list(E3.FOLD_LOCKED_FRAMES),
        'frozen_baseline': baseline, 'steps': steps, 'steps_completed': [LEDGER_KEY[s] for s in done],
        'variants': list(VARIANTS), 'decision_modes': list(MODES),
        'variant_definitions': {
            'per_seed_raw': 'each (fold, seed) model alone at its own fold_cal cutoff / at 0.5 (the frozen evaluator)',
            'per_seed_hyst': 'per_seed_raw with the pitch-routed rule: identical at <= 10 nm/px (all 8 CV frames and '
                             'every gap crop), component hysteresis on Os80_IIb_05 (15.61 nm/px)',
            'ens3_raw': 'mean of the 3 seed probabilities of one fold; cutoff = mean of the 3 seeds\' fold_cal '
                        'probability cutoffs (fold_cal) or 0.5 (fixed_p05), at every pixel size',
            'ens3_hyst': 'ens3_raw at <= 10 nm/px; above 10 nm/px components of mean >= 0.50 that hold a pixel '
                         '>= 0.85 and have a skeleton >= 150 nm (no closing, dilation or bridging; the fold_cal / '
                         '0.5 cutoff is not used on that route, so both decision modes give the same Os80_IIb_05 mask)'},
        'licences': {'backbone': 'facebook/dinov2-base, Apache-2.0, pinned revision, local cache only',
                     'code': 'MIT (original)', 'clean_room': CLEAN_ROOM},
        'gpu_ledger': {'path': LEDGER_REL, 'entries': {k: v for k, v in led.get('entries', {}).items()
                                                       if k.startswith('E3')},
                       'e3_gpu_hours': round(sum(float(v.get('gpu_hours') or 0.0) for k, v in
                                                 led.get('entries', {}).items() if k.startswith('E3')), 4),
                       'frozen_rd_ledger': {'path': FROZEN_LEDGER_REL, 'sha256': sha256_file(frozen_ledger)
                                            if frozen_ledger.is_file() else None, 'written': False}},
        'protected_paths_checked': list(PROTECTED), 'protected_paths_clean': prot is not None and not prot.strip(),
        'git_base_commit': git('rev-parse', 'HEAD'), 'source_sha256': now_src,
        **prov,
        'scoring_sources_equal_current_sources': scoring_match,
        'execution_schedule': sched,
        'blind_review': {
            'round1': {'file': R1_REVIEW, 'reviewed_commit': R1_COMMIT, 'verdict': 'REJECT', 'must_fix': 2,
                       'should_fix': 2, 'non_promotion_confirmed_by_reviewer': True},
            'round2_remediation': {
                'MF-1': 'gate term per_seed_zero_bridging_regression (each seed vs the same frozen-baseline seed)',
                'MF-2': 'launch_runner_equivalence + sources_changed_note (no reporting-only claim)',
                'SF-1': 'execution_schedule (overlap disclosed; first-run timestamps kept through re-scoring)',
                'SF-2': 'os80_iib_05.per_fold_replicate_records / per_seed_summary',
                'compute': 'CPU only (--eval-only on saved logits); 0.0 GPU-h; no training or inference',
                'rescored_eval_only': rescored},
            'round2_review': 'not run yet'},
        'round1_measurements_reproduced': round1_reproduction(steps),
        'protocol_controls': {
            'E3.1_vs_frozen_C2': 'same model initialisation (torch.manual_seed(seed)) and the same wrapped patch '
                                 'sampler generator (seed, fold index, 41) and call order as the frozen C2 run, so '
                                 'patch positions and D4 operations are those of C2 by construction (not measured '
                                 'separately); the scale degradation draws from its own generator',
            'contrast_null': 'unchanged frozen protocol: one phase-randomised patch per update, w_null = 0.10, '
                             'BatchNorm running statistics frozen during that forward; the null patch is NOT scale '
                             'degraded',
            'scale_degradation': 'real patches only (reviewed and pseudo-labelled), channel 0, on the 5.510343 nm/px '
                                 'training grid; label arrays unchanged',
            'E3.2_pseudo_patches': 'same composite nnPU loss as reviewed patches (pseudo core = P, confident far '
                                   'lumen = N, other tissue = unlabelled); no extra pseudo-label weight beyond the '
                                   '35 % sampling share; contrast nulls from reviewed frames only'},
        'report_command': command_string(argv),
        'artifacts_local_only': f'{RUNS_REL}/ (logits, checkpoints, full per-frame records; git-ignored)',
        'caveats': [
            'dev only: n = 8 reviewed TEM frames of one specimen (4 grouped folds); no held-out or reserved frame',
            'Os80_IIb_05 is a single 15.61 nm/px frame: its F1 is a detection-stress reading, not a population estimate',
            'the hysteresis rule (0.50 / 0.85 / 150 nm) was fixed in DEC-41e.1 before this run and was not tuned here',
            'GPU seconds are wall time on a GPU shared with another job and overstate dedicated-GPU cost',
            'E3.2: fold k trains on the pool frames the frozen split allocates to other folds (a subset of the 26), '
            'which is stricter than using all 26 for every fold',
            'ens3 at fold_cal uses the mean of the three seeds\' probability cutoffs on the mean probability; it '
            'detects fewer of the 32 inserted-gap membranes before the edit, so its FBR rests on fewer evaluable gaps',
            'one training run per arm; seed-to-seed spread is the only variance estimate (no repeated runs)',
            'the three steps ran strictly one after another (execution_schedule)'
            if sched.get('strictly_sequential', True) else
            'the three steps overlapped in time (execution_schedule); DEC-41e.1 specified strict sequence',
            'launch-time equivalence of the runner is UNVERIFIED (sources_changed_note)'
            if prov['launch_runner_equivalence'] != 'IDENTICAL' else 'the runner equals its launch-time hash']})


def _fmt(v: Any, n: int = 4) -> str:
    if v is None:
        return 'n/a'
    if isinstance(v, bool):
        return str(v)
    return f'{float(v):.{n}f}'


def render_schedule(sch: Mapping[str, Any]) -> list[str]:
    L = ['## Execution schedule (first runs; JST)', '', '| step | started | finished | wall s | re-scored (CPU) |',
         '|---|---|---|---|---|']
    L += [f'| {r["step"]} | {r["started_jst"]} | {r["finished_jst"]} | {r["wall_s"]} | '
          f'{r.get("rescored_eval_only_jst") or "-"} |' for r in sch['steps']]
    L.append('')
    if 'strictly_sequential' in sch:
        L.append(f'`strictly_sequential` = **{sch["strictly_sequential"]}**; launch order E3.0, E3.1, E3.2 kept: '
                 f'{sch["launch_order_e30_e31_e32"]}. Gap E3.0 finish -> E3.1 start: {sch["e30_to_e31_gap_s"]:.0f} s; '
                 f'gap E3.1 finish -> E3.2 start: {sch["e31_to_e32_gap_s"]:.0f} s (negative = the later step started '
                 f'first). Overlap E3.1 with E3.2: {sch["e31_e32_overlap_s"]:.0f} s '
                 f'({sch["e31_e32_overlap_s"] / 60.0:.1f} min) on the shared GPU; E3.0 with E3.1: '
                 f'{sch["e30_e31_overlap_s"]:.0f} s.')
        if sch.get('deviation_from_dec41e_1'):
            L.append(f'Deviation: {sch["deviation_from_dec41e_1"]}')
        L.append(f'Data dependency: {sch["data_dependency"]}. {sch["effect_of_overlap"]}.')
        L.append(f'Timestamps: {sch["timestamp_meaning"]}; {sch["source"]}.')
    L.append('')
    return L


def render_det05_replicates(variants: Mapping[str, Any], mode: str) -> list[str]:
    """``Os80_IIb_05`` detection stress per seed (mean of its 4 fold models) and per fold ensemble, raw | routed."""
    def pair(a: Any, b: Any, n: int = 4) -> str:
        return f'{_fmt(a, n)} | {_fmt(b, n)}'

    raw = variants['per_seed_raw'][mode]['os80_iib_05']['per_seed_summary']
    hys = variants['per_seed_hyst'][mode]['os80_iib_05']['per_seed_summary']
    L = ['`Os80_IIb_05` per seed, mean of the seed\'s 4 fold models (`per_seed_raw` | `per_seed_hyst`): ' + '; '.join(
        f's{sd}: F1 {pair(raw[sd]["f1_50nm"], hys[sd]["f1_50nm"])}, clDice {pair(raw[sd]["cldice"], hys[sd]["cldice"])}'
        f', AUC {pair(raw[sd]["auc"], hys[sd]["auc"])}, fg frac '
        f'{pair(raw[sd]["pred_fg_frac"], hys[sd]["pred_fg_frac"], 5)}' for sd in sorted(raw)) + '.', '']
    er = {r['fold']: r for r in variants['ens3_raw'][mode]['os80_iib_05']['per_fold_replicate_records']}
    eh = {r['fold']: r for r in variants['ens3_hyst'][mode]['os80_iib_05']['per_fold_replicate_records']}
    L += ['`Os80_IIb_05` per fold ensemble (`ens3_raw` | `ens3_hyst`): ' + '; '.join(
        f'{k}: F1 {pair(er[k]["f1_50nm"], eh[k]["f1_50nm"])}, clDice {pair(er[k]["cldice"], eh[k]["cldice"])}, AUC '
        f'{pair(er[k]["auc"], eh[k]["auc"])}, fg frac {pair(er[k]["pred_fg_frac"], eh[k]["pred_fg_frac"], 5)}'
        for k in sorted(er)) + '. All 12 (fold, seed) records: `os80_iib_05.per_fold_replicate_records` in '
        '`summary_e3.json`.', '']
    return L


def render_notes(s: Mapping[str, Any]) -> str:
    b = s['frozen_baseline']['modes']
    L = [f'# DEC-41e v1.1 Phase C (`E3.0 -> E3.1 -> E3.2`): multi-scale, contrast-null and fold-safe teacher extension',
         '',
         f'- Date: {s["date_jst"]} (JST); generated {s["generated_jst"]}; base commit `{s["git_base_commit"]}`.',
         f'- Split: **{s["split_label"]}**.',
         f'- Status: **`{s["status"]}`**; `promotion_gate_passed` = **{s["promotion_gate_passed"]}** '
         f'(by step: {s["promotion_gate_passed_by_step"]}).',
         f'- Steps completed: {s["steps_completed"]}. Reserved frames read: **{s["n_reserved_frames_read"]}**.',
         f'- Frozen baseline (read at run time from `{s["frozen_baseline"]["source"]}`): per-seed `C2` at `fold_cal` '
         f'CV F1@50 {_fmt(b["fold_cal"]["cv_f1_50nm"])}, `Os80_IIb_05` F1@50 {_fmt(b["fold_cal"]["det05_f1_50nm"])}; '
         f'at `fixed_p05` {_fmt(b["fixed_p05"]["cv_f1_50nm"])} / {_fmt(b["fixed_p05"]["det05_f1_50nm"])}.',
         f'- Licences: {s["licences"]["backbone"]}; code {s["licences"]["code"]}. {s["licences"]["clean_room"]}.',
         f'- Provenance: `launch_runner_equivalence` = **`{s["launch_runner_equivalence"]}`**. '
         f'{s["sources_changed_note"]}',
         f'- Blind review Round 1 (`{s["blind_review"]["round1"]["file"]}`, commit '
         f'`{s["blind_review"]["round1"]["reviewed_commit"]}`): `VERDICT: REJECT` (2 MUST_FIX, 2 SHOULD_FIX; the '
         'reviewer confirmed the non-promotion verdict). This file is the Round 2 remediation: CPU-only re-scoring '
         'of the saved logits, 0.0 GPU-h. Every Round 1 variant value is reproduced exactly: '
         f'**{s["round1_measurements_reproduced"].get("all_identical")}** ('
         + ', '.join(f'{k}: {v["n_values_compared"]} values, {v["n_different"]} different'
                     for k, v in (s['round1_measurements_reproduced'].get('steps') or {}).items()) + ').',
         '']
    L += render_schedule(s['execution_schedule'])
    L += ['## Promotion gate (pre-registered, DEC-41e)', '', s['promotion_gate_definition'], '',
         'Does the verdict depend on how the gate text is read? Under the most permissive reading (absolute F1 / '
         'distFP bars for ens3 only, improvement clause met by the best of the four variants; diagnostic only): '
         + '; '.join(f'{k} would pass = {x["would_pass"]} (fails: {x["failed_terms"] or "none"})' if x else
                     f'{k} not scored' for k, x in s['most_permissive_gate_reading_diagnostic'].items()) + '.', '']
    for key in STEPS:
        st = s['steps'].get(key)
        if not st:
            L += [f'## {LEDGER_KEY[key]} (`{ARM_OF[key]}`): not run', '']
            continue
        run = st['run']
        L += [f'## {LEDGER_KEY[key]} (`{st["arm"]}`): `{st["status"]}`', '',
              f'- Command: `{st["command"]}`',
              f'- Run status `{run["status"]}`; seeds {st["seeds"]}; GPU {_fmt(run.get("gpu_hours"), 3)} h '
              f'(this attempt, shared GPU); wall {st.get("wall_s")} s.']
        rs = st.get('rescored_eval_only')
        if rs:
            L.append(f'- Re-scored on CPU only (Round 2, 0.0 GPU-h, no training or inference): `{rs["command"]}`, '
                     f'{rs["started_jst"]} -> {rs["finished_jst"]} JST ({rs["wall_s"]} s). The start / finish times, '
                     'wall time, command and read ledger above are those of the first run and were kept.')
        if run.get('train_info'):
            L.append(f'- Models: {run["n_models_done"]}/{run["n_models_planned"]}, {run["updates"]} updates each; '
                     f'`pi_u` = {run["pi_u"]}; `--lowmag-prob` {run["lowmag_prob"]} over pitches '
                     f'{run["lowmag_pitches_nm"]} nm/px; peak VRAM {run["peak_vram_allocated_gib"]} GiB; '
                     f'BatchNorm freeze verified on {run["frozen_bn_verification"]["n_batchnorm2d"]} modules.')
        if run.get('pseudo_labels'):
            pl = run['pseudo_labels']
            L.append(f'- Fold-safe teacher keys: {pl["teacher_keys_by_fold"]}; pool frames per fold '
                     f'{pl["n_pool_frames_by_fold"]} (with a pseudo core: '
                     f'{ {k: len(v) for k, v in pl["frames_with_pseudo_core_by_fold"].items()} }); '
                     f'{pl["fold_allocation_note"]}.')
        if st.get('parity_per_seed_vs_committed'):
            L.append(f'- Per-seed parity with the committed summary: **{st["parity_per_seed_vs_committed"]["passed"]}** '
                     f'(tolerance {PARITY_TOL}); `fold_cal` rules equal the committed rules: '
                     f'{st.get("fold_cal_rules_equal_committed")}.')
        if not st.get('variants'):
            L += ['', f'No score: {run.get("reason")}.', '']
            continue
        L += [f'- `fold_cal` rules: {st["fold_cal_rules"]}.', '']
        for mode in MODES:
            L += [f'### {LEDGER_KEY[key]} at `{mode}` (dev CV, n = 8 frames; `Os80_IIb_05` separate)', '',
                  '| variant | CV F1@50 | clDice | FBR | evaluable gaps | distFP % | collagenFP % | 05 F1@50 | '
                  '05 clDice | 05 AUC | 05 fg frac |', '|---|---|---|---|---|---|---|---|---|---|---|']
            for v in VARIANTS:
                c = st['variants'][v][mode]
                d = c['os80_iib_05']
                L.append(f'| `{v}` | {_fmt(c["cv_f1_50nm"])} | {_fmt(c["cv_cldice"])} | '
                         f'{_fmt(c["false_bridge_rate"])} | {_fmt(c["n_gaps_evaluable"], 2)}/'
                         f'{_fmt(c["n_gaps_inserted"], 0)} | {_fmt(c["distractor_fp_pct"])} | '
                         f'{_fmt(c["collagen_fp_pct"])} | {_fmt(d["f1_50nm"])} | {_fmt(d["cldice"])} | '
                         f'{_fmt(d["auc"])} | {_fmt(d["pred_fg_frac"], 5)} |')
            L.append('')
            c = st['variants']['per_seed_raw'][mode]
            L.append('Per seed (`per_seed_raw`): ' + '; '.join(
                f's{r}: F1 {_fmt(x["cv_f1_50nm"])}, clDice {_fmt(x["cv_cldice"])}, FBR {_fmt(x["false_bridge_rate"])} '
                f'on {x["n_gaps_evaluable"]}/{x["n_gaps_inserted"]} gaps, distFP {_fmt(x["distractor_fp_pct"])} %, '
                f'collagenFP {_fmt(x["collagen_fp_pct"])} %' for r, x in sorted(c['per_replicate'].items())) + '.')
            L.append('')
            L += render_det05_replicates(st['variants'], mode)
        g = st['promotion_gate']
        L += [f'**Gate ({g["candidate_variant"]} at `{g["decision_mode"]}`): `promotion_gate_passed` = '
              f'{g["promotion_gate_passed"]}** -> `{g["status"]}`. Failed terms: {g["failed_terms"] or "none"}. '
              f'`Os80_IIb_05` F1 gain {_fmt(g["det05_f1_gain_vs_baseline"])} (needs >= 0.05), CV F1 gain '
              f'{_fmt(g["cv_f1_gain_vs_baseline"])} (needs >= 0.015).', '',
              'Single-seed bridging regression against the frozen baseline (gate term '
              f'`per_seed_zero_bridging_regression`, `fold_cal`, each seed vs the same seed of frozen `C2`): **'
              f'{"zero regression" if g["single_seed_bridging_regression_passed"] else "REGRESSION or unmatched seed"}'
              '** -- ' + '; '.join(
                  f's{sd}: frozen {_fmt(x["baseline_fbr"])} -> this arm {_fmt(x["candidate_fbr"])} '
                  f'(delta {_fmt(x["delta_fbr"])}, {"no regression" if x["no_regression"] else "REGRESSION"})'
                  for sd, x in g['single_seed_bridging_comparisons'].items()) + '. '
              'Secondary diagnostic only, not a gate term: every single seed FBR <= 0.05 = '
              f'{g["strict_every_single_seed_fbr_le_0.05"]} (the frozen baseline itself has one seed above 0.05).', '']
    gl = s['gpu_ledger']
    L += ['## Compute and reads', '',
          f'- GPU ledger `{gl["path"]}`: E3 total {gl["e3_gpu_hours"]} GPU-h (wall time on a shared local RTX 3090; '
          f'no Colab runtime). The frozen `{gl["frozen_rd_ledger"]["path"]}` was not written.',
          f'- Protected paths clean after the run: {s["protected_paths_clean"]}.',
          f'- Reserved frames `{", ".join(x[-2:] for x in s["reserved_frames_sealed"])}` and fold-locked frames '
          f'`{", ".join(x[-2:] for x in s["fold_locked_unlabelled_never_read"])}`: never read '
          f'(`n_reserved_frames_read` = {s["n_reserved_frames_read"]}).',
          f'- Local artefacts: `{s["artifacts_local_only"]}`.', '', '## Caveats', '']
    L += [f'- {c}' for c in s['caveats']]
    L += ['', '## Not run / not verified', '',
          '- No held-out, fresh or reserved frame was scored; every number above is dev.',
          f'- Launch-time equivalence of `{RUNNER_REL}` (training, inference, calibration, scoring): '
          f'**`{s["launch_runner_equivalence"]}`**. No launch-time copy of the runner is tracked; the explanation '
          'that later edits touched report / `--eval-only` code only is not established provenance.',
          '- Round 2 ran no training and no inference (0.0 GPU-h): only CPU re-scoring of the saved float32 logits.',
          '- The Round 2 blind review (RT-12) of this remediation has not been run yet.',
          '- No retraining with other seeds, other hysteresis thresholds or other pseudo-label cuts was run.', '']
    return '\n'.join(L)


def write_report(runs_dir: Path, out_dir: Path, smoke: bool, argv: Sequence[str]) -> dict[str, Any]:
    summary = build_summary(runs_dir, smoke, argv)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = json_bytes(summary)
    (out_dir / 'summary_e3.json').write_bytes(data)
    (out_dir / 'summary_e3.sha256').write_text(f'{hashlib.sha256(data).hexdigest()}  summary_e3.json\n',
                                               encoding='utf-8')
    (out_dir / 'NOTES_e3.md').write_text(render_notes(summary), encoding='utf-8')
    log(f'report: status {summary["status"]} promotion_gate_passed {summary["promotion_gate_passed"]} -> '
        f'{rel(out_dir)}')
    return summary


# ================================================================================================ main ==
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--step', default='all', choices=[*STEPS, 'all'])
    ap.add_argument('--smoke', action='store_true', help=f'3 updates, seed 42; {RUNS_REL}/{SMOKE_SUB} only')
    ap.add_argument('--eval-only', action='store_true', help='no GPU: re-score the saved float32 logits of the step')
    ap.add_argument('--report-only', action='store_true', help='rebuild summary_e3.json / NOTES_e3.md from saved steps')
    ap.add_argument('--data-root', default=None, help=f'Challenge 1.11 data tree (default {DATA_REL})')
    ap.add_argument('--workers', type=int, default=32)
    ap.add_argument('--lowmag-prob', type=float, default=E3.LOWMAG_PROB)
    ap.add_argument('--pool-fraction', type=float, default=E3.POOL_FRACTION)
    ap.add_argument('--resume', action='store_true', help='reuse models whose logits were already saved')
    ap.add_argument('--no-launch-after', default=NO_LAUNCH_AFTER_JST,
                    help='JST "YYYY-MM-DD HH:MM": no new model is trained after this time (empty string: no limit)')
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    if args.smoke and args.eval_only:
        raise SystemExit('--smoke and --eval-only are exclusive')
    if not args.smoke and (args.lowmag_prob != E3.LOWMAG_PROB or args.pool_fraction != E3.POOL_FRACTION):
        raise SystemExit('the pre-registered run uses --lowmag-prob 0.5 and --pool-fraction 0.35 (B-2)')
    runs_dir, out_dir = resolve_dirs(args.smoke)
    runs_dir.mkdir(parents=True, exist_ok=True)
    _RUN_SOURCES.update(source_hashes())
    if not args.report_only:
        ctx = build_context(args)
        ctx['argv'] = argv
        for step in (STEPS if args.step == 'all' else (args.step,)):
            log(f'===== {LEDGER_KEY[step]} ({ARM_OF[step]}) =====')
            run_step(ctx, step, runs_dir)
        assert_protected_clean('end', fatal=False)
    write_report(runs_dir, out_dir, args.smoke, argv)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
