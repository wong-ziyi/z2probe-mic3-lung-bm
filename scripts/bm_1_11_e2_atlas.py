# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
r"""DEC-41e v1.1 Phase B (E2, RD-M5b): 41-image specimen atlas and Level-3 confounder-audited eigenmodes.

Images: 34 legal TEM frames (8 dev CV + the 26 frames of ``rd_m2_unlabelled_pool``) and the 7 aligned SBF-SEM slices
``0025..0031``. The 8 reserved frames, the 3 fold-locked frames and ``Os80_IIb_05`` are refused by the read ledger
(``atlas_m5b.AtlasReadLedger``) before a byte is read.

Usage::

    # GPU step (PyTorch venv): frozen 12-checkpoint C2 ensemble on the 26 pool frames + 3-seed Part B on SBF-SEM
    # (default batch = the frozen TEM 4 / SBF-SEM 8, bit-exact with the saved logits; --batch 16 is faster and
    # changes the mixed-precision logits slightly)
    PYTHONPATH=src python scripts/bm_1_11_e2_atlas.py --infer-only

    # CPU step (no PyTorch import): morphometry of the 41 images, atlas, catalogue, eigenmodes, figures, notes
    PYTHONPATH=src python scripts/bm_1_11_e2_atlas.py --analyze-only --workers 8 \
        --out-dir bench/results/2026-12-17-1-11-dec41e-atlas-r2

    # both steps in one process; --smoke runs a 3-frame subset under runs/1_11_rd/dec41e_e2/smoke/
    PYTHONPATH=src python scripts/bm_1_11_e2_atlas.py

Round 2 (DEC-41e.3): the receipts go to ``bench/results/2026-12-17-1-11-dec41e-atlas-r2`` (also without
``--out-dir``) and the per-frame outputs and figures to ``runs/1_11_rd/dec41e_e2/r2/{frames,figures}``. The Round 1
folder ``bench/results/2026-12-17-1-11-dec41e-atlas`` (commit ``e72ed58``) is refused as an output folder and is
hashed before and after the analysis. The logit caches and ``infer_manifest.json`` of ``runs/1_11_rd/dec41e_e2``
are shared with Round 1 and are only read by the analysis; every cache is SHA-256 checked before it is opened
(``verify_analyze_caches``).

Logit sources (Anti-Leakage Fix #1):

* dev CV frames: the saved out-of-fold 3-seed logits ``runs/1_11_rd/m2b/oof/C2_dinov2b_lora_nnPU/<fid>.npz`` only
  (never an in-sample checkpoint), thresholded at the fold's mean ``fold_cal`` cutoff;
* pool frames: mean logit of the 12 frozen C2 checkpoints at the DEC-41c cutoff ``4.32604325``; the cache keeps the
  within-fold 3-seed and the cross-fold 12-checkpoint probability spread and the per-fold mean / std maps;
* SBF-SEM: the saved RD-M3 Part B seed-mean logits at ``3.127776``; the three Part B checkpoints are re-run only for
  the per-slice 3-seed probability spread.

Importing this file makes no ``torch`` / ``transformers`` / ``sklearn`` / ``PIL`` / ``matplotlib`` import;
``torch`` is imported inside ``run_infer`` and ``matplotlib`` inside ``make_figures``.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing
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

from mic_agent.bm_1_11 import DATA_REL  # noqa: E402
from mic_agent.bm_1_11 import atlas_m5b as A  # noqa: E402
from mic_agent.bm_1_11 import correspondence_audit as CA  # noqa: E402
from mic_agent.bm_1_11 import morphometry_cli as MC  # noqa: E402

S3 = MC.S3

# ================================================================================================ constants ==
M0 = 'bench/results/2026-12-15-1-11-rd-m0'
SPLIT_JSON = f'{M0}/split_1_11_v1.json'
ROUND1_OUT_REL = 'bench/results/2026-12-17-1-11-dec41e-atlas'      # Round 1 receipt (e72ed58): never written again
ROUND1_COMMIT = 'e72ed58'
ROUND1_REVIEW = 'runs/1_11_rd/reviews/dec41e_p0_r1_gpt63.md'
OUT_REL = 'bench/results/2026-12-17-1-11-dec41e-atlas-r2'
ROUND_DIR = 'r2'                                                   # per-frame outputs and figures of this round
SEEDMEAN_KIND = 'RD-M3 Part B seed-mean logit stack (one file for the 7 aligned slices)'
RESULT = 'bench/results/2026-12-16-1-11-rd-'
FROZEN_BENCH = {
    RESULT + 'm3-sbfsem/summary_m3.json': '84510187cd6aa64f31c35cb27e956f03ddcc57b81a40f6bd1516b50811424869',
    RESULT + 'm4-morph/summary_m4.json': '2ea52e8dcf1d71ec45e6a84a6719c6f2530390aaccc679a3eea2b9b1ac28478b',
    RESULT + 'm4-morph/dev_grazing_diagnostic.json':
        'daac2d857bbc8dec1602b0155e33150b29e60d8669c1a75e67de658e86eac3d9'}
FROZEN_LEDGER = ('gpu_budget_ledger.json', '742ef649e724c1eabff54aee4aac257035c45d2ea25d26d40eb2b8c5f0921503')
M4D_SUMMARY = RESULT + 'm4d-bio-morph/summary_m4d_bio.json'
SEEDS = (42, 137, 2026)
FOLDS = ('F0', 'F1', 'F2', 'F3')
FOLD_CAL_MEAN_LOGIT = {'F0': 4.2221128, 'F1': 4.3606867, 'F2': 4.3606867, 'F3': 4.3606867}
POOL_LOGIT_THR = MC.FROZEN_LOGIT_THRESHOLDS['tem']            # 4.32604325 (DEC-41c 12-checkpoint cutoff)
SBF_LOGIT_THR = MC.FROZEN_LOGIT_THRESHOLDS['sbfsem']          # 3.127776 (RD-M3 Part B VFM_nnPU_L8)
C2_NAMES = tuple(f'{k}_s{s}.pt' for k in FOLDS for s in SEEDS)
SBF_NAMES = tuple(f's{s}.pt' for s in SEEDS)
POOL_KEYS = ('logit_mean', 'within_fold_3seed_std', 'cross_fold_12ckpt_std',
             *(f'fold_{k}_{m}_p' for k in FOLDS for m in ('mean', 'std')))
SBF_KEYS = (*(f'logit_s{s}' for s in SEEDS), 'within_fold_3seed_std')
PARITY_FRAME, PARITY_FOLD, PARITY_SEED = 'Os80_IIb_17', 'F0', 42
SMOKE_FRAMES = ('Os80_IIb_17', 'Os80_IIb_39', 'Os80_IIb_16')
LEDGER_NAME = 'dec41e_gpu_ledger.json'
LEDGER_KEY = 'E2'
CROP_HALF_NM = 450.0
INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
SERIES = ('#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac')      # validated categorical order (light surface)
BLUE_RAMP = ('#ffffff', '#cce3fd', '#84b9f3', '#338ced', '#1757ac', '#0e3d7e')
GREY_PTS = '#c2c2c2'


def log(*a: Any) -> None:
    print(time.strftime('[%H:%M:%S]'), *a, flush=True)


def rel(p: Path) -> str:
    try:
        return Path(p).resolve().relative_to(REPO).as_posix()
    except ValueError:
        return Path(p).name


# ================================================================================================ context ==
def resolve_output_dirs(runs: Path, *, smoke: bool = False, out_dir: str | os.PathLike | None = None
                        ) -> tuple[Path, Path, Path]:
    """``(run_dir, work_dir, out_dir)`` of one run.

    ``run_dir`` (``runs/dec41e_e2`` or its ``smoke`` sub-folder) holds the logit caches and ``infer_manifest.json``
    shared with Round 1; the analysis only reads them. ``work_dir = run_dir / 'r2'`` receives the per-frame outputs
    and the figures of this round. ``out_dir`` is the receipt folder: ``--out-dir`` (relative to the repository
    root when not absolute), else ``OUT_REL`` (``work_dir / 'results'`` for a smoke run). The preserved Round 1
    receipt folder, or a path inside it, is refused (``SystemExit``)."""
    run_dir = Path(runs) / 'dec41e_e2' / ('smoke' if smoke else '')
    work_dir = run_dir / ROUND_DIR
    if out_dir:
        out = Path(out_dir)
        out = (out if out.is_absolute() else REPO / out).resolve()
    else:
        out = (work_dir / 'results') if smoke else REPO / OUT_REL
    round1 = (REPO / ROUND1_OUT_REL).resolve()
    if out.resolve() == round1 or round1 in out.resolve().parents:
        raise SystemExit(f'HARD STOP: {ROUND1_OUT_REL} is the preserved Round 1 receipt ({ROUND1_COMMIT}); '
                         'choose another --out-dir')
    return run_dir, work_dir, out


def build_context(args: argparse.Namespace) -> dict[str, Any]:
    """Paths, the verified split, the manifest rows and the 41-image plan."""
    data = Path(args.data_root).resolve() if args.data_root else REPO / DATA_REL
    runs = Path(args.runs_root).resolve() if args.runs_root else REPO / 'runs' / '1_11_rd'
    weights = Path(args.weights_root).resolve() if args.weights_root else runs / 'release_weights'
    run_dir, work_dir, out_dir = resolve_output_dirs(runs, smoke=bool(args.smoke),
                                                     out_dir=getattr(args, 'out_dir', None))
    split, split_sha = A.load_verified_split(REPO / SPLIT_JSON)
    import csv
    with (data / 'index' / 'manifest_mic_1_11.csv').open(newline='', encoding='utf-8') as stream:
        rows = {r['frame_id']: r for r in csv.DictReader(stream)}
    pools = A.split_pools(split)
    fold_of = {f: k for k, v in split['tem_cv_folds'].items() for f in v['val']}
    alloc = {m: g['allocated_fold'] for g in split['rd_m2_unlabelled_pool']['groups'] for m in g['members']}
    gray = data / 'preprocessed' / 'images_gray'
    cache = run_dir / 'pool26_logits'
    sbf_cache = run_dir / 'sbfsem_seed_logits'
    oof = runs / 'm2b' / 'oof' / 'C2_dinov2b_lora_nnPU'
    dev, pool = list(pools[A.ROLE_DEV]), list(pools[A.ROLE_POOL])
    sbf = list(A.SBFSEM_FRAMES)
    if args.smoke:
        dev = [f for f in dev if f in SMOKE_FRAMES]
        pool = [f for f in pool if f in SMOKE_FRAMES]
        sbf = []
    A.verify_legal_frames_only(dev + pool, split)
    align = S3.load_alignment(data / 'index' / 'sbfsem_alignment.json')
    jobs = []
    for fid in dev + pool:
        r = rows[fid]
        if r['modality'] != 'TEM':
            raise SystemExit(f'{fid}: manifest modality is not TEM')
        is_dev = fid in fold_of
        fold = fold_of[fid] if is_dev else alloc[fid]
        jobs.append({'fid': fid, 'modality': 'tem', 'role': A.ROLE_DEV if is_dev else A.ROLE_POOL, 'fold': fold,
                     'px': float(r['pixel_size_nm']), 'sha': r['image_sha256'], 'img_path': gray / f'{fid}.png',
                     'thr': FOLD_CAL_MEAN_LOGIT[fold] if is_dev else POOL_LOGIT_THR,
                     'logit_path': (oof if is_dev else cache) / f'{fid}.npz', 'max_sites': A.MAX_SITES['tem'],
                     'logit_source': ('C2 OOF 3-seed mean logit (leak-free)' if is_dev
                                      else 'frozen C2 12-checkpoint mean logit'),
                     'fold_meaning': 'validation fold' if is_dev else 'allocated fold (never a training input)'})
    for z, fid in enumerate(sbf):
        r = rows[fid]
        shift = S3.relative_shift(align['shifts'], fid, S3.SBF_LABELLED)
        jobs.append({'fid': fid, 'modality': 'sbfsem', 'role': A.ROLE_SBF, 'fold': None, 'px': S3.PX_NM,
                     'sha': r['image_sha256'], 'img_path': gray / f'{fid}.png', 'thr': SBF_LOGIT_THR,
                     'logit_path': runs / 'm3' / 'part_b' / 'logits' / 'VFM_nnPU_L8_natural_seedmean.npy',
                     'std_path': sbf_cache / f'{fid}.npz', 'max_sites': A.MAX_SITES['sbfsem'], 'slice_index': z,
                     'shift': [float(shift[0]), float(shift[1])],
                     'shift_norm': float(math.hypot(shift[0], shift[1])),
                     'logit_source': 'RD-M3 Part B VFM_nnPU_L8 seed-mean logit (aligned to 0031)',
                     'fold_meaning': None})
    return {'args': args, 'data': data, 'runs': runs, 'weights': weights, 'run_dir': run_dir, 'out_dir': out_dir,
            'split': split, 'split_sha': split_sha, 'rows': rows, 'pools': pools, 'jobs': jobs, 'cache': cache,
            'sbf_cache': sbf_cache, 'oof': oof, 'align': align, 'gray': gray, 'work_dir': work_dir,
            'frames_dir': work_dir / 'frames', 'fig_dir': work_dir / 'figures'}


def verify_frozen(ctx: Mapping[str, Any]) -> dict[str, Any]:
    """The frozen split and the four frozen baseline digests (summary_m3, summary_m4, dev_grazing_diagnostic and
    the RD-M0..M4 GPU ledger). Any mismatch stops the run."""
    out = {SPLIT_JSON: {'sha256': ctx['split_sha'], 'verified': True}}
    for name, digest in FROZEN_BENCH.items():
        got = A.sha256_file(REPO / name)
        if got != digest:
            raise SystemExit(f'HARD STOP: frozen SHA-256 mismatch for {name}')
        out[name] = {'sha256': got, 'verified': True}
    led = ctx['runs'] / FROZEN_LEDGER[0]
    got = A.sha256_file(led)
    if got != FROZEN_LEDGER[1]:
        raise SystemExit(f'HARD STOP: frozen SHA-256 mismatch for {rel(led)}')
    out[rel(led)] = {'sha256': got, 'verified': True}
    return out


def verify_fold_cal(ctx: Mapping[str, Any]) -> dict[str, Any]:
    """Per-fold mean of the committed C2 ``fold_cal`` cutoffs against ``FOLD_CAL_MEAN_LOGIT`` and the DEC-41c
    ensemble cutoff (the mean of all 12)."""
    path = ctx['runs'] / 'm2b' / 'eval' / 'C2_dinov2b_lora_nnPU.json'
    cal = json.loads(path.read_text(encoding='utf-8'))['calibration']['per_seed']
    per_fold, rules = {}, {}
    for k in FOLDS:
        ps = [float(cal[str(s)][k]['rule']['p']) for s in SEEDS]
        if any(cal[str(s)][k]['rule']['kind'] != 'global' for s in SEEDS):
            raise SystemExit(f'HARD STOP: C2 {k} fold_cal rule is not a global cutoff')
        per_fold[k] = math.fsum(math.log(p / (1.0 - p)) for p in ps) / len(ps)
        rules[k] = [cal[str(s)][k]['rule']['name'] for s in SEEDS]
        if abs(per_fold[k] - FOLD_CAL_MEAN_LOGIT[k]) > 1e-6:
            raise SystemExit(f'HARD STOP: fold_cal mean of {k} = {per_fold[k]} != {FOLD_CAL_MEAN_LOGIT[k]}')
    mean12 = math.fsum(per_fold.values()) / len(per_fold)
    if abs(mean12 - POOL_LOGIT_THR) > 1e-6:
        raise SystemExit(f'HARD STOP: mean of the 12 fold_cal cutoffs {mean12} != {POOL_LOGIT_THR}')
    return {'source': rel(path), 'sha256': A.sha256_file(path), 'rules_by_fold': rules,
            'fold_mean_logit': per_fold, 'frozen_fold_mean_logit': dict(FOLD_CAL_MEAN_LOGIT),
            'mean_of_12_logit': mean12, 'dec41c_ensemble_cutoff': POOL_LOGIT_THR, 'verified': True}


def round1_receipt_hashes() -> dict[str, str]:
    """SHA-256 of every file of the preserved Round 1 receipt folder (empty when the folder is absent)."""
    root = REPO / ROUND1_OUT_REL
    if not root.is_dir():
        return {}
    return {p.relative_to(root).as_posix(): A.sha256_file(p) for p in sorted(root.rglob('*')) if p.is_file()}


def verify_analyze_caches(ctx: Mapping[str, Any], man: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """SF-1 (DEC-41e.3): authenticate every logit cache of the analysis before one is opened.

    ``infer_manifest.json`` must exist. Every pool ``.npz`` must equal ``man['pool26'][fid]['sha256']`` and every
    SBF-SEM seed cache ``man['sbfsem'][fid]['sha256']``; a missing manifest entry or a different payload stops the
    run (``SystemExit``). The dev OOF ``.npz`` files and the SBF-SEM seed-mean stack have no manifest digest: their
    payload SHA-256 is taken here, and ``run_analyze`` checks that the digest recorded when each file was opened is
    the same. The expected digests are written into the jobs (``logit_sha256`` / ``std_sha256``) for
    ``load_inputs``. Returns the ``cache_verification`` block of ``atlas_summary.json``."""
    man_path = ctx['run_dir'] / 'infer_manifest.json'
    if man is None:
        if not man_path.is_file():
            raise SystemExit(f'HARD STOP: {rel(man_path)} is missing (run --infer-only first)')
        man = json.loads(man_path.read_text(encoding='utf-8'))
    out: dict[str, Any] = {
        'manifest': rel(man_path), 'manifest_sha256': A.sha256_file(man_path) if man_path.is_file() else None,
        'pool26': {}, 'sbfsem': {}, 'dev_oof': {}, 'sbfsem_seedmean': {},
        'rule': 'pool26 and sbfsem seed caches: payload SHA-256 must equal the inference manifest digest before '
                'the cache is opened; dev OOF files and the SBF-SEM seed-mean stack: payload SHA-256 recorded at '
                'the start of the analysis and again when the file is opened, the two must agree (no manifest '
                'digest exists for them)'}

    def manifest_check(job: Mapping[str, Any], path: Path, group: str) -> str:
        fid = job['fid']
        want = ((man.get(group) or {}).get(fid) or {}).get('sha256')
        if not want:
            raise SystemExit(f'HARD STOP: {rel(man_path)} has no {group} SHA-256 for {fid}')
        if not Path(path).is_file():
            raise SystemExit(f'HARD STOP: logit cache {rel(path)} is missing (run --infer-only first)')
        got = A.sha256_file(path)
        if got != want:
            raise SystemExit(f'HARD STOP: {rel(path)} sha256 {got} != inference manifest {want}')
        out[group][fid] = {'path': rel(path), 'sha256': got, 'verified_against_manifest': True}
        return got

    seedmean: dict[Path, str] = {}
    for job in ctx['jobs']:
        if job['role'] == A.ROLE_POOL:
            job['logit_sha256'] = manifest_check(job, job['logit_path'], 'pool26')
        elif job['role'] == A.ROLE_SBF:
            job['std_sha256'] = manifest_check(job, job['std_path'], 'sbfsem')
            path = Path(job['logit_path'])
            if path not in seedmean:
                if not path.is_file():
                    raise SystemExit(f'HARD STOP: seed-mean logits {rel(path)} are missing')
                seedmean[path] = A.sha256_file(path)
                out['sbfsem_seedmean'] = {'path': rel(path), 'sha256': seedmean[path],
                                          'verified_against_manifest': False}
            job['seedmean_start_sha256'] = seedmean[path]
        else:
            path = Path(job['logit_path'])
            if not path.is_file():
                raise SystemExit(f'HARD STOP: dev OOF logits {rel(path)} are missing')
            job['oof_start_sha256'] = A.sha256_file(path)
            out['dev_oof'][job['fid']] = {'path': rel(path), 'sha256': job['oof_start_sha256'],
                                          'verified_against_manifest': False}
    out.update(n_pool26_verified=len(out['pool26']), n_sbfsem_verified=len(out['sbfsem']),
               n_dev_oof_hashed=len(out['dev_oof']), n_sbfsem_seedmean_hashed=len(seedmean), verified=True)
    return out


def git_commit() -> str:
    try:
        return subprocess.check_output(['git', 'rev-parse', '--short=12', 'HEAD'], cwd=REPO, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return 'unknown'


def source_hashes() -> dict[str, str]:
    files = ('src/mic_agent/bm_1_11/atlas_m5b.py', 'scripts/bm_1_11_e2_atlas.py',
             'src/mic_agent/bm_1_11/morphometry_cli.py', 'src/mic_agent/bm_1_11/bio_morph_dec41d.py',
             'src/mic_agent/bm_1_11/correspondence_audit.py', 'src/mic_agent/bm_1_11/sbfsem_3d.py')
    return {f: A.sha256_file(REPO / f) for f in files}


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(A.json_dumps(obj), encoding='utf-8')


def update_gpu_ledger(ctx: Mapping[str, Any], parts: Mapping[str, float], extra: Mapping[str, Any]) -> dict[str, Any]:
    """Additive DEC-41e ledger: only the ``E2`` entry is rewritten (cumulative over attempts); every other entry is
    kept as found. The frozen RD-M0..M4 ledger is never opened for writing."""
    path = ctx['runs'] / LEDGER_NAME
    led = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {
        'schema': 'dec41e_gpu_ledger_v1', 'decision': 'DEC-41e', 'entries': {},
        'note': 'additive ledger of the DEC-41e extension; runs/1_11_rd/gpu_budget_ledger.json stays frozen'}
    entries = led.setdefault('entries', {})
    old = entries.get(LEDGER_KEY) or {}
    merged = dict(old.get('parts_s') or {})
    for k, v in parts.items():
        merged[k] = round(float(merged.get(k, 0.0)) + float(v), 2)
    gpu_s = float(sum(v for k, v in merged.items() if k.startswith('gpu_')))
    entries[LEDGER_KEY] = {**old, **dict(extra), 'parts_s': dict(sorted(merged.items())),
                           'gpu_wall_s': round(gpu_s, 2), 'gpu_hours': round(gpu_s / 3600.0, 4),
                           'measure': 'gpu_* parts: torch.cuda.synchronize()-bracketed wall time of model '
                                      'inference; cpu_* parts: wall time of the CPU analysis; cumulative over '
                                      'every E2 attempt (smoke runs included)',
                           'updated_jst': time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime(time.time() + 9 * 3600))}
    led['total_gpu_hours'] = round(sum(float(e.get('gpu_hours') or 0.0) for e in entries.values()), 4)
    write_json(path, led)
    return led


# ================================================================================================ inference ==
class GpuClock:
    def __init__(self, torch: Any, device: str) -> None:
        self.torch, self.cuda, self.parts = torch, str(device).startswith('cuda'), {}

    def _sync(self) -> None:
        if self.cuda:
            self.torch.cuda.synchronize()

    def run(self, name: str, fn):
        self._sync()
        t0 = time.perf_counter()
        out = fn()
        self._sync()
        self.parts[name] = self.parts.get(name, 0.0) + time.perf_counter() - t0
        return out


def _savez(path: Path, arrays: Mapping[str, np.ndarray]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('wb') as fh:
        np.savez_compressed(fh, **arrays)
    os.replace(tmp, path)
    return A.sha256_file(path)


def _checkpoint_set(ens: Any, weights: Path, sub: str, expected: Sequence[str]) -> list[dict[str, Any]]:
    """Names and SHA-256 of the loaded checkpoints, checked against ``SHA256SUMS.txt`` of the release folder."""
    sums = {}
    for line in (weights / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
        if line.strip():
            digest, name = line.split(None, 1)
            sums[name.strip()] = digest
    names = [p.name for p in ens.paths]
    if sorted(names) != sorted(expected):
        raise SystemExit(f'HARD STOP: {sub} holds {sorted(names)}, expected {sorted(expected)}')
    out = []
    for p in ens.paths:
        got = A.sha256_file(p)
        if sums.get(f'{sub}/{p.name}') != got:
            raise SystemExit(f'HARD STOP: {sub}/{p.name} sha256 {got} != SHA256SUMS.txt')
        out.append({'name': p.name, 'sha256': got, 'verified_against': 'SHA256SUMS.txt'})
    return out


def run_infer(ctx: Mapping[str, Any]) -> dict[str, Any]:
    """Model inference with the frozen checkpoints (``torch`` is imported here). Pool frames are processed one by
    one and cached; a cached frame is skipped unless ``--overwrite``."""
    import torch
    from mic_agent.bm_1_11 import vfm_lora as VL

    args = ctx['args']
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    clock = GpuClock(torch, device)
    ledger = A.AtlasReadLedger(ctx['split'], REPO)
    man_path = ctx['run_dir'] / 'infer_manifest.json'
    man = json.loads(man_path.read_text(encoding='utf-8')) if man_path.is_file() else {}
    batch = {m: (int(args.batch) if args.batch else MC.INFERENCE_BATCH[m]) for m in MC.MODALITIES}
    man.update({'schema': A.SCHEMA, 'smoke': bool(args.smoke), 'device': str(device), 'batch': batch,
                'batch_note': 'default: the frozen RD-M2b / RD-M3 inference batch (TEM 4, SBF-SEM 8), which '
                              'reproduces the saved logits bit for bit; another --batch changes the mixed-precision '
                              'logits slightly',
                'amp': True, 'torch': torch.__version__,
                'device_name': torch.cuda.get_device_name(0) if str(device).startswith('cuda') else 'cpu',
                'inference': 'vfm_lora.predict_logits_sliding_window_native (Hann sliding window, native grid)'})
    man.setdefault('pool26', {})
    man.setdefault('sbfsem', {})

    def predict(ens: Any, state: Mapping[str, Any], x: np.ndarray, px: float) -> np.ndarray:
        ens.model.load_state_dict(state, strict=False)
        ens.model.eval()
        return VL.predict_logits_sliding_window_native(ens.model, x, float(px), ens.device,
                                                       batch=batch[ens.modality], amp=True)

    # ---- TEM: frozen 12-checkpoint C2 ensemble on the legal pool frames
    pool_jobs = [j for j in ctx['jobs'] if j['role'] == A.ROLE_POOL]
    todo = [j for j in pool_jobs if args.overwrite or not j['logit_path'].is_file()]
    log(f'pool frames: {len(pool_jobs)} planned, {len(todo)} to infer, device {device}')
    ens = MC.CheckpointEnsemble(ctx['weights'] / 'tem_c2_nnpu', modality='tem', device=device)
    man['c2_checkpoints'] = _checkpoint_set(ens, ctx['weights'], 'tem_c2_nnpu', C2_NAMES)
    man['backbone'] = ens.provenance()['backbone']
    members = [(p.name, p.name.split('_')[0], st) for p, st in zip(ens.paths, ens.states)]

    # parity: the F0 seed-42 checkpoint on its own validation frame against the saved out-of-fold logit
    pj = next(j for j in ctx['jobs'] if j['fid'] == PARITY_FRAME) if any(
        j['fid'] == PARITY_FRAME for j in ctx['jobs']) else None
    if pj is not None and (args.overwrite or 'parity_tem' not in man):
        img = ledger.read_image(pj['fid'], pj['img_path'], pj['sha'])
        state = next(st for nm, _, st in members if nm == f'{PARITY_FOLD}_s{PARITY_SEED}.pt')
        z = clock.run('gpu_parity_check', lambda: predict(ens, state, MC.normalize_for_vfm(img, 'tem'), pj['px']))
        ledger.note_derived(pj['fid'], pj['logit_path'], 'C2 OOF logits (parity reference)')
        with np.load(pj['logit_path'], allow_pickle=False) as f:
            ref = np.asarray(f[f'logit_s{PARITY_SEED}'], np.float32)
        thr = FOLD_CAL_MEAN_LOGIT[PARITY_FOLD]
        a, b = z >= thr, ref >= thr
        man['parity_tem'] = {
            'frame': pj['fid'], 'checkpoint': f'{PARITY_FOLD}_s{PARITY_SEED}.pt',
            'reference': f'{rel(pj["logit_path"])}[logit_s{PARITY_SEED}]', 'leak_free': 'F0 validation frame',
            'max_abs_logit_diff': float(np.abs(z - ref).max()), 'mean_abs_logit_diff': float(np.abs(z - ref).mean()),
            'mask_iou_at_fold_cutoff': float((a & b).sum() / max((a | b).sum(), 1)),
            'mask_px_new': int(a.sum()), 'mask_px_reference': int(b.sum()), 'batch_new': batch['tem'],
            'note': 'the reference was written at batch 4 with mixed precision; the same batch reproduces it '
                    'exactly, another batch size changes the logits slightly'}
        log(f'parity {pj["fid"]}: max |dlogit| {man["parity_tem"]["max_abs_logit_diff"]:.4f}, mask IoU '
            f'{man["parity_tem"]["mask_iou_at_fold_cutoff"]:.5f}')

    for n, j in enumerate(todo, start=1):
        t0 = time.perf_counter()
        img = ledger.read_image(j['fid'], j['img_path'], j['sha'])
        x = MC.normalize_for_vfm(img, 'tem')
        acc = np.zeros(img.shape, np.float64)
        p_sum = {k: np.zeros(img.shape, np.float64) for k in FOLDS}
        p_sq = {k: np.zeros(img.shape, np.float64) for k in FOLDS}
        for name, fold, state in members:
            z = clock.run('gpu_tem_pool26_c2_ensemble', lambda: predict(ens, state, x, j['px']))
            p = MC.sigmoid(z).astype(np.float64)
            acc += z
            p_sum[fold] += p
            p_sq[fold] += p * p
        n_seed, n_all = len(SEEDS), len(members)
        arrays: dict[str, np.ndarray] = {'logit_mean': (acc / n_all).astype(np.float32)}
        within = np.zeros(img.shape, np.float64)
        for k in FOLDS:
            mean_p = p_sum[k] / n_seed
            std_p = np.sqrt(np.maximum(p_sq[k] / n_seed - mean_p ** 2, 0.0))
            within += std_p / len(FOLDS)
            arrays[f'fold_{k}_mean_p'] = mean_p.astype(np.float16)
            arrays[f'fold_{k}_std_p'] = std_p.astype(np.float16)
        tot, tot_sq = sum(p_sum.values()), sum(p_sq.values())
        arrays['within_fold_3seed_std'] = within.astype(np.float16)
        arrays['cross_fold_12ckpt_std'] = np.sqrt(np.maximum(tot_sq / n_all - (tot / n_all) ** 2, 0.0)
                                                  ).astype(np.float16)
        digest = _savez(j['logit_path'], {k: arrays[k] for k in POOL_KEYS})
        ledger.note_derived(j['fid'], j['logit_path'], 'frozen C2 12-checkpoint logit cache',
                            expected_sha256=digest)
        man['pool26'][j['fid']] = {
            'path': rel(j['logit_path']), 'sha256': digest, 'px_nm': j['px'], 'shape_hw': list(img.shape),
            'n_checkpoints': n_all, 'keys': list(POOL_KEYS),
            'mask_area_frac_at_cutoff': float((arrays['logit_mean'] >= POOL_LOGIT_THR).mean()),
            'wall_s': round(time.perf_counter() - t0, 1)}
        write_json(man_path, man)
        log(f'  [{n}/{len(todo)}] {j["fid"]} px {j["px"]:.3f}: {time.perf_counter() - t0:.1f} s, mask '
            f'{100 * man["pool26"][j["fid"]]["mask_area_frac_at_cutoff"]:.2f}%')
    man['pool26_definitions'] = {
        'logit_mean': 'mean float32 logit of the 12 checkpoints (threshold 4.32604325)',
        'fold_Fk_mean_p / fold_Fk_std_p': 'mean and population std of the 3 seed probabilities of fold Fk (float16); '
                                          'the fold-safe teacher statistics for E3.2',
        'within_fold_3seed_std': 'mean over the 4 folds of fold_Fk_std_p (float16)',
        'cross_fold_12ckpt_std': 'population std of the 12 checkpoint probabilities (float16)'}
    del ens
    if str(device).startswith('cuda'):
        torch.cuda.empty_cache()

    # ---- SBF-SEM: the three Part B checkpoints on the aligned stack, for the per-slice 3-seed spread only
    sbf_jobs = [j for j in ctx['jobs'] if j['role'] == A.ROLE_SBF]
    todo = [j for j in sbf_jobs if args.overwrite or not j['std_path'].is_file()]
    if todo:
        ens = MC.CheckpointEnsemble(ctx['weights'] / 'sbfsem_m3_part_b', modality='sbfsem', device=device)
        man['sbfsem_checkpoints'] = _checkpoint_set(ens, ctx['weights'], 'sbfsem_m3_part_b', SBF_NAMES)
        by_seed = {int(p.stem[1:]): st for p, st in zip(ens.paths, ens.states)}
        saved = np.load(sbf_jobs[0]['logit_path'], mmap_mode='r', allow_pickle=False)
        for n, j in enumerate(todo, start=1):
            t0 = time.perf_counter()
            img = ledger.read_image(j['fid'], j['img_path'], j['sha'])
            x = S3.align_slice(S3.normalize(img, S3.mad_stats(img)), j['shift'])[None]
            zs = {s: clock.run('gpu_sbfsem_part_b_3seed', lambda s=s: predict(ens, by_seed[s], x, j['px']))
                  for s in SEEDS}
            ps = np.stack([MC.sigmoid(zs[s]) for s in SEEDS]).astype(np.float64)
            mean = np.mean([zs[s] for s in SEEDS], axis=0, dtype=np.float64).astype(np.float32)
            ref = np.asarray(saved[j['slice_index']], np.float32)
            a, b = mean >= SBF_LOGIT_THR, ref >= SBF_LOGIT_THR
            arrays = {f'logit_s{s}': zs[s].astype(np.float16) for s in SEEDS}
            arrays['within_fold_3seed_std'] = ps.std(0).astype(np.float16)
            digest = _savez(j['std_path'], {k: arrays[k] for k in SBF_KEYS})
            ledger.note_derived(j['fid'], j['std_path'], 'Part B 3-seed logit cache', expected_sha256=digest)
            man['sbfsem'][j['fid']] = {
                'path': rel(j['std_path']), 'sha256': digest, 'slice_index': j['slice_index'],
                'keys': list(SBF_KEYS), 'shift_to_0031_px': j['shift'],
                'parity_vs_saved_seedmean': {
                    'max_abs_logit_diff': float(np.abs(mean - ref).max()),
                    'mean_abs_logit_diff': float(np.abs(mean - ref).mean()),
                    'mask_iou_at_cutoff': float((a & b).sum() / max((a | b).sum(), 1))},
                'wall_s': round(time.perf_counter() - t0, 1)}
            write_json(man_path, man)
            log(f'  [{n}/{len(todo)}] {j["fid"][-4:]}: {time.perf_counter() - t0:.1f} s, seed-mean parity IoU '
                f'{man["sbfsem"][j["fid"]]["parity_vs_saved_seedmean"]["mask_iou_at_cutoff"]:.5f}')
        man['sbfsem_definitions'] = {
            'logit_s<seed>': 'float16 logit of one Part B checkpoint on the slice aligned to 0031',
            'within_fold_3seed_std': 'population std of the 3 seed probabilities (float16); Part B has no folds',
            'mask_source': 'the saved RD-M3 seed-mean logits stay the mask source; this cache adds the spread only'}
        del ens
        if str(device).startswith('cuda'):
            torch.cuda.empty_cache()
    man['read_ledger'] = ledger.report()
    man['gpu_parts_s'] = {k: round(v, 2) for k, v in clock.parts.items()}
    write_json(man_path, man)
    led = update_gpu_ledger(ctx, clock.parts, {'device': man['device_name'], 'batch': batch,
                                               'colab_cu': 0.0, 'where': 'local GPU (no Colab runtime started)'})
    log(f'inference done: GPU parts {man["gpu_parts_s"]} s; E2 total {led["entries"][LEDGER_KEY]["gpu_hours"]} h')
    return man


# ================================================================================================ analysis ==
def load_inputs(job: Mapping[str, Any], ledger: A.AtlasReadLedger) -> dict[str, Any]:
    """Grey image, prediction and the two probability-spread maps of one image, through the read ledger.

    Every logit file is hashed by ``ledger.note_derived`` before it is opened. A pool cache and an SBF-SEM seed
    cache must equal the inference-manifest digest that ``verify_analyze_caches`` wrote into the job
    (``require_hash``); the dev OOF file and the SBF-SEM seed-mean stack are hashed and recorded."""
    fid = job['fid']
    img = ledger.read_image(fid, job['img_path'], job['sha'])
    cross = None
    if job['role'] == A.ROLE_DEV:
        ledger.note_derived(fid, job['logit_path'], 'C2 OOF 3-seed logits (leak-free)')
        keys = [f'logit_s{s}' for s in SEEDS]
        with np.load(job['logit_path'], allow_pickle=False) as f:
            pred = MC.ensemble_from_members([np.asarray(f[k], np.float32) for k in keys], keys=keys)
        within = pred['ensemble_std']
    elif job['role'] == A.ROLE_POOL:
        ledger.note_derived(fid, job['logit_path'], 'frozen C2 12-checkpoint logit cache',
                            expected_sha256=job.get('logit_sha256'), require_hash=True)
        with np.load(job['logit_path'], allow_pickle=False) as f:
            logit = np.asarray(f['logit_mean'], np.float32)
            within = np.asarray(f['within_fold_3seed_std'], np.float32)
            cross = np.asarray(f['cross_fold_12ckpt_std'], np.float32)
        pred = {'logit': logit, 'prob': MC.sigmoid(logit), 'ensemble_std': cross, 'n_models': len(C2_NAMES),
                'members': list(C2_NAMES), 'input_kind': 'logit'}
    else:
        img = S3.align_slice(img, job['shift'])
        ledger.note_derived(fid, job['std_path'], 'Part B 3-seed logit cache',
                            expected_sha256=job.get('std_sha256'), require_hash=True)
        ledger.note_derived(fid, job['logit_path'], SEEDMEAN_KIND, shared=True)
        logit = np.asarray(np.load(job['logit_path'], mmap_mode='r', allow_pickle=False)[job['slice_index']],
                           np.float32)
        with np.load(job['std_path'], allow_pickle=False) as f:
            within = np.asarray(f['within_fold_3seed_std'], np.float32)
        pred = {'logit': logit, 'prob': MC.sigmoid(logit), 'ensemble_std': within, 'n_models': len(SEEDS),
                'members': [f'VFM_nnPU_L8 s{s}' for s in SEEDS], 'input_kind': 'logit'}
    if pred['logit'].shape != img.shape:
        raise SystemExit(f'{fid}: logit shape {pred["logit"].shape} != image shape {img.shape}')
    return {'img': img, 'pred': pred, 'within': within, 'cross': cross}


_CTX: dict[str, Any] = {}


def _analyze_job(job: Mapping[str, Any]) -> dict[str, Any]:
    """Worker: E1 morphometry of one image. Returns a slim, picklable record (no full-size float arrays)."""
    t0 = time.perf_counter()
    ledger = A.AtlasReadLedger(_CTX['split'], REPO)
    inp = load_inputs(job, ledger)
    res = MC.analyze_frame(inp['img'], job['px'], inp['pred'], modality=job['modality'], threshold=job['thr'],
                           frame_id=job['fid'], max_sites=job['max_sites'])
    for r in res['site_records']:
        qa = r['qa_covariates']
        qa['within_fold_3seed_std'] = MC._at(inp['within'], r['r_px'], r['c_px'])
        qa['cross_fold_12ckpt_std'] = MC._at(inp['cross'], r['r_px'], r['c_px'])
    sk = res['skeleton']
    unc = {'within_fold_3seed_std': MC._dist_stats(inp['within'][sk]),
           'cross_fold_12ckpt_std': MC._dist_stats(inp['cross'][sk]) if inp['cross'] is not None else None}
    overlay = None
    if _CTX['frame_outputs']:
        overlay = MC._write_png_within_limit(_CTX['frames_dir'] / job['fid'] / 'qc_overlay.png',
                                             lambda k: MC.render_qc_overlay(res, k), res['mask'].shape)
    out = {'frame_id': job['fid'], 'job': dict({k: v for k, v in job.items() if not isinstance(v, Path)},
                                               logit_path_rel=ledger._rel(job['logit_path'])),
           'site_records': res['site_records'], 'morphometry': res['morphometry'],
           'irregularities': res['irregularities'], 'gaps': res['gaps'], 'uncertainty': unc,
           'image': dict(ledger.images[job['fid']]), 'derived': list(ledger.derived.get(job['fid'], [])),
           'qc_overlay': overlay, 'shape': list(res['mask'].shape), 'wall_s': time.perf_counter() - t0}
    if job['modality'] == 'sbfsem':
        out['mask_packed'] = np.packbits(res['mask'])
    return out


def _sbf_archetypes(results: Sequence[dict[str, Any]], rows: Mapping[str, Any] | None, k: int) -> None:
    """Write the SBF-SEM model's own cluster of every fitted site into its record and a per-slice summary into the
    morphometry (the top-level TEM model is never applied to SBF-SEM)."""
    by_id = {}
    if rows is not None:
        for rec, lab, post, sc in zip(rows['records'], rows['labels'], rows['posterior'], rows['scores']):
            by_id[id(rec)] = (int(lab), float(post), [float(t) for t in sc])
    for res in results:
        counts = [0] * k
        for r in res['site_records']:
            hit = by_id.get(id(r))
            if hit is not None:
                r['archetype'] = {'cluster': hit[0], 'posterior': hit[1], 'pc_scores': hit[2]}
                counts[hit[0]] += 1
        n = sum(counts)
        res['morphometry']['archetype_projection'] = {
            'available': bool(rows is not None), 'method': 'gmm_full_pca (sbfsem_3d nine-feature model)',
            'n_clusters': k, 'n_projected': n, 'cluster_counts': counts,
            'cluster_fractions': [(c / n if n else 0.0) for c in counts],
            'note': 'fitted on the SBF-SEM sites themselves; the TEM model is not applied to SBF-SEM'}


def run_analyze(ctx: Mapping[str, Any]) -> dict[str, Any]:
    args = ctx['args']
    t_start = time.perf_counter()
    frozen_before = verify_frozen(ctx)
    round1_before = round1_receipt_hashes()
    fold_cal = verify_fold_cal(ctx)
    missing = [rel(p) for j in ctx['jobs'] for p in (j['logit_path'], j.get('std_path')) if p and not p.is_file()]
    if missing:
        raise SystemExit(f'missing logit caches (run --infer-only first): {missing[:5]} ... ({len(missing)})')
    cache_check = verify_analyze_caches(ctx)
    log(f'cache SHA-256: {cache_check["n_pool26_verified"]} pool + {cache_check["n_sbfsem_verified"]} SBF-SEM seed '
        f'caches equal the inference manifest; {cache_check["n_dev_oof_hashed"]} dev OOF files and '
        f'{cache_check["n_sbfsem_seedmean_hashed"]} seed-mean stack hashed')
    _CTX.update(split=ctx['split'], frames_dir=ctx['frames_dir'], frame_outputs=not args.no_frame_outputs)
    jobs = ctx['jobs']
    log(f'analysing {len(jobs)} images with {args.workers} workers')
    if args.workers > 1:
        with multiprocessing.get_context('fork').Pool(min(args.workers, len(jobs))) as pool:
            results = pool.map(_analyze_job, jobs, chunksize=1)
    else:
        results = [_analyze_job(j) for j in jobs]
    ledger = A.AtlasReadLedger(ctx['split'], REPO)
    for res in results:
        ledger.check(res['frame_id'])
        ledger.images[res['frame_id']] = res['image']
        ledger.derived[res['frame_id']] = res['derived']
        log(f'  {res["frame_id"]}: {len(res["site_records"])} sites, {res["wall_s"]:.1f} s')
        # the bytes opened by the worker must be the bytes hashed at the start of the analysis
        j = res['job']
        opened = {d['path']: d['sha256'] for d in res['derived']}
        for start_key, path in (('oof_start_sha256', j['logit_path_rel'] if j['role'] == A.ROLE_DEV else None),
                                ('seedmean_start_sha256', j['logit_path_rel'] if j['role'] == A.ROLE_SBF else None)):
            if path is not None and opened.get(path) != j.get(start_key):
                raise SystemExit(f'HARD STOP: {path} changed during the analysis ({res["frame_id"]})')
    cache_check['consistent_within_run'] = True
    tem = [r for r in results if r['job']['modality'] == 'tem']
    sbf = [r for r in results if r['job']['modality'] == 'sbfsem']

    # ---- SBF-SEM 3D: persistence / drift features and the z-1, z, z+1 focal-discontinuity cross-check
    crosscheck, z_summary = None, None
    if sbf:
        masks = np.stack([np.unpackbits(r['mask_packed'], count=r['shape'][0] * r['shape'][1]
                                        ).reshape(r['shape']).astype(bool) for r in sbf])
        z_summary = A.attach_sbfsem_3d_features(masks, [r['site_records'] for r in sbf],
                                                [r['job']['shift_norm'] for r in sbf], S3.PX_NM)
        crosscheck = MC.sbfsem_3d_discontinuity_crosscheck(
            [{'frame_id': r['frame_id'], 'mask': masks[i], 'gaps': r['gaps']} for i, r in enumerate(sbf)],
            S3.PX_NM, 'sbfsem')
        iou = S3.inter_slice_iou(masks)
        del masks
    # ---- Level-3 eigenmodes
    tem_records = [s for r in tem for s in r['site_records']]
    sbf_records = [s for r in sbf for s in r['site_records']] if sbf else None
    payload, asg = A.fit_level3_eigenmodes(tem_records, sbf_records, sbfsem_crosscheck=crosscheck,
                                           return_assignments=True)
    if sbf:
        payload['sbfsem_3d']['z_feature_summary'] = z_summary
        payload['sbfsem_3d']['inter_slice_mask_iou'] = iou
    payload['provenance'] = {'split_1_11_v1_sha256': ctx['split_sha'], 'n_tem_frames': len(tem),
                             'n_sbfsem_slices': len(sbf), 'smoke': bool(args.smoke),
                             'max_sites': dict(A.MAX_SITES), 'n_reserved_frames_read': 0}
    for res in tem:
        m, px = res['morphometry'], res['job']['px']
        if payload['gmm'] is not None and px <= A.HIGH_MAG_MAX_PX_NM:
            m['archetype_projection'] = MC.project_archetypes(res['site_records'], payload, px)
        else:
            m['archetype_projection'] = {
                'available': False, 'low_mag_ood_flag': bool(px > MC.LOW_MAG_OOD_PX_NM),
                'low_mag_ood_px_nm': MC.LOW_MAG_OOD_PX_NM,
                'note': 'low-magnification frame: held separate in low_mag_ood, never projected'
                        if px > A.HIGH_MAG_MAX_PX_NM else 'no fitted model'}
    if sbf:
        blk = payload['sbfsem_3d']
        _sbf_archetypes(sbf, asg['sbfsem_3d'], blk['gmm']['k'] if blk.get('valid') else 0)

    # ---- atlas rows, summary, catalogue
    cross_by = {p['frame_id']: p['counts'] for p in (crosscheck or {}).get('per_slice', [])}
    unres_cross = (crosscheck or {}).get('unresolved_other_3d_crosscheck') or {}
    unres_by = {p['frame_id']: p['counts'] for p in unres_cross.get('per_slice', [])}
    rows = []
    for res in results:
        j = res['job']
        rows.append(A.frame_atlas_row(res['morphometry'], {
            'role': j['role'], 'fold': j['fold'], 'logit_source': j['logit_source'],
            'uncertainty': res['uncertainty'], 'image_sha256': res['image']['sha256'],
            'slice_index': j.get('slice_index'), 'registration_shift_norm_px': j.get('shift_norm'),
            'crosscheck': cross_by.get(res['frame_id']),
            'crosscheck_unresolved_other': unres_by.get(res['frame_id'])}))
    morphs = {r['frame_id']: r['morphometry'] for r in results}
    recs_by = {r['frame_id']: r['site_records'] for r in results}
    atlas = A.summarize_atlas(rows, morphs, recs_by)
    catalogue = A.build_irregularity_catalogue(
        [{'frame_id': r['frame_id'], 'modality': r['job']['modality'], 'pixel_size_nm': r['job']['px'],
          'irregularities': r['irregularities']} for r in results], crosscheck)
    crops = A.select_top_crops(catalogue)
    job_by = {j['fid']: j for j in jobs}
    catalogue['top_hotspot_crops'] = export_crops(ctx, crops, job_by, ledger)
    catalogue['n_reserved_frames_read'] = 0

    # ---- per-frame outputs (sites.csv / morphometry.json / irregularities.json beside the QC overlay)
    if not args.no_frame_outputs:
        for res in results:
            d = ctx['frames_dir'] / res['frame_id']
            d.mkdir(parents=True, exist_ok=True)
            MC.write_sites_csv(d / 'sites.csv', res['site_records'])
            write_json(d / 'morphometry.json', dict(res['morphometry'], qc_overlay=res['qc_overlay']))
            write_json(d / 'irregularities.json', res['irregularities'])

    figures = make_figures(ctx, payload, asg, rows, results)
    out = ctx['out_dir']
    out.mkdir(parents=True, exist_ok=True)
    files = {'atlas_frames.csv': A.write_atlas_csv(out / 'atlas_frames.csv', rows)}
    catalogue['figures_dir'] = rel(ctx['fig_dir'])
    payload['figures'] = [f for f in figures if 'pca' in f['name'] or 'eigen' in f['name']
                          or 'confounder' in f['name'] or 'sbfsem' in f['name']]
    files['eigenmodes_m5b.json'] = A.write_json_with_sidecar(out / 'eigenmodes_m5b.json', payload)
    files['irregularity_catalogue.json'] = A.write_json_with_sidecar(out / 'irregularity_catalogue.json', catalogue)
    man_path = ctx['run_dir'] / 'infer_manifest.json'
    man = json.loads(man_path.read_text(encoding='utf-8')) if man_path.is_file() else {}
    cpu_s = time.perf_counter() - t_start
    led = update_gpu_ledger(ctx, {'cpu_analysis_wall': cpu_s}, {'workers': int(args.workers)})
    read_ledger = ledger.report()
    tm, sm = payload['tem_high_mag'], payload.get('sbfsem_3d') or {}
    ca = payload['confounder_audit']
    summary = {
        'schema': A.SCHEMA, 'decisions': list(A.DECISIONS),
        'title': 'DEC-41e v1.1 E2 specimen atlas (RD-M5b), Round 2 (DEC-41e.3)',
        'round': 2,
        'round2_remediation': {
            'decision': 'DEC-41e.3', 'review': ROUND1_REVIEW, 'review_verdict': 'REJECT',
            'findings_addressed': ['MF-1', 'MF-2', 'MF-3', 'SF-1'],
            'round1_receipt': {'folder': ROUND1_OUT_REL, 'commit': ROUND1_COMMIT, 'sha256_before': round1_before,
                               'note': 'preserved, never written by this run; hashed before and after'}},
        'smoke': bool(args.smoke), 'command': ctx['command'], 'commit': git_commit(),
        'code_note': 'the Round 2 (DEC-41e.3) edits are working-tree changes on top of the commit; the SHA-256 of '
                     'every E2 source file as run is listed in source_sha256',
        'source_sha256': source_hashes(), 'split_1_11_v1_sha256': ctx['split_sha'],
        'frozen_inputs': {k: dict(v, verified_before=True) for k, v in frozen_before.items()},
        'split_label': 'dev (single specimen Os80_IIb; the 26 pool frames are unlabelled, non-strictly-fresh; '
                       'no held-out or fresh case)',
        'n_images': len(rows), 'n_tem': len(tem), 'n_sbfsem': len(sbf),
        'n_reserved_frames_read': read_ledger['n_reserved_frames_read'],
        'os80_iib_05_read': read_ledger['os80_iib_05_read'], 'read_ledger': read_ledger,
        'max_sites': dict(A.MAX_SITES), 'max_sites_note': A.MAX_SITES_NOTE,
        'thresholds': {'dev_cv_fold_cal_mean_logit': dict(FOLD_CAL_MEAN_LOGIT), 'pool26_logit': POOL_LOGIT_THR,
                       'sbfsem_logit': SBF_LOGIT_THR, 'fold_cal_verification': fold_cal},
        'anti_leakage_fix_1': {
            'dev_cv': 'saved out-of-fold 3-seed logits only; within_fold_3seed_std from the 3 seed probabilities; '
                      'cross_fold_12ckpt_std = null',
            'pool26': 'frozen 12-checkpoint C2 ensemble (no pool frame was a C2 training input); both spreads kept',
            'sbfsem': 'saved RD-M3 Part B seed-mean logits; 3-seed spread from the three Part B checkpoints'},
        'inference': {k: man.get(k) for k in ('device_name', 'batch', 'amp', 'torch', 'backbone', 'c2_checkpoints',
                                              'sbfsem_checkpoints', 'parity_tem', 'gpu_parts_s',
                                              'pool26_definitions', 'sbfsem_definitions')},
        'inference_caches': {'pool26': man.get('pool26'), 'sbfsem': man.get('sbfsem'),
                             'manifest': rel(man_path)},
        'cache_verification': cache_check,
        'atlas': atlas,
        'level3_eigenmodes': {
            'file': 'eigenmodes_m5b.json', 'feature_names': list(A.PHYS_FEATURES_TEM),
            'excluded_qa_covariates': list(A.EXCLUDED_FROM_FEATURES),
            'tem_high_mag': ({'n_sites': tm['n_sites'], 'n_frames_with_fit_sites': tm['n_frames_with_fit_sites'],
                              'n_components': tm.get('n_components'),
                              'selected_k': (tm.get('model_selection') or {}).get('selected_k'),
                              'bic_by_k': {k: v['bic'] for k, v in
                                           ((tm.get('model_selection') or {}).get('candidates') or {}).items()},
                              'cluster_fractions': [c['frac'] for c in tm.get('clusters', [])],
                              'cluster_mean_tau_densa_nm': [c['mean_tau_densa_nm'] for c in tm.get('clusters', [])],
                              'projection_parity_ok': (tm.get('projection_parity') or {}).get('ok'),
                              'archetype_verdict': ca['tem_high_mag']['archetypes'].get('verdict'),
                              'ultrastructure_class_verdict': ca['tem_high_mag']['ultrastructure_class']['verdict']}),
            'low_mag_ood': {k: payload['low_mag_ood'][k] for k in ('n_sites', 'n_frames', 'projected',
                                                                   'used_in_fit')},
            'sbfsem_3d': ({'n_sites': sm.get('n_sites'), 'n_components': sm.get('n_components'),
                           'selected_k': (sm.get('model_selection') or {}).get('selected_k'),
                           'archetype_verdict': ca['sbfsem_3d']['archetypes'].get('verdict'),
                           'ultrastructure_class_verdict': ca['sbfsem_3d']['ultrastructure_class']['verdict'],
                           'crosscheck_gap_classes': list(MC.SHARP_GAP_CLASSES),
                           'crosscheck_counts': (crosscheck or {}).get('counts'),
                           'n_sharp_discontinuities': (crosscheck or {}).get('n_sharp_discontinuities'),
                           'unresolved_other_crosscheck_gap_classes': list(MC.UNRESOLVED_GAP_CLASSES),
                           'unresolved_other_crosscheck_counts': unres_cross.get('counts'),
                           'n_unresolved_discontinuities': unres_cross.get('n_unresolved_discontinuities')}
                          if sbf else None)},
        'irregularity_catalogue': {
            'file': 'irregularity_catalogue.json', 'counts_by_modality': catalogue['counts_by_modality'],
            'n_sharp_flanked_focal_discontinuities': catalogue['sharp_flanked_focal_discontinuities']['n_total'],
            'n_unresolved_other_discontinuities': catalogue['unresolved_other_discontinuities']['n_total'],
            'n_top_hotspot_crops': len(catalogue['top_hotspot_crops']),
            'top_hotspot_crop_kinds': {k: sum(c['kind'] == k for c in catalogue['top_hotspot_crops'])
                                       for k in A.CROP_KINDS}},
        'simple_baselines': simple_baselines(rows, tm),
        'figures': figures, 'per_frame_outputs': None if args.no_frame_outputs else rel(ctx['frames_dir']),
        'compute': {'gpu_ledger': rel(ctx['runs'] / LEDGER_NAME), 'entry': led['entries'][LEDGER_KEY],
                    'colab_cu': 0.0, 'cpu_analysis_wall_s': round(cpu_s, 1),
                    'model_inference_in_this_run': not bool(args.analyze_only),
                    'gpu_hours_this_run': 0.0 if args.analyze_only else None,
                    'note': 'entry is the cumulative E2 ledger (all attempts); an --analyze-only run adds CPU '
                            'wall time only'},
        'h1_2b_status_unchanged': 'UNRESOLVED', 'claim_ceiling': CA.DEC39_CLAIM_CEILING,
        'caveats': list(A.CAVEATS), 'attribution': MC.ATTRIBUTION, 'outputs': files}
    frozen_after = verify_frozen(ctx)
    for k in summary['frozen_inputs']:
        summary['frozen_inputs'][k]['verified_after'] = bool(frozen_after[k]['verified'])
    if round1_receipt_hashes() != round1_before:
        raise SystemExit(f'HARD STOP: the Round 1 receipt {ROUND1_OUT_REL} changed during the analysis')
    summary['round2_remediation']['round1_receipt']['unchanged_after'] = True
    S3.validate_zpitch_pair(S3.json_safe(summary))
    files['atlas_summary.json'] = A.write_json_with_sidecar(out / 'atlas_summary.json', summary)
    (out / 'NOTES.md').write_text(render_notes(summary, payload, catalogue, rows), encoding='utf-8')
    log(f'wrote {rel(out)}/ ({len(rows)} images, {atlas["n_sites_total"]} sites) in {cpu_s:.0f} s')
    return summary


def simple_baselines(rows: Sequence[Mapping[str, Any]], tm: Mapping[str, Any]) -> dict[str, Any]:
    """Plain comparators shown beside the atlas (B-5): the frozen DEC-41d raw-brush width on the 8 dev frames and
    the single-Gaussian / k-means references of the mixture."""
    out: dict[str, Any] = {}
    try:
        ref = json.loads((REPO / M4D_SUMMARY).read_text(encoding='utf-8'))['cross_modality']['tem_frame_medians_nm']
        dev = [r for r in rows if r['role'] == A.ROLE_DEV]
        out['tau_densa_dev_frames'] = {
            'frozen_dec41d_frame_median_nm': {k: ref['pooled'].get(k) for k in ('raw_brush', 'all_c2')},
            'frozen_source': M4D_SUMMARY + ' (cross_modality.tem_frame_medians_nm.pooled; read only)',
            'e2_dev_frames_unfiltered_median_of_frame_medians_nm':
                A.dist_stats([r['tau_densa_unfiltered_median_nm'] for r in dev])['median'],
            'n_dev_frames': len(dev),
            'note': 'raw_brush is the hand-brush comparator of DEC-41d; DEC-41d used per-seed masks at per-seed '
                    'cutoffs, E2 uses the 3-seed mean logit at the fold mean cutoff, so the two C2 numbers are '
                    'not the same estimator'}
    except (OSError, KeyError, ValueError) as exc:
        out['tau_densa_dev_frames'] = {'available': False, 'reason': str(exc)}
    sel = tm.get('model_selection') or {}
    out['mixture'] = {'reference_only_not_selectable': sel.get('reference_only_not_selectable'),
                      'kmeans_at_selected_k': sel.get('simple_baseline_kmeans')}
    return out


# ================================================================================================ crops ==
def export_crops(ctx: Mapping[str, Any], crops: Sequence[Mapping[str, Any]], job_by: Mapping[str, Any],
                 ledger: A.AtlasReadLedger) -> list[dict[str, Any]]:
    """Metadata-free crop cards of the selected hotspots: grey image, mask contour, hotspot box and a scale bar."""
    out = []
    cache: dict[str, dict[str, Any]] = {}
    for n, c in enumerate(crops, start=1):
        job = job_by[c['frame_id']]
        if c['frame_id'] not in cache:
            cache.clear()
            cache[c['frame_id']] = load_inputs(job, ledger)
        inp = cache[c['frame_id']]
        img, px = inp['img'], float(job['px'])
        mask = inp['pred']['logit'] >= job['thr']
        half = int(min(max(round(CROP_HALF_NM / px), 48), min(img.shape) // 2 - 1))
        r0 = int(np.clip(round(c['r_px']) - half, 0, img.shape[0] - 2 * half))
        c0 = int(np.clip(round(c['c_px']) - half, 0, img.shape[1] - 2 * half))
        sl = np.s_[r0:r0 + 2 * half, c0:c0 + 2 * half]
        rgb = S3.tint(S3.gray_u8(img[sl]), S3.contour(mask[sl]), MC.OVERLAY_COLOURS['contour'], 0.9)
        colour = MC.OVERLAY_COLOURS['discontinuity' if c['kind'].startswith('sharp') else 'irregularity']
        MC._draw_box(rgb, c['r_px'] - r0, c['c_px'] - c0, max(6, half // 10), colour)
        up = max(1, int(math.ceil(512 / (2 * half))))
        rgb = S3.upscale(rgb, up)
        bar = 200.0 if px <= A.HIGH_MAG_MAX_PX_NM else 1000.0
        rgb = S3.draw_scale_bar(rgb, px / up, bar, f'{bar:g} nm')
        name = f'hotspot_{n:02d}_{c["kind"]}_{c["frame_id"][-12:]}.png'
        info = MC.write_png_rgb(ctx['fig_dir'] / 'hotspot_crops' / name, np.asarray(rgb)[..., :3])
        out.append(dict(c, card=n, path=rel(ctx['fig_dir'] / 'hotspot_crops' / name), sha256=info['sha256'],
                        chunks=info['chunks'], metadata_stripped=True, crop_box_rc=[r0, c0, 2 * half, 2 * half],
                        upscale=up, scale_bar_nm=bar,
                        legend='green: predicted mask contour; red box: sharp-flanked discontinuity candidate '
                               '(G_candidate only); yellow box: width / curvature hotspot'))
    return out


# ================================================================================================ figures ==
def make_figures(ctx: Mapping[str, Any], payload: Mapping[str, Any], asg: Mapping[str, Any],
                 rows: Sequence[Mapping[str, Any]], results: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Static PNG figures (``IHDR`` / ``IDAT`` / ``IEND`` only). ``matplotlib`` is imported here."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': AXIS, 'axes.labelcolor': INK2, 'text.color': INK,
                         'xtick.color': INK2, 'ytick.color': INK2, 'axes.titlesize': 10, 'axes.titleweight': 'bold',
                         'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                         'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
                         'figure.facecolor': 'white', 'axes.facecolor': 'white', 'legend.frameon': False})
    out: list[dict[str, Any]] = []
    credit = 'MIC Hackathon 3 · 1.11 · Os80_IIb (CC-BY-4.0) · apparent 2D widths, development images only'

    def save(fig, name: str, caption: str) -> None:
        fig.get_layout_engine().set(rect=(0.0, 0.05, 1.0, 0.95))
        fig.text(0.995, 0.006, credit, ha='right', va='bottom', fontsize=6.5, color=INK2)
        fig.canvas.draw()
        rgb = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        plt.close(fig)
        info = MC.write_png_rgb(ctx['fig_dir'] / name, rgb)
        out.append({'name': name, 'path': rel(ctx['fig_dir'] / name), 'sha256': info['sha256'],
                    'chunks': info['chunks'], 'metadata_stripped': True, 'caption': caption})

    def short(fid: str) -> str:
        return fid[-4:] if fid.startswith('03_') else fid[-2:]

    # ---- 1. PCA plane: one small panel per cluster (grey = all fitted sites) + BIC by K
    for key, tag, title in (('tem_high_mag', 'tem', 'TEM ≤ 7.35 nm/px, 7 features'),
                            ('sbfsem_3d', 'sbfsem', 'SBF-SEM 7 slices, 9 features')):
        blk, rw = payload.get(key), asg.get(key)
        if not blk or not blk.get('valid') or rw is None:
            continue
        k = blk['gmm']['k']
        sc, lab = rw['scores'], rw['labels']
        idx = np.unique(np.linspace(0, len(sc) - 1, min(len(sc), 6000)).round().astype(int))
        evr = blk['explained_variance_ratio']
        fig, axes = plt.subplots(1, k + 1, figsize=(3.0 * (k + 1), 3.3), dpi=150, layout='constrained')
        lim = [np.percentile(sc[:, j], (0.5, 99.5)) for j in (0, 1)]
        for c in range(k):
            ax = axes[c]
            ax.scatter(sc[idx, 0], sc[idx, 1], s=3, color=GREY_PTS, linewidths=0, rasterized=True)
            sel = idx[lab[idx] == c]
            ax.scatter(sc[sel, 0], sc[sel, 1], s=4, color=SERIES[0], linewidths=0, rasterized=True)
            cl = blk['clusters'][c]
            ax.set_title(f'Cluster {c} · {100 * cl["frac"]:.0f}% of sites', loc='left')
            ax.text(0.03, 0.97, f'mean apparent τ_densa {cl["mean_tau_densa_nm"]:.0f} nm', transform=ax.transAxes,
                    va='top', fontsize=8, color=INK2)
            ax.set(xlim=lim[0], ylim=lim[1], xlabel=f'PC1 ({100 * evr[0]:.0f}% var.)',
                   ylabel=f'PC2 ({100 * evr[1]:.0f}% var.)' if c == 0 else '')
        ax = axes[k]
        cand = blk['model_selection']['candidates']
        ks = [v['k'] for v in cand.values()]
        bic = np.asarray([v['bic'] for v in cand.values()])
        ax.plot(ks, (bic - bic.min()) / 1e3, color=SERIES[0], lw=2, marker='o', ms=8, mec='white', mew=2)
        ax.annotate('selected', (blk['gmm']['k'], 0.0), textcoords='offset points', xytext=(0, 10), ha='center',
                    fontsize=8, color=INK)
        ax.set(title='BIC by K', xlabel='K (mixture components)', ylabel='BIC − min(BIC) (×10³)', xticks=ks)
        ax.title.set_position((0, 1))
        ax.title.set_ha('left')
        fig.suptitle(f'Level-3 eigenmodes · {title} · {blk["n_sites"]} sites · grey: all fitted sites, blue: the '
                     'cluster', x=0.01, ha='left', fontsize=10)
        save(fig, f'e2_pca_archetypes_{tag}.png',
             f'PC1-PC2 plane per GMM cluster ({title}); clusters ordered by mean apparent tau_densa; BIC by K')

    # ---- 2. loadings of PC1..PC3
    blk = payload['tem_high_mag']
    if blk.get('valid'):
        names = blk['feature_names']
        fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.2), dpi=150, layout='constrained', sharey=True)
        for j, ax in enumerate(axes):
            w = [blk['loadings'][f'PC{j + 1}'][n] for n in names]
            ax.barh(range(len(names)), w, height=0.6, color=SERIES[0])
            ax.axvline(0, color=AXIS, lw=1)
            ax.set_yticks(range(len(names)), names)
            ax.invert_yaxis()
            ax.grid(axis='y', visible=False)
            ax.set(xlim=(-1, 1), xlabel='loading')
            ax.set_title(f'PC{j + 1} · {100 * blk["explained_variance_ratio"][j]:.0f}% of variance', loc='left')
        fig.suptitle('Eigenmode loadings · TEM ≤ 7.35 nm/px · standardised physical features (ensemble spread '
                     'excluded)', x=0.01, ha='left', fontsize=10)
        save(fig, 'e2_eigenmode_loadings_tem.png', 'Loadings of the first three principal components (TEM model)')

    # ---- 3. confounder matrix: statistic / threshold per target and covariate
    cmap = LinearSegmentedColormap.from_list('blue_seq', BLUE_RAMP)
    for key, tag, title in (('tem_high_mag', 'tem', 'TEM ≤ 7.35 nm/px'), ('sbfsem_3d', 'sbfsem', 'SBF-SEM')):
        aud = (payload['confounder_audit'].get(key) or {})
        tg: dict[str, Any] = {}
        for part in ('archetypes', 'ultrastructure_class'):
            tg.update((aud.get(part) or {}).get('targets') or {})
        if not tg:
            continue
        covs = sorted({c for t in tg.values() for c in t['tests']})
        mat = np.full((len(tg), len(covs)), np.nan)
        for i, t in enumerate(tg.values()):
            for jj, c in enumerate(covs):
                test = t['tests'].get(c) or {}
                vals = [test[m] / A.CONFOUNDER_V_MAX for m in ('cramers_v', 'cramers_v_binned')
                        if test.get(m) is not None]
                vals += [test[m] / A.CONFOUNDER_ETA2_MAX for m in ('eta2', 'pearson_r2', 'eta2_binned')
                         if test.get(m) is not None]
                if vals:
                    mat[i, jj] = max(vals)
        fig, ax = plt.subplots(figsize=(1.15 * len(covs) + 2.6, 0.5 * len(tg) + 1.9), dpi=150, layout='constrained')
        im = ax.imshow(np.clip(mat, 0, 4), cmap=cmap, vmin=0, vmax=4, aspect='auto')
        ax.set_xticks(range(len(covs)), covs, rotation=30, ha='right')
        ax.set_yticks(range(len(tg)), [f'{n} · {t["verdict"].replace("CONFOUNDER_", "").lower()}'
                                       for n, t in tg.items()])
        ax.grid(False)
        for i in range(mat.shape[0]):
            for jj in range(mat.shape[1]):
                if np.isfinite(mat[i, jj]):
                    ax.text(jj, i, f'{mat[i, jj]:.1f}', ha='center', va='center', fontsize=8,
                            color='white' if mat[i, jj] >= 2.2 else INK)
                else:
                    ax.text(jj, i, 'n/a', ha='center', va='center', fontsize=7, color=INK2)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks(np.arange(-.5, len(covs)), minor=True)
        ax.set_yticks(np.arange(-.5, len(tg)), minor=True)
        ax.grid(which='minor', color='white', linewidth=2)
        ax.tick_params(which='minor', length=0)
        cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
        cb.set_label('largest statistic ÷ its threshold (≥ 1 = tracked)')
        cb.outline.set_visible(False)
        ax.set_title(f'Confounder falsification matrix · {title} · V threshold {A.CONFOUNDER_V_MAX}, η² / r² '
                     f'threshold {A.CONFOUNDER_ETA2_MAX}', loc='left')
        save(fig, f'e2_confounder_matrix_{tag}.png',
             f'Largest confounder statistic relative to its threshold per target and covariate ({title})')

    # ---- 4. ultrastructure taxonomy per image (measurable pitch)
    hi = [r for r in rows if r['ultra_available'] and r['ultra_n_valid_bm_sites']]
    if hi:
        hi = sorted(hi, key=lambda r: (r['modality'] != 'tem', float(r['pixel_size_nm']), r['frame_id']))
        classes = list(MC.ULTRA_ACTIVE_CLASSES)
        labels = ['classic trilaminar', 'single compact dark band', 'broad / oblique grazing ramp']
        fig, ax = plt.subplots(figsize=(11.5, 0.24 * len(hi) + 1.6), dpi=150, layout='constrained')
        left = np.zeros(len(hi))
        for c, lab_, col in zip(classes, labels, SERIES):
            v = np.asarray([r[f'ultra_{c}_frac'] or 0.0 for r in hi])
            ax.barh(range(len(hi)), v, left=left, height=0.72, color=col, edgecolor='white', linewidth=1.5,
                    label=lab_)
            left += v
        ax.set_yticks(range(len(hi)), [f'{"SBF " if r["modality"] != "tem" else ""}{short(r["frame_id"])} · '
                                       f'{float(r["pixel_size_nm"]):.2f} nm/px' for r in hi], fontsize=7)
        ax.invert_yaxis()
        ax.grid(axis='y', visible=False)
        ax.set(xlim=(0, 1), xlabel='share of valid BM sites')
        ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3)
        ax.set_title('Ultrastructure profile classes per image (DEC-41e.2 rule) · apparent profiles, for review',
                     loc='left', pad=22)
        save(fig, 'e2_ultrastructure_taxonomy.png', 'Share of the three ultrastructure profile classes per image')

    # ---- 5. atlas overview: width, split-paired share and continuity bracket per image
    order = sorted(rows, key=lambda r: (r['modality'] != 'tem', float(r['pixel_size_nm']), r['frame_id']))
    xs = np.arange(len(order))
    ticks = [f'{"S" if r["modality"] != "tem" else ""}{short(r["frame_id"])}' for r in order]
    fig, axes = plt.subplots(3, 1, figsize=(12, 7.6), dpi=150, layout='constrained', sharex=True)
    ax = axes[0]
    med = np.asarray([A._nan(r['tau_densa_unfiltered_median_nm']) for r in order])
    lo = np.asarray([A._nan(r['tau_densa_unfiltered_p10_nm']) for r in order])
    hi_ = np.asarray([A._nan(r['tau_densa_unfiltered_p90_nm']) for r in order])
    ok = np.isfinite(med)
    ax.vlines(xs[ok], lo[ok], hi_[ok], color=SERIES[0], lw=2, alpha=0.45)
    ax.scatter(xs[ok], med[ok], s=36, color=SERIES[0], edgecolors='white', linewidths=1.5, zorder=3)
    for x in xs[~ok]:
        ax.text(x, 0.04, 'abstained', rotation=90, ha='center', va='bottom', fontsize=7, color=INK2,
                transform=ax.get_xaxis_transform())
    ax.set(ylabel='apparent τ_densa (nm)')
    ax.set_title('Apparent lamina-densa width per image · median with p10–p90 (M_dual + M_grazing sites) · '
                 'abstained above 10 nm/px', loc='left')
    ax = axes[1]
    ax.bar(xs, [100 * (r['split_paired_site_frac'] or 0.0) for r in order], width=0.62, color=SERIES[0])
    ax.set(ylabel='split-paired sites (%)')
    ax.set_title('Dual-lamina topology · share of sites with a second band 100–600 nm away', loc='left')
    ax = axes[2]
    clo = np.asarray([A._nan(r['C_lo']) for r in order])
    chi = np.asarray([A._nan(r['C_hi']) for r in order])
    ok = np.isfinite(clo) & np.isfinite(chi)
    ax.vlines(xs[ok], clo[ok], chi[ok], color=SERIES[0], lw=5)
    ax.scatter(xs[ok], chi[ok], s=14, color=SERIES[0], zorder=3)
    ax.set(ylabel='continuity [C_lo, C_hi]', ylim=(0, 1.02))
    ax.set_title('Continuity bracket per image', loc='left')
    ax.set_xticks(xs, ticks, rotation=90, fontsize=7)
    ax.set_xlabel('image (TEM frame number, sorted by pixel size; S = SBF-SEM slice)')
    save(fig, 'e2_atlas_overview.png', 'Per-image apparent width, split-paired share and continuity bracket')

    # ---- 6. SBF-SEM 3D: persistence, drift, cross-check and dual Z-pitch width per cluster
    sb = payload.get('sbfsem_3d')
    if sb and sb.get('z_feature_summary'):
        per = sb['z_feature_summary']['per_slice']
        sl = [short(r['frame_id']) for r in results if r['job']['modality'] == 'sbfsem']
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), dpi=150, layout='constrained')
        ax = axes[0]
        ax.bar(range(len(per)), [100 * (p['share_persistence_ge_3'] or 0) for p in per], width=0.6, color=SERIES[0])
        ax.set_xticks(range(len(per)), sl)
        ax.set(xlabel='slice', ylabel='sites persisting ≥ 3 slices (%)', ylim=(0, 100))
        ax.set_title('Axial persistence (50 nm tolerance)', loc='left')
        ax = axes[1]
        cc = sb['focal_discontinuity_crosscheck_3d']
        if cc.get('available'):
            # two separate series: verified sharp-flanked gaps (G_candidate) and the unresolved residual gaps
            # (G_unresolved_other); the second series is never labelled sharp-flanked (DEC-41e.3)
            lab_ = ['3D-bounded opening', 'multi-slice gap', 'single slice / edge']
            un = cc.get('unresolved_other_3d_crosscheck') or {}
            series = [(f'sharp-flanked (G_candidate), n = {cc["n_sharp_discontinuities"]}', cc['counts'], SERIES[0])]
            if un.get('available'):
                series.append((f'unresolved residual (G_unresolved_other), n = '
                               f'{un["n_unresolved_discontinuities"]}', un['counts'], SERIES[1]))
            bar_h = 0.36
            top = max([v for _, cnt, _ in series for v in cnt.values()] + [1])
            for jj, (name, cnt, col) in enumerate(series):
                ys = np.arange(3) + (jj - (len(series) - 1) / 2) * (bar_h + 0.04)
                ax.barh(ys, [cnt[c] for c in cc['classes']], height=bar_h, color=col, label=name)
                for y, c in zip(ys, cc['classes']):
                    ax.text(cnt[c] + 0.01 * top, y, f'{cnt[c]}', va='center', fontsize=8)
            ax.set_yticks(range(3), lab_)
            ax.invert_yaxis()
            ax.grid(axis='y', visible=False)
            ax.set(xlabel='gaps per cross-check class (count)', xlim=(0, 1.15 * top))
            ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=1, fontsize=7.5)
        ax.set_title('z − 1, z, z + 1 cross-check by gap class', loc='left', pad=34)
        ax = axes[2]
        zw = sb.get('z_pitch_widths')
        if zw:
            cl = zw['clusters']
            for jj, (pitch, col) in enumerate(zip(('50_nm', '70_nm'), SERIES[:2])):
                v = [c['thickness_3d_normal']['z_pitch_pair_nm'][pitch]['median_nm'] or 0 for c in cl]
                ax.bar(np.arange(len(cl)) + (jj - 0.5) * 0.36, v, 0.32, color=col,
                       label=f'Z pitch {pitch.replace("_", " ")}')
            ax.set_xticks(range(len(cl)), [f'cluster {c["cluster"]}' for c in cl])
            ax.grid(axis='x', visible=False)
            ax.set(ylabel='apparent 3D-normal width, median (nm)', ylim=(0, 1.3 * max(ax.get_ylim()[1], 1.0)))
            ax.legend(loc='upper left', ncol=2)
        ax.set_title('Width at both Z pitches (DEC-39)', loc='left')
        save(fig, 'e2_sbfsem_3d.png', 'SBF-SEM axial persistence, 3D cross-check of the sharp-flanked '
                                      '(G_candidate) gaps and, as a separate series, of the unresolved residual '
                                      '(G_unresolved_other) gaps, and the apparent 3D-normal width per cluster at '
                                      '50 nm and 70 nm Z pitch')
    return out


# ================================================================================================ notes ==
def _n(v: Any, nd: int = 1) -> str:
    x = A._f(v)
    return 'n/a' if x is None else f'{x:.{nd}f}'


def _dom(d: Mapping[str, Any] | None) -> str:
    if not d:
        return 'n/a'
    tgt = f' on {d["target"]}' if d.get('target') else ''
    return f'`{d["test"]}` = {d["value"]:.3f}{tgt}'


def _cov_line(block: Mapping[str, Any], cov: str) -> str:
    """One covariate across the targets of an audit block: the largest statistic per target with its ``n``."""
    parts = []
    for name, t in (block.get('targets') or {}).items():
        test = (t.get('tests') or {}).get(cov)
        if not test:
            continue
        vals = [(test[m], m) for m in ('cramers_v', 'cramers_v_binned', 'eta2', 'pearson_r2', 'eta2_binned')
                if test.get(m) is not None]
        parts.append(f'{name} {max(vals)[1]} {max(vals)[0]:.3f} (n = {test["n"]})' if vals
                     else f'{name} n/a (n = {test["n"]})')
    return '; '.join(parts) or 'not audited'


def _nz(d: Mapping[str, int]) -> str:
    return ', '.join(f'`{k}` {v}' for k, v in d.items() if v) or 'none'


def render_notes(s: Mapping[str, Any], payload: Mapping[str, Any], cat: Mapping[str, Any],
                 rows: Sequence[Mapping[str, Any]]) -> str:
    at = s['atlas']
    hi, sb, lo = (at['measurable_pitch_le_7_35']['tem'], at['measurable_pitch_le_7_35']['sbfsem'],
                  at['detection_only_gt_10']['tem'])
    tm = payload['tem_high_mag']
    ca = payload['confounder_audit']
    cv = s['cache_verification']
    r1 = s['round2_remediation']['round1_receipt']
    sharp_cat, unres_cat = cat['sharp_flanked_focal_discontinuities'], cat['unresolved_other_discontinuities']
    L = ['# DEC-41e v1.1 E2: 41-image specimen atlas and Level-3 eigenmodes (RD-M5b), Round 2', '',
         f'{"SMOKE RUN (3-frame subset). " if s["smoke"] else ""}Split: **dev** only. One human lung specimen '
         '(`Os80_IIb`, CC-BY-4.0). The 26 pool frames are unlabelled and non-strictly-fresh. Nothing here is a '
         'held-out or fresh result. Apparent 2D widths only (DEC-39).', '',
         '## Round 2 (DEC-41e.3): what changed against Round 1', '',
         f'Round 1 is preserved unchanged in `{r1["folder"]}/` (commit `{r1["commit"]}`; '
         f'{len(r1["sha256_before"])} files hashed before and after this run, identical). Its blind review '
         f'`{ROUND1_REVIEW}` returned `VERDICT: REJECT` with three MUST_FIX and one SHOULD_FIX finding. This folder '
         'is the CPU-only re-analysis of the same cached logits (no new inference).', '',
         f'- **MF-1.** Sharp-flanked focal discontinuities are `G_candidate` gaps only: '
         f'**{sharp_cat["n_total"]}** on the {s["n_images"]} images. The residual `G_unresolved_other` gaps '
         f'(unverified flanks) are a separate bucket: **{unres_cat["n_total"]:,}** ('
         + ', '.join(f'{m} {v["unresolved_other_discontinuities"]}' for m, v in cat['counts_by_modality'].items())
         + '). Round 1 reported these as sharp-flanked; that label was wrong.',
         '- **MF-2.** Above 10 nm/px the per-site `tau_densa_nm`, `tau_rail_nm`, `flank_asymmetry_nm` and '
         '`qa_z_thick` are abstained (empty cells in `sites.csv`).',
         '- **MF-3.** `ensemble_std` is a continuous covariate of the TEM and the SBF-SEM confounder audit; the '
         'PCA / GMM feature vectors stay 7D / 9D.',
         f'- **SF-1.** Cache provenance: {cv["n_pool26_verified"]} pool and {cv["n_sbfsem_verified"]} SBF-SEM seed '
         f'caches equal their `infer_manifest.json` SHA-256 before loading; {cv["n_dev_oof_hashed"]} dev OOF files '
         f'and the SBF-SEM seed-mean stack are hashed at the start and again when opened '
         f'(`read_ledger.derived_files`; {s["read_ledger"]["n_derived_sha256_recorded"]} digests recorded, '
         f'{s["read_ledger"]["n_derived_sha256_verified"]} verified against the manifest).', '',
         '## What was run', '',
         f'- Command: `{s["command"]}`',
         f'- Commit `{s["commit"]}` plus uncommitted Round 2 working-tree edits; the sources as run are hashed in '
         '`atlas_summary.json` (`source_sha256`).',
         f'- Frozen `split_1_11_v1.json` SHA-256 `{s["split_1_11_v1_sha256"]}`; the four frozen baseline digests '
         '(`summary_m3`, `summary_m4`, `dev_grazing_diagnostic`, `gpu_budget_ledger`) verified before and after.',
         f'- Images: {s["n_tem"]} TEM + {s["n_sbfsem"]} SBF-SEM = {s["n_images"]}. Reserved frames read: '
         f'**{s["n_reserved_frames_read"]}**; fold-locked frames read: '
         f'{len(s["read_ledger"]["fold_locked_frames_read"])}; `Os80_IIb_05` read: {s["os80_iib_05_read"]}. '
         f'{s["read_ledger"]["n_png_sha256_verified"]} PNG payloads SHA-256 verified.',
         f'- Site cap: TEM {s["max_sites"]["tem"]}, SBF-SEM {s["max_sites"]["sbfsem"]}. {s["max_sites_note"]}.',
         '- Logits: dev CV frames use the saved out-of-fold 3-seed logits at the fold mean `fold_cal` cutoff '
         f'(F0 {FOLD_CAL_MEAN_LOGIT["F0"]}, F1-F3 {FOLD_CAL_MEAN_LOGIT["F1"]}); pool frames use the frozen '
         f'12-checkpoint C2 mean logit at {POOL_LOGIT_THR}; SBF-SEM uses the saved Part B seed-mean logits at '
         f'{SBF_LOGIT_THR}.']
    inf = s['inference']
    if inf.get('parity_tem'):
        p = inf['parity_tem']
        L.append(f'- Inference parity (dev, `{p["frame"]}`, `{p["checkpoint"]}` against its saved out-of-fold '
                 f'logit): max |Δlogit| {p["max_abs_logit_diff"]:.4f}, mask IoU {p["mask_iou_at_fold_cutoff"]:.5f}.')
    sbc = (s['inference_caches'].get('sbfsem') or {})
    if sbc:
        ious = [v['parity_vs_saved_seedmean']['mask_iou_at_cutoff'] for v in sbc.values()]
        L.append(f'- SBF-SEM re-inference against the saved seed-mean logits: mask IoU {min(ious):.5f} to '
                 f'{max(ious):.5f} over {len(ious)} slices (the saved logits stay the mask source).')
    e = s['compute']['entry']
    L += [('- Compute, this run: CPU only, 0.0 GPU-h, ' if not s['compute']['model_inference_in_this_run']
           else '- Compute, this run: model inference and CPU analysis, ')
          + f'CPU analysis {s["compute"]["cpu_analysis_wall_s"]} s. Cumulative E2 ledger '
          f'`{s["compute"]["gpu_ledger"]}`: GPU {e.get("gpu_hours")} h on {e.get("device")} (local, 0 Colab CU; '
          'the inference step that wrote the caches).', '',
          '## Not run / not verified', '',
          '- No held-out or fresh case exists for this specimen; no label was used; no accuracy is claimed.',
          '- The reserved pool stays sealed; `H1-2b` stays `UNRESOLVED`.',
          '- No model inference was re-run: the pool and SBF-SEM caches of the Round 1 inference step are reused '
          'after the SHA-256 check.',
          '- No blind review of this Round 2 folder has been run yet.', '',
          '## Atlas (dev; `atlas_frames.csv`, `atlas_summary.json`)', '',
          '| Stratum | Images | Sites | Centreline (um) | Mask area per image, median (%) | τ_densa per-image '
          'median, M_dual + M_grazing (nm) | Split-paired sites | C_lo / C_hi (median) |',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, st in (('TEM ≤ 7.35 nm/px', hi), ('SBF-SEM 7 nm/px', sb), ('TEM > 10 nm/px (detection only)', lo)):
        th = st.get('sub_lamina_thickness')
        tau = (f'{_n(th["per_image_median_nm"]["tau_densa_unfiltered"]["median"])} '
               f'(IQR {_n(th["per_image_median_nm"]["tau_densa_unfiltered"]["iqr"])})' if th else 'abstained (null)')
        dl = st['dual_lamina_topology']
        L.append(f'| {name} | {st["n_images"]} | {st["n_sites"]} | '
                 f'{_n(st["detection"]["centerline_length_um_total"])} | '
                 f'{_n(st["detection"]["mask_area_pct_per_image"]["median"], 2)} | {tau} | '
                 f'{_n(100 * (dl["split_paired_site_frac"] or 0))}% | '
                 f'{_n(st["continuity"]["C_lo_per_image"]["median"], 3)} / '
                 f'{_n(st["continuity"]["C_hi_per_image"]["median"], 3)} |')
    n_dual = sum(int(r['tau_densa_n_sites_M_dual'] or 0) for r in rows)
    L += ['', 'TEM and SBF-SEM are separate modalities and are never pooled. Above 10 nm/px the sub-lamina widths '
          'and the ultrastructure classes are `null` by construction.', '',
          f'Strict `M_dual` sites: {n_dual} of {at["n_sites_total"]}. The frozen `w_sharp` gate labels nearly every '
          'site of this stained tissue `M_grazing` (as recorded in DEC-41c.1), so the widths above are the '
          'unfiltered `M_dual + M_grazing` comparator and the strict `M_dual` width columns of `atlas_frames.csv` '
          'are almost all empty. The same gate decides the gap classes: a gap is `G_candidate` only when both '
          f'endpoints have a sharp dual flank, so `M_dual` ≈ 0 and `G_candidate` = {sharp_cat["n_total"]} have '
          'one cause, the frozen `w_sharp` gate on stained tissue (DEC-41c.1). Neither number says that the '
          'membrane has no thin, thick or interrupted places.', '']
    ut = hi.get('ultrastructure_taxonomy')
    if ut:
        f = ut['valid_bm_fractions']
        L += ['Ultrastructure classes (TEM ≤ 7.35 nm/px, pooled valid BM sites, DEC-41e.2 rule): '
              + ', '.join(f'{k} {_n(100 * (v or 0))}%' for k, v in f.items())
              + f' (n = {ut["n_valid_bm_sites"]}). Confounder label: '
                f'**{ca["tem_high_mag"]["ultrastructure_class"]["verdict"]}** (dominant: '
                + _dom(ca['tem_high_mag']['ultrastructure_class']['targets']['ultrastructure_class']
                       ['dominant_confounder']) + '). By tier: '
              + '; '.join(f'{k} nm/px ({v["n_images"]} frames): trilaminar '
                          f'{_n(100 * (v["ultrastructure"]["valid_bm_fractions"]["classic_trilaminar"] or 0))}%, '
                          f'τ_densa {_n(v["tau_densa_unfiltered_per_image_median_nm"]["median"])} nm'
                          for k, v in hi['by_tier'].items()) + '.', '']
    bl = s['simple_baselines'].get('tau_densa_dev_frames') or {}
    if bl.get('frozen_dec41d_frame_median_nm'):
        fr = bl['frozen_dec41d_frame_median_nm']
        L += [f'Plain comparator (B-5, dev, n = {bl["n_dev_frames"]} frames): frozen DEC-41d hand-brush frame '
              f'median {_n(fr.get("raw_brush"))} nm and DEC-41d C2 {_n(fr.get("all_c2"))} nm '
              f'(`{M4D_SUMMARY}`); E2 dev frames {_n(bl["e2_dev_frames_unfiltered_median_of_frame_medians_nm"])} nm. '
              + bl['note'] + '.', '']
    L += ['## Level-3 eigenmodes (dev; `eigenmodes_m5b.json`)', '']
    if tm.get('valid'):
        sel = tm['model_selection']
        arch = ca['tem_high_mag']['archetypes']
        L += [f'- Features (7, standardised): `{", ".join(tm["feature_names"])}`. `ensemble_std` and the two '
              'ensemble-spread maps are excluded from the features and audited as three separate covariates.',
              f'- Sites: {tm["n_sites"]} from {tm["n_frames_with_fit_sites"]} high-magnification frames '
              f'({tm["n_excluded_non_finite"]} sites of the BM site classes dropped for a non-finite feature; '
              f'missing by feature: {_nz(tm["n_missing_by_feature"])}).',
              f'- PCA: {tm["n_components"]} components kept (cumulative variance '
              f'{_n(100 * tm["cumulative_explained_variance"][tm["n_components"] - 1])}%).',
              '- GMM (full covariance, seed 42, reg_covar 1e-5): '
              + '; '.join(f'K={v["k"]} BIC {v["bic"]:.0f}, AIC {v["aic"]:.0f}, silhouette '
                          f'{_n(v["silhouette_subsample"], 3)}' for v in sel['candidates'].values())
              + f'. Selected K = **{sel["selected_k"]}** (lowest BIC).',
              '- Clusters (ordered by mean apparent τ_densa): '
              + '; '.join(f'{c["cluster"]}: {_n(100 * c["frac"])}% of sites, mean τ_densa '
                          f'{_n(c["mean_tau_densa_nm"])} nm, split-paired {_n(100 * (c["split_paired_frac"] or 0))}%, '
                          f'median curvature {_n(c["raw_feature_stats"]["curvature_rad_per_um"]["median"], 2)} rad/um, '
                          f'median lamina_rara_contrast '
                          f'{_n(c["raw_feature_stats"]["lamina_rara_contrast"]["median"], 2)}, {c["n_frames"]} frames'
                          for c in tm['clusters']) + '.',
              '- Reading the clusters: shares of exact zeros among the fitted sites are '
              + ', '.join(f'`{k}` {_n(100 * v)}%' for k, v in tm['share_of_exact_zeros_by_feature'].items()
                          if v >= 0.05)
              + '. ' + tm['zero_inflation_note'][0].upper() + tm['zero_inflation_note'][1:] + '. Compare the '
                'split-paired share and the median curvature per cluster above with the small spread of the '
                'cluster mean widths before reading a cluster as a width class.',
              *([f'- The lowest BIC is at K = {sel["selected_k"]}, the upper end of the pre-registered range '
                 f'{sel["ks"]}: K is bounded by the range, not identified by the data.']
                if sel['selected_k'] == max(sel['ks']) else []),
              f'- Plain references: k-means at the selected K has ARI '
              f'{_n(sel["simple_baseline_kmeans"]["adjusted_rand_index_vs_gmm"], 3)} against the mixture; '
              + ', '.join(f'{k} BIC {v["bic"]:.0f}' for k, v in sel['reference_only_not_selectable'].items())
              + ' (not selectable).',
              f'- Confounder label of PC1-PC3 + cluster: **{arch["verdict"]}** (max V '
              f'{_n(arch["overall"]["max_cramers_v"], 3)}, max η²/r² {_n(arch["overall"]["max_eta2"], 3)}; '
              f'dominant: {_dom(arch["overall"]["dominant_confounder"])}; {arch["n_rows"]} sites, '
              f'{arch["overall"]["n_tests"]} statistics).',
              '- `ensemble_std` as a covariate (TEM): ' + _cov_line(arch, 'ensemble_std') + '; against '
              '`ultrastructure_class`: ' + _cov_line(ca['tem_high_mag']['ultrastructure_class'], 'ensemble_std')
              + '. Note: ' + ca['uncertainty_covariates']['ensemble_std_note'] + '.',
              f'- `MC.project_archetypes` re-projection of the fitted sites from the JSON file: '
              f'{tm["projection_parity"]["n_label_mismatch"]} of {tm["projection_parity"]["n_fit"]} cluster labels '
              f'differ, max |ΔPC score| {tm["projection_parity"]["max_abs_pc_score_diff"]:.1e}, QA covariates used '
              f'as features: {len(tm["projection_parity"]["qa_covariate_features_used"])}.']
    else:
        L.append(f'- TEM model not fitted: {tm.get("reason")}.')
    lm = payload['low_mag_ood']
    L.append(f'- Low magnification: {lm["n_sites"]} sites of {lm["n_frames"]} frames held separate, not fitted, '
             'not projected.')
    sm = payload.get('sbfsem_3d')
    if sm and sm.get('valid'):
        cc = sm['focal_discontinuity_crosscheck_3d']
        arch = ca['sbfsem_3d']['archetypes']
        zw = sm['z_pitch_widths']['all']['thickness_3d_normal']['z_pitch_pair_nm']
        L += [f'- SBF-SEM 3D model (9 features, {sm["n_sites"]} sites): K = '
              f'{sm["model_selection"]["selected_k"]}, {sm["n_components"]} components; label '
              f'**{arch["verdict"]}** (max V {_n(arch["overall"]["max_cramers_v"], 3)}, max η²/r² '
              f'{_n(arch["overall"]["max_eta2"], 3)}; dominant: {_dom(arch["overall"]["dominant_confounder"])}); '
              'slice_index and registration_shift_norm_px are audited; ultrastructure label '
              f'**{ca["sbfsem_3d"]["ultrastructure_class"]["verdict"]}**. '
              f'{sm["n_excluded_non_finite"]} sites of the BM classes were dropped for a non-finite feature '
              f'(missing by feature: {_nz(sm["n_missing_by_feature"])}).',
              *([f'- SBF-SEM: the lowest BIC is at K = {sm["model_selection"]["selected_k"]}, the upper end of the '
                 'pre-registered range.'] if sm['model_selection']['selected_k'] == max(sm['model_selection']['ks'])
                else []),
              f'- Apparent 3D-normal width (all fitted SBF-SEM sites): {_n(zw["50_nm"]["median_nm"])} nm at 50 nm '
              f'Z pitch and {_n(zw["70_nm"]["median_nm"])} nm at 70 nm Z pitch (both always reported, DEC-39).',
              '- `ensemble_std` as a covariate (SBF-SEM): ' + _cov_line(arch, 'ensemble_std') + '; against '
              '`ultrastructure_class`: ' + _cov_line(ca['sbfsem_3d']['ultrastructure_class'], 'ensemble_std')
              + f' ({arch["n_rows"]} fitted sites; on SBF-SEM it equals `within_fold_3seed_std`).',
              f'- 3D cross-check of sharp-flanked discontinuities (`G_candidate` only): {cc.get("counts")} '
              f'(of {cc.get("n_sharp_discontinuities")}).',
              '- 3D cross-check of the unresolved residual gaps (`G_unresolved_other`, not verified sharp-flanked, '
              f'same z − 1 / z / z + 1 geometry): {(cc.get("unresolved_other_3d_crosscheck") or {}).get("counts")} '
              f'(of {(cc.get("unresolved_other_3d_crosscheck") or {}).get("n_unresolved_discontinuities")}). A '
              '`3d_bounded_opening` here is an unverified gap that is closed above and below, for visual review; it '
              'is not a sharp-flanked discontinuity and not a pore.']
    L += ['', '## Irregularity catalogue (dev; `irregularity_catalogue.json`)', '',
          f'- (a) imaging / grazing abstentions: {cat["imaging_grazing_abstentions"]["n_grazing_gaps"]} grazing '
          f'gaps and {cat["imaging_grazing_abstentions"]["n_grazing_widening_thinning_sites"]} grazing '
          'width-outlier sites, counted and never called a break.',
          f'- (b) sharp-flanked focal discontinuities (`G_candidate` only): **{sharp_cat["n_total"]}**.',
          f'- (b\') unresolved residual discontinuities (`G_unresolved_other`, unverified flanks): '
          f'**{unres_cat["n_total"]:,}** ('
          + ', '.join(f'{m} {v["unresolved_other_discontinuities"]}' for m, v in cat['counts_by_modality'].items())
          + '); listed apart for visual review, never called sharp-flanked, never cropped as a sharp-flanked card.',
          f'- (c) continuous irregularities at strict `M_dual` sites: '
          f'{cat["continuous_structural_irregularities"]["n_attenuation_M_dual"]} thinning and '
          f'{cat["continuous_structural_irregularities"]["n_thickening_M_dual"]} thickening hotspots.',
          f'- {len(cat["top_hotspot_crops"])} metadata-free crop cards in `{cat["figures_dir"]}/hotspot_crops/` '
          '(TEM and SBF-SEM ranked separately; '
          + ', '.join(f'{m}: {sum(c["modality"] == m for c in cat["top_hotspot_crops"])}'
                      for m in sorted({c["modality"] for c in cat["top_hotspot_crops"]})) + '; by kind: '
          + (', '.join(f'`{k}` {sum(c["kind"] == k for c in cat["top_hotspot_crops"])}' for k in A.CROP_KINDS
                       if any(c['kind'] == k for c in cat['top_hotspot_crops'])) or 'none') + ').',
          '', '## Caveats', '', *[f'- {c}' for c in s['caveats']],
          '- z_thick is standardised inside each image, so the pooled hotspot order compares within-image '
          'extremeness.',
          '- `continuity_run_nm` is constant along a connected centreline component and frame-level covariates are '
          'functions of `frame_id`; read the confounder labels with that in mind.', '',
          '## R-4 model provenance', '',
          '- `src/mic_agent/bm_1_11/atlas_m5b.py`, `scripts/bm_1_11_e2_atlas.py` and the `test_dec41e_e2_*` tests '
          'were written by `claude-fable-5-2` (one Orca worker session). The Round 2 (DEC-41e.3) edits to these '
          'files, to `src/mic_agent/bm_1_11/morphometry_cli.py` and to the tests were written by '
          '`claude-fable-5-2` (another Orca worker session). No GPT or local-model delegate wrote code.',
          f'- Blind review Round 1 (`{ROUND1_REVIEW}`, a Codex session; its report says the `gpt-6.3-astra` '
          'deployment identifier was not independently verifiable): `VERDICT: REJECT`. Round 2 re-review of this '
          'folder: not yet run.', '']
    return '\n'.join(L)


# ================================================================================================ CLI ==
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog='bm_1_11_e2_atlas.py', description='DEC-41e v1.1 E2 specimen atlas (RD-M5b).')
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--infer-only', action='store_true', help='GPU step only: write the logit caches')
    mode.add_argument('--analyze-only', action='store_true', help='CPU step only: atlas from the cached logits')
    ap.add_argument('--batch', type=int, default=0,
                    help='sliding-window batch, e.g. 16 (default 0: the frozen batch, TEM 4 / SBF-SEM 8, which '
                         'reproduces the saved RD-M2b / RD-M3 logits exactly)')
    ap.add_argument('--workers', type=int, default=8, help='CPU worker processes of the analysis')
    ap.add_argument('--data-root', default=None, help='override of data/challenges_2026/1.11 (staging)')
    ap.add_argument('--weights-root', default=None, help='override of runs/1_11_rd/release_weights')
    ap.add_argument('--runs-root', default=None, help='override of runs/1_11_rd (OOF logits, caches, ledger)')
    ap.add_argument('--device', default='auto', help='auto / cuda / cpu (inference step)')
    ap.add_argument('--overwrite', action='store_true', help='re-infer frames that already have a cache')
    ap.add_argument('--no-frame-outputs', action='store_true', help='skip the per-frame sites.csv / QC overlays')
    ap.add_argument('--smoke', action='store_true', help='3-frame subset under runs/1_11_rd/dec41e_e2/smoke/')
    ap.add_argument('--out-dir', default=None,
                    help=f'receipt folder of the analysis (default: {OUT_REL}; the Round 1 folder {ROUND1_OUT_REL} '
                         'is refused)')
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.batch < 0 or args.workers < 1:
        raise SystemExit('--batch must be >= 0 and --workers positive')
    ctx = build_context(args)
    raw = list(sys.argv[1:] if argv is None else argv)
    ctx['command'] = 'PYTHONPATH=src python scripts/bm_1_11_e2_atlas.py ' + ' '.join(raw)
    verify_frozen(ctx)
    log(f'split {ctx["split_sha"][:12]} verified; {len(ctx["jobs"])} images planned'
        + (' (smoke)' if args.smoke else ''))
    if not args.analyze_only:
        run_infer(ctx)
    if not args.infer_only:
        run_analyze(ctx)
    verify_frozen(ctx)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
