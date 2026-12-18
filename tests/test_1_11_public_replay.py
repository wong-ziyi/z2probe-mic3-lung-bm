# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""Clean-clone smoke tests for the public Challenge 1.11 kit (stdlib + pytest only, CPU, no weights, no skips)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / 'bench' / 'results'
RELEASE_DIRS = ('2026-12-15-1-11-rd-m0', '2026-12-15-1-11-rd-m1', '2026-12-15-1-11-rd-m2',
                '2026-12-16-1-11-rd-m2b-dec41a', '2026-12-16-1-11-rd-m3-sbfsem', '2026-12-16-1-11-rd-m4-morph',
                '2026-12-16-1-11-rd-m4d-bio-morph', '2026-12-17-1-11-dec41f-emdino-v2',
                '2026-12-17-1-11-dec41g-discrepancy', '2026-12-17-1-11-m1-closeout-receipts',
                '2026-12-18-1-11-m1-density-physics-receipts')
N_CHECKS = 32                     # 19 v1.0 + 5 DEC-41f + 4 DEC-41g + 2 DEC-41h + 2 DEC-41i M1 receipt checks


def _run(args, **kw):
    env = dict(os.environ, PYTHONPATH=str(REPO / 'src'), PYTHONDONTWRITEBYTECODE='1')
    return subprocess.run([sys.executable, *args], cwd=REPO, env=env, capture_output=True, text=True,
                          timeout=60, **kw)


def _replay(*extra):
    """``(returncode, report)`` of ``scripts/bm_1_11_replay.py --json``."""
    proc = _run(['scripts/bm_1_11_replay.py', '--json', *extra])
    try:
        rep = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise AssertionError(f'replay printed no JSON (exit {proc.returncode}): {proc.stderr or proc.stdout}') from exc
    return proc.returncode, rep


def _failed(rep):
    return [(c['check'], c.get('error')) for c in rep['checks'] if not c['ok']]


def test_bm_1_11_replay_cli():
    rc, data = _replay()
    assert rc == 0, _failed(data)
    assert data['all_ok'] is True
    assert data['n_skipped'] == 0, [c for c in data['checks'] if 'skipped' in c]
    assert data['n_failed'] == 0, _failed(data)
    assert data['n_passed'] == data['n_checks'] == N_CHECKS
    assert data['gpu_hours'] == 0.0
    assert data['seconds_total'] < 5.0, data['seconds_total']
    for v in data['checks']:
        assert v['ok'] is True and 'skipped' not in v, v


def test_replay_zero_torch_import_attempt():
    """Importing sbfsem_3d, bio_morph_dec41d and running the full strict replay makes zero torch / transformers import attempts."""
    code = textwrap.dedent('''
        import importlib.util
        import json
        import sys

        class _Blocker:
            FORBIDDEN = ('torch', 'transformers')

            def find_spec(self, fullname, path=None, target=None):
                if any(fullname == m or fullname.startswith(m + '.') for m in self.FORBIDDEN):
                    raise AssertionError(f'forbidden import attempt: {fullname}')
                return None

        sys.meta_path.insert(0, _Blocker())
        repo = sys.argv[1]
        sys.path.insert(0, repo + '/src')
        import mic_agent.bm_1_11.sbfsem_3d as s3
        import mic_agent.bm_1_11.bio_morph_dec41d as bd
        assert 'torch' not in vars(bd), 'bio_morph_dec41d bound torch at import time'
        assert 'torch' not in vars(s3), 'sbfsem_3d bound torch at import time'
        spec = importlib.util.spec_from_file_location('bm_1_11_replay_under_test', repo + '/scripts/bm_1_11_replay.py')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        rep = mod.run()
        rep['torch_in_sys_modules'] = 'torch' in sys.modules or 'transformers' in sys.modules
        print(json.dumps(rep, default=str))
    ''')
    proc = _run(['-c', code, str(REPO)])
    assert proc.returncode == 0, proc.stderr or proc.stdout
    rep = json.loads(proc.stdout.strip().splitlines()[-1])
    assert rep['torch_in_sys_modules'] is False
    assert rep['all_ok'] is True, _failed(rep)
    assert rep['n_skipped'] == 0
    assert rep['n_failed'] == 0, _failed(rep)
    assert rep['n_passed'] == rep['n_checks'] == N_CHECKS


def test_replay_fails_closed_on_missing_summary_m3_and_sidecars(tmp_path):
    """Strict default: any missing release artifact or sidecar fails. ``--allow-partial`` skips it instead. A corrupt
    sidecar fails in both modes."""
    res = tmp_path / 'bench' / 'results'
    for name in RELEASE_DIRS:
        assert (RESULTS / name).is_dir(), f'bench/results/{name} missing'
        shutil.copytree(RESULTS / name, res / name)
    root = ['--root', str(tmp_path)]

    rc, rep = _replay(*root)
    assert rc == 0 and rep['all_ok'] is True, _failed(rep)
    assert rep['n_skipped'] == 0 and rep['n_failed'] == 0 and rep['n_checks'] == N_CHECKS

    for folder, name in (('2026-12-16-1-11-rd-m3-sbfsem', 'summary_m3'),
                         ('2026-12-16-1-11-rd-m4d-bio-morph', 'summary_m4d_bio')):
        summary = res / folder / f'{name}.json'
        data = summary.read_bytes()
        summary.unlink()
        try:
            rc, rep = _replay(*root)
            assert rc != 0 and rep['all_ok'] is False and rep['n_failed'] >= 1, rep['n_failed']
            assert f'artifact/{name}' in dict(_failed(rep))
        finally:
            summary.write_bytes(data)

    for rel in ('2026-12-15-1-11-rd-m0/split_1_11_v1.json', '2026-12-15-1-11-rd-m0/split_1_11_v1.sha256',
                '2026-12-16-1-11-rd-m4-morph/h1_2b_freeze_manifest_dec41c1.json',
                '2026-12-16-1-11-rd-m4-morph/h1_2b_freeze_manifest_dec41c1.sha256'):
        p = res / rel
        data = p.read_bytes()
        p.unlink()
        rc, rep = _replay(*root)
        assert rc != 0 and rep['all_ok'] is False and rep['n_failed'] >= 1, (rel, 'strict mode did not fail')
        rc, rep = _replay(*root, '--allow-partial')
        assert rc == 0 and rep['all_ok'] is True, (rel, _failed(rep))
        assert rep['n_failed'] == 0 and rep['n_skipped'] >= 1, (rel, rep['n_failed'], rep['n_skipped'])
        p.write_bytes(data)

    # F-02: every malformed sidecar fails in strict AND --allow-partial mode, for both committed checksum pairs, even
    # when its target JSON is absent. Full CLI subprocesses on the split pair; the rest of the matrix runs in-process
    # on the artifact checks only (the synthetic checks do not read sidecars), which keeps the test fast.
    spec = importlib.util.spec_from_file_location('bm_1_11_replay_f02', REPO / 'scripts' / 'bm_1_11_replay.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.CHECKS = [c for c in mod.CHECKS if c[0].startswith('artifact/')]

    def _inproc(allow_partial):
        rep = mod.run(tmp_path, allow_partial=allow_partial)
        return (0 if rep['all_ok'] else 1), rep

    pairs = (('2026-12-15-1-11-rd-m0', 'split_1_11_v1'),
             ('2026-12-16-1-11-rd-m4-morph', 'h1_2b_freeze_manifest_dec41c1'))
    for pi, (rel_dir, stem) in enumerate(pairs):
        js, sc = res / rel_dir / f'{stem}.json', res / rel_dir / f'{stem}.sha256'
        js_bytes, sc_bytes = js.read_bytes(), sc.read_bytes()
        good = sc_bytes.decode('utf-8').splitlines()[0]
        digest = good.split()[0]
        assert len(digest) == 64, (stem, good)
        cases = (('trailing_garbage', f'{good} extra\n', False),
                 ('duplicate_record', f'{good}\n{good}\n', False),
                 ('non_hex_digest_json_missing', f'{"z" * 64}  {stem}.json\n', True),
                 ('wrong_target_json_missing', f'{digest}  other.json\n', True))
        for label, text, drop_json in cases:
            sc.write_text(text, encoding='utf-8')
            if drop_json:
                js.unlink()
            try:
                use_cli = pi == 0 and label in ('trailing_garbage', 'non_hex_digest_json_missing')
                for partial in (False, True):
                    if use_cli:
                        rc, rep = _replay(*root, *(('--allow-partial',) if partial else ()))
                    else:
                        rc, rep = _inproc(partial)
                    tag = (stem, label, 'allow_partial' if partial else 'strict', 'cli' if use_cli else 'inproc')
                    assert rc != 0 and rep['all_ok'] is False and rep['n_failed'] >= 1, (tag, 'sidecar accepted')
                    assert 'artifact/all_sha256_sidecars' in dict(_failed(rep)), (tag, _failed(rep))
            finally:
                sc.write_bytes(sc_bytes)
                if drop_json:
                    js.write_bytes(js_bytes)

    for partial in (False, True):                          # the restored tree is clean again in both modes
        rc, rep = _inproc(partial)
        assert rc == 0 and rep['n_failed'] == 0 and rep['n_skipped'] == 0, (partial, _failed(rep))

    sc = res / '2026-12-15-1-11-rd-m0' / 'split_1_11_v1.sha256'
    sc.write_text('0' * 64 + '  split_1_11_v1.json\n', encoding='utf-8')
    for mode in ((), ('--allow-partial',)):
        rc, rep = _replay(*root, *mode)
        assert rc != 0 and rep['all_ok'] is False and rep['n_failed'] >= 1, (mode, 'corrupt sidecar accepted')


def test_claim_lint_smoke(tmp_path):
    good = tmp_path / 'good.md'
    good.write_text(
        'On dev CV of one human lung specimen (Os80_IIb) with a rough hand-painted brush reference, we report '
        'brush-invariant apparent 2D width (mean_fg_dice is an ablation diagnostic only, never physical thickness '
        'without independent width ground truth).\n', encoding='utf-8')
    bad = tmp_path / 'bad.md'
    bad.write_text('Our method measures true physical thickness of 48 nm in human alveoli {{TBD:MISSING_SLOT}}.\n',
                   encoding='utf-8')
    ok = _run(['scripts/claim_lint_1_11.py', '--strict', '--de-dev', str(good)])
    assert ok.returncode == 0, ok.stderr or ok.stdout
    ko = _run(['scripts/claim_lint_1_11.py', '--strict', '--de-dev', str(bad)])
    assert ko.returncode != 0, ko.stdout


def test_fetch_artifacts_sha_pin_and_verify(tmp_path):
    exported = (REPO / 'scripts' / 'fetch_artifacts.py').is_file()
    script = (REPO / 'scripts' / 'fetch_artifacts.py' if exported
              else REPO / 'submission' / 'templates' / 'fetch_artifacts.py')
    assert script.is_file(), 'fetch_artifacts.py missing (scripts/ in the exported kit, submission/templates/ here)'

    if exported or (REPO / 'Makefile').is_file():          # exported kit: Makefile targets and the pinned manifest
        make = (REPO / 'Makefile').read_text(encoding='utf-8')
        assert 'replay:' in make and 'fetch-eval:' in make
        man_kit = json.loads((REPO / 'artifacts' / 'manifest.json').read_text(encoding='utf-8'))
        assert man_kit.get('schema_version') == 1 and isinstance(man_kit.get('artifacts'), list)

    payload = b'mit-test-weights-v1'
    sha = hashlib.sha256(payload).hexdigest()
    entry = {
        'name': 'c2_lora_adapter',
        'description': 'MIT LoRA weights test fixture',
        'tier': 'eval',
        'source_type': 'huggingface',
        'repo_id': 'wong-ziyi/z2probe-mic3-lung-bm-weights',
        'repo_type': 'model',
        'filename': 'tem_c2_nnpu/F0_s42.pt',
        'revision': 'f9e44c814b77203eaa57a6bdbbd535f21ede1415',
        'local_path': 'weights/F0_s42.pt',
        'sha256': sha,
        'size_bytes': len(payload),
        'license': 'MIT',
    }
    assert len(entry['revision']) == 40
    man = tmp_path / 'manifest.json'
    out = tmp_path / 'out'

    def write(e):
        man.write_text(json.dumps({'schema_version': 1, 'artifacts': [e]}, indent=2), encoding='utf-8')

    def fetch(*extra):
        return _run([str(script), '--manifest', str(man), '--out-dir', str(out), '--tier', 'eval', *extra])

    write(entry)
    p = fetch('--dry-run')
    assert p.returncode == 0, p.stderr or p.stdout

    write(dict(entry, revision='main'))
    p = fetch('--dry-run')
    assert p.returncode != 0, p.stdout

    write(entry)
    target = out / 'weights' / 'F0_s42.pt'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)
    p = fetch('--verify')
    assert p.returncode == 0, p.stderr or p.stdout

    target.write_bytes(bytes([payload[0] ^ 0xFF]) + payload[1:])
    p = fetch('--verify')
    assert p.returncode != 0, p.stdout


def test_dec41e_e1_cli_synthetic_slab_smoke(tmp_path):
    """DEC-41e E1: the morphometry CLI on a synthetic slab through its CPU precomputed-logit path writes the six
    outputs with metadata-free PNGs in under 1 s and never tries to import torch / transformers / PIL."""
    import struct
    import zlib

    code = textwrap.dedent('''
        import importlib.util
        import json
        import sys
        import time

        class _Blocker:
            FORBIDDEN = ('torch', 'transformers', 'PIL')

            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in self.FORBIDDEN:
                    raise AssertionError(f'forbidden import attempt: {fullname}')
                return None

        sys.meta_path.insert(0, _Blocker())
        repo, work = sys.argv[1], sys.argv[2]
        sys.path.insert(0, repo + '/src')
        import numpy as np
        spec = importlib.util.spec_from_file_location('e1_cli_under_test',
                                                      repo + '/scripts/bm_1_11_predict_morphometry.py')
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        MC = cli.morphometry_cli

        px = 5.510343
        rng = np.random.default_rng(0)
        rr, cc = np.mgrid[0:160, 0:360].astype(float)
        width_nm = 50.0 + 3.0 * np.sin(cc / 23.0)                  # apparent lamina-densa width of the slab
        width_nm = np.where((cc > 80) & (cc < 105), 30.0, width_nm)        # thin segment
        width_nm = np.where((cc > 250) & (cc < 275), 90.0, width_nm)       # wide segment
        d = (rr - (80.0 + 8.0 * np.sin(cc / 90.0))) * px
        img = 120.0 + 60.0 * np.exp(-np.maximum(np.abs(d) - width_nm / 2, 0.0) / 40.0)
        img[np.abs(d) <= width_nm / 2] = 60.0
        img = np.clip(img + rng.normal(0.0, 2.0, img.shape), 0, 255).round().astype(np.uint8)
        MC.write_png_rgb(work + '/slab.png', np.repeat(img[..., None], 3, axis=2))
        keep = ~((cc >= 170) & (cc < 186))                         # one interruption of the predicted mask
        np.savez(work + '/slab_logits.npz', **{
            f'logit_s{seed}': (np.where((np.abs(d) <= hw) & keep, 8.0, -8.0)
                               + 1.5 * np.sin(cc / 37.0 + k)).astype(np.float32)
            for k, (seed, hw) in enumerate(((42, 45.0), (137, 40.0), (2026, 50.0)))})

        t0 = time.perf_counter()
        rc = cli.main(['--image', work + '/slab.png', '--px-nm', str(px), '--modality', 'tem',
                       '--logits', work + '/slab_logits.npz', '--out', work + '/e1'])
        seconds = time.perf_counter() - t0
        with np.load(work + '/e1/prob_map.npz') as z:
            arrays = {k: [list(z[k].shape), str(z[k].dtype)] for k in z.files}
            mask_px = int(z['mask'].sum())
        # DEC-41e.3 (MF-2): the same pixels read at 15.61 nm/px (> 10 nm/px, detection tier)
        rc_low = cli.main(['--image', work + '/slab.png', '--px-nm', '15.61', '--modality', 'tem',
                           '--logits', work + '/slab_logits.npz', '--out', work + '/e1_low'])
        heavy = sorted(m for m in sys.modules if m.split('.')[0] in _Blocker.FORBIDDEN)
        print(json.dumps({'rc': rc, 'rc_low': rc_low, 'seconds': seconds, 'arrays': arrays, 'mask_px': mask_px,
                          'heavy': heavy}))
    ''')
    proc = _run(['-c', code, str(REPO), str(tmp_path)])
    assert proc.returncode == 0, proc.stderr or proc.stdout
    rep = json.loads(proc.stdout.strip().splitlines()[-1])
    assert rep['rc'] == 0 and rep['heavy'] == []
    assert rep['seconds'] < 1.0, rep['seconds']
    assert 'DEC-39' in proc.stdout

    out = tmp_path / 'e1'
    assert sorted(p.name for p in out.iterdir()) == ['irregularities.json', 'morphometry.json', 'prob_map.npz',
                                                     'prob_map.png', 'qc_overlay.png', 'sites.csv']
    for name in ('prob_map.png', 'qc_overlay.png'):               # 8-bit RGB, IHDR + IDAT + IEND only, valid CRCs
        data = (out / name).read_bytes()
        assert data[:8] == b'\x89PNG\r\n\x1a\n', name
        pos, kinds = 8, []
        while pos < len(data):
            size, kind = struct.unpack('>I', data[pos:pos + 4])[0], data[pos + 4:pos + 8]
            body = data[pos + 8:pos + 8 + size]
            assert zlib.crc32(kind + body) & 0xFFFFFFFF == struct.unpack('>I', data[pos + 8 + size:pos + 12 + size])[0]
            if kind == b'IHDR':
                assert struct.unpack('>IIBBBBB', body) == (360, 160, 8, 2, 0, 0, 0), name
            kinds.append(kind)
            pos += 12 + size
        assert kinds == [b'IHDR', b'IDAT', b'IEND'], (name, kinds)
    assert rep['arrays'] == {'prob': [[160, 360], 'float16'], 'mask': [[160, 360], 'bool'],
                             'skeleton': [[160, 360], 'bool'], 'ensemble_std': [[160, 360], 'float16']}

    def no_constant(token):
        raise AssertionError(f'non-finite JSON constant {token}')

    m = json.loads((out / 'morphometry.json').read_text(encoding='utf-8'), parse_constant=no_constant)
    irr = json.loads((out / 'irregularities.json').read_text(encoding='utf-8'), parse_constant=no_constant)
    assert m['frame_id'] == 'slab' and m['modality'] == 'tem' and m['pixel_size_nm'] == 5.510343
    seg = m['segmentation']
    assert seg['threshold_logit'] == 4.32604325 and seg['n_models'] == 3 and seg['mask_px'] == rep['mask_px'] > 0
    assert m['provenance']['prediction']['mode'] == 'precomputed'
    assert m['provenance']['prediction']['torch_imported'] is False
    rb = m['regime_breakdown']
    assert len(rb['site_counts']) == 7 and sum(rb['site_counts'].values()) == m['sites']['n_sites'] > 100
    assert rb['site_counts']['M_dual'] >= 30 and 0.0 < rb['sharp_M_dual_frac'] <= 1.0
    td = m['tau_densa']
    assert 44.0 < td['median_nm'] < 56.0 and td['p10_nm'] <= td['median_nm'] <= td['p90_nm']
    assert td['n_sites'] == rb['site_counts']['M_dual'] <= td['unfiltered_dual_plus_grazing']['n_sites']
    c = m['continuity']
    assert 0.0 <= c['C_lo'] <= c['C_hi'] <= 1.0 and c['n_branches'] == 2 and c['n_gaps'] == 1
    assert len(c['gap_counts']) == 6 and sum(c['gap_counts'].values()) == 1
    assert c['fragmentation_per_10um'] == c['n_noncontinuous_breaks'] / (c['L_eval_um'] / 10.0)
    assert m['uncertainty']['available'] is True and m['uncertainty']['centerline']['mean'] >= 0.0
    assert m['archetype_projection']['available'] is False and m['low_mag_ood_flag'] is False
    for rec in (m, irr):
        assert rec['claim_ceiling'].startswith('DEC-39') and 'apparent 2D width' in rec['claim_ceiling']
        assert rec['attribution'] == 'Os80_IIb (CC-BY-4.0, Charite & HU Berlin)'

    assert irr['categories'] == ['attenuation_thinning', 'focal_thickening', 'high_curvature_folding',
                                 'candidate_discontinuities']
    thin, thick = irr['attenuation_thinning']['hotspots'], irr['focal_thickening']['hotspots']
    assert thin and all(e['site_or_gap_class'] == 'M_dual' and e['severity_score'] < -1.5 for e in thin)
    assert thick and all(e['site_or_gap_class'] == 'M_dual' and e['severity_score'] > 2.0 for e in thick)
    assert 75 <= thin[0]['c_px'] <= 110 and 245 <= thick[0]['c_px'] <= 280        # the planted segments rank first
    assert thin[0]['x_nm'] == thin[0]['c_px'] * 5.510343 and thin[0]['uncertainty_std'] is not None
    assert 'abstained_grazing' in irr['attenuation_thinning']
    assert 'abstained_grazing_gaps' in irr['candidate_discontinuities']
    assert m['irregularity_counts'] == {k: irr[k]['n_total'] for k in irr['categories']}

    lines = (out / 'sites.csv').read_text(encoding='utf-8').splitlines()
    cols = lines[0].split(',')
    assert len(lines) == m['sites']['n_sites'] + 1 and cols == m['sites']['csv_columns']
    physical, qa = m['sites']['physical_features'], m['sites']['qa_covariates']
    assert physical == ['tau_densa_nm', 'tau_rail_nm', 'flank_asymmetry_nm', 'curvature_rad_per_um',
                        'normalized_contrast', 'continuity_run_nm', 'lamina_rara_contrast', 'paired_band_proximity']
    assert all(k in cols for k in physical) and all(f'qa_{k}' in cols for k in qa) and not set(physical) & set(qa)

    # DEC-41e.3 (MF-2): above 10 nm/px the serialised per-site table carries no sub-lamina width and no z_thick,
    # while detection, contrast, the continuity run and the coarse pairing columns stay populated
    import csv

    assert rep['rc_low'] == 0
    low = tmp_path / 'e1_low'
    lm = json.loads((low / 'morphometry.json').read_text(encoding='utf-8'), parse_constant=no_constant)
    assert lm['pixel_size_nm'] == 15.61 and lm['measurement_tier'] == 'detection_macro_continuity_only'
    assert lm['tau_densa']['status'] == 'abstained_low_mag_pitch' and lm['tau_densa']['median_nm'] is None
    with (low / 'sites.csv').open(newline='', encoding='utf-8') as stream:
        low_rows = list(csv.DictReader(stream))
    assert len(low_rows) == lm['sites']['n_sites'] > 100
    abstained = ('tau_densa_nm', 'tau_rail_nm', 'flank_asymmetry_nm', 'qa_z_thick')
    assert all(row[k] == '' for row in low_rows for k in abstained)
    assert all(row['normalized_contrast'] != '' and row['continuity_run_nm'] != '' for row in low_rows)
    assert all(row['is_paired_interstitial'] in ('True', 'False') for row in low_rows)
    with (out / 'sites.csv').open(newline='', encoding='utf-8') as stream:
        hi_rows = list(csv.DictReader(stream))
    assert any(row[k] != '' for row in hi_rows for k in abstained[:3])    # 5.51 nm/px keeps the per-site widths


DEC41E_ATLAS = '2026-12-17-1-11-dec41e-atlas-r2'
DEC41E_EXT = '2026-12-17-1-11-dec41e-ext'
DEC41E_SIDECARS = ((DEC41E_ATLAS, 'atlas_summary'), (DEC41E_ATLAS, 'eigenmodes_m5b'),
                   (DEC41E_ATLAS, 'irregularity_catalogue'), (DEC41E_EXT, 'summary_e3'),
                   (DEC41E_EXT, 'summary_e4_sam2'))
DEC41E_BLOCKED = ('torch', 'transformers', 'timm', 'peft', 'sam2', 'ultralytics', 'bm3d')
DEC41E_CLI_OUTPUTS = ('irregularities.json', 'morphometry.json', 'prob_map.npz', 'prob_map.png', 'qc_overlay.png',
                      'sites.csv')


def test_dec41e_exported_receipts_and_zero_torch_imports(tmp_path):
    """DEC-41e (E1-E4) in the workbench and in a clean clone of the exported kit: the five SHA-256 sidecars match their
    receipts, the receipts record zero reserved-frame reads, and the three CPU modules plus the morphometry CLI on its
    ``--logits`` path run with every heavy or licence-restricted package blocked."""
    import csv
    import math
    import re
    import struct
    import zlib

    def no_constant(token):
        raise AssertionError(f'non-finite JSON constant {token}')

    def load(path):
        return json.loads(path.read_text(encoding='utf-8'), parse_constant=no_constant)

    def finite(value):
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

    # 1. receipts: one strict "<sha256>  <stem>.json" record per sidecar, equal to the digest of its target
    rec = {}
    for folder, stem in DEC41E_SIDECARS:
        target, sidecar = RESULTS / folder / f'{stem}.json', RESULTS / folder / f'{stem}.sha256'
        assert target.is_file() and sidecar.is_file(), f'bench/results/{folder}/{stem} receipt or sidecar missing'
        m = re.fullmatch(r'([0-9a-f]{64})  (\S+)\n', sidecar.read_text(encoding='utf-8'))
        assert m and m.group(2) == f'{stem}.json', (stem, 'malformed sidecar')
        assert hashlib.sha256(target.read_bytes()).hexdigest() == m.group(1), (stem, 'digest mismatch')
        rec[stem] = load(target)
    atlas, e3, e4 = rec['atlas_summary'], rec['summary_e3'], rec['summary_e4_sam2']

    for name in ('atlas_summary', 'irregularity_catalogue', 'summary_e3', 'summary_e4_sam2'):
        assert rec[name]['n_reserved_frames_read'] == 0, name
    assert atlas['os80_iib_05_read'] is False and atlas['h1_2b_status_unchanged'] == 'UNRESOLVED'
    ledger = atlas['read_ledger']
    assert ledger['n_reserved_frames_read'] == 0 and ledger['reserved_frames_read'] == []
    assert ledger['os80_iib_05_read'] is False and ledger['n_frames_read'] == 41
    assert (atlas['n_images'], atlas['n_tem'], atlas['n_sbfsem']) == (41, 34, 7)
    assert atlas['atlas']['n_sites_total'] == 100284
    assert atlas['atlas']['measurable_pitch_le_7_35']['tem']['n_images'] == 28
    assert atlas['atlas']['detection_only_gt_10']['tem']['n_images'] == 6
    assert atlas['atlas']['detection_only_gt_10']['tem']['abstained']['status'] == 'abstained_low_mag_pitch'
    cat = atlas['irregularity_catalogue']
    assert cat['n_sharp_flanked_focal_discontinuities'] == 0 and cat['n_unresolved_other_discontinuities'] == 1252
    assert rec['irregularity_catalogue']['n_images'] == 41
    assert rec['eigenmodes_m5b']['schema'] == atlas['schema'] == 'dec41e_e2_atlas_m5b_v1'
    for record in (atlas, rec['eigenmodes_m5b'], rec['irregularity_catalogue']):
        assert record['claim_ceiling'].startswith('DEC-39') and 'apparent 2D width' in record['claim_ceiling']

    with (RESULTS / DEC41E_ATLAS / 'atlas_frames.csv').open(newline='', encoding='utf-8') as stream:
        frames = list(csv.DictReader(stream))
    assert len(frames) == 41 and len({row['frame_id'] for row in frames}) == 41
    assert sorted(row['modality'] for row in frames) == ['sbfsem'] * 7 + ['tem'] * 34
    sealed = set(e3['reserved_frames_sealed']) | set(e3['fold_locked_unlabelled_never_read']) | {'Os80_IIb_05'}
    assert len(e3['reserved_frames_sealed']) == 8 and not sealed & {row['frame_id'] for row in frames}
    assert sorted(row['frame_id'] for row in frames) == sorted(ledger['frames_read'])

    assert e3['status'] == 'CONTROLLED_ABLATION_NOT_PROMOTED' and e3['promotion_gate_passed'] is False
    assert e3['promotion_gate_passed_by_step'] == {'E3.0': False, 'E3.1': False, 'E3.2': False}
    assert e3['steps_completed'] == ['E3.0', 'E3.1', 'E3.2'] and sorted(e3['steps']) == ['e30', 'e31', 'e32']
    for step in e3['steps'].values():
        assert step['status'] == 'CONTROLLED_ABLATION_NOT_PROMOTED' and step['promotion_gate_passed'] is False
        assert step['n_reserved_frames_read'] == 0
    assert e3['launch_runner_equivalence'] == 'UNVERIFIED' and e3['protected_paths_clean'] is True

    assert e4['tem_frames_opened'] == [] and e4['label'] == 'qualitative_propagation_qc'
    iso = e4['modality_isolation']
    assert iso['tem_frames_opened'] == [] and iso['reserved_frames_read'] == [] and iso['n_tem_frames_read'] == 0
    assert iso['n_reserved_frames_read'] == 0 and iso['unpermitted_frames_read'] == [] and len(iso['frames_read']) == 7
    model = e4['model']
    assert (model['model_id'], model['revision'], model['licence']) == (
        'facebook/sam2.1-hiera-small', 'ee5bba1d82bb8749febdf90f45e84b687142ba03', 'Apache-2.0')
    assert all(model['forbidden_modules_absent'].values()) and len(model['forbidden_modules_absent']) == 5
    arms = ('B5_SAM2_chained_VFM0031', 'B5_SAM2_prompted_0031brush')
    assert sorted(e4['arms']) == list(arms)
    assert e4['arms'][arms[0]]['human_brush_used_as_sam2_prompt'] is False
    assert e4['arms'][arms[1]]['human_brush_used_as_sam2_prompt'] is True
    for arm in arms:
        head = e4['arms'][arm]['primary_headline']
        assert e4['arms'][arm]['primary_strategy'] == 'tiled_native_1024_cc'
        assert e4['arms'][arm]['prompt_frames'] == ['0031']
        for key in ('inter_slice_iou', 'inter_slice_cl_f1_50nm', 'persist_ge3_slices', 'persist_ge3_minus_null'):
            assert finite(head[key]) and 0.0 <= head[key] <= 1.0, (arm, key, head[key])
        for key in ('apparent_width_3d_normal_median_nm_50nm_pitch', 'apparent_width_3d_normal_median_nm_70nm_pitch'):
            assert finite(head[key]) and head[key] > 0.0, (arm, key, head[key])
    strategies = e4['shuffled_z']['strategies']
    assert 'tiled_native_1024_cc' in strategies and len(strategies) == e4['validation']['n_strategies'] == 3
    for name, by_arm in strategies.items():
        assert sorted(by_arm) == list(arms), name
        for arm in arms:
            drop = by_arm[arm]['drop']
            assert drop['continuity_drops_cleanly'] is True, (name, arm)
            for key in ('inter_slice_iou', 'inter_slice_cl_f1_50nm', 'persist_ge3_slices', 'mean_run_length_slices'):
                cell = drop[key]
                assert all(finite(cell[k]) for k in ('drop', 'natural', 'shuffled')), (name, arm, key, cell)
                assert cell['drop'] > 0.0 and cell['shuffled'] < cell['natural'], (name, arm, key, cell)

    patch = RESULTS / DEC41E_EXT / 'e4_infer_vs_score_diff.patch'
    assert patch.is_file() and patch.stat().st_size > 0
    patch_text = patch.read_text(encoding='utf-8')
    assert patch_text.startswith('--- ') and '\n+++ ' in patch_text and '\n@@ ' in patch_text
    for folder, name in ((DEC41E_ATLAS, 'NOTES.md'), (DEC41E_EXT, 'NOTES_e3.md'), (DEC41E_EXT, 'NOTES_e4.md')):
        assert (RESULTS / folder / name).stat().st_size > 0, name
    ribbon = load(REPO / 'submission' / 'challenge_1_11' / 'viewer' / 'assets' / 'sbfsem_3d_ribbon.json')
    assert ribbon['z_slices'] == ['0025', '0026', '0027', '0028', '0029', '0030', '0031'] and ribbon['px_nm'] == 7.0
    assert ribbon['fields'] == ['x_px', 'y_px', 'z_idx', 'z_persist_run', 'neg_mad_darkness']
    assert 'CC-BY-4.0' in ribbon['attribution'] and ribbon['disclosure']

    # 2. zero heavy imports: the three DEC-41e CPU modules and the CLI script (run as __main__ on its --logits path)
    code = textwrap.dedent('''
        import importlib
        import json
        import runpy
        import sys

        BLOCKED = tuple(sys.argv[3].split(','))
        ATTEMPTS = []

        class _Blocker:
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in BLOCKED:
                    ATTEMPTS.append(fullname)
                    raise ImportError(f'blocked import attempt: {fullname}')
                return None

        sys.meta_path.insert(0, _Blocker())
        repo, work = sys.argv[1], sys.argv[2]
        preloaded = sorted(m for m in sys.modules if m.split('.')[0] in BLOCKED)
        import numpy as np
        mods = {name: importlib.import_module('mic_agent.bm_1_11.' + name)
                for name in ('morphometry_cli', 'atlas_m5b', 'e3_postproc')}
        bound = sorted(f'{name}.{b}' for name, mod in mods.items() for b in BLOCKED if b in vars(mod))

        px = 5.510343
        rng = np.random.default_rng(0)
        rr, cc = np.mgrid[0:192, 0:192].astype(float)
        d = (rr - (96.0 + 6.0 * np.sin(cc / 60.0))) * px             # signed distance (nm) to the slab midline
        img = 120.0 + 60.0 * np.exp(-np.maximum(np.abs(d) - 25.0, 0.0) / 40.0)
        img[np.abs(d) <= 25.0] = 60.0                                # dark 50 nm band
        img = np.clip(img + rng.normal(0.0, 2.0, img.shape), 0, 255).round().astype(np.uint8)
        mods['morphometry_cli'].write_png_rgb(work + '/slab.png', np.repeat(img[..., None], 3, axis=2))
        logits = (np.where(np.abs(d) <= 45.0, 8.0, -8.0) + 1.5 * np.sin(cc / 37.0)).astype(np.float32)
        np.savez(work + '/slab_logits.npz', logit=logits)

        script = repo + '/scripts/bm_1_11_predict_morphometry.py'
        sys.argv = [script, '--image', work + '/slab.png', '--px-nm', str(px), '--modality', 'tem',
                    '--logits', work + '/slab_logits.npz', '--out', work + '/e1']
        try:
            runpy.run_path(script, run_name='__main__')
            exit_code = 'no SystemExit raised'
        except SystemExit as exc:
            exit_code = exc.code
        with np.load(work + '/e1/prob_map.npz') as z:
            arrays = {k: [list(z[k].shape), str(z[k].dtype)] for k in z.files}
            mask_px = int(z['mask'].sum())
        loaded = sorted(m for m in sys.modules if m.split('.')[0] in BLOCKED)
        print(json.dumps({'exit_code': exit_code, 'attempts': ATTEMPTS, 'preloaded': preloaded, 'bound': bound,
                          'loaded': loaded, 'arrays': arrays, 'mask_px': mask_px,
                          'logits_dtype': str(logits.dtype), 'logits_shape': list(logits.shape)}))
    ''')
    proc = _run(['-c', code, str(REPO), str(tmp_path), ','.join(DEC41E_BLOCKED)])
    assert proc.returncode == 0, proc.stderr or proc.stdout
    rep = json.loads(proc.stdout.strip().splitlines()[-1])
    assert rep['exit_code'] == 0, rep['exit_code']
    assert rep['attempts'] == [] and rep['preloaded'] == [] and rep['bound'] == [] and rep['loaded'] == [], rep
    assert rep['logits_dtype'] == 'float32' and rep['logits_shape'] == [192, 192]

    out = tmp_path / 'e1'
    assert sorted(p.name for p in out.iterdir()) == list(DEC41E_CLI_OUTPUTS)
    assert all((out / name).stat().st_size > 0 for name in DEC41E_CLI_OUTPUTS)
    for name in ('prob_map.png', 'qc_overlay.png'):               # 8-bit RGB, valid CRCs, no metadata chunk at all
        data = (out / name).read_bytes()
        assert data[:8] == b'\x89PNG\r\n\x1a\n', name
        pos, kinds = 8, []
        while pos < len(data):
            size, kind = struct.unpack('>I', data[pos:pos + 4])[0], data[pos + 4:pos + 8]
            body = data[pos + 8:pos + 8 + size]
            assert zlib.crc32(kind + body) & 0xFFFFFFFF == struct.unpack('>I', data[pos + 8 + size:pos + 12 + size])[0]
            if kind == b'IHDR':
                assert struct.unpack('>IIBBBBB', body) == (192, 192, 8, 2, 0, 0, 0), name
            kinds.append(kind)
            pos += 12 + size
        assert pos == len(data) and kinds[0] == b'IHDR' and kinds[-1] == b'IEND' and b'IDAT' in kinds, (name, kinds)
        assert set(kinds) == {b'IHDR', b'IDAT', b'IEND'}, (name, kinds)
        assert not {b'tEXt', b'zTXt', b'iTXt', b'iCCP', b'eXIf'} & set(kinds), (name, kinds)
    assert rep['arrays']['prob'] == [[192, 192], 'float16'] and rep['arrays']['mask'] == [[192, 192], 'bool']
    assert rep['mask_px'] > 0

    m = load(out / 'morphometry.json')
    irr = load(out / 'irregularities.json')
    assert m['frame_id'] == 'slab' and m['modality'] == 'tem' and m['pixel_size_nm'] == 5.510343
    assert m['segmentation']['mask_px'] == rep['mask_px'] and m['segmentation']['n_models'] == 1
    assert m['provenance']['prediction']['mode'] == 'precomputed'
    assert m['provenance']['prediction']['torch_imported'] is False
    for record in (m, irr):
        assert record['claim_ceiling'].startswith('DEC-39') and 'apparent 2D width' in record['claim_ceiling']
    lines = (out / 'sites.csv').read_text(encoding='utf-8').splitlines()
    assert len(lines) == m['sites']['n_sites'] + 1 > 1 and lines[0].split(',') == m['sites']['csv_columns']


DEC41F = '2026-12-17-1-11-dec41f-emdino-v2'
DEC41F_CHECKS = ('artifact/dec41f_sidecars', 'artifact/dec41f_freeze_parity', 'artifact/dec41f_f1_custody_parity',
                 'artifact/dec41f_f2_atlas', 'artifact/dec41f_f3_patterns')
DEC41F_BLOCKED = ('torch', 'transformers', 'omniem', 'monai', 'timm')


def test_dec41f_replay_fails_closed_on_missing_or_corrupt_receipt(tmp_path):
    """DEC-41f receipts are never skipped: deleting or corrupting one fails the replay in strict AND --allow-partial
    mode (non-zero ``n_failed``, 0 skipped for it), and the restored stripped tree passes again."""
    res = tmp_path / 'bench' / 'results'
    for name in RELEASE_DIRS:
        assert (RESULTS / name).is_dir(), f'bench/results/{name} missing'
        shutil.copytree(RESULTS / name, res / name)
    root = ['--root', str(tmp_path)]
    rc, rep = _replay(*root)
    assert rc == 0 and rep['all_ok'] is True and rep['n_skipped'] == 0, _failed(rep)
    assert [c['check'] for c in rep['checks'][-13:-8]] == list(DEC41F_CHECKS)

    target = res / DEC41F / 'summary_f3_patterns_r2.json'      # full CLI, both modes, on a deleted R2 summary
    data = target.read_bytes()
    target.unlink()
    try:
        for mode in ((), ('--allow-partial',)):
            rc, rep = _replay(*root, *mode)
            assert rc != 0 and rep['all_ok'] is False and rep['n_failed'] >= 1, (mode, 'missing receipt accepted')
            failed = dict(_failed(rep))
            assert 'artifact/dec41f_sidecars' in failed and 'artifact/dec41f_f3_patterns' in failed, (mode, failed)
            assert not [c for c in rep['checks'] if c['check'] in DEC41F_CHECKS and 'skipped' in c], mode
    finally:
        target.write_bytes(data)

    spec = importlib.util.spec_from_file_location('bm_1_11_replay_dec41f', REPO / 'scripts' / 'bm_1_11_replay.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.CHECKS = [c for c in mod.CHECKS if c[0] in DEC41F_CHECKS]
    for name in ('summary_f3_patterns_r2.json', 'f1_parity_addendum_r2.json', 'NOTES.md', 'NOTES.sha256'):
        p = res / DEC41F / name
        data = p.read_bytes()
        for how in ('delete', 'corrupt'):
            if how == 'delete':
                p.unlink()
            else:
                p.write_bytes(data + b' ')
            try:
                for partial in (False, True):
                    rep = mod.run(tmp_path, allow_partial=partial)
                    tag = (name, how, partial)
                    assert rep['all_ok'] is False and rep['n_failed'] >= 1 and rep['n_skipped'] == 0, tag
                    assert 'artifact/dec41f_sidecars' in dict(_failed(rep)), (tag, _failed(rep))
            finally:
                p.write_bytes(data)
    for partial in (False, True):
        rep = mod.run(tmp_path, allow_partial=partial)
        assert rep['all_ok'] is True and rep['n_failed'] == 0 and rep['n_skipped'] == 0, (partial, _failed(rep))


def test_dec41f_zero_heavy_imports_loader_patterns_and_replay():
    """The MIT EM-DINO loader module, the F3 pattern runner (imported, not run) and the full strict replay make zero
    torch / transformers / omniem / monai / timm import attempts; the replay passes with 0 skipped in under 5 s."""
    code = textwrap.dedent('''
        import importlib
        import importlib.util
        import json
        import sys

        BLOCKED = tuple(sys.argv[2].split(','))
        ATTEMPTS = []

        class _Blocker:
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in BLOCKED:
                    ATTEMPTS.append(fullname)
                    raise ImportError(f'blocked import attempt: {fullname}')
                return None

        sys.meta_path.insert(0, _Blocker())
        repo = sys.argv[1]
        sys.path.insert(0, repo + '/src')
        preloaded = sorted(m for m in sys.modules if m.split('.')[0] in BLOCKED)
        loader = importlib.import_module('mic_agent.bm_1_11.emdino_mit_loader')
        mods = {'emdino_mit_loader': loader}
        for name, rel in (('bm_1_11_biomedical_patterns', '/scripts/bm_1_11_biomedical_patterns.py'),
                          ('bm_1_11_replay', '/scripts/bm_1_11_replay.py')):
            spec = importlib.util.spec_from_file_location(name + '_under_test', repo + rel)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            mods[name] = mod
        bound = sorted(f'{n}.{b}' for n, m in mods.items() for b in BLOCKED if b in vars(m))
        rep = mods['bm_1_11_replay'].run()
        loaded = sorted(m for m in sys.modules if m.split('.')[0] in BLOCKED)
        print(json.dumps({'attempts': ATTEMPTS, 'preloaded': preloaded, 'bound': bound, 'loaded': loaded,
                          'rep': rep}, default=str))
    ''')
    proc = _run(['-c', code, str(REPO), ','.join(DEC41F_BLOCKED)])
    assert proc.returncode == 0, proc.stderr or proc.stdout
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out['attempts'] == [] and out['preloaded'] == [] and out['bound'] == [] and out['loaded'] == [], out
    rep = out['rep']
    assert rep['all_ok'] is True and rep['n_failed'] == 0, _failed(rep)
    assert rep['n_skipped'] == 0 and rep['n_passed'] == rep['n_checks'] == N_CHECKS
    assert rep['seconds_total'] < 5.0, rep['seconds_total']
    assert {c['check'] for c in rep['checks']} >= set(DEC41F_CHECKS)


DEC41G = '2026-12-17-1-11-dec41g-discrepancy'
DEC41G_CHECKS = ('artifact/dec41g_sidecars', 'artifact/dec41g_freeze_r1_preservation', 'artifact/dec41g_custody',
                 'artifact/dec41g_statistics')
DEC41G_BLOCKED = ('torch', 'transformers', 'omniem', 'monai', 'timm', 'PIL', 'matplotlib')


def test_dec41g_replay_fails_closed_on_missing_or_corrupt_receipt(tmp_path):
    """DEC-41g receipts are never skipped: deleting or corrupting the R2 summary / ledger, NOTES.md or the protocol
    freeze in a stripped tree fails the replay in strict AND --allow-partial mode (non-zero ``n_failed``, 0 skipped),
    a semantic tamper (a p-value key planted in the descriptive SBF-SEM block) fails even with a re-signed sidecar, and
    the restored tree passes again."""
    res = tmp_path / 'bench' / 'results'
    for name in RELEASE_DIRS:
        assert (RESULTS / name).is_dir(), f'bench/results/{name} missing'
        shutil.copytree(RESULTS / name, res / name)
    root = ['--root', str(tmp_path)]
    rc, rep = _replay(*root)
    assert rc == 0 and rep['all_ok'] is True and rep['n_skipped'] == 0, _failed(rep)
    assert rep['n_checks'] == N_CHECKS and [c['check'] for c in rep['checks'][-8:-4]] == list(DEC41G_CHECKS)

    target = res / DEC41G / 'summary_dec41g_r2.json'           # full CLI, both modes, on a deleted R2 summary
    data = target.read_bytes()
    target.unlink()
    try:
        for mode in ((), ('--allow-partial',)):
            rc, rep = _replay(*root, *mode)
            assert rc != 0 and rep['all_ok'] is False and rep['n_failed'] >= 1, (mode, 'missing receipt accepted')
            assert rep['n_skipped'] == 0, (mode, [c for c in rep['checks'] if 'skipped' in c])
            failed = dict(_failed(rep))
            assert set(DEC41G_CHECKS) <= set(failed), (mode, failed)
    finally:
        target.write_bytes(data)

    spec = importlib.util.spec_from_file_location('bm_1_11_replay_dec41g', REPO / 'scripts' / 'bm_1_11_replay.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.CHECKS = [c for c in mod.CHECKS if c[0] in DEC41G_CHECKS]
    for name in ('summary_dec41g_r2.json', 'read_ledger_dec41g_r2.json', 'NOTES.md', 'NOTES.sha256',
                 'protocol_freeze_dec41g.json', 'summary_dec41g.json', 'read_ledger_dec41g.json'):
        p = res / DEC41G / name
        data = p.read_bytes()
        for how in ('delete', 'corrupt'):
            if how == 'delete':
                p.unlink()
            else:
                p.write_bytes(data + b' ')
            try:
                for partial in (False, True):
                    rep = mod.run(tmp_path, allow_partial=partial)
                    tag = (name, how, partial)
                    assert rep['all_ok'] is False and rep['n_failed'] >= 1 and rep['n_skipped'] == 0, tag
                    assert 'artifact/dec41g_sidecars' in dict(_failed(rep)), (tag, _failed(rep))
            finally:
                p.write_bytes(data)

    # semantic tamper with a matching re-signed sidecar: only the content checks can catch it
    js, sc = res / DEC41G / 'summary_dec41g_r2.json', res / DEC41G / 'summary_dec41g_r2.sha256'
    js_bytes, sc_bytes = js.read_bytes(), sc.read_bytes()
    for label, mutate, check in (
            ('sbfsem_p_value', lambda d: d['sbfsem_0031']['block'].update(primary_p=0.5), 'artifact/dec41g_statistics'),
            ('n_frames_eligible', lambda d: d['tem']['families']['A'].update(n_frames_eligible=8),
             'artifact/dec41g_statistics'),
            ('holm_drift', lambda d: d['tem']['families']['B']['primary_features']['tau_densa_nm'].update(holm_p=0.01),
             'artifact/dec41g_freeze_r1_preservation'),
            ('reserved_read', lambda d: d['custody'].update(n_reserved_frames_read=1), 'artifact/dec41g_custody')):
        doc = json.loads(js_bytes)
        mutate(doc)
        new = json.dumps(doc).encode('utf-8')
        js.write_bytes(new)
        sc.write_text(f'{hashlib.sha256(new).hexdigest()}  summary_dec41g_r2.json\n', encoding='utf-8')
        try:
            for partial in (False, True):
                rep = mod.run(tmp_path, allow_partial=partial)
                tag = (label, partial)
                assert rep['all_ok'] is False and rep['n_skipped'] == 0, tag
                assert check in dict(_failed(rep)), (tag, _failed(rep))
        finally:
            js.write_bytes(js_bytes)
            sc.write_bytes(sc_bytes)
    for partial in (False, True):
        rep = mod.run(tmp_path, allow_partial=partial)
        assert rep['all_ok'] is True and rep['n_failed'] == 0 and rep['n_skipped'] == 0, (partial, _failed(rep))


def test_dec41g_zero_heavy_imports_runner_and_replay():
    """Importing the DEC-41g runner ``scripts/bm_1_11_human_ai_discrepancy.py`` (and running its ``--help``) plus the
    full strict replay make zero torch / transformers / omniem / monai / timm / PIL / matplotlib import attempts."""
    code = textwrap.dedent('''
        import contextlib
        import importlib.util
        import io
        import json
        import sys

        BLOCKED = tuple(sys.argv[2].split(','))
        ATTEMPTS = []

        class _Blocker:
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in BLOCKED:
                    ATTEMPTS.append(fullname)
                    raise ImportError(f'blocked import attempt: {fullname}')
                return None

        sys.meta_path.insert(0, _Blocker())
        repo = sys.argv[1]
        sys.path.insert(0, repo + '/src')
        preloaded = sorted(m for m in sys.modules if m.split('.')[0] in BLOCKED)
        mods = {}
        for name, rel in (('bm_1_11_human_ai_discrepancy', '/scripts/bm_1_11_human_ai_discrepancy.py'),
                          ('bm_1_11_replay', '/scripts/bm_1_11_replay.py')):
            spec = importlib.util.spec_from_file_location(name + '_under_test', repo + rel)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            mods[name] = mod
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                mods['bm_1_11_human_ai_discrepancy'].main(['--help'])
            help_exit = 'no SystemExit raised'
        except SystemExit as exc:
            help_exit = exc.code
        bound = sorted(f'{n}.{b}' for n, m in mods.items() for b in BLOCKED if b in vars(m))
        rep = mods['bm_1_11_replay'].run()
        loaded = sorted(m for m in sys.modules if m.split('.')[0] in BLOCKED)
        print(json.dumps({'attempts': ATTEMPTS, 'preloaded': preloaded, 'bound': bound, 'loaded': loaded,
                          'help_exit': help_exit, 'help_has_usage': 'usage:' in buf.getvalue(), 'rep': rep},
                         default=str))
    ''')
    proc = _run(['-c', code, str(REPO), ','.join(DEC41G_BLOCKED)])
    assert proc.returncode == 0, proc.stderr or proc.stdout
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out['attempts'] == [] and out['preloaded'] == [] and out['bound'] == [] and out['loaded'] == [], out
    assert out['help_exit'] == 0 and out['help_has_usage'] is True, out['help_exit']
    rep = out['rep']
    assert rep['all_ok'] is True and rep['n_failed'] == 0, _failed(rep)
    assert rep['n_skipped'] == 0 and rep['n_passed'] == rep['n_checks'] == N_CHECKS
    assert rep['seconds_total'] < 5.0, rep['seconds_total']
    assert {c['check'] for c in rep['checks']} >= set(DEC41G_CHECKS)


M1_CLOSEOUT = '2026-12-17-1-11-m1-closeout-receipts'
M1_CLOSEOUT_CHECKS = ('artifact/m1_closeout_sha256_and_firewall', 'artifact/m1_closeout_key_metrics')
M1_DENSITY_PHYSICS = '2026-12-18-1-11-m1-density-physics-receipts'
M1_DENSITY_PHYSICS_CHECKS = ('artifact/m1_density_physics_sha256_and_firewall',
                             'artifact/m1_density_physics_key_metrics')


def _assert_m1_receipts_fail_closed(tmp_path: Path, subdir: str, tail_slice: slice,
                                    checks: tuple[str, ...], rel_paths: tuple[str, ...],
                                    tag_prefix: str) -> None:
    """Verify deleting, appending whitespace to, or hex-tampering SHA256SUMS receipts fails strict and --allow-partial."""
    res = tmp_path / 'bench' / 'results'
    for name in RELEASE_DIRS:
        assert (RESULTS / name).is_dir(), f'bench/results/{name} missing'
        shutil.copytree(RESULTS / name, res / name)
    rc, rep = _replay('--root', str(tmp_path))
    assert rc == 0 and rep['all_ok'] is True and rep['n_skipped'] == 0, _failed(rep)
    assert rep['n_checks'] == N_CHECKS and [c['check'] for c in rep['checks'][tail_slice]] == list(checks)

    spec = importlib.util.spec_from_file_location(f'bm_1_11_replay_{tag_prefix}', REPO / 'scripts' / 'bm_1_11_replay.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.CHECKS = [c for c in mod.CHECKS if c[0] in checks]
    for rel in rel_paths:
        p = res / subdir / rel
        data = p.read_bytes()
        modes = ('delete', 'corrupt', 'tamper_hex') if rel == 'SHA256SUMS.txt' else ('delete', 'corrupt')
        for how in modes:
            if how == 'delete':
                p.unlink()
            elif how == 'corrupt':
                p.write_bytes(data + b' ')
            else:
                p.write_bytes((b'0' if data[:1] != b'0' else b'1') + data[1:])
            try:
                for partial in (False, True):
                    rep = mod.run(tmp_path, allow_partial=partial)
                    tag = (rel, how, partial)
                    assert rep['all_ok'] is False and rep['n_failed'] >= 1 and rep['n_skipped'] == 0, tag
            finally:
                p.write_bytes(data)
    for partial in (False, True):
        rep = mod.run(tmp_path, allow_partial=partial)
        assert rep['all_ok'] is True and rep['n_failed'] == 0 and rep['n_skipped'] == 0, (partial, _failed(rep))


def test_m1_closeout_replay_fails_closed_on_missing_or_corrupt_receipt(tmp_path):
    """DEC-41h mirrored Member #1 receipts are never skipped: deleting or corrupting SHA256SUMS, JSON/CSV receipts, or
    firewall ledgers fails strict AND --allow-partial replay (``all_ok is False``, ``n_skipped == 0``)."""
    _assert_m1_receipts_fail_closed(
        tmp_path, M1_CLOSEOUT, slice(-4, -2), M1_CLOSEOUT_CHECKS,
        ('SHA256SUMS.txt', 'dual_model_robustness/dual_model_cluster_summary.json',
         'cavity_bracketed_proto/cavity_bracketed_summary.json',
         'gap_pattern_discovery/tem28_pattern_stats.json', 'dual_model_robustness/firewall_audit.json'),
        'm1c',
    )


def test_m1_density_physics_replay_fails_closed_on_missing_or_corrupt_receipt(tmp_path):
    """DEC-41i mirrored density-physics / SAM2 cycle receipts are never skipped: deleting, corrupting, or hex-tampering
    fails strict AND --allow-partial replay (``all_ok is False``, ``n_skipped == 0``)."""
    _assert_m1_receipts_fail_closed(
        tmp_path, M1_DENSITY_PHYSICS, slice(-2, None), M1_DENSITY_PHYSICS_CHECKS,
        ('SHA256SUMS.txt', 'density_geometry/firewall_audit.json', 'density_geometry/density_agreement.csv',
         'bm_followup/gaussian_phantom.csv', 'bm_followup/emdino_lora_a1_cnull_summary.csv',
         'bm_followup/sam2_cycle_metrics.csv'),
        'm1dp',
    )


def test_cli_3d_tiff_stack_rgb_disambiguation_and_nxs_handling(tmp_path):
    """Verify multi-page (3, H, W) grayscale TIFF runs as a 3-slice SBF-SEM stack with 3D discontinuity cross-check,
    while (H, W, 3) RGB TIFF stays a 2D image; verify NOMAD *_Basal[l]amina.nxs masks are rejected/skipped, LoRA
    4.x/5.x key remapping works, and synthetic .nxs ingestion matches the exact NOMAD NeXus dataset path."""
    import numpy as np
    import pytest
    import tifffile
    from mic_agent.bm_1_11 import morphometry_cli as MC

    # 1. Synthetic 3-slice (3, 120, 220) grayscale TIFF stack vs (120, 220, 3) RGB TIFF
    px = 7.0
    rr, cc = np.mgrid[0:120, 0:220].astype(float)
    d = (rr - 60.0) * px
    base = np.clip(130.0 + 40.0 * np.exp(-np.maximum(np.abs(d) - 25.0, 0.0) / 35.0), 0, 255)
    base[np.abs(d) <= 25.0] = 65.0
    base_u8 = base.round().astype(np.uint8)
    vol = np.stack([base_u8, base_u8, base_u8], axis=0)
    tif_3d = tmp_path / 'sbfsem_stack.tif'
    tifffile.imwrite(str(tif_3d), vol, photometric='minisblack')

    # Gap only in interior slice 1 -> tests 3D discontinuity crosscheck on a single-file 3D TIFF
    keep1 = ~((cc >= 100) & (cc < 114))
    z_logits = np.stack([
        np.where(np.abs(d) <= 35.0, 7.0, -7.0),
        np.where((np.abs(d) <= 35.0) & keep1, 7.0, -7.0),
        np.where(np.abs(d) <= 35.0, 7.0, -7.0),
    ], axis=0).astype(np.float32)
    z_path = tmp_path / 'stack_logits.npy'
    np.save(z_path, z_logits)

    rep_3d = MC.run(tif_3d, px, tmp_path / 'out_3d', modality='sbfsem', logits=z_path)
    assert len(rep_3d['frames']) == 3
    assert rep_3d['stack'] is not None
    assert rep_3d['stack']['n_slices'] == 3
    assert rep_3d['stack']['slice_order'] == 'volume z-axis order'
    assert rep_3d['stack']['sbfsem_3d_discontinuity_crosscheck']['available'] is True
    assert (tmp_path / 'out_3d' / 'morphometry_stack.json').is_file()
    assert (tmp_path / 'out_3d' / 'slice_0001' / 'morphometry.json').is_file()

    # RGB (120, 220, 3) TIFF must stay a single 2D frame, not a 3-slice stack
    tif_rgb = tmp_path / 'tem_rgb.tif'
    tifffile.imwrite(str(tif_rgb), np.repeat(base_u8[..., None], 3, axis=2), photometric='rgb')
    frames_rgb, is_vol_rgb = MC.read_image_frames(tif_rgb)
    assert not is_vol_rgb and len(frames_rgb) == 1 and frames_rgb[0].shape == (120, 220)

    # 2. NOMAD mask filename guard & folder exclusion (works even without h5py)
    nxs_dir = tmp_path / 'nxs_only_masks'
    nxs_dir.mkdir()
    (nxs_dir / 'Os80_IIb_05_Basallamina.nxs').write_bytes(b'dummy')
    (nxs_dir / '03_Image_sequence_sorted_Hackathon0031_Basalamina.nxs').write_bytes(b'dummy')
    with pytest.raises(FileNotFoundError, match='annotation masks are skipped'):
        MC.list_slice_images(nxs_dir)
    with pytest.raises(ValueError, match='annotation mask'):
        MC.read_image_gray(nxs_dir / 'Os80_IIb_05_Basallamina.nxs')

    # 3. Transformers 4.x <-> 5.x LoRA key compatibility helper
    state_v5 = {'backbone.encoder.layer.0.attention.q_proj.lora_A.weight': 1,
                'backbone.encoder.layer.0.attention.v_proj.lora_B.weight': 2,
                'head.weight': 3}
    own_v4 = {'backbone.encoder.layer.0.attention.attention.query.lora_A.weight': 0,
              'backbone.encoder.layer.0.attention.attention.value.lora_B.weight': 0,
              'head.weight': 0}
    remapped = MC.CheckpointEnsemble._remap_lora_keys(state_v5, own_v4)
    assert set(remapped) == set(own_v4)

    # 4. Synthetic NOMAD .nxs ingestion + archetype projection (when h5py is available)
    if importlib.util.find_spec('h5py') is not None:
        import h5py
        nxs_ok = tmp_path / 'sample_tem.nxs'
        with h5py.File(nxs_ok, 'w') as hf:
            hf.create_dataset(MC.NXS_IMAGE_DATASET, data=base_u8)
        got = MC.read_image_gray(nxs_ok)
        assert got.shape == base_u8.shape and np.array_equal(got, base_u8.astype(np.float32))
        nxs_mix = tmp_path / 'nxs_mix'
        nxs_mix.mkdir()
        shutil.copy2(nxs_ok, nxs_mix / 'slice_0001.nxs')
        (nxs_mix / 'slice_0001_Basalamina.nxs').write_bytes(b'dummy')
        assert [p.name for p in MC.list_slice_images(nxs_mix)] == ['slice_0001.nxs']
        arch = REPO / 'bench' / 'results' / '2026-12-17-1-11-dec41e-atlas-r2' / 'eigenmodes_m5b.json'
        l2d = tmp_path / 'logit_2d.npy'
        np.save(l2d, z_logits[0])
        rep_nxs = MC.run(nxs_ok, px, tmp_path / 'out_nxs', modality='tem', logits=l2d, archetype_model=arch)
        assert rep_nxs['frames'][0]['archetype_projection']['available'] is True

