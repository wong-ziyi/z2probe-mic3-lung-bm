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
                '2026-12-16-1-11-rd-m4d-bio-morph')
N_CHECKS = 19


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
