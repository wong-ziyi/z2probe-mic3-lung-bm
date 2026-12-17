# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""CPU-only DEC-41d retrospective morphometry on frozen development outputs."""
import argparse
import csv
import hashlib
import io
import json
import math
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.stats import t as student_t
from mic_agent.bm_1_11 import (DATA_REL, bio_morph_dec41d as BD,
                               correspondence_audit as CA, features_l1 as FL,
                               sbfsem_3d as S3)

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / DATA_REL
GRAY = DATA / 'preprocessed/images_gray'
RUN = REPO / 'runs/1_11_rd'
RESULT = 'bench/results/2026-12-16-1-11-rd-'
OUT = REPO / (RESULT + 'm4d-bio-morph')
M3 = RESULT + 'm3-sbfsem/summary_m3.json'
M4 = RESULT + 'm4-morph/summary_m4.json'
DIAG = RESULT + 'm4-morph/dev_grazing_diagnostic.json'
FROZEN = {
    M3: '84510187cd6aa64f31c35cb27e956f03ddcc57b81a40f6bd1516b50811424869',
    M4: '2ea52e8dcf1d71ec45e6a84a6719c6f2530390aaccc679a3eea2b9b1ac28478b',
    DIAG: 'daac2d857bbc8dec1602b0155e33150b29e60d8669c1a75e67de658e86eac3d9',
    'runs/1_11_rd/gpu_budget_ledger.json':
        '742ef649e724c1eabff54aee4aac257035c45d2ea25d26d40eb2b8c5f0921503',
}
SEEDS = ('42', '137', '2026')
TIERS = ('3.38_nm_per_px', '5.51_nm_per_px')
TD, TR, RAMP, CURV = 'tau_densa_nm', 'tau_rail_nm', 'max_flank_ramp_nm', 'curvature_rad_per_um'
ROUGH = 'roughness_iqr_over_med'
OBS = (TD, TR, RAMP, ROUGH)
GROUPS = ('matched', 'c2_only_unknown', 'all_c2', 'raw_brush')
PAIRS = ((0, 3), (2, 3), (1, 0))
CAVEATS = [
    'The +-15.0 nm TOST margin was pre-registered after observing the +12.5 nm pooled '
    'C2 - brush offset in dev_grazing_diagnostic.json.',
    'The n = 8 TEM frames originate from overlap-grouped folds F0..F3 of single specimen '
    'Os80_IIb. Frame-level df = 7 statistics are descriptive/exploratory rather than '
    'strictly independent replicates.',
    'Unpainted U has unknown status. Pooled sites repeat across seeds. Roughness is '
    'dimensionless and has no interpretable nm equivalence test.',
]


def verify():
    for name, digest in FROZEN.items():
        if hashlib.sha256((REPO / name).read_bytes()).hexdigest() != digest:
            raise SystemExit(f'Frozen SHA-256 mismatch for {name}')


def read(path):
    return json.loads((REPO / path).read_bytes())


def unitless_paired_stats(c2_vals, rb_vals, w_frame, w_seed):
    """Describe paired roughness ratios without applying a distance margin."""
    x, y = np.asarray(c2_vals, float), np.asarray(rb_vals, float)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    d = x - y
    n = len(d)
    mean = float(d.mean()) if n else None
    sd = float(d.std(ddof=1)) if n > 1 else None
    ba = None
    if n > 1:
        t = float(student_t.ppf(.975, n - 1))
        ba = dict(loa95_classic=[mean - 1.96 * sd, mean + 1.96 * sd],
                  loa95_exact_t=[mean - t * sd, mean + t * sd], t_0975_df=t)
    return dict(valid=n > 1, n_pairs=n, df=n - 1, dimensionless=True, tost_applicable=False,
                tost=None, equivalent_at_alpha_0_05=None, c2_median=np.median(x) if n else None,
                rb_median=np.median(y) if n else None, c2_mean=x.mean() if n else None,
                rb_mean=y.mean() if n else None, median_diff=np.median(d) if n else None,
                mean_diff=mean, sd_diff=sd, se_diff=sd / math.sqrt(n) if n > 1 else None,
                bland_altman=ba, wasserstein_frame=w_frame, wasserstein_frame_seed=w_seed)


def inputs():
    path = REPO / 'bench/results/2026-12-15-1-11-rd-m0/split_1_11_v1.json'
    payload = path.read_bytes()
    split_sha = hashlib.sha256(payload).hexdigest()
    if path.with_suffix('.sha256').read_text(encoding='utf-8') != f'{split_sha}  split_1_11_v1.json\n':
        raise SystemExit('Frozen SHA-256 mismatch for split_1_11_v1.json')
    split = json.loads(payload)
    cv = sorted({f for fold in split['tem_cv_folds'].values() for f in fold['val']})
    assert cv == [f'Os80_IIb_{i}' for i in (11, 17, 26, 28, 38, 39, 44, 46)]
    reserved = set(split['reserved_prospective_pool']['frames'])
    locked = {x for v in split['fold_locked_unlabelled'].values() if isinstance(v, list) for x in v}
    pool = set(split['rd_m2_unlabelled_pool']['frames'])
    prohibited = reserved | pool | locked | {'Os80_IIb_05'}
    assert not set(cv) & prohibited
    with (DATA / 'index/manifest_mic_1_11.csv').open(newline='') as stream:
        rows = {r['frame_id']: r for r in csv.DictReader(stream)}
    for f in cv:
        assert f not in prohibited and rows[f]['label_status'] == 'reviewed' and rows[f]['modality'] == 'TEM'
        mpath = (DATA / 'index' / rows[f]['mask_path']).resolve()
        assert mpath.parent == (DATA / 'annotations/masks_trinary').resolve() and mpath.is_file()
        rows[f]['reviewed_mask'] = mpath
    pools = dict(tem={f for f in rows if rows[f]['modality'] == 'TEM'}, reviewed_tem=cv,
                 reserved=reserved, fold_locked=locked, rd_m2_pool=pool)
    return cv, rows, pools, split_sha


def sites(m, px):
    kappa = BD.compute_branch_curvature_rad_per_um(m['sites'], px)
    return [dict(s, curvature_rad_per_um=float(k)) for s, k in zip(m['sites'], kappa, strict=True)]


def quant(v):
    x = np.asarray(v, float)
    x = x[np.isfinite(x)]
    return dict(zip(('median', 'q75', 'q95'), np.percentile(x, [50, 75, 95]) if x.size else [None]*3))


def irregular(ss, f, hot=None):
    z = BD.compute_z_thick([s[TD] for s in ss])
    if hot is not None:
        for s, val in zip(ss, z['z_thick']):
            if val > 2:
                hot.append(dict(fid=f, rc=s.get('pts_rc', s.get('rc')), z_thick=val, tau_densa_nm=s[TD]))
    return dict(frac_thickening_gt_2=z['frac_thickening'], frac_thinning_lt_neg1_5=z['frac_thinning'],
                **{'curvature_' + k: v for k, v in quant([s[CURV] for s in ss]).items()})


def mean_rows(rows):
    return {k: np.mean([r[k] for r in rows]) if all(r[k] is not None for r in rows) else None
            for k in rows[0]}


def audit(by_frame, info, balanced=False):
    n = min(map(len, by_frame.values()))
    records = [(f, ss[i]) for f, ss in by_frame.items()
               for i in (np.linspace(0, len(ss)-1, n).round().astype(int) if balanced else range(len(ss)))]
    ids = [f for f, _ in records]
    raw = {k: np.array([s[k] for _, s in records]) for k in (TD, TR, RAMP, CURV)}
    X = np.column_stack([np.log(raw[TD]), np.log(raw[TR]), np.log(raw[RAMP]), np.log1p(raw[CURV])])
    cat = dict(frame_id=ids, magnification_tier=[info[f]['tier'][:4] for f in ids])
    cont = dict(frame_contrast_mad=[info[f]['contrast_mad'] for f in ids])
    result = BD.audit_archetypes_and_confounders(
        X, BD.TEM_ARCH_FEATURES, cat, cont, raw_features_for_cluster_stats=raw,
        ks=(2, 3), seed=42, include_labels=True)
    result['min_frame_n'] = n
    idx = result.pop('row_index')
    labels = result.pop('labels_by_k')
    return result, (BD.pca_2d_svd(X[idx])['scores_2d'], labels)


def tem(cv, rows):
    keys = sorted(read(M4)['continuity_per_frame_seed'])
    assert len(keys) == 24
    expected = {f'{f}_F{i}_s{s}' for f in cv for i in range(4) for s in SEEDS}
    assert set(keys) <= expected
    root = RUN / 'm4/morph'
    details, ledger, gaps, hot, irr = {}, {}, [], [], []
    rb_gap_rows = []
    arch = {'c2': {}, 'raw_brush': {}}
    pooled = {g: {o: [] for o in OBS} for g in GROUPS}
    for f in cv:
        path = GRAY / (f + '.png')
        payload = path.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        if digest != rows[f]['image_sha256']:
            raise SystemExit(f'Image SHA-256 mismatch for {f}')
        ledger[f] = dict(path=path.relative_to(REPO).as_posix(), sha256=digest, verified=True)
        img = np.asarray(Image.open(io.BytesIO(payload)), np.float32)
        stats = FL.mad_stats(img)
        norm = FL.mad_normalize(img, stats=stats)
        rb = read(root / 'raw_brush' / (f + '.json'))
        px = float(rb['px_nm'])
        mpath = rows[f]['reviewed_mask']
        mask_bytes = mpath.read_bytes()
        ledger[f].update(mask_path=mpath.relative_to(REPO).as_posix(),
                         mask_sha256=hashlib.sha256(mask_bytes).hexdigest())
        brush_mask = np.asarray(Image.open(io.BytesIO(mask_bytes))) == 1
        rb_gaps = CA.extract_gaps_and_continuity(img, brush_mask, px, level_mad=rb['level_mad'])
        rb_ranked = BD.rank_gaps_by_contrast_drop(rb_gaps['gaps'], norm, px)
        rb_gap_rows.extend(dict(row, fid=f) for row in rb_ranked['ranked'])
        rb_summary = dict(n_total_gaps=rb_gaps['n_gaps'], n_ranked=len(rb_ranked['ranked']),
                          gap_counts=rb_gaps['gap_counts'])
        tier = TIERS[int(px >= 4.5)]
        assert (px < 4.5) == (int(f[-2:]) in (17, 26, 44, 46))
        frame = details[f] = dict(fid=f, px_nm=px, tier=tier, contrast_mad=float(stats[1]))
        full = sites(rb, px)
        brush = BD.filter_unfiltered_sites(full)
        reps = {'raw_brush': full}
        measures = {g: [] for g in GROUPS}
        fractions, per_seed = [], {}

        def collect(g, ss):
            record = {}
            for o in OBS:
                vals = [s.get(TD if o == ROUGH else o) for s in ss]
                st = BD.site_summary_stats(vals)
                record[o] = st[ROUGH if o == ROUGH else 'median_nm']
                # Roughness is a set statistic. Its pooled distribution uses frame-seed summaries.
                pooled[g][o].extend([record[o]] if o == ROUGH else vals)
            measures[g].append(record)

        collect('raw_brush', brush)
        for key in keys:
            if not key.startswith(f + '_'):
                continue
            dj = read(root / 'dev' / (key + '.json'))
            seed = str(dj['seed'])
            assert dj['frame_id'] == f and key == f"{f}_{dj['fold']}_s{seed}"
            assert seed not in per_seed and math.isclose(px, dj['px_nm'])
            full = sites(dj['morph'], px)
            c2 = BD.filter_unfiltered_sites(full)
            if seed == '42':
                reps['c2'] = full
            match = BD.stratify_matched_vs_unknown(c2, brush, px, match_nm=50.0)
            fractions.append({k: match[k] for k in ('matched_frac', 'unpainted_u_frac')})
            for g in GROUPS[:2]:
                collect(g, match[g])
            collect('all_c2', c2)
            per_seed[seed] = irregular(c2, f, hot if seed == '42' else None)
            ranked = BD.rank_gaps_by_contrast_drop(dj['gaps']['gaps'], norm, px)
            gaps.extend(dict(row, fid=f, seed=seed) for row in ranked['ranked'])
        assert set(per_seed) == set(SEEDS)
        frame.update(mean_rows(fractions))
        frame['medians'] = {g: mean_rows(v) for g, v in measures.items()}
        irr.append(dict(fid=f, c2=mean_rows(list(per_seed.values())), per_seed=per_seed,
                        raw_brush=irregular(brush, f), raw_brush_gap_summary=rb_summary))
        for g, ss in reps.items():
            arch[g][f] = [s for s in BD.filter_unfiltered_sites(ss, require_tau_rail=True)
                          if np.isfinite(s[CURV]) and s[CURV] >= 0 and s[RAMP] > 0]

    vectors = {t: {o: {g: [d['medians'][g][o] for d in details.values()
                           if t == 'pooled' or d['tier'] == t] for g in GROUPS} for o in OBS}
               for t in ('pooled', *TIERS)}
    comparisons = {}
    for o, vec in vectors['pooled'].items():
        comparisons[o] = {}
        for i, j in PAIRS:
            a, b = GROUPS[i], GROUPS[j]
            w_frame = BD.wasserstein_1d_nm(vec[a], vec[b])
            w_pool = BD.wasserstein_1d_nm(pooled[a][o], pooled[b][o])
            if o == ROUGH:
                rec = unitless_paired_stats(vec[a], vec[b], w_frame, w_pool)
            else:
                assert o in (TD, TR, RAMP)
                rec = BD.paired_concordance_stats(vec[a], vec[b], margin_nm=15.0)
                rec.update(wasserstein_frame=w_frame, wasserstein_pooled_sites=w_pool)
            comparisons[o][a + '_vs_' + b] = rec
    diag = read(DIAG)
    parity = {}
    for g, name, prefix in [('all_c2', 'all_c2', 'pooled_cv'),
                            ('raw_brush', 'rb', 'raw_brush_comparator/pooled')]:
        for o in (TD, TR):
            med = BD.site_summary_stats(pooled[g][o])['median_nm']
            field = f'{prefix}/unfiltered_dual_plus_grazing/{o[:-3]}/median_nm'
            expected = diag
            for key in field.split('/'):
                expected = expected[key]
            diff = abs(med - expected)
            if not diff < .05:
                raise SystemExit(f'Diagnostic parity failed for {field}: {med} vs {expected}')
            parity[f'baseline_{name}_{o[:-3]}_med'] = med
            parity[f'{name}_{o}_diagnostic_fields'] = dict(
                field=field, value=expected, computed=med, abs_diff=diff)
    drop = 'core_contrast_drop_mad'
    seed42 = [g for g in gaps if g['seed'] == '42']
    top = sorted(seed42, key=lambda g: -g[drop])[:10]
    hot.sort(key=lambda r: -r['z_thick'])
    diffs = {k: [r['c2'][k]-r['raw_brush'][k] if None not in (r['c2'][k], r['raw_brush'][k])
                 else None for r in irr] for k in irr[0]['c2']}
    audits, plots = {}, {}
    for name in ('c2', 'c2_balanced', 'raw_brush'):
        audits[name], plots[name] = audit(arch[name.split('_balanced')[0]], details, name == 'c2_balanced')
    return dict(read_ledger=dict(opened=ledger, n_reserved_frames_read=0, os80_iib_05_read=False),
                goal3=dict(per_frame=list(details.values()), vectors=vectors, comparisons=comparisons,
                           dev_grazing_diagnostic=parity),
                goal4=dict(per_frame=irr, paired_c2_minus_brush=diffs, hotspots=hot[:8], top_10=top,
                           seed42_n_ranked=len(seed42), seed42_drop_mad=quant([g[drop] for g in seed42]),
                           raw_brush_top_10=sorted(rb_gap_rows, key=lambda g: -g[drop])[:10],
                           raw_brush_n_ranked=len(rb_gap_rows),
                           raw_brush_drop_mad=quant([g[drop] for g in rb_gap_rows]),
                           pooled_drop_mad=quant([g[drop] for g in gaps])),
                goal5=audits), plots


def check_fg(mask, expected, field):
    observed = float(mask.mean())
    if not abs(observed - expected) < 1e-4:
        raise SystemExit(f'Foreground verification failed for {field}: {observed} vs {expected}')
    return dict(observed=observed, expected=expected, field=field)


def sbf(rows, pools):
    align = S3.load_alignment(DATA / 'index/sbfsem_alignment.json')
    ids, ref = S3.SBF_FRAMES, S3.SBF_LABELLED
    ledger = S3.SbfReadLedger(ids, REPO)
    imgs = {f: ledger.read_png(f, GRAY / (f+'.png'), rows[f]['image_sha256']) for f in ids}
    brush = ledger.read_png(ref, DATA / 'annotations/masks_trinary/03_Image_sequence_sorted_Hackathon0031_mask.png') == 1
    st = S3.mad_stats(S3.crop_sbfsem_train_half(S3.train_half_from_native(imgs[ref])))
    val = S3.normalize(S3.val_half_from_native(imgs[ref]), st)
    rb = S3.val_half_from_native(brush)
    summary = read(M3)
    a, b = [summary[k]['arms']['VFM_nnPU_L8'] for k in ('part_a', 'part_b')]
    masks, checks = {}, {}
    for seed in SEEDS:
        logits = np.load(RUN / f'm3/part_a/logits/VFM_nnPU_L8/s{seed}_val.npy')
        r = a['train_half_cal']['rules_by_seed'][seed]['rule']
        threshold = (math.log(r['p']/(1-r['p'])) if r['kind'] == 'global'
                     else float(np.quantile(logits, 1-r['pi'])))
        masks[seed] = logits >= threshold
        expected = float(a['train_half_cal']['per_seed'][seed]['pred_fg_frac'])
        field = f'part_a.arms.VFM_nnPU_L8.train_half_cal.per_seed.{seed}.pred_fg_frac'
        checks[seed] = check_fg(masks[seed], expected, field)
    part_a = BD.sbfsem_part_a_concordance(masks, rb, val)
    stack = S3.align_stack([S3.normalize(imgs[f], S3.mad_stats(imgs[f])) for f in ids],
                           ids, align['shifts'], ref=ref)
    volume = np.load(RUN / 'm3/part_b/logits/VFM_nnPU_L8_natural_seedmean.npy') >= float(b['threshold_logit'])
    for i, f in enumerate(ids):
        expected = float(b['pred_fg_frac_per_slice'][i])
        field = f'part_b.arms.VFM_nnPU_L8.pred_fg_frac_per_slice[{i}]'
        checks[f] = check_fg(volume[i], expected, field)
    part_b = BD.sbfsem_part_b_irregularity_and_dropouts(volume, stack, ids, align['shifts'])
    # Centre on a densely annotated tile for a reproducible display crop.
    h, w = rb.shape
    blocks = rb[:h//128*128, :w//128*128].reshape(h//128, 128, w//128, 128).sum((1, 3))
    y, x = np.unravel_index(blocks.argmax(), blocks.shape)
    y, x = np.clip([128*y-192, 128*x-192], 0, [h-512, w-512])
    sl = np.s_[y:y+512, x:x+512]
    overlay = BD.render_concordance_overlay(val[sl], rb[sl], masks['42'][sl], 7., bar_nm=1000.)
    return dict(part_a=part_a, part_b=part_b, read_ledger=ledger.report(pools),
                foreground_checks=checks), overlay


def convergence(t, s):
    table = {tier: {g: BD.site_summary_stats(v)['median_nm'] for g, v in vec[TD].items()}
             for tier, vec in t['goal3']['vectors'].items()}
    a, b = s['part_a'], s['part_b']
    agg = a['multi_seed_aggregate']['pooled_across_seeds_descriptive_only']
    va = {g: agg[g]['median_nm'] for g in ('all_vfm', 'matched', 'vfm_only_unknown')}
    va['raw_brush_0031'] = a['raw_brush']['median_nm']
    ref = b['goal5_archetypes']['audit_1_ref_anchored_3d']
    return dict(tem_frame_medians_nm=table, sbfsem_a_7_nm_per_px=va,
                sbfsem_b_0031=dict(in_plane_nm=b['per_slice_stability'][-1]['median_nm'],
                                   **ref['thickness_3d_all']),
                disclosure=BD.DEC39_DISCLOSURES)


def save(fig, name):
    path = RUN / 'm4d_bio/figures' / (name+'.png')
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    S3.write_png_stripped(path, np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
    plt.close(fig)
    assert set(S3.png_chunk_types(path.read_bytes())) <= {b'IHDR', b'IDAT', b'IEND'}
    return path.relative_to(REPO).as_posix()


def panels():
    return plt.subplots(1, 3, figsize=(14, 4.5), dpi=150, layout='constrained')


def figures(t, plots, s, overlay):
    paths = []
    fig, (a, b, c) = panels()
    goal = t['goal3']
    for j, (g, label) in enumerate(zip(('matched', 'c2_only_unknown', 'raw_brush'), ('Matched', 'U', 'Brush'))):
        lo, med, hi = np.array([
            np.percentile(goal['vectors'][tier][TD][g], [25, 50, 75]) for tier in (*TIERS, 'pooled')]).T
        a.errorbar(np.arange(3)+(j-1)*.18, med, yerr=[med-lo, hi-med], fmt='o', capsize=4, label=label)
    a.set_xticks(range(3), ['3.38', '5.51', 'Pooled'])
    a.set(title='Densa width · median and IQR', xlabel='Sampling (nm/px)', ylabel='Frame width (nm)')
    a.legend()
    b.axvspan(-15, 15, color='#d6ede7')
    b.axvline(0, color='gray', lw=1)
    for i, rec in enumerate(goal['comparisons'][TD].values()):
        b.plot(rec['tost']['ci90_mean_diff_nm'], [i, i], lw=3, color='#16698a')
        b.scatter(rec['mean_bias_nm'], i, color='#182644')
    b.set_yticks(range(3), ['Matched − brush', 'All − brush', 'U − matched'])
    b.set(title='Paired TOST · n = 8', xlabel='Mean difference and 90% CI (nm)')
    target = (t['goal4']['top_10'] or t['goal4']['hotspots'])[0]
    f = target['fid']
    px = next(d['px_nm'] for d in goal['per_frame'] if d['fid'] == f)
    payload = (GRAY / (f+'.png')).read_bytes()
    assert hashlib.sha256(payload).hexdigest() == t['read_ledger']['opened'][f]['sha256']
    img = np.asarray(Image.open(io.BytesIO(payload)))
    y, x = np.rint(target.get('mid_rc', target.get('rc'))).astype(int)
    y0, x0 = np.clip([y-192, x-192], 0, np.array(img.shape)-384)
    c.imshow(S3.draw_scale_bar(S3.gray_u8(img[y0:y0+384, x0:x0+384]), px, 500, '500 nm'))
    c.scatter(x-x0, y-y0, facecolors='none', edgecolors='cyan', s=180)
    c.set(title=f'TEM triage · {f}', xlabel='MIC Hackathon 3 · 1.11 · CC-BY-4.0', xticks=[], yticks=[])
    paths.append(save(fig, 'tem_bio_concordance_irregularity'))

    fig, axes = panels()
    for ax, g, title in zip(axes, ('c2', 'raw_brush'), ('C2', 'Brush replication')):
        xy, labels = plots[g]
        ax.scatter(*xy.T, c=labels['k2'], cmap='coolwarm', s=2, alpha=.35)
        ax.set(title=title+' · k = 2', xlabel='PC1', ylabel='PC2')
    ax = axes[2]
    for i, (key, label, level) in enumerate([('max_cramers_v', 'Cramér’s V', .30),
                                             ('max_pc_eta2', 'PC η²', .25)]):
        ax.bar(np.arange(3)+(i-.5)*.35, [r['confounder_verdict'][key] for r in t['goal5'].values()],
               .35, label=label)
        ax.axhline(level, color=f'C{i}', ls='--')
    ax.set_xticks(range(3), ['C2', 'Balanced C2', 'Brush'])
    ax.set(title='Maximum confounder association', ylim=(0, 1.1))
    ax.legend()
    paths.append(save(fig, 'tem_bio_archetypes_confounders'))

    fig, (a, b, c) = panels()
    part = s['part_b']
    hist = part['axial_persistence']['dropouts_run_ge1']['dropout_slice_histogram']
    ids = part['fids']
    a.plot(range(7), [r['median_nm'] for r in part['per_slice_stability']], 'o-')
    a.set_xticks(range(7), [f[-4:] for f in ids], rotation=30)
    a.set(title='Axial continuity', ylabel='Median FWHM (nm)')
    twin = a.twinx()
    twin.bar(range(7), [hist.get(f, 0) for f in ids], alpha=.35, color='C1')
    twin.set_ylabel('Dropouts', color='C1')
    clusters = part['goal5_archetypes']['audit_1_ref_anchored_3d']['per_cluster_widths']['k2']['clusters']
    for j, pitch in enumerate(('50_nm', '70_nm')):
        stats = [r['thickness_3d_normal']['z_pitch_pair_nm'][pitch] for r in clusters]
        b.bar(np.arange(len(stats))+(j-.5)*.35, [v.get('median', v.get('median_nm')) for v in stats],
              .35, label=pitch.replace('_', ' '))
    b.set_xticks([0, 1], ['Cluster 1', 'Cluster 2'])
    b.set(title='3D-normal width', ylabel='Median (nm)')
    b.legend(title='Z pitch')
    c.imshow(overlay)
    c.set(title='0031 · validation half', xlabel='VFM cyan · brush yellow · CC-BY-4.0', xticks=[], yticks=[])
    paths.append(save(fig, 'sbfsem_3d_irregularity_persistence'))
    return paths


def code_provenance():
    paths = ['src/mic_agent/bm_1_11/bio_morph_dec41d.py', 'scripts/bm_1_11_m4d_bio.py']
    try:
        commit = subprocess.check_output(['git', 'rev-parse', '--short=12', 'HEAD'],
                                         cwd=REPO, text=True).strip()
        subprocess.check_output(['git', 'ls-files', '--error-unmatch', '--', *paths], cwd=REPO)
        diff = subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', *paths], cwd=REPO)
        if diff.returncode != 1:
            diff.check_returncode()
        return commit, diff.returncode == 0
    except (OSError, subprocess.CalledProcessError):
        return 'unknown', None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=8, help='CPU worker ceiling (serial analysis)')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    verify()
    cv, rows, pools, split_sha = inputs()
    t, plots = tem(cv, rows)
    s, overlay = sbf(rows, pools)
    commit, code_clean = code_provenance()
    command = f'PYTHONPATH=src python scripts/bm_1_11_m4d_bio.py --workers {args.workers}'
    table = convergence(t, s)
    summary = S3.json_safe(dict(
        command=command, commit=commit, code_clean=code_clean, claim_ceiling=CA.DEC39_CLAIM_CEILING,
        split_1_11_v1_sha256=split_sha,
        exploratory_framing='post_hoc_exploratory_single_specimen_dev_only',
        statistical_caveats=CAVEATS, n_reserved_frames_read=0, os80_iib_05_read=False,
        gpu_hours=0.0, h1_2b_status_unchanged='UNRESOLVED',
        frozen_inputs={p: dict(sha256=h, verified_before=True, verified_after=True) for p, h in FROZEN.items()},
        tem=t, sbfsem=s, cross_modality=table, figures=figures(t, plots, s, overlay)))
    S3.validate_zpitch_pair(summary)
    lines = ['# DEC-41d dual-modality development analysis', '',
             f'Frozen split_1_11_v1.json SHA-256 is `{split_sha}`.', '',
             f"Development only, post hoc, one specimen. Code commit `{commit}` (code_clean={code_clean}).", '', f'`{command}`', '',
             'No reserved frames or Os80_IIb_05 were read. GPU use was 0.0 h. H1-2b remains UNRESOLVED.',
             '', '## DEC-39 disclosure', '', *BD.DEC39_DISCLOSURES, BD.SBF_PART_A_CAVEAT,
             BD.SBF_PART_B_CAVEAT, '', *CAVEATS, '', '## Densa and FWHM medians (nm)', '',
             '| Sampling | All | Matched | Unpainted U | Brush |', '|---|---:|---:|---:|---:|']
    for tier, v in table['tem_frame_medians_nm'].items():
        lines.append(f"| TEM {tier} | {v['all_c2']:.2f} | {v['matched']:.2f} | "
                     f"{v['c2_only_unknown']:.2f} | {v['raw_brush']:.2f} |")
    va = table['sbfsem_a_7_nm_per_px']
    lines.append(f"| SBF-SEM 7 nm/px | {va['all_vfm']:.2f} | {va['matched']:.2f} | "
                 f"{va['vfm_only_unknown']:.2f} | {va['raw_brush_0031']:.2f} |")
    ref = table['sbfsem_b_0031']
    lines.extend(['', 'TEM uses medians across frame summaries. SBF-SEM A pools sites across seeds.',
                  f"Part B 0031 in-plane median is {ref['in_plane_nm']:.2f} nm."])
    for pitch, v in ref['z_pitch_pair_nm'].items():
        lines.append(f"At {pitch.replace('_', ' ')} Z pitch the 3D-normal median is "
                     f"{v.get('median', v.get('median_nm')):.2f} nm.")
    goal4 = t['goal4']
    def gap_line(label, top_key, prefix):
        drops = [g['core_contrast_drop_mad'] for g in goal4[top_key]]
        return (f"{label} top_10 median {quant(drops)['median']}, "
                f"median {goal4[prefix + '_drop_mad']['median']}, n_ranked={goal4[prefix + '_n_ranked']}")
    lines.extend(['', 'Goal 4 contrast drop (MAD) — ' + gap_line('C2 seed 42', 'top_10', 'seed42')
                  + ' vs ' + gap_line('raw_brush', 'raw_brush_top_10', 'raw_brush') + '.'])
    lines.extend(['', '## R-4 Model Provenance', '',
                  '- `src/mic_agent/bm_1_11/bio_morph_dec41d.py` authored by `claude-opus-5-5`.',
                  '- `scripts/bm_1_11_m4d_bio.py` and `DEC-41d` tests authored by `gpt-6.3-astra` under explicit user-authorized `RT-0` fallback (after Claude routes hit quota/API limits).',
                  '- Blind adversarial review status: run separately on the committed snapshot via codex exec -m gpt-6.3-astra -s read-only (`runs/1_11_rd/reviews/rd_m4d_bio_r1_gpt63.md` / `rd_m4d_bio_r2_gpt63.md`); see review artifacts and commit metadata for the verdict.', ''])
    payload = json.dumps(summary, indent=2, allow_nan=False) + '\n'
    verify()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'summary_m4d_bio.json').write_text(payload, encoding='utf-8')
    (OUT / 'NOTES.md').write_text('\n'.join(lines), encoding='utf-8')
    verify()


if __name__ == '__main__':
    main()
