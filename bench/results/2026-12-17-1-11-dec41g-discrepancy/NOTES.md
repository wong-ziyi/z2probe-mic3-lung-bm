# DEC-41g: human-AI 3-way discrepancy atlas (Challenge 1.11)

Every number here is **dev only, single specimen Os80_IIb** (candidate, hypothesis-generating, single-specimen audit; never held-out, never a generalization claim). The SBF-SEM Z-pitch is an unresolved dual `{50, 70}` nm, every width is an apparent 2D width under the DEC-39 ceiling, and `H1-2b = UNRESOLVED (0/8 reserved)`. DEC-41f F1 GPU parity (< 1e-4): **FAIL** (historical status `FAIL_NUMERIC_ONLY`). Compute: 0.0 GPU-h (CPU only, cached out-of-fold logits).

Protocol freeze: `bench/results/2026-12-17-1-11-dec41g-discrepancy/protocol_freeze_dec41g.json` (SHA-256 `b4793d3fafaa430555fc38dd52c9b520288ac458b67e69b33214af771f74942d`).

## Round 2 remediation (DEC-41g.1, additive)

Blind review `runs/1_11_rd/reviews/dec41g_r1_gpt63.md`: REQUEST_CHANGES (2 MUST_FIX, 3 SHOULD_FIX, 1 MINOR). Round 2 recomputes everything from the same 65 inputs and writes only `summary_dec41g_r2.json`, `read_ledger_dec41g_r2.json` and this NOTES.md (with sidecars). The Round-1 receipts of `f9ad162` are preserved byte-for-byte and verified against their sidecars before any write: `summary_dec41g.json` SHA-256 `0e3256af3d05c76515a6f701e7f1a7646c1d5b50be67d0c6354fe20c4f984586`, `read_ledger_dec41g.json` SHA-256 `f3095ab1babfac273c6b47cfcbb80c55cd1a3b515a31a9ed976e46cf25eaf030`.

- MUST_FIX 1 (custody wording): 65 files opened: 63 frozen-SHA-256-pinned inputs (36 repo, 27 external read-only) plus 2 unpinned freeze/sidecar files self-checked by verify_freeze(). Round 1 wrongly said every one of the 65 matched a frozen SHA-256.
- MUST_FIX 2 (Wilcoxon): Round 2 called SciPy exact Wilcoxon (`zero_method='wilcox'`, `method='exact'`) directly on all 6 primary features of both families (0 substitutions / refusals).
  Family A `split_paired_frac`: W = 0.0, p = 0.5000 (Round 1 sign-flip substitute p = 0.5000, identical).
  Family B `split_paired_frac`: W = 0.0, p = 0.2500 (Round 1 sign-flip substitute p = 0.2500, identical).
  Disclosed deviation: historical Round 1 (f9ad162) preemptively skipped scipy.stats.wilcoxon whenever a delta set held a zero or a tied |delta| and substituted the exact sign-flip p, although the freeze substitutes only if SciPy refuses the exact computation; SciPy was never attempted for A:split_paired_frac, B:split_paired_frac. Round 2 calls SciPy first on every feature; the R1 receipts are preserved byte-for-byte and are not rewritten.
- R1 reproduction (exact equality of JSON-round-tripped values (no tolerance)): 0/12 primary delta sets, 0/12 primary p-values and 0/12 Holm-adjusted p-values differ; site counts identical: True; SBF-SEM block identical: True; verdicts: Family A INCONCLUSIVE -> INCONCLUSIVE, Family B INCONCLUSIVE -> INCONCLUSIVE. Summary fields that differ are Wilcoxon implementation fields only (8 paths); the ledger file list is identical.
- SHOULD_FIX a (provenance): `~/.venvs/mic_hackathon_3/bin/python scripts/bm_1_11_human_ai_discrepancy.py --r2 --no-figures --ssd-runs-root <external_ssd_run_root>` (runner `scripts/bm_1_11_human_ai_discrepancy.py` SHA-256 `b2bfa6a73461dfde6cb775d236333cf8846f937db546bf5d6fa88e13b90e357c`, on top of `f9ad162`; Python 3.12.9, NumPy 2.5.5, SciPy 1.18.1). --ssd-runs-root is the read-only run folder whose name equals the frozen ssd_run_id 20261217-1.11-local5080-4fold-nnpu-sbfsem; only relative sub-paths are recorded.
- SHOULD_FIX b (firewall): Ledger.read refuses any symlink component or out-of-root resolution before any byte is opened.
- SHOULD_FIX c (ledger scope): ssd_writes = 0 is application-level read-only ledger accounting (zero write calls issued by this script; not an OS-level filesystem audit).
- MINOR (power): even at n = 6 or 7 the exact two-sided floor 2/2^n cannot clear the first six-feature Holm threshold 0.05/6; the frozen n < 6 underpower flag is unchanged and the observed n = 4 INCONCLUSIVE reading is unaffected (floors: n = 6 -> 0.03125, n = 7 -> 0.01562, n = 8 -> 0.007812; first threshold 0.00833; smallest n that can clear it: 8).

## Custody

- files opened: 65 (38 repo, 27 external read-only from run `20261217-1.11-local5080-4fold-nnpu-sbfsem`): 63 frozen-SHA-256-pinned inputs (36 repo, 27 external read-only), every one matching its frozen SHA-256, plus 2 unpinned freeze/sidecar files self-checked by verify_freeze() (`protocol_freeze_dec41g.json`, `protocol_freeze_dec41g.sha256`)
- Round-1 receipts additionally opened read-only for the reproduction check: 4 (all match their sidecars: True; Round-1 files written: 0)
- symlinked or out-of-root paths refused: 0
- reserved frames read: 0/8; fold-locked read: 0/3; Os80_IIb_05 read: False; SSD writes: 0 (application-level read-only ledger accounting (zero write calls issued by this script; not an OS-level filesystem audit))

## Site counts (TEM, 8 frames, all sites / measurable-class sites)

| stratum | all sites | measurable |
|---|---:|---:|
| DualAI_minus_Human | 1204 | 1110 |
| Human_intersect_DualAI | 10191 | 9490 |
| Human_minus_DualAI | 887 | 807 |
| Human_minus_DualAI_eroded_rim | 885 | 806 |
| SingleAI_only_DINOv2 | 513 | 444 |
| SingleAI_only_EMDINO | 292 | 263 |
| human_eroded_rim_matched | 10369 | 9715 |
| human_raw_brush_matched | 10412 | 9743 |

SingleAI_only_* strata are uncertainty strata: descriptive only, never pooled into consensus, never in a Holm family.

## Family A: DualAI_minus_Human minus Human_intersect_DualAI

- n_frames_eligible = 4 (>= 20 measurable sites in each arm); excluded: Os80_IIb_26, Os80_IIb_11, Os80_IIb_44, Os80_IIb_28
- underpowered_for_holm = True
- Holm rejections at 0.05: 0/6 (sign-flip Holm: 0/6)

| feature | n | median Delta | mean Delta | 95% CI (median) | k/n | p (primary) | method | Holm p | sign-flip p | sign-flip Holm p |
|---|---:|---:|---:|---|---|---:|---|---:|---:|---:|
| tau_densa_nm | 4 | 0.321 | 2.55 | [-21.9, 31.5] | 2/4 | 0.8750 | SciPy Wilcoxon exact (W = 4) | 1.0000 | 0.7500 | 1.0000 |
| lamina_rara_contrast | 4 | -0.0769 | -0.0963 | [-0.234, 0.00299] | 3/4 | 0.2500 | SciPy Wilcoxon exact (W = 1) | 1.0000 | 0.2500 | 1.0000 |
| flank_asymmetry_nm | 4 | 1 | 5.25 | [-20, 39] | 2/4 | 0.8750 | SciPy Wilcoxon exact (W = 4) | 1.0000 | 0.7500 | 1.0000 |
| curvature_rad_per_um | 4 | 2.26 | 2.1 | [1.16e-13, 3.88] | 4/4 | 0.1250 | SciPy Wilcoxon exact (W = 0) | 0.7500 | 0.2500 | 1.0000 |
| split_paired_frac | 4 | -0.0164 | -0.0234 | [-0.0609, 0] | 2/4 | 0.5000 | SciPy Wilcoxon exact (W = 0) | 1.0000 | 0.5000 | 1.0000 |
| trilaminar_vs_compact_frac | 4 | -0.228 | -0.208 | [-0.396, 0.02] | 3/4 | 0.2500 | SciPy Wilcoxon exact (W = 1) | 1.0000 | 0.2500 | 1.0000 |

Exploratory secondary (quarantined, never in Holm, uncorrected):

- broad_grazing_frac: n = 4, median Delta = -0.00263, k/n = 2/4, uncorrected sign-flip p = 0.7500
- normalized_contrast: n = 4, median Delta = -0.211, k/n = 3/4, uncorrected sign-flip p = 0.3750
- qa_ensemble_std: n = 4, median Delta = 0.00301, k/n = 2/4, uncorrected sign-flip p = 0.5000
- tau_rail_nm: n = 4, median Delta = -7.5, k/n = 3/4, uncorrected sign-flip p = 0.3750

Sensitivity (descriptive, median Delta and k/n):

- tau_densa_nm: high_mag_3.37705: -13.9 (2/2); low_mag_5.510343: 19 (2/2); drop_F0: 4.77 (1/2); drop_F1: 0.321 (2/4); drop_F2: 0.321 (2/4); drop_F3: 0.321 (1/2); drop_F1_and_F3: 0.321 (1/2)
- lamina_rara_contrast: high_mag_3.37705: -0.176 (2/2); low_mag_5.510343: -0.0161 (1/2); drop_F0: -0.135 (2/2); drop_F1: -0.0769 (3/4); drop_F2: -0.0769 (3/4); drop_F3: -0.0578 (1/2); drop_F1_and_F3: -0.0578 (1/2)
- flank_asymmetry_nm: high_mag_3.37705: 25.5 (2/2); low_mag_5.510343: -15 (2/2); drop_F0: 14.5 (1/2); drop_F1: 1 (2/4); drop_F2: 1 (2/4); drop_F3: -4 (1/2); drop_F1_and_F3: -4 (1/2)
- curvature_rad_per_um: high_mag_3.37705: 3.03 (2/2); low_mag_5.510343: 1.17 (2/2); drop_F0: 1.09 (2/2); drop_F1: 2.26 (4/4); drop_F2: 2.26 (4/4); drop_F3: 3.11 (2/2); drop_F1_and_F3: 3.11 (2/2)
- split_paired_frac: high_mag_3.37705: -0.0164 (1/2); low_mag_5.510343: -0.0304 (1/2); drop_F0: -0.0468 (2/2); drop_F1: -0.0164 (2/4); drop_F2: -0.0164 (2/4); drop_F3: 0 (0/2); drop_F1_and_F3: 0 (0/2)
- trilaminar_vs_compact_frac: high_mag_3.37705: -0.305 (2/2); low_mag_5.510343: -0.111 (1/2); drop_F0: -0.188 (1/2); drop_F1: -0.228 (3/4); drop_F2: -0.228 (3/4); drop_F3: -0.228 (2/2); drop_F1_and_F3: -0.228 (2/2)

**Null result (R-5):** no primary feature of Family A passes Holm at 0.05 (underpowered for Holm: with n = 4 frames the exact two-sided floor is 0.125, so no feature could pass; this is INCONCLUSIVE, not evidence of equivalence).
The frozen positive reading of a Family A null (consensus unpainted AI detections match the human-labelled BM distribution) is therefore NOT supported by this run; the per-frame deltas above are descriptive only.

SciPy exact Wilcoxon was called directly on all 6 primary features of Family A; 0 substitutions or refusals.

## Family B: Human_minus_DualAI minus human_raw_brush_matched

- n_frames_eligible = 4 (>= 20 measurable sites in each arm); excluded: Os80_IIb_26, Os80_IIb_44, Os80_IIb_46, Os80_IIb_38
- underpowered_for_holm = True
- Holm rejections at 0.05: 0/6 (sign-flip Holm: 0/6)

| feature | n | median Delta | mean Delta | 95% CI (median) | k/n | p (primary) | method | Holm p | sign-flip p | sign-flip Holm p |
|---|---:|---:|---:|---|---|---:|---|---:|---:|---:|
| tau_densa_nm | 4 | -3.29 | 4.37 | [-8.64, 32.7] | 2/4 | 1.0000 | SciPy Wilcoxon exact (W = 5) | 1.0000 | 0.8750 | 1.0000 |
| lamina_rara_contrast | 4 | 0.0295 | 0.0767 | [-0.0773, 0.325] | 3/4 | 0.6250 | SciPy Wilcoxon exact (W = 3) | 1.0000 | 0.6250 | 1.0000 |
| flank_asymmetry_nm | 4 | 2 | 8 | [-11, 39] | 2/4 | 0.8750 | SciPy Wilcoxon exact (W = 4) | 1.0000 | 0.7500 | 1.0000 |
| curvature_rad_per_um | 4 | 2.02 | 1.62 | [-2.05, 4.47] | 3/4 | 0.3750 | SciPy Wilcoxon exact (W = 2) | 1.0000 | 0.3750 | 1.0000 |
| split_paired_frac | 4 | 0.136 | 0.151 | [0, 0.333] | 3/4 | 0.2500 | SciPy Wilcoxon exact (W = 0) | 1.0000 | 0.2500 | 1.0000 |
| trilaminar_vs_compact_frac | 4 | 0.0547 | 0.0891 | [0.000522, 0.247] | 4/4 | 0.1250 | SciPy Wilcoxon exact (W = 0) | 0.7500 | 0.1250 | 0.7500 |

Exploratory secondary (quarantined, never in Holm, uncorrected):

- broad_grazing_frac: n = 4, median Delta = 0.0624, k/n = 3/4, uncorrected sign-flip p = 0.3750
- normalized_contrast: n = 4, median Delta = -0.151, k/n = 3/4, uncorrected sign-flip p = 0.2500
- qa_ensemble_std: n = 4, median Delta = 0.202, k/n = 4/4, uncorrected sign-flip p = 0.1250
- tau_rail_nm: n = 4, median Delta = -12, k/n = 3/4, uncorrected sign-flip p = 0.8750

Sensitivity (descriptive, median Delta and k/n):

- tau_densa_nm: high_mag_3.37705: 1.76 (1/1); low_mag_5.510343: -8.35 (2/3); drop_F0: -8.49 (2/2); drop_F1: 1.76 (2/3); drop_F2: 1.76 (2/3); drop_F3: -3.29 (2/4); drop_F1_and_F3: 1.76 (2/3)
- lamina_rara_contrast: high_mag_3.37705: 0.325 (1/1); low_mag_5.510343: 0.00848 (2/3); drop_F0: -0.0344 (1/2); drop_F1: 0.0505 (2/3); drop_F2: 0.0505 (3/3); drop_F3: 0.0295 (3/4); drop_F1_and_F3: 0.0505 (2/3)
- flank_asymmetry_nm: high_mag_3.37705: 39 (1/1); low_mag_5.510343: -6 (2/3); drop_F0: 2 (1/2); drop_F1: 10 (2/3); drop_F2: -6 (2/3); drop_F3: 2 (2/4); drop_F1_and_F3: 10 (2/3)
- curvature_rad_per_um: high_mag_3.37705: 1.99 (1/1); low_mag_5.510343: 2.05 (2/3); drop_F0: 3.26 (2/2); drop_F1: 1.99 (2/3); drop_F2: 1.99 (2/3); drop_F3: 2.02 (3/4); drop_F1_and_F3: 1.99 (2/3)
- split_paired_frac: high_mag_3.37705: 0 (0/1); low_mag_5.510343: 0.182 (3/3); drop_F0: 0.212 (2/2); drop_F1: 0.182 (2/3); drop_F2: 0.0903 (2/3); drop_F3: 0.136 (3/4); drop_F1_and_F3: 0.182 (2/3)
- trilaminar_vs_compact_frac: high_mag_3.37705: 0.247 (1/1); low_mag_5.510343: 0.00896 (3/3); drop_F0: 0.00474 (2/2); drop_F1: 0.1 (3/3); drop_F2: 0.1 (3/3); drop_F3: 0.0547 (4/4); drop_F1_and_F3: 0.1 (3/3)

**Null result (R-5):** no primary feature of Family B passes Holm at 0.05 (underpowered for Holm: with n = 4 frames the exact two-sided floor is 0.125, so no feature could pass; this is INCONCLUSIVE, not evidence of equivalence).

SciPy exact Wilcoxon was called directly on all 6 primary features of Family B; 0 substitutions or refusals.

## Cross-source sensitivity (outside Holm)

cross-source sensitivity (outside Holm): Human_minus_DualAI on human_raw_brush vs Human_intersect_DualAI on dual_ai_mask

- curvature_rad_per_um: n = 4, median Delta = 1.57, k/n = 3/4, uncorrected sign-flip p = 0.6250
- flank_asymmetry_nm: n = 4, median Delta = 7, k/n = 2/4, uncorrected sign-flip p = 0.6250
- lamina_rara_contrast: n = 4, median Delta = -0.00831, k/n = 2/4, uncorrected sign-flip p = 0.8750
- split_paired_frac: n = 4, median Delta = 0.257, k/n = 3/4, uncorrected sign-flip p = 0.2500
- tau_densa_nm: n = 4, median Delta = -6.55, k/n = 2/4, uncorrected sign-flip p = 0.7500
- trilaminar_vs_compact_frac: n = 4, median Delta = 0.0483, k/n = 3/4, uncorrected sign-flip p = 0.2500

Curvature spacing guard (> 50 nm mean site spacing, curvature set to NaN): not triggered on any TEM (frame, mask).

## SBF-SEM 0031 val half (descriptive only, zero tests)

03_Image_sequence_sorted_Hackathon0031 columns [2391, 4638] at 7.0 nm/px; Z-pitch UNRESOLVED {50, 70}.

| stratum | all sites | measurable | tau_densa median [IQR] nm | lamina_rara median | flank_asym median nm | curvature median rad/um | split_paired_frac | trilaminar_vs_compact_frac |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| DualAI_minus_Human | 610 | 598 | 45.3 [45.7] | 0.524 | 52 | 7.25 | 0.0502 | 0.784 |
| Human_intersect_DualAI | 681 | 673 | 41.2 [37.2] | 0.479 | 56 | 5.42 | 0.0193 | 0.604 |
| Human_minus_DualAI | 1570 | 1515 | 37.9 [37.8] | 0.646 | 56 | 3.8 | 0.349 | 0.768 |
| Human_minus_DualAI_eroded_rim | 1563 | 1507 | 38.4 [36.4] | 0.648 | 58 | 3.8 | 0.351 | 0.796 |
| SingleAI_only_DINOv2 | 211 | 198 | 53.2 [43] | 0.535 | 48 | 5.42 | 0.0758 | 0.917 |
| SingleAI_only_EMDINO | 571 | 543 | 45.1 [32.6] | 0.588 | 52 | 5.42 | 0.0368 | 0.789 |
| human_eroded_rim_matched | 809 | 804 | 41.3 [42.3] | 0.502 | 55 | 3.8 | 0.0784 | 0.675 |
| human_raw_brush_matched | 811 | 804 | 40.6 [40.7] | 0.504 | 56 | 3.8 | 0.0796 | 0.678 |

SBF-SEM curvature spacing guard: not triggered.

## Visual gallery (seed 2026, stratified random, zero manual picking)

- TEM: DualAI_minus_Human: 12/12; Human_intersect_DualAI: 12/12; Human_minus_DualAI: 12/12
- SBF-SEM 0031: DualAI_minus_Human: 6/6; Human_intersect_DualAI: 6/6; Human_minus_DualAI: 6/6
- figures are git-ignored under `runs/1_11_rd/dec41g_discrepancy/figures/` (IHDR/IDAT/IEND only)

## Disclosures

- apparent_width_ceiling: DEC-39: apparent 2D width only, never physical thickness truth
- curvature_guard: curvature is set to NaN for a (frame, mask) whose mean site spacing exceeds 50 nm
- dec41f_gpu_parity: DEC-41f F1 GPU parity < 1e-4: FAIL (historical Round-1 status FAIL_NUMERIC_ONLY)
- ensemble_std_routing: the dispatch brief asked to pass the inter-backbone spread as ensemble_std to analyze_frame; the frozen engine_input_convention fixes ensemble_std = None, so the runner follows the freeze and reads the spread at each site pixel
- firewall: 0/8 reserved, 0/3 fold-locked and 0 Os80_IIb_05 files read
- h1_2b: H1-2b = UNRESOLVED (0/8 reserved frames read)
- sbfsem_z_pitch: SBF-SEM Z-pitch is an unresolved dual {50, 70} nm
- single_specimen: single specimen Os80_IIb, dev only; never held-out, never a generalization claim
