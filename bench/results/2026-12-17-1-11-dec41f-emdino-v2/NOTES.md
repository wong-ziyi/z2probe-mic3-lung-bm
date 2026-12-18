# DEC-41f EM-DINO v2: Stages F1, F2 and F3 with the DEC-41f.1 Round-2 remediation (Challenge 1.11)

Every number here is **dev only, single specimen Os80_IIb** (B-8). The SBF-SEM Z-pitch is an unresolved dual `{50, 70}` nm, every width is an apparent 2D width under the DEC-39 ceiling, and `H1-2b = UNRESOLVED (0/8 reserved)`. Stage F1 GPU parity gate: **FAIL** (historical Round-1 status `FAIL_NUMERIC_ONLY`). The frozen axial test is **INCONCLUSIVE (attainable_floor=0.1429; 0/27 features reach p < 0.05)**. Every negative or inconclusive falsifier (F1, F2, F3, F7, F8) is listed as measured.

## Review status

- Round 1 complete: blind dual-family review (gpt-6.3-astra, claude-fable-5-2) both REQUEST_CHANGES; DEC-41f.1 Round-2 remediation is additive; Round 2 review pending
- Attribution (R-4): Round-1 blind reviews: gpt-6.3-astra (Codex, read-only) and claude-fable-5-2 (read-only), both REQUEST_CHANGES. DEC-41f.1 remediation code, R2 receipts and this file: claude-opus-5-5 (Orca worker), CPU only, no external inference provider; uncommitted until coordinator audit. Round 2 review: pending.

## Round-1 receipts preserved byte-identical (DEC-41f.1)

| File | SHA-256 | Unchanged |
| --- | --- | --- |
| `atlas_frames_emdino.csv` | `5dc3aece067c230585b4e679f35d141ec4cdd5019644e44a8bb07926a9c53dcd` | True |
| `f1_custody_parity.json` | `b9c239d48d14aedef825baa37e792623e61836a3740736112fd65b257855d827` | True |
| `protocol_freeze.json` | `3ef97d3fa81737be6637660a64983cbaba27a9db0e0130493dd8e5a6a0a01e25` | True |
| `read_ledger.json` | `bcdc236c74a4f05fc036cfa15ec9b37c0d2d6a10fb798a256132224dadd29dd3` | True |
| `summary_f1_f2_atlas.json` | `465f19e37ee2d020dd4426249599546ba73f4b69682d5469d41a282c49555a1d` | True |
| `summary_f3_patterns.json` | `da876cb70b0ef17e8fd89e42e0500e9d5926138cd6ffb708288ac21c7bad8811` | True |

R2 recomputation reproduces every Round-1 value it shares: 0 mismatches over sections `B2_scale_resolution.acf`, `B2_scale_resolution.axial`, `B3_latent_modes`, `B4_discontinuity_triage`, `B5_ultrastructural_taxonomy`, `f1_f2_recap`. R2 only adds keys and replaces verdict strings (Round-1 strings kept under `r1_*_superseded`).

## DEC-41f.1 protocol deviations (disclosed, B-2)

| ID | Frozen text | Round 1 | Round 2 |
| --- | --- | --- | --- |
| DEV-1 | exact cyclic / order-preserving slice-level lag test over 7 ordered slices 0025..0031 (|dz| = 1, 2, 3+), plus matched-count control and slice-pair bootstrap CIs | verdicts and Holm correction were assigned from the unrestricted 5,040-ordering slice permutation (not order-preserving); the 14-ordering cyclic p was computed but not reported in NOTES.md, and the substitution was not disclosed | the frozen cyclic test is restored as the primary verdict (INCONCLUSIVE: attainable floor 2/14 = 0.143); the 5,040-ordering test is kept as exploratory (unrestricted substitute test) with a 3-tier verdict |
| DEV-2 | slice-pair bootstrap CIs (same axial_test clause) | a leave-one-slice-out jackknife replaced the slice-pair bootstrap; no axial bootstrap was run | jackknife CIs kept verbatim; a post hoc slice-cluster bootstrap (B = 1000) is added and labelled post hoc; neither is the frozen slice-pair bootstrap, so complete pre-registration compliance is not claimed |
| DEV-3 | falsifiers F1, F2, F3, F7, F8 named; only F7 (< 0.10) and the rank-locked note carry frozen thresholds | the F1 rule (min of KW and Spearman, Holm), F2 STABLE (>= 75% same sign and leave-one-out), F3 SAME_SIGN halves and the F8 ratio [0.67, 1.5] were defined in the F3 runner after the freeze | disclosed; criteria unchanged (no loosening) |
| DEV-4 | protocol frozen before any F1 / F2 / F3 computation | true for the F1-F3 runs, but not for the data: the DINOv2-base arm was already analysed (RD-M5c / DEC-41e) and Member #1 EM-DINO outputs existed (the freeze itself cites n_candidates = 230) | disclosed; the freeze bounds analysis choices, not prior exposure to the data |

## Provenance and exact commands (B-10)

- Pre-registration: `protocol_freeze.json` (commit `5562dd4`, SHA-256 `3ef97d3fa81737be...`). Stage F1 `2a974b4`, F2 `94259f7`, F3 Round 1 `0598fb1`; DEC-41f.1 Round 2 uncommitted at generation time.
- Upstream verification: 12 protocol upstream hashes + 6 frozen DEC-41f receipts and their sidecars match before and after the R2 run (`all_match = True / True`).
- Read ledger R2 (`read_ledger_r2.json`): 337 files opened (relative repo paths + SHA-256); reserved frames read = 0, fold-locked read = 0, Os80_IIb_05 read = False, refused requests = 0 (attested_and_guarded: computed from the ledger, refused before any byte, hard stop if nonzero).
- F2 cache custody: 168 / 168 consumed F2 cache files match `summary_f1_f2_atlas.json` before use (`ValueError` on mismatch, tamper-tested). 123 DINOv2-base E2 r2 comparator files: no tracked E2 r2 receipt holds their SHA-256, so they were first pinned in F3's own Round-1 read_ledger.json; R2 enforces that pin before use.
- Commands:
  - `~/.venvs/mic_toolcards/bin/python scripts/bm_1_11_emdino_f1_f2.py --stage f1 --ssd-runs-root <member1 4-fold run dir> --sam2-runs-root <member1 EM-DINO+SAM2 run dir> --unlabeled-runs-root <member1 unlabelled-inference run dir> --base-weights <backbone_emdino_v1.pt>   (Stage F1, GPU; not re-run in DEC-41f.1)`
  - `~/.venvs/mic_hackathon_3/bin/python scripts/bm_1_11_emdino_f1_f2.py --stage f2 --workers 48 --ssd-runs-root <member1 4-fold run dir> --sam2-runs-root <member1 EM-DINO+SAM2 run dir> --unlabeled-runs-root <member1 unlabelled-inference run dir>   (Stage F2, CPU; not re-run in DEC-41f.1)`
  - `~/.venvs/mic_hackathon_3/bin/python scripts/bm_1_11_emdino_f1_f2.py --stage card   (DEC-41f.1: MODEL_CARD_v2.md only, no inference)`
  - `~/.venvs/mic_hackathon_3/bin/python scripts/bm_1_11_biomedical_patterns.py --r2   (Stage F3 R2, CPU, 0.0 GPU-h, seed 2026; writes only the additive R2 receipts and NOTES.md)`
  - `~/.venvs/mic_hackathon_3/bin/python -m pytest -q tests/test_1_11_dec41f.py tests/test_workflow_links.py`
  - `~/.venvs/mic_toolcards/bin/python -m pytest -q tests/test_1_11_dec41f.py`

## Stage F1 parity addendum (`f1_parity_addendum_r2.json`)

Gate `max_abs_diff < 0.0001` on `Os80_IIb_17` / `F0_s42`: **FAIL** (receipt `f1_custody_parity.json` `b9c239d48d14aede...` unchanged = True).

| Mode | max abs diff | x gate | p99.9 | p99 | mean | Pearson r | p05 mask IoU | fold_cal mask IoU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bf16 | 0.207482 | 2075 | 0.039957 | 0.014695 | 0.003422 | 0.999976 | 0.997284 | 0.996560 |
| fp32 | 0.238729 | 2387 | 0.061558 | 0.022978 | 0.003580 | 0.999966 | 0.995406 | 0.994310 |

- Correlation bound corrected: `Pearson r >= 0.99997` -> `r >= 0.999966` (the Round-1 bound holds for bf16 (0.999976) but not for fp32 (0.999966)).
- Envelope: the local fp32-vs-bf16 envelope 0.235854 bounds the bf16 residual 0.207482 only, NOT the fp32 residual 0.238729.
- Threshold: fold_cal_mask_iou is tested at the pooled p = 0.8875; the F0 per-fold calibration rule is p = 0.9 (summary_f1_f2_atlas.json thresholds.tem_fold_cal_ens3.F0).
- Interpretation: Cross-device bf16 rounding is a plausible contributor (spatially uniform residual, Pearson r >= 0.999966), but architectural equivalence remains independently unverified: the decoder scale order (2, 2, 2, 1.75) and align_corners = True were tuned against the same reference frame Os80_IIb_17 that the gate uses, so the parity check does not exclude an architectural mismatch.
- Metering and chronology: GPU ledger `runs/1_11_rd/dec41f_gpu_ledger.json` holds 1 entry (1-frame GPU parity (Os80_IIb_17, F0_s42, bf16 + fp32), 2.54 s, 0.000706 GPU-h, 2026-12-17 15:21:13 JST); the ledger logs only the final verification run; the parity search is in no tracked code and its GPU time and timing are not recorded, so whether it ran before or after the freeze commit is UNVERIFIED; the loader and runner were first tracked in the F1 commit (after the freeze commit), and how much of their code was authored before the freeze is not established from tracked history. Commits (JST): protocol_freeze_commit_5562dd4 2026-12-17 15:04:07, f1_commit_2a974b4_first_tracked_loader_and_runner 2026-12-17 15:46:55, f2_commit_94259f7 2026-12-17 16:05:42, f3_commit_0598fb1 2026-12-17 16:31:16.
- Loader execution scope (R-2): all F1 scores and all F2 / F3 numbers come from Member #1's saved logits, probabilities and masks, NOT from running emdino_mit_loader.py. The loader was run on 1 frame (`Os80_IIb_17`) with 1 / 15 adapters (`F0_s42`); 0/3 SBF-SEM adapters and 11/12 TEM adapters have never been run through emdino_mit_loader.py; SBF-SEM 7.0 nm/px -> target_pitch_nm = 5.51 recipe in MODEL_CARD_v2.md: untested in this loader.
- `MODEL_CARD_v2.md` (git-ignored) regenerated by `scripts/bm_1_11_emdino_f1_f2.py --stage card`: SHA-256 `eac6647b545cc80f...` -> `40fb0af4d5c1c3ab...`; `SHA256SUMS.txt` unchanged = True.
- Attested, not measured: `loader.imports_or_code_from_PFM_Segmentation_main = 0` (attested: a literal written by the F1 runner, not a measurement; the Round-1 Claude reviewer spot-checked 2 reference files only); adapter custody: receipt-verified key names / counts / shapes (f1_custody_parity.json); the .pt binaries were not independently deserialised in DEC-41f.1; pool frames never a training input: attested: rests on Member #1's firewall_audit.json (hashed read-only in Stage F1/F2, not re-derived).

## Stage F1 and F2 recap

- F1: 15 / 15 adapters staged clean (receipt-verified), base-weight bytes redistributed = 0; GPU parity gate FAIL (Round-1 label `FAIL_NUMERIC_ONLY`).
- F2: 41-image atlas (34 TEM + 7 SBF-SEM); SBF-SEM locked primary `q_full@0.015`, secondary `q_full@0.010`. High-mag TEM EM-DINO vs DINOv2-base: 27495 matched sites, site-class agreement 0.946, ultrastructure-class agreement 0.745; M_dual vs M_grazing: SAME GRAZING / SHARP REGIME (no M_dual gain); alignment BOTH_ON_0031_REFERENCE_GRID.
- EM-DINO + SAM 2.1 q015: inter-slice clF1@50 0.933, IoU 0.545, persistence >= 3 slices 0.891, apparent 3D-normal width 55.2 / 56.2 nm at 50 / 70 nm pitch (apparent, diagnostic).
- qa_ensemble_std means a 3-seed within-fold SD on the 8 dev CV frames and a 12-checkpoint cross-fold SD on the 26 pool frames (two different estimators under one name); EM-DINO + SAM 2.1 has no ensemble SD
- low-magnification backbone comparison uses different decision routes: EM-DINO e3_postproc component hysteresis on the 12-checkpoint probability vs DINOv2-base C2 12-checkpoint mean-logit threshold (summary_f1_f2_atlas.json dual_backbone_concordance.tem_low_mag_6)
- F8 compares two segmentation backbones on the same images with the same morphometry code (high-mag TEM: the matched-site and site-class agreement above), so it is segmentation-backbone robustness, not independent replication
- operational criteria for F1, F2, F3 and F8 were defined in the F3 runner after the freeze (DEV-3); the freeze precedes the F1-F3 runs but not the data (DEV-4)

## Audit #19 remediation matrix (R2 statuses)

| Blocker | Audit #19 critique | Fix | JSON key paths | Status | R2 detail |
| --- | --- | --- | --- | --- | --- |
| B1 | RD-M5c numbers rest on a git-ignored runner and receipts; the tracked test skips when the JSON is absent and checks literals; pre-registration and zero sealed reads are not provable from tracked history | tracked zero-Torch runner, summary + read ledger with SHA-256 sidecars, pre/post verification of the 12 protocol upstream hashes and the 4 frozen DEC-41f receipts, non-skipping field-level tests with tamper rejection | `upstream_verification_pre`, `upstream_verification_post`, `read_ledger_r2_sha256`, `n_reserved_frames_read`, `n_fold_locked_read`, `os80_iib_05_read`, `f2_cache_verification`, `r1_receipts_preserved` | ADDRESSED_R2 | receipt tests rehash the 11 tracked protocol upstream rows and pin the git-ignored GPU budget ledger to the receipt-recorded digest (11 + 1 = 12, no silent skip); test_dec41f_clean_export_receipt_suite runs the receipt tests inside a git-archive clean export; every consumed F2 cache file is checked against summary_f1_f2_atlas.json before use (tamper-tested); NOTES.md is byte-bound to the R2 JSON (NOTES.sha256). Inputs remain git-ignored caches, so a clean clone verifies receipts and fields, not a full rerun |
| B2 | length-scale "law" contradicted by its own table; 4.19 nm/px tier omitted; xi_1/e used selectively; 21-pair permutation pseudo-replicated; tau_densa r_adj ~ r_far overstated; short scales near the estimator floor | xi_50 and xi_1/e on every row for all four TEM tiers and every SBF-SEM arm (censored rows kept with null + status, floor flags); F1 Kruskal-Wallis / Spearman per backbone; exact 5,040-ordering slice test with cyclic shifts, jackknife CIs and matched-count control; F8 on four arms | `B2_scale_resolution.acf.rows`, `B2_scale_resolution.acf.F1_pixel_tier_invariance`, `B2_scale_resolution.acf.F8_cross_backbone_acf`, `B2_scale_resolution.axial.arms`, `B2_scale_resolution.axial.frozen_cyclic_verdict`, `B2_scale_resolution.axial.inference_hierarchy`, `protocol_deviations`, `falsifier_summary` | ADDRESSED_R2_WITH_DISCLOSED_DEVIATIONS | the frozen cyclic test is the primary axial verdict and is INCONCLUSIVE (floor 2/14); the 5,040-ordering test is exploratory; the frozen slice-pair bootstrap was not run (jackknife kept, post hoc slice-cluster bootstrap added); the DINOv2-base F1 curvature falsification is listed in the falsifier summary |
| B3 | rank-locked cross-modality gate missed; SBF-SEM PC1 fails F7; modes partly built from coupled contour features; no congruence null; overlapping windows and missing sites unquantified | 1 um windows at 50% and 0% overlap, strict F7 < 0.10 on TEM and SBF-SEM with grouped CV, profile-only ablation, B = 500 feature-label and within-column nulls, missing-site bias | `B3_latent_modes.F7_gate`, `B3_latent_modes.comparisons`, `B3_latent_modes.datasets`, `falsifier_summary` | ADDRESSED_R2 | strict F7 fails on all 6 datasets (3 gated EM-DINO + 3 comparator arms), reported as measured; F8 relabelled segmentation-backbone robustness for both full_7d and profile_only_4d |
| B4 | uncertainty enrichment near-tautological; circular shifts ignore endpoint status; n = 9 bounded signal selection-prone | QC uncertainty triage framing, circular-shift and endpoint-matched nulls with endpoint bias, z+-1 selection and contour-coupling diagnostics, metadata-free zoomed crops | `B4_discontinuity_triage.bulk_qc_uncertainty_triage`, `B4_discontinuity_triage.exploratory_3d_bounded_candidate_openings`, `B4_discontinuity_triage.crops` | ADDRESSED_R2 | exploratory candidates only; crop custody is receipt-verified (PNG bytes recomputed and compared when the git-ignored figures are present) |
| B5 | within-frame null over-interpreted as a between-frame reversal; denominator 25 fits neither 28 frames nor 24 clusters; pooled and within-frame estimands differ | explicit denominator reconciliation (26/8/34, 28/6, 35/41, 24 clusters, site counts per backbone), pooled + LMM + frame permutation and within-frame tests with MDE / power; null framed as did not replicate within-frame | `B5_ultrastructural_taxonomy.denominator_reconciliation`, `B5_ultrastructural_taxonomy.associations`, `B5_ultrastructural_taxonomy.F8_cross_backbone_within_frame`, `B5_ultrastructural_taxonomy.post_hoc_power_label` | ADDRESSED_R2 | post_hoc_power_at_observed_mean kept for Round-1 field parity but labelled descriptive (a function of the p-value; the MDE is the power statement) |

## Falsifier summary (R2)

| Falsifier | Scope | Result |
| --- | --- | --- |
| F1 | B2 TEM xi_50 vs pixel tier (EM-DINO) | NOT_FALSIFIED (low power; descriptive spread reported per feature) |
| F1 | B2 TEM xi_50 vs pixel tier (DINOv2-base) | FALSIFIED for curvature_rad_per_um (KW p 0.003, Holm p 0.024); 6 / 7 features NOT_FALSIFIED |
| F2 | B5 within-frame endpoints (all scopes) | 14 / 40 endpoint x scope combinations STABLE |
| F2 | B3 TEM EM-DINO PC1 overlap-cluster bootstrap | p05 |Tucker| = 0.201 |
| F3 | B5 within-frame effects across frame-MAD halves | 29 / 40 SAME_SIGN |
| F7 | B3 strict CV R2 < 0.10, gated (3 EM-DINO datasets) | FAIL (sbf_emdino_nnpu_q015, sbf_emdino_sam2_q015, tem_emdino) |
| F7 | B3 strict CV R2 < 0.10, gated + comparator arms (sbf_dinov2_vfm_nnpu_l8_q015, sbf_emdino_nnpu_q010, tem_dinov2) | 6 / 6 datasets fail (max CV R2 sbf_dinov2_vfm_nnpu_l8_q015 0.843, sbf_emdino_nnpu_q010 0.800, sbf_emdino_nnpu_q015 0.825, sbf_emdino_sam2_q015 0.854, tem_dinov2 0.192, tem_emdino 0.277); sbf_emdino_sam2_q015 scored without qa_ensemble_std |
| F8 | B2 xi_50 EM-DINO vs DINOv2-base (segmentation-backbone robustness, not independent replication) | 5 / 7 features agree (criterion status label REPLICATED) |
| F8 | B3 F8_SBF_emdino_nnpu_q015_vs_SBF_dinov2 full_7d (segmentation-backbone robustness, not independent replication) | rank-locked MISS; 2D subspace not above both nulls |
| F8 | B3 F8_SBF_emdino_nnpu_q015_vs_SBF_dinov2 profile_only_4d (segmentation-backbone robustness, not independent replication) | rank-locked PASS; 2D subspace not above both nulls |
| F8 | B3 F8_TEM_emdino_vs_TEM_dinov2 full_7d (segmentation-backbone robustness, not independent replication) | rank-locked MISS; 2D subspace above both nulls |
| F8 | B3 F8_TEM_emdino_vs_TEM_dinov2 profile_only_4d (segmentation-backbone robustness, not independent replication) | rank-locked PASS; 2D subspace not above both nulls |
| F8 | B5 sbfsem within-frame sign agreement (segmentation-backbone robustness, not independent replication) | 6 / 8 endpoints same sign |
| F8 | B5 tem within-frame sign agreement (segmentation-backbone robustness, not independent replication) | 4 / 8 endpoints same sign |

## B2: along-contour length scales (every row, both xi)

Per-frame rank-normal values, symmetric pooled autocorrelation over same-run site pairs, 10 nm bins to 600 nm. `null` = censored (r never fell below the threshold within 600 nm); `floor` = xi_50 <= 2 x site step.

| Modality | Arm | Tier (nm/px) | n | Feature | xi_50 (nm) | xi_1/e (nm) | xi_50 status | xi_1/e status | Floor |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sbfsem | dinov2_vfm_nnpu_l8_q015 | 7.00 | 7 | curvature_rad_per_um | 4.0 | 5.1 | measured | measured | yes |
| sbfsem | dinov2_vfm_nnpu_l8_q015 | 7.00 | 7 | flank_asymmetry_nm | 7.4 | 14.4 | measured | measured | yes |
| sbfsem | dinov2_vfm_nnpu_l8_q015 | 7.00 | 7 | is_paired_interstitial | 103.1 | 198.3 | measured | measured | no |
| sbfsem | dinov2_vfm_nnpu_l8_q015 | 7.00 | 7 | lamina_rara_contrast | 23.2 | 36.3 | measured | measured | yes |
| sbfsem | dinov2_vfm_nnpu_l8_q015 | 7.00 | 7 | normalized_contrast | 39.4 | 64.0 | measured | measured | no |
| sbfsem | dinov2_vfm_nnpu_l8_q015 | 7.00 | 7 | qa_ensemble_std | 260.2 | 463.9 | measured | measured | no |
| sbfsem | dinov2_vfm_nnpu_l8_q015 | 7.00 | 7 | tau_densa_nm | 19.7 | 30.4 | measured | measured | yes |
| sbfsem | emdino_nnpu_q010 | 7.00 | 7 | curvature_rad_per_um | 11.2 | 14.2 | measured | measured | yes |
| sbfsem | emdino_nnpu_q010 | 7.00 | 7 | flank_asymmetry_nm | 11.8 | 14.9 | measured | measured | yes |
| sbfsem | emdino_nnpu_q010 | 7.00 | 7 | is_paired_interstitial | 119.3 | 234.5 | measured | measured | no |
| sbfsem | emdino_nnpu_q010 | 7.00 | 7 | lamina_rara_contrast | 23.0 | 37.7 | measured | measured | yes |
| sbfsem | emdino_nnpu_q010 | 7.00 | 7 | normalized_contrast | 35.3 | 51.1 | measured | measured | no |
| sbfsem | emdino_nnpu_q010 | 7.00 | 7 | qa_ensemble_std | 504.8 | null | measured | censored_flat_not_below_threshold_within_600nm | no |
| sbfsem | emdino_nnpu_q010 | 7.00 | 7 | tau_densa_nm | 18.2 | 28.1 | measured | measured | yes |
| sbfsem | emdino_nnpu_q015 | 7.00 | 7 | curvature_rad_per_um | 11.3 | 14.3 | measured | measured | yes |
| sbfsem | emdino_nnpu_q015 | 7.00 | 7 | flank_asymmetry_nm | 11.9 | 15.1 | measured | measured | yes |
| sbfsem | emdino_nnpu_q015 | 7.00 | 7 | is_paired_interstitial | 160.3 | 254.9 | measured | measured | no |
| sbfsem | emdino_nnpu_q015 | 7.00 | 7 | lamina_rara_contrast | 23.4 | 37.1 | measured | measured | yes |
| sbfsem | emdino_nnpu_q015 | 7.00 | 7 | normalized_contrast | 35.5 | 52.5 | measured | measured | no |
| sbfsem | emdino_nnpu_q015 | 7.00 | 7 | qa_ensemble_std | 574.7 | null | measured | censored_flat_not_below_threshold_within_600nm | no |
| sbfsem | emdino_nnpu_q015 | 7.00 | 7 | tau_densa_nm | 18.5 | 28.8 | measured | measured | yes |
| sbfsem | emdino_sam2_q015 | 7.00 | 7 | curvature_rad_per_um | 5.2 | 6.6 | measured | measured | yes |
| sbfsem | emdino_sam2_q015 | 7.00 | 7 | flank_asymmetry_nm | 10.8 | 14.8 | measured | measured | yes |
| sbfsem | emdino_sam2_q015 | 7.00 | 7 | is_paired_interstitial | 63.3 | 134.0 | measured | measured | no |
| sbfsem | emdino_sam2_q015 | 7.00 | 7 | lamina_rara_contrast | 24.8 | 39.0 | measured | measured | yes |
| sbfsem | emdino_sam2_q015 | 7.00 | 7 | normalized_contrast | 38.1 | 55.9 | measured | measured | no |
| sbfsem | emdino_sam2_q015 | 7.00 | 7 | qa_ensemble_std | null | null | not_available_single_model_no_ensemble_sd | not_available_single_model_no_ensemble_sd | no |
| sbfsem | emdino_sam2_q015 | 7.00 | 7 | tau_densa_nm | 19.3 | 31.1 | measured | measured | yes |
| tem | dinov2 | 2.55 | 1 | curvature_rad_per_um | 9.1 | 11.8 | measured | measured | yes |
| tem | dinov2 | 2.55 | 1 | flank_asymmetry_nm | 18.7 | 31.5 | measured | measured | yes |
| tem | dinov2 | 2.55 | 1 | is_paired_interstitial | 212.4 | 303.5 | measured | measured | no |
| tem | dinov2 | 2.55 | 1 | lamina_rara_contrast | 39.2 | 63.4 | measured | measured | no |
| tem | dinov2 | 2.55 | 1 | normalized_contrast | 65.7 | 103.0 | measured | measured | no |
| tem | dinov2 | 2.55 | 1 | qa_ensemble_std | 304.3 | null | measured | censored_flat_not_below_threshold_within_600nm | no |
| tem | dinov2 | 2.55 | 1 | tau_densa_nm | 32.1 | 52.9 | measured | measured | no |
| tem | dinov2 | 3.38 | 10 | curvature_rad_per_um | 7.1 | 9.0 | measured | measured | yes |
| tem | dinov2 | 3.38 | 10 | flank_asymmetry_nm | 18.7 | 29.1 | measured | measured | yes |
| tem | dinov2 | 3.38 | 10 | is_paired_interstitial | 289.6 | 421.4 | measured | measured | no |
| tem | dinov2 | 3.38 | 10 | lamina_rara_contrast | 31.7 | 48.4 | measured | measured | no |
| tem | dinov2 | 3.38 | 10 | normalized_contrast | 83.6 | 149.7 | measured | measured | no |
| tem | dinov2 | 3.38 | 10 | qa_ensemble_std | 283.9 | 446.0 | measured | measured | no |
| tem | dinov2 | 3.38 | 10 | tau_densa_nm | 26.8 | 40.9 | measured | measured | no |
| tem | dinov2 | 4.19 | 5 | curvature_rad_per_um | 6.9 | 8.7 | measured | measured | yes |
| tem | dinov2 | 4.19 | 5 | flank_asymmetry_nm | 24.2 | 35.9 | measured | measured | yes |
| tem | dinov2 | 4.19 | 5 | is_paired_interstitial | 274.5 | 445.1 | measured | measured | no |
| tem | dinov2 | 4.19 | 5 | lamina_rara_contrast | 41.7 | 62.8 | measured | measured | no |
| tem | dinov2 | 4.19 | 5 | normalized_contrast | 108.8 | 274.9 | measured | measured | no |
| tem | dinov2 | 4.19 | 5 | qa_ensemble_std | 405.1 | null | measured | censored_flat_not_below_threshold_within_600nm | no |
| tem | dinov2 | 4.19 | 5 | tau_densa_nm | 32.5 | 56.0 | measured | measured | no |
| tem | dinov2 | 5.51 | 12 | curvature_rad_per_um | 8.2 | 10.4 | measured | measured | yes |
| tem | dinov2 | 5.51 | 12 | flank_asymmetry_nm | 20.8 | 31.7 | measured | measured | yes |
| tem | dinov2 | 5.51 | 12 | is_paired_interstitial | 440.4 | null | measured | censored_flat_not_below_threshold_within_600nm | no |
| tem | dinov2 | 5.51 | 12 | lamina_rara_contrast | 33.3 | 50.2 | measured | measured | no |
| tem | dinov2 | 5.51 | 12 | normalized_contrast | 78.1 | 163.3 | measured | measured | no |
| tem | dinov2 | 5.51 | 12 | qa_ensemble_std | 257.2 | 480.9 | measured | measured | no |
| tem | dinov2 | 5.51 | 12 | tau_densa_nm | 28.6 | 44.4 | measured | measured | no |
| tem | dinov2 | all_high_mag_28 | 28 | curvature_rad_per_um | 7.1 | 9.0 | measured | measured | yes |
| tem | dinov2 | all_high_mag_28 | 28 | flank_asymmetry_nm | 20.3 | 31.4 | measured | measured | yes |
| tem | dinov2 | all_high_mag_28 | 28 | is_paired_interstitial | 300.2 | 497.0 | measured | measured | no |
| tem | dinov2 | all_high_mag_28 | 28 | lamina_rara_contrast | 34.1 | 52.5 | measured | measured | no |
| tem | dinov2 | all_high_mag_28 | 28 | normalized_contrast | 83.4 | 169.0 | measured | measured | no |
| tem | dinov2 | all_high_mag_28 | 28 | qa_ensemble_std | 295.6 | 535.8 | measured | measured | no |
| tem | dinov2 | all_high_mag_28 | 28 | tau_densa_nm | 28.6 | 44.5 | measured | measured | no |
| tem | emdino | 2.55 | 1 | curvature_rad_per_um | 8.4 | 10.7 | measured | measured | yes |
| tem | emdino | 2.55 | 1 | flank_asymmetry_nm | 19.4 | 33.7 | measured | measured | yes |
| tem | emdino | 2.55 | 1 | is_paired_interstitial | 130.9 | 194.9 | measured | measured | no |
| tem | emdino | 2.55 | 1 | lamina_rara_contrast | 46.8 | 79.3 | measured | measured | no |
| tem | emdino | 2.55 | 1 | normalized_contrast | 79.4 | 137.6 | measured | measured | no |
| tem | emdino | 2.55 | 1 | qa_ensemble_std | 227.9 | 305.3 | measured | measured | no |
| tem | emdino | 2.55 | 1 | tau_densa_nm | 35.7 | 51.6 | measured | measured | no |
| tem | emdino | 3.38 | 10 | curvature_rad_per_um | 8.1 | 10.2 | measured | measured | yes |
| tem | emdino | 3.38 | 10 | flank_asymmetry_nm | 18.3 | 27.1 | measured | measured | yes |
| tem | emdino | 3.38 | 10 | is_paired_interstitial | 512.8 | null | measured | censored_flat_not_below_threshold_within_600nm | no |
| tem | emdino | 3.38 | 10 | lamina_rara_contrast | 34.2 | 53.2 | measured | measured | no |
| tem | emdino | 3.38 | 10 | normalized_contrast | 79.6 | 154.1 | measured | measured | no |
| tem | emdino | 3.38 | 10 | qa_ensemble_std | 352.3 | 541.5 | measured | measured | no |
| tem | emdino | 3.38 | 10 | tau_densa_nm | 27.4 | 42.4 | measured | measured | no |
| tem | emdino | 4.19 | 5 | curvature_rad_per_um | 6.5 | 8.2 | measured | measured | yes |
| tem | emdino | 4.19 | 5 | flank_asymmetry_nm | 21.3 | 32.8 | measured | measured | yes |
| tem | emdino | 4.19 | 5 | is_paired_interstitial | 373.6 | 522.0 | measured | measured | no |
| tem | emdino | 4.19 | 5 | lamina_rara_contrast | 39.8 | 65.8 | measured | measured | no |
| tem | emdino | 4.19 | 5 | normalized_contrast | 117.6 | 320.9 | measured | measured | no |
| tem | emdino | 4.19 | 5 | qa_ensemble_std | null | null | censored_flat_not_below_threshold_within_600nm | censored_flat_not_below_threshold_within_600nm | no |
| tem | emdino | 4.19 | 5 | tau_densa_nm | 32.7 | 51.1 | measured | measured | yes |
| tem | emdino | 5.51 | 12 | curvature_rad_per_um | 8.9 | 11.3 | measured | measured | yes |
| tem | emdino | 5.51 | 12 | flank_asymmetry_nm | 21.6 | 33.0 | measured | measured | yes |
| tem | emdino | 5.51 | 12 | is_paired_interstitial | 522.3 | null | measured | censored_flat_not_below_threshold_within_600nm | no |
| tem | emdino | 5.51 | 12 | lamina_rara_contrast | 35.2 | 51.9 | measured | measured | yes |
| tem | emdino | 5.51 | 12 | normalized_contrast | 77.6 | 163.7 | measured | measured | no |
| tem | emdino | 5.51 | 12 | qa_ensemble_std | 531.5 | null | measured | censored_flat_not_below_threshold_within_600nm | no |
| tem | emdino | 5.51 | 12 | tau_densa_nm | 30.1 | 46.5 | measured | measured | yes |
| tem | emdino | all_high_mag_28 | 28 | curvature_rad_per_um | 6.7 | 8.5 | measured | measured | yes |
| tem | emdino | all_high_mag_28 | 28 | flank_asymmetry_nm | 20.0 | 30.4 | measured | measured | yes |
| tem | emdino | all_high_mag_28 | 28 | is_paired_interstitial | 455.3 | null | measured | censored_flat_not_below_threshold_within_600nm | no |
| tem | emdino | all_high_mag_28 | 28 | lamina_rara_contrast | 36.1 | 55.8 | measured | measured | no |
| tem | emdino | all_high_mag_28 | 28 | normalized_contrast | 82.3 | 189.1 | measured | measured | no |
| tem | emdino | all_high_mag_28 | 28 | qa_ensemble_std | 439.8 | null | measured | censored_flat_not_below_threshold_within_600nm | no |
| tem | emdino | all_high_mag_28 | 28 | tau_densa_nm | 29.7 | 45.7 | measured | measured | no |

**F1 pixel-tier invariance** (per-frame xi_50; Kruskal-Wallis over tiers and Spearman vs pixel size, Holm over features; rule defined in the F3 runner after the freeze, DEV-3):

| Backbone | Feature | KW p | Spearman rho | Spearman p | Holm p | Tier spread (3.38/4.19/5.51) | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dinov2 | curvature_rad_per_um | 0.003 | 0.500 | 0.007 | 0.024 | 1.20 | FALSIFIED |
| dinov2 | flank_asymmetry_nm | 0.259 | 0.254 | 0.193 | 0.964 | 1.30 | NOT_FALSIFIED |
| dinov2 | is_paired_interstitial | 0.910 | 0.018 | 0.927 | 1.000 | 1.60 | NOT_FALSIFIED |
| dinov2 | lamina_rara_contrast | 0.072 | 0.094 | 0.636 | 0.432 | 1.31 | NOT_FALSIFIED |
| dinov2 | normalized_contrast | 0.690 | 0.010 | 0.959 | 1.000 | 1.39 | NOT_FALSIFIED |
| dinov2 | qa_ensemble_std | 0.905 | -0.102 | 0.605 | 1.000 | 1.57 | NOT_FALSIFIED |
| dinov2 | tau_densa_nm | 0.469 | 0.159 | 0.418 | 1.000 | 1.21 | NOT_FALSIFIED |
| emdino | curvature_rad_per_um | 0.131 | 0.382 | 0.045 | 0.270 | 1.37 | NOT_FALSIFIED |
| emdino | flank_asymmetry_nm | 0.044 | 0.481 | 0.010 | 0.067 | 1.18 | NOT_FALSIFIED |
| emdino | is_paired_interstitial | 0.817 | 0.060 | 0.761 | 0.792 | 1.40 | NOT_FALSIFIED |
| emdino | lamina_rara_contrast | 0.323 | -0.070 | 0.722 | 0.792 | 1.16 | NOT_FALSIFIED |
| emdino | normalized_contrast | 0.132 | -0.009 | 0.963 | 0.659 | 1.51 | NOT_FALSIFIED |
| emdino | qa_ensemble_std | 0.198 | 0.213 | 0.277 | 0.792 | 1.51 | NOT_FALSIFIED |
| emdino | tau_densa_nm | 0.217 | 0.155 | 0.432 | 0.792 | 1.19 | NOT_FALSIFIED |

F8 (xi; segmentation-backbone robustness, not independent replication): 5 / 7 features agree (criterion: pooled high-mag xi_50 ratio EM-DINO / DINOv2-base within [0.67, 1.5] and the same F1 status (defined in F3, descriptive; not part of protocol_freeze)).

### SBF-SEM axial cross-slice persistence (n = 7 slices of 1 specimen stack)

n = 7 slices of 1 specimen stack (Os80_IIb); the 21 slice pairs share slices and are never treated as independent; the frozen cyclic test (14 orderings) is primary and INCONCLUSIVE; the 5,040-ordering Mantel-type test is exploratory (DEC-41f.1). Z-pitch {50, 70} nm UNRESOLVED: |dz| = 1 is 50 or 70 nm, |dz| = 6 is 300 or 420 nm.

**Frozen cyclic test (primary): INCONCLUSIVE (attainable_floor=0.1429; 0/27 features reach p < 0.05).** Inference hierarchy: exploratory: exact unrestricted 5,040-ordering slice permutation (Mantel-type) with Holm within arm: DEC-41f.1 deviation from the frozen test, reported as exploratory only. intervals: leave-one-slice-out jackknife 95% CI (Round 1, kept verbatim) + post hoc slice-cluster bootstrap 95% CI (B = 1000); the frozen slice-pair bootstrap CIs were not implemented in Round 1. primary_frozen: exact cyclic / reversed slice-ordering test (14 orderings of the 7 ordered slices 0025..0031); one-sided T_adj_minus_far; lowest attainable p = 2/14 = 0.142857 because the identity and its reversal give the same T, so no feature can reach p < 0.05. verdict_rule: exploratory_unrestricted_excess_ci_excludes_zero (frozen cyclic: INCONCLUSIVE, p_cyc >= 0.143) if Holm p < 0.05 and jackknife CI lower bound > 0; suggestive_unrestricted_ci_includes_zero (frozen cyclic: INCONCLUSIVE, p_cyc >= 0.143) if Holm p < 0.05 and the CI includes 0; otherwise not_detected (frozen cyclic: INCONCLUSIVE).

| Arm | Feature | r_adj | r_far | T | p_cyclic (14; floor 0.143) | exploratory p (5,040) | Holm p (exploratory) | matched-count T / p | jackknife 95% CI | post hoc slice-cluster bootstrap 95% CI | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dinov2_vfm_nnpu_l8_q015 | curvature_rad_per_um | 0.039 | 0.026 | 0.013 | 0.143 (floor 0.143) | 0.183 | 0.733 | 0.017 / 0.096 | [-0.016, 0.042] | [-0.016, 0.051] | not_detected (frozen cyclic: INCONCLUSIVE) |
| dinov2_vfm_nnpu_l8_q015 | flank_asymmetry_nm | 0.003 | -0.006 | 0.008 | 0.143 (floor 0.143) | 0.294 | 0.881 | 0.011 / 0.273 | [-0.041, 0.058] | [-0.048, 0.044] | not_detected (frozen cyclic: INCONCLUSIVE) |
| dinov2_vfm_nnpu_l8_q015 | is_paired_interstitial | 0.283 | 0.115 | 0.168 | 0.143 (floor 0.143) | 0.000397 | 0.003 | 0.161 / 0.000397 | [0.105, 0.232] | [0.069, 0.266] | exploratory_unrestricted_excess_ci_excludes_zero (frozen cyclic: INCONCLUSIVE, p_cyc >= 0.143) |
| dinov2_vfm_nnpu_l8_q015 | lamina_rara_contrast | 0.126 | 0.076 | 0.050 | 0.143 (floor 0.143) | 0.002 | 0.010 | 0.052 / 0.001 | [0.004, 0.096] | [0.007, 0.095] | exploratory_unrestricted_excess_ci_excludes_zero (frozen cyclic: INCONCLUSIVE, p_cyc >= 0.143) |
| dinov2_vfm_nnpu_l8_q015 | normalized_contrast | 0.191 | 0.193 | -0.002 | 1.000 (floor 0.143) | 0.551 | 1.000 | -0.005 / 0.613 | [-0.052, 0.048] | [-0.050, 0.072] | not_detected (frozen cyclic: INCONCLUSIVE) |
| dinov2_vfm_nnpu_l8_q015 | qa_ensemble_std | 0.373 | 0.265 | 0.108 | 0.143 (floor 0.143) | 0.002 | 0.012 | 0.104 / 0.003 | [0.073, 0.144] | [0.039, 0.176] | exploratory_unrestricted_excess_ci_excludes_zero (frozen cyclic: INCONCLUSIVE, p_cyc >= 0.143) |
| dinov2_vfm_nnpu_l8_q015 | tau_densa_nm | 0.085 | 0.100 | -0.015 | 1.000 (floor 0.143) | 0.800 | 1.000 | -0.015 / 0.802 | [-0.049, 0.018] | [-0.054, 0.029] | not_detected (frozen cyclic: INCONCLUSIVE) |
| emdino_nnpu_q010 | curvature_rad_per_um | 0.060 | 0.049 | 0.012 | 0.571 (floor 0.143) | 0.192 | 0.767 | 0.013 / 0.172 | [-0.029, 0.053] | [-0.028, 0.052] | not_detected (frozen cyclic: INCONCLUSIVE) |
| emdino_nnpu_q010 | flank_asymmetry_nm | 0.006 | 0.000285 | 0.006 | 1.000 (floor 0.143) | 0.366 | 1.000 | 0.008 / 0.340 | [-0.028, 0.040] | [-0.036, 0.037] | not_detected (frozen cyclic: INCONCLUSIVE) |
| emdino_nnpu_q010 | is_paired_interstitial | 0.324 | 0.115 | 0.209 | 0.286 (floor 0.143) | 0.001 | 0.008 | 0.201 / 0.001 | [0.013, 0.406] | [-0.007, 0.417] | exploratory_unrestricted_excess_ci_excludes_zero (frozen cyclic: INCONCLUSIVE, p_cyc >= 0.143) |
| emdino_nnpu_q010 | lamina_rara_contrast | 0.124 | 0.076 | 0.048 | 0.143 (floor 0.143) | 0.010 | 0.057 | 0.049 / 0.010 | [-0.029, 0.125] | [-0.024, 0.100] | not_detected (frozen cyclic: INCONCLUSIVE) |
| emdino_nnpu_q010 | normalized_contrast | 0.178 | 0.172 | 0.006 | 1.000 (floor 0.143) | 0.362 | 1.000 | 0.003 / 0.407 | [-0.051, 0.063] | [-0.051, 0.054] | not_detected (frozen cyclic: INCONCLUSIVE) |
| emdino_nnpu_q010 | qa_ensemble_std | 0.515 | 0.468 | 0.046 | 0.143 (floor 0.143) | 0.067 | 0.333 | 0.048 / 0.048 | [-0.057, 0.150] | [-0.042, 0.141] | not_detected (frozen cyclic: INCONCLUSIVE) |
| emdino_nnpu_q010 | tau_densa_nm | 0.096 | 0.100 | -0.004 | 1.000 (floor 0.143) | 0.582 | 1.000 | -0.002 / 0.551 | [-0.055, 0.047] | [-0.045, 0.039] | not_detected (frozen cyclic: INCONCLUSIVE) |
| emdino_nnpu_q015 | curvature_rad_per_um | 0.053 | 0.061 | -0.008 | 0.714 (floor 0.143) | 0.691 | 1.000 | -0.012 / 0.783 | [-0.058, 0.042] | [-0.047, 0.042] | not_detected (frozen cyclic: INCONCLUSIVE) |
| emdino_nnpu_q015 | flank_asymmetry_nm | 0.013 | 0.018 | -0.005 | 1.000 (floor 0.143) | 0.654 | 1.000 | -0.010 / 0.783 | [-0.040, 0.030] | [-0.031, 0.029] | not_detected (frozen cyclic: INCONCLUSIVE) |
| emdino_nnpu_q015 | is_paired_interstitial | 0.428 | 0.230 | 0.198 | 0.286 (floor 0.143) | 0.001 | 0.008 | 0.191 / 0.001 | [0.011, 0.385] | [0.015, 0.326] | exploratory_unrestricted_excess_ci_excludes_zero (frozen cyclic: INCONCLUSIVE, p_cyc >= 0.143) |
| emdino_nnpu_q015 | lamina_rara_contrast | 0.132 | 0.071 | 0.061 | 0.143 (floor 0.143) | 0.002 | 0.010 | 0.058 / 0.002 | [-0.000486, 0.123] | [0.013, 0.112] | suggestive_unrestricted_ci_includes_zero (frozen cyclic: INCONCLUSIVE, p_cyc >= 0.143) |
| emdino_nnpu_q015 | normalized_contrast | 0.184 | 0.178 | 0.006 | 1.000 (floor 0.143) | 0.329 | 1.000 | 0.004 / 0.386 | [-0.048, 0.061] | [-0.072, 0.045] | not_detected (frozen cyclic: INCONCLUSIVE) |
| emdino_nnpu_q015 | qa_ensemble_std | 0.556 | 0.528 | 0.028 | 0.286 (floor 0.143) | 0.101 | 0.504 | 0.029 / 0.089 | [-0.061, 0.116] | [-0.049, 0.109] | not_detected (frozen cyclic: INCONCLUSIVE) |
| emdino_nnpu_q015 | tau_densa_nm | 0.087 | 0.098 | -0.011 | 1.000 (floor 0.143) | 0.762 | 1.000 | -0.011 / 0.756 | [-0.069, 0.046] | [-0.058, 0.036] | not_detected (frozen cyclic: INCONCLUSIVE) |
| emdino_sam2_q015 | curvature_rad_per_um | 0.118 | 0.059 | 0.058 | 0.286 (floor 0.143) | 0.000794 | 0.005 | 0.060 / 0.000794 | [0.013, 0.103] | [-0.014, 0.113] | exploratory_unrestricted_excess_ci_excludes_zero (frozen cyclic: INCONCLUSIVE, p_cyc >= 0.143) |
| emdino_sam2_q015 | flank_asymmetry_nm | 0.022 | 0.009 | 0.013 | 0.143 (floor 0.143) | 0.044 | 0.131 | 0.011 / 0.094 | [-0.006, 0.033] | [-0.008, 0.030] | not_detected (frozen cyclic: INCONCLUSIVE) |
| emdino_sam2_q015 | is_paired_interstitial | 0.367 | 0.231 | 0.136 | 0.143 (floor 0.143) | 0.002 | 0.010 | 0.141 / 0.002 | [-0.012, 0.283] | [0.026, 0.327] | suggestive_unrestricted_ci_includes_zero (frozen cyclic: INCONCLUSIVE, p_cyc >= 0.143) |
| emdino_sam2_q015 | lamina_rara_contrast | 0.127 | 0.084 | 0.043 | 0.143 (floor 0.143) | 0.012 | 0.049 | 0.040 / 0.027 | [-0.016, 0.101] | [-0.019, 0.093] | suggestive_unrestricted_ci_includes_zero (frozen cyclic: INCONCLUSIVE, p_cyc >= 0.143) |
| emdino_sam2_q015 | normalized_contrast | 0.225 | 0.209 | 0.016 | 1.000 (floor 0.143) | 0.172 | 0.344 | 0.024 / 0.101 | [-0.035, 0.067] | [-0.029, 0.063] | not_detected (frozen cyclic: INCONCLUSIVE) |
| emdino_sam2_q015 | qa_ensemble_std | - | - | - | - | - | - | - | - | - | not available (no finite values (single-model arm has no ensemble SD)) |
| emdino_sam2_q015 | tau_densa_nm | 0.109 | 0.113 | -0.003 | 1.000 (floor 0.143) | 0.552 | 0.552 | -0.000603 / 0.467 | [-0.051, 0.045] | [-0.052, 0.034] | not_detected (frozen cyclic: INCONCLUSIVE) |

Exploratory verdict counts over 27 available arm x feature rows: ci_excludes_zero = 6, not_detected = 18, suggestive_ci_includes_zero = 3. Matched fraction by |dz| (n_matched / min(n_a, n_b)): dinov2_vfm_nnpu_l8_q015: 1 = 0.356, 2 = 0.256, 3+ = 0.158; emdino_nnpu_q010: 1 = 0.472, 2 = 0.326, 3+ = 0.189; emdino_nnpu_q015: 1 = 0.479, 2 = 0.332, 3+ = 0.200; emdino_sam2_q015: 1 = 0.445, 2 = 0.321, 3+ = 0.187.

Candid notes: dinov2_vfm_nnpu_l8_q015: tau_densa r_adj = 0.085 vs r_far = 0.100 (p_cyclic = 1.000, exploratory 5,040 p = 0.800); no sharp axial drop is claimed and nonzero far-slice correlation is not evidence of zero cross-slice coupling. dinov2_vfm_nnpu_l8_q015: lamina_rara xi_50 23.2 nm (estimator floor 31.3 nm, at or below floor = True) with axial T 0.050 vs normalized_contrast xi_50 39.4 nm with T -0.002; in-plane length ordering and axial persistence ordering are NOT consistent (contradiction reported, not resolved); the lamina_rara xi_50 sits near the estimator floor, so the in-plane ordering is weak. emdino_nnpu_q010: tau_densa r_adj = 0.096 vs r_far = 0.100 (p_cyclic = 1.000, exploratory 5,040 p = 0.582); no sharp axial drop is claimed and nonzero far-slice correlation is not evidence of zero cross-slice coupling. emdino_nnpu_q010: lamina_rara xi_50 23.0 nm (estimator floor 31.3 nm, at or below floor = True) with axial T 0.048 vs normalized_contrast xi_50 35.3 nm with T 0.006; in-plane length ordering and axial persistence ordering are NOT consistent (contradiction reported, not resolved); the lamina_rara xi_50 sits near the estimator floor, so the in-plane ordering is weak. emdino_nnpu_q015: tau_densa r_adj = 0.087 vs r_far = 0.098 (p_cyclic = 1.000, exploratory 5,040 p = 0.762); no sharp axial drop is claimed and nonzero far-slice correlation is not evidence of zero cross-slice coupling. emdino_nnpu_q015: lamina_rara xi_50 23.4 nm (estimator floor 31.3 nm, at or below floor = True) with axial T 0.061 vs normalized_contrast xi_50 35.5 nm with T 0.006; in-plane length ordering and axial persistence ordering are NOT consistent (contradiction reported, not resolved); the lamina_rara xi_50 sits near the estimator floor, so the in-plane ordering is weak. emdino_sam2_q015: tau_densa r_adj = 0.109 vs r_far = 0.113 (p_cyclic = 1.000, exploratory 5,040 p = 0.552); no sharp axial drop is claimed and nonzero far-slice correlation is not evidence of zero cross-slice coupling. emdino_sam2_q015: lamina_rara xi_50 24.8 nm (estimator floor 31.3 nm, at or below floor = True) with axial T 0.043 vs normalized_contrast xi_50 38.1 nm with T 0.016; in-plane length ordering and axial persistence ordering are NOT consistent (contradiction reported, not resolved); the lamina_rara xi_50 sits near the estimator floor, so the in-plane ordering is weak. Nuisance persistence: dinov2_vfm_nnpu_l8_q015 qa_ensemble_std (a segmentation-uncertainty variable) shows adjacency excess T = 0.108, Holm p = 0.012 (exploratory 5,040 test; p_cyclic = 0.143), so adjacency excess can arise from segmentation or registration artefacts rather than biology. Interval sensitivity: the post hoc slice-cluster bootstrap 95% CI includes 0 for 2 of the 6 rows whose jackknife CI excludes 0 (emdino_nnpu_q010 is_paired_interstitial, emdino_sam2_q015 curvature_rad_per_um); with n = 7 slices both intervals are fragile, and the verdict rule uses the jackknife as specified in DEC-41f.1. Registration / matching-selection caveat: the matched fraction falls from 0.48 to 0.20 (EM-DINO nnPU q015) and from 0.36 to 0.16 (DINOv2-base) between |dz| = 1 and |dz| >= 3; the matched-count control equalises n only, not which sites survive matching.

## B3: latent morphometric modes (1 um windows)

**F7 gate (strict < 0.10, TEM and SBF-SEM; gated datasets sbf_emdino_nnpu_q015, sbf_emdino_sam2_q015, tem_emdino): FAIL** (failing: sbf_emdino_nnpu_q015, sbf_emdino_sam2_q015, tem_emdino). All 6 datasets, gated and comparator arms, are shown; none passes.

| Dataset | Gated | windows 50% / 0% | EVR PC1 / PC2 | F7 max CV R2 (50%) | F7 (0%) | F7 4D profile-only | nuisance unavailable | F2 PC1 p05 | non-overlap subspace cos |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sbf_dinov2_vfm_nnpu_l8_q015 | comparator | 783 / 471 | 0.253 / 0.192 | 0.843 | 0.848 | 0.841 | - | 0.986 | [1.000, 0.987] |
| sbf_emdino_nnpu_q010 | comparator | 1061 / 584 | 0.259 / 0.159 | 0.800 | 0.808 | 0.834 | - | 0.991 | [1.000, 0.977] |
| sbf_emdino_nnpu_q015 | yes | 1512 / 811 | 0.251 / 0.160 | 0.825 | 0.820 | 0.855 | - | 0.979 | [0.999, 0.995] |
| sbf_emdino_sam2_q015 | yes | 1173 / 664 | 0.256 / 0.180 | 0.854 | 0.856 | 0.868 | qa_ensemble_std | 0.892 | [1.000, 0.999] |
| tem_dinov2 | comparator | 662 / 372 | 0.219 / 0.176 | 0.192 | 0.248 | 0.430 | - | 0.679 | [0.999, 0.983] |
| tem_emdino | yes | 897 / 494 | 0.210 / 0.187 | 0.277 | 0.224 | 0.420 | - | 0.201 | [0.999, 0.991] |

F7 drivers (diagnostic only; the gate uses the full set): sbf_dinov2_vfm_nnpu_l8_q015: strongest single nuisance qa_frame_mad (PC1 0.392, PC2 0.047); without qa_z_thick PC1 / PC2 = 0.423 / 0.113; sbf_emdino_nnpu_q010: strongest single nuisance qa_frame_mad (PC1 0.365, PC2 0.006); without qa_z_thick PC1 / PC2 = 0.377 / 0.027; sbf_emdino_nnpu_q015: strongest single nuisance qa_z_thick (PC1 0.350, PC2 -0.005); without qa_z_thick PC1 / PC2 = 0.341 / -0.015; sbf_emdino_sam2_q015: strongest single nuisance qa_frame_mad (PC1 0.414, PC2 0.037); without qa_z_thick PC1 / PC2 = 0.423 / 0.055; tem_dinov2: strongest single nuisance qa_z_thick (PC1 0.056, PC2 0.138); without qa_z_thick PC1 / PC2 = 0.098 / -0.069; tem_emdino: strongest single nuisance qa_z_thick (PC1 0.046, PC2 0.291); without qa_z_thick PC1 / PC2 = 0.059 / -0.139.

Congruence vs B = 500 feature-permuted nulls (empirical p for cos theta_1 / cos theta_2 under the feature-label and within-column nulls; F8 rows are segmentation-backbone robustness, not independent replication):

| Comparison | Features | cos theta_1 | cos theta_2 | Tucker PC1 | Tucker PC2 | p (label) | p (column) | Rank-locked | 2D subspace |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F8_SBF_emdino_nnpu_q015_vs_SBF_dinov2 | full_7d | 1.000 | 0.677 | 0.984 | 0.677 | 0.002 / 0.052 | 0.002 / 0.012 | MISS | not above both nulls |
| F8_SBF_emdino_nnpu_q015_vs_SBF_dinov2 | profile_only_4d | 1.000 | 0.969 | 0.985 | 0.956 | 0.042 / 0.082 | 0.004 / 0.008 | PASS | not above both nulls |
| F8_TEM_emdino_vs_TEM_dinov2 | full_7d | 0.993 | 0.750 | 0.975 | 0.747 | 0.010 / 0.008 | 0.002 / 0.012 | MISS | exceeds both nulls (exploratory) |
| F8_TEM_emdino_vs_TEM_dinov2 | profile_only_4d | 0.997 | 0.996 | 0.993 | 0.993 | 0.571 / 0.050 | 0.198 / 0.004 | PASS | not above both nulls |
| TEM_emdino_vs_SBF_emdino_nnpu_q015 | full_7d | 0.833 | 0.341 | 0.721 | 0.264 | 0.377 / 0.451 | 0.246 / 0.208 | MISS | not above both nulls |
| TEM_emdino_vs_SBF_emdino_nnpu_q015 | profile_only_4d | 0.908 | 0.841 | 0.898 | 0.848 | 0.345 / 0.046 | 0.689 / 0.050 | MISS | not above both nulls |
| TEM_emdino_vs_SBF_emdino_sam2_q015 | full_7d | 0.720 | 0.412 | 0.666 | 0.450 | 0.459 / 0.202 | 0.431 / 0.160 | MISS | not above both nulls |
| TEM_emdino_vs_SBF_emdino_sam2_q015 | profile_only_4d | 0.894 | 0.837 | 0.876 | 0.852 | 0.343 / 0.040 | 0.647 / 0.070 | PASS | not above both nulls |

a missed rank-locked gate stays a miss; any 2D-subspace result is exploratory. Missing sites: sbf_dinov2_vfm_nnpu_l8_q015: 0.163 of BM sites lack a finite flank asymmetry; sbf_emdino_nnpu_q010: 0.167 of BM sites lack a finite flank asymmetry; sbf_emdino_nnpu_q015: 0.166 of BM sites lack a finite flank asymmetry; sbf_emdino_sam2_q015: 0.162 of BM sites lack a finite flank asymmetry; tem_dinov2: 0.279 of BM sites lack a finite flank asymmetry; tem_emdino: 0.276 of BM sites lack a finite flank asymmetry.

## B4: discontinuity QC uncertainty triage and exploratory 3D-bounded candidate openings

Bulk `G_unresolved_other` gaps (QC uncertainty triage; gaps are segmentation dropouts by definition):

| Arm | gaps | Feature | observed | circular-shift z | endpoint-matched z | endpoint bias |
| --- | --- | --- | --- | --- | --- | --- |
| sbf_dinov2_vfm_nnpu_l8_q015 | 519 | curvature_rad_per_um | 13.157 | 19.80 | 2.51 | 4.801 |
| sbf_dinov2_vfm_nnpu_l8_q015 | 519 | joint_high_curvature_and_high_ensemble_sd | 0.363 | 16.57 | 2.49 | 0.211 |
| sbf_dinov2_vfm_nnpu_l8_q015 | 519 | normalized_contrast | 1.484 | -4.39 | -0.83 | -0.061 |
| sbf_dinov2_vfm_nnpu_l8_q015 | 519 | qa_ensemble_std | 0.021 | 19.02 | 1.67 | 0.010 |
| sbf_dinov2_vfm_nnpu_l8_q015 | 519 | qa_prob_mean | 0.974 | -26.86 | -6.00 | -0.014 |
| sbf_dinov2_vfm_nnpu_l8_q015 | 519 | tau_densa_nm | 59.527 | -5.34 | -1.40 | -4.363 |
| sbf_emdino_nnpu_q010 | 245 | curvature_rad_per_um | 4.477 | 3.16 | -1.37 | 0.827 |
| sbf_emdino_nnpu_q010 | 245 | joint_high_curvature_and_high_ensemble_sd | 0.211 | 8.88 | -0.74 | 0.171 |
| sbf_emdino_nnpu_q010 | 245 | normalized_contrast | 1.413 | -3.88 | -0.52 | -0.063 |
| sbf_emdino_nnpu_q010 | 245 | qa_ensemble_std | 0.002 | 6.76 | -0.56 | 0.001 |
| sbf_emdino_nnpu_q010 | 245 | qa_prob_mean | 0.999 | -18.01 | 0.82 | -0.000418 |
| sbf_emdino_nnpu_q010 | 245 | tau_densa_nm | 59.685 | -3.18 | 0.02 | -4.582 |
| sbf_emdino_nnpu_q015 | 156 | curvature_rad_per_um | 4.597 | 3.30 | -1.05 | 0.993 |
| sbf_emdino_nnpu_q015 | 156 | joint_high_curvature_and_high_ensemble_sd | 0.238 | 7.67 | -1.50 | 0.224 |
| sbf_emdino_nnpu_q015 | 156 | normalized_contrast | 1.425 | -1.81 | 0.75 | -0.073 |
| sbf_emdino_nnpu_q015 | 156 | qa_ensemble_std | 0.005 | 9.59 | -0.34 | 0.004 |
| sbf_emdino_nnpu_q015 | 156 | qa_prob_mean | 0.998 | -19.58 | -0.74 | -0.002 |
| sbf_emdino_nnpu_q015 | 156 | tau_densa_nm | 57.035 | -3.36 | -0.40 | -5.156 |
| sbf_emdino_sam2_q015 | 491 | curvature_rad_per_um | 17.529 | 18.47 | 5.94 | 6.204 |
| sbf_emdino_sam2_q015 | 491 | joint_high_curvature_and_high_ensemble_sd | not available | - | - | - |
| sbf_emdino_sam2_q015 | 491 | normalized_contrast | 1.403 | -3.65 | -0.37 | -0.066 |
| sbf_emdino_sam2_q015 | 491 | qa_ensemble_std | not available | - | - | - |
| sbf_emdino_sam2_q015 | 491 | qa_prob_mean | 0.614 | -19.47 | -10.30 | -0.171 |
| sbf_emdino_sam2_q015 | 491 | tau_densa_nm | 55.648 | -4.38 | -1.57 | -4.757 |
| tem_dinov2 | 297 | curvature_rad_per_um | 6.548 | 11.12 | -0.42 | 2.340 |
| tem_dinov2 | 297 | joint_high_curvature_and_high_ensemble_sd | 0.324 | 10.36 | 0.25 | 0.223 |
| tem_dinov2 | 297 | normalized_contrast | 0.671 | -0.33 | -0.98 | -0.002 |
| tem_dinov2 | 297 | qa_ensemble_std | 0.055 | 13.67 | 1.43 | 0.037 |
| tem_dinov2 | 297 | qa_prob_mean | 0.995 | -22.26 | -2.34 | -0.004 |
| tem_dinov2 | 297 | tau_densa_nm | 73.397 | -2.45 | -1.14 | -1.445 |
| tem_emdino | 107 | curvature_rad_per_um | 3.836 | 4.18 | 0.42 | 0.043 |
| tem_emdino | 107 | joint_high_curvature_and_high_ensemble_sd | 0.327 | 7.82 | 2.25 | 0.112 |
| tem_emdino | 107 | normalized_contrast | 0.573 | -1.15 | 0.64 | -0.155 |
| tem_emdino | 107 | qa_ensemble_std | 0.104 | 10.35 | 5.50 | 0.043 |
| tem_emdino | 107 | qa_prob_mean | 0.931 | -11.74 | -4.72 | -0.028 |
| tem_emdino | 107 | tau_densa_nm | 68.631 | -1.90 | -0.48 | -2.476 |

Exploratory 3D-bounded candidate openings (`G_unresolved_other`, closed on z-1 and z+1; unverified):

| Arm | 3d_bounded_opening | multi_slice_gap | single_slice_or_edge | interior gaps analysed |
| --- | --- | --- | --- | --- |
| dinov2_vfm_nnpu_l8_q015 | 99 | 48 | 423 | 396 |
| emdino_nnpu_q010 | 61 | 16 | 185 | 191 |
| emdino_nnpu_q015 | 31 | 22 | 129 | 135 |
| emdino_sam2_q015 | 89 | 61 | 351 | 362 |

protocol_freeze lists n_candidates = 230 for the EM-DINO + SAM 2.1 arm; 230 is the SAM 2.1 3D object count of the E4 brief, not a gap count. The measured G_unresolved_other 3d_bounded_opening count is reported below as measured.

- dinov2_vfm_nnpu_l8_q015: z+-1 selection: no detectable neighbour-slice contrast difference between 3D-bounded and other gaps at this n; the z+-1 closure rule still conditions on segmented neighbours by construction. Contour coupling: curvature at 3D-bounded vs other gaps: rank-biserial -0.214, p = 0.003 (gap definition and curvature share the same contour).
- emdino_nnpu_q010: z+-1 selection: neighbour-slice contrast differs between 3D-bounded and other gaps (rank-biserial 0.215, p = 0.020): the z+-1 closure rule selects where the neighbouring slices are well segmented, so bounded flanks are not a random sample of the membrane. Contour coupling: curvature at 3D-bounded vs other gaps: rank-biserial 0.022, p = 0.829 (gap definition and curvature share the same contour).
- emdino_nnpu_q015: z+-1 selection: neighbour-slice contrast differs between 3D-bounded and other gaps (rank-biserial 0.318, p = 0.009): the z+-1 closure rule selects where the neighbouring slices are well segmented, so bounded flanks are not a random sample of the membrane. Contour coupling: curvature at 3D-bounded vs other gaps: rank-biserial 0.130, p = 0.337 (gap definition and curvature share the same contour).
- emdino_sam2_q015: z+-1 selection: no detectable neighbour-slice contrast difference between 3D-bounded and other gaps at this n; the z+-1 closure rule still conditions on segmented neighbours by construction. Contour coupling: curvature at 3D-bounded vs other gaps: rank-biserial 0.006, p = 0.936 (gap definition and curvature share the same contour).

Crops: 8 metadata-free `z-1 | z | z+1` triptychs (192 x 192 px per panel = 1.344 um) of the top EM-DINO + SAM 2.1 candidates, 8 / 8 `public_export.check_png` clean (receipt-verified); R2 figure check: workbench (8 / 8 git-ignored PNGs present and byte-identical to the in-memory recomputation); 0 reserved TEM frames opened.

## B5: ultrastructural taxonomy and dual-lamina topology

Denominators: 26 unlabelled pool + 8 dev CV = 34 legal TEM; 28 high-mag + 6 low-mag = 34; 35 measurable-tier images (+ 6 low-mag) = 41 atlas images; 24 high-mag overlap clusters. Low-mag scope: detection and coarse dual-lamina topology only; ultrastructure_class and sub-lamina widths abstained (width_status abstained_low_mag_pitch). junction counts are read from the F2 per-frame morphometry; the EM-DINO + SAM 2.1 mask arm records about 20x more fusion / bifurcation junctions than the nnPU threshold arms on the same slices (a mask-topology difference), so junction density is not compared across SBF-SEM arms.

| Backbone / scope | sites | BM sites | tau_densa valid | split-paired | fused-single | junctions / 10 um |
| --- | --- | --- | --- | --- | --- | --- |
| dinov2 TEM high-mag 28 | 38751 | 35296 | 34443 | 7384 | 27912 | 1.325 |
| emdino TEM high-mag 28 | 39705 | 36186 | 35239 | 8213 | 27973 | 1.573 |
| dinov2_vfm_nnpu_l8_q015 SBF-SEM 7 | 55026 | 53512 | 53486 | 6303 | 47209 | 5.885 |
| emdino_nnpu_q010 SBF-SEM 7 | 51639 | 50028 | 49986 | 1852 | 48176 | 0.171 |
| emdino_nnpu_q015 SBF-SEM 7 | 62607 | 60627 | 60570 | 4173 | 56454 | 0.529 |
| emdino_sam2_q015 SBF-SEM 7 | 66638 | 64334 | 64274 | 4988 | 59346 | 12.067 |

| Scope | Endpoint | pooled diff | LMM beta (p) | within-frame mean diff [95% CI] | n frames | same sign | Holm p | MDE | F2 | F3 | Framing |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sbf_dinov2_vfm_nnpu_l8_q015 | classic_trilaminar_vs_single_compact_dark_band:curvature_rad_per_um | 1.177 | 0.104 (0.641) | 0.357 [-0.336, 1.049] | 7 | 0.429 | 1.000 | 1.163 | NOT_STABLE | SAME_SIGN | did not replicate within-frame (statistical power disclosed: MDE 1.163, n = 7 frames; Holm floor 0.125 at n = 7, so this test cannot reach 0.05) |
| sbf_dinov2_vfm_nnpu_l8_q015 | classic_trilaminar_vs_single_compact_dark_band:lamina_rara_contrast | 0.614 | 0.724 (0.000) | 0.625 [0.538, 0.716] | 7 | 1.000 | 0.125 | 0.139 | STABLE | SAME_SIGN | did not replicate within-frame (statistical power disclosed: MDE 0.1391, n = 7 frames; Holm floor 0.125 at n = 7, so this test cannot reach 0.05) |
| sbf_dinov2_vfm_nnpu_l8_q015 | classic_trilaminar_vs_single_compact_dark_band:normalized_contrast | 0.127 | 0.071 (1.45e-13) | 0.083 [0.063, 0.104] | 7 | 1.000 | 0.125 | 0.033 | STABLE | SAME_SIGN | did not replicate within-frame (statistical power disclosed: MDE 0.03254, n = 7 frames; Holm floor 0.125 at n = 7, so this test cannot reach 0.05) |
| sbf_dinov2_vfm_nnpu_l8_q015 | classic_trilaminar_vs_single_compact_dark_band:tau_densa_nm | 0.564 | -3.802 (5.5e-05) | -0.598 [-2.187, 1.208] | 7 | 0.429 | 1.000 | 2.710 | NOT_STABLE | SIGN_CHANGES | did not replicate within-frame (statistical power disclosed: MDE 2.71, n = 7 frames; Holm floor 0.125 at n = 7, so this test cannot reach 0.05) |
| sbf_dinov2_vfm_nnpu_l8_q015 | split_paired_vs_fused_single:curvature_rad_per_um | 1.78e-15 | 0.740 (6.09e-10) | 0.246 [-0.717, 1.184] | 7 | 0.571 | 1.000 | 1.479 | NOT_STABLE | SAME_SIGN | did not replicate within-frame (statistical power disclosed: MDE 1.479, n = 7 frames; Holm floor 0.125 at n = 7, so this test cannot reach 0.05) |
| sbf_dinov2_vfm_nnpu_l8_q015 | split_paired_vs_fused_single:lamina_rara_contrast | 0.030 | 0.032 (1.1e-07) | 0.027 [0.004, 0.047] | 7 | 0.714 | 0.375 | 0.033 | NOT_STABLE | SAME_SIGN | did not replicate within-frame (statistical power disclosed: MDE 0.03324, n = 7 frames; Holm floor 0.125 at n = 7, so this test cannot reach 0.05) |
| sbf_dinov2_vfm_nnpu_l8_q015 | split_paired_vs_fused_single:normalized_contrast | -0.046 | -0.059 (1.08e-25) | -0.069 [-0.100, -0.044] | 7 | 1.000 | 0.125 | 0.044 | STABLE | SAME_SIGN | did not replicate within-frame (statistical power disclosed: MDE 0.04395, n = 7 frames; Holm floor 0.125 at n = 7, so this test cannot reach 0.05) |
| sbf_dinov2_vfm_nnpu_l8_q015 | split_paired_vs_fused_single:tau_densa_nm | -2.874 | -4.652 (3.12e-17) | -3.502 [-5.281, -1.759] | 7 | 0.857 | 0.156 | 2.693 | STABLE | SAME_SIGN | did not replicate within-frame (statistical power disclosed: MDE 2.693, n = 7 frames; Holm floor 0.125 at n = 7, so this test cannot reach 0.05) |
| sbf_emdino_nnpu_q015 | classic_trilaminar_vs_single_compact_dark_band:curvature_rad_per_um | -7.83e-13 | -0.066 (0.501) | -0.462 [-2.472, 1.467] | 7 | 0.571 | 1.000 | 3.061 | NOT_STABLE | SAME_SIGN | did not replicate within-frame (statistical power disclosed: MDE 3.061, n = 7 frames; Holm floor 0.125 at n = 7, so this test cannot reach 0.05) |
| sbf_emdino_nnpu_q015 | classic_trilaminar_vs_single_compact_dark_band:lamina_rara_contrast | 0.638 | 0.745 (0.000) | 0.650 [0.553, 0.753] | 7 | 1.000 | 0.125 | 0.154 | STABLE | SAME_SIGN | did not replicate within-frame (statistical power disclosed: MDE 0.1537, n = 7 frames; Holm floor 0.125 at n = 7, so this test cannot reach 0.05) |
| sbf_emdino_nnpu_q015 | classic_trilaminar_vs_single_compact_dark_band:normalized_contrast | 0.083 | 0.037 (0.000137) | 0.047 [0.027, 0.067] | 7 | 1.000 | 0.125 | 0.031 | STABLE | SAME_SIGN | did not replicate within-frame (statistical power disclosed: MDE 0.03087, n = 7 frames; Holm floor 0.125 at n = 7, so this test cannot reach 0.05) |
| sbf_emdino_nnpu_q015 | classic_trilaminar_vs_single_compact_dark_band:tau_densa_nm | -4.105 | -5.871 (5.81e-11) | -5.259 [-7.562, -3.259] | 7 | 1.000 | 0.125 | 3.426 | STABLE | SAME_SIGN | did not replicate within-frame (statistical power disclosed: MDE 3.426, n = 7 frames; Holm floor 0.125 at n = 7, so this test cannot reach 0.05) |
| sbf_emdino_nnpu_q015 | split_paired_vs_fused_single:curvature_rad_per_um | 1.617 | 0.361 (5.02e-07) | 0.734 [0.231, 1.386] | 7 | 0.714 | 0.625 | 0.881 | NOT_STABLE | SIGN_CHANGES | did not replicate within-frame (statistical power disclosed: MDE 0.8806, n = 7 frames; Holm floor 0.125 at n = 7, so this test cannot reach 0.05) |
| sbf_emdino_nnpu_q015 | split_paired_vs_fused_single:lamina_rara_contrast | 0.020 | 0.027 (0.000189) | 0.013 [-0.022, 0.050] | 7 | 0.429 | 1.000 | 0.056 | NOT_STABLE | SAME_SIGN | did not replicate within-frame (statistical power disclosed: MDE 0.05641, n = 7 frames; Holm floor 0.125 at n = 7, so this test cannot reach 0.05) |
| sbf_emdino_nnpu_q015 | split_paired_vs_fused_single:normalized_contrast | -0.014 | -0.003 (0.666) | -0.012 [-0.046, 0.019] | 7 | 0.571 | 1.000 | 0.051 | NOT_STABLE | SAME_SIGN | did not replicate within-frame (statistical power disclosed: MDE 0.05065, n = 7 frames; Holm floor 0.125 at n = 7, so this test cannot reach 0.05) |
| sbf_emdino_nnpu_q015 | split_paired_vs_fused_single:tau_densa_nm | -0.022 | -0.899 (0.184) | 0.042 [-2.638, 2.431] | 7 | 0.286 | 1.000 | 4.116 | NOT_STABLE | SIGN_CHANGES | did not replicate within-frame (statistical power disclosed: MDE 4.116, n = 7 frames; Holm floor 0.125 at n = 7, so this test cannot reach 0.05) |
| sbf_emdino_sam2_q015 | classic_trilaminar_vs_single_compact_dark_band:curvature_rad_per_um | 7.74e-13 | 0.155 (0.481) | -0.155 [-0.465, 1.31e-12] | 7 | 0.429 | 1.000 | 0.434 | NOT_STABLE | SIGN_CHANGES | did not replicate within-frame (statistical power disclosed: MDE 0.4338, n = 7 frames; Holm floor 0.125 at n = 7, so this test cannot reach 0.05) |
| sbf_emdino_sam2_q015 | classic_trilaminar_vs_single_compact_dark_band:lamina_rara_contrast | 0.631 | 0.744 (0.000) | 0.656 [0.556, 0.754] | 7 | 1.000 | 0.125 | 0.157 | STABLE | SAME_SIGN | did not replicate within-frame (statistical power disclosed: MDE 0.1566, n = 7 frames; Holm floor 0.125 at n = 7, so this test cannot reach 0.05) |
| sbf_emdino_sam2_q015 | classic_trilaminar_vs_single_compact_dark_band:normalized_contrast | 0.075 | 0.022 (0.021) | 0.030 [0.004, 0.055] | 7 | 0.857 | 0.391 | 0.038 | STABLE | SAME_SIGN | did not replicate within-frame (statistical power disclosed: MDE 0.03836, n = 7 frames; Holm floor 0.125 at n = 7, so this test cannot reach 0.05) |
| sbf_emdino_sam2_q015 | classic_trilaminar_vs_single_compact_dark_band:tau_densa_nm | -2.818 | -5.278 (1.43e-09) | -5.054 [-7.503, -2.846] | 7 | 1.000 | 0.125 | 3.572 | STABLE | SAME_SIGN | did not replicate within-frame (statistical power disclosed: MDE 3.572, n = 7 frames; Holm floor 0.125 at n = 7, so this test cannot reach 0.05) |
| sbf_emdino_sam2_q015 | split_paired_vs_fused_single:curvature_rad_per_um | 1.341 | 2.833 (5.09e-77) | 1.149 [0.766, 1.341] | 7 | 0.857 | 0.188 | 0.537 | STABLE | SAME_SIGN | did not replicate within-frame (statistical power disclosed: MDE 0.5367, n = 7 frames; Holm floor 0.125 at n = 7, so this test cannot reach 0.05) |
| sbf_emdino_sam2_q015 | split_paired_vs_fused_single:lamina_rara_contrast | 0.016 | 0.016 (0.013) | 0.016 [-0.011, 0.044] | 7 | 0.571 | 0.719 | 0.043 | NOT_STABLE | SAME_SIGN | did not replicate within-frame (statistical power disclosed: MDE 0.04347, n = 7 frames; Holm floor 0.125 at n = 7, so this test cannot reach 0.05) |
| sbf_emdino_sam2_q015 | split_paired_vs_fused_single:normalized_contrast | -0.055 | -0.029 (6.58e-06) | -0.045 [-0.081, -0.011] | 7 | 0.714 | 0.391 | 0.056 | NOT_STABLE | SAME_SIGN | did not replicate within-frame (statistical power disclosed: MDE 0.05582, n = 7 frames; Holm floor 0.125 at n = 7, so this test cannot reach 0.05) |
| sbf_emdino_sam2_q015 | split_paired_vs_fused_single:tau_densa_nm | -2.433 | -3.182 (2.37e-07) | -1.784 [-4.144, 0.715] | 7 | 0.714 | 0.609 | 3.815 | NOT_STABLE | SAME_SIGN | did not replicate within-frame (statistical power disclosed: MDE 3.815, n = 7 frames; Holm floor 0.125 at n = 7, so this test cannot reach 0.05) |
| tem_dinov2 | classic_trilaminar_vs_single_compact_dark_band:curvature_rad_per_um | 0.269 | 0.152 (0.043) | -0.018 [-0.292, 0.328] | 28 | 0.571 | 1.000 | 0.490 | NOT_STABLE | SIGN_CHANGES | did not replicate within-frame (statistical power disclosed: MDE 0.4905, n = 28 frames) |
| tem_dinov2 | classic_trilaminar_vs_single_compact_dark_band:lamina_rara_contrast | 0.507 | 0.589 (0.000) | 0.503 [0.433, 0.596] | 28 | 1.000 | 0.0004 | 0.114 | STABLE | SAME_SIGN | within-frame effect detected (Holm sign-flip p < 0.05) |
| tem_dinov2 | classic_trilaminar_vs_single_compact_dark_band:normalized_contrast | 0.101 | -0.007 (0.223) | -0.034 [-0.087, 0.006] | 28 | 0.464 | 0.854 | 0.062 | NOT_STABLE | SAME_SIGN | did not replicate within-frame (statistical power disclosed: MDE 0.06239, n = 28 frames) |
| tem_dinov2 | classic_trilaminar_vs_single_compact_dark_band:tau_densa_nm | -2.890 | -8.250 (2.82e-23) | -8.136 [-14.481, -2.428] | 28 | 0.714 | 0.047 | 7.997 | NOT_STABLE | SAME_SIGN | within-frame effect detected (Holm sign-flip p < 0.05) |
| tem_dinov2 | split_paired_vs_fused_single:curvature_rad_per_um | -0.258 | -0.191 (0.010) | -0.067 [-0.635, 0.537] | 25 | 0.520 | 1.000 | 0.845 | NOT_STABLE | SIGN_CHANGES | did not replicate within-frame (statistical power disclosed: MDE 0.845, n = 25 frames) |
| tem_dinov2 | split_paired_vs_fused_single:lamina_rara_contrast | 0.020 | 0.002 (0.723) | 0.033 [-0.013, 0.084] | 26 | 0.538 | 0.910 | 0.067 | NOT_STABLE | SIGN_CHANGES | did not replicate within-frame (statistical power disclosed: MDE 0.06732, n = 26 frames) |
| tem_dinov2 | split_paired_vs_fused_single:normalized_contrast | 0.004 | 0.054 (4.89e-16) | -0.010 [-0.112, 0.083] | 26 | 0.423 | 1.000 | 0.155 | NOT_STABLE | SAME_SIGN | did not replicate within-frame (statistical power disclosed: MDE 0.1554, n = 26 frames) |
| tem_dinov2 | split_paired_vs_fused_single:tau_densa_nm | 1.093 | 0.862 (0.295) | 1.152 [-5.765, 7.703] | 26 | 0.423 | 1.000 | 10.071 | NOT_STABLE | SIGN_CHANGES | did not replicate within-frame (statistical power disclosed: MDE 10.07, n = 26 frames) |
| tem_emdino | classic_trilaminar_vs_single_compact_dark_band:curvature_rad_per_um | 0.313 | 0.064 (0.250) | 0.517 [-0.129, 1.119] | 28 | 0.464 | 0.704 | 0.942 | NOT_STABLE | SAME_SIGN | did not replicate within-frame (statistical power disclosed: MDE 0.9416, n = 28 frames) |
| tem_emdino | classic_trilaminar_vs_single_compact_dark_band:lamina_rara_contrast | 0.530 | 0.597 (0.000) | 0.513 [0.440, 0.605] | 28 | 1.000 | 0.0004 | 0.115 | STABLE | SAME_SIGN | within-frame effect detected (Holm sign-flip p < 0.05) |
| tem_emdino | classic_trilaminar_vs_single_compact_dark_band:normalized_contrast | 0.114 | -0.002 (0.785) | -0.049 [-0.112, -0.003] | 28 | 0.464 | 0.480 | 0.079 | NOT_STABLE | SAME_SIGN | did not replicate within-frame (statistical power disclosed: MDE 0.07948, n = 28 frames) |
| tem_emdino | classic_trilaminar_vs_single_compact_dark_band:tau_densa_nm | -10.860 | -11.691 (1.11e-42) | -13.035 [-20.081, -6.900] | 28 | 0.786 | 0.003 | 9.394 | STABLE | SAME_SIGN | within-frame effect detected (Holm sign-flip p < 0.05) |
| tem_emdino | split_paired_vs_fused_single:curvature_rad_per_um | -0.244 | -0.110 (0.038) | 0.333 [-0.257, 0.974] | 23 | 0.391 | 1.000 | 0.894 | NOT_STABLE | SAME_SIGN | did not replicate within-frame (statistical power disclosed: MDE 0.8938, n = 23 frames) |
| tem_emdino | split_paired_vs_fused_single:lamina_rara_contrast | 0.013 | 0.003 (0.619) | 0.010 [-0.032, 0.057] | 23 | 0.522 | 1.000 | 0.065 | NOT_STABLE | SIGN_CHANGES | did not replicate within-frame (statistical power disclosed: MDE 0.06528, n = 23 frames) |
| tem_emdino | split_paired_vs_fused_single:normalized_contrast | 0.032 | 0.088 (1.37e-38) | 0.024 [-0.096, 0.163] | 23 | 0.435 | 1.000 | 0.187 | NOT_STABLE | SIGN_CHANGES | did not replicate within-frame (statistical power disclosed: MDE 0.1865, n = 23 frames) |
| tem_emdino | split_paired_vs_fused_single:tau_densa_nm | 1.266 | -0.327 (0.684) | -1.367 [-7.831, 5.550] | 23 | 0.348 | 1.000 | 10.369 | NOT_STABLE | SIGN_CHANGES | did not replicate within-frame (statistical power disclosed: MDE 10.37, n = 23 frames) |

Post hoc power: post_hoc_power_at_observed_mean is descriptive only: a monotone function of the observed p-value that adds nothing beyond the MDE; kept for Round-1 field parity and never used for inference.

F8 (within-frame sign agreement EM-DINO vs DINOv2-base; segmentation-backbone robustness): sbfsem: 6 / 8; tem: 4 / 8. ultrastructure_class is assigned from the same intensity profile as the contrast features, so class-contrast associations are partly definitional.

## Honesty disclosures (R-5, B-7, B-8)

- dev only, single specimen Os80_IIb (B-8): no held-out, fresh, cross-donor or clinical evidence
- SBF-SEM Z-pitch {50, 70} nm is UNRESOLVED; every axial statement is reported for both pitches
- all widths are apparent 2D / in-plane widths (DEC-39 apparent-width ceiling), never physical thickness truth
- H1-2b = UNRESOLVED (0/8 reserved frames read; the sealed prospective pool is untouched)
- F1 GPU parity gate: FAIL (historical Round-1 status FAIL_NUMERIC_ONLY preserved verbatim in f1_custody_parity.json); architectural equivalence of the loader is independently unverified (f1_parity_addendum_r2.json)
- the frozen cyclic / order-preserving axial test is INCONCLUSIVE everywhere (attainable floor 2/14 = 0.143); every axial detection comes from the unrestricted 5,040-ordering substitute test and is exploratory (DEC-41f.1)
- segmentation overlap is scored against rough hand-painted brush annotations only
- every negative or inconclusive falsifier (F1, F2, F3, F7, F8) is reported as measured

