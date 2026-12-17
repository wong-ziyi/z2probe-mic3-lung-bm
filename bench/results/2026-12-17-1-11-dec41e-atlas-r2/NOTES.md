# DEC-41e v1.1 E2: 41-image specimen atlas and Level-3 eigenmodes (RD-M5b), Round 2

Split: **dev** only. One human lung specimen (`Os80_IIb`, CC-BY-4.0). The 26 pool frames are unlabelled and non-strictly-fresh. Nothing here is a held-out or fresh result. Apparent 2D widths only (DEC-39).

## Round 2 (DEC-41e.3): what changed against Round 1

Round 1 is preserved unchanged in `bench/results/2026-12-17-1-11-dec41e-atlas/` (commit `e72ed58`; 8 files hashed before and after this run, identical). Its blind review `runs/1_11_rd/reviews/dec41e_p0_r1_gpt63.md` returned `VERDICT: REJECT` with three MUST_FIX and one SHOULD_FIX finding. This folder is the CPU-only re-analysis of the same cached logits (no new inference).

- **MF-1.** Sharp-flanked focal discontinuities are `G_candidate` gaps only: **0** on the 41 images. The residual `G_unresolved_other` gaps (unverified flanks) are a separate bucket: **1,252** (sbfsem 570, tem 682). Round 1 reported these as sharp-flanked; that label was wrong.
- **MF-2.** Above 10 nm/px the per-site `tau_densa_nm`, `tau_rail_nm`, `flank_asymmetry_nm` and `qa_z_thick` are abstained (empty cells in `sites.csv`).
- **MF-3.** `ensemble_std` is a continuous covariate of the TEM and the SBF-SEM confounder audit; the PCA / GMM feature vectors stay 7D / 9D.
- **SF-1.** Cache provenance: 26 pool and 7 SBF-SEM seed caches equal their `infer_manifest.json` SHA-256 before loading; 8 dev OOF files and the SBF-SEM seed-mean stack are hashed at the start and again when opened (`read_ledger.derived_files`; 48 digests recorded, 33 verified against the manifest).

## What was run

- Command: `PYTHONPATH=src python scripts/bm_1_11_e2_atlas.py --analyze-only --out-dir bench/results/2026-12-17-1-11-dec41e-atlas-r2 --workers 8`
- Commit `40ef81a9fcb9` plus uncommitted Round 2 working-tree edits; the sources as run are hashed in `atlas_summary.json` (`source_sha256`).
- Frozen `split_1_11_v1.json` SHA-256 `60fdefc23a67c4e15e173d6be2bfd850afaf82b2ef903f4d68ac60eb46c3b182`; the four frozen baseline digests (`summary_m3`, `summary_m4`, `dev_grazing_diagnostic`, `gpu_budget_ledger`) verified before and after.
- Images: 34 TEM + 7 SBF-SEM = 41. Reserved frames read: **0**; fold-locked frames read: 0; `Os80_IIb_05` read: False. 41 PNG payloads SHA-256 verified.
- Site cap: TEM 1500, SBF-SEM 20000. TEM keeps the frozen cap of 1500 sites per frame (CA.measure_mask_morphometry default); SBF-SEM uses 20000 so that the ~125 um centreline of a slice keeps the 10 nm arc step and the curvature helper finds neighbours within 50 nm.
- Logits: dev CV frames use the saved out-of-fold 3-seed logits at the fold mean `fold_cal` cutoff (F0 4.2221128, F1-F3 4.3606867); pool frames use the frozen 12-checkpoint C2 mean logit at 4.32604325; SBF-SEM uses the saved Part B seed-mean logits at 3.127776.
- Inference parity (dev, `Os80_IIb_17`, `F0_s42.pt` against its saved out-of-fold logit): max |Δlogit| 0.0000, mask IoU 1.00000.
- SBF-SEM re-inference against the saved seed-mean logits: mask IoU 1.00000 to 1.00000 over 7 slices (the saved logits stay the mask source).
- Compute, this run: CPU only, 0.0 GPU-h, CPU analysis 189.0 s. Cumulative E2 ledger `runs/1_11_rd/dec41e_gpu_ledger.json`: GPU 0.3234 h on NVIDIA GeForce RTX 3090 (local, 0 Colab CU; the inference step that wrote the caches).

## Not run / not verified

- No held-out or fresh case exists for this specimen; no label was used; no accuracy is claimed.
- The reserved pool stays sealed; `H1-2b` stays `UNRESOLVED`.
- No model inference was re-run: the pool and SBF-SEM caches of the Round 1 inference step are reused after the SHA-256 check.
- Blind review Round 2 (`runs/1_11_rd/reviews/dec41e_p0_r2_gpt63.md` on commit `6286d4766d6a`, pre-registered `DEC-41e.3` / `DEC-41e.3a`): `VERDICT: APPROVE` (0 `MUST_FIX`, 0 `SHOULD_FIX`, 0 `MINOR`; 6/6 `source_sha256` entries verified identical to committed `6286d47` blobs; sandbox tmpdir limitation for fixture-dependent tests covered separately by non-sandboxed dual-venv pytest runs in `mic_hackathon_3` and `mic_toolcards`).

## Atlas (dev; `atlas_frames.csv`, `atlas_summary.json`)

| Stratum | Images | Sites | Centreline (um) | Mask area per image, median (%) | τ_densa per-image median, M_dual + M_grazing (nm) | Split-paired sites | C_lo / C_hi (median) |
|---|---:|---:|---:|---:|---:|---:|---:|
| TEM ≤ 7.35 nm/px | 28 | 38751 | 581.3 | 1.33 | 63.4 (IQR 17.2) | 20.4% | 0.923 / 1.000 |
| SBF-SEM 7 nm/px | 7 | 55026 | 873.5 | 1.50 | 56.2 (IQR 4.5) | 11.7% | 0.860 / 1.000 |
| TEM > 10 nm/px (detection only) | 6 | 6507 | 204.1 | 0.08 | abstained (null) | 11.8% | 0.685 / 1.000 |

TEM and SBF-SEM are separate modalities and are never pooled. Above 10 nm/px the sub-lamina widths and the ultrastructure classes are `null` by construction.

Strict `M_dual` sites: 6 of 100284. The frozen `w_sharp` gate labels nearly every site of this stained tissue `M_grazing` (as recorded in DEC-41c.1), so the widths above are the unfiltered `M_dual + M_grazing` comparator and the strict `M_dual` width columns of `atlas_frames.csv` are almost all empty. The same gate decides the gap classes: a gap is `G_candidate` only when both endpoints have a sharp dual flank, so `M_dual` ≈ 0 and `G_candidate` = 0 have one cause, the frozen `w_sharp` gate on stained tissue (DEC-41c.1). Neither number says that the membrane has no thin, thick or interrupted places.

Ultrastructure classes (TEM ≤ 7.35 nm/px, pooled valid BM sites, DEC-41e.2 rule): classic_trilaminar 32.8%, single_compact_dark_band 29.9%, broad_oblique_grazing_ramp 37.4% (n = 35296). Confounder label: **CONFOUNDER_TRACKED** (dominant: `cramers_v:frame_id` = 0.254). By tier: 2.547548 nm/px (1 frames): trilaminar 58.2%, τ_densa 52.9 nm; 3.37705 nm/px (10 frames): trilaminar 30.4%, τ_densa 59.3 nm; 4.187873 nm/px (5 frames): trilaminar 37.9%, τ_densa 71.7 nm; 5.510343 nm/px (12 frames): trilaminar 30.7%, τ_densa 70.5 nm.

Plain comparator (B-5, dev, n = 8 frames): frozen DEC-41d hand-brush frame median 49.8 nm and DEC-41d C2 64.1 nm (`bench/results/2026-12-16-1-11-rd-m4d-bio-morph/summary_m4d_bio.json`); E2 dev frames 63.4 nm. raw_brush is the hand-brush comparator of DEC-41d; DEC-41d used per-seed masks at per-seed cutoffs, E2 uses the 3-seed mean logit at the fold mean cutoff, so the two C2 numbers are not the same estimator.

## Level-3 eigenmodes (dev; `eigenmodes_m5b.json`)

- Features (7, standardised): `log_tau_densa_nm, log1p_flank_asymmetry_nm, lamina_rara_contrast, paired_band_proximity, log1p_curvature_rad_per_um, normalized_contrast, log1p_continuity_run_nm`. `ensemble_std` and the two ensemble-spread maps are excluded from the features and audited as three separate covariates.
- Sites: 24011 from 28 high-magnification frames (11285 sites of the BM site classes dropped for a non-finite feature; missing by feature: `log_tau_densa_nm` 853, `log1p_flank_asymmetry_nm` 9858, `lamina_rara_contrast` 2, `log1p_curvature_rad_per_um` 2013).
- PCA: 7 components kept (cumulative variance 100.0%).
- GMM (full covariance, seed 42, reg_covar 1e-5): K=3 BIC 191049, AIC 190184, silhouette 0.146; K=4 BIC 185435, AIC 184279, silhouette 0.154; K=5 BIC 176658, AIC 175211, silhouette 0.133. Selected K = **5** (lowest BIC).
- Clusters (ordered by mean apparent τ_densa): 0: 34.2% of sites, mean τ_densa 63.3 nm, split-paired 0.0%, median curvature 5.76 rad/um, median lamina_rara_contrast 0.44, 28 frames; 1: 12.6% of sites, mean τ_densa 65.7 nm, split-paired 100.0%, median curvature 3.29 rad/um, median lamina_rara_contrast 0.42, 25 frames; 2: 24.7% of sites, mean τ_densa 65.8 nm, split-paired 0.0%, median curvature 0.00 rad/um, median lamina_rara_contrast 0.47, 28 frames; 3: 19.8% of sites, mean τ_densa 67.3 nm, split-paired 0.0%, median curvature 6.44 rad/um, median lamina_rara_contrast 0.70, 28 frames; 4: 8.7% of sites, mean τ_densa 71.1 nm, split-paired 100.0%, median curvature 3.43 rad/um, median lamina_rara_contrast 0.78, 26 frames.
- Reading the clusters: shares of exact zeros among the fitted sites are `paired_band_proximity` 78.8%, `log1p_curvature_rad_per_um` 9.5%. A feature with a large share of exact zeros (no paired band; three collinear centreline points) lies on a hyperplane, which a full-covariance mixture can fit with a very narrow component; such a component raises the likelihood and lowers the BIC without describing a separate tissue population. Compare the split-paired share and the median curvature per cluster above with the small spread of the cluster mean widths before reading a cluster as a width class.
- The lowest BIC is at K = 5, the upper end of the pre-registered range [3, 4, 5]: K is bounded by the range, not identified by the data.
- Plain references: k-means at the selected K has ARI 0.429 against the mixture; k1 BIC 474001, k2 BIC 256670 (not selectable).
- Confounder label of PC1-PC3 + cluster: **CONFOUNDER_TRACKED** (max V 0.312, max η²/r² 0.241; dominant: `eta2:frame_id` = 0.241 on PC2; 24011 sites, 72 statistics).
- `ensemble_std` as a covariate (TEM): PC1 eta2_binned 0.028 (n = 24011); PC2 eta2_binned 0.090 (n = 24011); PC3 eta2_binned 0.051 (n = 24011); cluster_id cramers_v_binned 0.057 (n = 24011); against `ultrastructure_class`: ultrastructure_class cramers_v_binned 0.077 (n = 35296). Note: ensemble_std is the per-site probability spread of the prediction that made the mask (MC QA covariate). In the E2 atlas it is the 3-seed out-of-fold spread on dev CV frames, the 12-checkpoint cross-fold spread on pool frames and the 3-seed Part B spread on SBF-SEM slices, so on TEM it mixes two estimators and on SBF-SEM it equals within_fold_3seed_std; it is audited as its own covariate and never enters the PCA / GMM features.
- `MC.project_archetypes` re-projection of the fitted sites from the JSON file: 0 of 24011 cluster labels differ, max |ΔPC score| 0.0e+00, QA covariates used as features: 0.
- Low magnification: 6507 sites of 6 frames held separate, not fitted, not projected.
- SBF-SEM 3D model (9 features, 33614 sites): K = 5, 8 components; label **CONFOUNDER_TRACKED** (max V 0.160, max η²/r² 0.114; dominant: `eta2_binned:within_fold_3seed_std` = 0.114 on PC1); slice_index and registration_shift_norm_px are audited; ultrastructure label **CONFOUNDER_WEAK**. 19898 sites of the BM classes were dropped for a non-finite feature (missing by feature: `log_tau_densa_nm` 26, `log1p_flank_asymmetry_nm` 8720, `log1p_curvature_rad_per_um` 5194, `log1p_lateral_z_drift_nm` 9905).
- SBF-SEM: the lowest BIC is at K = 5, the upper end of the pre-registered range.
- Apparent 3D-normal width (all fitted SBF-SEM sites): 49.1 nm at 50 nm Z pitch and 51.4 nm at 70 nm Z pitch (both always reported, DEC-39).
- `ensemble_std` as a covariate (SBF-SEM): PC1 eta2_binned 0.114 (n = 33614); PC2 eta2_binned 0.067 (n = 33614); PC3 eta2_binned 0.002 (n = 33614); cluster_id cramers_v_binned 0.160 (n = 33614); against `ultrastructure_class`: ultrastructure_class cramers_v_binned 0.021 (n = 53512) (33614 fitted sites; on SBF-SEM it equals `within_fold_3seed_std`).
- 3D cross-check of sharp-flanked discontinuities (`G_candidate` only): {'3d_bounded_opening': 0, 'multi_slice_gap': 0, 'single_slice_or_edge': 0} (of 0).
- 3D cross-check of the unresolved residual gaps (`G_unresolved_other`, not verified sharp-flanked, same z − 1 / z / z + 1 geometry): {'3d_bounded_opening': 99, 'multi_slice_gap': 48, 'single_slice_or_edge': 423} (of 570). A `3d_bounded_opening` here is an unverified gap that is closed above and below, for visual review; it is not a sharp-flanked discontinuity and not a pore.

## Irregularity catalogue (dev; `irregularity_catalogue.json`)

- (a) imaging / grazing abstentions: 338 grazing gaps and 7242 grazing width-outlier sites, counted and never called a break.
- (b) sharp-flanked focal discontinuities (`G_candidate` only): **0**.
- (b') unresolved residual discontinuities (`G_unresolved_other`, unverified flanks): **1,252** (sbfsem 570, tem 682); listed apart for visual review, never called sharp-flanked, never cropped as a sharp-flanked card.
- (c) continuous irregularities at strict `M_dual` sites: 0 thinning and 0 thickening hotspots.
- 12 metadata-free crop cards in `runs/1_11_rd/dec41e_e2/r2/figures/hotspot_crops/` (TEM and SBF-SEM ranked separately; sbfsem: 4, tem: 8; by kind: `high_curvature_folding` 12).

## Caveats

- single human lung specimen Os80_IIb (CC-BY-4.0); every image is a development image, the 26 pool frames are unlabelled and non-strictly-fresh; nothing here is a held-out or fresh result
- apparent 2D width only (apparent in-plane width per SBF-SEM slice); never physical thickness truth (DEC-39)
- eigenmodes and clusters are exploratory descriptions of the measured features; a cluster is not a tissue class
- hotspots and discontinuities are ranked candidates for visual review, never confirmed pores or breaks
- low-magnification frames (> 10 nm/px) carry detection, macro-continuity and coarse dual-lamina topology only; their sub-lamina widths and ultrastructure classes are abstained (null)
- z_thick is standardised inside each image, so the pooled hotspot order compares within-image extremeness.
- `continuity_run_nm` is constant along a connected centreline component and frame-level covariates are functions of `frame_id`; read the confounder labels with that in mind.
- Non-finite feature exclusion before PCA/GMM fitting (`eigenmodes_m5b.json`) dropped `11,285 / 35,296` (`32.0%`) high-mag TEM BM sites and `19,898 / 53,512` (`37.2%`) SBF-SEM BM sites (primarily `flank_asymmetry_nm` and `lateral_z_drift_nm`); interpret cluster proportions conditional on complete-feature sites (`DEC-41e.3a`).

## R-4 model provenance

- `src/mic_agent/bm_1_11/atlas_m5b.py`, `scripts/bm_1_11_e2_atlas.py` and the `test_dec41e_e2_*` tests were written by `claude-fable-5-2` (one Orca worker session). The Round 2 (DEC-41e.3) edits to these files, to `src/mic_agent/bm_1_11/morphometry_cli.py` and to the tests were written by `claude-fable-5-2` (another Orca worker session). No GPT or local-model delegate wrote code.
- Blind review Round 1 (`runs/1_11_rd/reviews/dec41e_p0_r1_gpt63.md`, a Codex session; its report says the `gpt-6.3-astra` deployment identifier was not independently verifiable): `VERDICT: REJECT`. Blind review Round 2 (`runs/1_11_rd/reviews/dec41e_p0_r2_gpt63.md` on commit `6286d4766d6a`, same Codex session): `VERDICT: APPROVE` (`0 MUST_FIX`, `0 SHOULD_FIX`, `0 MINOR`). Note appended under `DEC-41e.3a` without modifying any JSON, CSV, or `.sha256` receipt in this folder.
