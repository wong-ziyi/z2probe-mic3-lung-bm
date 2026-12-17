# Alveolar Basement Membrane Segmentation & Decoupled Morphometry (`z2probe-mic3-lung-bm`)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg)](pyproject.toml)
[![Weights: Apache-2.0](https://img.shields.io/badge/Backbone-DINOv2--base%20Apache--2.0-green.svg)](artifacts/manifest.json)
[![Dataset: CC-BY-4.0](https://img.shields.io/badge/Micrographs-Os80__IIb%20CC--BY--4.0-teal.svg)](https://nomad.physik.hu-berlin.de/projects/NE1mfyAZTMGXYMzBg_bhCQ)
[![Release](https://img.shields.io/badge/Version-v1.0.0-teal.svg)](#versions)

**Z² Probe · 双Z探微** · MIC Hackathon 3 — Challenge 1.11 (*AI-Powered Basement Membrane Segmentation and Quantification*)  
**Summary paper:** [2-page PDF](https://github.com/wong-ziyi/z2probe-mic3-lung-bm/releases/download/v1.0.0/Z2Probe_Challenge_1_11_Summary.pdf) · **Interactive QA Viewer:** [Launch 6-tab browser app](https://wong-ziyi.github.io/z2probe-mic3-lung-bm/) · **Weights (MIT):** [Hugging Face Hub (`b11ece69…`)](https://huggingface.co/W751747834/z2probe-mic3-lung-bm-weights) · **Video (≤ 2 min):** [Watch unlisted 1080p demo](https://github.com/wong-ziyi/z2probe-mic3-lung-bm/releases/download/v1.0.0/Z2Probe_Challenge_1_11_Demo_1080p.mp4)

> **Headline in three lines**
> 1. **What we measured:** Autonomous segmentation of alveolar basement membrane on 2D TEM and 3D SBF-SEM (`Os80_IIb`,
>    single human lung specimen, grouped 4-fold dev CV), evaluated against rough brush strokes, 816 collagen/membrane
>    distractors, and 32 real-tissue inserted gaps, followed by decoupled native-grid apparent 2D/3D width, continuity
>    intervals, interruption triage, and a `41`-image/`100,284`-site specimen-wide morphometry atlas (`0/8` reserved frames).
> 2. **What repaired it:** All nine airspace-only residual U-Nets collapsed into tissue flooding (`67–75%` frame painted,
>    `98.7–99.8%` distractor FP, `70–97%` false bridges). Honouring the annotator's `"unknown"`-tissue rule via
>    non-negative positive–unlabelled (nnPU) learning on Apache-2.0 `dinov2-base` + pure-PyTorch MIT LoRA + a stride
>    `1/2/4` stem (`C2`) lifted `fold_cal` `F1@50` to **`0.830`** (`clDice 0.733`, `AUC 0.998/0.997`), slashed confirmed
>    labelled distractor FP to **`0.20%` (`0.00%` collagen)**, and cut `FBR` to **`0.028` (`20.3/32` seed-mean gaps from
>    seeds `18/24/19`; `5/61 -> 2/61` across `26` distinct gaps)**—beating calibrated `B1_L1geom` (`0.135`, `clDice 0.112`)
>    and clearing our `>= 20/32` mean gap-coverage bar where dense-background ablation `C3` failed (`0.805`, `2.53%`
>    distractor FP, `17.7/32` gaps; `100%` permissive OSI-approved MIT/Apache-2.0/BSD stack).
> 3. **Where it stops:** Every score is **dev only** on **one human lung specimen** (`Os80_IIb`) against rough hand-drawn
>    strokes. Apparent 2D width is not oblique-corrected physical thickness, SBF-SEM slice spacing carries an unresolved
>    `50 nm` vs. `~70 nm` discrepancy (both reported), and no cross-donor or clinical claim is made.

---

## Architecture (Current Implemented & Active Pipeline)

```mermaid
flowchart LR
    A["Raw TEM / SBF-SEM .TIF + .nxs<br/>(51-row footer crop, native nm/px)"] --> B["Per-frame MAD normalization<br/>(0.00% gain-jitter flip)"]
    B --> C["Leak-free grouped 4-fold CV<br/>(8 TEM + 15.6 nm/px stress + 8 sealed)"]
    C --> D["Primary C2: Apache-2.0 DINOv2-base<br/>+ MIT LoRA + Stride 1/2/4 Stem (nnPU)"]
    C --> E["Ablation C3: Same Network<br/>(Dense-0 background comparator)"]
    C --> F["Simple Baselines<br/>(Frangi ridge, 4-fold RFS, U-Net)"]
    D --> G["Specificity Audit<br/>(816 distractors + 32 inserted gaps)"]
    D --> H["Separate 3D SBF-SEM Model<br/>(0031 split + 0030-0025 QC; 50/70 nm Z)"]
    D --> I["Decoupled Native-Grid Morphometry<br/>(raw pixels along local normals)"]
    I --> J(["Sharp dual flanks: Report apparent width<br/>tau_rail / tau_densa + [C_lo, C_hi]"])
    I --> K[/"Oblique blur / collagen / low contrast:<br/>Abstain & log fraction"/]
```

---

## Benchmark Summary (`Dev only · Grouped 4-fold CV · n = 8 TEM · Single specimen Os80_IIb`)

All overlap metrics measure **agreement with rough hand-painted brush strokes**, not biological ground truth.

| Method | Supervision | F1@50 nm | clDice | AUC (all / non-blank) | Distractor FP % | FBR (eval / 32) | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `frangi_dark_ridge` *(classical baseline)* | None | 0.111 | 0.003 | 0.694 / 0.551 | 21.1 | 0.000 (1.0) | Committed dev CV |
| `rfs_4fold` *(random-forest baseline)* | Airspace `bg=0`, unknown `255` | 0.049 | 0.059 | 0.698 / 0.549 | 99.8 | 0.938 (32.0) | Committed dev CV |
| `A1_eroded_L1` *(residual U-Net)* | Airspace `bg=0`, unknown `255` | 0.047 | 0.048 | 0.683 / 0.553 | 99.7 | 0.865 (32.0) | Committed dev CV |
| `B1_L1geom` *(U-Net + orientation)* | Airspace `bg=0`, unknown `255` | 0.054 | 0.052 | **0.818** / 0.668 | 98.7 | 0.769 (31.7) | Committed dev CV |
| `B4_semisup` *(1-cycle self-training)* | Airspace `bg=0` *(rolled back)* | 0.046 | 0.049 | 0.662 / 0.543 | 99.8 | 0.927 (32.0) | Committed dev CV |
| `B1_L1geom` *(fold-calibrated float32)* | Airspace `bg=0`, calibrated | 0.135 | 0.112 | 0.810 / 0.605 | 29.6 | 0.000 (7.0) | Committed dev CV |
| `C1` *(nnPU U-Net, `pi_u = 0.025`)* | nnPU (`unknown` = mixture) | 0.303 | 0.211 | 0.900 / 0.886 | 4.98 | 0.000 (2.0) | Committed dev CV |
| **`C2` *(nnPU DINOv2 + LoRA + stem, primary)*** | **nnPU (`unknown` = mixture)** | **0.830** | **0.733** | **0.998 / 0.997** | **0.20** | **0.028 (20.3)** | **Committed dev CV** |
| `C3` *(dense-0 DINOv2 + LoRA, ablation)* | Dense `bg=0` on unknown | 0.805 | 0.708 | 0.988 / 0.979 | 2.53 | 0.018 (17.7) | Committed dev CV |

- **Operating-point nuance & shared-gap check:** `C2` `fold_cal` uses pure global thresholds (`0.97–0.99`, hitting the
  `0.99` grid ceiling in `8/12` folds, `0/12` quantile rules; `0.00%` collagen FP, `0.23%` membrane FP, `ASSD = 120.8 nm`,
  gap recall `0.958`, `Os80_IIb_05` stress `0.408`). Under `fold_cal`, `C3` had lower `FBR` (`0.018`, gap recall `0.982`)
  but failed the `>= 20/32` gap-coverage bar (`17.7/32`) with `12.4×` higher labelled distractor FP (`3.88%` collagen).
  At fixed `p >= 0.5`, `C3` led `F1@50` (`0.786` vs. `0.742`; `clDice 0.747` vs. `0.734`) with similar distractor FP
  (`3.68%` vs. `3.06%`) and `FBR` (`0.050` vs. `0.065`), while `C2` led gap coverage (`30.3` vs. `27.0/32`). Across the
  `61` shared gap-seed records (`26` distinct inserted gaps; seeds `18/24/19`), `C2` `FBR` dropped `5/61 -> 2/61`
  (`-0.049`). Historical disclosure: `C3` was trained while `dense0_bce_dice_loss` returned `1.0 × BCE` (omitting soft
  Dice) on zero-positive microbatches (fixed in code without retraining to preserve freeze; `C1`/`C2` unaffected).
- **Matched-foreground supervision control (`0 GPU-h`, post-hoc descriptive dev; single global float32 logit cutoff across all 8 CV frames per seed, `|pooled fg - target| <= 1e-4`):** Comparing `nnPU` vs. dense-0 at two matched foreground fractions shows `C2 >= C3` (`11.2×`/`2.7×` lower distractor FP, `0.00%` collagen FP at both densities, higher `F1@50`/`clDice`/recall/gap coverage, lower null FP), while `C3` retains slightly higher `prec@50`, slightly lower `FBR` on fewer evaluable gaps, and `4.2 nm` tighter `ASSD` at `2.00%`:
  - At **`1.28%` foreground (`c2_fold_cal_fg`)**: `C2` `F1@50 0.831` vs. `C3 0.769` (`+0.062`), `clDice 0.736` vs. `0.621` (`+0.115`), `ASSD 118.4` vs. `140.0 nm`, `null FP 0.18%` vs. `1.11%`, `distractor FP 0.20%` vs. `2.29%` (`collagen 0.00%` vs. `3.49%`), `FBR 0.033` vs. `0.000` on `19.0` vs. `12.0/32` gaps (`prec@50 0.834` vs. `0.846`).
  - At **`2.00%` foreground (`matched_2p0pct`)**: `C2` `F1@50 0.812` vs. `C3 0.803` (`+0.0095`), `clDice 0.773` vs. `0.731` (`+0.042`), `ASSD 141.9` vs. `137.6 nm`, `null FP 0.45%` vs. `1.37%`, `distractor FP 1.10%` vs. `2.98%` (`collagen 0.00%` vs. `3.88%`), `FBR 0.025` vs. `0.016` on `26.7` vs. `23.0/32` gaps (`prec@50 0.758` vs. `0.783`).
- **Unknown-tissue behaviour (`U`, `29.13M` px, unlabelled — NOT confirmed FP):** `C2` activates `0.27%` (`1.61%` at
  `p >= 0.5`) of unannotated tissue vs. `0.72%` (`1.26%` at `p >= 0.5`) for `C3` (`C3`-only `-3.47` MAD, consistent
  with unlabelled dark-inclusion activation in `Os80_IIb_26`/`39`; note coverage reverses at `p >= 0.5`). Confirmed
  false-positive proof rests strictly on the labelled distractor set (`0.20%` vs. `2.53%`).
- **3D SBF-SEM (`0031` `1,008 nm` guard-band spatial dev-validation + labelled `0031` -> unlabelled `0030`–`0025` qualitative continuity QC; raw `0031` TIFF shares TEM dark-core polarity: median `132.0`, core `86.0`, delta `−46.0`):** Both native 3D CNNs (`3D_L1`, `3D_L8_warmup`) collapsed to `0.0` foreground on all `5` interior slices (`z=1..5`, consistent with a `z=6` boundary shortcut) and failed shuffled-Z (`IoU 0.000`). Winner `VFM_nnPU_L8` (per-slice 2D `dinov2-base`+LoRA inference regularized by `L8` inter-slice continuity during training, NOT a volumetric 3D CNN) raised `fixed_p05` `F1@50` by `1.88×` over `2D_slice_indep` (`0.243` vs. `0.129`; recall `0.627`, `AUC 0.953`, `clDice 0.184`; Frangi `0.015`, TEM zero-shot `0.110`) and reached `0.306` under `train_half_cal` (`clDice 0.228`, `0.28%` null FP; caveats: `2/3` seeds used adaptive `q_full` quantiles and Part A applied upstream full-frame registration shifts within `<= 48 nm` of a train-half-only re-estimate). Propagating from labelled `0031` across unlabelled slices `0030`–`0025` (continuity QC only, not independent 3D ground truth), `VFM_nnPU_L8` reached inter-slice `clF1@50 = 0.764`, `IoU = 0.365` (vs. `0.147` 2D), `persist >= 3` slices `60.9%` (vs. `0.2%` shifted-null), and diagnostic apparent 3D-normal width `56.0 / 57.3 nm` at `{50, 70} nm` pitch; shuffled-Z dropped continuity modestly (`IoU 0.365 -> 0.284`, `clF1 0.764 -> 0.651`, `persist >= 3 60.9% -> 51.2%`; `0.59 GPU-h`).
- **Decoupled morphometry, sharpness-gate non-transfer & prospective brush invariance (`0.27 GPU-h`):** Applying the pre-registered `<= 10–11 nm` (`2.5`-step, `max(2×px, 10 nm)`) ramp and coherency (`>= 0.25`) gate calibrated on ideal synthetic planar slabs did **not** transfer to real stained TEM tissue: **`0` `M_dual` sites** survived across `32,580` dev sites (`92.0%` `M_grazing`, `5.0%` low-contrast, `2.9%` FOV) or `11,543` reserved-pool sites (`89.2%` `M_grazing`), leaving sharp stroke concordance `NA` and one-shot 5-width brush perturbation (`44–144 nm`) on the `8` sealed frames **`UNRESOLVED` (`0/8` frames; never retuned post-hoc)** despite verified mask perturbation (`IoU 0.705–0.735` vs. `90 nm` base). A `0-GPU-h` dev-only raw-brush diagnostic (`Os80_IIb_05` excluded as `X_tier`) showed **raw human-brush** `M_grazing` sites fail at nearly the same rate (`89.4%` [`8,756/9,789`] vs. `91.1%` [`27,300/29,962`] **`broad_ramp_only`**; `0.4%` coherency-only; `M_grazing` flank medians **`55.1 nm` raw brush vs. `53.4 nm` `C2`**; `97.6%` vs. `97.0%` max-flank `> w_sharp`), showing segmentation is not required for gate rejection (without claiming zero segmentation contribution). Post-hoc unfiltered descriptive apparent 2D widths (`M_dual + M_grazing`, not physical truth) give `C2` **`τ_densa = 61.2 nm` (`IQR 75.1`, `n = 29,382`; tiers `54.1`/`65.0 nm` at `3.38`/`5.51 nm/px`) / `τ_rail = 222.0 nm` (`IQR 96.0`, `n = 21,156`)** vs. raw brush **`48.7 nm` (`IQR 68.5`, `n = 9,622`; `+12.5 nm` `C2` offset; brush tiers `43.2`/`52.4 nm`) / `216.0 nm` (`IQR 100.0`, `n = 7,005`)**. Continuity lower bounds are **`C_lo = 0.900` dev (`[0.900, 1.000]`, `354` `G_grazing`, `0` `G_candidate`)** and **`0.889` reserved (`[0.889, 1.000]`, `161` `G_grazing`, `0` `G_candidate`)** with **`0 px` silent bridges** in `L_res` (`C_hi = 1.000` is not claimed as full continuity, nor is null abstention claimed as specificity).
- **Post-hoc exploratory dual-modality Goals 3–5 (`0.0 GPU-h`, single-specimen dev only, `0` reserved frames, `H1-2b = UNRESOLVED` untouched):**
  - *TEM Goal 3 (`n = 8` overlap-grouped `df = 7` frames; `±15.0 nm` TOST margin chosen post-hoc after seeing `+12.5 nm`):* `U − matched` bias **`−0.75 nm`** (`90% CI [−11.94, 10.44]`, `p_TOST = 0.023` pass), whereas `matched − raw_brush` **`+11.04 nm`** (`[4.93, 17.16]`, `p_TOST = 0.130` fail) and `all_c2 − raw_brush` **`+12.48 nm`** (`[7.37, 17.59]`, `p_TOST = 0.190` fail) — the apparent offset persists at matched sites (rather than solely from thicker unpainted membrane; `U − matched` flips sign across tiers: `−6.5 nm` at `3.38 nm/px` vs. `+12.3 nm` at `5.51 nm/px`). Tier-stratified frame medians (All / Matched / `U` / Brush): `3.38 nm/px` `57.07 / 58.62 / 52.12 / 45.80 nm`; `5.51 nm/px` `66.95 / 62.72 / 75.01 / 50.38 nm`.
  - *3D SBF-SEM Goal 3 (`n = 1` labelled slice `0031` right half, `7.0 nm/px`, descriptive spatial block bootstrap only):* `VFM_nnPU_L8` matched **`53.45 nm`** pooled (`s42` `53.48 nm`, 95% block-boot CI `[48.99, 57.66]`) vs. raw human `0031` brush **`52.84 nm`** (`[48.74, 57.15]`, **`+0.61 nm`**; `U` `62.05 nm`), converging with Part B 3D-normal `56.01 / 57.31 nm` at `{50, 70} nm` pitch (apparent width ceiling preserved).
  - *Goal 4 irregularity & Goal 5 confounder-audited archetypes:* `C2` (`s42`) ranks `n = 122` attenuation zones (`top-10` median `0.276 MAD`) vs. `raw_brush` `n = 5` (`0.288 MAD`). Confounder audits yield **`CONFOUNDER_WEAK`** across TEM `C2` (`max V = 0.1256`, `η² = 0.0218`), balanced `C2` (`0.1351`, `0.0245`), raw human brush (`0.1950`, `0.0555`), and SBF-SEM Part B all-slice width (`0.1696`, `0.0704`), while ref-anchored and adjacent-pair 3D drift clusters are honestly disclosed as **`CONFOUNDER_TRACKED`** (`max V = 0.6603` / `0.3939`).
- **Specimen-Wide Biological Morphometry Atlas & Standalone Zero-Torch CLI (`41` eligible dev images — fold-locked & `05` excluded — `100,284` sites, `1,658.9 μm`, `0.32 GPU-h` local, `0/8` reserved frames read; frozen primary results unchanged):**
  - *High-magnification TEM (`<= 7.35 nm/px`, `28` images, `38,751` sites, `581.3 μm`):* per-image median unfiltered apparent `τ_densa = 63.4 nm` (`IQR 17.2`; pooled `63.6 nm`, `n = 34,418`), `20.4%` split-paired dual-lamina sites (`3.73×` fused-to-split length ratio), continuity lower bound `C_lo = 0.923`, 3-class ultrastructure taxonomy (`32.8%` classic trilaminar, `29.9%` single compact dark band, `37.4%` broad oblique grazing ramp; `CONFOUNDER_TRACKED`, `frame_id V = 0.254`). Resolution-tier shift disclosed explicitly: apparent `τ_densa` shows an overall upward shift across tiers (`52.9`, `59.3`, `71.7`, `70.5 nm` across `2.55 / 3.38 / 4.19 / 5.51 nm/px`).
  - *3D SBF-SEM (`7` slices, `55,026` sites, `873.5 μm`):* in-plane `56.2 nm`, dual-pitch 3D-normal **`49.1 nm` (`50 nm`) / `51.4 nm` (`70 nm`)**, `11.7%` split-paired, `C_lo = 0.860`, ultrastructure taxonomy `CONFOUNDER_WEAK`.
  - *Low-magnification TEM (`> 10 nm/px`, `6` images, `6,507` sites, `204.1 μm`):* sub-lamina widths and ultrastructure taxonomy explicitly abstained (`null`), `C_lo = 0.685`.
  - *Discontinuity triage & Level-3 GMM confounder audit:* **`0` sharp-flanked `G_candidate`** vs. **`1,252` `G_unresolved_other` review candidates** (`682` TEM, `570` SBF-SEM, including `99` 3D-bounded review openings) under the shared frozen sharpness gate (visual-review triage framework only, never confirmed pores or biological breaks). Exploratory Level-3 GMMs (`24,011` TEM after `11,285` [`32%`] non-finite drops; `33,614` SBF-SEM after `19,898` [`37%`] non-finite drops; `K = 5` upper bound of `[3, 4, 5]`, silhouette `0.13–0.15`, `78.8%` zero-pairing hyperplanes) are honestly flagged **`CONFOUNDER_TRACKED`** (`TEM max η² = 0.241` frame ID; `SBF-SEM 0.114` within-fold 3-seed std), NOT confirmed tissue archetypes.
- **Additive Controlled Pure-MIT Ablations (`2.87 GPU-h` shared RTX 3090, `0/8` reserved frames — `CONTROLLED_ABLATION_NOT_PROMOTED`):** Clean-room pure-MIT multi-scale low-mag degradation + contrast-null + hysteresis (`C2_ms_cnull`) lifted `Os80_IIb_05` (`15.61 nm/px`) `F1@50` by `+0.051` (`0.408 -> 0.459`, `clDice 0.510`, `AUC 0.967`, `0.00%` collagen FP, `0.000` FBR) and fold-safe 26-frame semi-supervised pseudo-labelling (`C2_ms_B4b`) achieved our highest dev CV `F1@50` (`ens3`: `0.840`, `0.000` FBR on `21.0/32` gaps; per-seed mean: `0.838`, `0.000` FBR on `21.33/32` [`24/22/18`]; `Os80_IIb_05 0.448`), yet all arms failed the strict pre-registered promotion gate (`C2_ms_cnull`: per-seed CV `0.820 < 0.825` & `15.0/32` `ens3` / `19.0/32` per-seed gaps; `C2_ms_B4b`: per-seed distractor FP `0.57% > 0.50%` & sub-threshold gain; runner launch-hash equivalence disclosed as unverified and parallel GPU overlap disclosed), leaving frozen `C2` primary.
- **Additive Apache-2.0 `SAM 2.1` Zero-Shot SBF-SEM Comparator (`facebook/sam2.1-hiera-small @ ee5bba1d…`, Colab T4 `0.99 CU`, `1.00 GPU-h`, `0` TEM frames opened):** Under native `1024 px` tiling (`28 nm`/mask-logit cell vs. `~30–50 nm` lamina densa), `B5_SAM2_chained_VFM0031` (autonomous at prompt time, initialized from in-sample `VFM_nnPU_L8` `0031` prediction) reached inter-slice `IoU 0.524`, `clF1@50 0.872`, `persist >= 3 84.9%` (`1.14–1.20×` foreground area expansion, `55.5 / 56.7 nm` 3D-normal width at `{50, 70} nm`, clean shuffled-Z drop) and `B5_SAM2_prompted_0031brush` reached `0.416 / 0.870 / 79.3%` (`1.23–1.33×` expansion, `51.7 / 53.0 nm`), whereas full-frame `1024` resizing (`111–127 nm`/logit cell, simultaneously changing context, partitioning, blending, and object count) crashed prompted `0031` echo IoU from `0.971 -> 0.055` and inflated masks `2.57–3.20×`. All Part B numbers remain unlabelled continuity QC (`Registered-Copy = 1.000` static ceiling, never accuracy).

---

## Scope, Known Failure Modes & Licences

- **Single specimen only (`Os80_IIb`):** Descriptive proof of concept on one human lung specimen; supports no donor,
  cross-organ, or clinical generalization claim.
- **Honest pilot failure preserved:** Earlier brush-seeded dynamic programming (`dual_rail_dp`, prompted diagnostic, never
  compared head-to-head with autonomous detectors) shifted apparent width by `10.99 nm` under brush perturbation
  (failing our `5.0 nm` limit), motivating our strict decoupling of segmentation from raw-pixel width measurement.
- **Unlicensed external models excluded:** `EM-DINO` (whose external weight files lack a verified licence) and
  `AGPL-3.0` runtimes (`ultralytics`) are strictly excluded from this MIT repository.
- **Data attribution:** Micrographs belong to `Os80_IIb` (Charité – Universitätsmedizin Berlin & Humboldt-Universität zu
  Berlin, published via [NOMAD](https://nomad.physik.hu-berlin.de/projects/NE1mfyAZTMGXYMzBg_bhCQ) under `CC-BY-4.0`).
  Raw micrographs are never redistributed in Git; download them directly from NOMAD.

---

## Reproduce (Clean-Clone Tier-1 Verification, Zero-Torch Morphometry CLI & Audited Provenance — `0` Audit Findings)

### Tier 1 — Clean-Clone Judge Verification (`CPU`, offline, `< 3 s`, zero `torch` / `transformers` imports)
```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"
make replay # python scripts/bm_1_11_replay.py (19 passed, 0 skipped in 2.87 s clean export [< 3 s]; zero torch imports)
make test   # clean-clone CPU pytest: 96 passed, 1 skipped (shared Roadmap G skip test_g_preflight_standalone.py:264); test_1_11_public_replay.py 7/7 (0 skipped) + 136/136 malformed-sidecar rejections
# Standalone CPU-only morphometry CLI (--logits path never imports torch):
python scripts/bm_1_11_predict_morphometry.py --image <micrograph.tif> --logits <logits.npy> --pixel-size-nm 3.38 --out-dir out_morph/
```
*Licence & export boundary:* Core Tier-1 dependencies are 100% permissive (`numpy`, `scipy`, `matplotlib`, `scikit-image`, `jsonschema`; `[test]: pytest`). Pre-rendered `figures/*.png`, `video_113s_captions.srt`, the 6-tab offline Interactive QA Viewer (`viewer/index.html` + `48` stripped panels + `sbfsem_3d_ribbon.json`), and additive atlas/ablation/`SAM 2.1` receipts & zero-torch CLI ship directly in Git (`164` exported + MIT `LICENSE` = `165` tracked in the verified clean-room dry run, `0` audit findings); the companion `deck_1_11_mic3.pptx` ships as a release/presentation asset outside the text-audited Git tree (regenerable locally via exported `build_deck_1_11.py` when panel inputs are present). Legacy pilot scripts (`bm_1_11_m0_freeze.py`, `mic_1_11_nonai_benchmark.py`) remain outside the public export with frozen parity verified in exported `pilot_replay_parity.json`.

### Tier 2 — Audited Provenance: Frozen Evaluation & Pinned Weight Fetch (Requires Full Dev Env + External Data/Weights)
The exported evaluation drivers (`bm_1_11_m2b_dec41a.py`, `bm_1_11_m3_sbfsem.py`, `bm_1_11_m4_morph.py`, `bm_1_11_m4d_bio.py`, `bm_1_11_e2_atlas.py`, `bm_1_11_e3_scale_b4b.py`, `bm_1_11_e4_sam2_sbfsem.py`) ship as **audited provenance** — they are **not** directly runnable from the standalone Tier-1 CPU export without installing external dependencies separately (`torch` BSD-3-Clause, `transformers` Apache-2.0, `Pillow` MIT-CMU, `numba` BSD-2-Clause), downloading the official NOMAD `Os80_IIb` micrographs (`CC-BY-4.0`), and fetching the external **Apache-2.0** `facebook/dinov2-base` (`f9e44c81…`) / `facebook/sam2.1-hiera-small` (`ee5bba1d…`) backbones alongside our **MIT** LoRA/decoder adapters (`23` `.pt` checkpoints):
```bash
# 1. Fetch pinned Apache-2.0 dinov2-base backbone + 23 MIT LoRA/decoder checkpoints (40-char SHA + SHA-256 verified)
python scripts/fetch_artifacts.py --tier eval --verify

# 2. Full dev-environment provenance drivers (require local NOMAD Os80_IIb data + fetched weights)
python scripts/bm_1_11_m2b_dec41a.py --eval-only --workers 24   # Table 2 TEM CV & matched-fg controls
python scripts/bm_1_11_m3_sbfsem.py                              # §4 3D SBF-SEM Part A/B & shuffled-Z
python scripts/bm_1_11_m4_morph.py                               # §4 decoupled morphometry & dev grazing audit
python scripts/bm_1_11_m4d_bio.py --workers 8                    # §4 exploratory Goals 3-5 concordance & archetypes (0 GPU-h)
```

### Tier 3 — Audited Provenance: Full GPU Training from Scratch (Not Runnable from Standalone CPU Export)
- **Measured hardware:** Single NVIDIA RTX 3090 (24 GB VRAM) + Google Colab T4 (`0.99 CU` for additive `SAM 2.1` comparator); frozen baseline budget **`5.38 GPU-h`** plus additive extension budget **`4.20 GPU-h`** (`0.32` atlas + `2.87` controlled ablations + `1.00` `SAM 2.1`) across frozen grouped 4-fold splits (`split_1_11_v1.json`, SHA-256 `60fdefc2…`, seeds `{42, 137, 2026}`).
- **Exported provenance drivers:** `scripts/bm_1_11_m1_train.py`, `scripts/bm_1_11_m2_semisup.py`, `scripts/bm_1_11_m2b_dec41a.py --workers 24` (`1.78 GPU-h` full RTX 3090 training; `--eval-only` for CPU re-score; `--export-figures` for clean PNG panels), `scripts/bm_1_11_m3_sbfsem.py` (`0.59 GPU-h`), `scripts/bm_1_11_m4_morph.py` (`0.27 GPU-h`), and `scripts/bm_1_11_m4d_bio.py` (`0.0 GPU-h`). These scripts are included for transparent code audit and require the full development setup, external PyTorch/transformers stack, NOMAD `Os80_IIb` dataset, and pinned weights (some internal pilot helpers such as `mic_1_11_nonai_benchmark.py` remain outside the standalone export).
- **Determinism note:** CPU split hashing, phantom gates, and metric scorers are bit-exact; CUDA bf16/float32 kernels on
  different GPU architectures may vary at the `1e-3` metric digit across hardware families.
- **Traceable literature & deterministic verification:** All lung-ultrastructure stereology, positive–unlabelled risk, vision foundation adaptation, and 3D EM continuity references were grounded via the **Valency MCP** scholarly citation graph (`10` returned PubMed/bioRxiv/arXiv records + `120`-work stereology/ML corpus; full audit in [`VALENCY_MCP_TRACE.md`](submission/challenge_1_11/VALENCY_MCP_TRACE.md)), and the `19` frozen core replay checks (with separate additive atlas/extension assertions in `test_1_11_public_replay.py`) are bound directly to the exported SHA-256-verified result JSONs checked by `make replay` (`19/19`, `0` skipped in `2.87 s` [`< 3 s`]), `test_1_11_public_replay.py` (`7/7`, `0` skipped; full `make test`: `96` passed, `1` shared Roadmap G skip), and `136/136` malformed-sidecar rejections.

---

## Interactive QA Viewer, Motion Assets & Complementary Controls

- **Interactive HTML Microscopy QA Viewer ([`viewer/index.html`](submission/challenge_1_11/viewer/index.html)):** Zero-CDN offline 6-tab browser tool built deterministically by [`build_qa_viewer.py`](submission/challenge_1_11/build_qa_viewer.py) from our committed result JSONs and `48` EXIF/iCCP-stripped `CC-BY-4.0` panels (`viewer/assets/`). Supports live 3D SBF-SEM Z-scrubbing (`0031 → 0025`, `{50, 70} nm` pitch toggle, moving `XZ/YZ` Z-cursor, `VFM_nnPU_L8` vs. `2D_slice_indep`), interactive 3D ribbon explorer, 2D TEM swipe-curtain comparisons (`A1` flood / `C3` dense-0 / `C2` `nnPU` / `113.7 nm` inserted gaps), metrology abstention & biological concordance panels, the **`41`-image/`100,284`-site Specimen Atlas + controlled ablations + `SAM 2.1` physics tab**, and a filterable Valency MCP provenance matrix. Serve locally with `python -m http.server -d submission/challenge_1_11/viewer 8080` or build a single-file offline copy with `--standalone`.
- **16:9 Motion Clips for Demo Recording ([`build_motion_assets.py`](submission/challenge_1_11/build_motion_assets.py)):** Deterministic generator for the animated `0031 → 0025` 3D SBF-SEM Z-flythrough and `A1 → C3 → C2` 2D TEM repair wipe clips (16:9 `1280×720` GIF + lossless PNG sequences rendered outside Git for video mastering).
- **Valency MCP Literature-to-Design Trace ([`VALENCY_MCP_TRACE.md`](submission/challenge_1_11/VALENCY_MCP_TRACE.md)):** Full `10`-paper Valency MCP `semantic_search_papers` record and `8`-row citation-to-design-to-outcome matrix.
- **Complementary Team Ablations ([`COMPLEMENTARY_ABLATIONS.md`](submission/challenge_1_11/COMPLEMENTARY_ABLATIONS.md)):** Cross-organ kidney negative controls (`ForkNet v5` zero-shot lung TEM `Dice <= 0.108`), non-vendored external backbone research ablations (`EM-DINO` external comparator only, excluded from MIT repo), and strictly separated **prompted** human-in-the-loop annotation-assist benchmarks (`ScribblePrompt-UNet` `0.7766` `erf` Dice, `11/11` gaps).

---

## Versions

- **`v1.0.0` (Public Challenge 1.11 Release — Clean-Room Export, Live HF Weights & Interactive QA Viewer):** Verified clean-room export (`164` exported + MIT `LICENSE` = `165` tracked, including the `41`-image atlas, zero-torch CLI, controlled ablations, and `SAM 2.1` comparator receipts; `0` export/git-history audit findings; `check-licences` `flagged=[]`), fail-closed clean-clone CPU `make replay` (`19` passed, `0` skipped in `2.87 s` [`< 3 s`]), `make test` (`96` passed, `1` shared Roadmap G skip; `test_1_11_public_replay.py` `7/7`, `0` skipped; `136/136` malformed-sidecar rejections), `23` MIT LoRA/decoder `.pt` checkpoints published & pinned on Hugging Face Hub (`W751747834/z2probe-mic3-lung-bm-weights @ b11ece69323fbf17e351803e62c1b19166245993`, separate from external Apache-2.0 `dinov2-base` and `sam2.1-hiera-small`), exact `2`-page paper + `113 s` storyboard/SRT suite, and 6-tab zero-CDN interactive QA viewer live on GitHub Pages.
- **Licence:** MIT (`Copyright (c) 2026 Okayama University`) for our original code, LoRA adapters, and decoder; `facebook/dinov2-base` and `facebook/sam2.1-hiera-small` remain Apache-2.0 (fetched, never bundled).
