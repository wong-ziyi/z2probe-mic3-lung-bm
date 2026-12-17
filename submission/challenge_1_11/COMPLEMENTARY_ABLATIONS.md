# Complementary Team Ablations: Cross-Organ Controls, External Backbones & Interactive Annotation Assist

**Project:** Z² Probe · 双Z探微 — MIC Hackathon 3, Challenge 1.11 (*AI-Powered Basement Membrane Segmentation and Quantification*)  
**Scope & separation notice:** All numbers below come from **dev-only** experiments on **one human lung specimen** (`Os80_IIb`, Charité – Universitätsmedizin Berlin & Humboldt-Universität zu Berlin, `CC-BY-4.0`) evaluated against **rough hand-painted brush strokes** (apparent 2D width only, never oblique-corrected physical thickness). Every table below is kept **strictly separate** from our shipped autonomous MIT / Apache-2.0 flagship (`C2`, grouped 4-fold TEM CV `F1@50 = 0.830`, `clDice = 0.733`):
1. **No unlicensed third-party weights or non-commercial dependencies** (`EM-DINO` Google Drive weights, `GBMSeg`, `BM3D`) are bundled, required, or redistributed in this MIT repository.
2. **Prompted / stroke-seeded interactive annotation-assist tools** (`ScribblePrompt`, `micro-SAM`, `SAM`) receive human trajectory prompts and are **never** compared head-to-head against autonomous unprompted detectors (`C2`).
3. **Rough-brush foreground Dice** on a `6`-train / `3`-val split is reported strictly as a secondary ablation diagnostic and is **not** comparable to centerline `F1@50` on grouped 4-fold CV.
4. **Source provenance:** All `results/<dir>/README.md` paths cited in the `Source` columns below reside on our team's private companion research branch (external research logs; **not** shipped in the public MIT export).

---

## 1. Cross-Organ Negative Controls (Why Kidney GBM Models Cannot Be Reused Off-the-Shelf)

Human glomerular basement membrane (GBM) in renal TEM is typically thicker (`~200–400 nm`) and morphologically distinct from thin fused human alveolar basal lamina (`~40–100 nm` apparent lamina densa width in `Os80_IIb`). Testing published renal GBM models directly on lung TEM confirmed zero-shot domain failure:

| External Comparator Model | Origin & Licence Status | Evaluation Setting (`Os80_IIb` Dev) | Diagnostic Rough-Brush Dice | Failure Mechanism | Source |
|---|---|---|---|---|---|
| **`ForkNet v5`** *(external comparator, kidney TEM)* | Reported MIT (`smerkd/forknetv5`, Najafian Lab `fpw-dl-v1`; external research comparator, not shipped; upstream licence not independently re-audited here) | Zero-shot inference on `Os80_IIb` lung TEM (`17`, `46`, `05`) | **`<= 0.108`** | Severe cross-organ domain shift; misses thin fused alveolar lamina densa and triggers false alveolar-wall activations. | `results/kidney_transfer_20261215/README.md` |
| **`GBMSeg`** *(external comparator, kidney 1-shot)* | Unverified / no explicit licence (strictly excluded from MIT repo) | Cross-organ lung transfer probe (`SnowRain510/GBMSeg`) | **`0.167`** *(swallows full epithelium)* | Absorbs entire alveolar epithelial layer rather than isolating the thin basal lamina. | `results/kidney_transfer_20261215/README.md` |

**Takeaway:** Off-the-shelf renal basement-membrane models fail on human alveolar TEM, justifying our dedicated lung-specific adaptation (`C2` on Apache-2.0 `dinov2-base` + pure-PyTorch MIT LoRA + stride `1/2/4` stem).

---

## 2. External Backbone & Auxiliary-Loss Ablations (Separate `6`-Train / `3`-Val Dev Diagnostic)

To evaluate whether domain-specific EM pretraining or auxiliary post-processing offered a shortcut over Apache-2.0 `dinov2-base`, our team ran paired multi-seed ablations (`3` seeds) on an internal `6`-train / `3`-val TEM split scored on rough-brush overlap diagnostics (ablation only, never our headline metric):

| External Comparator / Ablation | Licence Firewall Status | Paired Dev Diagnostic (`6`-Train / `3`-Val, Rough-Brush Dice) | Key Finding | Source |
|---|---|---|---|---|
| **`EM-DINO` ViT-L/14** *(external comparator, 2-layer -> 24-layer LoRA `lb24`)* | **External comparator only** (Google Drive weights lack an explicit verified licence; **strictly excluded** from MIT repo) | `0.5806 -> 0.6171` (`+0.0365`, `3/3` seeds positive; 3-seed ensemble `0.6260`) | Deep multi-layer LoRA adaptation strongly outperforms shallow head-only tuning on EM ViT backbones — motivating our full-depth LoRA + multi-scale stem design on permissive Apache-2.0 `dinov2-base` (`C2`). | `results/test_summary_20261216/README.md` |
| **Narrow weak-background band (`13.5 nm, fw = 0.6`)** | Research ablation | Restores `13.5–38.5 nm` rim FP to baseline (`0.2827` vs. `0.2829`); credible-zone `clDice = 0.7155` | Consistent with tight background weighting near rough brush boundaries reducing lateral spill, aligning with our `nnPU` `"unknown"`-tissue formulation. | `results/weakbg_tight_20261216/README.md` |
| **`soft-clDice` auxiliary loss (`L4`)** | Negative control ablation | **`−0.0416`** rough-brush Dice vs. baseline | Directly adding `soft-clDice` degraded overlap on sparse rough labels — kept out of our shipped `C2` objective. | `results/emdino_ignore_l4_steps_20261215/README.md` |
| **Extended `1600`-step schedule** | Negative control ablation | **`−0.0202`** rough-brush Dice vs. baseline | Over-training on 6 training frames degrades validation generalization, supporting early-stopped calibration. | `results/emdino_ignore_l4_steps_20261215/README.md` |
| **`BM3D` denoising pre-filter** | Non-commercial licence (**excluded** from MIT repo) | `+0.27 pp` on frame `17` / **`0.00`** change on frame `44` spill | Classical denoising did not fix lateral spread in this two-frame check, consistent with supervision semantics rather than raw pixel noise dominating lateral spill. | `results/test_summary_20261216/README.md` |

### 2.1 Same-Yardstick Triparty Supervision & Post-Processing Comparator (`Os80_IIb_46, 39, 05`, External Comparator Only)

To isolate which training and post-processing mechanisms generalize across magnification tiers (`3.38`, `5.51`, and `15.61 nm/px`), our team also evaluated external `EM-DINO` `lb24` (`6`-train / `3`-val split; external comparator only, never shipped) on the same `eval_metrics` pixel grid (`217` distractors and `8` inserted gaps on `Os80_IIb_46` + `Os80_IIb_39`). **`Os80_IIb_05` (`15.61 nm/px`) is strictly a detection-only low-magnification stress frame** (excluded from sub-lamina thickness estimation, distractor/gap evaluation, and the high-magnification specimen atlas). Because backbone (`EM-DINO` vs. Apache-2.0 `dinov2-base`), label preparation, and split (`6`-train / `3`-val vs. grouped 4-fold CV) differ, these rows are **not** head-to-head comparisons against shipped `C2`:

| External Comparator Arm / Rule | Low-Mag `05` `F1@50` (`15.61 nm/px`, detection-only) | `mean(46, 39)` `F1@50` / `clDice` | `46+39` Distractor / Collagen FP% | `46+39` `FBR` (`eval/8`) | Key Transferable Lesson for Permissive MIT `C2` | Source |
|---|---:|---|---:|---:|---|---|
| `A0` (`--lowmag-prob 0.5`, `p >= 0.5`) *(external comparator)* | `0.479` | `0.804 / 0.818` | `2.76% / 0.00%` | `0.000` (`4.3/8`) | Multi-scale degradation augmentation lifts low-mag detection without hurting high-mag. | `results/lowmag_ab_20261216/README.md` |
| `A0 + hysteresis` (`t_lo 0.50, t_hi 0.85, >=150 nm`) *(external comparator)* | **`0.506`** (`-151 nm` ASSD) | `0.808 / 0.826` | `2.61% / 0.00%` | `0.000` (`4.3/8`) | Component-only hysteresis (zero closing/bridging) cleanly boosts low-mag at `0` training cost. | `results/triparty_ablation_20261216/README.md` |
| `A1` (`+ phase-randomized contrast_null w=0.1`, `ens3 + hysteresis`) *(external comparator)* | **`0.534`** (`clDice 0.571`) | `0.811 / 0.831` *(1-seed+hyst)* | `2.61% / 0.00%` | `0.000` (`5.0/8`) | Strongest zero-bridging low-mag recipe across `3/3` seeds. | `results/triparty_ablation_20261216/README.md` |
| `A2` (`+ bg0 + area_prior` on `CE+Dice`, `p >= 0.5`) *(external comparator, negative control)* | `0.469` | `0.826 / 0.840` | `2.76% / 0.00%` | **`0.200`** *(3-seed mean; `3/14` pooled gap-seed evals across `3 × 8` gaps)* | **Warning:** single-seed gap bridging failure (`3/14` pooled gap-seed evals bridged); not safe single-seed. | `results/triparty_ablation_20261216/README.md` |
| `A3` (`combo all`, `ens3 p >= 0.5`) *(external comparator)* | `0.501` *(+hyst)* | **`0.840 / 0.854`** (`ASSD 124 nm`) | `2.76% / 0.00%` | `0.000` (`5.0/8`) | 3-seed ensembling eliminates single-seed bridging on this external split, though plasma-membrane distractor FP stays `2.76%` at fixed `p >= 0.5` (motivating fold-calibrated thresholding in our separate Apache-2.0 `C2` pipeline). | `results/triparty_ablation_20261216/README.md` |

---

## 3. Human-in-the-Loop Interactive Annotation Assist (Prompted — Strictly Separate from Autonomous `C2`)

Because manual brush tracing of basement membranes is rough and slow, we also benchmarked **prompted / stroke-seeded** interactive segmentation tools (`ScribblePrompt`, `micro-SAM`, `SAM`) fed with positive and negative prompts sampled along existing coarse trajectories. These tools **require human trajectory input** and serve as an **annotation-acceleration workflow** for future microscopist labelling (never an autonomous detector):

| Prompted Interactive Tool | Modality & Evaluation Crops (`Os80_IIb` Dev) | Prompted Overlap vs. Local Edge Reference (`erf` / Brush) | Internal Gap Audit (`Os80_IIb_17`, `11` manual gaps) | Practical Takeaway | Source |
|---|---|---|---|---|---|
| **`ScribblePrompt-UNet`** *(prompted, native `128×128` positive + negative scribbles)* | High-mag TEM (`Os80_IIb_17`, `B/J/F` windows) | **`0.7766`** (`+0.1665` vs. `micro-SAM`, `+0.3788` vs. `SAM`) | **`11 / 11` gaps connected, `0 / 11` flooding** | Strongest interactive human-in-the-loop refining draft when a microscopist supplies coarse positive/negative scribbles. | `results/scribbleprompt_trace_20261216/README.md` |
| **`micro-SAM` (`vit_b_em_organelles`)** *(prompted short narrow box)* | High-mag TEM (`Os80_IIb_17`, `B/J/F` windows) | `0.6101` | — | Useful EM-pretrained promptable baseline, outperformed by dual-scribble `ScribblePrompt-UNet` on thin curved membranes. | `results/microsam_trace_20261216/README.md` |
| **Generic `SAM`** *(prompted)* | High-mag TEM (`Os80_IIb_17`, `B/J/F` windows) | `0.3978` | — | Generic natural-image prompt segmentation struggles on low-contrast alveolar lamina densa. | `results/scribbleprompt_trace_20261216/README.md` |
| **`ScribblePrompt-SAM`** *(prompted short narrow box)* | 3D SBF-SEM (`0031`, `3` windows) | **`0.7780`** *(vs. `micro-SAM` `0.7166`)* | — | Promising interactive human-assist candidate for accelerating future multi-slice `0025–0030` SBF-SEM annotation. | `results/scribbleprompt_trace_20261216/README.md` |

**Important boundary:** All interactive results above are **prompted / stroke-seeded diagnostics** (the prompt originates from the manual trajectory itself). Autonomous unprompted deployment rests strictly on our MIT / Apache-2.0 models **`C2`** (2D TEM) and **`VFM_nnPU_L8`** (3D SBF-SEM).
