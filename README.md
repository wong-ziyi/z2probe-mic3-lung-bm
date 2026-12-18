# Measuring the Human Alveolar Basement Membrane from Native Electron Micrographs

**Z² Probe** · Machine Learning for Microscopy Hackathon 3 (MLM3), Challenge 1.11

Tracing the lung basement membrane by hand is slow. We train models from a few brush strokes to produce pixel-level
masks. We then return to the raw electron micrograph to measure the dark band, trace continuity and pass doubtful
gaps to experts.

**Four facts** (one human lung specimen, `Os80_IIb`, development only; scores are agreement with rough brush strokes):

1. **Pixels, not masks.** On the same 24 TEM clusters, two models' binary mask widths barely agree (Lin CCC 0.023);
   their raw-pixel dark-band FWHM agrees closely (0.880 at a ±80 nm window, 0.582 at ±60 nm). This is agreement
   between models, not accuracy against physical thickness. (This cluster metric is a research result; the CLI
   reports per-site widths instead, see [What the CLI measures](#what-the-cli-measures).)
2. **Unknown is not background.** Air-only training floods the tissue (F1 at 50 nm 0.047). With unknown-aware
   labels and foundation backbones, TEM F1 goes from 0.135 (calibrated U-Net) to 0.852 (Model A, EM-DINO + LoRA)
   and 0.830 (Model B, DINOv2-base + nnPU), with 0% measured false positives on collagen; backbone, loss and
   ensembling differ between these methods, so no single change explains the gain.
3. **3D works slice by slice.** Volumetric 3D CNNs collapse to empty inner slices (F1 0.092 / 0.088); slice-wise
   Model A reaches 0.423 on slice 0031, and tiled SAM 2.1 keeps continuity IoU 0.545 on unlabelled slices.
4. **Gaps have two shapes.** The 147 interior TEM gaps include 24 sharp openings (median 477.6 nm) and 104 grazing
   fades (144.7 nm; p = 2.08 × 10⁻⁷); the other 19 sit next to junctions. One-slice 3D gaps: 70.4% (81/115) with SAM 2.1 and
   80.8% (168/208) with EM-DINO.

| | Link | Status |
| --- | --- | --- |
| Code (MIT) | [github.com/wong-ziyi/z2probe-mic3-lung-bm](https://github.com/wong-ziyi/z2probe-mic3-lung-bm) | live, v2.0.0 |
| Viewer, Predictions tab | [wong-ziyi.github.io/z2probe-mic3-lung-bm/#predictions](https://wong-ziyi.github.io/z2probe-mic3-lung-bm/#predictions) | live, v2.0.0 six-tab viewer |
| Model B adapters (MIT) | [huggingface.co/W751747834/z2probe-mic3-lung-bm-weights](https://huggingface.co/W751747834/z2probe-mic3-lung-bm-weights) | live, revision `b11ece69…` |
| Predictions section | [github.com/wong-ziyi/z2probe-mic3-lung-bm#predictions](https://github.com/wong-ziyi/z2probe-mic3-lung-bm#predictions) | live, this README |
| Model A adapters (15) | not linked | pending: not yet mapped to a public download; Model A cannot be run from public files today |
| Two-page summary | [summary_2page_public.pdf](https://github.com/wong-ziyi/z2probe-mic3-lung-bm/releases/download/v2.0.0/summary_2page_public.pdf) | live, v2.0.0 release asset |
| Two-minute video | not linked yet | pending upload |
| Earlier release | [v1.0.0](https://github.com/wong-ziyi/z2probe-mic3-lung-bm/releases/tag/v1.0.0) | kept unchanged as a fallback |

## Predictions

Run from a clean clone, on a CPU, offline:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"
make replay          # python scripts/bm_1_11_replay.py; never imports PyTorch
```

`make replay` checks the committed receipts, their SHA-256 sidecars and synthetic invariants (32 checks in under
4 s; the v1.0.0 release ran 19). It does not retrain, re-run GPU inference or test GPU parity.
The repository ships no raw cached logits: only archived metrics, their receipts and the viewer's qualitative outputs.

Open the six-tab viewer offline, no build step: open `submission/challenge_1_11/viewer/index.html` in a browser (it
starts on the Predictions tab, `#predictions`), or serve the folder with
`python -m http.server 8000 --directory submission/challenge_1_11/viewer` and open
`http://localhost:8000/#predictions`. The public site is deployed only by hand: after a person approves the release,
run **Actions > Viewer Pages > Run workflow** on `main` (`.github/workflows/pages_dashboard.yml`, `workflow_dispatch`
only); it checks every viewer file against its pinned SHA-256 before publishing.

Measure your own micrograph from logits you already have (CPU, zero PyTorch imports):

```bash
python scripts/bm_1_11_predict_morphometry.py --image frame.tif --px-nm 3.38 \
    --modality tem --logits frame_logits.npy --out out_frame/
python scripts/bm_1_11_predict_morphometry.py --image slices/ --px-nm 7.0 \
    --modality sbfsem --logits stack_logits.npy --out out_stack/
```

`--px-nm` is required: give the pixel size of your images (the challenge README gives 15.61 nm for its TEM and 7 nm
for its SBF-SEM; our development frames range from 2.55 to 25.73 nm per pixel). `--logits` takes a 2D `.npy`, an
`.npz` with `logit`, `logits`, `prob` or several `logit_*` members (their mean is used and their spread becomes the
uncertainty), a `(Z, H, W)` stack or a folder of per-slice files. Add `--probs-input` if the array holds
probabilities, `--threshold` to override the frozen logit cutoff (4.32604325 for TEM, 3.127776 for SBF-SEM).

Run Model B yourself (needs PyTorch and `transformers`, which are not in the core dependencies; `vfm_lora.py` loads
`facebook/dinov2-base` at revision `f9e44c81…` from the local Hugging Face cache only and downloads nothing):

```bash
pip install torch transformers huggingface_hub
python -c "from huggingface_hub import snapshot_download; snapshot_download('facebook/dinov2-base', revision='f9e44c814b77203eaa57a6bdbbd535f21ede1415')"
python scripts/fetch_artifacts.py --tier eval --dry-run   # print the plan; no network, nothing written
python scripts/fetch_artifacts.py --tier eval     # Model B adapters into artifacts/weights/, SHA-256 checked
python scripts/fetch_artifacts.py --tier eval --verify   # re-check the eval files on disk, no network
python scripts/bm_1_11_predict_morphometry.py --image frame.tif --px-nm 3.38 \
    --modality tem --checkpoint artifacts/weights/tem_c2_nnpu/ --out out_frame/
```

`fetch_artifacts.py` also has `--tier train|all` and writes below `artifacts/`. It places a copy of the backbone
under `artifacts/weights/external/dinov2-base/`, but `--checkpoint` still reads the backbone from the Hugging Face
cache, so that revision must be present there too.

**What actually runs where**

| Path | Supported | Needs |
| --- | --- | --- |
| `--logits` (TEM image or SBF-SEM slice folder) | yes, CPU | NumPy, SciPy, scikit-image |
| `--checkpoint` (file or folder of `.pt`) | yes, **Model B only** (DINOv2-base + MIT LoRA, `vfm_lora.py`) | PyTorch, `transformers`, the pinned backbone in the local Hugging Face cache, adapters from `fetch_artifacts.py` |
| Model A (EM-DINO + LoRA) | Python API only: `emdino_mit_loader.infer_full_logits_emdino`, then pass the logits to `--logits` | `omniem`, `monai`, the external base-weight file you fetch yourself, and the 15 Model A adapters, which are not yet publicly mapped |
| SAM 2.1 3D propagation, training, atlas and density-physics runs | research provenance only | the full GPU stack, the NOMAD micrographs and local caches; the cluster FWHM analysis scripts are not shipped, only their hashed receipts |

## What the CLI measures

**Outputs per image**

| File | Contents |
| --- | --- |
| `prob_map.png`, `prob_map.npz` | probability map (and the ensemble standard deviation when several members are given) |
| `morphometry.json` | pixel size and measurement tier; segmentation (threshold, mask area, centreline length); `tau_densa` and `tau_rail` aggregates with their status; `continuity` (`C_lo`, `C_hi`, gap counts by class, breaks per 10 µm); `dual_lamina_topology`; `ultrastructure_taxonomy`; `irregularity_triage_counts`; uncertainty; the claim ceiling |
| `sites.csv` | one row per site, every 10 nm of centreline, at most 1,500 per image (`--max-sites`): physical features (`tau_densa_nm`, `tau_rail_nm`, `flank_asymmetry_nm`, curvature, contrast, continuity run, lamina-rara shoulder contrast, paired-band proximity), biological tags (ultrastructure class, pairing) and `qa_` covariates, which never enter the physical features |
| `irregularities.json` | four buckets: imaging or grazing abstentions, sharp-flanked focal discontinuities, unresolved discontinuities, continuous irregularities; for a slice folder each discontinuity is also checked against the slices above and below |
| `qc_overlay.png` | mask and centreline over the image, for a visual check |
| `morphometry_stack.json` | slice-folder summary |

**Width.** At each site the CLI reads a 50 nm-wide intensity profile across the centreline. `tau_densa_nm` is the full
width at half depth of the dark dip below the local shoulder; `tau_rail_nm` is the outer crest-to-crest distance.
Headline aggregates use only sites with sharp ramps on both flanks. On our stained TEM no site qualified, so the
headline aggregate abstains and the unfiltered comparator (sharp plus grazing sites) is reported next to it. This is
**not** the cluster-level ±80 nm dark-band FWHM behind the 0.880 agreement result.

**Pixel-size tiers.** Up to 7.35 nm per pixel: widths, ultrastructure classes and pairing are reported. From 7.35 to
10 nm: widths are reported but flagged borderline. Above 10 nm: widths become empty (`abstained_low_mag_pitch`);
detection, continuity and coarse pairing stay.

**Paired laminae.** Along both normals of a site the mask is walked outwards; a site is `split_paired` when the ray
leaves its own band, crosses at least 30 nm of background and enters a second band whose centre lies 100–600 nm away.
Every other site is `fused_single`.

**Gaps and continuity.** Free centreline ends are paired across pieces, shortest first. Gaps of at least 25 nm (50 nm
in a secondary block) get exactly one class, in this order: field-of-view edge, artefact, grazing (a symmetric widening
blur at both ends), fade, candidate (sharp flanks and abrupt ends at both sides, wider than the blur limit) or
unresolved. Candidates, fades and unresolved gaps count as breaks. Continuity is an interval: `C_lo` = traced length /
evaluable length and `C_hi` adds grazing, fade and unresolved gap length; evaluable length excludes edge and artefact
gaps. Nothing is bridged silently. These CLI classes are not the research gap subtypes (sharp opening, grazing fade,
junction-adjacent) behind the 147-gap result.

## The argument in three questions

The profile and gap analyses in question 3 are an exploratory reanalysis of stored outputs; no new labels or training were used for them.

**1. What should a model learn when people paint only what they can see?** The basal lamina is a dark band whose look
depends on staining and preparation, and collagen and cell membranes look similar. Only 9 of 46 TEM images and 1 of 7
SBF-SEM slices carry strokes. By the team's summary of the annotators' reply (the e-mail itself was not re-checked),
strokes follow the identifiable lamina, stroke width approximates apparent width, and unpainted areas may still hold
faint membrane. With airspace as the only negative, nine U-Nets marked 67–75% of the image. The two models therefore
use different, team-set rules:

| Region | Model B (DINOv2-base + LoRA, nnPU) | Model A (EM-DINO + 24-block LoRA + decoder) |
| --- | --- | --- |
| Stroke core | positive (target half-width 15 nm; very thin strokes keep their skeleton) | width-limited positive core |
| Screened airspace ≥ 450 nm from any stroke | negative (rule-screened, not checked pixel by pixel) | negative |
| Other tissue | unlabelled; nnPU allows hidden positives | not penalised |
| Uncertain stroke rim | excluded from the nnPU terms | excluded |
| Loss | non-negative PU risk, area prior, contrast null | cross-entropy + Dice with a contrast regulariser |

The same EM-DINO backbone trained with nnPU scored alike (F1 at 50 nm 0.8526 vs 0.8525; decoy false positives 0.98% vs
0.74%), so backbone, loss and ensembling all changed together and no single change explains the gain. A separate
weak-background trial is reported apart from nnPU.

**2. Once the line is in the right place, can the mask give thickness?** Two centrelines can lie close while different
stroke widths lower mask overlap, so the main score is centreline F1: the harmonic mean of the share of each line
within 50 nm of the other, in nanometres per image. The 15 December validation plan fixed 50 nm as the main tolerance
and 25 nm as a stricter check, before the annotators' reply; the median raw stroke is about 86 nm wide, so its
half-width is of the same order. No record shows a single best tolerance or the human re-tracing error, and 50 nm is a
location tolerance, not a thickness or edge error. With that defined: F1 rises from 0.135 (calibrated orientation
U-Net) to 0.852 (Model A; 0.736 at 25 nm) and 0.830 (Model B; 0.696 at 25 nm). Mask widths then disagree (Lin CCC
0.023), while the raw-pixel dark-band FWHM agrees at 0.880 (±80 nm; 42.4% and 41.0% of profiles kept) and 0.582
(±60 nm). This supports repeatability on the selected profiles, not anatomical thickness.

**3. What do raw profiles and adjacent slices add?** *Post hoc, outside the pre-registered tests.* In an exploratory
analysis of this specimen, wider spacing between outer intensity peaks coincided with lower bright-shoulder contrast
in all 24 TEM field clusters and all seven SBF-SEM slices with both models. Both measures share the same grayscale
profile, so their association may partly reflect how they are measured.

| Spearman ρ, outer peak spacing vs bright-shoulder contrast (±80 nm, at most 1,500 sites per image; most images have fewer) | Model A | Model B |
| --- | --- | --- |
| TEM, median over 24 field clusters (negative in 24/24) | −0.373 | −0.359 |
| SBF-SEM, median over 7 slices (negative in 7/7) | −0.434 | −0.434 |
| SBF-SEM without slice 0031 (6 slices) | −0.433 | −0.426 |

Brush-drawn locations on the same images give the same direction (−0.318 over 8 TEM frames, 0/8 positive; −0.354 on
slice 0031), so the locator changes but the grayscale profile does not: this association on one specimen does not establish a
biological mechanism or a new anatomical structure. The aggregate numbers are in
[`morphology_evidence.json`](submission/challenge_1_11/morphology_evidence.json). On slice 0031, taking medians over non-overlapping 500 nm
segments (48 matched segments) cut the median absolute FWHM difference from the manual-location reading from 13.32 to
5.26 nm (Model A) and 10.88 to 3.93 nm (Model B); this describes how locators differ, not a thickness error. A
branch-density versus tortuosity link did not replicate across modalities.

Most candidate gaps appeared in only one slice (70.4%, 81/115, with SAM 2.1 and 80.8%, 168/208, with EM-DINO). Both
routes read the same volume, so they are not independent replicates. Reviewing adjacent slices can help experts
distinguish transient appearances from persistent candidates. One slice alone cannot tell us whether a gap is an
artefact or a real break, and persistence alone does not confirm a break. Earlier leads are kept: in 28 TEM frames,
trilaminar profiles measure narrower than single dark bands (−13.0 nm Model A; −8.1 nm Model B, less stable); in
SBF-SEM the sign held in 7/7 slices for Model A but only 3/7 for Model B; localised paired laminae within 600 nm are radius-sensitive (20.0% of single
sites move at 1,500 nm), and the human–model strata are summarised under Human–model discrepancy below.

**Experts in the loop.** A prototype lets an expert review a prediction against the raw image, correct it by erasing
false positives and painting misses, then resume training from the last weights (or roll back). No expert has used it
over several rounds, so its benefit for accuracy or time is untested.

## How it works

```mermaid
flowchart LR
    A["TEM / SBF-SEM micrograph<br/>native nm per pixel"] --> B["Model A<br/>EM-DINO + 24-block LoRA"]
    A --> C["Model B<br/>DINOv2-base + LoRA, nnPU loss"]
    B --> D["Probability map<br/>per-fold calibrated threshold"]
    C --> D
    D --> E["Midline scaffold<br/>(mask used only for location)"]
    E --> F["Raw-pixel normal profiles<br/>dark-dip width, contrast"]
    F --> G["Apparent width, gaps,<br/>model agreement (Lin CCC)"]
    D --> H["3D: slice-wise logits,<br/>tiled SAM 2.1 propagation"]
    H --> G
```

**Module and maths map** (`src/mic_agent/bm_1_11/`)

| Module | What it computes |
| --- | --- |
| `pu_loss.py` | Positives P = eroded brush core, negatives N = audited air ≥ 450 nm from any brush, U = unpainted tissue (never forced to 0), brush rim ignored. Non-negative PU risk: R = π_b·R_P⁺ + w_u·max(0, R_U⁻ − π_u·R_P⁻), w_u = (1 − π_b)/(1 − π_u), default π_u = 0.025; plus an area prior and a contrast-null term; per-fold calibration on each fold's own training logits. |
| `vfm_lora.py` | Model B: LoRA on q, k, v of all 12 DINOv2-base blocks, a multi-scale CNN stem and a 4-stage decoder; backbone from the local cache only. |
| `features_l1.py` | Structure-tensor and Hessian channels at physical scales on the native grid, with double-angle orientation; scales below the pixel limit are switched off, never upsampled. |
| `correspondence_audit.py` | Site profiles, `tau_densa` / `tau_rail`, the 7-class site and 6-class gap labels and the continuity interval used by the CLI. |
| `morphometry_cli.py` | The CLI: centreline, 10 nm site sampling, pixel-size tiers, paired-lamina topology, ultrastructure classes, irregularity triage, output files. |
| `bio_morph_dec41d.py`, `sbfsem_3d.py` | Dark-band FWHM along normals (150 nm half-window, `dark_band_fwhm_nm`), human–model concordance, 3D slice helpers and confounder-audited archetypes. |
| `e3_postproc.py` | Pitch routing: plain cutoff at ≤ 10 nm per pixel; above that, component hysteresis (keep a component of p ≥ 0.5 only if it holds p ≥ 0.85 and its skeleton is ≥ 150 nm). No closing, dilation or gap bridging. |
| `emdino_mit_loader.py` | Model A clean-room loader: rank-16 LoRA on the fused QKV of all 24 ViT-L blocks (α/r = 1), 4-stage decoder, logit = out₁ − out₀; checks the 104-key adapter schema and the base-file hash; imports only the standard library until called. |
| `atlas_m5b.py` | Read-ledger guard (reserved and fold-locked frames raise before a byte is read); PCA by SVD plus a full-covariance Gaussian mixture (K = 3–5 by BIC) on 7 standardised features; a pattern counts as weakly confounded only if Cramér's V < 0.25 and η² < 0.10 against imaging covariates. |

**Transfer recipe** (new tissue or microscope)

1. **Polarity.** The models and the width reader expect a dark band on a lighter background. Check the band median
   against the frame median before use (SBF-SEM slice 0031 matched TEM: frame median 132, band core 86); invert the
   image if the band is bright.
2. **Labels.** Paint a few strokes on the membrane and mark clear air at least 450 nm from any stroke; leave the rest
   unpainted. Fine-tune Model B with the nnPU loss. Set π_u to the expected membrane share of unpainted tissue; we
   used 0.025, chosen on development folds from {0.005, 0.025}. Calibrate the threshold per fold.
3. **Pixel size.** Pass the true pixel size; above 10 nm per pixel expect detection and continuity only.
4. **Widths.** Read widths from raw pixels and report agreement between two backbones before reading biology into
   any width. Expect many grazing abstentions on stained tissue; do not loosen the sharp-flank gate to get numbers.
5. **Patterns.** Before calling a cluster or principal component a pattern, test it against imaging covariates (pixel
   size, frame, intensity, orientation); ours failed this on 6/6 datasets.
6. **Gaps.** Count an interruption only if it persists across neighbouring slices.

## Scope and caveats

- One human lung specimen (`Os80_IIb`), development data only, grouped four-fold cross-validation on 8 TEM frames and
  one labelled SBF-SEM slice. Widths are apparent in-plane widths, not physical thickness. Nothing here shows disease
  effects or cross-organ transfer; kidney-trained tools (ForkNet v5, GBMSeg) transferred poorly to this lung.
- The SBF-SEM Z pitch (50 or 70 nm) is unresolved; 3D numbers are reported at both.
- An earlier five-width invariance check read the 8 reserved frames (11,543 sites, 0/8 eligible): unresolved. All later
  analyses read 0/8 reserved and 0/3 fold-locked frames.
- The Model A loader failed the strict GPU parity gate (< 1e-4): maximum difference 0.207 (bf16) and 0.239 (fp32),
  Pearson r ≥ 0.999966, 1 of 15 adapters tested; atlas numbers use cached logits.
- The TEM human–model discrepancy test is inconclusive (4 eligible frames per family). Window PCA failed confounder
  control on 6/6 datasets (cross-validated R² 0.19–0.85). The cyclic axial test is inconclusive (0/27, attainable floor
  0.143).

## Licences

| Component | Licence | Shipped |
| --- | --- | --- |
| Our code, clean-room loader, LoRA and decoder adapters | MIT | yes |
| `facebook/dinov2-base` (Model B backbone) | Apache-2.0 | fetched, pinned, never bundled |
| `facebook/sam2.1-hiera-small` | Apache-2.0 | fetched, pinned, never bundled |
| `omniem` package (Model A code) | MIT | not bundled; install separately |
| EM-DINO base-weight file (`backbone_emdino_v1.pt`) | file-specific terms unverified | 0 bytes bundled; you fetch it yourself |
| Micrographs `Os80_IIb` | CC BY 4.0, Charité – Universitätsmedizin Berlin and Humboldt-Universität zu Berlin, via [NOMAD](https://nomad.physik.hu-berlin.de/projects/NE1mfyAZTMGXYMzBg_bhCQ) | never redistributed in Git |

Model A's external base-weight file has unverified weight terms, and 0 bytes of it are bundled. Model B (Apache-2.0 DINOv2-base), SAM 2.1 and our MIT adapters form a fully permissive path.

<details>
<summary><b>Ablations and baselines (TEM, grouped four-fold cross-validation, 8 frames, 816 decoys, 32 inserted gaps)</b></summary>

| Method | F1 at 50 nm | clDice | Decoy FP % (collagen) | False-bridge rate (gaps evaluable / 32) |
| --- | --- | --- | --- | --- |
| Frangi ridge filter | 0.111 | 0.003 | 21.1 | 0.000 (1.0) |
| Random forest, air-only negatives | 0.049 | 0.059 | 99.8 | 0.938 (32.0) |
| U-Net, air-only negatives, p ≥ 0.5 | 0.047 | 0.048 | 99.7 | 0.865 (32.0) |
| Orientation U-Net, calibrated | 0.135 | 0.112 | 29.6 | 0.000 (7.0) |
| U-Net with nnPU loss | 0.303 | 0.211 | 4.98 | 0.000 (2.0) |
| DINOv2-LoRA, unpainted = background | 0.805 | 0.708 | 2.53 (3.88) | 0.018 (17.7) |
| Model B, DINOv2-base + nnPU | 0.830 | 0.733 | 0.20 (0.00) | 0.028 (20.3) |
| Model A, EM-DINO + LoRA (3 seeds) | 0.852 | 0.826 | 0.74 (0.00) | 0.038 (26.0) |

At a fixed p ≥ 0.5, the dense-background ablation leads F1 (0.786 vs 0.742), but at matched foreground Model B cuts
decoy false positives 11.2× and 2.7×. Low-magnification augmentation and fold-safe semi-supervision were tested and not
promoted. Sources: `bench/results/2026-12-16-1-11-rd-m2b-dec41a/`, `bench/results/2026-12-17-1-11-dec41f-emdino-v2/`.
</details>

<details>
<summary><b>Thresholds</b></summary>

- TEM: per-fold calibrated threshold from each fold's own training logits; the CLI default logit cutoff is 4.32604325
  (TEM) and 3.127776 (SBF-SEM); `--threshold` overrides it.
- Low magnification (> 10 nm per pixel): component hysteresis 0.5 / 0.85, minimum skeleton 150 nm.
- SBF-SEM slice 0031: fixed p ≥ 0.5 on a 1,008 nm guard-band split (Model A 0.423; train-half calibrated 0.412).
- Site cap per image 1,500 (`--max-sites`).
</details>

<details>
<summary><b>Human–model discrepancy</b></summary>

Eight out-of-fold TEM frames, 50 nm tolerance: 9,490 sites where human and both models agree, 1,110 where only the
models mark membrane, 807 where only the human does. Only four frames per family met the 20-site floor, so the
pre-registered test is inconclusive (0/6 Holm rejections). On SBF-SEM slice 0031 (descriptive, no p-values), the share
of paired-lamina sites is 34.9% where only the human painted, 5.0% where only the models marked and 1.9% where all
agree. Crops were drawn with a fixed seed, not hand-picked. Source: `bench/results/2026-12-17-1-11-dec41g-discrepancy/`.
</details>

<details>
<summary><b>Measurement controls</b></summary>

- Synthetic Gaussian bands (21 cases): FWHM error ≤ 0.482 nm.
- Four out-of-fold 3.38 nm-per-pixel frames, median absolute FWHM difference: downsampling alone (to 5.51 / 7.00 nm
  per pixel) 1.98 / 2.57 nm (0.83 / 1.36 nm on a fixed scaffold) vs downsampling plus 20–40 nm synthetic Gaussian
  blur 12.08–27.86 nm (9.43–28.46 nm fixed scaffold). Of 4,484 grazing sites, 2,151–2,618 survive rematching at 40 nm
  blur; 0 sharp dual-flank sites in any condition.
- Gap lengths: sharp vs grazing, Mann–Whitney p = 2.08 × 10⁻⁷ (24 vs 104 gaps, 735 random null gaps);
  3D one-slice transients 81/115 (SAM 2.1) and 168/208 (Model A).
- Sources: `bench/results/2026-12-18-1-11-m1-density-physics-receipts/`,
  `bench/results/2026-12-17-1-11-m1-closeout-receipts/`.
</details>

*Every number above is a development result on one specimen, read from the dated receipt folders named in the
sections.*
