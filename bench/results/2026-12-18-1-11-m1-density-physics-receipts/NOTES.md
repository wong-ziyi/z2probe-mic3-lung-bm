# DEC-41i: Mirrored Member #1 Density-Physics & SAM 2.1 Cycle Receipts (Challenge 1.11)

- **Decision:** `DEC-41i` (`2026-12-18` JST, additive pure-CPU receipt mirror; zero edits to `submission/challenge_1_11/*`, `v1.0.0`, or earlier frozen `bench/results/*` receipts).
- **Source commit:** `origin/member-1@ec81bee2ccd4996bb9a0d30972dbbbfa37038915` (encompassing `69537b812ad9b9b397203607a29025bc0e70d86e`), mirrored verbatim via `git show ec81bee:<path>` with `0` teammate Python code or unlicensed code copied per `L-2`: `12` mirrored CSV/JSON receipts (`32,018` bytes) plus `SHA256SUMS.txt` and `NOTES.md` (`14` files total).
- **Scope & Verification Limits (`R-2` / `R-5`):**
  - Offline CPU replay (`scripts/bm_1_11_replay.py`) verifies cryptographic `SHA256SUMS.txt` integrity across all `12` mirrored files, firewall isolation invariants, and key parsed numerical invariants. It does **not** re-execute Member #1's external GPU/CPU scripts (whose source scripts and external caches are not shipped in the MIT kit).
  - Every result is **development only, single specimen `Os80_IIb`** (no held-out or reserved generalization claims), under the `DEC-39` apparent 2D width ceiling, unresolved dual `{50, 70} nm` SBF-SEM Z-pitch, and `H1-2b = UNRESOLVED (0/8 reserved)`. Offline replay imports `0` Torch/Transformers/SAM2 modules.

## Firewall & Specimen Coverage (`density_geometry/firewall_audit.json`)

- **Isolation:** `n_reserved_frames_read = 0/8`, `n_fold_locked_read = 0/3`, `blocked_ids = ["03", "04", "05", "09", "19", "20", "25", "27", "30", "34", "36", "37"]` (zero reserved, fold-locked, or `Os80_IIb_05` frames).
- **Legal Dev Corpus:** `28` high-mag TEM frames (`24` clusters, exact match across `mask_sha256` deterministic hashes) and `7` SBF-SEM layers (`25`–`31`, with `5` interior plane triplets `z = 26`–`30` in `density_sbf_planes.csv` and `density_shared_agreement.csv`). Optical degradation (`bm_followup/emdino_lora_a1_cnull_summary.csv`) uses the `4` OOF `3.38 nm/px` dev frames (`n_total = 4,976` sites at native pitch) plus the `x < 2176` noise bank.

## Verified Key Findings

1. **Density-Physics Decoupling (`density_geometry/density_agreement.csv`, `TEM`, `scale_nm = 80`, `n_pairs = 24` clusters):**
   - Naive mask-area/length width (`mask_width_nm`) disagrees strongly between `EM-DINO` (`83.64 nm`) and `DINOv2-base` (`52.00 nm`), yielding Lin's CCC = `0.0228` (`0.023`).
   - Evaluating the raw dark-band cross-section directly on image pixels (`band_fwhm_nm`) restores dual-backbone agreement to Lin's CCC = `0.8798` (`0.880`; `29.57` vs `28.89 nm`, Spearman `0.870`), and relative integrated optical darkness (`integral_nm`) reaches Lin's CCC = `0.7836` (`0.784`; `20.47` vs `21.20 nm`, `flank_contrast` CCC = `0.7851`).
2. **Optical Degradation & Gaussian Phantom (`bm_followup/gaussian_phantom.csv` & `emdino_lora_a1_cnull_summary.csv`):**
   - Across `21` synthetic Gaussian FWHM rows (`tau in {40, 60, 80} nm`, `pitch in {3.38, 5.51, 7.0} nm/px`, `blur in {0, 20, 40} nm`), max absolute FWHM measurement error is `0.4811 nm` (`<= 0.482 nm`).
   - On `4` OOF `3.38 nm/px` dev frames, pure spatial downsampling (`blur_fwhm_nm = 0`, `noise = 0`) shifts matched apparent FWHM by `rematched_medae_nm = 1.98 nm` (`1.9761 nm` at `5.51 nm/px`) and `2.57 nm` (`2.5724 nm` at `7.0 nm/px`), compared with `12.08–27.86 nm` (`12.0772–27.8601 nm`) under `20–40 nm` Gaussian defocus blur.
3. **SAM 2.1 Round-Trip Cycle Test (`bm_followup/sam2_cycle_metrics.csv` & `sam2_cycle_brush_reference.csv`, return at `z = 31`, `ref = outbound`):**
   - Whole-frame return fidelity is `model` F1@50 = `0.6676` (`0.668`) / IoU = `0.4368` (`0.437`) vs manual `brush` F1@50 = `0.5112` (`0.511`) / IoU = `0.2341` (`0.234`; standalone cross-reference to `z = 31` manual brush F1@50 = `0.6057` initial -> `0.4109` return).
   - Upper-right long `arc` returns at `model` F1@50 = `0.9066` (`0.907`, IoU = `0.5350`, whereas manual `brush` has `reference_px = 0`), while the central high-curvature `turn` returns at `model` F1@50 = `0.1727` (`0.173`).

## Non-Confirmatory & Sensitive Metrics (Candid Scope, `R-5`)

- **Low/Moderate TEM Texture & Shape Agreement:** TEM `heterogeneity` (`scale_nm = 80`, `n_pairs = 23`) has Lin's CCC = `0.3232` (`0.323`), `interior_edge_r` (`n_pairs = 17`) CCC = `0.2814`, and 2D `tortuosity` (`n_pairs = 24`) CCC = `0.5373` (`0.537`).
- **Low SBF-SEM 3D Plane Tilt Agreement:** All-site SBF-SEM `tilt_deg` (`n_pairs = 5`) reaches Lin's CCC = `0.0682` (`0.068`) at `50 nm` and `0.0977` (`0.098`) at `70 nm` Z-pitch (`density_shared_agreement.csv` improves only to `0.2985` / `0.3162`; `plane_rms_nm` CCC = `0.2619` / `0.2996`, shared `0.1631` / `0.1563`).
- **Degradation Dual-Rail Abstention:** `n_dual == 0` (`M_dual = 0`) across all `9` rows of `emdino_lora_a1_cnull_summary.csv` (matching the TEM `M_dual = 0` regime observed in `DEC-41c.1` / `RD-M4`), so apparent-width sensitivity is evaluated on exploratory contours rather than sharp-flanked dual-rail sites.
- **Unconfirmed `arc` Identity & Low `turn` Cycle Return:** The upper-right long `arc` has `0` manual brush pixels (`brush,arc,31,outbound` `reference_px = 0`; `model,arc,31,brush` F1 = `0.0`), so its biological BM identity remains unconfirmed without expert ground truth; meanwhile central `turn` cycle return collapses (`model` F1 = `0.173`, `brush` F1 = `0.074`).
