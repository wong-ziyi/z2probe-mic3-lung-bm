# DEC-41e E4: SAM 2.1 zero-shot SBF-SEM propagation `0031 -> 0025` (full run, 2026-12-17 JST)

Additive comparator for the `"B5_SAM2": "SKIPPED_OPTIONAL"` record of RD-M3 Part B. `bench/results/2026-12-16-1-11-rd-m3-sbfsem/summary_m3.json` is untouched (SHA-256 `84510187...`). Source of every number below: `bench/results/2026-12-17-1-11-dec41e-ext/summary_e4_sam2.json`.

**Split and scope:** dev, one specimen stack (`Os80_IIb`, 7 SBF-SEM slices at 7.0 nm/px). Part B is a qualitative propagation QC. No labels exist on `0025..0030`, so the numbers measure Z-continuity, not segmentation accuracy. A copied mask scores 1.0 on every one of them.

## Model and licence

- `facebook/sam2.1-hiera-small` at revision `ee5bba1d82bb8749febdf90f45e84b687142ba03`, Apache-2.0; weights SHA-256 `0a4067b11ce1e23d5229203f11c718a823060d15a4b23fa2372a7d4b77cbbc60`.
- Loaded with `transformers` 5.27.1 `Sam2VideoModel` / `Sam2VideoProcessor` (torch 2.14.1+cu130, Tesla T4, float32). No `sam2` pip package, no `ultralytics`, no SAM 3. No SAM 2 weight was trained.
- Licence row in `submission/LICENSING.md`: present at scoring (file SHA-256 `16ea474fd64f92474585fd69098f62829434db0d834ba407bdb06c7a6706cf54`).
- Licence chronology (UNVERIFIED_SELF_REPORTED). R-5: for the Colab infer run the claim that this row existed before the first download is NOT machine-verified. submission/LICENSING.md was uncommitted at infer time and was not part of colab_payload.tar, and the infer stage of that script version did not check it. The ordering rests on the self-reported pre-registration note of the authoring session (a coordinator progress note recorded 2026-12-16T17:38:59Z, before the Colab runtime was created) and on that session's own account that the row was written before its first Hugging Face snapshot download. Verified here: the row is present at scoring, with the file SHA-256 recorded. stage_infer() now calls licensing_row_present() and stops before Sam2Backend / from_pretrained when the pinned Apache-2.0 row is absent; pack_colab_payload() ships submission/LICENSING.md so the same guard runs offline on a remote runtime.

## Arms (kept separate)

| Arm | `prompted` | SAM 2 prompt (on `0031` only) | prompt px |
| --- | --- | --- | --- |
| `B5_SAM2_prompted_0031brush` | `True` | human_0031_brush | 136179 |
| `B5_SAM2_chained_VFM0031` | `False` | VFM_nnPU_L8_0031_prediction | 283011 |

The chained arm uses no human brush at SAM 2 prompt time, but its prompt is the RD-M3 Part B VFM_nnPU_L8 prediction of 0031, and that model was trained on the 0031 brush (full-0031, in-sample). "Autonomous" therefore means no human prompt at inference, not label-free.

Propagation order `0031 -> 0030 -> 0029 -> 0028 -> 0027 -> 0026 -> 0025` (conditioning frame `0031` = temporal index 0). Outputs are put back in natural order `0025..0031` before scoring. Slice `0031` of each scored stack is the exact prompt.

## Internal resize disclosure

`Sam2VideoProcessor` resizes every frame to 1024 x 1024 px (bilinear, aspect ratio not preserved); the mask decoder answers on a 256 x 256 logit grid. The lamina densa is 30-70 nm wide.

| Strategy | input region (px) | nm per internal px (y, x) | nm per mask-logit cell (y, x) | lamina densa in logit cells | resampled |
| --- | --- | --- | --- | --- | --- |
| `tiled_native_1024_cc` (primary) | 1024 x 1024 | 7.0, 7.0 | 28.0, 28.0 | 1.07-2.5 | no |
| `tiled_native_1024_union` | 1024 x 1024 | 7.0, 7.0 | 28.0, 28.0 | 1.07-2.5 | no |
| `fullframe_1024_cc` | 4068 x 4638 | 27.809, 31.705 | 111.234, 126.82 | 0.24-0.55 | yes |

What reaches SAM 2: prompt area on the internal grid relative to the native prompt area, objects whose prompt vanishes in the processor's mask resize, the IoU of the SAM 2 conditioning-frame echo (256-grid) with the prompt, and the objects SAM 2 still scores as present on the last slice. Tiles overlap, so the counts of the tiled strategies are sums over tiles.

| Strategy | Arm | objects submitted | objects empty after resize | prompt area internal / native | echo IoU on `0031` | objects present at `0031` -> `0025` |
| --- | --- | --- | --- | --- | --- | --- |
| `tiled_native_1024_cc` | `B5_SAM2_prompted_0031brush` | 170 | 0 | 1.000 | 0.971 | 170 -> 127 |
| `tiled_native_1024_cc` | `B5_SAM2_chained_VFM0031` | 746 | 0 | 1.000 | 0.969 | 746 -> 357 |
| `tiled_native_1024_union` | `B5_SAM2_prompted_0031brush` | 48 | 0 | 1.000 | 0.971 | 48 -> 44 |
| `tiled_native_1024_union` | `B5_SAM2_chained_VFM0031` | 48 | 0 | 1.000 | 0.969 | 48 -> 44 |
| `fullframe_1024_cc` | `B5_SAM2_prompted_0031brush` | 25 | 0 | 1.003 | 0.055 | 25 -> 17 |
| `fullframe_1024_cc` | `B5_SAM2_chained_VFM0031` | 132 | 48 | 0.993 | 0.658 | 132 -> 71 |

## Frozen before the full run

- Primary strategy: `tiled_native_1024_cc`. tiled_native_1024_union keeps the tiles and the blend and changes the prompt granularity (one object per tile instead of one per connected component, hence fewer submitted objects). fullframe_1024_cc is a combined full-frame vs tiled comparison (simultaneously changing internal spatial resolution, spatial context, connected-component partitioning, overlap blending, and submitted object count; does not isolate resolution alone). Every variant is reported; none replaces the primary after the run.
- Round 2 (SF-1): only this description was reworded after the run; the strategies, the primary choice and every number are unchanged. The earlier text said that fullframe_1024_cc changes only the internal resolution, which overstated the isolation.
- Decision rule: mask = Hann-blended tile probability >= 0.5 (SAM 2 native mask threshold, logit 0.0); no threshold, prompt or tiling parameter is tuned on any Part B outcome.
- Object merge: per frame: max over the objects of the 256 x 256 mask-decoder logits (clamped to +-32), one bilinear upsampling by Sam2VideoProcessor.post_process_masks, then sigmoid.
- Tile blend: Hann-weighted mean of the tile probabilities over every covering tile (sbfsem_3d.hann2d); a tile without prompt pixels on 0031 has no SAM 2 object and contributes probability 0.
- Slice `0031`: slice 0031 (z = 6) of every scored stack is the exact prompt mask (the conditioning frame: SAM 2 copies a mask prompt on its frame); the SAM 2 echo of that frame is reported only as cond_frame_echo_iou.
- Shuffled-Z control: re-propagation on the shuffled-Z stack (sbfsem_3d.permute_z_order, seed 4111, 0031 kept at z = 6), scored in the shuffled stack order; SAM 2 is sequence-aware, so permuting the natural masks is reported only as a secondary diagnostic.
- RGB conversion: uint8 = rint(255 * (clip(z, -3, 3) + 3) / 6) of the Part B normalised aligned slice (z = (img - median) / (1.4826 MAD) per slice), replicated to 3 channels.

## Part B continuity panel (dev, qualitative; n = 1 stack of 7 slices)

| Arm | Strategy | inter-slice IoU | clF1@50 nm | persist >= 3 | shifted null | shuffled-Z IoU drop | shuffled-Z persist drop | drops cleanly | width 50 / 70 nm pitch (nm) | fg frac 0031 / min..max 0025-0030 | within 50 nm of 0031 copy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Registered-Copy` | (RD-M3, committed) | 1.000 | 1.000 | 1.000 | 0.0000 | n/a | n/a | n/a | 53.7 / 53.7 (n = 6897) | 0.0072 / 0.0072..0.0072 | 1.000 |
| `Registered-Copy_pred` | (RD-M3, committed) | 1.000 | 1.000 | 1.000 | 0.0000 | n/a | n/a | n/a | 57.4 / 57.4 (n = 10794) | 0.0150 / 0.0150..0.0150 | 1.000 |
| `2D_slice_indep` | (RD-M3, committed) | 0.147 | 0.362 | 0.118 | 0.0045 | n/a | n/a | n/a | 57.1 / 57.9 (n = 1202) | 0.0075 / 0.0011..0.0062 | 0.305 |
| `VFM_nnPU_L8` | (RD-M3, committed) | 0.365 | 0.764 | 0.609 | 0.0019 | 0.080 | 0.098 | yes | 56.0 / 57.3 (n = 6532) | 0.0150 / 0.0138..0.0166 | 0.556 |
| `B5_SAM2_prompted_0031brush` | `tiled_native_1024_cc` (primary) | 0.416 | 0.870 | 0.793 | 0.0001 | 0.102 | 0.171 | yes | 51.7 / 53.0 (n = 5653) | 0.0072 / 0.0089..0.0096 | 0.624 |
| `B5_SAM2_chained_VFM0031` | `tiled_native_1024_cc` (primary) | 0.524 | 0.872 | 0.849 | 0.0003 | 0.129 | 0.080 | yes | 55.5 / 56.7 (n = 9134) | 0.0150 / 0.0171..0.0180 | 0.629 |
| `B5_SAM2_prompted_0031brush` | `tiled_native_1024_union` | 0.362 | 0.803 | 0.574 | 0.0000 | 0.089 | 0.135 | yes | 51.7 / 52.8 (n = 4064) | 0.0072 / 0.0057..0.0071 | 0.632 |
| `B5_SAM2_chained_VFM0031` | `tiled_native_1024_union` | 0.484 | 0.844 | 0.713 | 0.0013 | 0.100 | 0.092 | yes | 55.8 / 56.9 (n = 7614) | 0.0150 / 0.0145..0.0159 | 0.612 |
| `B5_SAM2_prompted_0031brush` | `fullframe_1024_cc` | 0.498 | 0.854 | 0.717 | 0.0022 | 0.092 | 0.089 | yes | 54.6 / 54.9 (n = 5159) | 0.0072 / 0.0185..0.0231 | 0.562 |
| `B5_SAM2_chained_VFM0031` | `fullframe_1024_cc` | 0.507 | 0.842 | 0.767 | 0.0029 | 0.069 | 0.085 | yes | 56.8 / 57.1 (n = 8290) | 0.0150 / 0.0258..0.0388 | 0.656 |

The RD-M3 rows are quoted verbatim from `bench/results/2026-12-16-1-11-rd-m3-sbfsem/summary_m3.json`. Widths are the apparent 3D-normal width at persisting sites for both candidate Z pitches. DEC-39: apparent 3D-normal width on single specimen stack, diagnostic only, NOT physical truth; emitted for both candidate Z pitches (50 nm .nxs, 70 nm README), never one chosen silently.

Scorer parity (same saved RD-M3 logits, committed thresholds): headline numbers reproduce `summary_m3.json` exactly; every panel field equal: no (max absolute numeric difference 0.0001). `VFM_nnPU_L8`: 0 differing field(s); `2D_slice_indep`: 2 differing field(s). summary_m3.json stores each decision threshold rounded to 6 decimals while RD-M3 applied the unrounded quantile. The 1e-4 differences listed in differing_fields are consistent with the 6-decimal threshold rounding in summary_m3.json; exclusive causation was not re-tested against the unrounded threshold mask.

## Reading (descriptive, no new pass criterion)

- `B5_SAM2_prompted_0031brush` (`tiled_native_1024_cc`): inter-slice IoU 0.416 vs `VFM_nnPU_L8` 0.365 and `2D_slice_indep` 0.147; clF1@50 nm 0.870 vs 0.764; persist >= 3 0.793 vs 0.609. Foreground area on `0025..0030` is 1.23x to 1.33x the `0031` prompt area. Shuffled-Z continuity drops cleanly: yes.
- `B5_SAM2_chained_VFM0031` (`tiled_native_1024_cc`): inter-slice IoU 0.524 vs `VFM_nnPU_L8` 0.365 and `2D_slice_indep` 0.147; clF1@50 nm 0.872 vs 0.764; persist >= 3 0.849 vs 0.609. Foreground area on `0025..0030` is 1.14x to 1.20x the `0031` prompt area. Shuffled-Z continuity drops cleanly: yes.

Full frame (31.7 x 27.8 nm per internal pixel) against the native tiles. This is a combined full-frame vs tiled comparison (simultaneously changing internal spatial resolution, spatial context, connected-component partitioning, overlap blending, and submitted object count; does not isolate resolution alone):

- `B5_SAM2_prompted_0031brush`: the SAM 2 echo of the `0031` prompt keeps IoU 0.971 in the native tiles and 0.055 full-frame; the propagated masks cover 1.23x-1.33x the prompt area in the tiles and 2.57x-3.20x full-frame. The full-frame inter-slice IoU (0.498) comes with these wider masks, so it is not evidence of better tracking, and the difference cannot be attributed to resolution alone.
- `B5_SAM2_chained_VFM0031`: the SAM 2 echo of the `0031` prompt keeps IoU 0.969 in the native tiles and 0.658 full-frame; the propagated masks cover 1.14x-1.20x the prompt area in the tiles and 1.72x-2.58x full-frame. The full-frame inter-slice IoU (0.507) comes with these wider masks, so it is not evidence of better tracking, and the difference cannot be attributed to resolution alone.

Caveats:

- A copied mask scores 1.0 on every continuity number (Registered-Copy), so a higher continuity is not a better segmentation; SAM 2 is prompted with a 0031 mask and its memory favours staying on that mask.
- No labels exist on 0025..0030; none of these numbers is an accuracy.
- Inter-slice IoU and persistence rise with mask width and area: read them beside the foreground-fraction column (a mask that grows from slice to slice also scores higher).
- The chained arm uses no human brush at SAM 2 prompt time, but its prompt is the RD-M3 Part B VFM_nnPU_L8 prediction of 0031, and that model was trained on the 0031 brush (full-0031, in-sample). "Autonomous" therefore means no human prompt at inference, not label-free.
- The SAM 2 mask decoder answers on a 256 x 256 grid per 1024 px input: 28 nm per logit cell in the native tiles and about 127 x 111 nm per cell full-frame, against a 30-70 nm lamina densa.
- DEC-39: apparent 3D-normal width on single specimen stack, diagnostic only, NOT physical truth; emitted for both candidate Z pitches (50 nm .nxs, 70 nm README), never one chosen silently

## Isolation

- Frames read: 0025, 0026, 0027, 0028, 0029, 0030, 0031 (SBF-SEM only; payload SHA-256 verified for 7 of 7).
- `n_reserved_frames_read = 0`, `tem_frames_opened = []`, checked against 46 TEM ids and 8 reserved ids.

## Compute

- Tesla T4 (Google Colab T4 (session mic-u2-111-e4; colab/colab_dispatch.sh)): SAM 2 wall 3178.72 s = 0.883 GPU-h for the full run; 1.0022 GPU-h including the functional ROI smoke on the same runtime. The plan estimated about 0.4 GPU-h for E4, so the spend is above the estimate. Colab CU 0.99.
- Ledger: `runs/1_11_rd/dec41e_e4_gpu_ledger.json` (additive; the frozen ledgers are not written).

## Figures

Metadata-stripped PNGs in `runs/1_11_rd/dec41e_e4/figures` (git-ignored): `e4_xy_0025_chained.png`, `e4_xy_0025_prompted.png`, `e4_xy_0028_chained.png`, `e4_xy_0028_chained_strategy_compare.png`, `e4_xy_0028_prompted.png`, `e4_xy_0031_chained.png`, `e4_xy_0031_prompted.png`, `e4_xz_reslice_50nm.png`, `e4_xz_reslice_70nm.png`, `e4_yz_reslice_50nm.png`, `e4_yz_reslice_70nm.png`.

## Inference source against the committed script

- Infer stage ran `scripts/bm_1_11_e4_sam2_sbfsem.py` with SHA-256 `931ea3ca64e4d84d6d5279df33c46f34d3c4794efeaf0de26185391a09728a5a`: runs/1_11_rd/dec41e_e4/infer_script_931ea3ca.py (git-ignored), byte-identical to scripts/bm_1_11_e4_sam2_sbfsem.py inside the preserved runs/1_11_rd/dec41e_e4/colab_payload.tar.
- Score stage ran the script with SHA-256 `aa1cc342c4efe52b0e97bbdeb046612ab39e37d2d5916dcc984a962a773b8e3d`.
- Exact unified diff: `bench/results/2026-12-17-1-11-dec41e-ext/e4_infer_vs_score_diff.patch` (SHA-256 `c6d89f37911f3cb2c275faafb8bef049a0f5d35b7b9014214496b07931143aba`, 22 hunks, 39 changed line blocks).
- `n_changed_hunks_in_inference_functions = 0` over `load_sbf_inputs`, `build_vfm_prompt`, `arm_prompts`, `Sam2Backend`, `propagate_stack`, `masks_from_prob`; 0 over 23 helper functions and 25 frozen constants (source text and AST both compared).
- `stage_infer`: 0 deleted or replaced lines, 5 inserted lines (the licence guard and its manifest record).
- Other changed definitions (scoring, reporting, text): `PRE_REGISTRATION`, `build_reading`, `licensing_row_present`, `pack_colab_payload`, `parity_check`, `render_notes`, `stage_score`, `validate_summary_e4`, `write_ledger`.
- No inference function, helper or frozen constant differs between the executed infer script and the scoring script, so the Colab inference behaviour is unchanged. stage_infer differs only by inserted lines (the Round 2 licence guard and its manifest record). The other changes are the licence check and payload packing for future runs (licensing_row_present, pack_colab_payload), the PRE_REGISTRATION variants wording, and scoring / reporting code.

## Commands

Recorded with `shlex.join`; both pass `shlex.split` and `bash -n`.

```bash
python scripts/bm_1_11_e4_sam2_sbfsem.py --stage infer --data-root /content/e4/data --prompt-dir /content/e4/prompts --device cuda --allow-download --runs-dir /content/e4/out
python scripts/bm_1_11_e4_sam2_sbfsem.py --stage score --workers 12 --where 'Google Colab T4 (session mic-u2-111-e4; colab/colab_dispatch.sh)' --colab-cu 0.99
```

## Review

- Round 1: runs/1_11_rd/reviews/dec41e_p1_e4_r1_gpt63.md (REJECT; MF-1..MF-3, SF-1..SF-3).
- Round 2 close-out: CPU re-score only, 0.0 GPU-h, no Colab runtime; the masks, the infer manifest and every Part B number are those of the original run.
- Round 2 blind review (`RT-12`, `runs/1_11_rd/reviews/dec41e_p1_e4_r2_gpt63.md`, `gpt-6.3-astra`, commit `9abbc37`): **`VERDICT: APPROVE`** (`0 MUST_FIX`; original Colab licence chronology remains `UNVERIFIED_SELF_REPORTED` / `NOT machine-verified`, `DEC-41e.4`).

## Not run / not verified

- Repeats: SAM 2 inference uses no sampling; one run per arm and strategy. Run-to-run GPU floating-point variation was not measured.
- No protected split exists: the SBF-SEM stack has one labelled slice and is dev only.
- Other SAM 2 sizes (tiny / base+ / large), point or box prompts, and re-prompting on later slices were not run.
