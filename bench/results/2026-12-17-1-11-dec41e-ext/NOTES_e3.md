# DEC-41e v1.1 Phase C (`E3.0 -> E3.1 -> E3.2`): multi-scale, contrast-null and fold-safe teacher extension

- Date: 2026-12-17 (JST); generated 2026-12-17 05:22:58; base commit `e30e96ffcc3bc69a7c27cd7c092097504561b413`.
- Split: **dev (grouped 4-fold CV F0..F3 on the 8 reviewed TEM frames of one specimen, Os80_IIb; Os80_IIb_05 is excluded from training and fold calibration as detection stress and enters only the pre-registered promotion gate OR-clause [line 27; no arm passed])**.
- Status: **`CONTROLLED_ABLATION_NOT_PROMOTED`**; `promotion_gate_passed` = **False** (by step: {'E3.0': False, 'E3.1': False, 'E3.2': False}).
- Steps completed: ['E3.0', 'E3.1', 'E3.2']. Reserved frames read: **0**.
- Frozen baseline (read at run time from `bench/results/2026-12-16-1-11-rd-m2b-dec41a/summary_m2b.json`): per-seed `C2` at `fold_cal` CV F1@50 0.8303, `Os80_IIb_05` F1@50 0.4076; at `fixed_p05` 0.7421 / 0.4021.
- Licences: facebook/dinov2-base, Apache-2.0, pinned revision, local cache only; code MIT (original). original MIT code in mic_agent.bm_1_11 (e3_postproc, vfm_lora, pu_loss, eval_metrics, features_l1) and the frozen RD-M2b runner; no merge of another branch, no code copied from another branch; no EM-DINO, PFM D0, ultralytics, bm3d, timm, peft or sam2.
- Provenance: `launch_runner_equivalence` = **`UNVERIFIED`**. scripts/bm_1_11_e3_scale_b4b.py differs from its launch-time hash (06552c0af126658ded62846981338f8d634e3ef8e5e9dd25e98764851b988247 in runs/1_11_rd/dec41e_e3/launch_sources.json). No copy of the runner was kept in git or on disk when it was edited in place before e30e96ffcc3b (git holds only the committed file), so training, inference, calibration and scoring equivalence of scripts/bm_1_11_e3_scale_b4b.py between launch and commit is UNVERIFIED. The earlier statement that the edits were confined to report / --eval-only code is withdrawn as established provenance. Author-side evidence, not independently reviewed and not tracked: runs/1_11_rd/dec41e_e3/launch_snapshot/bm_1_11_e3_scale_b4b.launch.py was rebuilt in Round 2 by undoing the author's post-launch edits on the e30e96ffcc3b runner; its SHA-256 equals the launch hash. It does not change the UNVERIFIED status of this receipt. Still bit-identical to runs/1_11_rd/dec41e_e3/launch_sources.json: scripts/bm_1_11_m2b_dec41a.py, src/mic_agent/bm_1_11/pu_loss.py, src/mic_agent/bm_1_11/vfm_lora.py. src/mic_agent/bm_1_11/e3_postproc.py matched its launch-time hash (2186f2a99fc2c255aeeadb0c434d0f6a1e320528c638458c3f44c2697bb1f97e) at commit e30e96ffcc3b and was changed afterwards for the Round 2 CPU gate re-scoring (--eval-only); a syntax-tree comparison with the committed file shows the change is confined to evaluate_promotion_gate and the module docstring (git diff e30e96ffcc3b -- src/mic_agent/bm_1_11/e3_postproc.py). The Round 2 re-scoring ran with the sources hashed in steps[*].rescored_eval_only.sources_sha256; their difference from e30e96ffcc3b is inspectable with git diff.
- Blind review Round 1 (`runs/1_11_rd/reviews/dec41e_p1_e3_r1_gpt63.md`, commit `e30e96ffcc3b`): `VERDICT: REJECT` (2 MUST_FIX, 2 SHOULD_FIX; the reviewer confirmed the non-promotion verdict). Round 2 remediation (`c4f90893b98b`, CPU-only re-scoring of saved logits, 0.0 GPU-h; every Round 1 variant value reproduced exactly: **True** — E3.0: 432/432, E3.1: 432/432, E3.2: 432/432) was reviewed blind in Round 2 (`runs/1_11_rd/reviews/dec41e_p1_e3_r2_gpt63.md`, `gpt-6.3-astra`): **`VERDICT: APPROVE`** (`0 MUST_FIX`, `0 SHOULD_FIX`, `0 MINOR`; `launch_runner_equivalence` remains `UNVERIFIED`, overlapping execution disclosed, `DEC-41e.4`).

## Execution schedule (first runs; JST)

| step | started | finished | wall s | re-scored (CPU) |
|---|---|---|---|---|
| E3.0 | 2026-12-17 02:25:38 | 2026-12-17 02:38:50 | 792.7 | 2026-12-17 05:22:36 |
| E3.1 | 2026-12-17 02:38:11 | 2026-12-17 04:19:09 | 6058.3 | 2026-12-17 05:22:36 |
| E3.2 | 2026-12-17 02:39:29 | 2026-12-17 04:21:30 | 6121.0 | 2026-12-17 05:22:36 |

`strictly_sequential` = **False**; launch order E3.0, E3.1, E3.2 kept: True. Gap E3.0 finish -> E3.1 start: -39 s; gap E3.1 finish -> E3.2 start: -5980 s (negative = the later step started first). Overlap E3.1 with E3.2: 5980 s (99.7 min) on the shared GPU; E3.0 with E3.1: 39 s.
Deviation: DEC-41e.1 specifies E3.0 -> E3.1 -> E3.2 in strict sequence. The launch order was kept, but the steps did not complete one after another: a negative gap means the later step started before the earlier one finished, and E3.1 and E3.2 trained at the same time on the shared GPU.
Data dependency: none between E3.1 and E3.2: the E3.2 pseudo-labels come from the frozen C2 teacher statistics cached by E2 (fold_Fk_mean_p / fold_Fk_std_p), never from an E3.1 model; E3.0 only re-scores frozen C2 logits and feeds neither training step. GPU wall seconds per model are inflated by sharing; no step read another step's output, so no result depends on the order of completion.
Timestamps: started_jst = start of the step inside its process, after the shared frame / geometry set-up; finished_jst = end of its scoring; started_jst / finished_jst of each step record: the first run (training + inference + scoring; E3.0: CPU scoring); --eval-only re-scoring keeps them.

## Promotion gate (pre-registered, DEC-41e)

promotion_gate_passed = (CV F1@50 >= 0.825 AND distFP <= 0.50 % AND FBR <= 0.05 on >= 20 of 32 evaluable gaps) for BOTH the per-seed record (frozen evaluator: mean over the 3 seeds) AND the ens3 record, all at the zero-leakage fold_cal rule, AND zero single-seed bridging regression (every seed's own fold_cal FBR <= the same seed's FBR in the frozen baseline; a missing or unmatched seed fails), AND (Os80_IIb_05 F1@50 of the candidate >= frozen baseline + 0.05 OR CV F1@50 of the candidate >= frozen baseline + 0.015). Candidate = ens3 with the pitch-routed decision rule (plain cutoff at <= 10 nm/px, component hysteresis above). The frozen baseline is the per-seed fold_cal C2 record read from summary_m2b.json at run time. Requiring both records to clear the absolute bars is the strictest reading of the pre-registered text; fixed_p05 results are reported and never decide the gate.

Does the verdict depend on how the gate text is read? Under the most permissive reading (absolute F1 / distFP bars for ens3 only, improvement clause met by the best of the four variants; diagnostic only): E3.0 would pass = False (fails: ['ens3_fbr_on_ge_20_gaps', 'improvement_best_of_four_variants']); E3.1 would pass = False (fails: ['per_seed_fbr_on_ge_20_gaps', 'ens3_fbr_on_ge_20_gaps']); E3.2 would pass = False (fails: ['improvement_best_of_four_variants']).

## E3.0 (`C2_dinov2b_lora_nnPU`): `CONTROLLED_ABLATION_NOT_PROMOTED`

- Command: `~/.venvs/mic_toolcards/bin/python scripts/bm_1_11_e3_scale_b4b.py --step e30 --workers 56`
- Run status `COMPLETED`; seeds [42, 137, 2026]; GPU 0.000 h (this attempt, shared GPU); wall 792.7 s.
- Re-scored on CPU only (Round 2, 0.0 GPU-h, no training or inference): `~/.venvs/mic_toolcards/bin/python scripts/bm_1_11_e3_scale_b4b.py --step e30 --eval-only --workers 40`, 2026-12-17 04:48:31 -> 2026-12-17 05:22:36 JST (2045.1 s). The start / finish times, wall time, command and read ledger above are those of the first run and were kept.
- Per-seed parity with the committed summary: **True** (tolerance 0.00015); `fold_cal` rules equal the committed rules: True.
- `fold_cal` rules: {'137': {'F0': 'global@0.99', 'F1': 'global@0.99', 'F2': 'global@0.99', 'F3': 'global@0.99'}, '2026': {'F0': 'global@0.99', 'F1': 'global@0.99', 'F2': 'global@0.99', 'F3': 'global@0.99'}, '42': {'F0': 'global@0.97', 'F1': 'global@0.98', 'F2': 'global@0.98', 'F3': 'global@0.98'}}.

### E3.0 at `fold_cal` (dev CV, n = 8 frames; `Os80_IIb_05` separate)

| variant | CV F1@50 | clDice | FBR | evaluable gaps | distFP % | collagenFP % | 05 F1@50 | 05 clDice | 05 AUC | 05 fg frac |
|---|---|---|---|---|---|---|---|---|---|---|
| `per_seed_raw` | 0.8303 | 0.7334 | 0.0278 | 20.33/32 | 0.2042 | 0.0000 | 0.4076 | 0.2969 | 0.9536 | 0.00431 |
| `per_seed_hyst` | 0.8303 | 0.7334 | 0.0278 | 20.33/32 | 0.2042 | 0.0000 | 0.4201 | 0.4736 | 0.9546 | 0.02757 |
| `ens3_raw` | 0.8358 | 0.7296 | 0.0000 | 15.00/32 | 0.2451 | 0.0000 | 0.3872 | 0.2628 | 0.9646 | 0.00326 |
| `ens3_hyst` | 0.8358 | 0.7296 | 0.0000 | 15.00/32 | 0.2451 | 0.0000 | 0.4269 | 0.4841 | 0.9654 | 0.02889 |

Per seed (`per_seed_raw`): s137: F1 0.8281, clDice 0.7450, FBR 0.0833 on 24/32 gaps, distFP 0.2451 %, collagenFP 0.0000 %; s2026: F1 0.8355, clDice 0.7283, FBR 0.0000 on 19/32 gaps, distFP 0.1225 %, collagenFP 0.0000 %; s42: F1 0.8272, clDice 0.7269, FBR 0.0000 on 18/32 gaps, distFP 0.2451 %, collagenFP 0.0000 %.

`Os80_IIb_05` per seed, mean of the seed's 4 fold models (`per_seed_raw` | `per_seed_hyst`): s137: F1 0.4264 | 0.4139, clDice 0.3224 | 0.4639, AUC 0.9525 | 0.9535, fg frac 0.00493 | 0.02706; s2026: F1 0.3985 | 0.4297, clDice 0.2761 | 0.4826, AUC 0.9444 | 0.9453, fg frac 0.00349 | 0.02881; s42: F1 0.3979 | 0.4167, clDice 0.2924 | 0.4744, AUC 0.9639 | 0.9650, fg frac 0.00451 | 0.02684.

`Os80_IIb_05` per fold ensemble (`ens3_raw` | `ens3_hyst`): F0: F1 0.4002 | 0.4530, clDice 0.2705 | 0.5066, AUC 0.9746 | 0.9753, fg frac 0.00340 | 0.02826; F1: F1 0.3975 | 0.4246, clDice 0.2662 | 0.4863, AUC 0.9755 | 0.9761, fg frac 0.00280 | 0.03218; F2: F1 0.2847 | 0.4179, clDice 0.1594 | 0.4774, AUC 0.9379 | 0.9388, fg frac 0.00214 | 0.01949; F3: F1 0.4666 | 0.4122, clDice 0.3553 | 0.4661, AUC 0.9705 | 0.9713, fg frac 0.00470 | 0.03561. All 12 (fold, seed) records: `os80_iib_05.per_fold_replicate_records` in `summary_e3.json`.

### E3.0 at `fixed_p05` (dev CV, n = 8 frames; `Os80_IIb_05` separate)

| variant | CV F1@50 | clDice | FBR | evaluable gaps | distFP % | collagenFP % | 05 F1@50 | 05 clDice | 05 AUC | 05 fg frac |
|---|---|---|---|---|---|---|---|---|---|---|
| `per_seed_raw` | 0.7421 | 0.7336 | 0.0652 | 30.33/32 | 3.0637 | 1.5504 | 0.4021 | 0.4484 | 0.9546 | 0.02909 |
| `per_seed_hyst` | 0.7421 | 0.7336 | 0.0652 | 30.33/32 | 3.0637 | 1.5504 | 0.4201 | 0.4736 | 0.9546 | 0.02757 |
| `ens3_raw` | 0.7551 | 0.7496 | 0.0667 | 30.00/32 | 2.3284 | 0.0000 | 0.4037 | 0.4533 | 0.9653 | 0.03079 |
| `ens3_hyst` | 0.7551 | 0.7496 | 0.0667 | 30.00/32 | 2.3284 | 0.0000 | 0.4269 | 0.4841 | 0.9654 | 0.02889 |

Per seed (`per_seed_raw`): s137: F1 0.7427, clDice 0.7347, FBR 0.1290 on 31/32 gaps, distFP 2.8186 %, collagenFP 1.1628 %; s2026: F1 0.7158, clDice 0.7102, FBR 0.0333 on 30/32 gaps, distFP 3.4314 %, collagenFP 1.1628 %; s42: F1 0.7677, clDice 0.7558, FBR 0.0333 on 30/32 gaps, distFP 2.9412 %, collagenFP 2.3256 %.

`Os80_IIb_05` per seed, mean of the seed's 4 fold models (`per_seed_raw` | `per_seed_hyst`): s137: F1 0.3986 | 0.4139, clDice 0.4419 | 0.4639, AUC 0.9536 | 0.9535, fg frac 0.02841 | 0.02706; s2026: F1 0.4093 | 0.4297, clDice 0.4543 | 0.4826, AUC 0.9455 | 0.9453, fg frac 0.03047 | 0.02881; s42: F1 0.3985 | 0.4167, clDice 0.4489 | 0.4744, AUC 0.9647 | 0.9650, fg frac 0.02839 | 0.02684.

`Os80_IIb_05` per fold ensemble (`ens3_raw` | `ens3_hyst`): F0: F1 0.4279 | 0.4530, clDice 0.4732 | 0.5066, AUC 0.9752 | 0.9753, fg frac 0.03048 | 0.02826; F1: F1 0.3995 | 0.4246, clDice 0.4537 | 0.4863, AUC 0.9761 | 0.9761, fg frac 0.03454 | 0.03218; F2: F1 0.3908 | 0.4179, clDice 0.4433 | 0.4774, AUC 0.9385 | 0.9388, fg frac 0.02101 | 0.01949; F3: F1 0.3968 | 0.4122, clDice 0.4431 | 0.4661, AUC 0.9713 | 0.9713, fg frac 0.03714 | 0.03561. All 12 (fold, seed) records: `os80_iib_05.per_fold_replicate_records` in `summary_e3.json`.

**Gate (ens3_hyst at `fold_cal`): `promotion_gate_passed` = False** -> `CONTROLLED_ABLATION_NOT_PROMOTED`. Failed terms: ['ens3_gaps_evaluable_ge_20_of_32', 'improvement_det05_f1_gain_ge_0.05_or_cv_f1_gain_ge_0.015']. `Os80_IIb_05` F1 gain 0.0193 (needs >= 0.05), CV F1 gain 0.0055 (needs >= 0.015).

Single-seed bridging regression against the frozen baseline (gate term `per_seed_zero_bridging_regression`, `fold_cal`, each seed vs the same seed of frozen `C2`): **zero regression** -- s137: frozen 0.0833 -> this arm 0.0833 (delta 0.0000, no regression); s2026: frozen 0.0000 -> this arm 0.0000 (delta 0.0000, no regression); s42: frozen 0.0000 -> this arm 0.0000 (delta 0.0000, no regression). Secondary diagnostic only, not a gate term: every single seed FBR <= 0.05 = False (the frozen baseline itself has one seed above 0.05).

## E3.1 (`C2_ms_cnull`): `CONTROLLED_ABLATION_NOT_PROMOTED`

- Command: `~/.venvs/mic_toolcards/bin/python scripts/bm_1_11_e3_scale_b4b.py --step e31 --workers 40`
- Run status `COMPLETED`; seeds [42, 137, 2026]; GPU 1.391 h (this attempt, shared GPU); wall 6058.3 s.
- Re-scored on CPU only (Round 2, 0.0 GPU-h, no training or inference): `~/.venvs/mic_toolcards/bin/python scripts/bm_1_11_e3_scale_b4b.py --step e31 --eval-only --workers 40`, 2026-12-17 04:48:34 -> 2026-12-17 05:22:36 JST (2041.8 s). The start / finish times, wall time, command and read ledger above are those of the first run and were kept.
- Models: 12/12, 400 updates each; `pi_u` = 0.025; `--lowmag-prob` 0.5 over pitches [7.35, 12.13, 15.61, 19.98] nm/px; peak VRAM 2.85 GiB; BatchNorm freeze verified on 13 modules.
- `fold_cal` rules: {'137': {'F0': 'global@0.99', 'F1': 'global@0.99', 'F2': 'global@0.99', 'F3': 'global@0.99'}, '2026': {'F0': 'global@0.99', 'F1': 'global@0.99', 'F2': 'global@0.99', 'F3': 'global@0.99'}, '42': {'F0': 'global@0.97', 'F1': 'global@0.99', 'F2': 'global@0.98', 'F3': 'global@0.99'}}.

### E3.1 at `fold_cal` (dev CV, n = 8 frames; `Os80_IIb_05` separate)

| variant | CV F1@50 | clDice | FBR | evaluable gaps | distFP % | collagenFP % | 05 F1@50 | 05 clDice | 05 AUC | 05 fg frac |
|---|---|---|---|---|---|---|---|---|---|---|
| `per_seed_raw` | 0.8196 | 0.7291 | 0.0139 | 19.00/32 | 0.2859 | 0.0000 | 0.4260 | 0.3189 | 0.9573 | 0.00465 |
| `per_seed_hyst` | 0.8196 | 0.7291 | 0.0139 | 19.00/32 | 0.2859 | 0.0000 | 0.4451 | 0.4917 | 0.9583 | 0.02677 |
| `ens3_raw` | 0.8313 | 0.7303 | 0.0000 | 15.00/32 | 0.2451 | 0.0000 | 0.4132 | 0.2868 | 0.9663 | 0.00357 |
| `ens3_hyst` | 0.8313 | 0.7303 | 0.0000 | 15.00/32 | 0.2451 | 0.0000 | 0.4588 | 0.5099 | 0.9670 | 0.02749 |

Per seed (`per_seed_raw`): s137: F1 0.8083, clDice 0.7306, FBR 0.0417 on 24/32 gaps, distFP 0.2451 %, collagenFP 0.0000 %; s2026: F1 0.8289, clDice 0.7337, FBR 0.0000 on 17/32 gaps, distFP 0.2451 %, collagenFP 0.0000 %; s42: F1 0.8217, clDice 0.7229, FBR 0.0000 on 16/32 gaps, distFP 0.3676 %, collagenFP 0.0000 %.

`Os80_IIb_05` per seed, mean of the seed's 4 fold models (`per_seed_raw` | `per_seed_hyst`): s137: F1 0.4447 | 0.4395, clDice 0.3613 | 0.4842, AUC 0.9581 | 0.9592, fg frac 0.00588 | 0.02770; s2026: F1 0.4140 | 0.4529, clDice 0.2983 | 0.5008, AUC 0.9523 | 0.9531, fg frac 0.00402 | 0.02625; s42: F1 0.4193 | 0.4428, clDice 0.2972 | 0.4903, AUC 0.9616 | 0.9625, fg frac 0.00404 | 0.02637.

`Os80_IIb_05` per fold ensemble (`ens3_raw` | `ens3_hyst`): F0: F1 0.4269 | 0.4882, clDice 0.3076 | 0.5404, AUC 0.9743 | 0.9749, fg frac 0.00365 | 0.02454; F1: F1 0.4208 | 0.4676, clDice 0.2895 | 0.5194, AUC 0.9810 | 0.9814, fg frac 0.00312 | 0.03085; F2: F1 0.3193 | 0.4484, clDice 0.1843 | 0.4999, AUC 0.9355 | 0.9365, fg frac 0.00267 | 0.01935; F3: F1 0.4859 | 0.4309, clDice 0.3656 | 0.4799, AUC 0.9742 | 0.9751, fg frac 0.00481 | 0.03522. All 12 (fold, seed) records: `os80_iib_05.per_fold_replicate_records` in `summary_e3.json`.

### E3.1 at `fixed_p05` (dev CV, n = 8 frames; `Os80_IIb_05` separate)

| variant | CV F1@50 | clDice | FBR | evaluable gaps | distFP % | collagenFP % | 05 F1@50 | 05 clDice | 05 AUC | 05 fg frac |
|---|---|---|---|---|---|---|---|---|---|---|
| `per_seed_raw` | 0.7418 | 0.7343 | 0.0538 | 30.67/32 | 2.4101 | 0.3876 | 0.4263 | 0.4677 | 0.9582 | 0.02814 |
| `per_seed_hyst` | 0.7418 | 0.7343 | 0.0538 | 30.67/32 | 2.4101 | 0.3876 | 0.4451 | 0.4917 | 0.9583 | 0.02677 |
| `ens3_raw` | 0.7570 | 0.7515 | 0.0645 | 31.00/32 | 2.3284 | 0.0000 | 0.4247 | 0.4672 | 0.9669 | 0.02979 |
| `ens3_hyst` | 0.7570 | 0.7515 | 0.0645 | 31.00/32 | 2.3284 | 0.0000 | 0.4588 | 0.5099 | 0.9670 | 0.02749 |

Per seed (`per_seed_raw`): s137: F1 0.7150, clDice 0.7108, FBR 0.0968 on 31/32 gaps, distFP 2.5735 %, collagenFP 1.1628 %; s2026: F1 0.7462, clDice 0.7348, FBR 0.0000 on 30/32 gaps, distFP 2.6961 %, collagenFP 0.0000 %; s42: F1 0.7642, clDice 0.7572, FBR 0.0645 on 31/32 gaps, distFP 1.9608 %, collagenFP 0.0000 %.

`Os80_IIb_05` per seed, mean of the seed's 4 fold models (`per_seed_raw` | `per_seed_hyst`): s137: F1 0.4237 | 0.4395, clDice 0.4629 | 0.4842, AUC 0.9591 | 0.9592, fg frac 0.02887 | 0.02770; s2026: F1 0.4320 | 0.4529, clDice 0.4741 | 0.5008, AUC 0.9531 | 0.9531, fg frac 0.02778 | 0.02625; s42: F1 0.4231 | 0.4428, clDice 0.4660 | 0.4903, AUC 0.9623 | 0.9625, fg frac 0.02775 | 0.02637.

`Os80_IIb_05` per fold ensemble (`ens3_raw` | `ens3_hyst`): F0: F1 0.4533 | 0.4882, clDice 0.4940 | 0.5404, AUC 0.9749 | 0.9749, fg frac 0.02729 | 0.02454; F1: F1 0.4336 | 0.4676, clDice 0.4752 | 0.5194, AUC 0.9815 | 0.9814, fg frac 0.03333 | 0.03085; F2: F1 0.4069 | 0.4484, clDice 0.4521 | 0.4999, AUC 0.9362 | 0.9365, fg frac 0.02147 | 0.01935; F3: F1 0.4048 | 0.4309, clDice 0.4473 | 0.4799, AUC 0.9749 | 0.9751, fg frac 0.03706 | 0.03522. All 12 (fold, seed) records: `os80_iib_05.per_fold_replicate_records` in `summary_e3.json`.

**Gate (ens3_hyst at `fold_cal`): `promotion_gate_passed` = False** -> `CONTROLLED_ABLATION_NOT_PROMOTED`. Failed terms: ['per_seed_cv_f1_50nm_ge_0.825', 'per_seed_gaps_evaluable_ge_20_of_32', 'ens3_gaps_evaluable_ge_20_of_32']. `Os80_IIb_05` F1 gain 0.0512 (needs >= 0.05), CV F1 gain 0.0010 (needs >= 0.015).

Single-seed bridging regression against the frozen baseline (gate term `per_seed_zero_bridging_regression`, `fold_cal`, each seed vs the same seed of frozen `C2`): **zero regression** -- s137: frozen 0.0833 -> this arm 0.0417 (delta -0.0416, no regression); s2026: frozen 0.0000 -> this arm 0.0000 (delta 0.0000, no regression); s42: frozen 0.0000 -> this arm 0.0000 (delta 0.0000, no regression). Secondary diagnostic only, not a gate term: every single seed FBR <= 0.05 = True (the frozen baseline itself has one seed above 0.05).

## E3.2 (`C2_ms_B4b`): `CONTROLLED_ABLATION_NOT_PROMOTED`

- Command: `~/.venvs/mic_toolcards/bin/python scripts/bm_1_11_e3_scale_b4b.py --step e32 --workers 40`
- Run status `COMPLETED`; seeds [42, 137, 2026]; GPU 1.403 h (this attempt, shared GPU); wall 6121.0 s.
- Re-scored on CPU only (Round 2, 0.0 GPU-h, no training or inference): `~/.venvs/mic_toolcards/bin/python scripts/bm_1_11_e3_scale_b4b.py --step e32 --eval-only --workers 40`, 2026-12-17 04:48:29 -> 2026-12-17 05:22:36 JST (2046.3 s). The start / finish times, wall time, command and read ledger above are those of the first run and were kept.
- Models: 12/12, 400 updates each; `pi_u` = 0.025; `--lowmag-prob` 0.5 over pitches [7.35, 12.13, 15.61, 19.98] nm/px; peak VRAM 2.85 GiB; BatchNorm freeze verified on 13 modules.
- Fold-safe teacher keys: {'F0': ['fold_F0_mean_p', 'fold_F0_std_p'], 'F1': ['fold_F1_mean_p', 'fold_F1_std_p'], 'F2': ['fold_F2_mean_p', 'fold_F2_std_p'], 'F3': ['fold_F3_mean_p', 'fold_F3_std_p']}; pool frames per fold {'F0': 15, 'F1': 20, 'F2': 23, 'F3': 20} (with a pseudo core: {'F0': 15, 'F1': 20, 'F2': 23, 'F3': 20}); fold k uses the rd_m2_unlabelled_pool frames whose allocated_fold != k (the frozen split rule; semisup.fold_pseudo_frames): a subset of the 26 legal pool frames, never a fold-locked or reserved frame.
- `fold_cal` rules: {'137': {'F0': 'global@0.99', 'F1': 'global@0.99', 'F2': 'global@0.99', 'F3': 'global@0.99'}, '2026': {'F0': 'global@0.99', 'F1': 'global@0.99', 'F2': 'global@0.99', 'F3': 'global@0.99'}, '42': {'F0': 'global@0.99', 'F1': 'global@0.99', 'F2': 'global@0.99', 'F3': 'global@0.99'}}.

### E3.2 at `fold_cal` (dev CV, n = 8 frames; `Os80_IIb_05` separate)

| variant | CV F1@50 | clDice | FBR | evaluable gaps | distFP % | collagenFP % | 05 F1@50 | 05 clDice | 05 AUC | 05 fg frac |
|---|---|---|---|---|---|---|---|---|---|---|
| `per_seed_raw` | 0.8380 | 0.7395 | 0.0000 | 21.33/32 | 0.5719 | 0.0000 | 0.4291 | 0.2857 | 0.9608 | 0.00351 |
| `per_seed_hyst` | 0.8380 | 0.7395 | 0.0000 | 21.33/32 | 0.5719 | 0.0000 | 0.4420 | 0.4802 | 0.9618 | 0.02333 |
| `ens3_raw` | 0.8401 | 0.7305 | 0.0000 | 21.00/32 | 0.4902 | 0.0000 | 0.4162 | 0.2629 | 0.9684 | 0.00297 |
| `ens3_hyst` | 0.8401 | 0.7305 | 0.0000 | 21.00/32 | 0.4902 | 0.0000 | 0.4476 | 0.4888 | 0.9693 | 0.02373 |

Per seed (`per_seed_raw`): s137: F1 0.8313, clDice 0.7469, FBR 0.0000 on 24/32 gaps, distFP 0.7353 %, collagenFP 0.0000 %; s2026: F1 0.8458, clDice 0.7457, FBR 0.0000 on 22/32 gaps, distFP 0.4902 %, collagenFP 0.0000 %; s42: F1 0.8368, clDice 0.7259, FBR 0.0000 on 18/32 gaps, distFP 0.4902 %, collagenFP 0.0000 %.

`Os80_IIb_05` per seed, mean of the seed's 4 fold models (`per_seed_raw` | `per_seed_hyst`): s137: F1 0.4359 | 0.4406, clDice 0.3104 | 0.4756, AUC 0.9579 | 0.9591, fg frac 0.00405 | 0.02318; s2026: F1 0.4249 | 0.4488, clDice 0.2745 | 0.4881, AUC 0.9637 | 0.9647, fg frac 0.00330 | 0.02435; s42: F1 0.4267 | 0.4366, clDice 0.2722 | 0.4768, AUC 0.9608 | 0.9617, fg frac 0.00318 | 0.02245.

`Os80_IIb_05` per fold ensemble (`ens3_raw` | `ens3_hyst`): F0: F1 0.4197 | 0.4780, clDice 0.2574 | 0.5174, AUC 0.9669 | 0.9677, fg frac 0.00274 | 0.02204; F1: F1 0.4322 | 0.4402, clDice 0.2736 | 0.4853, AUC 0.9854 | 0.9861, fg frac 0.00272 | 0.02921; F2: F1 0.3287 | 0.4138, clDice 0.1837 | 0.4609, AUC 0.9440 | 0.9453, fg frac 0.00230 | 0.01784; F3: F1 0.4842 | 0.4584, clDice 0.3370 | 0.4915, AUC 0.9771 | 0.9782, fg frac 0.00411 | 0.02585. All 12 (fold, seed) records: `os80_iib_05.per_fold_replicate_records` in `summary_e3.json`.

### E3.2 at `fixed_p05` (dev CV, n = 8 frames; `Os80_IIb_05` separate)

| variant | CV F1@50 | clDice | FBR | evaluable gaps | distFP % | collagenFP % | 05 F1@50 | 05 clDice | 05 AUC | 05 fg frac |
|---|---|---|---|---|---|---|---|---|---|---|
| `per_seed_raw` | 0.7476 | 0.7336 | 0.0323 | 31.00/32 | 2.6961 | 1.1628 | 0.4204 | 0.4540 | 0.9617 | 0.02470 |
| `per_seed_hyst` | 0.7476 | 0.7336 | 0.0323 | 31.00/32 | 2.6961 | 1.1628 | 0.4420 | 0.4802 | 0.9618 | 0.02333 |
| `ens3_raw` | 0.7539 | 0.7420 | 0.0000 | 31.00/32 | 2.5735 | 0.0000 | 0.4219 | 0.4584 | 0.9691 | 0.02536 |
| `ens3_hyst` | 0.7539 | 0.7420 | 0.0000 | 31.00/32 | 2.5735 | 0.0000 | 0.4476 | 0.4888 | 0.9693 | 0.02373 |

Per seed (`per_seed_raw`): s137: F1 0.7498, clDice 0.7349, FBR 0.0323 on 31/32 gaps, distFP 2.9412 %, collagenFP 0.0000 %; s2026: F1 0.7273, clDice 0.7143, FBR 0.0645 on 31/32 gaps, distFP 2.8186 %, collagenFP 1.1628 %; s42: F1 0.7657, clDice 0.7515, FBR 0.0000 on 31/32 gaps, distFP 2.3284 %, collagenFP 2.3256 %.

`Os80_IIb_05` per seed, mean of the seed's 4 fold models (`per_seed_raw` | `per_seed_hyst`): s137: F1 0.4231 | 0.4406, clDice 0.4541 | 0.4756, AUC 0.9590 | 0.9591, fg frac 0.02434 | 0.02318; s2026: F1 0.4206 | 0.4488, clDice 0.4559 | 0.4881, AUC 0.9645 | 0.9647, fg frac 0.02604 | 0.02435; s42: F1 0.4176 | 0.4366, clDice 0.4519 | 0.4768, AUC 0.9617 | 0.9617, fg frac 0.02371 | 0.02245.

`Os80_IIb_05` per fold ensemble (`ens3_raw` | `ens3_hyst`): F0: F1 0.4545 | 0.4780, clDice 0.4889 | 0.5174, AUC 0.9676 | 0.9677, fg frac 0.02363 | 0.02204; F1: F1 0.4131 | 0.4402, clDice 0.4521 | 0.4853, AUC 0.9860 | 0.9861, fg frac 0.03099 | 0.02921; F2: F1 0.3829 | 0.4138, clDice 0.4257 | 0.4609, AUC 0.9449 | 0.9453, fg frac 0.01950 | 0.01784; F3: F1 0.4371 | 0.4584, clDice 0.4668 | 0.4915, AUC 0.9781 | 0.9782, fg frac 0.02731 | 0.02585. All 12 (fold, seed) records: `os80_iib_05.per_fold_replicate_records` in `summary_e3.json`.

**Gate (ens3_hyst at `fold_cal`): `promotion_gate_passed` = False** -> `CONTROLLED_ABLATION_NOT_PROMOTED`. Failed terms: ['per_seed_distractor_fp_pct_le_0.5', 'improvement_det05_f1_gain_ge_0.05_or_cv_f1_gain_ge_0.015']. `Os80_IIb_05` F1 gain 0.0400 (needs >= 0.05), CV F1 gain 0.0098 (needs >= 0.015).

Single-seed bridging regression against the frozen baseline (gate term `per_seed_zero_bridging_regression`, `fold_cal`, each seed vs the same seed of frozen `C2`): **zero regression** -- s137: frozen 0.0833 -> this arm 0.0000 (delta -0.0833, no regression); s2026: frozen 0.0000 -> this arm 0.0000 (delta 0.0000, no regression); s42: frozen 0.0000 -> this arm 0.0000 (delta 0.0000, no regression). Secondary diagnostic only, not a gate term: every single seed FBR <= 0.05 = True (the frozen baseline itself has one seed above 0.05).

## Compute and reads

- GPU ledger `runs/1_11_rd/dec41e_gpu_ledger.json`: E3 total 2.8698 GPU-h (wall time on a shared local RTX 3090; no Colab runtime). The frozen `runs/1_11_rd/gpu_budget_ledger.json` was not written.
- Protected paths clean after the run: True.
- Reserved frames `03, 04, 09, 25, 27, 30, 34, 36` and fold-locked frames `19, 20, 37`: never read (`n_reserved_frames_read` = 0).
- Local artefacts: `runs/1_11_rd/dec41e_e3/ (logits, checkpoints, full per-frame records; git-ignored)`.

## Caveats

- dev only: n = 8 reviewed TEM frames of one specimen (4 grouped folds); no held-out or reserved frame
- Os80_IIb_05 is a single 15.61 nm/px frame: its F1 is a detection-stress reading, not a population estimate
- the hysteresis rule (0.50 / 0.85 / 150 nm) was fixed in DEC-41e.1 before this run and was not tuned here
- GPU seconds are wall time on a GPU shared with another job and overstate dedicated-GPU cost
- E3.2: fold k trains on the pool frames the frozen split allocates to other folds (a subset of the 26), which is stricter than using all 26 for every fold
- ens3 at fold_cal uses the mean of the three seeds' probability cutoffs on the mean probability; it detects fewer of the 32 inserted-gap membranes before the edit, so its FBR rests on fewer evaluable gaps
- one training run per arm; seed-to-seed spread is the only variance estimate (no repeated runs)
- the three steps overlapped in time (execution_schedule); DEC-41e.1 specified strict sequence
- launch-time equivalence of the runner is UNVERIFIED (sources_changed_note)

## Not run / not verified

- No held-out, fresh or reserved frame was scored; every number above is dev.
- Launch-time equivalence of `scripts/bm_1_11_e3_scale_b4b.py` (training, inference, calibration, scoring): **`UNVERIFIED`**. No launch-time copy of the runner is tracked; the explanation that later edits touched report / `--eval-only` code only is not established provenance.
- Round 2 ran no training and no inference (0.0 GPU-h): only CPU re-scoring of the saved float32 logits.
- Blind review Round 2 (`RT-12`) closed on `c4f90893b98b` with **`VERDICT: APPROVE`** (`0 MUST_FIX`, `0 SHOULD_FIX`, `0 MINOR`; `runs/1_11_rd/reviews/dec41e_p1_e3_r2_gpt63.md`, `DEC-41e.4`; tracked `summary_e3.json` `blind_review.round2_review` remains `"not run yet"` because `summary_e3.json` is frozen byte-identical under `B-2`/`B-3`).
- No retraining with other seeds, other hysteresis thresholds or other pseudo-label cuts was run.
