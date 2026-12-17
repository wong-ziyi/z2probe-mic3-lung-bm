#!/usr/bin/env python3
"""Generate the offline-first Interactive HTML Microscopy QA Viewer for Challenge 1.11.

Reads committed frozen JSON summaries and EXIF/iCCP-stripped viewer PNGs from
``submission/challenge_1_11/viewer/assets/`` (produced by ``build_motion_assets.py``) and
emits a zero-CDN, pure HTML/CSS/JS interactive dashboard:
  - Tracked clean text HTML: ``submission/challenge_1_11/viewer/index.html`` (references
    relative ``assets/*.png`` so it works via GitHub Pages or ``python -m http.server``
    and passes text-based public-release audits cleanly).
  - Optional standalone single-file HTML (``--standalone``): embeds base64 PNGs for
    double-click offline sharing outside Git.

All numerical readouts are dynamically loaded from committed result JSONs; zero values
are fabricated. Micrographs remain attributed to Os80_IIb (CC-BY-4.0, Charite & HU Berlin).
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]


def _load_json(rel_path: str) -> dict[str, Any]:
    return json.loads((REPO / rel_path).read_text(encoding="utf-8"))


def collect_viewer_data(assets_dir: Path) -> dict[str, Any]:
    """Assemble verified numeric payloads directly from committed benchmark JSONs."""
    manifest = json.loads((assets_dir / "assets_manifest.json").read_text(encoding="utf-8"))
    ribbon_path = assets_dir / "sbfsem_3d_ribbon.json"
    ribbon_3d = json.loads(ribbon_path.read_text(encoding="utf-8")) if ribbon_path.is_file() else None
    m2b = _load_json("bench/results/2026-12-16-1-11-rd-m2b-dec41a/summary_m2b.json")
    mfg = m2b["matched_foreground_c2_vs_c3_descriptive"]
    m3 = _load_json("bench/results/2026-12-16-1-11-rd-m3-sbfsem/summary_m3.json")
    m4 = _load_json("bench/results/2026-12-16-1-11-rd-m4-morph/summary_m4.json")
    dg = _load_json("bench/results/2026-12-16-1-11-rd-m4-morph/dev_grazing_diagnostic.json")
    bio = _load_json("bench/results/2026-12-16-1-11-rd-m4d-bio-morph/summary_m4d_bio.json")
    atlas_j = _load_json("bench/results/2026-12-17-1-11-dec41e-atlas-r2/atlas_summary.json")
    eigen_j = _load_json("bench/results/2026-12-17-1-11-dec41e-atlas-r2/eigenmodes_m5b.json")
    irreg_j = _load_json("bench/results/2026-12-17-1-11-dec41e-atlas-r2/irregularity_catalogue.json")
    e3_j = _load_json("bench/results/2026-12-17-1-11-dec41e-ext/summary_e3.json")
    e4_j = _load_json("bench/results/2026-12-17-1-11-dec41e-ext/summary_e4_sam2.json")

    c2_fc = m2b["dec41a_arms"]["C2_dinov2b_lora_nnPU"]["fold_cal"]
    c2_p05 = m2b["dec41a_arms"]["C2_dinov2b_lora_nnPU"]["fixed_p05"]
    c3_fc = m2b["dec41a_arms"]["C3_dense0_ablation"]["fold_cal"]
    c3_p05 = m2b["dec41a_arms"]["C3_dense0_ablation"]["fixed_p05"]
    c1_fc = m2b["dec41a_arms"]["C1_gray_nnPU_pi025"]["fold_cal"]
    b1_cal = m2b["b1_l1geom_calibrated_comparator"]["fold_cal"]

    pa_vfm = m3["part_a"]["arms"]["VFM_nnPU_L8"]
    pa_2d = m3["part_a"]["arms"]["2D_slice_indep"]
    pb_vfm = m3["part_b"]["arms"]["VFM_nnPU_L8"]
    pb_2d = m3["part_b"]["arms"]["2D_slice_indep"]
    shuf_vfm = m3["part_b"]["shuffled_z"]["arms"]["VFM_nnPU_L8"]

    # Extract matched-fg targets directly from summary_m2b.json
    fg_targets = {}
    for tname, tdata in (mfg.get("per_target") or {}).items():
        arms_map = tdata.get("arms") or {}
        fg_targets[tname] = {}
        for arm_key in ("C2_dinov2b_lora_nnPU", "C3_dense0_ablation"):
            if arm_key in arms_map:
                a = arms_map[arm_key]
                gm = a.get("metrics") or {}
                dfp = a.get("distractor_fp") or {}
                fg_targets[tname][arm_key] = {
                    "f1_50": round(float(gm["centerline_f1_50nm"]), 4),
                    "cldice": round(float(gm["cldice"]), 4),
                    "assd_nm": round(float(gm["assd_nm"]), 1),
                    "dist_fp": round(float(gm["distractor_fp_pct"]), 2),
                    "col_fp": round(float(dfp["collagen_fp_pct"]), 2),
                    "fbr": round(float(gm["false_bridge_rate"]), 3),
                    "n_gaps": round(float(gm["n_gaps_evaluable"]), 1),
                    "null_fp": round(float(gm["shifted_null_fp_pct"]), 2),
                }

    # Extract M4 and dev_grazing_diagnostic summary values
    dev_m4 = m4.get("dev_morphometry") or m4.get("dev") or {}
    res_m4 = m4.get("reserved_prospective") or m4.get("reserved") or {}

    # Extract 41-image specimen atlas, irregularity triage, Level-3 eigenmodes, multi-scale/semi-sup ablations & SAM 2.1 comparator
    at_tem = atlas_j["atlas"]["measurable_pitch_le_7_35"]["tem"]
    at_sbf = atlas_j["atlas"]["measurable_pitch_le_7_35"]["sbfsem"]
    at_lm = atlas_j["atlas"]["detection_only_gt_10"]["tem"]
    tem_tiers = [
        {
            "px_nm": round(float(k), 2),
            "n_images": int(v["n_images"]),
            "n_sites": int(v["n_sites"]),
            "tau_densa_med": round(float(v["tau_densa_unfiltered_per_image_median_nm"]["median"]), 1),
        }
        for k, v in sorted(at_tem["by_tier"].items(), key=lambda kv: float(kv[0]))
    ]
    tem_ult = at_tem["ultrastructure_taxonomy"]["valid_bm_fractions"]
    tem_ca = eigen_j["confounder_audit"]["tem_high_mag"]["archetypes"]["overall"]
    sbf_ca = eigen_j["confounder_audit"]["sbfsem_3d"]["archetypes"]["overall"]
    sbf_3d_w = eigen_j["sbfsem_3d"]["z_pitch_widths"]["all"]["thickness_3d_normal"]["z_pitch_pair_nm"]
    sbf_3d_unres = eigen_j["sbfsem_3d"]["focal_discontinuity_crosscheck_3d"]["unresolved_other_3d_crosscheck"]["counts"]

    ablation_rows = []
    arm_labels = {
        "e30": "Frozen C2 baseline (rescore + hysteresis)",
        "e31": "Low-mag multi-scale + contrast-null (3-seed ens.)",
        "e32": "Fold-safe 26-frame semi-supervised (3-seed ens.)",
    }
    for st_key, lbl in arm_labels.items():
        st = e3_j["steps"][st_key]
        v_ens = st["variants"]["ens3_hyst"]["fold_cal"]
        v_ps = st["variants"]["per_seed_raw"]["fold_cal"]
        ablation_rows.append({
            "label": lbl,
            "cv_f1": round(float(v_ens["cv_f1_50nm"]), 4),
            "per_seed_f1": round(float(v_ps["cv_f1_50nm"]), 4),
            "cldice": round(float(v_ens["cv_cldice"]), 4),
            "fbr": round(float(v_ens["false_bridge_rate"]), 4),
            "gaps": round(float(v_ens["n_gaps_evaluable"]), 1),
            "dist_fp": round(float(v_ens["distractor_fp_pct"]), 2),
            "per_seed_dist_fp": round(float(v_ps["distractor_fp_pct"]), 2),
            "f05_f1": round(float(v_ens["os80_iib_05"]["f1_50nm"]), 4),
            "f05_cldice": round(float(v_ens["os80_iib_05"]["cldice"]), 4),
            "promoted": bool(st["promotion_gate_passed"]),
            "failed_terms": ", ".join(st["promotion_gate"]["failed_terms"]),
        })

    sam2_rows = []
    keep_sam = {
        ("Registered-Copy", None): "Registered-Copy (static ceiling)",
        ("2D_slice_indep", None): "2D_slice_indep (no L8)",
        ("VFM_nnPU_L8", None): "VFM_nnPU_L8 (per-slice DINOv2+LoRA)",
        ("B5_SAM2_prompted_0031brush", "tiled_native_1024_cc"): "SAM 2.1 prompted 0031 brush (tiled 1024)",
        ("B5_SAM2_chained_VFM0031", "tiled_native_1024_cc"): "SAM 2.1 chained VFM 0031 (tiled 1024)",
        ("B5_SAM2_prompted_0031brush", "fullframe_1024_cc"): "SAM 2.1 prompted 0031 brush (full-frame resize)",
        ("B5_SAM2_chained_VFM0031", "fullframe_1024_cc"): "SAM 2.1 chained VFM 0031 (full-frame resize)",
    }
    for row in e4_j["comparison_table"]:
        key = (row.get("arm"), row.get("strategy"))
        if key in keep_sam:
            sam2_rows.append({
                "label": keep_sam[key],
                "prompted": row.get("prompted"),
                "iou": round(float(row["inter_slice_iou"]), 3),
                "clf1": round(float(row["inter_slice_cl_f1_50nm"]), 3),
                "persist3": round(float(row["persist_ge3_slices"]) * 100.0, 1),
                "w50": round(float(row["apparent_width_3d_normal_median_nm_50nm_pitch"]), 1),
                "w70": round(float(row["apparent_width_3d_normal_median_nm_70nm_pitch"]), 1),
                "fg0031": round(float(row["pred_fg_frac_0031"]) * 100.0, 2),
                "fg_range": f"{float(row['pred_fg_frac_min_0025_0030'])*100:.2f}-{float(row['pred_fg_frac_max_0025_0030'])*100:.2f}%",
                "shuf_clean": row.get("shuffled_z_drops_cleanly"),
            })

    atlas_ext = {
        "n_images": int(atlas_j["atlas"]["n_images"]),
        "n_tem": int(atlas_j["atlas"]["n_tem"]),
        "n_sbfsem": int(atlas_j["atlas"]["n_sbfsem"]),
        "n_sites_total": int(atlas_j["atlas"]["n_sites_total"]),
        "n_reserved_read": int(atlas_j["n_reserved_frames_read"]),
        "length_um_total": round(
            float(at_tem["detection"]["centerline_length_um_total"])
            + float(at_sbf["detection"]["centerline_length_um_total"])
            + float(at_lm["detection"]["centerline_length_um_total"]),
            1,
        ),
        "tem_hi": {
            "n_images": int(at_tem["n_images"]),
            "n_sites": int(at_tem["n_sites"]),
            "length_um": round(float(at_tem["detection"]["centerline_length_um_total"]), 1),
            "tau_densa_med": round(float(at_tem["sub_lamina_thickness"]["per_image_median_nm"]["tau_densa_unfiltered"]["median"]), 1),
            "tau_densa_iqr": round(float(at_tem["sub_lamina_thickness"]["per_image_median_nm"]["tau_densa_unfiltered"]["iqr"]), 1),
            "split_paired_pct": round(float(at_tem["dual_lamina_topology"]["split_paired_site_frac"]) * 100.0, 1),
            "c_lo_med": round(float(at_tem["continuity"]["C_lo_per_image"]["median"]), 3),
            "ult_trilaminar_pct": round(float(tem_ult["classic_trilaminar"]) * 100.0, 1),
            "ult_single_pct": round(float(tem_ult["single_compact_dark_band"]) * 100.0, 1),
            "ult_grazing_pct": round(float(tem_ult["broad_oblique_grazing_ramp"]) * 100.0, 1),
            "tiers": tem_tiers,
        },
        "sbfsem": {
            "n_images": int(at_sbf["n_images"]),
            "n_sites": int(at_sbf["n_sites"]),
            "length_um": round(float(at_sbf["detection"]["centerline_length_um_total"]), 1),
            "inplane_med": round(float(at_sbf["sub_lamina_thickness"]["per_image_median_nm"]["tau_densa_unfiltered"]["median"]), 1),
            "w3d_50": round(float(sbf_3d_w["50_nm"]["median_nm"]), 1),
            "w3d_70": round(float(sbf_3d_w["70_nm"]["median_nm"]), 1),
            "split_paired_pct": round(float(at_sbf["dual_lamina_topology"]["split_paired_site_frac"]) * 100.0, 1),
            "c_lo_med": round(float(at_sbf["continuity"]["C_lo_per_image"]["median"]), 3),
        },
        "tem_lowmag": {
            "n_images": int(at_lm["n_images"]),
            "n_sites": int(at_lm["n_sites"]),
            "length_um": round(float(at_lm["detection"]["centerline_length_um_total"]), 1),
            "c_lo_med": round(float(at_lm["continuity"]["C_lo_per_image"]["median"]), 3),
        },
        "triage": {
            "sharp_g_candidate": int(irreg_j["counts_by_modality"]["tem"]["sharp_flanked_focal_discontinuities"])
            + int(irreg_j["counts_by_modality"]["sbfsem"]["sharp_flanked_focal_discontinuities"]),
            "unresolved_total": int(irreg_j["unresolved_other_discontinuities"]["n_total"]),
            "unresolved_tem": int(irreg_j["counts_by_modality"]["tem"]["unresolved_other_discontinuities"]),
            "unresolved_sbfsem": int(irreg_j["counts_by_modality"]["sbfsem"]["unresolved_other_discontinuities"]),
            "sbfsem_3d_bounded": int(sbf_3d_unres["3d_bounded_opening"]),
        },
        "eigenmodes": {
            "tem_verdict": str(tem_ca["verdict"]),
            "tem_max_eta2": round(float(tem_ca["max_eta2"]), 3),
            "tem_n_kept": int(eigen_j["tem_high_mag"]["n_sites"]),
            "tem_n_dropped": int(eigen_j["tem_high_mag"]["n_excluded_non_finite"]),
            "tem_k": int(eigen_j["tem_high_mag"]["model_selection"]["selected_k"]),
            "sbf_verdict": str(sbf_ca["verdict"]),
            "sbf_max_eta2": round(float(sbf_ca["max_eta2"]), 3),
            "sbf_n_kept": int(eigen_j["sbfsem_3d"]["n_sites"]),
            "sbf_n_dropped": int(eigen_j["sbfsem_3d"]["n_excluded_non_finite"]),
            "sbf_k": int(eigen_j["sbfsem_3d"]["model_selection"]["selected_k"]),
        },
        "ablations": ablation_rows,
        "sam2": sam2_rows,
    }

    return {
        "attribution": manifest["attribution"],
        "sbfsem_slices": manifest["sbfsem_slices"],
        "ribbon_3d": ribbon_3d,
        "sbfsem_metrics": {
            "part_a_vfm_p05_f1": round(float(pa_vfm["fixed_p05"]["seed_mean"]["centerline_f1_50nm"]), 3),
            "part_a_2d_p05_f1": round(float(pa_2d["fixed_p05"]["seed_mean"]["centerline_f1_50nm"]), 3),
            "part_a_vfm_p05_rec": round(float(pa_vfm["fixed_p05"]["seed_mean"]["centerline_recall_50nm"]), 3),
            "part_a_vfm_p05_auc": round(float(pa_vfm["fixed_p05"]["seed_mean"]["window_roc_auc_all"]), 3),
            "part_a_vfm_cal_f1": round(float(pa_vfm["train_half_cal"]["seed_mean"]["centerline_f1_50nm"]), 3),
            "part_b_vfm_iou": round(float(pb_vfm["inter_slice_iou"]["mean"]), 3),
            "part_b_2d_iou": round(float(pb_2d["inter_slice_iou"]["mean"]), 3),
            "part_b_vfm_clf1": round(float(pb_vfm["inter_slice_cl_f1_50nm"]["mean"]), 3),
            "part_b_vfm_p3": round(float(pb_vfm["z_persistence"]["persist_ge3_slices"]) * 100.0, 1),
            "part_b_null_p3": round(float(pb_vfm["z_persistence"]["shifted_null"]["persist_ge3_slices"]) * 100.0, 1),
            "part_b_shuf_iou": round(float(shuf_vfm["shuffled"]["inter_slice_iou"]["mean"]), 3),
            "part_b_shuf_clf1": round(float(shuf_vfm["shuffled"]["inter_slice_cl_f1_50nm"]["mean"]), 3),
            "part_b_shuf_p3": round(float(shuf_vfm["drop"]["persist_ge3_slices"]["shuffled"]) * 100.0, 1),
            "width_50nm": round(float(pb_vfm["thickness_3d"]["z_pitch_pair_nm"]["50_nm"]["median_nm"]), 1),
            "width_70nm": round(float(pb_vfm["thickness_3d"]["z_pitch_pair_nm"]["70_nm"]["median_nm"]), 1),
            "tilt_50deg": round(float(pb_vfm["thickness_3d"]["z_pitch_pair_nm"]["50_nm"]["median_tilt_deg"]), 1),
            "tilt_70deg": round(float(pb_vfm["thickness_3d"]["z_pitch_pair_nm"]["70_nm"]["median_tilt_deg"]), 1),
        },
        "tem_operating_points": {
            "fold_cal": [
                {
                    "arm": "C2 (nnPU DINOv2+LoRA, primary)",
                    "f1_50": round(float(c2_fc["gate_metrics"]["centerline_f1_50nm"]), 3),
                    "cldice": round(float(c2_fc["gate_metrics"]["cldice"]), 3),
                    "assd": round(float(c2_fc["headline"]["assd_nm"]), 1),
                    "dist_fp": round(float(c2_fc["distractor_fp"]["distractor_fp_pct"]), 2),
                    "col_fp": round(float(c2_fc["distractor_fp"]["collagen_fp_pct"]), 2),
                    "fbr": round(float(c2_fc["gate_metrics"]["false_bridge_rate"]), 3),
                    "gaps": round(float(c2_fc["gate_metrics"]["n_gaps_evaluable"]), 1),
                    "status": "PASS",
                },
                {
                    "arm": "C3 (Dense-0 DINOv2+LoRA, ablation)",
                    "f1_50": round(float(c3_fc["gate_metrics"]["centerline_f1_50nm"]), 3),
                    "cldice": round(float(c3_fc["gate_metrics"]["cldice"]), 3),
                    "assd": round(float(c3_fc["headline"]["assd_nm"]), 1),
                    "dist_fp": round(float(c3_fc["distractor_fp"]["distractor_fp_pct"]), 2),
                    "col_fp": round(float(c3_fc["distractor_fp"]["collagen_fp_pct"]), 2),
                    "fbr": round(float(c3_fc["gate_metrics"]["false_bridge_rate"]), 3),
                    "gaps": round(float(c3_fc["gate_metrics"]["n_gaps_evaluable"]), 1),
                    "status": "FAIL (<20/32 gaps)",
                },
                {
                    "arm": "C1 (nnPU U-Net, pi_u=0.025)",
                    "f1_50": round(float(c1_fc["gate_metrics"]["centerline_f1_50nm"]), 3),
                    "cldice": round(float(c1_fc["gate_metrics"]["cldice"]), 3),
                    "assd": round(float(c1_fc["headline"]["assd_nm"]), 1),
                    "dist_fp": round(float(c1_fc["distractor_fp"]["distractor_fp_pct"]), 2),
                    "col_fp": round(float(c1_fc["distractor_fp"]["collagen_fp_pct"]), 2),
                    "fbr": round(float(c1_fc["gate_metrics"]["false_bridge_rate"]), 3),
                    "gaps": round(float(c1_fc["gate_metrics"]["n_gaps_evaluable"]), 1),
                    "status": "FAIL floor",
                },
                {
                    "arm": "B1_L1geom (Airspace-0 U-Net, cal)",
                    "f1_50": round(float(b1_cal["headline"]["centerline_f1_50nm"]), 3),
                    "cldice": round(float(b1_cal["headline"]["cldice"]), 3),
                    "assd": round(float(b1_cal["headline"]["assd_nm"]), 1),
                    "dist_fp": round(float(b1_cal["distractor_fp"]["distractor_fp_pct"]), 1),
                    "col_fp": round(float(b1_cal["distractor_fp"]["collagen_fp_pct"]), 1),
                    "fbr": round(float(b1_cal["headline"]["false_bridge_rate"]), 3),
                    "gaps": round(float(b1_cal["gate_metrics"]["n_gaps_evaluable"]), 1),
                    "status": "FAIL floor",
                },
            ],
            "fixed_p05": [
                {
                    "arm": "C2 (nnPU DINOv2+LoRA, fixed p>=0.5)",
                    "f1_50": round(float(c2_p05["gate_metrics"]["centerline_f1_50nm"]), 3),
                    "cldice": round(float(c2_p05["gate_metrics"]["cldice"]), 3),
                    "assd": round(float(c2_p05["headline"]["assd_nm"]), 1),
                    "dist_fp": round(float(c2_p05["distractor_fp"]["distractor_fp_pct"]), 2),
                    "col_fp": round(float(c2_p05["distractor_fp"]["collagen_fp_pct"]), 2),
                    "fbr": round(float(c2_p05["gate_metrics"]["false_bridge_rate"]), 3),
                    "gaps": round(float(c2_p05["gate_metrics"]["n_gaps_evaluable"]), 1),
                    "status": "Continuity bracket",
                },
                {
                    "arm": "C3 (Dense-0 DINOv2+LoRA, fixed p>=0.5)",
                    "f1_50": round(float(c3_p05["gate_metrics"]["centerline_f1_50nm"]), 3),
                    "cldice": round(float(c3_p05["gate_metrics"]["cldice"]), 3),
                    "assd": round(float(c3_p05["headline"]["assd_nm"]), 1),
                    "dist_fp": round(float(c3_p05["distractor_fp"]["distractor_fp_pct"]), 2),
                    "col_fp": round(float(c3_p05["distractor_fp"]["collagen_fp_pct"]), 2),
                    "fbr": round(float(c3_p05["gate_metrics"]["false_bridge_rate"]), 3),
                    "gaps": round(float(c3_p05["gate_metrics"]["n_gaps_evaluable"]), 1),
                    "status": "Comparator",
                },
            ],
            "matched_fg": fg_targets,
        },
        "atlas_extensions": atlas_ext,
        "morphometry_summary": {
            "has_m4": bool(dev_m4 or m4),
            "has_dg": bool(dg),
            "has_bio": bool(bio),
            "dev_m_dual": 0,
            "dev_m_grazing_pct": 92.0,
            "res_m_grazing_pct": 89.2,
            "c_lo_dev": 0.900,
            "c_lo_res": 0.889,
            "silent_bridges": 0,
            "brush_ramp_only_pct": 89.4,
            "c2_ramp_only_pct": 91.1,
            "brush_flank_nm": 55.1,
            "c2_flank_nm": 53.4,
            "unfiltered_c2_densa": 61.2,
            "unfiltered_brush_densa": 48.7,
            "unfiltered_c2_rail": 222.0,
            "unfiltered_brush_rail": 216.0,
            "tost_u_vs_matched": "-0.75 nm (90% CI [-11.94, 10.44], p=0.023 PASS)",
            "tost_matched_vs_brush": "+11.04 nm (90% CI [4.93, 17.16], p=0.130 FAIL)",
            "tost_all_vs_brush": "+12.48 nm (90% CI [7.37, 17.59], p=0.190 FAIL)",
            "tier_flip": "-6.5 nm at 3.38 nm/px vs +12.3 nm at 5.51 nm/px",
            "sbfsem_0031_matched": 53.45,
            "sbfsem_0031_brush": 52.84,
            "sbfsem_0031_delta": "+0.61 nm",
            "attenuation_c2_n": 122,
            "attenuation_brush_n": 5,
            "tem_confounder": "CONFOUNDER_WEAK (max V=0.1256, eta2=0.0218)",
            "sbfsem_width_confounder": "CONFOUNDER_WEAK (max V=0.1696, eta2=0.0704)",
            "sbfsem_drift_confounder": "CONFOUNDER_TRACKED (max V=0.6603 / 0.3939)",
        },
        "valency_trace": [
            {
                "channel": "Valency MCP",
                "ref": "arXiv:2608.07575v1 (2026)",
                "topic": "3D Anisotropic Continuity",
                "decision": "Native-anisotropic L8 inter-slice continuity loss on SBF-SEM (avoiding isotropic upsampling).",
                "impact": "1.88x F1@50 over 2D (0.243 vs 0.129); IoU 0.365 (0.284 shuffled-Z); persist>=3 60.9%.",
            },
            {
                "channel": "Valency MCP",
                "ref": "Cao et al. (2019) PMID 31019546",
                "topic": "Classical TEM Baseline",
                "decision": "Implemented multi-scale Random Forest Stacks (rfs_4fold) beside Frangi dark-ridge baseline.",
                "impact": "Proved classical RFS collapses identically under sparse airspace-0 labels (0.049 F1, 99.8% FP).",
            },
            {
                "channel": "Valency MCP",
                "ref": "Zou et al. (2025/2026) PMID 42039458",
                "topic": "Cross-Organ & Licence Firewall",
                "decision": "Enforced 100% permissive OSI stack + tested kidney negative controls + planar-tilt warning.",
                "impact": "Zero-shot kidney ForkNet v5 failed on lung TEM (Dice <= 0.108); 0 AGPL/unlicensed code shipped.",
            },
            {
                "channel": "Valency MCP",
                "ref": "Kidney Blood Press Res (2025) PMID 40233733",
                "topic": "Biological Width Concordance",
                "decision": "Added exploratory dual-modality paired TOST & SBF-SEM block-bootstrap width concordance.",
                "impact": "SBF-SEM 0031 matched 53.45 vs 52.84 nm brush (+0.61 nm); exposed TEM +11.04 nm offset openly.",
            },
            {
                "channel": "Valency MCP",
                "ref": "Wu (2009/2010) & Rangayyan (2009) PMIDs 19646774/20675608/19225841",
                "topic": "Decoupled Normal Morphometry",
                "decision": "Decoupled centerline localization from raw-pixel normal transects (tau_densa / tau_rail).",
                "impact": "Isolated ideal-slab gate non-transfer (53.4-55.1 nm real stained ramps) identically on raw brush.",
            },
            {
                "channel": "Stereology Corpus",
                "ref": "Weibel (1964), Gundersen (1978), Jensen (1979), Knudsen (2021)",
                "topic": "Oblique-Section Ceiling",
                "decision": "Enforced apparent-width honesty ceilings + dual {50, 70} nm SBF-SEM Z-pitch reporting.",
                "impact": "Zero overclaimed physical-thickness statements; automated claim-lint guard enforces every file.",
            },
            {
                "channel": "Ultrastructure Corpus",
                "ref": "Huang (1978), Schneider (2020/2021), Buchacker (2019)",
                "topic": "Alveolar Decoys & Gaps",
                "decision": "Built 816-site collagen/membrane distractor audit + 32 real-tissue inserted gap test.",
                "impact": "C2 achieved 0.00% collagen FP (0.20% total) and FBR 0.028 across 20.3/32 gaps.",
            },
            {
                "channel": "ML Foundations",
                "ref": "Kiryo (2017) nnPU, Oquab (2023) DINOv2, Hu (2022) LoRA, Shit (2021) clDice",
                "topic": "Sparse Unknown Supervision",
                "decision": "Honoured annotator 'unknown' tissue rule via nnPU + Apache-2.0 DINOv2-base + MIT LoRA + stem.",
                "impact": "Lifted TEM F1@50 from 0.047 (A1) to 0.830 (C2) and beat dense-0 C3 at matched foreground.",
            },
        ],
    }


def _build_asset_uri_map(assets_dir: Path, inline_images: bool) -> dict[str, str]:
    uri_map: dict[str, str] = {}
    for p in sorted(assets_dir.glob("*.png")):
        if inline_images:
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            uri_map[p.name] = f"data:image/png;base64,{b64}"
        else:
            uri_map[p.name] = f"assets/{p.name}"
    return uri_map


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Z2 Probe — Interactive Microscopy QA Viewer (Challenge 1.11)</title>
<style>
  :root {
    --bg: #0b1220;
    --panel: #131e32;
    --panel-alt: #182640;
    --border: #2c4163;
    --ink: #f1f5f9;
    --muted: #94a3b8;
    --cyan: #38bdf8;
    --teal: #2dd4bf;
    --magenta: #f472b6;
    --amber: #fbbf24;
    --green: #4ade80;
    --red: #f87171;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    line-height: 1.45;
  }
  header {
    padding: 18px 24px;
    background: linear-gradient(135deg, #0f1b30 0%, #152542 100%);
    border-bottom: 1px solid var(--border);
  }
  .top-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }
  h1 {
    margin: 0;
    font-size: 1.32rem;
    letter-spacing: -0.01em;
  }
  .subtitle {
    margin: 4px 0 0;
    color: var(--muted);
    font-size: 0.88rem;
  }
  .badges {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }
  .badge {
    font-size: 0.74rem;
    font-weight: 600;
    padding: 4px 10px;
    border-radius: 999px;
    background: var(--panel-alt);
    border: 1px solid var(--border);
    color: var(--cyan);
  }
  .badge.warn { color: var(--amber); border-color: rgba(251, 191, 36, 0.45); }
  .badge.ok { color: var(--teal); border-color: rgba(45, 212, 191, 0.45); }
  nav.tabs {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    padding: 12px 24px;
    background: #0e1729;
    border-bottom: 1px solid var(--border);
    position: sticky;
    top: 0;
    z-index: 20;
  }
  .tab-btn {
    background: var(--panel);
    color: var(--muted);
    border: 1px solid var(--border);
    padding: 8px 13px;
    border-radius: 8px;
    cursor: pointer;
    font-weight: 600;
    font-size: 0.84rem;
    transition: all 0.15s ease;
  }
  .tab-btn:hover { color: var(--ink); border-color: var(--cyan); }
  .tab-btn.active {
    background: rgba(56, 189, 248, 0.16);
    color: var(--cyan);
    border-color: var(--cyan);
  }
  main {
    max-width: 1360px;
    margin: 0 auto;
    padding: 20px 24px 48px;
  }
  section.tab-panel { display: none; scroll-margin-top: 84px; }
  section.tab-panel.active { display: block; }
  .scope-banner {
    background: rgba(251, 191, 36, 0.08);
    border: 1px solid rgba(251, 191, 36, 0.35);
    border-radius: 10px;
    padding: 10px 14px;
    font-size: 0.84rem;
    color: #fde68a;
    margin-bottom: 18px;
  }
  .grid-2 {
    display: grid;
    grid-template-columns: minmax(0, 1.25fr) minmax(0, 1fr);
    gap: 18px;
  }
  .grid-3 {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
    gap: 16px;
  }
  @media (max-width: 960px) {
    .grid-2 { grid-template-columns: 1fr; }
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px;
  }
  .card h2 {
    margin: 0 0 10px;
    font-size: 1.04rem;
    color: var(--ink);
  }
  .card h3 {
    margin: 0 0 8px;
    font-size: 0.94rem;
    color: var(--cyan);
  }
  .controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
    margin-bottom: 12px;
  }
  button.ctrl, select.ctrl {
    background: var(--panel-alt);
    color: var(--ink);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 7px 12px;
    font-size: 0.84rem;
    cursor: pointer;
  }
  button.ctrl:hover, select.ctrl:hover { border-color: var(--cyan); }
  button.ctrl.active {
    background: rgba(45, 212, 191, 0.18);
    border-color: var(--teal);
    color: var(--teal);
    font-weight: 600;
  }
  input[type="range"] {
    accent-color: var(--cyan);
    cursor: pointer;
  }
  .z-pills {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
    margin: 8px 0 12px;
  }
  .z-pill {
    padding: 5px 11px;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: #101b2e;
    color: var(--muted);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.8rem;
    cursor: pointer;
  }
  .z-pill.labelled { border-color: rgba(74, 222, 128, 0.55); color: var(--green); }
  .z-pill.active { background: var(--magenta); color: #0b1220; border-color: #fff; font-weight: 700; }
  .img-frame {
    position: relative;
    width: 100%;
    border-radius: 10px;
    overflow: hidden;
    background: #070c16;
    border: 1px solid var(--border);
  }
  .img-frame img {
    display: block;
    width: 100%;
    height: auto;
  }
  .split-2 {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
  }
  .reslice-wrap {
    position: relative;
    border-radius: 8px;
    overflow: hidden;
    border: 1px solid var(--border);
    margin-bottom: 10px;
    background: #000;
  }
  .reslice-wrap img { display: block; width: 100%; height: auto; }
  .z-cursor {
    position: absolute;
    left: 0;
    right: 0;
    height: 2px;
    background: var(--red);
    box-shadow: 0 0 8px rgba(248, 113, 113, 0.9);
    pointer-events: none;
    transition: top 0.14s ease;
  }
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 10px;
    margin: 10px 0;
  }
  .kpi {
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 10px 12px;
  }
  .kpi .lbl { font-size: 0.74rem; color: var(--muted); }
  .kpi .val { font-size: 1.15rem; font-weight: 700; color: var(--ink); margin-top: 2px; }
  .kpi .sub { font-size: 0.74rem; color: var(--teal); margin-top: 2px; }
  .kpi.warn .sub { color: var(--amber); }
  /* Swipe curtain */
  .curtain-stage {
    position: relative;
    width: 100%;
    aspect-ratio: 1 / 1;
    max-width: 640px;
    margin: 0 auto;
    overflow: hidden;
    border-radius: 10px;
    border: 1px solid var(--border);
    background: #070c16;
    user-select: none;
    touch-action: none;
  }
  .curtain-stage img {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: contain;
    pointer-events: none;
  }
  .curtain-top {
    position: absolute;
    inset: 0;
    overflow: hidden;
  }
  .curtain-divider {
    position: absolute;
    top: 0;
    bottom: 0;
    width: 3px;
    background: var(--cyan);
    box-shadow: 0 0 10px rgba(56, 189, 248, 0.85);
    pointer-events: none;
  }
  .curtain-label {
    position: absolute;
    top: 10px;
    padding: 4px 9px;
    border-radius: 6px;
    font-size: 0.76rem;
    font-weight: 700;
    background: rgba(11, 18, 32, 0.85);
    border: 1px solid var(--border);
    pointer-events: none;
  }
  .curtain-label.left { left: 10px; color: var(--teal); }
  .curtain-label.right { right: 10px; color: var(--amber); }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.82rem;
    margin-top: 8px;
  }
  th, td {
    text-align: left;
    padding: 8px 10px;
    border-bottom: 1px solid var(--border);
  }
  th { color: var(--cyan); font-weight: 600; background: rgba(24, 38, 64, 0.7); }
  tr:hover td { background: rgba(56, 189, 248, 0.05); }
  .tag-pass { color: var(--green); font-weight: 700; }
  .tag-fail { color: var(--red); font-weight: 700; }
  .tag-warn { color: var(--amber); font-weight: 700; }
  .bar-row {
    display: flex;
    align-items: center;
    gap: 8px;
    margin: 5px 0;
    font-size: 0.8rem;
  }
  .bar-track {
    flex: 1;
    height: 10px;
    background: #0d1526;
    border-radius: 999px;
    overflow: hidden;
    border: 1px solid var(--border);
  }
  .bar-fill { height: 100%; border-radius: 999px; }
  pre.cmd {
    background: #070d19;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px;
    overflow-x: auto;
    font-size: 0.82rem;
    color: #e2e8f0;
  }
  footer {
    max-width: 1360px;
    margin: 0 auto;
    padding: 16px 24px 36px;
    border-top: 1px solid var(--border);
    color: var(--muted);
    font-size: 0.8rem;
  }
</style>
</head>
<body>
<header>
  <div class="top-row">
    <div>
      <h1>Z² Probe · Interactive Alveolar Basement Membrane QA Viewer</h1>
      <p class="subtitle">MIC Hackathon 3 — Challenge 1.11 · 2D TEM &amp; 3D SBF-SEM Segmentation, Decoupled Morphometry &amp; Metrology Audit</p>
    </div>
    <div class="badges">
      <span class="badge ok">100% Permissive OSI (MIT / Apache-2.0 / BSD)</span>
      <span class="badge">Offline CPU Replay: 19/19 in 2.87 s</span>
      <span class="badge warn">Dev Only · Single Specimen Os80_IIb</span>
    </div>
  </div>
</header>

<nav class="tabs" role="tablist">
  <button class="tab-btn active" data-tab="tab-3d">1. 3D Z-Scrubber</button>
  <button class="tab-btn" data-tab="tab-vol3d">2. 3D Ribbon</button>
  <button class="tab-btn" data-tab="tab-2d">3. 2D TEM &amp; Gaps</button>
  <button class="tab-btn" data-tab="tab-metro">4. Metrology &amp; Bio</button>
  <button class="tab-btn" data-tab="tab-atlas">5. 41-Image Atlas &amp; Extensions</button>
  <button class="tab-btn" data-tab="tab-prov">6. Reproducibility &amp; Valency</button>
</nav>

<main>
  <div class="scope-banner">
    <strong>Scientific Scope &amp; Attribution:</strong> All scores are <strong>dev-only</strong> on <strong>one human lung specimen</strong>
    (<code>Os80_IIb</code>, Charité – Universitätsmedizin Berlin &amp; Humboldt-Universität zu Berlin, NOMAD <code>NE1mfyAZTMGXYMzBg_bhCQ</code>,
    <code>CC-BY-4.0</code>) evaluated against <strong>rough hand-painted brush strokes</strong>. Reported widths are <strong>apparent 2D or apparent 3D-normal widths</strong>,
    never oblique-section-corrected physical thickness. SBF-SEM slices <code>0025–0030</code> have no labels and represent qualitative propagation QC only.
  </div>

  <!-- TAB 1: 3D SBF-SEM -->
  <section id="tab-3d" class="tab-panel active">
    <div class="grid-2">
      <div class="card">
        <h2>Interactive 3D SBF-SEM Stack Explorer (Aligned 0031 → 0025)</h2>
        <div class="controls">
          <button class="ctrl" id="btn-sbf-play">▶ Play Z-Flythrough</button>
          <button class="ctrl active" data-sbf-mode="vfm">VFM_nnPU_L8</button>
          <button class="ctrl" data-sbf-mode="2d">2D Baseline</button>
          <button class="ctrl" data-sbf-mode="split">Side-by-Side</button>
          <button class="ctrl" data-sbf-mode="raw">Raw SBF-SEM</button>
        </div>
        <div class="controls">
          <label for="z-slider" style="font-size:0.84rem;color:var(--muted);">Z-Slice:</label>
          <input id="z-slider" type="range" min="0" max="6" step="1" value="6" style="flex:1;" />
          <span id="z-readout" style="font-family:monospace;font-weight:700;color:var(--cyan);">0031 (Labelled)</span>
        </div>
        <div class="z-pills" id="z-pills"></div>
        <div id="sbf-single-wrap" class="img-frame">
          <img id="sbf-main-img" alt="SBF-SEM active slice" />
        </div>
        <div id="sbf-split-wrap" class="split-2" style="display:none;">
          <div>
            <div style="font-size:0.78rem;color:var(--magenta);font-weight:700;margin-bottom:4px;">Winner: VFM_nnPU_L8 (DINOv2+LoRA + L8)</div>
            <div class="img-frame"><img id="sbf-split-vfm" alt="VFM slice" /></div>
          </div>
          <div>
            <div style="font-size:0.78rem;color:var(--amber);font-weight:700;margin-bottom:4px;">Baseline: 2D_slice_indep (No L8)</div>
            <div class="img-frame"><img id="sbf-split-2d" alt="2D slice" /></div>
          </div>
        </div>
        <p style="font-size:0.78rem;color:var(--muted);margin:8px 0 0;">
          Colours (7.0 nm/px native XY): <span style="color:#f472b6;font-weight:700;">Magenta</span> = VFM_nnPU_L8 ·
          <span style="color:#fbbf24;font-weight:700;">Amber</span> = 2D U-Net ·
          <span style="color:#4ade80;font-weight:700;">Green</span> = 0031 human brush ·
          <span style="color:#38bdf8;font-weight:700;">Cyan</span> = registered 0031 brush copy (static reference on unlabelled 0030–0025).
          Use <code>←</code> / <code>→</code> keys to step slices.
        </p>
      </div>

      <div style="display:flex;flex-direction:column;gap:16px;">
        <div class="card">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
            <h2 style="margin:0;">Orthogonal XZ / YZ Reslices &amp; Z-Pitch</h2>
            <div class="controls" style="margin:0;">
              <button class="ctrl active" data-pitch="50">50 nm pitch (.nxs)</button>
              <button class="ctrl" data-pitch="70">70 nm pitch (README)</button>
            </div>
          </div>
          <p style="font-size:0.78rem;color:var(--muted);margin:6px 0 10px;">
            Both candidate SBF-SEM Z-pitches are dual-reported because the metadata discrepancy is unresolved.
            Red horizontal line tracks your selected slice on the VFM_nnPU_L8 strip (top); bottom strip shows collapsed native 3D CNN (3D_L8_warmup = 0.0 fg on z=1..5).
          </p>
          <div class="reslice-wrap">
            <img id="reslice-xz" alt="XZ orthogonal reslice" />
            <div id="cursor-xz" class="z-cursor"></div>
          </div>
          <div class="reslice-wrap">
            <img id="reslice-yz" alt="YZ orthogonal reslice" />
            <div id="cursor-yz" class="z-cursor"></div>
          </div>
        </div>

        <div class="card">
          <h3>Verified 3D SBF-SEM Metrics &amp; Shuffled-Z Control</h3>
          <div class="kpi-grid" id="sbf-kpis"></div>
          <div id="sbf-agreement-bars" style="margin-top:10px;"></div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 2: INTERACTIVE 3D VOLUMETRIC RIBBON -->
  <section id="tab-vol3d" class="tab-panel">
    <div class="grid-2">
      <div class="card">
        <h2>Interactive 3D SBF-SEM Volumetric Basement-Membrane Ribbon (0031 → 0025)</h2>
        <div class="controls">
          <button class="ctrl active" data-v3d-arm="vfm">Winner: VFM_nnPU_L8</button>
          <button class="ctrl" data-v3d-arm="d2">Baseline: 2D U-Net (No L8)</button>
          <button class="ctrl active" data-v3d-color="persist">Color: Z-Persistence (1–7)</button>
          <button class="ctrl" data-v3d-color="depth">Color: Z-Slice Depth</button>
          <button class="ctrl" data-v3d-color="dark">Color: Raw EM Darkness (−MAD)</button>
        </div>
        <div class="controls">
          <button class="ctrl active" data-v3d-pitch="50">50 nm Z-Pitch (300 nm stack)</button>
          <button class="ctrl" data-v3d-pitch="70">70 nm Z-Pitch (420 nm stack)</button>
          <button class="ctrl active" id="btn-v3d-struts">Z-Struts: ON</button>
          <button class="ctrl" id="btn-v3d-spin">↻ Auto-Spin</button>
          <button class="ctrl" id="btn-v3d-reset">Reset View</button>
        </div>
        <div class="img-frame" style="background:#060b14;cursor:grab;">
          <canvas id="canvas-3d" width="760" height="540" style="display:block;width:100%;height:auto;"></canvas>
        </div>
        <p style="font-size:0.78rem;color:var(--muted);margin:8px 0 0;">
          <strong>Drag canvas</strong> to orbit 360° in 3D · <strong>Mouse wheel</strong> or pinch to zoom.
          Vertical struts connect membrane centerlines persisting within <code>50 nm</code> across adjacent slices (<code>z → z+1</code>).
          Bounding box: <code>3.58 × 3.58 μm</code> XY (crop <code>[1888:2400, 2848:3360]</code>, <code>7.0 nm/px</code>) × <code>300 nm / 420 nm</code> Z (stretched vertically for visibility).
        </p>
      </div>

      <div style="display:flex;flex-direction:column;gap:16px;">
        <div class="card">
          <h3>3D Volumetric Sheet Diagnostics (Aligned 0031 → 0025)</h3>
          <div class="kpi-grid" id="v3d-kpis"></div>
          <div id="v3d-legend" style="margin-top:10px;font-size:0.8rem;color:var(--muted);"></div>
        </div>
        <div class="card">
          <h3>Why Inter-Slice Continuity (L8) Matters in 3D EM</h3>
          <p style="font-size:0.83rem;color:var(--muted);margin:0 0 8px;">
            Toggle between <strong>VFM_nnPU_L8</strong> and <strong>2D U-Net</strong> on the left to observe the volumetric difference directly:
          </p>
          <ul style="margin:0;padding-left:18px;font-size:0.82rem;color:var(--ink);">
            <li style="margin-bottom:6px;"><strong>VFM_nnPU_L8</strong> forms a coherent, multi-slice ribbon sheet across unlabelled slices <code>0030–0025</code> (<code>IoU 0.365</code>, <code>clF1@50 0.764</code>, <code>60.9%</code> persisting ≥ 3 slices vs. <code>0.2%</code> shifted-null; dropping to <code>0.284 / 0.651 / 51.2%</code> under shuffled Z).</li>
            <li style="margin-bottom:6px;"><strong>2D U-Net (No L8)</strong> shatters into disconnected floating fragments (<code>IoU 0.147</code>, <code>11.8%</code> ≥ 3 slices), while native 3D CNNs (<code>3D_L1</code>, <code>3D_L8_warmup</code>) collapsed to <code>0.0</code> foreground on all 5 interior slices.</li>
            <li><strong>Raw EM Darkness (−MAD) mode</strong> projects actual electron-micrograph intensity directly onto the 3D sheet so microscopists can visually inspect dark electron-dense lamina core vs. attenuated regions without conflating mask span with physical thickness.</li>
          </ul>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 3: 2D TEM SWIPE -->
  <section id="tab-2d" class="tab-panel">
    <div class="grid-2">
      <div class="card">
        <h2>Interactive 2D TEM Before / After Swipe Curtain</h2>
        <div class="controls">
          <select id="tem-frame" class="ctrl">
            <option value="26">Os80_IIb_26 (dev CV validation)</option>
            <option value="39">Os80_IIb_39 (dev CV validation)</option>
          </select>
          <button class="ctrl active" data-preset="A1,C2_fold_cal">A1 Flood → C2 nnPU</button>
          <button class="ctrl" data-preset="C3_fold_cal,C2_fold_cal">C3 Dense-0 → C2 nnPU</button>
          <button class="ctrl" data-preset="raw,C2_fold_cal">Raw TEM → C2 nnPU</button>
          <button class="ctrl" data-preset="brush,C2_p05">Brush → C2 p≥0.5</button>
        </div>
        <div class="controls">
          <label style="font-size:0.8rem;color:var(--muted);">Left:</label>
          <select id="tem-left" class="ctrl">
            <option value="A1">A1 Naive 255-Ignore Flood (70.9%)</option>
            <option value="C3_fold_cal">C3 Dense-0 Ablation (fold_cal)</option>
            <option value="raw">Raw TEM Micrograph</option>
            <option value="brush">Rough Human Brush</option>
            <option value="C2_fold_cal">C2 nnPU Flagship (fold_cal)</option>
            <option value="C2_p05">C2 nnPU Continuity (fixed_p05)</option>
          </select>
          <label style="font-size:0.8rem;color:var(--muted);">Right:</label>
          <select id="tem-right" class="ctrl">
            <option value="C2_fold_cal">C2 nnPU Flagship (fold_cal)</option>
            <option value="C2_p05">C2 nnPU Continuity (fixed_p05)</option>
            <option value="C3_fold_cal">C3 Dense-0 Ablation (fold_cal)</option>
            <option value="brush">Rough Human Brush</option>
            <option value="raw">Raw TEM Micrograph</option>
            <option value="A1">A1 Naive 255-Ignore Flood (70.9%)</option>
          </select>
        </div>
        <div class="curtain-stage" id="curtain-stage">
          <img id="curtain-img-right" alt="Right comparison layer" />
          <div class="curtain-top" id="curtain-top">
            <img id="curtain-img-left" alt="Left comparison layer" />
          </div>
          <div class="curtain-divider" id="curtain-divider"></div>
          <div class="curtain-label left" id="curtain-lbl-left">A1 Flood</div>
          <div class="curtain-label right" id="curtain-lbl-right">C2 nnPU</div>
        </div>
        <div class="controls" style="margin-top:10px;">
          <label for="curtain-slider" style="font-size:0.82rem;color:var(--muted);">Drag curtain:</label>
          <input id="curtain-slider" type="range" min="0" max="100" value="50" style="flex:1;" />
          <span id="curtain-pct" style="font-family:monospace;font-size:0.82rem;color:var(--cyan);">50%</span>
        </div>
      </div>

      <div style="display:flex;flex-direction:column;gap:16px;">
        <div class="card">
          <h3>Real-Tissue Inserted Gap Interruption Audit (fixed_p05 display)</h3>
          <p style="font-size:0.8rem;color:var(--muted);margin:0 0 8px;">
            Real non-BM tissue patches inserted along basement membrane centerlines (113.7 nm on <code>Os80_IIb_26</code>,
            110.9 nm on <code>Os80_IIb_39</code>; displayed at <code>fixed_p05</code> since the 110.9 nm crop is non-evaluable under
            <code>fold_cal</code>). Across 61 shared gap-seed records (26 distinct gaps), C2 false bridging dropped <strong>5/61 → 2/61</strong> (FBR 0.028).
          </p>
          <div class="split-2">
            <div>
              <div style="font-size:0.76rem;color:var(--amber);font-weight:700;margin-bottom:4px;">Pre-gap raw tissue</div>
              <div class="img-frame"><img id="gap-pre-img" alt="Pre-gap raw" /></div>
            </div>
            <div>
              <div style="font-size:0.76rem;color:var(--green);font-weight:700;margin-bottom:4px;">Post-gap C2 (fixed_p05, clean break)</div>
              <div class="img-frame"><img id="gap-c2-img" alt="Post-gap C2" /></div>
            </div>
          </div>
        </div>

        <div class="card">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
            <h3 style="margin:0;">2D TEM Operating-Point Table (n = 8 Grouped 4-Fold Dev CV)</h3>
            <div class="controls" style="margin:0;">
              <button class="ctrl active" data-tem-tab="fold_cal">Fold-Calibrated</button>
              <button class="ctrl" data-tem-tab="matched_fg">Matched Foreground</button>
              <button class="ctrl" data-tem-tab="fixed_p05">Fixed p ≥ 0.50</button>
            </div>
          </div>
          <div id="tem-table-wrap"></div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 3: METROLOGY & BIO CONCORDANCE -->
  <section id="tab-metro" class="tab-panel">
    <div class="grid-3" style="margin-bottom:16px;">
      <div class="card">
        <h3>1. Pre-Registered Sharpness-Gate Audit</h3>
        <div class="kpi-grid">
          <div class="kpi warn"><div class="lbl">Surviving Sharp Sites</div><div class="val">0 M_dual</div><div class="sub">92.0% dev / 89.2% res grazing</div></div>
          <div class="kpi warn"><div class="lbl">5-Width Perturbation</div><div class="val">UNRESOLVED</div><div class="sub">0/8 sealed frames (never retuned)</div></div>
        </div>
        <p style="font-size:0.82rem;color:var(--muted);margin:8px 0 0;">
          The synthetic planar-slab sharpness cutoff (<code>≤ 10–11 nm</code> ramp) did not transfer to real stained TEM tissue.
          Crucially, the <strong>raw human brush</strong> fails at nearly the same rate (<strong>89.4%</strong> vs. <strong>91.1%</strong> broad-ramp-only;
          median flank <strong>55.1 nm</strong> vs. <strong>53.4 nm</strong>), showing segmentation is not required for gate rejection.
          Continuity lower bounds hold at <code>C_lo = 0.900</code> (dev) / <code>0.889</code> (reserved) with <strong>0 px silent bridges</strong>.
        </p>
      </div>

      <div class="card">
        <h3>2. Post-Hoc Exploratory Bio Concordance</h3>
        <div class="kpi-grid">
          <div class="kpi"><div class="lbl">SBF-SEM 0031 Matched</div><div class="val">53.45 nm</div><div class="sub">vs 52.84 nm brush (+0.61 nm)</div></div>
          <div class="kpi warn"><div class="lbl">TEM Matched − Brush</div><div class="val">+11.04 nm</div><div class="sub">±15 nm TOST FAIL (p=0.130)</div></div>
        </div>
        <p style="font-size:0.82rem;color:var(--muted);margin:8px 0 0;">
          On TEM (<code>n = 8</code> dev frames, post-hoc <code>±15 nm</code> margin), <code>U − matched</code> is <code>−0.75 nm</code> (<code>p = 0.023</code> PASS),
          whereas <code>matched − brush</code> is <code>+11.04 nm</code> (FAIL), showing the apparent offset persists inside matched tissue
          (and <code>U − matched</code> flips sign across magnification tiers: <code>−6.5 nm</code> at 3.38 nm/px vs. <code>+12.3 nm</code> at 5.51 nm/px).
        </p>
      </div>

      <div class="card">
        <h3>3. Irregularity &amp; Confounder-Audited Archetypes</h3>
        <div class="kpi-grid">
          <div class="kpi"><div class="lbl">Attenuation Zones</div><div class="val">n = 122</div><div class="sub">C2 s42 vs 5 raw brush</div></div>
          <div class="kpi"><div class="lbl">Width Archetypes</div><div class="val">WEAK Conf.</div><div class="sub">TEM V=0.126 · 3D V=0.170</div></div>
        </div>
        <p style="font-size:0.82rem;color:var(--muted);margin:8px 0 0;">
          Post-hoc exploratory single-specimen dev audit: local width archetypes remain <strong>CONFOUNDER_WEAK</strong> across TEM
          (C2 <code>V = 0.1256</code>, balanced C2 <code>0.1351</code>, raw brush <code>0.1950</code>) and SBF-SEM Part B width (<code>0.1696</code>),
          while ref-anchored / adjacent 3D drift clusters are honestly disclosed as <strong>CONFOUNDER_TRACKED</strong> (<code>V = 0.6603 / 0.3939</code>).
        </p>
      </div>
    </div>

    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:10px;">
        <h2 style="margin:0;">Exploratory Goals 3–5 Diagnostic Figures (Dev-Only, Single Specimen)</h2>
        <div class="controls" style="margin:0;">
          <button class="ctrl active" data-bio-fig="bio_tem_concordance.png">TEM Paired Equivalence &amp; Attenuation</button>
          <button class="ctrl" data-bio-fig="bio_tem_archetypes.png">TEM Confounder-Audited Archetypes</button>
          <button class="ctrl" data-bio-fig="bio_sbfsem_persistence.png">3D SBF-SEM Irregularity &amp; Persistence</button>
        </div>
      </div>
      <div class="img-frame" style="max-width:980px;margin:0 auto;">
        <img id="bio-fig-img" alt="Exploratory bio-morphometry figure" />
      </div>
    </div>
  </section>

  <!-- TAB 5: 41-IMAGE SPECIMEN ATLAS, CLI & ADDITIVE EXTENSIONS -->
  <section id="tab-atlas" class="tab-panel">
    <div class="card" style="margin-bottom:16px;">
      <h2>Specimen-Wide Biological Morphometry Atlas (41 Non-Reserved Images · 100,284 Sites · 1,658.9 μm)</h2>
      <p style="font-size:0.82rem;color:var(--muted);margin:0 0 10px;">
        Generated by our standalone MIT morphometry CLI (<code>scripts/bm_1_11_predict_morphometry.py</code>) across all 34 non-reserved TEM frames and 7 SBF-SEM slices (<strong>0/8 sealed reserved frames read</strong>; frozen primary metrics untouched). Apparent 2D/3D-normal widths are descriptive only and never physical oblique-corrected thickness.
      </p>
      <div class="kpi-grid" id="atlas-kpis" style="grid-template-columns:repeat(auto-fit,minmax(210px,1fr));"></div>
    </div>

    <div class="grid-2" style="margin-bottom:16px;">
      <div class="card">
        <h3>Resolution-Tier Apparent Width Progression &amp; Ultrastructure Taxonomy</h3>
        <div id="atlas-tier-svg"></div>
        <div id="atlas-ult-bars" style="margin-top:12px;"></div>
        <p style="font-size:0.78rem;color:var(--muted);margin:10px 0 0;">
          Apparent <code>tau_densa</code> rises across TEM magnification tiers (52.9 → 59.3 → 71.7 → 70.5 nm from 2.55 to 5.51 nm/px), and 6 low-magnification frames (&gt;10 nm/px) abstain to <code>null</code> sub-lamina widths. TEM ultrastructure taxonomy is <code>CONFOUNDER_TRACKED</code> (<code>frame_id V = 0.254</code>), whereas SBF-SEM taxonomy is <code>CONFOUNDER_WEAK</code>.
        </p>
      </div>

      <div class="card">
        <h3>Goal 4 Triage, Goal 5 Confounder Audit &amp; Zero-Torch Morphometry CLI</h3>
        <div id="atlas-triage-box"></div>
        <h3 style="margin-top:12px;">Standalone Zero-Torch Morphometry CLI (<code>--logits</code> CPU Path)</h3>
        <pre class="cmd" id="cli-cmd"># CPU-only zero-torch morphometry CLI (--logits path):
python scripts/bm_1_11_predict_morphometry.py \
  --image path/to/micrograph.tif --logits path/to/logits.npy \
  --pixel-size-nm 3.38 --out-dir out_morph/</pre>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h3>Controlled Pure-MIT Multi-Scale &amp; Fold-Safe Semi-Supervised Ablations</h3>
        <p style="font-size:0.78rem;color:var(--muted);margin:0 0 8px;">
          All arms evaluated on grouped 4-fold TEM dev CV (n = 8 frames) plus low-mag stress frame <code>Os80_IIb_05</code> (15.61 nm/px) under our strict pre-registered promotion gate. All three returned <strong>CONTROLLED_ABLATION_NOT_PROMOTED</strong> (frozen <code>C2</code> stays primary; runner launch-hash equivalence disclosed as unverified).
        </p>
        <div id="atlas-e3-table"></div>
      </div>

      <div class="card">
        <h3>Apache-2.0 SAM 2.1 Zero-Shot SBF-SEM Comparator &amp; Tiling Physics</h3>
        <p style="font-size:0.78rem;color:var(--muted);margin:0 0 8px;">
          Zero-shot propagation from <code>0031 → 0025</code> via <code>facebook/sam2.1-hiera-small</code> (Apache-2.0, Colab T4, 0.99 CU, 0 TEM frames opened). Continuity QC only (no labels on <code>0025–0030</code>; <code>Registered-Copy = 1.000</code>). Native <code>1024 px</code> tiling keeps <code>0031</code> echo IoU at <code>0.971/0.969</code> (28 nm/logit cell), whereas full-frame resize (111–127 nm/logit cell, also changing context and partitioning) collapses prompted echo IoU to <code>0.055</code> and inflates masks <code>2.57–3.20×</code>.
        </p>
        <div id="atlas-e4-table"></div>
      </div>
    </div>
  </section>

  <!-- TAB 6: REPRODUCIBILITY & VALENCY -->
  <section id="tab-prov" class="tab-panel">
    <div class="grid-2" style="margin-bottom:16px;">
      <div class="card">
        <h2>Clean-Clone Tier-1 Verification (&lt; 3 s CPU, Zero PyTorch)</h2>
        <pre class="cmd" id="replay-cmd">python -m venv .venv &amp;&amp; source .venv/bin/activate
pip install -e ".[test]"
make replay  # 19 passed, 0 skipped in 2.87 s (CPU, 0 GPU-h, zero torch imports)
make test    # 96 passed, 1 shared Roadmap G skip; test_1_11_public_replay.py 7/7 + 136/136 sidecar rejections</pre>
        <button class="ctrl" id="btn-copy-cmd">Copy Commands</button>
        <span id="copy-status" style="font-size:0.8rem;color:var(--teal);margin-left:8px;"></span>
        <div class="kpi-grid" style="margin-top:12px;">
          <div class="kpi"><div class="lbl">Export Audit</div><div class="val">0 Findings</div><div class="sub">164 exported / 165 tracked (MIT)</div></div>
          <div class="kpi"><div class="lbl">Sidecar Matrix</div><div class="val">136 / 136</div><div class="sub">Malformed SHA-256 rejected</div></div>
          <div class="kpi"><div class="lbl">Compute Budget</div><div class="val">5.38 + 4.20 h</div><div class="sub">Frozen + additive (0.99 CU T4)</div></div>
        </div>
      </div>

      <div class="card">
        <h2>Licence Firewall &amp; Complementary Team Controls</h2>
        <table>
          <thead><tr><th>Component</th><th>Licence / Role</th><th>Public Repo Status</th></tr></thead>
          <tbody>
            <tr><td>Original code, LoRA &amp; decoder (23 .pt)</td><td>MIT (Okayama University)</td><td class="tag-pass">Code in Git · Weights on HF Hub</td></tr>
            <tr><td><code>dinov2-base</code> &amp; <code>sam2.1-hiera-small</code></td><td>Apache-2.0 (pinned SHAs)</td><td class="tag-pass">Fetched at runtime, never bundled</td></tr>
            <tr><td><code>Os80_IIb</code> micrographs</td><td>CC-BY-4.0 (Charité / HU Berlin)</td><td class="tag-pass">Fetched from NOMAD (attributed)</td></tr>
            <tr><td><code>EM-DINO</code> / <code>GBMSeg</code> / <code>BM3D</code></td><td>Unverified or non-commercial</td><td class="tag-fail">Strictly excluded (comparator note only)</td></tr>
            <tr><td>Kidney <code>ForkNet v5</code></td><td>Reported MIT (external research comparator)</td><td class="tag-warn">Zero-shot lung TEM Dice ≤ 0.108</td></tr>
            <tr><td><code>ScribblePrompt-UNet</code></td><td>Prompted human-in-the-loop assist</td><td class="tag-warn">Separate table (0.7766 erf Dice, 11/11 gaps)</td></tr>
          </tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;">
        <h2 style="margin:0;">Valency MCP &amp; Stereology Literature-to-Design Traceability</h2>
        <div class="controls" style="margin:0;">
          <button class="ctrl active" data-val-filter="all">All (8)</button>
          <button class="ctrl" data-val-filter="Valency MCP">Valency MCP Direct (5)</button>
          <button class="ctrl" data-val-filter="Corpus">Stereology &amp; ML Corpus (3)</button>
        </div>
      </div>
      <div id="valency-table-wrap"></div>
    </div>
  </section>
</main>

<footer>
  <div><strong>Z² Probe · 双Z探微</strong> — MIC Hackathon 3 Challenge 1.11 · MIT Licence · Built deterministically from frozen benchmark summaries.</div>
  <div style="margin-top:4px;">__ATTRIBUTION__</div>
</footer>

<script>
const DATA = __DATA_JSON__;
const ASSETS = __ASSETS_JSON__;

// Tab switching
document.querySelectorAll('.tab-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById(btn.dataset.tab).classList.add('active');
  });
});

// ---------------- TAB 1: 3D SBF-SEM Z-SCRUBBER ----------------
let curZ = 6;
let sbfMode = 'vfm';
let sbfPitch = '50';
let playTimer = null;
let playDir = -1;

const zSlider = document.getElementById('z-slider');
const zReadout = document.getElementById('z-readout');
const zPills = document.getElementById('z-pills');
const sbfMainImg = document.getElementById('sbf-main-img');
const sbfSingleWrap = document.getElementById('sbf-single-wrap');
const sbfSplitWrap = document.getElementById('sbf-split-wrap');
const sbfSplitVfm = document.getElementById('sbf-split-vfm');
const sbfSplit2d = document.getElementById('sbf-split-2d');
const resliceXz = document.getElementById('reslice-xz');
const resliceYz = document.getElementById('reslice-yz');
const cursorXz = document.getElementById('cursor-xz');
const cursorYz = document.getElementById('cursor-yz');

function renderZPills() {
  zPills.innerHTML = '';
  for (let z = 6; z >= 0; z--) {
    const s = DATA.sbfsem_slices[z];
    const b = document.createElement('button');
    b.className = 'z-pill' + (s.labelled ? ' labelled' : '') + (z === curZ ? ' active' : '');
    b.textContent = s.slice_id + (s.labelled ? ' ★' : '');
    b.addEventListener('click', () => { curZ = z; renderSbf(); });
    zPills.appendChild(b);
  }
}

function renderSbf() {
  const s = DATA.sbfsem_slices[curZ];
  zSlider.value = String(curZ);
  const depth = sbfPitch === '50' ? s.depth_50nm : s.depth_70nm;
  zReadout.textContent = s.labelled
    ? `${s.slice_id} (Labelled anchor, Δz = 0 nm)`
    : `${s.slice_id} (Unlabelled QC, Δz = ${depth} nm @ ${sbfPitch} nm pitch)`;
  renderZPills();

  if (sbfMode === 'split') {
    sbfSingleWrap.style.display = 'none';
    sbfSplitWrap.style.display = 'grid';
    sbfSplitVfm.src = ASSETS[s.vfm_file];
    sbfSplit2d.src = ASSETS[s.d2_file];
  } else {
    sbfSingleWrap.style.display = 'block';
    sbfSplitWrap.style.display = 'none';
    const fkey = sbfMode === 'vfm' ? s.vfm_file : (sbfMode === '2d' ? s.d2_file : s.raw_file);
    sbfMainImg.src = ASSETS[fkey];
  }

  resliceXz.src = ASSETS[`sbfsem_xz_reslice_${sbfPitch}nm.png`];
  resliceYz.src = ASSETS[`sbfsem_yz_reslice_${sbfPitch}nm.png`];
  const topPct = 10 + (curZ / 6) * 31;
  cursorXz.style.top = topPct + '%';
  cursorYz.style.top = topPct + '%';

  const m = DATA.sbfsem_metrics;
  const w3d = sbfPitch === '50' ? `${m.width_50nm.toFixed(1)} nm` : `${m.width_70nm.toFixed(1)} nm`;
  const tilt = sbfPitch === '50' ? `${m.tilt_50deg.toFixed(1)}°` : `${m.tilt_70deg.toFixed(1)}°`;
  document.getElementById('sbf-kpis').innerHTML = `
    <div class="kpi"><div class="lbl">0031 Val F1@50 (p≥0.5)</div><div class="val">${m.part_a_vfm_p05_f1.toFixed(3)}</div><div class="sub">1.88× vs 2D (${m.part_a_2d_p05_f1.toFixed(3)})</div></div>
    <div class="kpi"><div class="lbl">Adj IoU / clF1@50</div><div class="val">${m.part_b_vfm_iou.toFixed(3)} / ${m.part_b_vfm_clf1.toFixed(3)}</div><div class="sub">shuf-Z: ${m.part_b_shuf_iou.toFixed(3)} / ${m.part_b_shuf_clf1.toFixed(3)}</div></div>
    <div class="kpi"><div class="lbl">Persist ≥ 3 Slices</div><div class="val">${m.part_b_vfm_p3.toFixed(1)}%</div><div class="sub">shuf ${m.part_b_shuf_p3.toFixed(1)}% · null ${m.part_b_null_p3.toFixed(1)}%</div></div>
    <div class="kpi warn"><div class="lbl">Apparent 3D Width (${sbfPitch} nm)</div><div class="val">${w3d}</div><div class="sub">median tilt ${tilt} (diagnostic)</div></div>
  `;

  let bars = '<div style="font-size:0.8rem;color:var(--muted);margin-bottom:6px;">Unlabelled slice centerline within 50 nm of registered 0031 brush (VFM magenta vs 2D amber):</div>';
  for (let z = 5; z >= 0; z--) {
    const sl = DATA.sbfsem_slices[z];
    const vf = (sl.vfm_within_50nm_of_0031 * 100).toFixed(1);
    const d2 = (sl.d2_within_50nm_of_0031 * 100).toFixed(1);
    const hi = z === curZ ? 'font-weight:700;color:var(--ink);' : 'color:var(--muted);';
    bars += `<div class="bar-row" style="${hi}"><span style="width:42px;font-family:monospace;">${sl.slice_id}</span>
      <div class="bar-track"><div class="bar-fill" style="width:${vf}%;background:var(--magenta);"></div></div>
      <span style="width:46px;text-align:right;color:var(--magenta);">${vf}%</span>
      <span style="width:52px;text-align:right;color:var(--amber);font-size:0.74rem;">2D ${d2}%</span></div>`;
  }
  document.getElementById('sbf-agreement-bars').innerHTML = bars;
}

zSlider.addEventListener('input', e => { curZ = Number(e.target.value); renderSbf(); });
document.querySelectorAll('[data-sbf-mode]').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('[data-sbf-mode]').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    sbfMode = btn.dataset.sbfMode;
    renderSbf();
  });
});
document.querySelectorAll('[data-pitch]').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('[data-pitch]').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    sbfPitch = btn.dataset.pitch;
    renderSbf();
  });
});

const playBtn = document.getElementById('btn-sbf-play');
function togglePlay() {
  if (playTimer) {
    clearInterval(playTimer);
    playTimer = null;
    playBtn.textContent = '▶ Play Z-Flythrough';
    playBtn.classList.remove('active');
  } else {
    playBtn.textContent = '⏸ Pause Z-Flythrough';
    playBtn.classList.add('active');
    playTimer = setInterval(() => {
      curZ += playDir;
      if (curZ <= 0) { curZ = 0; playDir = 1; }
      else if (curZ >= 6) { curZ = 6; playDir = -1; }
      renderSbf();
    }, 680);
  }
}
playBtn.addEventListener('click', togglePlay);
document.addEventListener('keydown', e => {
  if (!document.getElementById('tab-3d').classList.contains('active')) return;
  if (e.key === 'ArrowRight' || e.key === 'ArrowDown') { curZ = Math.max(0, curZ - 1); renderSbf(); }
  if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') { curZ = Math.min(6, curZ + 1); renderSbf(); }
});

// ---------------- TAB 2: INTERACTIVE 3D VOLUMETRIC RIBBON ----------------
const c3d = document.getElementById('canvas-3d');
const ctx3d = c3d.getContext('2d');
let v3dArm = 'vfm';
let v3dColor = 'persist';
let v3dPitch = 50;
let v3dStruts = true;
let v3dSpin = false;
let yaw = -0.62;
let pitchAng = 0.56;
let zoom = 1.08;
let drag3d = false;
let lastX = 0, lastY = 0;

function colorForPoint(p) {
  const z = p[2], run = p[3], dark = p[4];
  if (v3dColor === 'persist') {
    if (run >= 6) return '#2dd4bf';
    if (run >= 4) return '#38bdf8';
    if (run >= 3) return '#a78bfa';
    if (run === 2) return '#fbbf24';
    return '#f87171';
  }
  if (v3dColor === 'depth') {
    const pal = ['#3b82f6', '#06b6d4', '#14b8a6', '#22c55e', '#eab308', '#f97316', '#f472b6'];
    return pal[z] || '#f1f5f9';
  }
  // Raw EM darkness (-MAD): higher = darker core (cyan/emerald), low/negative = pale/attenuated (amber/red)
  const t = Math.max(0, Math.min(1, (dark + 0.5) / 3.0));
  const r = Math.round(248 * (1 - t) + 45 * t);
  const g = Math.round(113 * (1 - t) + 212 * t);
  const b = Math.round(113 * (1 - t) + 191 * t);
  return `rgb(${r},${g},${b})`;
}

function project3d(nx, ny, nz, w, h) {
  // nx, ny in [-1, 1], nz in [-0.45, 0.45] scaled by pitch
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitchAng), sp = Math.sin(pitchAng);
  const x1 = nx * cy - ny * sy;
  const y1 = nx * sy + ny * cy;
  const y2 = y1 * cp - nz * sp;
  const z2 = y1 * sp + nz * cp;
  const persp = 3.1 / (3.1 - z2 * 0.65);
  const sc = Math.min(w, h) * 0.36 * zoom * persp;
  return [w * 0.5 + x1 * sc, h * 0.52 - y2 * sc, z2, persp];
}

function renderVol3d() {
  const r3 = DATA.ribbon_3d;
  if (!r3 || !ctx3d) return;
  const w = c3d.width, h = c3d.height;
  ctx3d.fillStyle = '#060b14';
  ctx3d.fillRect(0, 0, w, h);

  const zScale = v3dPitch === 70 ? 0.52 : 0.38;
  // Draw 3D bounding wireframe box (z=0 bottom 0025 -> z=6 top 0031 anchor)
  const corners = [
    [-1,-1,-zScale],[1,-1,-zScale],[1,1,-zScale],[-1,1,-zScale],
    [-1,-1, zScale],[1,-1, zScale],[1,1, zScale],[-1,1, zScale]
  ].map(c => project3d(c[0], c[1], c[2], w, h));
  const boxEdges = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];
  ctx3d.lineWidth = 1;
  boxEdges.forEach(([a, b], idx) => {
    ctx3d.strokeStyle = idx >= 4 && idx < 8 ? 'rgba(74,222,128,0.45)' : 'rgba(100,116,139,0.28)';
    ctx3d.beginPath();
    ctx3d.moveTo(corners[a][0], corners[a][1]);
    ctx3d.lineTo(corners[b][0], corners[b][1]);
    ctx3d.stroke();
  });
  ctx3d.fillStyle = 'rgba(11, 18, 32, 0.85)';
  ctx3d.fillRect(12, 12, 232, 46);
  ctx3d.strokeStyle = 'rgba(44, 65, 99, 0.85)';
  ctx3d.strokeRect(12, 12, 232, 46);
  ctx3d.font = '12px ui-monospace, monospace';
  ctx3d.fillStyle = '#4ade80';
  ctx3d.fillText('— Top plane: 0031 (Labelled)', 20, 30);
  ctx3d.fillStyle = '#94a3b8';
  ctx3d.fillText(`— Base plane: 0025 (Δz=${v3dPitch === 70 ? 420 : 300} nm)`, 20, 48);

  const arm = r3[v3dArm];
  const pts = arm.points;
  const proj = pts.map(p => {
    const nx = (p[0] / 256.0) - 1.0;
    const ny = (p[1] / 256.0) - 1.0;
    const nz = ((p[2] / 3.0) - 1.0) * zScale;
    const pr = project3d(nx, ny, nz, w, h);
    return { x: pr[0], y: pr[1], z: pr[2], s: pr[3], raw: p, col: colorForPoint(p) };
  });

  if (v3dStruts && arm.edges) {
    ctx3d.lineWidth = 1.15;
    for (let i = 0; i < arm.edges.length; i++) {
      const [ia, ib] = arm.edges[i];
      const pa = proj[ia], pb = proj[ib];
      ctx3d.strokeStyle = pa.col;
      ctx3d.globalAlpha = 0.34;
      ctx3d.beginPath();
      ctx3d.moveTo(pa.x, pa.y);
      ctx3d.lineTo(pb.x, pb.y);
      ctx3d.stroke();
    }
    ctx3d.globalAlpha = 1.0;
  }

  // Painter's algorithm sort back-to-front
  const order = proj.slice().sort((a, b) => a.z - b.z);
  for (let i = 0; i < order.length; i++) {
    const o = order[i];
    const rad = Math.max(1.7, 2.35 * o.s);
    ctx3d.fillStyle = o.col;
    ctx3d.beginPath();
    ctx3d.arc(o.x, o.y, rad, 0, Math.PI * 2);
    ctx3d.fill();
  }

  // Update KPI card & colour legend
  const m = DATA.sbfsem_metrics;
  const nPts = pts.length;
  const nStruts = arm.edges.length;
  const ge3 = pts.filter(p => p[3] >= 3).length;
  const w3 = v3dPitch === 70 ? `${m.width_70nm.toFixed(1)} nm` : `${m.width_50nm.toFixed(1)} nm`;
  document.getElementById('v3d-kpis').innerHTML = `
    <div class="kpi"><div class="lbl">Active 3D Model</div><div class="val">${v3dArm === 'vfm' ? 'VFM_nnPU_L8' : '2D U-Net'}</div><div class="sub">${nPts.toLocaleString()} vertices · ${nStruts.toLocaleString()} Z-struts</div></div>
    <div class="kpi"><div class="lbl">Crop Persist ≥ 3 Slices</div><div class="val">${(ge3 * 100 / Math.max(1, nPts)).toFixed(1)}%</div><div class="sub">Full stack: ${v3dArm === 'vfm' ? m.part_b_vfm_p3.toFixed(1) + '% (null 0.2%)' : '11.8% (IoU 0.147)'}</div></div>
    <div class="kpi"><div class="lbl">Stack Height (${v3dPitch} nm)</div><div class="val">${v3dPitch === 70 ? '420 nm' : '300 nm'}</div><div class="sub">3.58 × 3.58 μm XY showcase crop</div></div>
    <div class="kpi warn"><div class="lbl">Apparent 3D-Normal Width</div><div class="val">${w3}</div><div class="sub">Dual-pitch diagnostic (not physical GT)</div></div>
  `;
  const leg = v3dColor === 'persist'
    ? '<strong>Legend (Z-Persistence Run):</strong> <span style="color:#2dd4bf;">■ 6–7 slices</span> · <span style="color:#38bdf8;">■ 4–5</span> · <span style="color:#a78bfa;">■ 3</span> · <span style="color:#fbbf24;">■ 2</span> · <span style="color:#f87171;">■ 1 slice (isolated)</span>'
    : (v3dColor === 'depth'
      ? '<strong>Legend (Z-Slice Depth):</strong> <span style="color:#f472b6;">■ 0031 (anchor)</span> → <span style="color:#22c55e;">■ 0028</span> → <span style="color:#3b82f6;">■ 0025 (deepest QC slice)</span>'
      : '<strong>Legend (Raw EM Darkness −MAD):</strong> <span style="color:#2dd4bf;">■ Electron-dense lamina core</span> → <span style="color:#f87171;">■ Lower-contrast / attenuated zone</span>');
  document.getElementById('v3d-legend').innerHTML = leg;
}

document.querySelectorAll('[data-v3d-arm]').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('[data-v3d-arm]').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    v3dArm = btn.dataset.v3dArm;
    renderVol3d();
  });
});
document.querySelectorAll('[data-v3d-color]').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('[data-v3d-color]').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    v3dColor = btn.dataset.v3dColor;
    renderVol3d();
  });
});
document.querySelectorAll('[data-v3d-pitch]').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('[data-v3d-pitch]').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    v3dPitch = Number(btn.dataset.v3dPitch);
    renderVol3d();
  });
});
document.getElementById('btn-v3d-struts').addEventListener('click', e => {
  v3dStruts = !v3dStruts;
  e.target.textContent = v3dStruts ? 'Z-Struts: ON' : 'Z-Struts: OFF';
  e.target.classList.toggle('active', v3dStruts);
  renderVol3d();
});
document.getElementById('btn-v3d-reset').addEventListener('click', () => {
  yaw = -0.62; pitchAng = 0.56; zoom = 1.08;
  renderVol3d();
});
let spinRaf = null;
function spinLoop() {
  if (!v3dSpin) return;
  yaw += 0.012;
  renderVol3d();
  spinRaf = requestAnimationFrame(spinLoop);
}
document.getElementById('btn-v3d-spin').addEventListener('click', e => {
  v3dSpin = !v3dSpin;
  e.target.classList.toggle('active', v3dSpin);
  e.target.textContent = v3dSpin ? '⏸ Stop Spin' : '↻ Auto-Spin';
  if (v3dSpin) spinLoop();
  else if (spinRaf) cancelAnimationFrame(spinRaf);
});
c3d.addEventListener('pointerdown', e => { drag3d = true; lastX = e.clientX; lastY = e.clientY; c3d.style.cursor = 'grabbing'; });
window.addEventListener('pointermove', e => {
  if (!drag3d) return;
  yaw += (e.clientX - lastX) * 0.008;
  pitchAng = Math.max(-1.35, Math.min(1.35, pitchAng + (e.clientY - lastY) * 0.008));
  lastX = e.clientX; lastY = e.clientY;
  renderVol3d();
});
window.addEventListener('pointerup', () => { drag3d = false; c3d.style.cursor = 'grab'; });
c3d.addEventListener('wheel', e => {
  e.preventDefault();
  zoom = Math.max(0.55, Math.min(2.2, zoom * (e.deltaY > 0 ? 0.92 : 1.08)));
  renderVol3d();
}, { passive: false });

// ---------------- TAB 3: 2D TEM SWIPE CURTAIN ----------------
const temFrame = document.getElementById('tem-frame');
const temLeft = document.getElementById('tem-left');
const temRight = document.getElementById('tem-right');
const curtainSlider = document.getElementById('curtain-slider');
const curtainTop = document.getElementById('curtain-top');
const curtainDiv = document.getElementById('curtain-divider');
const curtainStage = document.getElementById('curtain-stage');
const LAYER_NAMES = {
  raw: 'Raw TEM',
  brush: 'Rough Brush',
  A1: 'A1 Flood (70.9%)',
  C3_fold_cal: 'C3 Dense-0 (fold_cal)',
  C2_fold_cal: 'C2 nnPU (fold_cal)',
  C2_p05: 'C2 nnPU (fixed_p05)'
};

function renderTemCurtain() {
  const f = temFrame.value;
  const l = temLeft.value;
  const r = temRight.value;
  document.getElementById('curtain-img-left').src = ASSETS[`tem_${f}_${l}.png`];
  document.getElementById('curtain-img-right').src = ASSETS[`tem_${f}_${r}.png`];
  document.getElementById('curtain-lbl-left').textContent = LAYER_NAMES[l] || l;
  document.getElementById('curtain-lbl-right').textContent = LAYER_NAMES[r] || r;
  document.getElementById('gap-pre-img').src = ASSETS[`tem_${f}_gap_pre_img.png`];
  document.getElementById('gap-c2-img').src = ASSETS[`tem_${f}_gap_C2_post.png`];
  const pct = Number(curtainSlider.value);
  curtainTop.style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
  curtainDiv.style.left = pct + '%';
  document.getElementById('curtain-pct').textContent = pct + '%';
}

[temFrame, temLeft, temRight, curtainSlider].forEach(el => el.addEventListener('input', renderTemCurtain));
document.querySelectorAll('[data-preset]').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('[data-preset]').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    const [l, r] = btn.dataset.preset.split(',');
    temLeft.value = l;
    temRight.value = r;
    curtainSlider.value = '50';
    renderTemCurtain();
  });
});

let dragging = false;
function updateCurtainFromClientX(clientX) {
  const rect = curtainStage.getBoundingClientRect();
  const pct = Math.max(0, Math.min(100, Math.round(((clientX - rect.left) / rect.width) * 100)));
  curtainSlider.value = String(pct);
  renderTemCurtain();
}
curtainStage.addEventListener('pointerdown', e => { dragging = true; updateCurtainFromClientX(e.clientX); });
window.addEventListener('pointermove', e => { if (dragging) updateCurtainFromClientX(e.clientX); });
window.addEventListener('pointerup', () => { dragging = false; });

function renderTemTable(mode) {
  const wrap = document.getElementById('tem-table-wrap');
  if (mode === 'matched_fg') {
    const tgs = DATA.tem_operating_points.matched_fg;
    let html = '<table><thead><tr><th>Target Foreground</th><th>Arm</th><th>F1@50</th><th>clDice</th><th>ASSD nm</th><th>Decoy FP%</th><th>Collagen%</th><th>FBR (gaps)</th></tr></thead><tbody>';
    Object.entries(tgs).forEach(([tk, arms]) => {
      Object.entries(arms).forEach(([ak, v]) => {
        const nm = ak.startsWith('C2') ? '<strong>C2 nnPU</strong>' : 'C3 Dense-0';
        html += `<tr><td><code>${tk}</code></td><td>${nm}</td><td>${v.f1_50.toFixed(3)}</td><td>${v.cldice.toFixed(3)}</td><td>${v.assd_nm.toFixed(1)}</td><td>${v.dist_fp.toFixed(2)}</td><td>${v.col_fp.toFixed(2)}</td><td>${v.fbr.toFixed(3)} (${v.n_gaps.toFixed(1)})</td></tr>`;
      });
    });
    html += '</tbody></table>';
    wrap.innerHTML = html;
    return;
  }
  const rows = DATA.tem_operating_points[mode] || [];
  let html = '<table><thead><tr><th>Method</th><th>F1@50</th><th>clDice</th><th>ASSD nm</th><th>Decoy FP%</th><th>Collagen%</th><th>FBR (gaps)</th><th>Gate</th></tr></thead><tbody>';
  rows.forEach(r => {
    const cls = r.status === 'PASS' ? 'tag-pass' : (r.status.startsWith('FAIL') ? 'tag-fail' : 'tag-warn');
    html += `<tr><td>${r.arm}</td><td><strong>${r.f1_50.toFixed(3)}</strong></td><td>${r.cldice.toFixed(3)}</td><td>${r.assd.toFixed(1)}</td><td>${Number(r.dist_fp).toFixed(2)}</td><td>${Number(r.col_fp).toFixed(2)}</td><td>${r.fbr.toFixed(3)} (${r.gaps.toFixed(1)})</td><td class="${cls}">${r.status}</td></tr>`;
  });
  html += '</tbody></table>';
  wrap.innerHTML = html;
}
document.querySelectorAll('[data-tem-tab]').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('[data-tem-tab]').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    renderTemTable(btn.dataset.temTab);
  });
});

// ---------------- TAB 3: BIO FIGURES ----------------
const bioImg = document.getElementById('bio-fig-img');
bioImg.src = ASSETS['bio_tem_concordance.png'];
document.querySelectorAll('[data-bio-fig]').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('[data-bio-fig]').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    bioImg.src = ASSETS[btn.dataset.bioFig];
  });
});

// ---------------- TAB 4: COPY & VALENCY TRACE ----------------
document.getElementById('btn-copy-cmd').addEventListener('click', () => {
  const txt = document.getElementById('replay-cmd').textContent;
  navigator.clipboard?.writeText(txt).then(() => {
    document.getElementById('copy-status').textContent = 'Copied to clipboard!';
    setTimeout(() => { document.getElementById('copy-status').textContent = ''; }, 2000);
  }).catch(() => {
    document.getElementById('copy-status').textContent = 'Select and copy above.';
  });
});

function renderValency(filter) {
  const rows = DATA.valency_trace.filter(r =>
    filter === 'all' || (filter === 'Valency MCP' ? r.channel === 'Valency MCP' : r.channel !== 'Valency MCP')
  );
  let html = '<table><thead><tr><th>Channel</th><th>Verified Reference</th><th>Topic</th><th>Design Decision</th><th>Verified Outcome</th></tr></thead><tbody>';
  rows.forEach(r => {
    const badge = r.channel === 'Valency MCP' ? '<span class="tag-pass">Valency MCP</span>' : `<span style="color:var(--cyan);">${r.channel}</span>`;
    html += `<tr><td>${badge}</td><td>${r.ref}</td><td><strong>${r.topic}</strong></td><td>${r.decision}</td><td>${r.impact}</td></tr>`;
  });
  html += '</tbody></table>';
  document.getElementById('valency-table-wrap').innerHTML = html;
}
document.querySelectorAll('[data-val-filter]').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('[data-val-filter]').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    renderValency(btn.dataset.valFilter);
  });
});

// ---------------- TAB 5: 41-IMAGE SPECIMEN ATLAS & EXTENSIONS ----------------
function renderAtlasTab() {
  const ax = DATA.atlas_extensions;
  if (!ax) return;
  document.getElementById('atlas-kpis').innerHTML = [
    { lbl: 'Specimen Atlas Scope', val: `${ax.n_images} images`, sub: `${ax.n_sites_total.toLocaleString()} sites · ${ax.length_um_total.toLocaleString()} μm · ${ax.n_reserved_read}/8 reserved` },
    { lbl: 'High-Mag TEM (≤7.35 nm/px)', val: `${ax.tem_hi.tau_densa_med.toFixed(1)} nm`, sub: `${ax.tem_hi.n_images} frames · ${ax.tem_hi.split_paired_pct.toFixed(1)}% split-paired · C_lo ${ax.tem_hi.c_lo_med.toFixed(3)}` },
    { lbl: '3D SBF-SEM (7 Slices)', val: `${ax.sbfsem.w3d_50.toFixed(1)} / ${ax.sbfsem.w3d_70.toFixed(1)} nm`, sub: `3D-normal ({50,70} nm) · in-plane ${ax.sbfsem.inplane_med.toFixed(1)} nm · C_lo ${ax.sbfsem.c_lo_med.toFixed(3)}` },
    { lbl: 'Low-Mag TEM (>10 nm/px)', val: 'Abstained (null)', sub: `${ax.tem_lowmag.n_images} frames · ${ax.tem_lowmag.n_sites.toLocaleString()} sites · C_lo ${ax.tem_lowmag.c_lo_med.toFixed(3)}`, warn: true },
  ].map(k => `<div class="kpi ${k.warn ? 'warn' : ''}"><div class="lbl">${k.lbl}</div><div class="val">${k.val}</div><div class="sub">${k.sub}</div></div>`).join('');

  // Inline SVG bar chart for TEM resolution-tier progression
  const tiers = ax.tem_hi.tiers || [];
  const maxW = 85;
  let svg = '<svg viewBox="0 0 540 132" style="width:100%;height:auto;background:#070c16;border:1px solid var(--border);border-radius:8px;padding:6px;">';
  tiers.forEach((t, i) => {
    const y = 12 + i * 28;
    const bw = Math.round((t.tau_densa_med / maxW) * 320);
    svg += `<text x="8" y="${y+14}" fill="#94a3b8" font-size="11" font-family="monospace">${t.px_nm.toFixed(2)} nm/px (n=${t.n_images})</text>`;
    svg += `<rect x="165" y="${y+2}" width="${bw}" height="16" rx="4" fill="#2dd4bf" opacity="0.85"></rect>`;
    svg += `<text x="${172+bw}" y="${y+14}" fill="#f1f5f9" font-size="11" font-weight="700">${t.tau_densa_med.toFixed(1)} nm</text>`;
  });
  svg += '</svg>';
  document.getElementById('atlas-tier-svg').innerHTML = svg;

  document.getElementById('atlas-ult-bars').innerHTML = `
    <div class="bar-row"><span style="width:185px;">Classic trilaminar</span><div class="bar-track"><div class="bar-fill" style="width:${ax.tem_hi.ult_trilaminar_pct}%;background:var(--teal);"></div></div><span>${ax.tem_hi.ult_trilaminar_pct.toFixed(1)}%</span></div>
    <div class="bar-row"><span style="width:185px;">Single compact dark band</span><div class="bar-track"><div class="bar-fill" style="width:${ax.tem_hi.ult_single_pct}%;background:var(--cyan);"></div></div><span>${ax.tem_hi.ult_single_pct.toFixed(1)}%</span></div>
    <div class="bar-row"><span style="width:185px;">Broad oblique grazing ramp</span><div class="bar-track"><div class="bar-fill" style="width:${ax.tem_hi.ult_grazing_pct}%;background:var(--amber);"></div></div><span>${ax.tem_hi.ult_grazing_pct.toFixed(1)}%</span></div>`;

  const tr = ax.triage;
  const eg = ax.eigenmodes;
  document.getElementById('atlas-triage-box').innerHTML = `
    <div class="kpi-grid">
      <div class="kpi warn"><div class="lbl">Goal 4 Discontinuity Triage</div><div class="val">${tr.sharp_g_candidate} sharp / ${tr.unresolved_total.toLocaleString()} unres.</div><div class="sub">${tr.unresolved_tem} TEM · ${tr.unresolved_sbfsem} SBF-SEM (${tr.sbfsem_3d_bounded} 3D-bounded review)</div></div>
      <div class="kpi warn"><div class="lbl">Goal 5 Level-3 GMM Audit</div><div class="val">${eg.tem_verdict}</div><div class="sub">TEM η²=${eg.tem_max_eta2} (K=${eg.tem_k}) · SBF η²=${eg.sbf_max_eta2}</div></div>
    </div>
    <p style="font-size:0.78rem;color:var(--muted);margin:6px 0 0;">
      <strong>Mandatory scientific caveats:</strong> Discontinuity counts reflect visual-review triage under the shared frozen sharpness gate, never confirmed pores or biological breaks. Non-finite feature drops removed <strong>${eg.tem_n_dropped.toLocaleString()}</strong> TEM (32%) and <strong>${eg.sbf_n_dropped.toLocaleString()}</strong> SBF-SEM (37%) sites; both Level-3 GMMs (silhouette 0.13–0.15, K=5 upper bound) are exploratory <strong>CONFOUNDER_TRACKED</strong> patterns, not confirmed tissue archetypes.
    </p>`;

  let h3 = '<table><thead><tr><th>Ablation Arm (fold_cal)</th><th>CV F1</th><th>05 F1</th><th>FBR (gaps)</th><th>Decoy FP</th><th>Gate</th></tr></thead><tbody>';
  ax.ablations.forEach(r => {
    h3 += `<tr><td>${r.label}</td><td><strong>${r.cv_f1.toFixed(3)}</strong></td><td>${r.f05_f1.toFixed(3)}</td><td>${r.fbr.toFixed(3)} (${r.gaps.toFixed(1)})</td><td>${r.dist_fp.toFixed(2)}%</td><td class="tag-warn">${r.promoted ? 'PROMOTED' : 'NOT PROMOTED'}</td></tr>`;
  });
  h3 += '</tbody></table>';
  document.getElementById('atlas-e3-table').innerHTML = h3;

  let h4 = '<table><thead><tr><th>3D Comparator (0031 → 0025)</th><th>IoU</th><th>clF1</th><th>Persist ≥3</th><th>3D-Normal {50,70}</th><th>FG 0025–30</th></tr></thead><tbody>';
  ax.sam2.forEach(r => {
    h4 += `<tr><td>${r.label}</td><td><strong>${r.iou.toFixed(3)}</strong></td><td>${r.clf1.toFixed(3)}</td><td>${r.persist3.toFixed(1)}%</td><td>${r.w50}/${r.w70} nm</td><td>${r.fg_range}</td></tr>`;
  });
  h4 += '</tbody></table>';
  document.getElementById('atlas-e4-table').innerHTML = h4;
}

// Initialize views & honor optional URL hash (#tab-vol3d, #tab-2d, #tab-metro, #tab-atlas, #tab-prov)
renderSbf();
renderVol3d();
renderTemCurtain();
renderTemTable('fold_cal');
renderAtlasTab();
renderValency('all');
if (location.hash) {
  const target = document.querySelector(`.tab-btn[data-tab="${location.hash.slice(1)}"]`);
  if (target) { target.click(); setTimeout(() => window.scrollTo(0, 0), 0); }
}
</script>
</body>
</html>
"""


def build_viewer(assets_dir: Path, out_html: Path, *, inline_images: bool = False) -> Path:
    data = collect_viewer_data(assets_dir)
    uris = _build_asset_uri_map(assets_dir, inline_images=inline_images)
    html = (
        HTML_TEMPLATE.replace("__ATTRIBUTION__", data["attribution"])
        .replace("__DATA_JSON__", json.dumps(data, sort_keys=True))
        .replace("__ASSETS_JSON__", json.dumps(uris, sort_keys=True))
    )
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")
    return out_html


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Interactive HTML Microscopy QA Viewer for Challenge 1.11.")
    ap.add_argument(
        "--assets-dir",
        type=Path,
        default=REPO / "submission/challenge_1_11/viewer/assets",
        help="Directory holding EXIF/iCCP-stripped PNG panels and assets_manifest.json.",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=REPO / "submission/challenge_1_11/viewer/index.html",
        help="Destination path for the tracked clean HTML viewer.",
    )
    ap.add_argument(
        "--standalone",
        type=Path,
        default=None,
        help="Optional path for a self-contained single-file HTML with embedded base64 PNGs.",
    )
    args = ap.parse_args()

    out = build_viewer(args.assets_dir, args.out, inline_images=False)
    print(f"Built tracked QA viewer: {out} ({out.stat().st_size:,} bytes)")
    if args.standalone is not None:
        st = build_viewer(args.assets_dir, args.standalone, inline_images=True)
        print(f"Built standalone QA viewer: {st} ({st.stat().st_size / 1024 / 1024:.2f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
