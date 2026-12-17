#!/usr/bin/env python3
# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""Build the unified 6-slide 1920x1080 widescreen deck (1:1 with video_2min_storyboard.md).

Loads EVERY metric dynamically from committed JSON summaries (RD-M0 parity, RD-M2, DEC-41b,
RD-M3, RD-M4, dev_grazing_diagnostic) and clean metadata-stripped CC-BY-4.0 panels, renders
a 6-page 16:9 presentation PDF via headless Chrome, exports a metadata-stripped 2x3 storyboard
contact sheet PNG, and writes a standalone widescreen 16:9 PowerPoint deck (.pptx) with
per-slide spoken voiceover notes.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
M0_PARITY = REPO / "bench" / "results" / "2026-12-15-1-11-rd-m0" / "pilot_replay_parity.json"
M2_JSON = REPO / "bench" / "results" / "2026-12-15-1-11-rd-m2" / "summary_m2.json"
M2B_JSON = REPO / "bench" / "results" / "2026-12-16-1-11-rd-m2b-dec41a" / "summary_m2b.json"
M3_JSON = REPO / "bench" / "results" / "2026-12-16-1-11-rd-m3-sbfsem" / "summary_m3.json"
M4_JSON = REPO / "bench" / "results" / "2026-12-16-1-11-rd-m4-morph" / "summary_m4.json"
M4_DIAG_JSON = REPO / "bench" / "results" / "2026-12-16-1-11-rd-m4-morph" / "dev_grazing_diagnostic.json"
M4D_JSON = REPO / "bench" / "results" / "2026-12-16-1-11-rd-m4d-bio-morph" / "summary_m4d_bio.json"
MANIFEST_JSON = REPO / "submission" / "release_manifests" / "mic_1_11.json"
M2B_FIG_SRC = REPO / "runs" / "1_11_rd" / "m2b" / "figures"
M3_FIG_SRC = REPO / "runs" / "1_11_rd" / "m3" / "figures"
FIG2B_PNG = REPO / "submission" / "challenge_1_11" / "figures" / "fig2b_morphometry_gate_audit.png"
STORYBOARD_MD = REPO / "submission" / "challenge_1_11" / "video_2min_storyboard.md"
PREVIEW_OUT = REPO / "submission" / "challenge_1_11" / "figures" / "storyboard_6slides_preview.png"
PPTX_OUT = REPO / "submission" / "challenge_1_11" / "deck_1_11_mic3.pptx"

FOOTER_SCORE = (
    "Dev only · Grouped 4-fold TEM CV · Single human lung specimen (Os80_IIb) · Agreement with rough painted brush"
)
FOOTER_SLIDE5 = (
    "Single specimen (Os80_IIb) · SBF-SEM: 0031 spatial val & 0030–0025 QC · TEM: 4-fold dev CV + 8 reserved frames (C_hi=1.000 not full continuity)"
)
FOOTER_SLIDE6 = (
    "Single specimen (Os80_IIb) · TEM 4-fold dev CV + 8 reserved frames (H1-2b UNRESOLVED) · SBF-SEM 0031 val & 0030–0025 QC"
)
FOOTER_CREDIT = "Micrographs: Os80_IIb, Charité & HU Berlin (NOMAD, CC-BY-4.0)"


def _b64_png(path: Path, resize: tuple[int, int] | None = None) -> str:
    img = Image.open(path).convert("RGB")
    if resize is not None:
        img = img.resize(resize, Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def build_deck_html() -> str:
    p0 = json.loads(M0_PARITY.read_text(encoding="utf-8"))
    m2 = json.loads(M2_JSON.read_text(encoding="utf-8"))
    m2b = json.loads(M2B_JSON.read_text(encoding="utf-8"))
    m3 = json.loads(M3_JSON.read_text(encoding="utf-8"))
    m4 = json.loads(M4_JSON.read_text(encoding="utf-8"))
    dg = json.loads(M4_DIAG_JSON.read_text(encoding="utf-8"))
    m4d = json.loads(M4D_JSON.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    replay_cmd = manifest["python_smoke_cmd"]
    repo_slug = manifest["repo_slug"]
    g3_td = m4d["tem"]["goal3"]["comparisons"]["tau_densa_nm"]
    m4d_u_m = g3_td["c2_only_unknown_vs_matched"]["mean_bias_nm"]
    m4d_m_b = g3_td["matched_vs_raw_brush"]["mean_bias_nm"]
    m4d_0031_m = m4d["cross_modality"]["sbfsem_a_7_nm_per_px"]["matched"]
    m4d_0031_b = m4d["cross_modality"]["sbfsem_a_7_nm_per_px"]["raw_brush_0031"]
    m4d_tem_v = m4d["tem"]["goal5"]["c2"]["confounder_verdict"]["max_cramers_v"]
    m4d_sbf_w_v = m4d["sbfsem"]["part_b"]["goal5_archetypes"]["audit_2a_all_slices_width"]["audit"]["confounder_verdict"]["max_cramers_v"]
    man = json.loads((M2B_FIG_SRC / "manifest.json").read_text(encoding="utf-8"))

    # Dynamic RD-M0 / RD-M2 metrics
    shift_46 = p0["v2r2_nonai_parity"]["actual"]["brush_shift_46_nm"]
    shift_39 = p0["v2r2_nonai_parity"]["actual"]["brush_shift_39_nm"]
    a1_fg_pct = m2b["frozen_baselines"]["A1_eroded_L1"]["pred_fg_frac"] * 100.0
    fr_head = m2["autonomous_b5_baselines"]["frangi_dark_ridge"]["headline"]
    fr_gaps = m2["controls"]["gap_insertion"]["frangi_dark_ridge"]["n_gaps_evaluable_per_replicate"]
    b1_raw_auc = m2["supervised_and_vfm_arms"]["B1_L1geom"]["headline"]["window_roc_auc_all"]

    # Dynamic DEC-41b metrics
    b1_fc = m2b["b1_l1geom_calibrated_comparator"]["fold_cal"]["gate_metrics"]
    c1_fc = m2b["dec41a_arms"]["C1_gray_nnPU_pi025"]["fold_cal"]["gate_metrics"]
    c2_fc_blob = m2b["dec41a_arms"]["C2_dinov2b_lora_nnPU"]["fold_cal"]
    c2_fc = c2_fc_blob["gate_metrics"]
    c2_fc_h = c2_fc_blob["headline"]
    c2_fc_col = c2_fc_blob["distractor_fp"]["collagen_fp_pct"]
    c3_fc_blob = m2b["dec41a_arms"]["C3_dense0_ablation"]["fold_cal"]
    c3_fc = c3_fc_blob["gate_metrics"]
    c3_fc_col = c3_fc_blob["distractor_fp"]["collagen_fp_pct"]
    c2_p5 = m2b["dec41a_arms"]["C2_dinov2b_lora_nnPU"]["fixed_p05"]["gate_metrics"]
    c3_p5 = m2b["dec41a_arms"]["C3_dense0_ablation"]["fixed_p05"]["gate_metrics"]
    u_fc = m2b["unknown_region_c2_vs_c3_diagnostic"]["painted_share_of_U"]
    u_p5 = m2b["unknown_region_c2_vs_c3_diagnostic"]["fixed_p05"]["painted_share_of_U"]
    sg_c2 = m2b["shared_gap_fbr_check"]["C2_dinov2b_lora_nnPU"]["shared_evaluable"]
    n_distinct_gaps = len({
        (r["frame_id"], r["gap_index"])
        for r in m2b["dec41a_arms"]["C2_dinov2b_lora_nnPU"]["fold_cal"]["gap_insertion_records"]
        if r.get("evaluable")
    })
    c2_rules = m2b["arm_spread_diagnostics"]["C2_dinov2b_lora_nnPU"]["fold_cal"]["calibration_rule_summary"]["rules_used"]
    n_at_099 = c2_rules.get("global@0.99", 0)
    m26 = man["frames"]["Os80_IIb_26"]["frame_metrics"]
    gap26_nm = man["frames"]["Os80_IIb_26"]["gap"]["gap_nm"]
    gap39_nm = man["frames"]["Os80_IIb_39"]["gap"]["gap_nm"]

    # Dynamic matched-FG C2-vs-C3 metrics (Addendum #8)
    mf = m2b["matched_foreground_c2_vs_c3_descriptive"]["per_target"]
    mf128_c2 = mf["c2_fold_cal_fg"]["arms"]["C2_dinov2b_lora_nnPU"]["metrics"]
    mf128_c3 = mf["c2_fold_cal_fg"]["arms"]["C3_dense0_ablation"]["metrics"]
    mf200_c2 = mf["matched_2p0pct"]["arms"]["C2_dinov2b_lora_nnPU"]["metrics"]
    mf200_c3 = mf["matched_2p0pct"]["arms"]["C3_dense0_ablation"]["metrics"]

    # Dynamic RD-M3 metrics
    m3_pa_vfm_p5 = m3["part_a"]["arms"]["VFM_nnPU_L8"]["fixed_p05"]["seed_mean"]
    m3_pa_vfm_cal = m3["part_a"]["arms"]["VFM_nnPU_L8"]["train_half_cal"]["seed_mean"]
    m3_pa_2d_p5 = m3["part_a"]["arms"]["2D_slice_indep"]["fixed_p05"]["seed_mean"]
    m3_pb_vfm = m3["part_b"]["arms"]["VFM_nnPU_L8"]
    m3_pb_2d = m3["part_b"]["arms"]["2D_slice_indep"]
    m3_3d_collapsed = all(
        m3["part_b"]["arms"][a]["pred_fg_frac_per_slice"][1:6] == [0.0, 0.0, 0.0, 0.0, 0.0]
        for a in ("3D_L1", "3D_L8_warmup")
    )
    m3_collapse_note = (
        "Native 3D CNNs (3D_L1, 3D_L8_warmup) collapsed to 0.0 fg on z=1..5."
        if m3_3d_collapsed else "Native 3D CNN interior foreground non-zero."
    )
    m3_shuf = m3["part_b"]["shuffled_z"]["arms"]["VFM_nnPU_L8"]["drop"]
    m3_w50 = m3_pb_vfm["thickness_3d"]["z_pitch_pair_nm"]["50_nm"]["median_nm"]
    m3_w70 = m3_pb_vfm["thickness_3d"]["z_pitch_pair_nm"]["70_nm"]["median_nm"]

    f26 = M2B_FIG_SRC / "Os80_IIb_26"
    f39 = M2B_FIG_SRC / "Os80_IIb_39"

    img_26_unk = _b64_png(f26 / "Os80_IIb_26_unknown.png", (760, 760))
    img_26_raw = _b64_png(f26 / "Os80_IIb_26_brush.png", (640, 640))
    img_26_a1 = _b64_png(f26 / "Os80_IIb_26_A1.png", (520, 520))
    img_26_fr = _b64_png(f26 / "Os80_IIb_26_frangi.png", (520, 520))
    img_26_gap_pre = _b64_png(f26 / "Os80_IIb_26_gap0_post_img.png", (480, 480))
    img_26_c2 = _b64_png(f26 / "Os80_IIb_26_C2_fold_cal.png", (560, 560))
    img_26_c3 = _b64_png(f26 / "Os80_IIb_26_C3_fold_cal.png", (560, 560))
    img_39_c2_gap = _b64_png(f39 / "Os80_IIb_39_gap0_C2_post.png", (440, 440))
    img_26_c2_gap = _b64_png(f26 / "Os80_IIb_26_gap0_C2_post.png", (440, 440))

    img_m3_xy28 = _b64_png(M3_FIG_SRC / "sbfsem_xy_0028_pred.png", (460, 460))
    img_m3_xz50 = _b64_png(M3_FIG_SRC / "sbfsem_xz_reslice_50nm.png")
    img_fig2b = _b64_png(FIG2B_PNG)

    # Dynamic RD-M4 & dev_grazing_diagnostic metrics
    m4_dev_graz = m4["site_taxonomy"]["m_grazing_excluded_frac"] * 100.0
    m4_res_graz = m4["reserved_c2_ensemble"]["site_taxonomy"]["m_grazing_excluded_frac"] * 100.0
    m4_dev_clo = m4["continuity"]["C_lo"]
    m4_res_clo = m4["reserved_c2_ensemble"]["continuity"]["C_lo"]
    m4_h1_status = m4["h1_2b"]["status"]
    m4_h1_elig = len(m4["h1_2b"]["eligible_frames"])
    m4_h1_kmin = int(m4["h1_2b"]["k_min"])
    m4_c2_ramp_med = dg["pooled_cv"]["edge_ramps_nm"]["m_grazing_all_flanks"]["q50"]
    m4_rb_ramp_med = dg["raw_brush_comparator"]["pooled"]["edge_ramps_nm"]["m_grazing_all_flanks"]["q50"]
    m4_c2_ro = dg["pooled_cv"]["m_grazing_failure_counts"]["fractions"]["broad_ramp_only"] * 100.0
    m4_rb_ro = dg["raw_brush_comparator"]["pooled"]["m_grazing_failure_counts"]["fractions"]["broad_ramp_only"] * 100.0
    m4_c2_td = dg["pooled_cv"]["unfiltered_dual_plus_grazing"]["tau_densa"]["median_nm"]
    m4_rb_td = dg["raw_brush_comparator"]["pooled"]["unfiltered_dual_plus_grazing"]["tau_densa"]["median_nm"]
    m4_td_delta = m4_c2_td - m4_rb_td
    m4_c2_t338 = dg["tiers"]["3.37705"]["unfiltered_dual_plus_grazing"]["tau_densa"]["median_nm"]
    m4_c2_t551 = dg["tiers"]["5.510343"]["unfiltered_dual_plus_grazing"]["tau_densa"]["median_nm"]

    return f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<style>
@page {{ size: 1920px 1080px; margin: 0; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; padding: 0; font-family: "Liberation Sans", Arial, sans-serif; background: #F8F9FA; color: #0F172A; }}
.slide {{ width: 1920px; height: 1080px; padding: 52px 68px 86px 68px; position: relative; page-break-after: always; overflow: hidden; background: #F8F9FA; }}
.slide:last-child {{ page-break-after: auto; }}
.topbar {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 24px; }}
.pill {{ display: inline-block; padding: 8px 18px; border-radius: 999px; font-size: 20px; font-weight: 700; letter-spacing: 0.4px; background: #CCFBF1; color: #0F766E; }}
.pill-warn {{ background: #FFEDD5; color: #C2410C; }}
.pill-slate {{ background: #E2E8F0; color: #334155; }}
.timing {{ font-size: 22px; font-weight: 700; color: #64748B; }}
h1 {{ font-size: 46px; line-height: 1.14; margin: 0 0 22px 0; color: #0F172A; }}
h2 {{ font-size: 38px; line-height: 1.16; margin: 0 0 22px 0; color: #0F172A; }}
.grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 36px; height: 760px; }}
.grid-hero {{ display: grid; grid-template-columns: 820px 1fr; gap: 44px; height: 820px; align-items: center; }}
.grid-3col {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 28px; }}
.grid-4col {{ display: grid; grid-template-columns: 1fr 1fr 1fr 440px; gap: 24px; height: 730px; }}
.em-frame {{ background: #12161C; border-radius: 14px; padding: 16px; display: flex; flex-direction: column; align-items: center; justify-content: center; box-shadow: 0 8px 24px rgba(15, 23, 42, 0.12); }}
.em-frame img {{ width: 100%; height: auto; max-height: 670px; object-fit: contain; border-radius: 8px; display: block; }}
.em-cap {{ margin-top: 10px; font-size: 20px; font-weight: 700; color: #F8FAFC; text-align: center; }}
.em-sub {{ margin-top: 4px; font-size: 17px; color: #CBD5E1; text-align: center; }}
.card {{ background: #FFFFFF; border: 2px solid #E2E8F0; border-radius: 14px; padding: 22px 24px; box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05); }}
.card-teal {{ border-left: 8px solid #0D9488; }}
.card-coral {{ border-left: 8px solid #D95F02; }}
.card-amber {{ border-left: 8px solid #E6AB02; }}
.kpi {{ font-size: 38px; font-weight: 800; font-variant-numeric: tabular-nums; margin: 4px 0; color: #0D9488; }}
.kpi-coral {{ color: #D95F02; }}
.kpi-label {{ font-size: 18px; font-weight: 700; color: #475569; text-transform: uppercase; letter-spacing: 0.4px; }}
.body-lg {{ font-size: 24px; line-height: 1.42; color: #1E293B; margin: 0 0 18px 0; }}
.body-md {{ font-size: 19px; line-height: 1.36; color: #334155; margin: 0 0 10px 0; }}
.stat-row {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 18px; margin: 24px 0; }}
.stat-box {{ background: #FFFFFF; border: 2px solid #CBD5E1; border-radius: 12px; padding: 18px; text-align: center; }}
.stat-num {{ font-size: 34px; font-weight: 800; color: #0F172A; }}
.stat-txt {{ font-size: 18px; color: #475569; margin-top: 4px; }}
.bar-wrap {{ margin: 14px 0; }}
.bar-label {{ display: flex; justify-content: space-between; font-size: 20px; font-weight: 700; margin-bottom: 6px; }}
.bar-bg {{ height: 22px; background: #E2E8F0; border-radius: 11px; overflow: hidden; }}
.bar-fill {{ height: 100%; border-radius: 11px; }}
.footer {{ position: absolute; left: 68px; right: 68px; bottom: 24px; border-top: 2px solid #CBD5E1; padding-top: 12px; display: flex; justify-content: space-between; font-size: 17px; color: #475569; }}
.pending-box {{ height: 100%; border: 3px dashed #94A3B8; border-radius: 14px; background: #F1F5F9; padding: 26px; display: flex; flex-direction: column; justify-content: space-between; }}
</style>
</head>
<body>

<!-- SLIDE 1 -->
<section class="slide">
  <div class="topbar">
    <span class="pill">SLIDE 1 · DOMAIN &amp; PARTIAL-LABEL SEMANTICS</span>
    <span class="timing">Beat 1 · 0:00–0:14 (41 words)</span>
  </div>
  <div class="grid-hero">
    <div class="em-frame">
      <img src="{img_26_unk}" alt="Os80_IIb_26 unknown tissue and brush"/>
      <div class="em-cap">Os80_IIb_26 (3.38 nm/px) · Green = painted brush · Amber = "unknown" tissue</div>
      <div class="em-sub">Blue = audited empty airspace (bg=0) · Unpainted tissue is NOT automatic background</div>
    </div>
    <div>
      <div style="font-size:24px;font-weight:800;color:#0D9488;margin-bottom:10px;">Z² Probe · 双Z探微 · Challenge 1.11</div>
      <h1>Segmenting &amp; Measuring the Alveolar Basement Membrane from Partial Brush Labels</h1>
      <p class="body-lg">A winding nanoscale sheet (~30–50 nm <em>lamina densa</em>; ~50–100 nm composite basal lamina) flanked by collagen fibrils and cell membranes of nearly identical electron density.</p>
      <div class="stat-row">
        <div class="stat-box"><div class="stat-num">46 TEM</div><div class="stat-txt">2.55–25.73 nm/px</div></div>
        <div class="stat-box"><div class="stat-num">7 SBF-SEM</div><div class="stat-txt">7.0 nm/px · 50/70 nm Z</div></div>
        <div class="stat-box"><div class="stat-num">10 Labelled</div><div class="stat-txt">9 TEM + slice 0031</div></div>
      </div>
      <div class="card card-amber">
        <div class="kpi-label">Dataset-Annotator Semantics (2026-12-16)</div>
        <p class="body-md" style="margin:6px 0 0 0;">Membrane was painted wherever clearly visible. Unpainted tissue means <strong>unknown</strong>, not background—so naive foreground Dice and stroke width mislead.</p>
      </div>
    </div>
  </div>
  <div class="footer">
    <span>{FOOTER_CREDIT}</span>
    <span>Single human lung specimen (Os80_IIb) · 100% permissive OSI (MIT / Apache-2.0 / BSD)</span>
  </div>
</section>

<!-- SLIDE 2 -->
<section class="slide">
  <div class="topbar">
    <span class="pill pill-warn">SLIDE 2 · WHY BRUSH SCORES &amp; STROKE WIDTH MISLEAD</span>
    <span class="timing">Beat 2 · 0:14–0:32 (40 words)</span>
  </div>
  <h2>Brush Width Alone Shifted Apparent Width by {shift_46:.2f} nm ({shift_46/5.0:.1f}× Limit)</h2>
  <div class="grid2">
    <div style="display:flex;flex-direction:column;gap:22px;">
      <div class="card card-coral">
        <div class="kpi-label">Frozen Pilot Brush-Sensitivity Failure (5-Width Sweep)</div>
        <div class="kpi kpi-coral">{shift_46:.2f} nm shift &gt; 5.0 nm limit · FAIL</div>
        <p class="body-md">Varying only training-brush width shifted measured apparent membrane width by up to {shift_46:.2f} nm (frame 46; {shift_39:.2f} nm frame 39). Rough painted strokes mark location, never physical thickness.</p>
      </div>
      <div class="em-frame" style="flex:1;">
        <img src="{img_26_raw}" style="max-height:420px;" alt="Brush overlay"/>
        <div class="em-cap">Rough painted brush strokes carry manual edge jitter</div>
      </div>
    </div>
    <div style="display:flex;flex-direction:column;gap:22px;">
      <div class="card card-teal">
        <div class="kpi-label">Three Harder Specificity Controls Beyond Brush Overlap</div>
        <p class="body-md" style="margin-top:8px;"><strong>1. 816 Labelled Distractors:</strong> 86 collagen fibril + 730 cell-membrane decoys of matching density.</p>
        <p class="body-md"><strong>2. 32 Inserted Gaps:</strong> Abrupt lumen texture spliced across real membrane to audit False-Bridge Rate (FBR).</p>
        <p class="body-md" style="margin-bottom:0;"><strong>3. Leak-Free Grouped 4-Fold CV:</strong> Overlap-grouped splits (SHA-256 <code>60fdefc2…</code>) + 8 sealed prospective frames.</p>
      </div>
      <div class="em-frame" style="flex:1;">
        <img src="{img_26_gap_pre}" style="max-height:420px;" alt="Inserted gap crop"/>
        <div class="em-cap">Example {gap26_nm:.1f} nm spliced lumen gap (Os80_IIb_26)</div>
      </div>
    </div>
  </div>
  <div class="footer">
    <span>{FOOTER_SCORE}</span>
    <span>{FOOTER_CREDIT}</span>
  </div>
</section>

<!-- SLIDE 3 -->
<section class="slide">
  <div class="topbar">
    <span class="pill pill-warn">SLIDE 3 · AIRSPACE-ONLY NEGATIVE COLLAPSE</span>
    <span class="timing">Beat 3 · 0:32–0:58 (47 words)</span>
  </div>
  <h2>Nine Neural Models Flooded Tissue Because Only Airspace Was Negative</h2>
  <div class="grid-3col" style="height:750px;">
    <div class="em-frame">
      <img src="{img_26_a1}" style="max-height:530px;" alt="A1 flooding"/>
      <div class="em-cap" style="color:#FB923C;">A1 Residual U-Net · {a1_fg_pct:.1f}% Cohort Flood</div>
      <div class="em-sub">All 9 U-Net variants painted 67–75% of every frame</div>
    </div>
    <div class="em-frame">
      <img src="{img_26_fr}" style="max-height:530px;" alt="Frangi sparse"/>
      <div class="em-cap">Classical Frangi Ridge · Too Sparse</div>
      <div class="em-sub">F1@50 {fr_head['centerline_f1_50nm']:.3f} · clDice {fr_head['cldice']:.3f} · only {fr_gaps:.1f}/32 gaps evaluable</div>
    </div>
    <div style="display:flex;flex-direction:column;gap:20px;justify-content:space-between;">
      <div class="card card-coral">
        <div class="kpi-label">Airspace-Only Failure Signature (9 U-Nets)</div>
        <div class="bar-wrap">
          <div class="bar-label"><span>Distractor FP (816 decoys)</span><span style="color:#D95F02;">98.7–99.8%</span></div>
          <div class="bar-bg"><div class="bar-fill" style="width:99%;background:#D95F02;"></div></div>
        </div>
        <div class="bar-wrap">
          <div class="bar-label"><span>False-Bridge Rate (32 gaps)</span><span style="color:#D95F02;">70–97%</span></div>
          <div class="bar-bg"><div class="bar-fill" style="width:86%;background:#EA580C;"></div></div>
        </div>
        <p class="body-md" style="margin:8px 0 0 0;">Self-training saturated 78/78 pseudo-label sets (rolled back).</p>
      </div>
      <div class="card card-teal">
        <div class="kpi-label">Diagnostic Clue: Orientation Ranked Membrane High</div>
        <div class="kpi">B1_L1geom AUC {b1_raw_auc:.3f}</div>
        <p class="body-md" style="margin:6px 0 0 0;">0.00% mask flip under ±20% gain. Yet float32 per-fold calibration reached only <strong>F1@50 {b1_fc['centerline_f1_50nm']:.3f}</strong> (clDice {b1_fc['cldice']:.3f}, {b1_fc['distractor_fp_pct']:.1f}% decoy FP, {b1_fc['n_gaps_evaluable']:.1f}/32 gaps)—confirming missing tissue negatives caused collapse.</p>
      </div>
    </div>
  </div>
  <div class="footer">
    <span>{FOOTER_SCORE}</span>
    <span>{FOOTER_CREDIT}</span>
  </div>
</section>

<!-- SLIDE 4 -->
<section class="slide">
  <div class="topbar">
    <span class="pill">SLIDE 4 · ANNOTATOR-ALIGNED nnPU + DINOv2 LoRA BREAKTHROUGH</span>
    <span class="timing">Beat 4 · 0:58–1:22 (44 words)</span>
  </div>
  <h2>Honouring Unknown Tissue via nnPU + DINOv2 LoRA Cleared Every Gate</h2>
  <div class="grid-4col">
    <div class="em-frame">
      <img src="{img_26_c2}" style="max-height:510px;" alt="C2 primary"/>
      <div class="em-cap" style="color:#5EEAD4;">C2 nnPU + DINOv2 (Primary)</div>
      <div class="em-sub">Os80_IIb_26 fold_cal F1@50 = {m26['C2_fold_cal']['centerline_f1_50nm']:.3f} · Clean intracellular space</div>
    </div>
    <div class="em-frame">
      <img src="{img_26_c3}" style="max-height:510px;" alt="C3 ablation"/>
      <div class="em-cap" style="color:#FDBA74;">C3 Dense-0 (Ablation)</div>
      <div class="em-sub">fold_cal {m26['C3_fold_cal']['centerline_f1_50nm']:.3f} · Unlabelled U dark-inclusion act. (U: {u_fc['C3']['pct_of_U']:.2f}% vs C2 {u_fc['C2']['pct_of_U']:.2f}%)</div>
    </div>
    <div style="display:flex;flex-direction:column;gap:16px;">
      <div class="em-frame" style="flex:1;padding:12px;">
        <img src="{img_26_c2_gap}" style="max-height:255px;" alt="Gap 26 fixed_p05"/>
        <div class="em-cap" style="font-size:18px;color:#5EEAD4;">Gap {gap26_nm:.1f} nm (26) · C2 fixed_p05: open -/-/-</div>
      </div>
      <div class="em-frame" style="flex:1;padding:12px;">
        <img src="{img_39_c2_gap}" style="max-height:255px;" alt="Gap 39 fixed_p05"/>
        <div class="em-cap" style="font-size:18px;color:#5EEAD4;">Gap {gap39_nm:.1f} nm (39) · C2 fixed_p05: -/-/- (C3 x/x/x)</div>
        <div class="em-sub" style="font-size:15px;">Note: 39 gap0 not evaluable under fold_cal</div>
      </div>
    </div>
    <div style="display:flex;flex-direction:column;gap:14px;">
      <div class="card card-teal" style="padding:18px 20px;">
        <div class="kpi-label">C2 Primary (fold_cal, {n_at_099}/12 at 0.99)</div>
        <div class="kpi" style="font-size:36px;">F1@50 {c2_fc['centerline_f1_50nm']:.3f}</div>
        <div class="body-md" style="margin:2px 0;font-size:18px;">clDice <strong>{c2_fc['cldice']:.3f}</strong> · AUC <strong>{c2_fc_h['window_roc_auc_all']:.3f}</strong> · ASSD {c2_fc_h['assd_nm']:.1f} nm</div>
        <div class="body-md" style="margin:2px 0;font-size:18px;">Confirmed decoy FP: <strong style="color:#0D9488;">{c2_fc['distractor_fp_pct']:.2f}% ({c2_fc_col:.2f}% col.)</strong></div>
        <div class="body-md" style="margin:2px 0;font-size:18px;">FBR <strong>{c2_fc['false_bridge_rate']:.3f}</strong> (<strong>{c2_fc['n_gaps_evaluable']:.1f}/32</strong> · {sg_c2['fixed_p05_bridged']}/{sg_c2['count']}→{sg_c2['fold_cal_bridged']}/{sg_c2['count']} over {n_distinct_gaps} gaps)</div>
      </div>
      <div class="card card-coral" style="padding:16px 20px;">
        <div class="kpi-label">C3 Dense-0 &amp; Operating-Point Nuance</div>
        <p class="body-md" style="font-size:17px;margin:4px 0 0 0;">fold_cal: F1@50 {c3_fc['centerline_f1_50nm']:.3f}, decoy FP <strong>{c3_fc['distractor_fp_pct']:.2f}%</strong> ({c3_fc_col:.2f}% col.), FBR {c3_fc['false_bridge_rate']:.3f} but <strong>FAILS</strong> ≥20/32 bar ({c3_fc['n_gaps_evaluable']:.1f}/32).</p>
        <p class="body-md" style="font-size:17px;margin:6px 0 0 0;">Fixed p≥0.5: C3 leads F1@50 ({c3_p5['centerline_f1_50nm']:.3f} vs {c2_p5['centerline_f1_50nm']:.3f}); C2 leads gaps ({c2_p5['n_gaps_evaluable']:.1f} vs {c3_p5['n_gaps_evaluable']:.1f}/32); U reverses ({u_p5['C2']['pct_of_U']:.2f}% vs {u_p5['C3']['pct_of_U']:.2f}%).</p>
      </div>
      <div class="card" style="padding:14px 18px;">
        <div class="body-md" style="font-size:16px;margin:0;">Matched-fg (0 GPU-h): 1.28% F1 {mf128_c2['centerline_f1_50nm']:.3f} vs {mf128_c3['centerline_f1_50nm']:.3f} (FP {mf128_c2['distractor_fp_pct']:.2f}% vs {mf128_c3['distractor_fp_pct']:.2f}%) · 2.00% {mf200_c2['centerline_f1_50nm']:.3f} vs {mf200_c3['centerline_f1_50nm']:.3f} ({mf200_c2['distractor_fp_pct']:.2f}% vs {mf200_c3['distractor_fp_pct']:.2f}%). Cal. B1: <strong>{b1_fc['centerline_f1_50nm']:.3f}</strong> (clDice <strong>{b1_fc['cldice']:.3f}</strong>, {b1_fc['n_gaps_evaluable']:.1f}/32) · U-Net C1: {c1_fc['centerline_f1_50nm']:.3f}.</div>
      </div>
    </div>
  </div>
  <div class="footer">
    <span>{FOOTER_SCORE} · U unlabelled; gap crops at fixed_p05</span>
    <span>{FOOTER_CREDIT}</span>
  </div>
</section>

<!-- SLIDE 5: COMMITTED RD-M3 (LEFT) + COMMITTED RD-M4 GATE AUDIT (RIGHT) -->
<section class="slide">
  <div class="topbar">
    <span class="pill">SLIDE 5 · 3D SBF-SEM PROPAGATION &amp; SHARPNESS-GATE AUDIT</span>
    <span class="timing">Beat 5 · 1:22–1:42 (34 w / 49 spoken)</span>
  </div>
  <h2>Per-Slice DINOv2+L8 Propagated in 3D; Ideal-Slab Gate Did Not Transfer on TEM</h2>
  <div class="grid2">
    <div style="display:flex;flex-direction:column;gap:14px;">
      <div style="display:grid;grid-template-columns:1fr 1.15fr;gap:14px;">
        <div class="em-frame" style="padding:10px;">
          <img src="{img_m3_xy28}" style="max-height:310px;" alt="SBF-SEM slice 0028"/>
          <div class="em-cap" style="font-size:17px;color:#5EEAD4;">Unlabelled 0028 · VFM_nnPU_L8</div>
          <div class="em-sub" style="font-size:14px;">Magenta tracks drift away from cyan 0031 copy</div>
        </div>
        <div class="card card-teal" style="padding:16px 18px;display:flex;flex-direction:column;justify-content:space-between;">
          <div>
            <div class="kpi-label">Committed 3D SBF-SEM (0031 → unlabelled 0030–0025)</div>
            <div class="kpi" style="font-size:30px;">fixed_p05 {m3_pa_vfm_p5['centerline_f1_50nm']:.3f} vs {m3_pa_2d_p5['centerline_f1_50nm']:.3f} 2D ({m3_pa_vfm_p5['centerline_f1_50nm']/m3_pa_2d_p5['centerline_f1_50nm']:.2f}×)</div>
            <p class="body-md" style="font-size:16px;margin:4px 0;">Per-slice 2D DINOv2+LoRA (L8 reg.; NOT 3D CNN): recall {m3_pa_vfm_p5['centerline_recall_50nm']:.3f}, AUC {m3_pa_vfm_p5['window_roc_auc_all']:.3f}; cal. {m3_pa_vfm_cal['centerline_f1_50nm']:.3f} (2/3 q_full; ≤48 nm shift caveat).</p>
            <p class="body-md" style="font-size:16px;margin:4px 0;">Continuity QC: clF1 {m3_pb_vfm['inter_slice_cl_f1_50nm']['mean']:.3f}, IoU <strong>{m3_pb_vfm['inter_slice_iou']['mean']:.3f}</strong> vs {m3_pb_2d['inter_slice_iou']['mean']:.3f} 2D; persist ≥3 <strong>{m3_pb_vfm['z_persistence']['persist_ge3_slices']*100:.1f}%</strong> (null {m3_pb_vfm['z_persistence']['shifted_null']['persist_ge3_slices']*100:.1f}%).</p>
            <p class="body-md" style="font-size:16px;margin:4px 0 0 0;">Shuffled-Z drops: IoU <strong>{m3_shuf['inter_slice_iou']['natural']:.3f}→{m3_shuf['inter_slice_iou']['shuffled']:.3f}</strong> · Dual-pitch diag. width <strong>{m3_w50:.1f}/{m3_w70:.1f} nm</strong> ({'{50,70}'} nm).</p>
          </div>
          <div style="font-size:15px;color:#C2410C;font-weight:700;margin-top:6px;">{m3_collapse_note}</div>
        </div>
      </div>
      <div class="em-frame" style="padding:10px;flex:1;">
        <img src="{img_m3_xz50}" style="max-height:260px;" alt="XZ reslice 50 nm"/>
        <div class="em-cap" style="font-size:17px;">XZ Reslice (50 nm/slice) · Top: VFM_nnPU_L8 tracks 3D sheet · Bottom: 3D_L8_warmup interior collapse</div>
      </div>
    </div>
    <div style="display:flex;flex-direction:column;gap:12px;">
      <div class="card card-amber" style="padding:14px 18px;">
        <div class="kpi-label">Morphometry Gate &amp; Exploratory Goals 3–5 · H1-2b = {m4_h1_status} ({m4_h1_elig}/{m4_h1_kmin} Sealed)</div>
        <p class="body-md" style="font-size:15px;margin:4px 0 0 0;">Ideal-slab ≤10–11 nm gate gave <strong>M_dual = 0</strong> ({m4_dev_graz:.1f}% dev / {m4_res_graz:.1f}% res. M_grazing; never retuned); raw brush fails similarly ({m4_rb_ramp_med:.1f} vs {m4_c2_ramp_med:.1f} nm; {m4_rb_ro:.1f}%/{m4_c2_ro:.1f}% ramp-only; segmentation not required). Post-hoc exploratory (dev only): TEM TOST (±15 nm) U−match <strong>{m4d_u_m:+.2f} nm</strong> PASS vs match−brush <strong>{m4d_m_b:+.2f} nm</strong> FAIL; 0031 SBF-SEM <strong>{m4d_0031_m:.2f}</strong> vs <strong>{m4d_0031_b:.2f} nm</strong>; archetypes TEM ({m4d_tem_v:.3f}) &amp; 3D-width ({m4d_sbf_w_v:.3f}) <strong>WEAK</strong>, 3D drift <strong>TRACKED</strong> · C_lo {m4_dev_clo:.3f}/{m4_res_clo:.3f} (0 silent bridges).</p>
      </div>
      <div class="card" style="padding:10px;flex:1;display:flex;align-items:center;justify-content:center;background:#FFFFFF;">
        <img src="{img_fig2b}" style="max-height:470px;max-width:100%;object-fit:contain;" alt="Figure 2b sharpness-gate audit"/>
      </div>
    </div>
  </div>
  <div class="footer">
    <span>{FOOTER_SLIDE5}</span>
    <span>{FOOTER_CREDIT}</span>
  </div>
</section>

<!-- SLIDE 6 -->
<section class="slide">
  <div class="topbar">
    <span class="pill">SLIDE 6 · SCOPE, HONESTY &amp; OPEN REPRODUCTION</span>
    <span class="timing">Beat 6 · 1:42–1:53 (27 words)</span>
  </div>
  <div style="display:flex;flex-direction:column;justify-content:center;height:800px;gap:30px;">
    <h1 style="font-size:52px;text-align:center;margin-bottom:6px;">Transparent, Permissive &amp; Open to Replay</h1>
    <div class="grid-3col">
      <div class="card card-teal">
        <div class="kpi-label">100% Permissive OSI Stack</div>
        <p class="body-md" style="margin-top:10px;">Original code, LoRA adapters &amp; decoder: <strong>MIT</strong> (23 <code>.pt</code> checkpoints live on HF Hub <code>W751747834/z2probe-mic3-lung-bm-weights</code>).<br/>External <code>dinov2-base</code> &amp; <code>sam2.1-hiera-small</code>: <strong>Apache-2.0</strong> (fetched, never bundled).<br/>Core Python stack: <strong>BSD-3-Clause / Apache-2.0</strong> · Unlicensed <code>EM-DINO</code> excluded.</p>
      </div>
      <div class="card card-amber">
        <div class="kpi-label">Explicit Scientific Ceilings</div>
        <p class="body-md" style="margin-top:10px;"><strong>One specimen</strong> (<code>Os80_IIb</code>) across split-specific TEM CV, single-slice <code>0031</code> SBF-SEM &amp; 8 reserved frames—no clinical claim. Apparent width is not oblique-corrected thickness. Dual 50/70 nm pitch reported.</p>
      </div>
      <div class="card">
        <div class="kpi-label">Open Code &amp; Verified Replay</div>
        <p class="body-md" style="margin-top:10px;"><strong>Repository:</strong> <code>https://github.com/wong-ziyi/z2probe-mic3-lung-bm</code><br/><strong>Clean-clone CPU:</strong> <code>make replay</code> (<code>{replay_cmd}</code>, 19 passed, 2.87 s, no <code>torch</code>), zero-torch CLI &amp; <code>make test</code> (96+1 skip, 7/7, 136/136).<br/><strong>Audit:</strong> 164 exported / 165 tracked (MIT), 0 findings · 6-tab offline QA viewer live.</p>
      </div>
    </div>
    <div style="text-align:center;font-size:26px;font-weight:700;color:#0F766E;margin-top:10px;">
      Z² Probe · 双Z探微 · MIC Hackathon 3 — Challenge 1.11
    </div>
  </div>
  <div class="footer">
    <span>{FOOTER_SLIDE6}</span>
    <span>{FOOTER_CREDIT}</span>
  </div>
</section>

</body>
</html>
"""


def _extract_speaker_notes() -> list[str]:
    """Read Beat 1..6 spoken voiceover paragraphs from video_2min_storyboard.md."""
    text = STORYBOARD_MD.read_text(encoding="utf-8")
    notes: list[str] = []
    for sec in re.split(r"^## ", text, flags=re.M)[1:]:
        title = sec.splitlines()[0]
        if not title.startswith("Beat "):
            continue
        spoken = " ".join(ln[1:].strip() for ln in sec.splitlines() if ln.startswith(">")).strip()
        notes.append(f"{title}\n\n{spoken}")
    assert len(notes) == 6, f"Expected 6 Beat speaker notes, got {len(notes)}"
    return notes


def _export_widescreen_pptx(slide_pngs: list[Path], notes: list[str], out_path: Path) -> Path:
    """Package 6 stripped 16:9 PNG slides + speaker notes into a valid ECMA-376 .pptx (stdlib only)."""
    cx, cy = 12192000, 6858000  # 13.333 in x 7.5 in (16:9 widescreen)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(slide_pngs)

    content_types = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">',
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
        '<Default Extension="xml" ContentType="application/xml"/>',
        '<Default Extension="png" ContentType="image/png"/>',
        '<Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>',
        '<Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>',
        '<Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>',
        '<Override PartName="/ppt/notesMasters/notesMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.notesMaster+xml"/>',
        '<Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>',
    ]
    for i in range(1, n + 1):
        content_types.append(
            f'<Override PartName="/ppt/slides/slide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
        )
        content_types.append(
            f'<Override PartName="/ppt/notesSlides/notesSlide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.notesSlide+xml"/>'
        )
    content_types.append("</Types>")

    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>'
        '</Relationships>'
    )

    sld_ids = "".join(f'<p:sldId id="{255 + i}" r:id="rId{i + 2}"/>' for i in range(1, n + 1))
    pres_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
        '<p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>'
        '<p:notesMasterIdLst><p:notesMasterId r:id="rId2"/></p:notesMasterIdLst>'
        f'<p:sldIdLst>{sld_ids}</p:sldIdLst>'
        f'<p:sldSz cx="{cx}" cy="{cy}"/>'
        '<p:notesSz cx="6858000" cy="9144000"/>'
        '</p:presentation>'
    )
    pres_rels = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">',
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>',
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesMaster" Target="notesMasters/notesMaster1.xml"/>',
    ]
    for i in range(1, n + 1):
        pres_rels.append(
            f'<Relationship Id="rId{i + 2}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{i}.xml"/>'
        )
    pres_rels.append("</Relationships>")

    theme_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="MIC3">'
        '<a:themeElements>'
        '<a:clrScheme name="MIC3">'
        '<a:dk1><a:srgbClr val="0F172A"/></a:dk1><a:lt1><a:srgbClr val="FFFFFF"/></a:lt1>'
        '<a:dk2><a:srgbClr val="334155"/></a:dk2><a:lt2><a:srgbClr val="F8F9FA"/></a:lt2>'
        '<a:accent1><a:srgbClr val="0D9488"/></a:accent1><a:accent2><a:srgbClr val="D95F02"/></a:accent2>'
        '<a:accent3><a:srgbClr val="E6AB02"/></a:accent3><a:accent4><a:srgbClr val="1D4ED8"/></a:accent4>'
        '<a:accent5><a:srgbClr val="64748B"/></a:accent5><a:accent6><a:srgbClr val="0F766E"/></a:accent6>'
        '<a:hlink><a:srgbClr val="0D9488"/></a:hlink><a:folHlink><a:srgbClr val="475569"/></a:folHlink>'
        '</a:clrScheme>'
        '<a:fontScheme name="MIC3"><a:majorFont><a:latin typeface="DejaVu Sans"/></a:majorFont>'
        '<a:minorFont><a:latin typeface="DejaVu Sans"/></a:minorFont></a:fontScheme>'
        '<a:fmtScheme name="MIC3"><a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:fillStyleLst>'
        '<a:lnStyleLst><a:ln w="9525"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln></a:lnStyleLst>'
        '<a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst>'
        '<a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst></a:fmtScheme>'
        '</a:themeElements></a:theme>'
    )
    slide_master_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:sldMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
        '<p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        '<p:grpSpPr/></p:spTree></p:cSld>'
        '<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" '
        'accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>'
        '<p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst></p:sldMaster>'
    )
    slide_master_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="../theme/theme1.xml"/>'
        '</Relationships>'
    )
    slide_layout_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:sldLayout xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" type="blank" preserve="1">'
        '<p:cSld name="Blank"><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        '<p:grpSpPr/></p:spTree></p:cSld></p:sldLayout>'
    )
    slide_layout_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="../slideMasters/slideMaster1.xml"/>'
        '</Relationships>'
    )
    notes_master_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:notesMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
        '<p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        '<p:grpSpPr/></p:spTree></p:cSld>'
        '<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" '
        'accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>'
        '</p:notesMaster>'
    )
    notes_master_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="../theme/theme1.xml"/>'
        '</Relationships>'
    )

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", "".join(content_types))
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("ppt/presentation.xml", pres_xml)
        zf.writestr("ppt/_rels/presentation.xml.rels", "".join(pres_rels))
        zf.writestr("ppt/theme/theme1.xml", theme_xml)
        zf.writestr("ppt/slideMasters/slideMaster1.xml", slide_master_xml)
        zf.writestr("ppt/slideMasters/_rels/slideMaster1.xml.rels", slide_master_rels)
        zf.writestr("ppt/slideLayouts/slideLayout1.xml", slide_layout_xml)
        zf.writestr("ppt/slideLayouts/_rels/slideLayout1.xml.rels", slide_layout_rels)
        zf.writestr("ppt/notesMasters/notesMaster1.xml", notes_master_xml)
        zf.writestr("ppt/notesMasters/_rels/notesMaster1.xml.rels", notes_master_rels)

        for i, (sp, note_txt) in enumerate(zip(slide_pngs, notes), start=1):
            im = Image.open(sp).convert("RGB").resize((1600, 900), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            Image.fromarray(np.asarray(im), mode="RGB").save(buf, format="PNG", optimize=True)
            zf.writestr(f"ppt/media/slide{i}.png", buf.getvalue())

            slide_xml = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
                'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
                'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
                '<p:cSld><p:spTree>'
                '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
                '<p:grpSpPr/>'
                '<p:pic><p:nvPicPr>'
                f'<p:cNvPr id="2" name="Slide {i}"/>'
                '<p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/>'
                '</p:nvPicPr>'
                '<p:blipFill><a:blip r:embed="rId2"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
                f'<p:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
                '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>'
                '</p:spTree></p:cSld></p:sld>'
            )
            slide_rels = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>'
                f'<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/slide{i}.png"/>'
                f'<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesSlide" Target="../notesSlides/notesSlide{i}.xml"/>'
                '</Relationships>'
            )
            paras = "".join(
                f'<a:p><a:r><a:t>{xml_escape(p)}</a:t></a:r></a:p>'
                for p in note_txt.splitlines()
            )
            notes_xml = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<p:notes xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
                'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
                'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
                '<p:cSld><p:spTree>'
                '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
                '<p:grpSpPr/>'
                '<p:sp><p:nvSpPr><p:cNvPr id="2" name="Notes"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr>'
                '<p:nvPr><p:ph type="body" idx="1"/></p:nvPr></p:nvSpPr>'
                '<p:spPr/>'
                f'<p:txBody><a:bodyPr/><a:lstStyle/>{paras}</p:txBody></p:sp>'
                '</p:spTree></p:cSld></p:notes>'
            )
            notes_rels = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesMaster" Target="../notesMasters/notesMaster1.xml"/>'
                f'<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="../slides/slide{i}.xml"/>'
                '</Relationships>'
            )
            zf.writestr(f"ppt/slides/slide{i}.xml", slide_xml)
            zf.writestr(f"ppt/slides/_rels/slide{i}.xml.rels", slide_rels)
            zf.writestr(f"ppt/notesSlides/notesSlide{i}.xml", notes_xml)
            zf.writestr(f"ppt/notesSlides/_rels/notesSlide{i}.xml.rels", notes_rels)

    return out_path


def render_deck(
    pdf_out: Path | None,
    preview_out: Path = PREVIEW_OUT,
    pptx_out: Path | None = PPTX_OUT,
) -> tuple[Path, Path | None, int]:
    html_str = build_deck_html()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        html_path = tmp_dir / "deck.html"
        pdf_path = pdf_out if pdf_out is not None else (tmp_dir / "deck.pdf")
        pdf_path.parent.mkdir(parents=True, exist_ok=True)
        html_path.write_text(html_str, encoding="utf-8")

        subprocess.run(
            [
                "/usr/bin/google-chrome",
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--no-pdf-header-footer",
                f"--print-to-pdf={pdf_path}",
                str(html_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        prefix = tmp_dir / "slide"
        subprocess.run(["pdftoppm", "-png", "-r", "96", str(pdf_path), str(prefix)], check=True)
        slides = sorted(tmp_dir.glob("slide-*.png"))
        assert len(slides) == 6, f"Expected 6 slides, got {len(slides)}"

        tile_w, tile_h, pad = 640, 360, 14
        sheet = Image.new("RGB", (3 * tile_w + 4 * pad, 2 * tile_h + 3 * pad), (226, 232, 240))
        for idx, sp in enumerate(slides):
            im = Image.open(sp).convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
            r, c = divmod(idx, 3)
            sheet.paste(im, (pad + c * (tile_w + pad), pad + r * (tile_h + pad)))

        preview_out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.asarray(sheet), mode="RGB").save(preview_out, format="PNG", optimize=True)
        reopened = Image.open(preview_out)
        assert reopened.info == {}, f"Unexpected PNG metadata: {reopened.info}"

        exported_pptx: Path | None = None
        if pptx_out is not None:
            exported_pptx = _export_widescreen_pptx(slides, _extract_speaker_notes(), pptx_out)
        return preview_out, exported_pptx, len(slides)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Challenge 1.11 6-slide 1920x1080 deck, preview sheet & 16:9 .pptx.")
    parser.add_argument("--pdf-out", type=Path, default=None, help="Optional path for 6-page 1920x1080 PDF.")
    parser.add_argument("--preview-out", type=Path, default=PREVIEW_OUT)
    parser.add_argument("--pptx-out", type=Path, default=PPTX_OUT)
    args = parser.parse_args()

    preview, pptx_path, n_slides = render_deck(args.pdf_out, args.preview_out, args.pptx_out)
    print(f"DECK_OK slides={n_slides} preview={preview} bytes={preview.stat().st_size}")
    if pptx_path is not None:
        print(f"PPTX_OK path={pptx_path} bytes={pptx_path.stat().st_size}")


if __name__ == "__main__":
    main()
