#!/usr/bin/env python3
"""Build EXIF/iCCP-stripped viewer assets and 16:9 animated motion clips for Challenge 1.11.

Outputs:
  1. Tracked, metadata-stripped PNG panels under ``submission/challenge_1_11/viewer/assets/``
     (all 7 aligned 3D SBF-SEM Z-slices 0025..0031 for VFM_nnPU_L8 and 2D_slice_indep,
     orthogonal XZ/YZ reslices at 50 nm and 70 nm pitch, and downscaled 2D TEM comparison
     panels for Os80_IIb_26 and Os80_IIb_39), plus ``assets_manifest.json``.
  2. Git-ignored 16:9 (1280x720) animated GIFs and frame PNG sequences under
     ``runs/1_11_rd/video_assets/`` ready to embed directly into the <= 2-minute demo video:
       - ``sbfsem_z_flythrough_0031_to_0025.gif``
       - ``tem_a1_to_c2_nnpu_transition.gif``

Read-only over frozen committed JSON summaries, aligned SBF-SEM slices 0025..0031, and
previously exported dev TEM figures. Never opens or stats any reserved prospective TEM frame.
All micrographs carry CC-BY-4.0 attribution (Charite & HU Berlin, Os80_IIb).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mic_agent.bm_1_11 import DATA_REL, sbfsem_3d as S3  # noqa: E402

ATTRIBUTION = "Micrographs: Os80_IIb (CC-BY-4.0, Charite & HU Berlin, NOMAD NE1mfyAZTMGXYMzBg_bhCQ)"
PX_SBF = 7.0
CROP_RC = (1888, 2848, 2400, 3360)  # Matches committed 3D SBF-SEM Part B figure crop

# Palette consistent with Figure 2a
COL_BRUSH = (0, 230, 0)
COL_REG_COPY = (0, 230, 255)
COL_PRED_VFM = (255, 0, 200)
COL_PRED_2D = (255, 175, 0)

# Dark scientific canvas palette for 16:9 motion clips
BG = (11, 18, 32)
CARD = (19, 30, 50)
BORDER = (44, 65, 99)
INK = (241, 245, 249)
MUTED = (148, 163, 184)
ACCENT_CYAN = (56, 189, 248)
ACCENT_TEAL = (45, 212, 191)
ACCENT_MAGENTA = (244, 114, 182)
ACCENT_AMBER = (251, 191, 36)
ACCENT_RED = (248, 113, 113)
ACCENT_GREEN = (74, 222, 128)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _save_png_stripped(
    path: Path, arr_or_img: np.ndarray | Image.Image, *, grayscale: bool = False, palette: bool = False
) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(arr_or_img, np.ndarray):
        img = Image.fromarray(np.asarray(arr_or_img, dtype=np.uint8), mode="RGB")
    else:
        img = arr_or_img.convert("RGB")
    if grayscale:
        out_img = img.convert("L")
    elif palette:
        out_img = img.quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
    else:
        out_img = img
    out_img.save(path, format="PNG", optimize=True, pnginfo=None)
    raw = path.read_bytes()
    return {
        "bytes": len(raw),
        "width": img.width,
        "height": img.height,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "metadata_stripped": True,
    }


def _load_json(rel_path: str) -> dict[str, Any]:
    return json.loads((REPO / rel_path).read_text(encoding="utf-8"))


def _load_sbfsem_part_b() -> dict[str, Any]:
    """Load ONLY the 7 aligned SBF-SEM slices 0025..0031, 0031 brush, and saved Part B logits."""
    data_root = REPO / DATA_REL
    align = S3.load_alignment(data_root / "index/sbfsem_alignment.json")
    imgs: dict[str, np.ndarray] = {}
    for fid in S3.SBF_FRAMES:
        p = data_root / "preprocessed/images_gray" / f"{fid}.png"
        imgs[fid] = np.asarray(Image.open(p).convert("L"), dtype=np.float32)
    mask_raw = np.asarray(
        Image.open(data_root / "annotations/masks_trinary" / f"{S3.SBF_LABELLED}_mask.png")
    )
    brush = mask_raw == 1
    stats = {fid: S3.mad_stats(imgs[fid]) for fid in S3.SBF_FRAMES}
    vol = S3.align_stack(
        [S3.normalize(imgs[fid], stats[fid]) for fid in S3.SBF_FRAMES],
        S3.SBF_FRAMES,
        align["shifts"],
        ref=S3.SBF_LABELLED,
    )
    m3 = _load_json("bench/results/2026-12-16-1-11-rd-m3-sbfsem/summary_m3.json")
    pb_arms = m3["part_b"]["arms"]
    thr_vfm = float(pb_arms["VFM_nnPU_L8"]["threshold_logit"])
    thr_2d = float(pb_arms["2D_slice_indep"]["threshold_logit"])
    logits_dir = REPO / "runs/1_11_rd/m3/part_b/logits"
    vfm_mask = np.load(logits_dir / "VFM_nnPU_L8_natural_seedmean.npy", mmap_mode="r") >= thr_vfm
    d2_mask = np.load(logits_dir / "2D_slice_indep_natural_seedmean.npy", mmap_mode="r") >= thr_2d
    return {
        "vol": vol,
        "brush": brush,
        "vfm_mask": np.asarray(vfm_mask, dtype=bool),
        "d2_mask": np.asarray(d2_mask, dtype=bool),
        "summary_m3": m3,
    }


def export_viewer_assets(assets_dir: Path) -> dict[str, Any]:
    """Export all 7 SBF-SEM Z-slices, XZ/YZ reslices, and compact TEM comparator panels."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    sb = _load_sbfsem_part_b()
    vol, brush, vfm_mask, d2_mask = sb["vol"], sb["brush"], sb["vfm_mask"], sb["d2_mask"]
    r0, c0, r1, c1 = CROP_RC
    rs, cs = slice(r0, r1), slice(c0, c1)
    lo, hi = np.percentile(vol[:, rs, cs], (0.5, 99.5))

    records: dict[str, Any] = {}
    sbf_slices_meta: list[dict[str, Any]] = []

    pb_arms = sb["summary_m3"]["part_b"]["arms"]
    vfm_agree = pb_arms["VFM_nnPU_L8"]["share_of_slice_centreline_within_50nm_of_registered_copy"]
    d2_agree = pb_arms["2D_slice_indep"]["share_of_slice_centreline_within_50nm_of_registered_copy"]

    for z, fid in enumerate(S3.SBF_FRAMES):
        short = fid[-4:]
        is_labelled = z == len(S3.SBF_FRAMES) - 1
        ref_col = COL_BRUSH if is_labelled else COL_REG_COPY
        base_gray = S3.gray_u8(vol[z, rs, cs], (lo, hi))
        ref_cont = S3.contour(brush[rs, cs], 1)

        # Raw slice with 1000 nm scale bar (8-bit grayscale PNG for compact repo footprint)
        raw_bar = S3.draw_scale_bar(base_gray.copy(), PX_SBF, 1000.0, "1000 nm")
        raw_name = f"sbfsem_z{z}_{short}_raw.png"
        records[raw_name] = _save_png_stripped(assets_dir / raw_name, raw_bar, grayscale=True)

        # VFM_nnPU_L8 overlay (256-color palette PNG preserves crisp contour colours at ~3x smaller size)
        rgb_vfm = S3.tint(base_gray.copy(), ref_cont, ref_col, 1.0)
        rgb_vfm = S3.tint(rgb_vfm, S3.contour(vfm_mask[z, rs, cs], 1), COL_PRED_VFM, 1.0)
        rgb_vfm = S3.draw_scale_bar(rgb_vfm, PX_SBF, 1000.0, "1000 nm")
        vfm_name = f"sbfsem_z{z}_{short}_vfm.png"
        records[vfm_name] = _save_png_stripped(assets_dir / vfm_name, rgb_vfm, palette=True)

        # 2D_slice_indep baseline overlay
        rgb_2d = S3.tint(base_gray.copy(), ref_cont, ref_col, 1.0)
        rgb_2d = S3.tint(rgb_2d, S3.contour(d2_mask[z, rs, cs], 1), COL_PRED_2D, 1.0)
        rgb_2d = S3.draw_scale_bar(rgb_2d, PX_SBF, 1000.0, "1000 nm")
        d2_name = f"sbfsem_z{z}_{short}_2d.png"
        records[d2_name] = _save_png_stripped(assets_dir / d2_name, rgb_2d, palette=True)

        dist_steps = 6 - z
        sbf_slices_meta.append(
            {
                "z_index": z,
                "slice_id": short,
                "labelled": is_labelled,
                "depth_50nm": dist_steps * 50,
                "depth_70nm": dist_steps * 70,
                "vfm_within_50nm_of_0031": None if is_labelled else float(vfm_agree[z]),
                "d2_within_50nm_of_0031": None if is_labelled else float(d2_agree[z]),
                "raw_file": raw_name,
                "vfm_file": vfm_name,
                "d2_file": d2_name,
            }
        )

    # Copy stripped XZ/YZ orthogonal reslices at both 50 nm and 70 nm pitch
    m3_fig_dir = REPO / "runs/1_11_rd/m3/figures"
    for name in (
        "sbfsem_xz_reslice_50nm.png",
        "sbfsem_xz_reslice_70nm.png",
        "sbfsem_yz_reslice_50nm.png",
        "sbfsem_yz_reslice_70nm.png",
    ):
        im = Image.open(m3_fig_dir / name).convert("RGB")
        records[name] = _save_png_stripped(assets_dir / name, im)

    # Downscaled compact TEM comparison panels (640x640 full frames + 512x512 gap crops)
    m2b_fig_dir = REPO / "runs/1_11_rd/m2b/figures"
    tem_panels = {
        "Os80_IIb_26": [
            ("Os80_IIb_26_raw.png", "tem_26_raw.png", 640),
            ("Os80_IIb_26_brush.png", "tem_26_brush.png", 640),
            ("Os80_IIb_26_A1.png", "tem_26_A1.png", 640),
            ("Os80_IIb_26_C3_fold_cal.png", "tem_26_C3_fold_cal.png", 640),
            ("Os80_IIb_26_C2_fold_cal.png", "tem_26_C2_fold_cal.png", 640),
            ("Os80_IIb_26_C2_p05.png", "tem_26_C2_p05.png", 640),
            ("Os80_IIb_26_gap0_pre_img.png", "tem_26_gap_pre_img.png", 512),
            ("Os80_IIb_26_gap0_post_img.png", "tem_26_gap_post_img.png", 512),
            ("Os80_IIb_26_gap0_C2_post.png", "tem_26_gap_C2_post.png", 512),
            ("Os80_IIb_26_gap0_C3_post.png", "tem_26_gap_C3_post.png", 512),
        ],
        "Os80_IIb_39": [
            ("Os80_IIb_39_raw.png", "tem_39_raw.png", 640),
            ("Os80_IIb_39_brush.png", "tem_39_brush.png", 640),
            ("Os80_IIb_39_A1.png", "tem_39_A1.png", 640),
            ("Os80_IIb_39_C3_fold_cal.png", "tem_39_C3_fold_cal.png", 640),
            ("Os80_IIb_39_C2_fold_cal.png", "tem_39_C2_fold_cal.png", 640),
            ("Os80_IIb_39_C2_p05.png", "tem_39_C2_p05.png", 640),
            ("Os80_IIb_39_gap0_pre_img.png", "tem_39_gap_pre_img.png", 512),
            ("Os80_IIb_39_gap0_post_img.png", "tem_39_gap_post_img.png", 512),
            ("Os80_IIb_39_gap0_C2_post.png", "tem_39_gap_C2_post.png", 512),
            ("Os80_IIb_39_gap0_C3_post.png", "tem_39_gap_C3_post.png", 512),
        ],
    }
    for frame_id, specs in tem_panels.items():
        for src_name, dst_name, max_side in specs:
            im = Image.open(m2b_fig_dir / frame_id / src_name).convert("RGB")
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            is_gray = dst_name.endswith("_raw.png") or dst_name.endswith("_img.png")
            records[dst_name] = _save_png_stripped(
                assets_dir / dst_name, im, grayscale=is_gray, palette=not is_gray
            )

    # Also copy the compact dec41d bio-morphometry figure panels (stripped & resized <= 960w)
    m4d_fig_dir = REPO / "runs/1_11_rd/m4d_bio/figures"
    for src_name, dst_name in (
        ("tem_bio_concordance_irregularity.png", "bio_tem_concordance.png"),
        ("tem_bio_archetypes_confounders.png", "bio_tem_archetypes.png"),
        ("sbfsem_3d_irregularity_persistence.png", "bio_sbfsem_persistence.png"),
    ):
        im = Image.open(m4d_fig_dir / src_name).convert("RGB")
        im.thumbnail((960, 720), Image.Resampling.LANCZOS)
        records[dst_name] = _save_png_stripped(assets_dir / dst_name, im)

    manifest = {
        "attribution": ATTRIBUTION,
        "metadata_stripped": True,
        "crop_box_sbfsem_rc": list(CROP_RC),
        "sbfsem_px_nm": PX_SBF,
        "sbfsem_slices": sbf_slices_meta,
        "n_files": len(records),
        "total_bytes": sum(r["bytes"] for r in records.values()),
        "files": records,
    }
    (assets_dir / "assets_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    export_sbfsem_3d_ribbon(assets_dir, vol, vfm_mask, d2_mask)
    return manifest


def export_sbfsem_3d_ribbon(
    assets_dir: Path, vol: np.ndarray, vfm_mask: np.ndarray, d2_mask: np.ndarray
) -> Path:
    """Export compact 3D centerline ribbon geometry (x, y, z, run, darkness + Z-struts) for HTML5 Canvas 3D view."""
    r0, c0, r1, c1 = CROP_RC
    rs, cs = slice(r0, r1), slice(c0, c1)
    vol_crop = vol[:, rs, cs]

    def _extract_arm(mask_vol: np.ndarray, target_per_slice: int) -> dict[str, Any]:
        sub = np.asarray(mask_vol[:, rs, cs], dtype=bool)
        inv_dist_nm = np.stack([distance_transform_edt(~sub[z]) * PX_SBF for z in range(7)], axis=0)
        pts: list[list[Any]] = []
        slice_pts: list[list[tuple[int, int, int]]] = [[] for _ in range(7)]
        for z in range(7):
            sk = skeletonize(sub[z])
            ys, xs = np.nonzero(sk)
            if len(ys) == 0:
                continue
            step = max(1, len(ys) // target_per_slice)
            for y, x in zip(ys[::step], xs[::step]):
                yi, xi = int(y), int(x)
                run = 1
                for dz in range(z - 1, -1, -1):
                    if inv_dist_nm[dz, yi, xi] <= 50.0:
                        run += 1
                    else:
                        break
                for dz in range(z + 1, 7):
                    if inv_dist_nm[dz, yi, xi] <= 50.0:
                        run += 1
                    else:
                        break
                # Negative normalized intensity (higher = darker electron-dense lamina core)
                dark = round(float(-vol_crop[z, yi, xi]), 2)
                idx = len(pts)
                pts.append([xi, yi, z, run, dark])
                slice_pts[z].append((xi, yi, idx))

        # Build sparse inter-slice Z-strut edges connecting nearest points <= 50 nm (7.14 px) across z -> z+1
        edges: list[list[int]] = []
        tol_sq = (50.0 / PX_SBF) ** 2
        for z in range(6):
            cur = slice_pts[z]
            nxt = slice_pts[z + 1]
            if not cur or not nxt:
                continue
            nxt_arr = np.array([(p[0], p[1]) for p in nxt], dtype=np.float32)
            for xi, yi, idx in cur:
                d2 = (nxt_arr[:, 0] - xi) ** 2 + (nxt_arr[:, 1] - yi) ** 2
                j = int(np.argmin(d2))
                if d2[j] <= tol_sq:
                    edges.append([idx, nxt[j][2]])
        return {"points": pts, "edges": edges}

    payload = {
        "attribution": ATTRIBUTION,
        "crop_size_px": [r1 - r0, c1 - c0],
        "px_nm": PX_SBF,
        "z_slices": [fid[-4:] for fid in S3.SBF_FRAMES],
        "fields": ["x_px", "y_px", "z_idx", "z_persist_run", "neg_mad_darkness"],
        "disclosure": "Part B qualitative 3D propagation QC on aligned 0025..0031 stack (only 0031 is labelled; 0025..0030 unlabelled). Dual Z-pitch {50, 70} nm.",
        "vfm": _extract_arm(vfm_mask, target_per_slice=260),
        "d2": _extract_arm(d2_mask, target_per_slice=200),
    }
    out = assets_dir / "sbfsem_3d_ribbon.json"
    out.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
    return out


def _rounded_box(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int, int, int],
    fill: tuple[int, int, int] = CARD,
    outline: tuple[int, int, int] = BORDER,
    radius: int = 12,
    width: int = 2,
) -> None:
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def build_sbfsem_flythrough(assets_dir: Path, manifest: dict[str, Any], out_dir: Path) -> Path:
    """Build 1280x720 16:9 animated GIF + frame PNGs for 3D SBF-SEM Z-flythrough 0031 -> 0025."""
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "frames_sbfsem"
    frames_dir.mkdir(parents=True, exist_ok=True)

    m3 = _load_json("bench/results/2026-12-16-1-11-rd-m3-sbfsem/summary_m3.json")
    pb_vfm = m3["part_b"]["arms"]["VFM_nnPU_L8"]
    pb_2d = m3["part_b"]["arms"]["2D_slice_indep"]
    shuf = m3["part_b"]["shuffled_z"]["arms"]["VFM_nnPU_L8"]["shuffled"]
    part_a_vfm = m3["part_a"]["arms"]["VFM_nnPU_L8"]["fixed_p05"]["seed_mean"]
    part_a_2d = m3["part_a"]["arms"]["2D_slice_indep"]["fixed_p05"]["seed_mean"]

    xz50 = Image.open(assets_dir / "sbfsem_xz_reslice_50nm.png").convert("RGB")
    yz50 = Image.open(assets_dir / "sbfsem_yz_reslice_50nm.png").convert("RGB")

    f_title = _font(24, bold=True)
    f_sub = _font(14, bold=False)
    f_head = _font(16, bold=True)
    f_body = _font(13, bold=False)
    f_mono = _font(13, bold=True)
    f_small = _font(12, bold=False)

    slices_meta = manifest["sbfsem_slices"]  # z=0 (0025) .. z=6 (0031)
    # Ping-pong sequence starting on labelled 0031 -> 0025 -> 0031
    z_order = [6, 6, 5, 4, 3, 2, 1, 0, 0, 1, 2, 3, 4, 5, 6]
    gif_frames: list[Image.Image] = []
    durations_ms: list[int] = []

    for step_idx, z in enumerate(z_order):
        meta = slices_meta[z]
        canvas = Image.new("RGB", (1280, 720), BG)
        draw = ImageDraw.Draw(canvas)

        # Header bar
        draw.text(
            (32, 18),
            "3D SBF-SEM Volumetric Propagation (0031 -> 0025)",
            fill=INK,
            font=f_title,
        )
        badge_txt = (
            f"SLICE {meta['slice_id']}  |  LABELLED ANCHOR (z=6)"
            if meta["labelled"]
            else f"SLICE {meta['slice_id']}  |  UNLABELLED QC  |  Delta-Z: {meta['depth_50nm']} nm (50 nm) / {meta['depth_70nm']} nm (70 nm)"
        )
        badge_col = ACCENT_GREEN if meta["labelled"] else ACCENT_CYAN
        _rounded_box(draw, (32, 54, 790, 84), fill=(20, 38, 62), outline=badge_col, radius=8, width=2)
        draw.text((44, 61), badge_txt, fill=badge_col, font=f_mono)

        # Legend top right
        _rounded_box(draw, (810, 18, 1248, 84), fill=CARD, outline=BORDER, radius=10)
        draw.text((826, 25), "Overlay Key (7.0 nm/px native XY):", fill=MUTED, font=f_small)
        draw.rectangle((826, 52, 840, 66), fill=COL_PRED_VFM)
        draw.text((846, 51), "VFM_nnPU_L8", fill=INK, font=f_small)
        draw.rectangle((950, 52, 964, 66), fill=COL_PRED_2D)
        draw.text((970, 51), "2D U-Net", fill=INK, font=f_small)
        draw.rectangle((1050, 52, 1064, 66), fill=COL_BRUSH if meta["labelled"] else COL_REG_COPY)
        draw.text(
            (1070, 51),
            "0031 Brush" if meta["labelled"] else "0031 Reg-Copy",
            fill=INK,
            font=f_small,
        )

        # Left panel: VFM_nnPU_L8 active slice (468x468)
        _rounded_box(draw, (32, 100, 524, 646), fill=CARD, outline=ACCENT_MAGENTA, radius=12, width=2)
        draw.text(
            (46, 111),
            f"VFM_nnPU_L8 (DINOv2+LoRA + L8) — {meta['slice_id']}",
            fill=ACCENT_MAGENTA,
            font=f_head,
        )
        vfm_im = Image.open(assets_dir / meta["vfm_file"]).convert("RGB").resize((468, 468), Image.Resampling.LANCZOS)
        canvas.paste(vfm_im, (44, 142))
        vfm_ag = (
            "Labelled 0031 F1@50: "
            f"{part_a_vfm['centerline_f1_50nm']:.3f} (1.88x vs 2D {part_a_2d['centerline_f1_50nm']:.3f})"
            if meta["labelled"]
            else f"Within 50 nm of 0031 reg-copy: {meta['vfm_within_50nm_of_0031'] * 100:.1f}% (vs 2D {meta['d2_within_50nm_of_0031'] * 100:.1f}%)"
        )
        draw.text((46, 619), vfm_ag, fill=INK, font=f_mono)

        # Middle panel: 2D baseline active slice (310x310) + Z depth progress bar
        _rounded_box(draw, (542, 100, 876, 486), fill=CARD, outline=ACCENT_AMBER, radius=12, width=2)
        draw.text(
            (556, 111),
            f"2D Baseline (No L8) — {meta['slice_id']}",
            fill=ACCENT_AMBER,
            font=f_head,
        )
        d2_im = Image.open(assets_dir / meta["d2_file"]).convert("RGB").resize((310, 310), Image.Resampling.LANCZOS)
        canvas.paste(d2_im, (554, 140))
        draw.text(
            (556, 458),
            f"Adj IoU {pb_2d['inter_slice_iou']['mean']:.3f} (vs VFM {pb_vfm['inter_slice_iou']['mean']:.3f})",
            fill=MUTED,
            font=f_small,
        )

        # Depth progress ladder under 2D panel
        _rounded_box(draw, (542, 500, 876, 646), fill=CARD, outline=BORDER, radius=12)
        draw.text((556, 511), "Z-Stack Depth Tracker (0031 -> 0025)", fill=INK, font=f_mono)
        for zi in range(7):
            x0 = 558 + (6 - zi) * 44
            active = zi == z
            box_fill = ACCENT_MAGENTA if active else ((22, 101, 52) if zi == 6 else (30, 41, 59))
            draw.rounded_rectangle((x0, 540, x0 + 36, 584), radius=6, fill=box_fill, outline=INK if active else BORDER, width=2 if active else 1)
            draw.text((x0 + 6, 555), f"{25 + zi:02d}", fill=INK, font=f_mono)
        draw.text(
            (556, 598),
            "Native 3D CNNs (3D_L1 / 3D_L8_warmup)",
            fill=ACCENT_RED,
            font=f_small,
        )
        draw.text(
            (556, 617),
            "collapsed to 0.0 fg on z=1..5 interior slices.",
            fill=MUTED,
            font=f_small,
        )

        # Right panel: XZ & YZ reslices with live Z-cursor + QC summary card
        _rounded_box(draw, (894, 100, 1248, 396), fill=CARD, outline=BORDER, radius=12)
        draw.text((908, 111), "Orthogonal XZ / YZ Reslices (50 nm)", fill=ACCENT_CYAN, font=f_mono)
        xz_disp = xz50.resize((330, 118), Image.Resampling.LANCZOS)
        yz_disp = yz50.resize((330, 118), Image.Resampling.LANCZOS)
        canvas.paste(xz_disp, (906, 136))
        canvas.paste(yz_disp, (906, 266))
        # Draw live red Z-cursor over the top VFM strip in XZ & YZ (z=0 top -> z=6 bottom of top strip)
        frac_z = z / 6.0
        for top_y in (136, 266):
            y_cur = int(top_y + 18 + frac_z * 38)
            draw.line((906, y_cur, 1236, y_cur), fill=ACCENT_RED, width=2)
            draw.polygon([(902, y_cur), (912, y_cur - 5), (912, y_cur + 5)], fill=ACCENT_RED)

        _rounded_box(draw, (894, 410, 1248, 646), fill=CARD, outline=ACCENT_TEAL, radius=12, width=2)
        draw.text((908, 421), "Continuity QC (Unlabelled 0030-0025)", fill=ACCENT_TEAL, font=f_mono)
        shuf_p3 = m3["part_b"]["shuffled_z"]["arms"]["VFM_nnPU_L8"]["drop"]["persist_ge3_slices"]["shuffled"]
        null_p3 = pb_vfm["z_persistence"]["shifted_null"]["persist_ge3_slices"]
        lines = [
            f"Adj clF1@50 : {pb_vfm['inter_slice_cl_f1_50nm']['mean']:.3f}  (shuf-Z {shuf['inter_slice_cl_f1_50nm']['mean']:.3f})",
            f"Adj IoU     : {pb_vfm['inter_slice_iou']['mean']:.3f}  (2D {pb_2d['inter_slice_iou']['mean']:.3f} | shuf {shuf['inter_slice_iou']['mean']:.3f})",
            f"Persist>=3  : {pb_vfm['z_persistence']['persist_ge3_slices']*100:.1f}% (shuf {shuf_p3*100:.1f}% | null {null_p3*100:.1f}%)",
            f"3D width    : {pb_vfm['thickness_3d']['z_pitch_pair_nm']['50_nm']['median_nm']:.1f} / {pb_vfm['thickness_3d']['z_pitch_pair_nm']['70_nm']['median_nm']:.1f} nm (50/70 pitch)",
            "0031 width  : 53.45 nm vs 52.84 nm brush",
            "QC only — no 3D labels exist on 0025-0030",
        ]
        for idx, txt in enumerate(lines):
            col = MUTED if idx == len(lines) - 1 else INK
            draw.text((908, 452 + idx * 30), txt, fill=col, font=f_small)

        # Footer attribution
        draw.text(
            (32, 668),
            f"{ATTRIBUTION}  |  Single human lung specimen (dev QC only; dual Z-pitch 50/70 nm disclosed)",
            fill=MUTED,
            font=f_small,
        )
        draw.text((32, 690), "Z2 Probe · MIC Hackathon 3 Challenge 1.11 · MIT / Apache-2.0 / BSD Permissive Stack", fill=ACCENT_CYAN, font=f_small)

        frame_path = frames_dir / f"frame_{step_idx:02d}_z{z}_{meta['slice_id']}.png"
        canvas.save(frame_path, format="PNG", optimize=True)
        gif_frames.append(canvas.convert("P", palette=Image.Palette.ADAPTIVE, colors=256))
        durations_ms.append(850 if step_idx in (0, 7, 14) else 520)

    gif_path = out_dir / "sbfsem_z_flythrough_0031_to_0025.gif"
    gif_frames[0].save(
        gif_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=durations_ms,
        loop=0,
        optimize=True,
    )
    return gif_path


def build_tem_transition(assets_dir: Path, out_dir: Path) -> Path:
    """Build 1280x720 16:9 animated GIF + frame PNGs for A1 Flood -> C3 Dense-0 -> C2 nnPU + Gap."""
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "frames_tem"
    frames_dir.mkdir(parents=True, exist_ok=True)

    m2b = _load_json("bench/results/2026-12-16-1-11-rd-m2b-dec41a/summary_m2b.json")
    c2 = m2b["dec41a_arms"]["C2_dinov2b_lora_nnPU"]["fold_cal"]["gate_metrics"]
    c3 = m2b["dec41a_arms"]["C3_dense0_ablation"]["fold_cal"]["gate_metrics"]
    c2_h = m2b["dec41a_arms"]["C2_dinov2b_lora_nnPU"]["fold_cal"]["headline"]
    c2_dfp = m2b["dec41a_arms"]["C2_dinov2b_lora_nnPU"]["fold_cal"]["distractor_fp"]
    c3_dfp = m2b["dec41a_arms"]["C3_dense0_ablation"]["fold_cal"]["distractor_fp"]

    raw_im = Image.open(assets_dir / "tem_26_raw.png").convert("RGB").resize((540, 540), Image.Resampling.LANCZOS)
    a1_im = Image.open(assets_dir / "tem_26_A1.png").convert("RGB").resize((540, 540), Image.Resampling.LANCZOS)
    c3_im = Image.open(assets_dir / "tem_26_C3_fold_cal.png").convert("RGB").resize((540, 540), Image.Resampling.LANCZOS)
    c2_im = Image.open(assets_dir / "tem_26_C2_fold_cal.png").convert("RGB").resize((540, 540), Image.Resampling.LANCZOS)
    gap_pre = Image.open(assets_dir / "tem_26_gap_pre_img.png").convert("RGB").resize((246, 246), Image.Resampling.LANCZOS)
    gap_c2 = Image.open(assets_dir / "tem_26_gap_C2_post.png").convert("RGB").resize((246, 246), Image.Resampling.LANCZOS)

    f_title = _font(25, bold=True)
    f_head = _font(18, bold=True)
    f_mono = _font(14, bold=True)
    f_small = _font(13, bold=False)

    stages = [
        (
            "STAGE 1 / 3  ·  Naive 255-Ignore U-Net (A1): Catastrophic Tissue Flooding",
            "A1 Flood",
            "Raw TEM",
            ACCENT_RED,
            raw_im,
            a1_im,
            [
                "Painted frame fraction : 70.9% (collapsed)",
                "Centerline F1@50 nm   : 0.047  (clDice 0.048)",
                "Confirmed decoy FP    : 99.7%  (collagen + membrane)",
                "False bridge rate FBR : 0.865  (32.0/32 gaps)",
                "Root cause: only airspace pixels labelled bg=0;",
                "all unannotated tissue ignored (255) -> flood.",
            ],
        ),
        (
            "STAGE 2 / 3  ·  Dense-0 Ablation (C3): Better, But Fails Coverage & Decoys",
            "C3 Dense-0",
            "A1 Flood",
            ACCENT_AMBER,
            a1_im,
            c3_im,
            [
                f"Centerline F1@50 nm   : {c3['centerline_f1_50nm']:.3f}  (clDice {c3['cldice']:.3f})",
                f"Confirmed decoy FP    : {c3['distractor_fp_pct']:.2f}%  (collagen {c3_dfp['collagen_fp_pct']:.2f}%)",
                f"False bridge rate FBR : {c3['false_bridge_rate']:.3f}  ({c3['n_gaps_evaluable']:.1f}/32 gaps — FAIL)",
                "Treats unannotated tissue U as automatic bg=0,",
                "conflicting with annotator 'unknown' guidance.",
                "Fails >=20/32 gap-coverage bar; 12.4x higher FP.",
            ],
        ),
        (
            "STAGE 3 / 3  ·  Annotator-Aligned Flagship C2 (nnPU + Apache-2.0 DINOv2-LoRA)",
            "C2 nnPU",
            "C3 Dense-0",
            ACCENT_TEAL,
            c3_im,
            c2_im,
            [
                f"Centerline F1@50 nm   : {c2['centerline_f1_50nm']:.3f}  (SD 0.005, clDice {c2['cldice']:.3f})",
                f"Confirmed decoy FP    : {c2['distractor_fp_pct']:.2f}%  ({c2_dfp['collagen_fp_pct']:.2f}% collagen!)",
                f"False bridge rate FBR : {c2['false_bridge_rate']:.3f}  ({c2['n_gaps_evaluable']:.1f}/32 gaps — PASS)",
                f"AUC all / non-blank   : {c2_h['window_roc_auc_all']:.3f} / {c2_h['window_roc_auc_nonblank']:.3f}",
                "Honours annotator rule: unknown tissue = PU mixture.",
                "Beats C3 at matched 1.28% & 2.00% foreground.",
            ],
        ),
    ]

    gif_frames: list[Image.Image] = []
    durations_ms: list[int] = []
    frame_idx = 0

    for st_title, left_lbl, right_lbl, col, im_before, im_after, bullets in stages:
        for frac in (0.0, 0.28, 0.56, 0.82, 1.0):
            canvas = Image.new("RGB", (1280, 720), BG)
            draw = ImageDraw.Draw(canvas)
            draw.text((32, 18), "2D TEM Repair: Why Annotator-Aligned nnPU Fixes Tissue Flooding", fill=INK, font=f_title)
            _rounded_box(draw, (32, 54, 1248, 86), fill=(20, 38, 62), outline=col, radius=8, width=2)
            draw.text((46, 61), st_title, fill=col, font=f_mono)

            # Left composite wipe panel (540x540)
            _rounded_box(draw, (32, 100, 596, 656), fill=CARD, outline=col, radius=12, width=2)
            comp = im_before.copy()
            split_x = int(540 * frac)
            if split_x > 0:
                comp.paste(im_after.crop((0, 0, split_x, 540)), (0, 0))
            canvas.paste(comp, (44, 108))
            if 0 < split_x < 540:
                draw.line((44 + split_x, 108, 44 + split_x, 648), fill=ACCENT_CYAN, width=3)
                _rounded_box(draw, (52, 116, 174, 142), fill=(11, 18, 32), outline=col, radius=6, width=1)
                draw.text((60, 121), f"<- {left_lbl}", fill=col, font=f_small)
                _rounded_box(draw, (454, 116, 576, 142), fill=(11, 18, 32), outline=BORDER, radius=6, width=1)
                draw.text((464, 121), f"{right_lbl} ->", fill=MUTED, font=f_small)
            elif frac == 1.0:
                _rounded_box(draw, (52, 116, 178, 142), fill=(11, 18, 32), outline=col, radius=6, width=1)
                draw.text((60, 121), left_lbl, fill=col, font=f_mono)

            # Right top: Metrics card
            _rounded_box(draw, (616, 100, 1248, 344), fill=CARD, outline=col, radius=12, width=2)
            draw.text((634, 112), "Grouped 4-Fold Dev CV (n=8 TEM, Os80_IIb_26 shown)", fill=col, font=f_head)
            for bi, btxt in enumerate(bullets):
                draw.text((634, 148 + bi * 30), btxt, fill=INK if bi < 4 else MUTED, font=f_mono if bi < 3 else f_small)

            # Right bottom: Inserted Gap Interruption Audit (113.7 nm gap, fixed_p05)
            _rounded_box(draw, (616, 360, 1248, 656), fill=CARD, outline=BORDER, radius=12, width=2)
            draw.text((634, 370), "Real-Tissue Inserted Gap Audit (113.7 nm, C2 fixed_p05)", fill=ACCENT_CYAN, font=f_mono)
            canvas.paste(gap_pre, (634, 398))
            canvas.paste(gap_c2, (904, 398))
            _rounded_box(draw, (640, 404, 744, 428), fill=(11, 18, 32), outline=ACCENT_AMBER, radius=5, width=1)
            draw.text((648, 409), "Pre-gap raw", fill=ACCENT_AMBER, font=f_small)
            _rounded_box(draw, (910, 404, 1086, 428), fill=(11, 18, 32), outline=ACCENT_GREEN, radius=5, width=1)
            draw.text((918, 409), "Post-gap C2 (no bridge)", fill=ACCENT_GREEN, font=f_small)
            draw.text((1162, 430), "Shared", fill=MUTED, font=f_small)
            draw.text((1162, 450), "26 gaps:", fill=MUTED, font=f_small)
            draw.text((1162, 476), "5/61 ->", fill=ACCENT_AMBER, font=f_mono)
            draw.text((1162, 498), "2/61", fill=ACCENT_GREEN, font=f_mono)
            draw.text((1162, 524), "FBR", fill=MUTED, font=f_small)
            draw.text((1162, 544), "0.028", fill=ACCENT_TEAL, font=f_mono)

            draw.text((32, 668), f"{ATTRIBUTION}  |  Single human lung specimen (dev CV only)", fill=MUTED, font=f_small)
            draw.text((32, 690), "Z2 Probe · MIC Hackathon 3 Challenge 1.11 · MIT / Apache-2.0 / BSD Permissive Stack", fill=ACCENT_CYAN, font=f_small)

            canvas.save(frames_dir / f"frame_{frame_idx:02d}.png", format="PNG", optimize=True)
            gif_frames.append(canvas.convert("P", palette=Image.Palette.ADAPTIVE, colors=256))
            durations_ms.append(1600 if frac == 1.0 else (750 if frac == 0.0 else 220))
            frame_idx += 1

    gif_path = out_dir / "tem_a1_to_c2_nnpu_transition.gif"
    gif_frames[0].save(
        gif_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=durations_ms,
        loop=0,
        optimize=True,
    )
    return gif_path


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Challenge 1.11 viewer PNG assets and 16:9 video motion GIFs.")
    ap.add_argument(
        "--assets-dir",
        type=Path,
        default=REPO / "submission/challenge_1_11/viewer/assets",
        help="Destination for EXIF/iCCP-stripped PNG panels for the interactive QA viewer.",
    )
    ap.add_argument(
        "--video-dir",
        type=Path,
        default=REPO / "runs/1_11_rd/video_assets",
        help="Destination for git-ignored 16:9 animated GIFs and frame PNG sequences.",
    )
    ap.add_argument("--assets-only", action="store_true", help="Export stripped viewer PNG panels only.")
    args = ap.parse_args()

    manifest = export_viewer_assets(args.assets_dir)
    print(
        f"Exported {manifest['n_files']} stripped PNG panels "
        f"({manifest['total_bytes'] / 1024 / 1024:.2f} MiB) to {args.assets_dir}"
    )
    if not args.assets_only:
        sbf_gif = build_sbfsem_flythrough(args.assets_dir, manifest, args.video_dir)
        tem_gif = build_tem_transition(args.assets_dir, args.video_dir)
        print(f"Built SBF-SEM Z-flythrough: {sbf_gif} ({sbf_gif.stat().st_size / 1024 / 1024:.2f} MiB)")
        print(f"Built TEM A1->C2 transition: {tem_gif} ({tem_gif.stat().st_size / 1024 / 1024:.2f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
