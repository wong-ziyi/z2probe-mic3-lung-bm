# Challenge 1.11 — 1-Page Video Recording Cheat-Sheet (`113 s` · `233` Words)

- **Deck File (16:9 Widescreen + Embedded Speaker Notes):** `submission/challenge_1_11/deck_1_11_mic3.pptx` (`3.9 MB`, 6 slides, LibreOffice-verified)
- **Synced Captions (SRT):** `submission/challenge_1_11/video_113s_captions.srt` (`00:00:00,000 -> 00:01:53,000`, 20 cues, all `<= 2` lines and `<= 55` chars/line; Beat 5 `<= 15.2` chars/s & `49` expanded spoken tokens)
- **Recording Strategy (Ratified — Beats 1–5 100% Frozen!):** Record **Beats 1–5 (`0:00–1:42`, `102 s`, `206` words) NOW** (all 2D TEM, 3D SBF-SEM, decoupled morphometry, and exploratory Goals 3–5 findings locked), then splice **Beat 6 (`1:42–1:53`, `11 s`, `27` words)** once `PUBLIC_REPO_URL` locks.

---

## Cue-by-Cue Pacing Card (~124 whitespace wpm / ~138 spoken wpm · `7 s` Buffer Under `2:00`)

| Slide / Beat | Time | Duration | Words | Recording Status | Spoken Script (Verbatim from `video_2min_storyboard.md`) |
| --- | --- | ---: | ---: | --- | --- |
| **1 · Beat 1** | `0:00–0:14` | `14 s` | 41 | **FROZEN — RECORD NOW** | This nanoscale band separates air from blood in the human lung: the alveolar basement membrane. Across forty-six TEM frames and seven 3D slices from one specimen, we segment and measure it from partial brush strokes—where unpainted tissue means unknown, not background. |
| **2 · Beat 2** | `0:14–0:32` | `18 s` | 40 | **FROZEN — RECORD NOW** | Score a model against those strokes and it copies the brush. In our pilot, changing only brush width shifted apparent membrane width by eleven nanometres, over twice our limit. So we add harder tests: collagen decoys and inserted tissue gaps. |
| **3 · Beat 3** | `0:32–0:58` | `26 s` | 47 | **FROZEN — RECORD NOW** | Our first nine neural models failed identically. Given only empty airspace as negative, they learned tissue versus airspace—firing on ninety-nine percent of decoys and bridging most inserted gaps. A classical ridge filter found almost nothing. Yet local orientation still ranked true membrane high, pointing to negative supervision. |
| **4 · Beat 4** | `0:58–1:22` | `24 s` | 44 | **FROZEN — RECORD NOW** | So our primary model uses positive–unlabelled learning—honouring unpainted tissue as unknown—on DINOv2 with low-rank adapters and high-resolution skips. Against our calibrated baseline, it reaches F1 at 50 nm 0.83 with 0.2% decoy errors and none on collagen—clearing our gap bar where dense-background training fails. |
| **5 · Beat 5** | `1:22–1:42` | `20 s` | 34 *(49 spoken)* | **FROZEN — RECORD NOW** | Per-slice DINOv2 hit F1 at 50 nm 0.24. Shuffling reduced continuity. Our slab gate rejected model and brush ramps, leaving invariance unresolved. Dev checks match 3D brush: 53.4 vs 52.8 nm, with confounder-weak archetypes. |
| **6 · Beat 6** | `1:42–1:53` | `11 s` | 27 | *Record after `PUBLIC_REPO_URL` locks* | One human specimen and development splits—so treat this as a transparent method, not a clinical finding. Our exported pipeline, controls and failure modes are open to replay. |

---

## Pre-Flight & `ffmpeg` Mastering Commands (`1920×1080`, `30 fps`, Burned-In Captions)

1. **Before hitting Record:** Open `deck_1_11_mic3.pptx` in Presenter View (1920×1080 display), silence notifications, verify the `Os80_IIb` `CC-BY-4.0` credit & `dev only / single specimen` footer remain unobscured along the bottom edge, and use a neutral prompt (`PS1='$ '`) if showing any live terminal replay.
2. **Loudness-normalize & burn SRT captions (`-16 LUFS`, `H.264` + `AAC 160k` + `faststart`):**
   ```bash
   ffmpeg -i raw_recording.mp4 \
     -vf "scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2,subtitles=submission/challenge_1_11/video_113s_captions.srt:force_style='FontName=DejaVu Sans,FontSize=20,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BorderStyle=3,Outline=1,MarginV=36'" \
     -af "loudnorm=I=-16:TP=-1.5:LRA=11" \
     -c:v libx264 -crf 20 -pix_fmt yuv420p -r 30 -c:a aac -b:a 160k -movflags +faststart \
     challenge_1_11_demo_1080p.mp4
   ```
3. **Extract 10 s looping README preview (`<= 10 MB`, Beat 4 `C2` vs `C3` breakthrough):**
   ```bash
   ffmpeg -ss 00:01:02 -t 10 -i challenge_1_11_demo_1080p.mp4 \
     -vf "fps=12,scale=960:-1:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse" \
     docs/assets/demo.gif
   ```
4. **Final playback check:** Confirm duration `<= 1:58`, audio clear on laptop speakers, burned-in captions legible at phone scale, and unlisted YouTube link opens cleanly while signed out before pasting into `{{TBD:VIDEO_URL}}`.
