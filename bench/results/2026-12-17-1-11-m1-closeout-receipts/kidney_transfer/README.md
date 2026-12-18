# 1.11 人肺 TEM · 零标注跨器官肾模型（ForkNet v5）与 1-shot 特征迁移（GBMSeg）验证

2026-12-15 · 开发集实测（零训练、未改既有标签与评测阈值）。完整图像叠加图、匹配提示点 JSON 与预测概率 NPZ 保存在共享目录 `runs/20261215-1.11-kidney-transfer/`，本目录保存复现摘要与[完整 38 行指标表](kidney_transfer_metrics.csv)。复现脚本为 [kidney_transfer.py](../../src/basement_membrane/kidney_transfer.py)。

## 核心结论

1. **纯肾预训练模型 `smerkd/forknetv5`（Najafian Lab `fpw-dl-v1`，MIT 许可，肾 TEM ~10 nm/px 训练）无法连续抓到人肺致密层走向**：
   - 整图 `2048×2048 → 640×640`（`10.81 nm/px`）下，17 号 `Recall@50 nm = 0.1036`、`Dice = 0.1063`、`clDice = 0.0216`、`AUROC = 0.5361`（仅在底部弧形段与 B 段中段两处弯曲界面局部响应，响应处 `Prec@50 nm = 0.5564`）；46 号 `Recall@50 nm = 0.0461`、`Dice = 0.0667`；05 号 `0.0000`。足突裂孔通道 `slit` 在三张肺图均为 `0.00%`。
   - 原生 `640×640` 重叠滑窗（17/46 号 `3.38 nm/px` 对齐肾 GBM 像素宽度，05 号 `15.61 nm/px` 对齐肾 `16 nm/px` 物理标尺）失去肾毛细血管环上下文后输出近零（`0.000%–0.015%`）。
   - 官方 CLI `analysis.py` 在 `configs.load_image` 中硬裁左上 `data[0:1104, 0:1024]`，对 17 号原图直接运行会丢弃 73% 视野且输出全零。
2. **免训练 1-shot `SnowRain510/GBMSeg`（`XueyuLiu/GBMSeg@d3e4178`，`DINOv2-L/14 + APE + SAM ViT-L`）**：
   - 原版 `find_foreground_patches` 要求 `560×560` 下 `14×14` 补丁 100% 为前景（`occ = 1.0`，约 `173 nm` 宽），在 17、46 号肺整图上满块前景数为 `0`。
   - 肾 `TEAMKidney v0_old R26-7022` 1120×1120 窗 → 肺 17/46（原版 `occ = 1.0`）：17 号仅筛出 1 个正点并误涂胶原束，`Dice = 0.0091 / F1@50 nm = 0.0388`；46 号 `Dice = 0.0384`。
   - 肺 46 → 17 整图（薄带 `occ >= 0.25`）：9 个匹配正点大致沿肺泡-毛细血管壁分布（`Recall = 0.7129`、`Recall@50 nm = 0.5955`、`AUROC = 0.8181`），但冻结 `SAM ViT-L` 单掩膜将两侧薄上皮/内皮胞质一并包入（预测前景 `8.38%` vs 致密层 `1.08%`，`Precision = 0.0944`、`Dice = 0.1668`；17 → 46 扩至 `34.39%`，`Dice = 0.1327`）。原生 `560×560` 滑窗（`occ = 1.0`）在无基板窗产生伪匹配（17 号 `Dice = 0.0141`，46 号 `Dice = 0.0824`）。
3. **结论**：两套零标注/跨器官方法均远低于肺域微调基线（`emdino_lora_lb24` 三图均值 `Dice = 0.6226 / F1@50 nm = 0.6939`），不纳入分割主线或测厚。`XueyuLiu/GBMSeg` 根目录无许可证，仅保留于本地忽略目录 `third_party/`。

## 汇总表（`erf` 致密层参考口径；`event2` 笔刷口径并列见 `kidney_transfer_metrics.csv`）

| 图号 | 方法 | 预测占比 | AUROC | Dice | clDice | F1@50 nm | Recall@50 nm | Prec@50 nm |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 17 | `forknetv5_cli_rawcrop_t55` | 0.000% | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 17 | `forknetv5_full_t55` | 0.390% | 0.5361 | 0.1063 | 0.0216 | 0.1747 | 0.1036 | 0.5564 |
| 17 | `forknetv5_tile640_t55` | 0.000% | 0.5005 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 17 | `gbmseg_kidney1shot_full560` | 4.020% | 0.4903 | 0.0091 | 0.0114 | 0.0388 | 0.1838 | 0.0217 |
| 17 | `gbmseg_lung46ref_full560` | 8.376% | 0.8181 | 0.1668 | 0.1305 | 0.2257 | 0.5955 | 0.1393 |
| 17 | `gbmseg_lung46ref_tile560` | 50.426% | 0.4108 | 0.0141 | 0.0197 | 0.0405 | 0.4777 | 0.0211 |
| 46 | `forknetv5_full_t55` | 0.170% | 0.5209 | 0.0667 | 0.0660 | 0.0815 | 0.0461 | 0.3498 |
| 46 | `gbmseg_kidney1shot_full560` | 2.852% | 0.5065 | 0.0384 | 0.0160 | 0.0532 | 0.1077 | 0.0353 |
| 46 | `gbmseg_lung17ref_full560` | 34.390% | 0.8305 | 0.1327 | 0.1099 | 0.0970 | 0.4005 | 0.0552 |
| 46 | `gbmseg_lung17ref_tile560` | 4.393% | 0.5361 | 0.0824 | 0.0744 | 0.0696 | 0.2723 | 0.0399 |
| 05 | `forknetv5_full_t55` / `tile640_t55` | 0.000% / 0.008% | 0.5000 / 0.5011 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

```bash
~/.venvs/gbm-omniem-30df5c9/bin/python -B scripts/basement_membrane/kidney_transfer.py --self-check
~/.venvs/gbm-omniem-30df5c9/bin/python -B scripts/basement_membrane/kidney_transfer.py runs/20261215-1.11-kidney-transfer
```
