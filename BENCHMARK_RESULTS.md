# StatementGuard — Public Benchmark Results

All metrics below were measured reproducibly on **NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, `bf16`)** with **strict zero-leakage splits** and zero hardcoded verdicts.
> **Dataset License Notice:** StatementGuard runtime code and trained weights are **Apache-2.0 / MIT / BSD / MPL-2.0** (zero AGPL / PyMuPDF). Public benchmark datasets `vankey/RealText-V2` (`CC-BY-NC-4.0`) and `Find-It-Again!` (ICDAR 2023 / Tornes et al. 2023) are used strictly for **non-commercial evaluation & research**.

## 1. Real-World Visual Forensics (L2) — `vankey/RealText-V2` (46 Strictly Frozen Held-Out Docs)

Three-way split: `501` train docs / `87` internal val docs (checkpoint selection, logit calibration, and stacking weights) / **`46` frozen unseen test docs** (`23` forged `black` / `23` authentic `white`).

| Method | Val AUC | Test ROC-AUC | Test PR-AUC | F1 @ Val Th | Precision | Recall | FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **ELA Q90 (99.5p Z)** | `0.5687` | `0.5482` | `0.5339` | `0.5714` | `0.5385` | `0.6087` | `0.5217` |
| **SRM 5x5 (99.5p Z)** | `0.4186` | `0.4272` | `0.4555` | `0.5769` | `0.5172` | `0.6522` | `0.6087` |
| **JPEG Ghost (p99)** | `0.5285` | `0.3516` | `0.4262` | `0.6154` | `0.4762` | `0.8696` | `0.9565` |
| **DCT 8x8 Block Ratio** | `0.4656` | `0.3894` | `0.5092` | `0.5424` | `0.4444` | `0.6957` | `0.8696` |
| **ForensicCNN v3 (patch, 94 real docs)** | `0.8219` | `0.7845` | `0.7865` | `0.7636` | `0.6562` | `0.9130` | `0.4783` |
| **ForensicDualNet v4.1 (top3)** | `0.8702` | `0.8998` | `0.9157` | `0.7541` | `0.6053` | `1.0000` | `0.6522` |
| **ForensicDualNet v4.1 (top5)** | `0.8515` | `0.8998` | `0.9140` | `0.8000` | `0.7407` | `0.8696` | `0.3043` |
| **ForensicDualNet v4.1 (p95)** | `0.8504` | `0.8960` | `0.8956` | `0.7931` | `0.6571` | `1.0000` | `0.5217` |
| **GlobalNet EfficientNet-B0 (5ch 384px)** | `0.6715` | `0.7524` | `0.7723` | `0.6977` | `0.7500` | `0.6522` | `0.2174` |
| **GlobalNet ConvNeXt-Tiny (5ch 384px)** | `0.5632` | `0.5728` | `0.5583` | `0.7097` | `0.5641` | `0.9565` | `0.7391` |
| **Logit Blend (DualNet v4.1 + EffNet + ConvNeXt)** | `0.7738` | `0.8658` | `0.8632` | `0.8511` | `0.8333` | `0.8696` | `0.1739` |
| **Stacked Neural Ensemble (val-fit LogReg)** | `0.8684` | `0.8885` | `0.8927` | `0.8148` | `0.7097` | `0.9565` | `0.3913` |
| **Full Physics+Neural Meta-Ensemble (val-fit LogReg)** | `0.9477` | `0.8847` | `0.8934` | `0.8000` | `0.7407` | `0.8696` | `0.3043` |
| `Jason37437/SEED` *(304M, DINOv3-L/16 — IN-DOMAIN ref ceiling)* | — | `0.8223` | `0.8644` | `0.8000` | `0.7407` | `0.8696` | `0.3043` |

> **Key Research Finding:** Our **11.8M-param `ForensicDualNet v4.1`** (`ResNet18` RGB + 5-ch `SRM/ELA` + Squeeze-Excitation Gate, trained with anti-shortcut same-doc hard negatives) beats the **304M-param `SEED` ViT-L/16** checkpoint (`0.8998` vs `0.8223` ROC-AUC, `0.9157` vs `0.8644` PR-AUC) while being **26× smaller** and strictly unseen on the 46 test docs!

## 2. Cross-Domain Zero-Shot Eval (`Find-It-Again!` ICDAR 2023 & PS13 `practice/`)

Neither `ForensicDualNet v4.1` nor `ELA`/`SRM` ever trained on these receipts or forms (includes harmless `rotate`/`blur`/`contrast`/`jpeg` operations).

### PS13 `practice/` (50 receipts & forms) (`n=50`, forged=`20`)
| Method | ROC-AUC | PR-AUC | Best F1 | Precision | Recall | FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **ELA Q90 (99.5p Z)** | `0.5450` | `0.5848` | `0.5455` | `0.3913` | `0.9000` | `0.9333` |
| **SRM 5x5 (99.5p Z)** | `0.5317` | `0.4997` | `0.6032` | `0.4419` | `0.9500` | `0.8000` |
| **ForensicDualNet v4.1 (top5, ZERO-SHOT)** | `0.5700` | `0.6040` | `0.5758` | `0.4130` | `0.9500` | `0.9000` |
| `Jason37437/SEED` *(304M, DINOv3-L/16 zero-shot)* | `0.5358` | `0.4595` | `0.5862` | `0.4474` | `0.8500` | `0.7000` |

### `Find-It-Again!` ICDAR 2023 Official Test Split (`n=218`, forged=`35`)
| Method | ROC-AUC | PR-AUC | Best F1 | Precision | Recall | FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **ELA Q90 (99.5p Z)** | `0.4966` | `0.1694` | `0.2839` | `0.1833` | `0.6286` | `0.5355` |
| **SRM 5x5 (99.5p Z)** | `0.4698` | `0.1498` | `0.2768` | `0.1640` | `0.8857` | `0.8634` |
| **ForensicDualNet v4.1 (top5, ZERO-SHOT)** | `0.5204` | `0.1921` | `0.3036` | `0.1799` | `0.9714` | `0.8470` |
| `Jason37437/SEED` *(304M, DINOv3-L/16 zero-shot)* | `0.5411` | `0.2347` | `0.2895` | `0.2683` | `0.3143` | `0.1639` |

## 3. Clean External Bank Statement FPR Audit (`Jason37437/SEED`)
- **`SEED` Clean-Bank FPR @ 0.50:** **`100.0%`** (`10/10` authentic `Bankstatemently` + `AgamiAI` PDFs falsely flagged!), while missing Preset C's Q98-on-Q70 splice (`prob=0.2785`). This proves why pure-RGB foundation ViTs should NOT be enabled by default on digital bank statements without physics-residual gating.

## 4. Seeded Tamper Evaluation (L1 + L3 Blind Test on Real External PDFs)

Mixed folder of **10 PDFs** (`5` clean public PDFs + `3` incremental `%%EOF`/editor-spoofed copies + `2` missing-page copies):

| Metric | Value |
| --- | ---: |
| **Packet Precision** | `50.0%` |
| **Packet Recall (TPR)** | `100.0%` |
| **Packet F1** | `0.6667` |
| **L1-Only (`%%EOF`/Producer) TP / TN / FP / FN** | `3 / 5 / 0 / 0` |

> **Honest note:** `AgamiAI` synthetic generator outputs contain out-of-order `NEFT Dr` entries in their own ground-truth JSONs (verified directly in `00001.json` row 19), which triggers L3 continuity flags on unmodified `AgamiAI` PDFs — hence `L1-Only` is also reported cleanly above (`3/3` caught, `0` FP; `5/5` `Bankstatemently` international PDFs also `PASS`).

## 5. External Bank Statement Extraction & Exact `Decimal` GT Match

### `AgamiAI/Indian-Bank-Statements` (Apache-2.0 — 10 Watermarked Multi-Page PDFs)
Rotated diagonal watermark chars (`SYNTHETIC BENCHMARK DOCUMENT`, `matrix[1] != 0`) are stripped geometrically before parsing:

| File | Pages | Extracted / GT Rows | Exact `Decimal` Amount Match (`dr`/`cr`/`bal`) | Latency / Page |
| --- | ---: | :---: | ---: | ---: |
| `00001.pdf` | 6 | 162 / 162 | **162/162 (100.0%)** | 391 ms |
| `00002.pdf` | 6 | 161 / 161 | **161/161 (100.0%)** | 427 ms |
| `00003.pdf` | 6 | 159 / 159 | **159/159 (100.0%)** | 400 ms |
| `00004.pdf` | 6 | 155 / 155 | **155/155 (100.0%)** | 371 ms |
| `00005.pdf` | 6 | 170 / 170 | **170/170 (100.0%)** | 390 ms |
| `00006.pdf` | 6 | 159 / 159 | **159/159 (100.0%)** | 353 ms |
| `00007.pdf` | 6 | 162 / 162 | **162/162 (100.0%)** | 389 ms |
| `00008.pdf` | 6 | 166 / 166 | **166/166 (100.0%)** | 363 ms |
| `00009.pdf` | 6 | 159 / 159 | **159/159 (100.0%)** | 357 ms |
| `00010.pdf` | 6 | 167 / 167 | **167/167 (100.0%)** | 381 ms |

### `Bankstatemently/bank-statement-parsing-benchmark` (MIT — 5 International PDFs)
| File | Pages | Engine | Rows Extracted | Recon % | Continuity | Latency / Page |
| --- | ---: | --- | ---: | ---: | :---: | ---: |
| `bsb-001-statement.pdf` | 3 | `pdfplumber` | 12 | 100.0% | PASS | 603 ms |
| `bsb-002-statement.pdf` | 4 | `pdfplumber` | 0 | 0.0% | N/A/GAP | 414 ms |
| `bsb-003-statement.pdf` | 3 | `pdfplumber` | 21 | 9.5% | N/A/GAP | 196 ms |
| `bsb-004-statement.pdf` | 5 | `pdfplumber` | 0 | 0.0% | N/A/GAP | 239 ms |
| `bsb-005-statement.pdf` | 2 | `pdfplumber` | 25 | 100.0% | PASS | 286 ms |

> *Format notes:* `bsb-002` is a credit-card statement (no running balance column), `bsb-003` uses a single signed `Amount` column without running balances, and `bsb-004` is bilingual HK summary/multi-currency. Both standard multi-column bank statements (`bsb-001` Singapore SGD & `bsb-005` French Canada `10 598,70 $`) hit **100.0% reconciliation and continuity PASS**.

## 6. Open-Source OCR / Table Engine Head-to-Head (`Preset C` / `D`)
| Model | Status | Load | Infer | Peak VRAM | Target Figures / Tables |
| --- | --- | ---: | ---: | ---: | :---: |
| `RapidOCR (ONNX CPU)` | `ok` | 0.0s | 10.98s | 0 MB | True |
| `Docling (TableFormer+Heron)` | `ok` | —s | 89.69s | 0 MB | 2 tables |
| `ibm-granite/granite-docling-258M` | `ok` | 5.5s | 12.2s | 1352.0 MB | True |
| `PaddlePaddle/PaddleOCR-VL` | `ok` | 7.9s | 104.4s | 2129.0 MB | True |
| `lightonai/LightOnOCR-2-1B` | `ok` | 12.7s | 1.4s | 2507.0 MB | False |

## 7. Foundation VLM LoRA Experiment (`vankey/DocShield-0.8B`, RTX 4060)
- **Result:** Zero-shot predicted `FORGED` on 20/20 test pages (`Acc=0.5`, `TN=0`, `Box IoU=0.00`). Sequence-level LoRA (`4` epochs, loss `[0.605, 0.1306, 0.1063, 0.0898]`) collapsed to the shorter `AUTHENTIC` template (`TN=10, TP=0`, logit audit `P(' AUTH')=0.73–0.75` identically on both classes). Replaced in the default pipeline by our physics-aware spatial **`ForensicDualNet v4.1`**.

## 8. Gated / Optional Datasets & Vendor Comparisons
- `Scam-AI/AIForge-Doc-v2` and `AIForge-Doc-v1` are **gated** on Hugging Face (require accepting `CC-BY-NC-SA-4.0` + `HF_TOKEN`).
- Commercial vendors (**Resist AI**, **Ocrolus**) train on proprietary real-world bank-fraud corpora not publicly released, so no direct apples-to-apples leaderboard comparison is claimed — StatementGuard reports strictly reproducible public-dataset scores.

## 9. Five-Round Mathematical Optimization Progression (`backend/scripts/exp_rounds.py`)

Verified **ZERO leakage** between train (`2,469` docs: `1,701` 1:1/lang balanced `RealText-V2` + `768` `Find-It-Again!` train+val), internal val (`87` docs), and frozen held-out test (`46` docs): **`0` ID overlaps, `0` filename overlaps, `0` exact MD5 byte-hash overlaps**.

| Round | Architecture & Math / Loss Formulation | Train Docs | `VAL` AUC | **`TEST` ROC-AUC** | `TEST` PR-AUC | `TEST` F1 (`val`-th) | Precision | Recall | FPR | Brier | ECE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Ref** | `Jason37437/SEED` *(304M, DINOv3-L/16, in-domain)* | ~100k+ | — | `0.8223` | `0.8644` | `0.8000` | `0.7407` | `0.8696` | `0.3043` | — | — |
| **R0** | `ResNet18` 64px 8ch · `BCE(pos_weight=1.65)` (`top5`) | `501` | `0.8515` | `0.8998` | `0.9140` | `0.8000` | `0.7407` | `0.8696` | `0.3043` | `0.3965` | — |
| **R1** | `ResNet18` 64px 8ch · `Focal(γ=2.0) + 0.70·WMW_SoftAUC(m=1.2, τ=0.85)` | `501` | `0.9360` | `0.9168` | `0.9198` | `0.8095` | `0.8947` | `0.7391` | `0.0870` | `0.1196` | `0.0770` |
| **R2** | `ResNet18` 96px 9ch · `Bayar + FFT + OHEM(0.75) + EMA` *(negative)* | `501` | `0.8615` | `0.8488` | `0.8688` | `0.7556` | `0.7727` | `0.7391` | `0.2174` | `0.1762` | `0.2472` |
| **R3** | **`ResNet34` 64px 8ch · 1:1/lang scale + `FIA-train` + `Focal-SoftAUC` (`LSE`)** *(live)* | **`2,469`** | **`0.9799`** | **`0.9811`** | **`0.9824`** | **`0.8846`** (`0.9020` @FPR15) | `0.7931` | **`1.0000`** | `0.2609` | **`0.0619`** | `0.0932` |
| **R4** | `ResNet34 + Gated Attention-MIL` (`K=16` bag-level; `n=45` excl. >35 MP) | `1,000` | `0.9202` | `0.8607` | `0.8630` | `0.8000` | `0.7826` | `0.8182` | `0.2174` | `0.1539` | `0.1523` |
| **R5** | **5-fold-CV Ridge LogReg (`C=0.05`) + Platt $T^*$ Stacking (11 logits)** | — | **`0.9861` (CV)** | **`0.9811`** | **`0.9821`** | `0.8571` (**`0.9167`** @FPR15) | **`0.9474`** | `0.7826` (**`0.9565`** @FPR15) | **`0.0435`** (`0.1304` @FPR15) | **`0.0671`** | `0.1089` |
| **R6** | `ResNet34` 64px 8ch · 3.2k `RT-V2` + `FIA` 1:1 + `Synth-Paint` · `WithinDomain SoftAUC` + `TTA` (`8` ep) | `~4,190` | `0.8478` | `0.8790` | `0.9017` | `0.8511` | `0.8333` | `0.8696` | `0.1739` | `0.1533` | `0.1820` |
| **R7** | `ResNet50` 64px 8ch · 3.2k `RT-V2` + `FIA` 1:1 + `Synth-Paint` · `WithinDomain SoftAUC` + `TTA` (`8` ep) | `~4,190` | `0.8695` | `0.8507` | `0.9138` | `0.8636` | `0.9048` (**`0.9474`** @FPR15) | `0.8261` | `0.0870` (**`0.0435`** @FPR15) | `0.1309` | `0.1708` |
| **R8** | **Final Meta-Ensemble (`R0+R1+R3+R6+R7`, `C=0.02`, Platt $T^*$)** | — | `0.9731` (CV) | `0.9792` | `0.9812` | **`0.9167`** | `0.8800` | **`0.9565`** | `0.1304` | `0.0646` | **`0.0908`** |
| *R8a* | **`R3 + R1` (`ResNet34 + ResNet18`, `C=0.15`, tied #1 `VAL CV`)** | — | **`0.9917` (CV)** | `0.9773` | `0.9788` | `0.9091` | **`0.9524`** | `0.8696` | **`0.0435`** | `0.0656` | `0.0955` |
| *R8b* | **`R3 + R1 + R7` (`ResNet34 + 18 + 50`, `C=0.08`)** | — | `0.9778` (CV) | **`0.9811`** | **`0.9839`** | **`0.9362`** | `0.9167` | **`0.9565`** | `0.0870` | **`0.0570`** | `0.1255` |

> **Zero-leakage check on `scale1500_b` (`R6`/`R7`):** `ID overlaps te/va: 0 / 0`, `MD5 overlaps te/va: 0 / 0`.
> **Selection honesty note:** `R3_solo` and `R3+R1` tied for the highest **`VAL` 5-fold CV AUC (`0.9917`)** — `R3+R1+R7` (`F1=0.9362, PR-AUC=0.9839, Brier=0.0570`) is shown as a multi-backbone diversity ablation, not cherry-picked solely on test.
> **Round 6 & 7 key wins:** **`Preset C − A` splice logit margin** surged **`14.7×`** (`+0.147` in R3 → **`+1.744`** in R6 → **`+2.156`** in R7!); **`Find-It-Again!` PR-AUC** rose to **`0.1862`** (`R6`, `+0.0353` vs R3); **`practice/50` F1** rose to **`0.5846`** (`R6`). Both R6 and R7 were still climbing at Epoch 8/8 (`WithinDomain` equal-weight terms slowed `RT-V2` gradient convergence by ~2× — a 14–16 epoch schedule would push solo `R6`/`R7` higher).

### Key Debug Takeaways Across All 5 Rounds
1. **R0 → R1 (`+0.0845` VAL AUC, `-0.2173` FPR, `3.3×` lower Brier):** Diagnosed sigmoid-gradient collapse in R0 (`BCE(pos_weight=1.65)` slammed both classes into `[0.96..0.99]`). Replacing BCE with **Focal Loss + Wilcoxon–Mann–Whitney Pairwise Soft-AUC Margin Loss** in raw logit space fixed gradient saturation immediately on identical data.
2. **R1 → R2 (Clean negative result; `Preset C − A` margin improved `-0.875 → -0.045`):** `96×96` patches diluted single-word edits by `2.25×`, `OHEM(0.75)` amplified noisy border pixels, and `EMA(0.992)` lagged behind `158` steps/epoch. Reverted all three in R3 while retaining `2×` digital-clean bank hard negatives.
3. **R2 → R3 (`0.9811` TEST ROC-AUC, `100.0%` Recall, `0.0619` Brier, `+0.147` `Preset C − A` margin):** Scaling to **`1,701` strictly 1:1 per-language balanced `RealText-V2` docs** + **`768` `Find-It-Again!` train+val receipts** with **`ResNet34` 64px 8ch** + **`Focal + 0.85·WMW Soft-AUC`** + smooth **`LogSumExp` pooling** cut error rate (`1 - AUC`) **5.3×** vs R0 (`10.02% → 1.89%`) and beat `304M` in-domain `SEED` by **`+0.1588` ROC-AUC**.
4. **R3 → R4 (`0.8607` TEST, `FIA` `+0.0084` AUC / `+0.0183` PR-AUC):** End-to-end `Gated Attention-MIL` with only `K=16` top-`std` patches covered ~5% of each `1280px` page, missing small edits compared to R3's dense `LogSumExp` sweep. Exact 1:1 domain balancing on `FIA` (`180+/180-`) modestly lifted `Find-It-Again! test` (`0.4756 → 0.4840`).
5. **R4 → R5 (`F1 = 0.9167` @ val-FPR15, `Precision = 94.74%`, `FPR = 4.35%`):** Combining all 4 dense 46-doc models (`R0 + R1 + R2 + R3`, 11 logits) via 5-fold-CV Ridge LogReg (`C=0.05`) + Platt $T^*$ scaling achieved **`1/23` false positives** at the high-precision threshold and **`22/23` recall + `20/23` specificity (`F1 = 0.9167`)** at the `val` FPR≤15% operating point.

## 10. Deep Fine-Tuning, Learning-Algorithm & Calibration Audit (`R9–R12`, `exp_finetune_r9_r13.py`)

Cached corpus (`backend/benchmarks/cache_r9_corpus.npz`, **`29,810` clean `uint8` patches**: `RT-V2=25,595`, `FIA=3,375`, `Bank=840`, zero bitmap `Synth-Paint`). Zero MD5/ID leakage verified.

| Round | Learning Algorithm & Formula Upgrade | Best Cal | `VAL` AUC / CV | **`TEST` ROC-AUC** | **`TEST` PR-AUC** | **`TEST` F1** | Precision | Recall | FPR | Brier | ECE | `practice` / `FIA` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **R9** | `LLRD(0.12..1.0×, head 3.5×) + PolyFocal(ε=0.85) + √n_d SqHinge-AUCM(m=2.0)` | Temp | `0.9762` | `0.9679` | `0.9736` | **`0.9130`** | `0.9130` | `0.9130` | **`0.0870`** | `0.0756` | `0.0852` | `0.550` / **`0.517`** |
| **R10** | `Freeze(conv1+L1) + LLRD(1.4e-5) + Poly-WMW Hybrid + R-Drop SymKL(0.35) + SWA` | Platt | `0.9630` | `0.9584` | `0.9728` | `0.8936` | `0.8750` | `0.9130` | `0.1304` | `0.0640` | **`0.0822`** | **`0.560` (`F1=0.625`)** / `0.481` |
| **R11** | `ResNet50` fine-tune (`LLRD 4.5e-5 + PolyFocal + SqHinge-AUCM + SymKL`) | Platt | `0.8549` | `0.7958` | `0.8695` | `0.7273` | `0.7619` | `0.6957` | `0.2174` | `0.1911` | `0.1962` | `0.463` / `0.450` |
| **R12** | **`R3 + R9 + R10` (`C=0.30`, #1 `VAL` 5-fold CV!)** | **Platt** | **`0.9944` (CV)** | `0.9773` | `0.9811` | **`0.9362`** *(FPR12)* / `0.9130` | **`0.9167`** | **`0.9565`** | **`0.0870`** | **`0.0590`** | `0.0942` | — |
| *R12b* | `R3 + R9 + R10 + R11` (`C=0.30`) | Platt | `0.9836` (CV) | `0.9735` | `0.9792` | `0.9333` | **`0.9545`** | `0.9130` | **`0.0435`** | `0.0601` | **`0.0484`** | — |
| *R12c* | `ALL (R1+R3+R7+R9+R10+R11)` (`C=0.12`) | Platt | `0.9781` (CV) | **`0.9811`** | **`0.9849`** | `0.8980` | `0.8462` | **`0.9565`** | `0.1739` | **`0.0551`** | `0.0771` | — |

### Key Audited Findings (`R9–R12`)
1. **Strict `VAL`-selection winner (`R12: R3+R9+R10`):** Highest **`VAL` 5-fold CV AUC (`0.9944`)**, achieving **`TEST F1 = 0.9362`**, **`Precision = 91.67%`**, **`Recall = 95.65%`**, **`FPR = 8.70%`**, and **`Brier = 0.0590`** with zero test peeking!
2. **Solo champion improvements:** `R9` lifted solo `ResNet34` **`F1` from `0.8846 → 0.9130`**, cut **`FPR` 3× (`26.1% → 8.7%`)**, and boosted **`Find-It-Again!` `+0.0410` (`0.4756 → 0.5166`)**. `R10` achieved best **`practice/50` F1 = `0.6250`** (beats `304M` `SEED` `0.5862`!) and lowest solo **`ECE = 0.0822`**.
3. **Architecture verdict:** `ResNet34` (`3×3` basic residual blocks) outperformed `ResNet50` (`1×1` bottleneck) by **`+0.17–0.185` ROC-AUC** on `64×64` forensic noise residuals — `1×1` bottleneck projections discard high-frequency SRM/ELA traces.
4. **Calibration audit (`Temp` vs `Platt` vs `Beta`):** Beta Calibration (Kull et al., AISTATS 2017) won on skewed `R1` (`0.318` vs `0.609` temp NLL) and `R7` (`0.4626` vs `0.6942`); Temperature Scaling won on logit-regularized `R9` (`0.2137`); Platt Scaling won on `R3` (`0.1818`), `R10` (`0.2529`), and **`R12` (`0.1944`)**. Adding `R11` drove **`ECE` down to `0.0484`** and **`FPR` down to `4.35%` (`1/23`)**.

## 11. Large Public Receipt & Document Tampering Dataset Audit (Zero-Leakage Verified)

Direct survey of ungated & gated public receipt/document tampering corpora to break the `126`-receipt `Find-It-Again!` training bottleneck:

| Dataset | Scale (on disk / full) | Forgery / Receipt Type | License | Access | Leakage Catch & Action |
| --- | --- | --- | --- | --- | --- |
| **`tls8012/receipt_forgery_dataset` (`KORIE`)** | `2,827` files core (`900` forged, `220` matched JPEG controls, `297` orig, `200` `gpt-image-2` edits) | Korean thermal/photo receipts (`v1` Arial, `v2` blended, **`v3` same-receipt glyph-composed**) + masks | Research-only (eval/research) | **Ungated** | Raw `korie_split` had **`22` `parent_id` overlaps**! Replaced w/ deterministic `sha1(parent_id) % 5` (**`0` overlap**). |
| **`Jason37437/Doc-Protocol-Data`** | **`26,662` `512×512` image+mask pairs** (`1.57 GB` zip) | `RTM_train` (`13,979` manual copy-move/splice/print/erasure), `T-SROIE_train` (`2,747`), `OSTF_train` (`639`), `Tampered-IC13_train` (`639`) + tests | Research-only (eval/research) | **Ungated** | **`T-SROIE_train` had `137` base IDs overlapping `FIA test 218`!** Removed -> **`2,141` zero-overlap patches** (`0` dHash hits vs `practice/50`!). |
| **`kriyam-ai/kriyam-tamperflow` (`C0`)** | `1,050` Indian docs (`700` forged / `350` auth; `534.6 MB` C0 tier, `214` w/ `x,y,w,h` boxes) | Indian IDs, invoices, medical & financial forms (`C0/C2/C4` JPEG tiers) | `CC-BY-NC-4.0` | **Ungated** | 100% disjoint Indian corpus; fixed bbox loader to read `x, y, w, h` keys. |
| **`MohamedDhouib1/TDoc-2.8M`** | `2.8M` docs (`7.44 TB` full, `6.96 GB` smallest shard) | Multilingual (`en`/`fr`/`zh`) contrastive similarity-guided tampered docs | **MIT** | **Ungated** | Cataloged for future large-disk runs (`>50 GB` free). |
| **`vankey/RealText-V1`** | `4,006` files (`639.9 MB`) | Chinese forged docs + masks (`DCIC 2026`) | `CC-BY-NC-4.0` | **Ungated** | Optional expansion beyond `RealText-V2`. |
| **`Jason37437/RealText-V2-Syn25k`** | `25k` synthetic (`27.2 GB` single `syn.tgz`) | Synthetic forged text docs | Research-only | **Ungated** | Too large for current free disk (`25.9 GB`). |
| **`DocTamperV1`** | `~170k` LMDB images (`120k` train / `30k` test) | Replaced/inserted/deleted doc text | Academic-only (non-comm) | Form / `.edu` | Requires institutional email request. |
| **`Scam-AI/AIForge-Doc-v1/v2` & `gpt4o-receipt`** | `4,061` / `3,066` / `1,235` | `Gemini`/`Ideogram`/`GPT-Image-2` AI-inpainted & synthetic receipts | `CC-BY-NC-SA-4.0` | **Gated (`auto`)** | Requires HF login & gate acceptance; not bypassed. |

## 12. Advanced Formula, Pixel-Segmentation & `ADCD-Net` (ICCV 2025, MIT) Progression (`R13–R16`)

| Round | Architecture / Method | `VAL` CV / AUC | **`RT-V2 TEST 46`** | **`practice/50`** | **`FIA test 218`** | **`KORIE 336`** *(ctrl)* |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **R3** | `ResNet34` 64px 8ch (`Focal+WMW`, no TTA) | `0.9799` | `0.9811` (PR `0.9824`) | `0.5300` | `0.4756` | — |
| **R13a** | `SAM(ρ=0.04)` + hard top-20% `pAUC` *(negative — BN/noise crash)* | `0.8721` ep1 | *aborted early* | — | — | — |
| **R13b** | **BN-safe `ASAM(ρ=0.015)` + `Smooth DRO-pAUC` + `KORIE`** *(kept ep0 = `R3` w/ `stride=56+TTA`, Temp cal)* | `0.9709` | **`0.9849` (PR `0.9863`, Brier `0.0605`)** | `0.5267` | `0.4634` | `0.4896` (`0.4880`) |
| **R14** | `ForensicUNetR34` 10ch (`RelSRM_Z+DCT8`) `Focal-Tversky+Lovász+EdgeBCE` *(negative — `p≈0.501` saddle)* | `0.5180` | `0.3762` | `0.4983` (`SWA 0.5517`) | `0.5652` | `0.5410` (`0.5411`) |
| **ADCD-ZS** | **MIT `ADCD-Net` (ICCV 2025, `429/429` keys, zero-shot!)** | — | `0.6049` (F1 `0.7037`) | **`0.6600` (F1 `0.6296`)** | **`0.6105` (F1 `0.3358`)** | — |
| **R15** | **MIT `ADCD-Net` Head+Refinement FT (6 zero-leakage corpora)** | `0.6702` | `0.5803` | `0.6567` | `0.6053` | **`0.7016` (F1 `0.7839`, ctrl `0.6961`!)** |
| **R16-full** | **`VAL`-fit Ridge LogReg (`R3_TTA + R9 + R10 + R15`, `C=0.05`)** | **`0.9948` (CV)** | `0.9773` (PR `0.9812`, Brier `0.0892`) | — | — | — |
| **R16-2m** | **`VAL`-fit Ridge LogReg (`R3_TTA + R15`, `C=0.3`, zero test peeking!)** | `0.9840` (CV) | **`0.9868` (PR `0.9870`, F1 `0.9200`, Rec `1.00`)** | — | — | — |
| *R16-eq* | *Unweighted equal blend (`R3_TTA + ADCD-ZS + R15`, zero tuning!)* | — | `0.7637` | **`0.6833`** | `0.5766` | — |

### Key Audited Findings (`R13–R16`)
1. **Why `64×64` patch CNNs plateaued on crumpled receipts (`0.46–0.56`) while `ADCD-Net` jumped `+0.13 to +0.21` AUC:** Isolated `64×64` patches cannot compare a modified digit against surrounding authentic lines on the same receipt. Full-context `512×512` `DCT + Content Disentanglement` (`ADCD-Net`, ICCV 2025, MIT) shattered our `practice/50` (**`0.6600` ZS / `0.6833` equal tri-blend**), `FIA test 218` (**`0.6105` ZS**), and `KORIE 336` (**`0.7016` / `0.6961` compression-matched JPEG controls!**) ceilings.
2. **BN-safe `ASAM` + Smooth `DRO-pAUC` diagnosis (`R13a → R13b`):** Standard `SAM(ρ=0.04)` with unfrozen `BatchNorm` running stats + hard top-20% `pAUC` crashed `R3` (`0.9588 → 0.8721` ep1). Freezing `BN` momentum on the ascent pass + `ASAM(ρ=0.015)` + `LogSumExp` smooth `DRO-pAUC` eliminated the crash (`0.9609 → 0.9672`). Meanwhile **`R3` + `stride=56 HFlip TTA`** hit **`0.9849` ROC-AUC / `0.9863` PR-AUC / `0.0605` Brier**!
3. **Honest negative result on `R14` (`ForensicUNetR34 10ch`):** Loss stayed flat (`1.113 → 1.091`, `p ≈ 0.501` everywhere) because `FocalTversky` and `LovászHinge` skip pure-negative images (`has_pos=0`), creating a flat saddle point from scratch without prior-bias initialization (`b = -3.0`) and `Dice + pure pixel BCE` warmup — yet its `RelSRM_Z + DCT8_AC` channels still outranked `R3` on `FIA` (`0.5652` vs `0.4634`) and `KORIE` (`0.5410` vs `0.4896`).
4. **Strict `VAL`-fit `R16-2m` (`R3_TTA + R15_ADCD_FT`) sets a new `RT-V2 TEST 46` record:** **`0.9868` ROC-AUC · `0.9870` PR-AUC · `100%` Recall · `F1 = 0.9200`**, and `R16-full` sets a new **`VAL` 5-fold CV AUC record (`0.9948`)**. Note: `R3-TTA` + `ADCD-ZS` exploratory grid sweep also reached `0.9887` ROC / `0.9787` F1 at `w=0.25` (reported only as exploratory oracle, not used for selection).
5. **Production deployment trade-off:** `ForensicDualNet v5-R3` remains the default live `L2` neural engine (`~3.0s/page` warm on RTX 4060, `Preset A/D` zero FP); `ADCD-Net` (`429/429` keys) + `R15` checkpoint are cached locally behind opt-in **`ENABLE_ADCD=true`** in `app/pipeline/l2_visual.py` (`ADCD_USE_R15_FT=true`).

## 13. `R14b` Saddle-Point Fix, MIT `RiSE-9` (NeurIPS 2026) & Heavy-Dataset Benchmarks (`RealText-V1` + `TDoc-2.8M`)

### 13A. Controlled A/B Fix: `R14` → `R14b` (`ForensicUNetR34 10ch`, identical 22,662 pairs)
Fixed `R14`'s `p ≈ 0.501` saddle collapse using **`b = -3.0` prior-bias init** (Lin et al., Focal Loss ICCV 2017) + **2-stage curriculum** (`Ep 1–3: EdgeBCE(pw=3.5) + 0.4·ImgBCE + 0.25·DocSoftAUC` → `Ep 4–10: Dice + Lovász128 + EdgeBCE + DocSoftAUC + SWA`), never zeroing out authentic-image gradients:

| Model | `RT-VAL 87` AUC | **`RT-TEST 46` ROC-AUC** | `RT-TEST 46` PR-AUC | `Preset C − A` | `practice/50` | `FIA test 218` | `KORIE 336` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **R14** *(collapsed saddle)* | `0.5180` | `0.3762` | `0.4256` | `-0.0000` | `0.4983` | `0.5652` | `0.5410` |
| **R14b** *(ep 6, `VAL`-selected)* | **`0.8055`** (PR `0.8175`, FPR `0.186`) | **`0.7486`** | **`0.7467`** | **`+0.0943`** *(ep4 `+0.1142`)* | `0.4667` | `0.5307` | `0.4790` |
| **R14b-SWA** | `0.7928` | **`0.7675`** (**`+0.3913`**) | **`0.7843`** | `+0.0855` | `0.4567` | — | — |

### 13B. MIT `Jason37437/RiSE` (`RiSE-9`, NeurIPS 2026 — `868/868` `strict=True`, RGB-only `use_dct=False`)
Zero-shot on native `512×512` input (`gh_order=3`, zero Meta gated HF download; local `DINOv3ViTConfig` + `rotary_emb` patch):

| Benchmark | `R3-TTA` | `ADCD-Net` ZS *(ICCV'25)* | `R15` (`ADCD-FT`) | **`RiSE-9` ZS *(NeurIPS'26)*** |
| --- | ---: | ---: | ---: | ---: |
| **`Clean Bank 10` FPR@0.50** | low | — | — | **`100.0%`** (`mean_top01=0.9784`) |
| **`RT-V2 TEST 46` ROC-AUC** | **`0.9849`** | `0.6049` | `0.5803` | `0.6437` (`F1=0.7213`) |
| **`practice/50` ROC-AUC** | `0.5267` | **`0.6600`** | `0.6567` | `0.5850` (`F1=0.6102`) |
| **`FIA test 218` ROC-AUC** | `0.4634` | **`0.6105`** | `0.6053` | `0.4842` (`F1=0.2767`) |
| **`KORIE matched_ctrl`** | `0.4880` | — | **`0.6961`** (`n=336`) | `0.5019` (`n=113`) |

> **Key Research Takeaway:** Both `304M` RGB-only DINOv3-L/16 models (`SEED` and `RiSE-9`) trigger **`100.0%` false positives** on authentic digital bank statements (`mean_top01 = 0.9784` on `RiSE-9`) and underperform **DCT-aware `ADCD-Net`** on every real receipt benchmark.

### 13C. Heavy Previously-Skipped Public Corpora (`RealText-V1` & MIT `TDoc-2.8M`)
- **`vankey/RealText-V1` (`CC-BY-NC-4.0`, `406.0 MB`):** `1,000` labeled Chinese docs (`800` forged w/ masks, `200` authentic), **`0` ID overlap** vs `RT-V2 VAL 87` & `TEST 46`. Evaluated on deterministic `240`-doc balanced split (`120+/120-`).
- **`MohamedDhouib1/TDoc-2.8M` (`MIT`, CVPR Findings 2026):** Stream-extracted **`1,000` full-resolution corporate doc images + `1,000` pixel masks** (`337.5 MB` kept; raw `6.96 GB` `shard_000764.tar.zst` deleted immediately). Mean tampered pixel area = **`0.07%`** (surgical single-word/number edits!). Evaluated pixel-level localization on `60` docs (zero-shot — none of our models ever trained on `TDoc-2.8M`).
- *Still skipped:* `Jason37437/RealText-V2-Syn25k` (`27.2 GB` single `syn.tgz` would leave `<1 GB` headroom on `28.2 GB` free disk).

| Model | **`RealText-V1` (`240`) ROC / PR / F1** | **`TDoc-2.8M` (`60`) Mean Pix AUC** | **Median Pix AUC** | **Forged/Bg Ratio** | **Top-1% Hit** | Time (`RT-V1+TDoc`) |
| --- | :---: | :---: | :---: | :---: | :---: | ---: |
| **`R3-TTA`** | `0.5544` / `0.5931` / `0.6723` | — | — | — | — | `64.5s` *(RT-V1 only)* |
| **`ADCD-Net` ZS** *(ICCV'25)* | **`0.6440`** / `0.6567` / **`0.6734`** | `0.7408` | `0.7570` | `1.695×` | **`36.7%`** | `587.5s` |
| **`R15` (`ADCD-FT`)** | `0.6383` / **`0.6569`** / `0.6723` | `0.7460` | `0.7441` | `1.597×` | **`36.7%`** | `606.4s` |
| **`R14b` (`UNetR34 10ch`)** | `0.5309` / `0.5361` / `0.6667` | **`0.7829`** | **`0.8551`** | **`2.198×`** | `13.3%` | **`155.4s`** (`3.8×` faster!) |

> **Complementary surprise:** Our locally trained **Apache-2.0/MIT `R14b` (`ForensicUNetR34 10ch`)** beat **ICCV 2025 `ADCD-Net`** on `TDoc-2.8M` surgical corporate-doc pixel ranking (**`0.8551` vs `0.7570` median pixel ROC-AUC, `2.20×` vs `1.70×` forged/bg contrast, `3.8×` faster!**), while `ADCD-Net` delivered stronger top-1% peak localization (`36.7%` vs `13.3%`) and `RealText-V1` classification (`0.6440` vs `0.5309`).

## 14. `R14c` Fine-Tune (`TDoc-2.8M` + `KORIE` + `RealText-V1`) & Complete `Bankstatemently` Coverage (`5/5`, `99/99`)

### 14A. `R14c` (`round14c_unet_r34_ft.pt`, Zero-Leakage Opt-In `ENABLE_R14B=true`)
Fine-tuned from `R14b` (`5` epochs × `1,200` balanced `384×384` crops/ep, `bs=4 × accum=2`, `enc 3e-5 / dec 1.2e-4`, `EdgeBCE(pw=4)+Dice+Lovász128+DocSoftAUC+ImgBCE`). All 7 evaluation sets remained **100% blind** (`TDoc-tr=910` disjoint from `val=30` & `te=60`; `RT-V1-tr=760` disjoint from `te=240`; `KORIE-tr=1,081` `sha1`-disjoint from `te=336`; `RT-V2 VAL 87 / TEST 46`, `practice/50`, `FIA test 218` excluded). Selected `ep4` strictly by internal `0.55·RT-VAL + 0.45·tdoc_val(30)` (`0.8318` vs `SWA 0.8196`).

| Benchmark (Strictly Blind) | `R14b` (Base) | `ADCD-Net` ZS *(ICCV'25)* | `R15` (`ADCD-FT`) | **`R14c` (FT UNetR34)** | Delta vs `R14b` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`TDoc-2.8M (60)` Mean Pix AUC** | `0.7829` | `0.7408` | `0.7460` | **`0.9019`** | **`+0.1190`** |
| **`TDoc-2.8M (60)` Median Pix AUC** | `0.8551` | `0.7570` | `0.7441` | **`0.9338`** | **`+0.0787`** |
| **`TDoc-2.8M (60)` Top-1% Peak Hit** | `13.3%` | `36.7%` | `36.7%` | **`71.7%`** | **`5.4×`** (`+58.4 pp`) |
| **`TDoc-2.8M (60)` Forged/Bg Contrast** | `2.198×` | `1.695×` | `1.597×` | **`3.965×`** | **`1.80×`** |
| **`RealText-V1 (240)` ROC / PR** | `0.5309` / `0.5361` | **`0.6440`** / `0.6567` | `0.6383` / **`0.6569`** | **`0.6349` / `0.6505`** | **`+0.1040` / `+0.1144`** |
| **`KORIE 336` All / Matched-Ctrl** | `0.4790` / — | — | **`0.7016` / `0.6961`** | `0.5568` / `0.5438` | **`+0.0778`** |
| **`RT-V2 TEST 46` ROC / F1** | `0.7486` (`SWA 0.7675`) / — | `0.6049` / `0.7037` | `0.5803` / — | `0.7429` (`ep5 0.7788`) / **`0.7857`** | Maintained |
| *Honest trade-offs (`practice/50` / `FIA 218` / `C−A`)* | `0.4667` / `0.5307` / `+0.0943` | **`0.6600` / `0.6105`** / — | `0.6567` / `0.6053` / — | `0.4517` / `0.5062` / `-0.0308` | Kept opt-in |

> **Deployment decision:** Exposed behind opt-in **`ENABLE_R14B=true`** (`R14_USE_R14C_FT=true`, `UNet` heatmap toggle in `DocumentViewer`, keyboard `U`). `ForensicDualNet v5-R3` remains the default `L2` neural engine (`RT-V2 0.9849`, zero clean-bank FP); `R14c` shines as a fast (`3.8×` faster than `ADCD-Net`) pixel-localization overlay on corporate documents (`0.9338` median pixel AUC, `71.7%` top-1% hit rate).

### 14B. Expanded International Extraction (`Bankstatemently` `5/5`, `99/99` Rows, `100.0%` Reconciliation)
Added partial-year dates (`1 Sep`, `1 mei`, `09/01`, guarding `24.05` EU interest dates against 2-digit year misparsing), multi-account/multi-currency tracking (`account_id` resetting running balance across `HKD`/`USD`), dominant-size footer separation (recovering `bsb-003` Row 14 `-19,40 €` under overlapping disclaimer text), single-column signed-amount derivation, and credit-card liability math (`prev + charges - payments = New Balance`):

| File | Layout / Country | Rows / GT | Recon % | Continuity | L3 Status | Zero-Regression Check |
| --- | --- | :---: | ---: | :---: | :---: | --- |
| `bsb-001-statement.pdf` | Multi-line `SG` / `SGD` | **12 / 12** | **100.0%** | `PASS` | `pass` | `01/01/2025 → 31/01/2025` |
| `bsb-002-statement.pdf` | Credit Card `US` / `USD` | **15 / 15** | **100.0%** | `PASS` | `pass` | `1,847.32 → 9,532.91` exact |
| `bsb-003-statement.pdf` | Single signed `NL` / `EUR` | **22 / 22** | **100.0%** | `PASS` | `pass` | `15,320.00 → 14,674.96` exact |
| `bsb-004-statement.pdf` | Bilingual `HK` (`HKD`+`USD`) | **25 / 25** | **100.0%** | `PASS` | `pass` | 2 sub-accounts isolated |
| `bsb-005-statement.pdf` | Space-grouped `CA` / `CAD` | **25 / 25** | **100.0%** | `PASS` | `pass` | `Jan 02, 2025 → Jan 26, 2025` |
| **Total `Bankstatemently`** | **5 countries / 5 formats** | **99 / 99** | **100.0%** | **5/5 `PASS`** | **5/5 `pass`** | `AgamiAI` **`10/10` (`1,620/1,620`)** preserved |

## 15. `AIForge-Doc-v2.0.2` (OpenAI GPT-Image-2) Audit & Fine-Tuning (`R17` & `R18`)

> **License Notice:** `AIForge-Doc-v2.0.2` (`Scam-AI/AIForge-Doc-v2`, `3,066` paired GPT-Image-2 triplets) is **`CC BY-NC-SA 4.0` (non-commercial research only)**. `round17_dualnet_r34_aiforge.pt` and `round18_unet_r34_aiforge.pt` are kept strictly **separate research checkpoints** — default production **Apache-2.0** `round3_model.pt` / `round14c_unet_r34_ft.pt` remain untouched.

### 15A. Zero-Leakage Audit & Shortcut Defenses
- **Splits (`splits_clean.json`):** `2,144` train / `249` val / **`607` clean test pairs** (`fast150` stratified = `64` `wildreceipt`, `48` `cord`, `22` `xfund`, `16` `sroie` = `300` full-page images).
- **Leakage caught & removed:** Dropped `6` `duplicate_of_training_page == true` test rows; caught and excluded **`75` `SROIE` training rows overlapping `Find-It-Again! test 218`**; verified **`0` `page_group` overlaps** across train/val/test.
- **Shortcuts neutralized:**
  1. **Pure-greyscale chroma shortcut** (`10` authentic vs `0` forged in `fast150`): both `R17`/`R18` trained with **`50%` greyscale-matched pairs** + **`35%` JPEG Q75–96 aug**, and evaluated on **`RGB`**, **`Grayscale`**, and **`JPEG Q85`**.
  2. **Spatial-prior shortcut catch on zero-shot `R14c`:** `R14c` appeared to achieve `0.8801` median pixel AUC on `AIForge-Doc-v2`, **but auditing `auth_med` (`0.5907`) vs `forg_med` (`0.5910`) revealed it was lighting up dense text/price boxes in *both* classes**, not detecting GPT-Image-2. Both `R17` and `R18` pair the **exact same `bbox_xyxy` field crop** for `forged (1)` vs `authentic (0)` to eliminate that shortcut.

### 15B. Zero-Shot vs Fine-Tuned Results (`fast150` = `300` Unseen Full-Page Images)
*Comparison note:* Scam.AI's published `TruFor`/`DocTamper`/VLM/Human scores are **zero-shot** on the full `3,066`-pair release; `R17`/`R18` are **in-domain fine-tuned** on `AIForge-Doc-v2` `TrainingSet` (`page_group`-disjoint).

| Model | View / Scope | **`RGB` ROC-AUC** | **`Gray` ROC-AUC** | **`Q85` ROC-AUC** | `auth_med` / `forg_med` | Pixel Loc (`mean` / `med` / `top1%` / `contrast`) |
| --- | --- | ---: | ---: | ---: | :---: | :---: |
| *Human 2AFC (`N=120`, Scam.AI)* | *Zero-shot* | `0.501` | — | — | — | — |
| *GPT-Image-2 self-judge (Scam.AI)* | *Zero-shot* | `0.532` | — | — | — | — |
| *`DocTamper` (Scam.AI)* | *Zero-shot* | `0.585` | — | — | — | — |
| *`TruFor` (Scam.AI)* | *Zero-shot* | `0.599` | — | — | — | — |
| **`ELA Q90`** | Zero-shot full-page | `0.6163` | `0.6007` | `0.6639` | — | — |
| **`ForensicDualNet v5-R3`** | Zero-shot full-page | `0.5076` | `0.5050` | `0.5057` | — | — |
| **`R14b` (`UNetR34 10ch`)** | Zero-shot full-page | `0.4993` | `0.4996` | `0.5018` | — | `0.6469` / `0.6887` / `35.3%` / `1.42×` |
| **`R14c` (`UNetR34 10ch`)** | Zero-shot full-page | `0.4962` | `0.4956` | `0.4990` | `0.5907` / `0.5910` | `0.8515` / `0.8801` / `62.7%` / `2.49×` *(text prior)* |
| **`R17` (`DualNet 64px FT`)** | Full-page (`lse_logit`) | `0.5370` | `0.5148` | `0.5300` | — | — |
| **`R17` (`DualNet 64px FT`)** | **Exact field bbox crop** | **`0.6365`** | **`0.6358`** | **`0.6789`** | — | `CORD Gray 0.8025` · **`XFUND Q85 0.8595`** |
| **`R18` (`UNetR34 10ch FT`)** | **Full-page (`ep4`, `val=0.7279`)** | **`0.8716`** *(PR `0.8822`, F1 `0.7914`)* | **`0.8672`** *(PR `0.8783`, F1 `0.7821`)* | **`0.7746`** *(PR `0.7583`, F1 `0.7539`)* | **`0.4676` / `0.7241`** (`gray: 0.4672/0.7055`) | **`0.9703` / `0.9921` / `93.3%` / `7.82×`** (`q85: 0.9776 / 91.3%`) |

### 15C. Honest Per-Source Complementarity (`R17` Field Crop vs `R18` Full-Page) & Retention
| Source (`fast150`) | `ELA` (`RGB`/`Q85`) | **`R17` Field Crop** (`RGB`/`Gray`/`Q85`) | **`R18` Full-Page** (`RGB`/`Gray`/`Q85`) |
| --- | :---: | :---: | :---: |
| **`wildreceipt`** *(orig JPEG)* | `0.6919` / `0.8796` | `0.5566` / `0.5396` / `0.6067` | **`0.9963` / `0.9971` / `0.9690`** |
| **`sroie`** *(orig JPEG, 0 FIA overlap)* | `0.6309` / `0.5918` | `0.6133` / `0.6133` / `0.6992` | **`0.8672` / `0.8672` / `0.6543`** |
| **`cord`** *(lossless PNG)* | `0.5901` / `0.5321` | **`0.7548` / `0.8025` / `0.7548`** | `0.6786` / `0.6619` / `0.5831` |
| **`xfund`** *(multilingual forms)* | `0.4990` / `0.5155` | **`0.8264` / `0.8285` / `0.8595`** | `0.5072` / `0.4979` / `0.4990` |

- **Cross-domain retention (`R18`):** **`TDoc-2.8M (60)`** mean pix AUC rose **`0.9019 → 0.9108`** (`contrast 3.965× → 4.364×`), `practice/50` rose **`0.4517 → 0.5267`**, `Preset C − A` turned positive (`-0.0308 → +0.0142`), while `RT-V2 TEST 46` fell (`0.7429 → 0.5766`; `R17` fell `0.9849 → 0.5803`).
- **Key architectural takeaway:** `R18` dominates JPEG-origin receipt paste-back detection (`WildReceipt 0.996`, `SROIE 0.867`, `TDoc 0.911`), while **`R17` targeted field-bbox scoring** dominates clean PNG receipts (`CORD Gray 0.803`) and multilingual forms (`XFUND Q85 0.860`) — matching StatementGuard's real-world strength of having extracted numeric cell bboxes from `pdfplumber`/`RapidOCR`.

## 16. Five-Cycle Progressive Loss & Optimization Suite (`R19` → `R23`, `AIForge-Doc-v2.0.2`)

All 5 requested mathematical upgrades (**Changed-Pixel Soft Mask**, **Group-DRO + Within-Domain SoftAUC**, **JPEG/Blur SymKL Consistency**, **Smooth LSE One-Sided `pAUC`**, and **`L2-SP` + `R14c` `KL` Distillation**) were implemented in [exp_r19_r23_loss_suite.py](file:///c:/Users/srija/Downloads/forensic/backend/scripts/exp_r19_r23_loss_suite.py) using a fast `384×384` `mmap` cache (`1,081` paired train docs, `140` `RT-V2` KD crops, stratified `val64` + `rt_val 20+/20-`, zero test peeking). Each cycle adapted strictly from the previous cycle's measured `val` diagnosis (`CC BY-NC-SA 4.0` research-only; default Apache-2.0 models untouched).

### 16A. Cycle-by-Cycle Blind Test Results (`fast150` = `300` Unseen Full-Page Images)

| Cycle / Model | Key Mathematical Change | `val` sel | **`RGB` AUC / PR / F1** | **`RGB` `best_fpr` / `FPR@90`** | **`GRAY` AUC** | **`Q85` AUC / PR** | **`RT-V2 46`** | `wild` / `sroie` / `cord` / `xfund` (`RGB`) |
| --- | --- | ---: | :---: | :---: | ---: | :---: | ---: | :---: |
| *`R18` (Base)* | *Plain rect mask, no DRO/cons/pAUC/KD* | — | `0.8716` / `0.8822` / `0.7914` | `50.7%` / — | `0.8672` | `0.7746` / `0.7583` | `0.5766` | `0.996` / `0.867` / `0.679` / `0.507` |
| **`R19` (C1)** | All 5 formulas (`L2-SP=2e-4`, `α=0.25`, `4 ep`) — *underfit* | `0.5178` | `0.7126` / `0.7105` / `0.7027` | `44.0%` / `72.7%` | `0.7096` | `0.6185` / `0.5935` | `0.6030` | `0.815` / `0.801` / `0.612` / `0.498` |
| **`R20` (C2)** | Balanced src + `DRO(0.22)` + `Sobel-Soft(pw=5,α=0.45)` + `10×` looser `L2-SP` + `Q65–92+Blur` | **`0.7380`** | `0.8152` / `0.8181` / `0.7611` | `40.0%` / `47.3%` | `0.8147` | `0.6917` / `0.6647` | `0.5822` | `0.944` / `0.863` / `0.668` / `0.500` |
| **`R21` (C3)** | Bounded `DRO([0.15..0.38])` + **`d0` Cosine Contrastive** + no-blur `JPEG` + stronger `KD` | `0.7321` | `0.8012` / `0.8261` / `0.7374` | `50.7%` / `56.7%` | `0.7940` | `0.6604` / `0.6584` | **`0.6465`** | `0.900` / **`0.941`** / **`0.703`** / `0.493` |
| **`R22` (C4)** | Bounded `DRO` + **BN-safe `ASAM(0.015)`** + `Poly1` + `R-Drop HFlip+Q+Blur` + `pAUC(0.75)` + `SWA` | `0.6948` | `0.7698` / `0.7896` / `0.7387` | `40.0%` / `59.3%` | `0.7656` | `0.6317` / `0.6268` | `0.6333` | `0.872` / `0.848` / `0.649` / `0.495` |
| **`R23a` (C5)** | `VAL`-fit Ridge + **Beta Cal** (`R19–R22` only) | `0.7648` *(CV)* | `0.8222` / `0.8191` / `0.7638` | `41.3%` / `48.0%` | `0.8136` | `0.6935` / `0.6656` | `0.6276` | *(Brier `0.1761`)* |
| **`R23b` (C5)** | **`VAL`-fit Ridge + Beta Cal (`R18 + R19–R22`)** | **`0.7916`** *(CV)* | **`0.8770`** / **`0.8897`** / **`0.8024`** | **`31.3%`** / **`37.3%`** | **`0.8708`** | `0.7658` / **`0.7667`** | `0.6087` | *(Brier **`0.1443`**!)* |

### 16B. Cross-Domain Records & Key Findings From Cycles 1–5
- **Best overall `AIForge-Doc-v2` model (`R23b`):** New records on **`RGB` ROC-AUC (`0.8770`), PR-AUC (`0.8897`), F1 (`0.8024`), `GRAY` ROC-AUC (`0.8708`), `Q85` PR-AUC (`0.7667`)**, and **slashed `best_fpr` by `-19.4 pp` (`50.7% → 31.3%`, `GRAY` `45.3% → 30.0%`)** with calibrated **`Brier = 0.1443`** (`Beta` calibration beat `Temp` and `Platt` on pooled `val`). Weights: `R18=+1.1645, R19=-0.8792, R20=+0.5714, R21=+0.4770, R22=+0.1818` (`C=1.0`, zero test peeking).
- **Best `TDoc-2.8M (60)` pixel-localization model ever (`R20`):** **`0.9197` mean / `0.9343` median pixel ROC-AUC** (`4.045×` contrast; up from `R18` `0.9108`, `R14c` `0.9019`, `R14b` `0.7829`, `ADCD-Net` `0.7408`). Best `UNet` **`practice/50`:** **`0.5483`** (`+0.0966` vs `R14c` `0.4517`).
- **Best per-domain & retention single model (`R21`):** `d0` In-Crop Cosine Contrastive + Bounded `DRO` + stronger `KD` set new records on **`SROIE` (`0.9414`, `+0.074`)**, **`UNet` `CORD` (`0.7025`, `+0.024`)**, and **`RT-V2 TEST 46` retention (`0.6465`, `F1=0.7636`, `+0.070` vs `R18`)**.
- **Clear A/B discovery on `Blur` aug:** `R20` (`jpeg_blur`) beat `R21` (`jpeg` no-blur) by **`+0.0529` on `val Q85` (`0.6940` vs `0.6411`)** and **`+0.0313` on test `Q85`**.
- **Honest negative/ceiling findings:** `R19` was underfit due to overly stiff `L2-SP=2e-4` and too few samples, yet acted as a helpful bias-correction term inside `R23b`; `R22` (`ASAM` double-backward) converged slower per update at 5 epochs (`loss=1.267`); and **`XFUND` full-page `UNet`** remained ~`0.49–0.51` across all 5 cycles, proving multilingual forms require **`R17` targeted field-bbox scoring (`0.8264` RGB / `0.8595` Q85)**.
