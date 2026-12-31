<div align="center">

<h1>StatementGuard</h1>

<p><strong>Open-Source 4-Layer Financial Document Firewall & Underwriting Workbench</strong></p>

<p>
  <a href="https://statementguard.pages.dev/"><img src="https://img.shields.io/badge/Live_Demo-statementguard.pages.dev-10b981?style=for-the-badge&logo=cloudflarepages&logoColor=white" alt="Live Demo" /></a>
  <a href="https://srijanwork98--statement-guard-api-fastapi-app.us-east.modal.run/health"><img src="https://img.shields.io/badge/API-Modal_Tesla_T4-38bdf8?style=for-the-badge&logo=fastapi&logoColor=white" alt="Modal GPU API" /></a>
  <img src="https://img.shields.io/badge/License-Apache--2.0_%7C_Zero_AGPL-0ea5e9?style=for-the-badge" alt="Apache 2.0 Zero AGPL" />
  <img src="https://img.shields.io/badge/Math-Exact_Decimal_%2B_BigInt-22c55e?style=for-the-badge" alt="Exact Math" />
</p>

<p>
  <img src="https://img.shields.io/badge/Next.js_15-TypeScript-0f172a?style=flat-square&logo=nextdotjs" />
  <img src="https://img.shields.io/badge/FastAPI-LangGraph-0f172a?style=flat-square&logo=fastapi" />
  <img src="https://img.shields.io/badge/PyTorch-ForensicDualNet_v5--R3-0f172a?style=flat-square&logo=pytorch" />
  <img src="https://img.shields.io/badge/Benchmarks-23_Training_Rounds-0f172a?style=flat-square" />
</p>

<p>
  Ingests digital bank PDFs or photographed JPG/PNG scans, extracts transactions with normalized <code>[0..1]</code> bounding boxes, runs <strong>4 independent fraud &amp; integrity layers</strong>, computes clickable exact-math cash-flow spreads, and triggers a stateful <strong>LangGraph</strong> borrower-chase workflow when pages are missing.
</p>

<p>
  <a href="https://statementguard.pages.dev/"><strong>Try Live Demo</strong></a> ·
  <a href="docs/media/StatementGuard_60s_Promo.mp4"><strong>Watch 59s Promo (1080p)</strong></a> ·
  <a href="BENCHMARK_RESULTS.md"><strong>Full Benchmark Audit</strong></a> ·
  <a href="#quickstart"><strong>Quickstart</strong></a>
</p>

</div>

---

## Live Production Workbench

![StatementGuard live on Cloudflare Pages connected to Modal Tesla T4 GPU — flagging Preset B Vector Edit with exact L1 font/baseline/EOF and L3 balance-break overlays](docs/media/workbench_live.png)

> **Live deployment:** Static Next.js frontend on **Cloudflare Pages** (`$0/mo`, global CDN) calling a scale-to-zero **Modal Tesla T4 GPU** backend (`min_containers=0`, sleeps automatically to `$0/hr` after idle). No hardcoded demo verdicts — every preset executes the real Python extraction, forensics, neural CNN, `Decimal` ledger math, and LangGraph pipeline.

---

## 59-Second Product Film

<p align="center">
  <a href="docs/media/StatementGuard_60s_Promo.mp4">
    <img src="docs/media/demo_preview.gif" alt="StatementGuard 59-second startup promo preview" width="840" />
  </a>
</p>

<p align="center">
  <strong>Click the preview above</strong> to open the full <code>1920×1080 @ 30fps</code> narrated promo video
  (<a href="docs/media/StatementGuard_60s_Promo.mp4"><code>StatementGuard_60s_Promo.mp4</code></a>, <code>7.8 MB</code>)
  with sidecar subtitles (<a href="docs/media/StatementGuard_60s_Promo.srt"><code>.srt</code></a>).
</p>

---

## Why 4 Independent Layers?

Single-check document pipelines fail against real-world attacks:

| Attack Type | Why One Check Misses It | How StatementGuard Catches It |
| :--- | :--- | :--- |
| **Vector PDF Edit** *(Preset B)* | Visual eye checks miss crisp `+$100k` font edits | **L1** flags `2 %%EOF` incremental save, consumer editor `/Producer`, font outlier & `0.61pt` Y-drift; **L3** pinpoints exact `Δ $100,000.00` balance break |
| **Math-Consistent Photo Splice** *(Preset C)* | Forger edits **both** deposit & ending balance so arithmetic passes | **L1** returns `N/A` (raster JPEG), **L3** passes `15/15`, **L2** catches the recompressed splice (`Z=7.5σ` + `ForensicDualNet v5-R3` heatmap) |
| **Missing Statement Page** *(Preset D)* | Single-page OCR misses hidden multi-day outflows | **L3** flags `Oct 10 → Oct 21` gap & `+$19,359.91` jump; **LangGraph** drafts multilingual WhatsApp stip (`EN` / `Taglish` / `ES`) and merges Page 2 live |

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/media/preset_c_cnn.png" alt="Preset C Photo Splice with L2 CNN Heatmap" /><br />
      <sub><strong>Preset C — Math-Consistent Photo Splice:</strong> L1 <code>N/A</code>, L3 <code>PASS (15/15)</code>, L2 flags <code>98/100</code> with CNN + ELA <code>Z=7.5σ</code> localization.</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/media/preset_d_taglish.png" alt="Preset D Incomplete Packet with Taglish WhatsApp Chase" /><br />
      <sub><strong>Preset D — Stateful Stip Chase:</strong> Detects <code>Oct 10 → Oct 21</code> gap and drafts a tailored WhatsApp chase in English, Taglish, or Spanish.</sub>
    </td>
  </tr>
</table>

---

## Architecture

```mermaid
flowchart LR
    In["PDF / JPG / PNG Upload\n(or Presets A-D)"] --> Ren["pypdfium2 Renderer\n150 DPI Unified [0..1] Coords"]
    Ren --> Ext["Digital: pdfplumber\nScan: RapidOCR ONNX + Deskew"]
    Ext --> L1["L1 · PDF Structure\npikepdf %%EOF · Producer · Font Drift"]
    Ext --> L2["L2 · Visual Forensics\nELA · SRM · Ghost · DualNet v5-R3\n(+ opt-in R14c UNet / ADCD-Net)"]
    Ext --> L3["L3 · Ledger Math\nExact Decimal · Continuity · Gaps"]
    Ext --> L4["L4 · Domain Rules\nSunday Rails · Round Spikes · MCA"]
    L1 & L2 & L3 & L4 --> Fuse["Forensic Fusion Verdict\nRisk Score 0-100"]
    Ext --> Spread["Exact Decimal Spreads\nDSCR · ADB · NSF · Citations"]
    Fuse --> Chase["LangGraph Stip Agent\nAWAITING_STIP -> COMPLETE / ESCALATED"]
    Spread & Fuse & Chase --> UI["Next.js 15 Evidence Workbench\nCanvas Overlays · BigInt Cents Ledger"]
```

---

## Benchmarks & 23-Round Training Progression

All metrics were measured on **strict zero-leakage splits** (`0` ID, filename, and MD5 byte-hash overlaps) on a single **NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, `bf16`)**. Full audit tables live in **[`BENCHMARK_RESULTS.md`](BENCHMARK_RESULTS.md)**.

### 1. Real-World Visual Forensics (`RealText-V2`, Frozen `n=46` Test Docs)

Replacing saturating `BCE` with **`Focal + WMW Pairwise Soft-AUC`** in raw logit space (`R0 → R1`), scaling to `2,469` balanced zero-leakage docs with **`ResNet34` 64px 8ch** (`R3`), and adding `stride=56 HFlip TTA` (`R3-TTA`) cut error rate (`1 − ROC-AUC`) by **5.3×** vs `R0` (**`10.02% → 1.89%`**, `1.51%` with TTA) and reached **`0.9868`** combined with opt-in `ADCD-Net` (`R16-2m`) — **26× smaller** than the `304M` `SEED` ViT-L/16 reference (`0.8223`).

![RealText-V2 Zero-Leakage Training Progression](docs/charts/rtv2_rounds_progression.png)

### 2. AI-Inpainting Research Track (`AIForge-Doc-v2`, GPT-Image-2, `CC BY-NC-SA 4.0*`)

Five progressive mathematical loss upgrades (`R19 → R23b`: **Soft-Diff Sobel Mask**, **Group-DRO + Within-Domain SoftAUC**, **JPEG/Blur SymKL Consistency**, **Smooth LSE `pAUC`**, and **`L2-SP` + `R14c` KL Distillation**) raised `fast150` full-page `RGB` ROC-AUC to **`0.8770`** (`PR 0.8897`, `F1 0.8024`) while slashing `best_fpr` by **`−19.4 pp` (`50.7% → 31.3%`)** and achieving calibrated **`Brier = 0.1443`**.

![AIForge-Doc-v2 5-Cycle Progressive Loss Suite](docs/charts/aiforge_loss_upgrades.png)

> **\*Strict License Isolation:** `AIForge-Doc-v2` checkpoints (`R17–R23b`, `CC BY-NC-SA 4.0`) and all evaluation datasets (`RealText-V1/V2`, `KORIE`, `FIA`, `Doc-Protocol-Data`) are **non-commercial research artifacts** excluded from git and from the default **Apache-2.0 / MIT** production runtime (`round3_model.pt`).

### 3. Cross-Domain Scorecard (6 Real-World Corpora)

![StatementGuard Cross-Domain Benchmark Scorecard](docs/charts/cross_domain_scorecard.png)

| Corpus / Task | Best Model | Score | Key Verification Note |
| :--- | :--- | :---: | :--- |
| **`Bankstatemently` (5 countries, 5 layouts)** | `pdfplumber` + `Decimal` L3 | **100.0% Recon** (`99/99`) | `SG`, `US` credit card, `NL` signed, `HK` multi-currency, `CA` |
| **`AgamiAI` Indian Bank Statements (10 PDFs)** | `pdfplumber` + `Decimal` L3 | **100.0% Recon** (`1,620/1,620`) | Strips rotated diagonal watermarks geometrically |
| **`RealText-V2` (46 frozen unseen docs)** | `R3-TTA` *(default live)* / `R16-2m` | **`0.9849` / `0.9868` AUC** | Beats `304M` `SEED` (`0.8223`) & `RiSE-9` (`0.6437`) |
| **`TDoc-2.8M` (60 micro-edit corporate docs)** | `R14c` *(opt-in)* / `R20` | **`0.9019` / `0.9197` mean** | `71.7%` top-1% peak hit · `3.8×` faster than `ADCD-Net` |
| **`KORIE` (336 Korean thermal receipts)** | `R15` `ADCD-Net` FT *(opt-in)* | **`0.7016` AUC** | Compression-matched JPEG control: `0.6961` |
| **`PS13 practice/50` & `FIA` (`ICDAR'23`, `n=218`)** | `ADCD-Net` ZS *(MIT ICCV'25)* | **`0.6600` / `0.6105` AUC** | Outperforms isolated `64×64` patch CNNs on crumpled receipts |
| **`AIForge-Doc-v2*` (GPT-Image-2, `fast150`)** | `R23b` *(NC research only\*)* | **`0.8770` RGB AUC** | `PR 0.8897` · `FPR 31.3%` · `Brier 0.1443` |

> **Honest research note:** Pure-RGB `304M` Vision Transformers (`SEED` & `RiSE-9`) triggered **`100.0%` false positives** (`10/10`) on authentic digital bank PDFs — proving physics-residual (`SRM`/`ELA`/`DCT`) models remain essential for bank statements. StatementGuard does **not** claim parity with proprietary commercial vendors trained on closed real-world fraud corpora.

---

## Built-In Synthetic Test Presets (Zero PII)

| Preset | File | Expected Verdict | Layers Triggered |
| :---: | :--- | :--- | :--- |
| **A** | `preset_a_clean.pdf` | `PASS` (`0/100`) | All 4 layers `pass` · `45/45` (`100.0%`) · Continuity `PASS` |
| **B** | `preset_b_vector_edit.pdf` | `FLAGGED: TAMPERING` (`88/100`) | **L1** (`2 %%EOF`, `Smallpdf/Canva`, `courier`, `0.61pt` drift) + **L3** (`Δ $100k`) |
| **C** | `preset_c_photo_splice.jpg` | `FLAGGED: VISUAL SPLICE` (`98/100`) | **L1** `na` · **L3** `pass (15/15)` · **L2** `flag` (`Z=7.5σ` + CNN heatmap) |
| **D** | `preset_d_missing_page.pdf` + `page2.pdf` | `INCOMPLETE` → `PASS` | **L3** gap (`Oct 10 → Oct 21`, `+$19,359.91`) → LangGraph WhatsApp chase → live Page 2 merge |

---

## Permissive Open-Source Stack (Zero AGPL)

| Layer | Libraries / Models | License | Notes |
| :--- | :--- | :---: | :--- |
| **PDF & Rendering** | `pikepdf`, `pdfplumber`, `pypdfium2`, `reportlab` | `MPL-2.0` / `MIT` / `Apache-2.0` / `BSD` | **`PyMuPDF` (`fitz`) explicitly excluded (AGPL-3.0)** |
| **Vision & OCR** | `opencv-python-headless`, `Pillow`, `NumPy`, `RapidOCR` | `Apache-2.0` / `HPND` / `BSD` | Inverse homography deskew + vertical-ink word spacing |
| **Forensic Models** | `ForensicDualNet v5-R3` *(default)*, `UNetR34 R14c`, `ADCD-Net` *(opt-in)* | `Apache-2.0` / `MIT` | Optional `ENABLE_ADCD`, `ENABLE_R14B`, `ENABLE_DOCSHIELD` flags |
| **API & Agents** | `FastAPI`, `Pydantic v2`, `Decimal`, `LangGraph`, `Pydantic AI` | `MIT` | Deterministic EN/Taglish/ES fallbacks when offline |
| **Frontend** | `Next.js 15`, `React`, `TypeScript`, `Tailwind CSS`, `lucide-react` | `MIT` / `ISC` | Exact `BigInt` integer-cent Ledger math · Canvas overlays |

---

## Repository Structure

```text
statementguard/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI REST + SSE /analyze, /upload-stip, /eval/run, /stack-audit
│   │   ├── config.py            # Env-driven flags (ENABLE_ADCD, ENABLE_R14B, ENABLE_DOCSHIELD, CORS)
│   │   ├── schemas.py           # Strict Pydantic v2 contracts (Decimal balances, [0..1] BBoxes)
│   │   └── pipeline/            # renderer, extractor, l1-l4, forensic_cnn, adcd/r14b adapters, chase_agent
│   ├── modal_app.py             # Serverless Tesla T4 GPU deployment (~86 MB permissive runtime)
│   ├── samples/                 # Zero-PII synthetic presets A-D + Page 2 + L4/clone fixtures
│   ├── scripts/                 # Preset generator, benchmark runners & R0-R23 training scripts
│   ├── tests/                   # Pytest suites (pipeline + production API hardening)
│   ├── pyproject.toml           # uv / Python 3.11+ dependencies
│   └── Dockerfile               # Lightweight CPU deployment image
├── frontend/                    # Next.js 15 App Router (static-export ready for Cloudflare Pages)
│   └── src/                     # TopBar, DocumentViewer, VerdictPanel, SpreadTable, LedgerTab, ChaseDrawer, EvalStackTab
├── docs/
│   ├── charts/                  # Generated 220-DPI matplotlib benchmark figures
│   └── media/                   # Live screenshots, animated preview GIF, 59s 1080p promo MP4 + SRT
├── BENCHMARK_RESULTS.md         # Full reproducible benchmark & 23-round audit tables
└── docker-compose.yml           # One-command local CPU stack
```

---

## Quickstart

### Option 1 — Local Development (Windows / macOS / Linux, Zero API Keys)

```bash
# Backend
cd backend
uv sync
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000

# Frontend (new terminal)
cd frontend
npm install
npm run dev
```

Open `http://localhost:3000`. All 4 presets work immediately offline on CPU (or CUDA GPU automatically if PyTorch CUDA is installed).

### Option 2 — Docker Compose (CPU)

```bash
docker compose up --build
```

### Option 3 — Serverless GPU Demo (Modal T4 + Cloudflare Pages)

```bash
# 1) Backend -> Modal Tesla T4 (scales to $0/hr when idle)
pip install modal
python -m modal setup
python -m modal deploy backend/modal_app.py

# 2) Frontend -> Cloudflare Pages ($0/mo static export)
cd frontend
NEXT_EXPORT=true NEXT_PUBLIC_API_BASE="https://<your-modal-url>.modal.run" npm run build
npx wrangler pages deploy out --project-name statementguard --branch main
```

> **Note on model weights:** Large `.pt` / `.pth` checkpoints are excluded from git (`backend/models/*.pt` is gitignored). Without weights, the backend runs cleanly using physics-based `ELA + SRM + JPEG-Ghost + Copy-Move` + `L1/L3/L4` forensics; drop your trained Apache-2.0 `round3_model.pt` into `backend/models/` (or run `backend/scripts/exp_rounds.py`) to enable the neural CNN overlay.

---

## Verification

```bash
cd backend
uv run pytest
```

---

## License

Code in this repository is released under the **Apache-2.0 License**. Third-party open-source dependencies retain their permissive licenses (`MIT`, `Apache-2.0`, `BSD`, `MPL-2.0`, `ISC`). **No AGPL dependencies (`PyMuPDF`/`fitz`) are used.** Non-commercial research datasets referenced in `BENCHMARK_RESULTS.md` are excluded from the repository and are not bundled in production deployments.
