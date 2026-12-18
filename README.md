# Vein & Anemia AI (`vein-anemia-ai`)

![Status](https://img.shields.io/badge/status-in_development-yellow)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB)
![Track](https://img.shields.io/badge/interdisciplinary-DSP_%2B_AI-0A66C2)
![Scope](https://img.shields.io/badge/scope-research_%26_educational-lightgrey)

**A software-only, interdisciplinary engineering project combining Digital Signal Processing (DSP) and Deep Learning for noise-robust hand vein segmentation and preliminary anemia screening.**

Developed jointly by a **Telecommunications Electrical Engineer** (signal/image physics, noise modeling, enhancement, quality control) and a **Computer / AI Engineer** (deep learning segmentation, classification, explainability, interactive UI).

> **Medical Disclaimer:** This repository is strictly for **research, educational, and preliminary screening purposes**. It is **not** a medical device and **cannot** diagnose anemia, iron deficiency, or any other medical condition, nor replace clinical blood tests. In addition, single-channel near-infrared (NIR) hand vein images alone are generally insufficient to infer hemoglobin concentration; the anemia screening module therefore relies on a separate complementary modality (PPG signals or conjunctiva/nail-bed images).

---

## Project Overview

Rather than relying on custom optical hardware from day one, this project focuses on the core algorithmic challenge of making medical image/signal analysis **resilient under realistic degradations** (sensor noise, uneven illumination, low contrast, and motion blur).

The platform is designed around two coupled modules evaluated through a controlled ablation study:

1. **Noise-Robust Hand Vein Segmentation (NIR Images)**
   - Simulates real-world acquisition degradations on clean NIR hand/palm/finger vein images.
   - Applies classical DSP enhancement and vessel-highlighting pipelines (denoising, local contrast enhancement, and tubular structure filters).
   - Trains lightweight segmentation networks (e.g., U-Net variants) to compare **raw inputs** vs. **DSP-enhanced multi-channel inputs** under clean and noisy conditions.

2. **Preliminary Anemia Screening (Complementary Modality)**
   - Designed as an auxiliary screening module using one of two candidate data tracks *(final selection in progress)*:
     - **Track A — PPG Signals:** Band-pass filtering, motion-artifact suppression, Signal Quality Index (SQI), and time/frequency-domain features (`FFT`/`PSD`) paired with tabular or 1D deep learning models.
     - **Track B — Conjunctiva / Nail-Bed Images:** Color normalization / white-balance correction in illumination-tolerant color spaces (`Lab`/`HSV`) paired with transfer learning and visual explanations (`Grad-CAM`).

3. **Input Quality Gate & Interactive Demo (Planned)**
   - Pre-inference checks (estimated SNR, blur via Laplacian variance, exposure/illumination bounds) to warn users when an input is too degraded for reliable processing.
   - An interactive dashboard (planned with Streamlit) demonstrating live noise injection vs. DSP+AI recovery.

---

## System Architecture & Interface Contract

```text
Input Image (NIR Vein)
        │
        ▼
┌───────────────────────────────────────────┐
│  DSP Layer  (src/dsp/ — Telecom Eng.)     │
│  • Degradation Simulation (testing only)  │
│  • Quality Gate (SNR, Blur, Brightness)   │
│  • Denoising + CLAHE + Frangi / Gabor     │
└───────────────────┬───────────────────────┘
                    │  Contract: 256×256 grayscale NumPy array
                    │  Output:   enhanced image / 3-ch tensor + quality score
                    ▼
┌───────────────────────────────────────────┐
│  AI Layer   (src/ai/ — Computer/AI Eng.)  │
│  • Baseline (Adaptive Thresholding)       │
│  • Deep Segmentation (U-Net / Lightweight)│
│  • Anemia Screening + Explainability      │
└───────────────────┬───────────────────────┘
                    ▼
      Vessel Mask, Quality Warnings & Metrics
```

To let both engineers work in parallel without blocking each other, modules communicate through a fixed contract:
- **Standard input:** grayscale `256 × 256` `numpy.ndarray`.
- **Standard output:** processed array of matching spatial size (single-channel or 3-channel tensor: raw normalized, CLAHE, Frangi) alongside a quality summary dictionary.

---

## Team Division of Responsibilities

| Area | Telecommunications Engineer (`src/dsp/`) | Computer / AI Engineer (`src/ai/`, `app/`) |
|---|---|---|
| **Data & Modeling** | NIR dataset validation, physics-inspired noise & illumination degradation simulator | Anemia dataset curation, subject-level `Train/Val/Test` splits, data augmentation |
| **Core Algorithms** | Denoising (`Median`, `Bilateral`, `Wavelet`), `CLAHE`, `Frangi`/`Gabor` filters, SNR/PSNR/SSIM analysis | OpenCV baseline, `U-Net` / lightweight segmentation models, ablation training |
| **Anemia Module** | `PPG` band-pass filtering & spectral features **or** color normalization (`Lab`/`HSV`) | Classification/regression model, `Grad-CAM` or spectral interpretability |
| **Quality & Demo** | Input quality gate thresholds, DSP latency benchmarking (CPU ms), stress testing | End-to-end metrics (`Dice`, `IoU`, `F1`, `AUC-ROC`), interactive demo dashboard |

---

## Repository Structure

```text
vein-anemia-ai/
├── app/                  # Interactive demo UI (planned: Streamlit)
├── data/
│   ├── anemia/           # Local anemia dataset (gitignored)
│   ├── raw_vein/         # Local NIR hand vein dataset (gitignored)
│   └── sample_vein/      # Optional small, license-safe sample images
├── notebooks/            # Exploratory analysis and experiments
├── results/              # Generated previews, plots, and tables (gitignored)
├── src/
│   ├── ai/               # Deep learning, metrics, and explainability modules
│   └── dsp/              # Signal/image processing, noise simulation, quality gate
├── .gitignore
├── README.md
└── requirements.txt      # Current DSP environment dependencies
```

---

## Planned Ablation Study

Results will be populated once training and evaluation pipelines are complete (no synthetic or placeholder metrics are reported):

| Test Scenario | Classical Only (OpenCV) | AI Only (Raw Input) | Hybrid DSP + AI (Proposed) |
|---|---|---|---|
| Clean NIR Images | `TBD` (`Dice` / `IoU`) | `TBD` (`Dice` / `IoU`) | `TBD` (`Dice` / `IoU`) |
| Gaussian Noise / Low Light | `TBD` | `TBD` | `TBD` |
| Motion Blur / Uneven Light | `TBD` | `TBD` | `TBD` |
| CPU Inference Time (ms/img) | `TBD` | `TBD` | `TBD` |

For the anemia screening track, evaluation will prioritize **Sensitivity**, **Specificity**, **F1-Score**, and **AUC-ROC** alongside visual/signal explainability rather than raw accuracy alone.

---

## Getting Started

### Prerequisites
- Python `3.11+` (currently initialized on Windows with Python 3.13, 64-bit)
- Git

### Installation

```bash
git clone [https://github.com/MohammadrezaAfraz/vein-anemia-ai.git](https://github.com/MohammadrezaAfraz/vein-anemia-ai.git)
cd vein-anemia-ai
```

Create and activate a virtual environment:

- **Windows (PowerShell):**
  ```powershell
  python -m venv .venv
  .venv\Scripts\activate
  python -m pip install --upgrade pip
  python -m pip install -r requirements.txt
  ```

- **macOS / Linux:**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  python -m pip install --upgrade pip
  python -m pip install -r requirements.txt
  ```

Verify the DSP dependencies:

```bash
python -c "import cv2, skimage, scipy, matplotlib, numpy; print('OK')"
```

> **Note:** `requirements.txt` currently covers the Phase 1 DSP environment (`numpy`, `opencv-python`, `scikit-image`, `scipy`, `matplotlib`). Deep learning and UI packages will be added as those phases begin.

---

## Roadmap

- [x] Project scaffolding, virtual environment, and core DSP dependencies
- [ ] Publish public repository & finalize collaboration workflow
- [ ] Finalize anemia modality (`PPG` vs. conjunctiva/nail-bed images) & prepare datasets
- [ ] Implement dataset checker (`src/dsp/check_dataset.py`) & degradation simulator (`src/dsp/noise_sim.py`)
- [ ] Implement enhancement engine (`src/dsp/enhance.py`) with SNR/PSNR/SSIM benchmarks
- [ ] Build OpenCV baseline & train `U-Net` models (Raw vs. DSP+AI ablation study)
- [ ] Implement input quality gate (`src/dsp/quality_gate.py`) & anemia DSP/AI modules
- [ ] Build interactive demo (`app/`), run stress/latency tests, and document final results

---

## Datasets & Privacy Notice

**No biometric or medical datasets are stored in this repository.** Because raw datasets often carry redistribution limits, `data/raw_vein/` and `data/anemia/` are excluded via `.gitignore`.

Candidate public sources under evaluation (check each dataset's individual license before use):
- **NIR Hand / Palm / Finger Vein:** `CASIA`, `PolyU`, `SDUMLA-HMT`, `VERA`, or public NIR datasets on Kaggle.
- **Preliminary Anemia Screening:** `MIMIC` / `BIDMC` (for PPG signals) or `CP-AnemiC` / similar public conjunctiva & nail-bed datasets (for image-based screening).

---

## Collaboration Workflow

1. Pull the latest changes before starting work: `git pull`
2. Respect module boundaries: DSP changes go in `src/dsp/`; AI/UI changes go in `src/ai/` and `app/`.
3. Never commit raw datasets, virtual environments, temporary outputs, or credentials.
4. Keep commits small and descriptive (e.g., `feat(dsp): add Gaussian and motion blur simulators`).

---

## License

No license has been selected yet. Once the core team agrees on reuse terms, an explicit `LICENSE` file will be added to this repository. Until then, please contact the repository maintainer ([@MohammadrezaAfraz](https://github.com/MohammadrezaAfraz)) before redistributing code from this project.