<div align="center">

<img src="docs/assets/phycast_banner.png" alt="PhyCAST Interactive Microclimate Studio Banner" width="100%" />

# PhyCAST — Physics-Aware Cross-Species Transformers for Probabilistic Orchard Microclimate Risk Forecasting

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![WebGL](https://img.shields.io/badge/WebGL-GPU%203D%20Twin-990000?logo=webgl&logoColor=white)](https://developer.mozilla.org/en-US/docs/Web/API/WebGL_API)
[![Plotly.js](https://img.shields.io/badge/Plotly.js-Scientific%20Charts-3f4f75?logo=plotly&logoColor=white)](https://plotly.com/javascript/)
[![CI](https://img.shields.io/badge/GitHub%20Actions-CI%20Ready-2088ff?logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-34d399.svg)](LICENSE)

**Interactive browser-based simulation, GPU 3D Digital Twin, live PyTorch 3-stage training studio, and full study replication for the Domeikava heterogeneous orchard benchmark.**

[Methodology Tutorial](docs/METHODOLOGY_TUTORIAL.md) • [Interactive User Guide](docs/USER_GUIDE.md) • [System Architecture](docs/ARCHITECTURE.md) • [Quick Start](#-installation--quick-start) • [Citation](#-citation)

</div>

---

## Table of Contents

1. [Overview & Scientific Motivation](#-overview--scientific-motivation)
2. [How PhyCAST Works — Method Tutorial](#-how-phycast-works--method-tutorial)
3. [3D Orchard Digital Twin & Spatial Heterogeneity](#-3d-orchard-digital-twin--spatial-heterogeneity)
4. [Replicated Study Results & Verification](#-replicated-study-results--verification)
5. [Physics Interpretability & Vertical Microclimate](#-physics-interpretability--vertical-microclimate)
6. [Installation & Quick Start](#-installation--quick-start)
7. [Using the Interactive Web Application](#-using-the-interactive-web-application)
8. [REST API Reference](#-rest-api-reference)
9. [Repository Structure](#-repository-structure)
10. [Pushing This Repository to GitHub](#-pushing-this-repository-to-github)
11. [Citation & License](#-citation--license)

---

## Overview & Scientific Motivation

Small- and medium-sized fruit orchards face three concurrent microclimatic threats across a single temperate growing season:

* **Radiative Frost:** Late spring or autumn freezing nights can destroy an entire season's flower buds or fruitlets in a few hours, with lethal thresholds shifting dramatically by species and phenological stage (e.g., $-15.0^\circ\text{C}$ dormant vs. $-2.2^\circ\text{C}$ full-bloom apple, $-1.6^\circ\text{C}$ full-bloom apricot).
* **Apple Scab (*Venturia inaequalis*):** Prolonged canopy leaf wetness combined with conducive temperatures ($>9\text{ h}$ wetness at $T > 10^\circ\text{C}$, Mills table) triggers severe primary infection epidemics.
* **Diurnal Water Stress:** High afternoon Vapour Pressure Deficit (VPD) causes canopy wilting, leaf rolling, and fruit quality loss.

Dense networks of research-grade weather stations are economically prohibitive for smallholders, whereas public Numerical Weather Prediction (NWP) grids (e.g., HARMONIE-AROME at $2.5\text{ km}$) miss local cold-air pooling, shelterbelt wind attenuation, and tree-to-tree heterogeneity.

**PhyCAST** (*Physics-Aware Cross-Species Adaptive Spatiotemporal Transformer*) bridges this gap by combining a **single low-cost central Bosch BME690 LoRaWAN sensor** with coarse NWP forecasts and EU-DEM elevation data to produce **calibrated, tree-level probabilistic forecasts up to 96 hours ahead** across 15 trees and 5 fruit species (Apple, Pear, Cherry, Plum, and Apricot) in Domeikava, Lithuania ($54.968^\circ\text{N},\ 23.924^\circ\text{E}$; $18 \times 12\text{ m}$).

---

## How PhyCAST Works — Method Tutorial

<p align="center">
  <img src="docs/assets/phycast_architecture_pipeline.png" alt="PhyCAST End-to-End Architecture & Three-Stage Pipeline" width="100%" />
</p>

PhyCAST unifies four synergistic innovations trained in a **three-stage protocol** (see the complete mathematical derivations in [`docs/METHODOLOGY_TUTORIAL.md`](docs/METHODOLOGY_TUTORIAL.md)):

```mermaid
flowchart LR
    A[Central BME690 Stream<br/>T, RH, P, log10 R_gas] --> S1[Stage 1: MSSM Encoder<br/>25% Masking • TinyML 45K]
    B[HARMONIE-AROME 2.5km<br/>+ EU-DEM 25m] --> S2[Stage 2: 2D FNO Downscaler<br/>4 Spectral Layers + L_phys]
    S2 -->|Downscaled u, v| G[Wind-Directed Graph A_ij<br/>k=4 NN • WindAlign]
    C[Species + GDD Phenophase] --> S3[Stage 3: AdaLN Graph Transformer<br/>Causal MHA + Graph Attn]
    S1 --> S3
    S2 --> S3
    G --> S3
    S3 --> H1[Frost Head<br/>Bernoulli p_frost]
    S3 --> H2[Scab Head<br/>M-GMM Wetness 0-24h]
    S3 --> H3[Water Head<br/>Bernoulli p_water]
    S3 --> GRL[Gradient Reversal Layer<br/>Species Discriminator]
```

### 1. Stage 1 — Masked Sensor Signal Modeling (MSSM)
Commodity metal-oxide sensors (Bosch BME690) output a raw gas resistance channel ($R_{\text{gas}}$) often discarded or misattributed to plant VOCs. PhyCAST treats $\log_{10}(R_{\text{gas}})$ as an atmospheric boundary-layer signature coupled with $T$, $\text{RH}$, and $P$. During Stage 1, 25% of `(timestep, channel)` entries are randomly masked and reconstructed by a compact 45K-parameter Transformer encoder using masked MAE:

$$\mathcal{L}_{\text{MSSM}} = \frac{1}{|\mathcal{M}|}\sum_{(s,c)\in\mathcal{M}} \bigl|\hat{x}_c(s) - \tilde{x}_c(s)\bigr|$$

This simultaneously handles real-world LoRaWAN packet loss ($\approx 8.2\%$) and learns nonlinear atmospheric dynamics without risk labels.

### 2. Stage 2 — Physics-Informed 2D Fourier Neural Operator (FNO)
Coarse NWP grids ($64\times 64$ over $10\times 10\text{ km}$) are lifted and passed through spectral integral layers (`SpectralConv2d`), queried at arbitrary tree coordinates $\mathbf{p}_i$, and combined with a topographic residual $\text{MLP}_{\text{elev}}(\mathbf{p}_i, \text{DEM}(\mathbf{p}_i))$ to output $\mathbf{m}_i = [\widehat{T}_i, \widehat{\text{RH}}_i, \widehat{P}_i, \widehat{u}_i, \widehat{v}_i, \widehat{T}_{d,i}, \widehat{\text{VPD}}_i]^\top$. Physical plausibility is enforced via differentiable thermodynamic regularization:

$$\mathcal{L}_{\text{phys}} = \lambda_1\,\mathbb{E}\!\left[\max(0, \widehat{T}_{d,i} - \widehat{T}_i)^2\right] + \lambda_2\,\mathbb{E}\!\left[\max(0, \widehat{T}_{d,i} - T_d^{\text{NWP}} - \delta_d)^2\right] + \lambda_3\,\mathbb{E}\!\left[(\widehat{P}_i - P_i^{\text{hyd}})^2\right]$$

where $T_d$ and $\text{VPD}$ follow the Alduchov–Eskridge Magnus formulation ($a=17.625,\ b=243.04^\circ\text{C}$) and $P_i^{\text{hyd}} = \text{MSLP}^{\text{NWP}}(\mathbf{p}_i)\exp\!\left(-\frac{g z_i}{R_d \widehat{T}_i}\right)$.

### 3. Stage 3 — Species-Conditional Wind-Directed Graph Transformer with AdaLN
All $N=15$ trees receive the identical central sensor stream $\mathbf{x}_{\text{center}}$, but are differentiated via species embeddings, GDD-derived phenophase embeddings, FNO hyperlocal queries, and dynamic wind-directed graph edges ($k=4$ nearest neighbors) mimicking advection from upwind tree $j$ to downwind tree $i$:

$$\text{WindAlign}_{j\to i}(s) = \max\!\left(0, \frac{(\mathbf{p}_i - \mathbf{p}_j)\cdot \overline{\mathbf{w}}_{ij}(s)}{\|\mathbf{p}_i - \mathbf{p}_j\|\,\|\overline{\mathbf{w}}_{ij}(s)\| + \epsilon}\right), \qquad \mathbf{A}_{ij}(s) = \exp\!\left(-\frac{\|\mathbf{p}_i - \mathbf{p}_j\|^2}{2\sigma^2}\right)\text{WindAlign}_{j\to i}(s)$$

Inside each block, **Phenology-Adaptive Layer Normalisation** ($\text{AdaLN}(\mathbf{h}; \phi_i)$) modulates hidden activations based on each tree's developmental stage (Dormant → Full Bloom → Fruit Set), while $\log(\mathbf{A}_{ij}+\epsilon_A)$ biases graph attention weights.

### 4. Cross-Species Domain Adaptation (GRL) & Probabilistic Risk Heads
A **Gradient Reversal Layer** $R_\eta(\bar{\mathbf{h}}_i)$ with schedule $\eta(q) = \eta_{\max}\left(\frac{2}{1+e^{-10q}}-1\right)$ trains a species discriminator adversarially, forcing species-invariant microclimate representations so abundant Apple (6 trees) and Pear (3 trees) observations transfer cleanly to rare Apricot (2 trees) and Plum (2 trees). Three matched heads predict:
* **Frost Risk:** Bernoulli probability $\hat{p}_{\text{frost},i}$ (evaluated via BSS, AUC-ROC, ECE).
* **Apple Scab Risk:** $M$-component Gaussian Mixture Model over continuous Mills leaf-wetness duration $[0,24]\text{ h}$, supervised solely at the central tree co-located with the Decagon LWS-1 sensor and propagated spatially via FNO + graph message passing (evaluated via closed-form analytical CRPS / CRPSS).
* **Water Stress:** Bernoulli probability $\hat{p}_{\text{water},i}$ driven by species-specific VPD exceedance thresholds.

---

## 3D Orchard Digital Twin & Spatial Heterogeneity

<p align="center">
  <img src="docs/assets/orchard_3d_twin_preview.png" alt="Domeikava 3D Orchard Digital Twin & Wind-Directed Graph" width="100%" />
</p>

The interactive WebGL digital twin reconstructs the entire Domeikava orchard in GPU-accelerated 3D:
* **15 Procedural Recursive 3D Tree Skeletons** + **15,750 Volumetric Canopy Point-Cloud Particles** with real-time GLSL vertex-shader wind sway.
* **2° South-Easterly EU-DEM Terrain Mesh** & **Northern Mixed Deciduous Shelterbelt**, capturing katabatic cold-air pooling on low-lying eastern Plum trees (`T12`, `T13` — $+18\%$ higher frost probability on Nov 12, 2025 than western Apples) and exposed south-eastern Apricot (`T14`).
* **Animated Wind-Directed Graph Advection Pulses** showing real-time message flow $\mathbf{A}_{ij}$ along the FNO wind vector $(\hat{u}, \hat{v})$.

---

## Replicated Study Results & Verification

<p align="center">
  <img src="docs/assets/study_benchmarks_summary.png" alt="PhyCAST Replicated Experimental Results" width="100%" />
</p>

All metrics follow a temporally strict seasonal protocol — **Frost:** Test 15 Nov – 31 Dec 2025; **Apple Scab & Water Stress:** Test 1 May – 15 Jul 2025 — verified with two-sided **Diebold–Mariano (DM)** tests using **Newey–West HAC** variance estimators.

### Overall Probabilistic Forecast Performance (Table 2)

| Model | $\text{BSS}_{\text{frost}}$ ↑ | $\text{CRPSS}_{\text{scab}}$ ↑ | $\text{AUC-ROC}_{\text{frost}}$ ↑ | $\text{ECE}_{\text{frost}}$ ↓ | $\text{BSS}_{\text{water}}$ ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Persistence | 0.000 | 0.000 | 0.762 | 0.185 | 0.000 |
| NWP-direct | 0.112† | 0.087† | 0.801 | 0.162 | 0.068 |
| LSTM+MLP | 0.231† | 0.244† | 0.847 | 0.103 | 0.102 |
| **PhyCAST (ours)** | **0.342** | **0.381** | **0.891** | **0.062** | **0.318** |

*† Significantly worse than PhyCAST at $p < 0.05$ (Diebold–Mariano HAC). Scab GMM achieves 94.3% nominal 95% PI coverage with an average interval width of 2.1 h. Water stress AUC-ROC reaches 0.874 (vs. 0.731 for LSTM+MLP).*

### Component-Wise Ablation Study (Table 3)

| Variant | $\text{BSS}_{\text{frost}}$ | $\Delta\text{BSS}$ | $\text{CRPSS}_{\text{scab}}$ | $\Delta\text{CRPSS}$ | $\text{ECE}_{\text{frost}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **PhyCAST (full)** | **0.342** | — | **0.381** | — | **0.062** |
| — w/o $\mathcal{L}_{\text{phys}}$ (thermodynamics) | 0.301 | −0.041 | 0.336 | −0.045 | 0.089 |
| — w/o MSSM pretraining ($R_{\text{gas}}$) | 0.315 | −0.027 | 0.351 | −0.030 | 0.078 |
| — w/o Graph message passing ($\mathbf{A}_{ij}$) | 0.287 | −0.055 | 0.324 | −0.057 | 0.091 |
| — w/o AdaLN (phenology norm) | 0.276 | −0.066 | 0.301 | −0.080 | 0.112 |
| — w/o $\mathcal{L}_{\text{adv}}$ (GRL domain adapt) | 0.328 | −0.014 | 0.362 | −0.019 | 0.066 |

### Leave-One-Species-Out Cross-Species Transfer (Table 4 — $\text{BSS}_{\text{frost}}$)

| Model | Apple (6) | Pear (3) | Cherry (2) | Plum (2) | Apricot (2) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| LSTM+MLP | 0.198 ± 0.02 | 0.213 ± 0.03 | 0.189 ± 0.04 | 0.176 ± 0.03 | 0.112 ± 0.05 |
| PhyCAST w/o $\mathcal{L}_{\text{adv}}$ | 0.307 ± 0.03 | 0.319 ± 0.03 | 0.294 ± 0.04 | 0.283 ± 0.03 | 0.215 ± 0.04 |
| **PhyCAST (full + GRL)** | **0.336** | **0.348** | **0.321** | **0.306** | **0.287** |

---

## Physics Interpretability & Vertical Microclimate

<p align="center">
  <img src="docs/assets/physics_vertical_sensitivity.png" alt="Vertical Canopy Stratification and Model Sensitivity" width="100%" />
</p>

Perturbation sensitivity profiles confirm smooth, physically grounded risk transitions — frost dominated by canopy temperature and phenophase lethal limits, apple scab driven by high humidity and prolonged wetness near $15\text{–}22^\circ\text{C}$, and water stress governed by VPD exceedance. Vertical canopy contours contrast sunny midday thermal stratification ($\Delta T > 12^\circ\text{C}$) against thermally homogenized cloudy days.

---

## Installation & Quick Start

### Prerequisites
* **Python 3.10+** (tested on 3.10, 3.11, and 3.12)
* Modern browser with **WebGL** enabled (Chrome, Firefox, Edge, Safari)
* Optional: NVIDIA GPU with CUDA for accelerated PyTorch training (CPU runs seamlessly out of the box)

### Option A — Standard Python Virtual Environment (Recommended)

```bash
# 1. Clone your repository (or unzip the archive)
git clone https://github.com/<your-username>/phycast-studio.git
cd phycast-studio

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows PowerShell

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Launch the FastAPI + Uvicorn server
python run.py
```

The application opens automatically at **`http://127.0.0.1:8000`**.

#### CLI Options
```bash
python run.py --host 0.0.0.0 --port 8080 --no-browser   # Custom host/port
python run.py --reload                                   # Hot-reload for development
```

### Option B — Docker & Docker Compose

```bash
docker compose up --build
# Open http://localhost:8000 in your browser
```

### Verify Installation with Automated Tests

```bash
python -m unittest discover -s tests -v
```

This runs end-to-end tests covering thermodynamic equations, 3D geometry & SciPy `cKDTree` wind graph adjacency, analytical GMM CRPS & Diebold–Mariano HAC tests, 96 h scenario simulation, and live PyTorch 3-stage PhyCAST + LSTM+MLP training.

---

## Using the Interactive Web Application

The studio provides **four synchronized workspaces** (detailed step-by-step instructions in [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md)):

| Workspace Tab | Key Capabilities & Interactive Controls |
| :--- | :--- |
| **1. 3D Orchard Digital Twin** | Orbit/zoom/pan WebGL scene (15,750 GPU canopy pts + 15 tree skeletons + 2° DEM + shelterbelt + masts). Switch 5 color modes (`Frost`, `Scab`, `Water`, `Temp`, `Species`), scrub or **Play/Pause the 96 h forecast animation**, toggle wind-directed graph edges $\mathbf{A}_{ij}$, override outdoor forcing ($T$, RH, wind vector, clouds, GDD), click any tree to inspect its live Bernoulli/GMM PDF & 96 h trajectory, and view BME690 LoRaWAN gap reconstruction. |
| **2. Study Replication** | Interactive Plotly replication of all paper figures & tables: lead-time skill curves (12–96 h with 95% CIs), ablation bar/line plot, LSO cross-species transfer, 48 h reliability diagram, Nov 20–23 radiative frost case study, Tables 1, 2, 5, and live Newey–West Diebold–Mariano significance tests. |
| **3. Physics & Sensitivity** | Inspect 6 single-driver perturbation curves (`Temperature`, `Humidity`, `VPD`, `Wind Speed`, `BME690 R_gas`, `Phenology`), compare **Sunny vs. Cloudy** vertical temperature & humidity contours with **diurnal animation** (07:00 → 19:00), and experiment with the live Magnus/Hydrostatic/Mills/$\mathcal{L}_{\text{phys}}$ calculator. |
| **4. PyTorch Training Lab** | Launch **real PyTorch autograd training** of either full 3-stage **PhyCAST** (`MSSM → FNO → Graph Transformer + GRL`) or the **LSTM+MLP baseline**. Adjust epochs, $d_{\text{model}}$, mask ratio $\rho$, physics weight $\alpha$, GRL $\eta_{\max}$, and toggle all 5 ablation switches while watching live loss curves, MSSM reconstructions, held-out BSS/CRPSS/AUC/ECE metrics, and RTX 4090 / STM32WL55 edge telemetry. |

---

## REST API Reference

Interactive OpenAPI / Swagger documentation is automatically served at **`http://127.0.0.1:8000/docs`**.

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Backend health, PyTorch version, CUDA/CPU device status |
| `GET` | `/api/orchard/geometry` | GPU-ready 3D point clouds, tree skeletons, DEM grid, sensors |
| `GET` | `/api/orchard/meta` | Orchard metadata, 5 species definitions, 7 phenophases, 15 trees |
| `POST` | `/api/simulate/forecast` | Run 96 h multi-risk simulation with optional weather/GDD overrides |
| `POST` | `/api/simulate/gmm` | Evaluate truncated $[0,24]\text{ h}$ GMM density & 95% prediction interval |
| `GET` | `/api/study/replication` | All replicated tables, skill curves, case study, DM-HAC & telemetry |
| `GET` | `/api/physics/sensitivity` | Single-driver perturbation curves with 95% bootstrap CIs |
| `GET` | `/api/physics/vertical` | Vertical canopy $T$ and RH contours (`regime`, `time_of_day`) |
| `POST` | `/api/physics/thermodynamics` | Exact Magnus $T_d$/VPD, $P^{\text{hyd}}$, BME690 $R_{\text{gas}}$, Mills & $\mathcal{L}_{\text{phys}}$ |
| `POST` | `/api/train/start` | Launch asynchronous PyTorch 3-stage PhyCAST or LSTM+MLP training |
| `GET` | `/api/train/status` | Poll live training stage, epoch losses, MSSM sample & test metrics |

---

## Repository Structure

```text
phycast-studio/
├── .github/
│   ├── workflows/ci.yml                # Automated GitHub Actions CI pipeline
│   ├── ISSUE_TEMPLATE/                 # Bug report & feature request forms
│   └── PULL_REQUEST_TEMPLATE.md        # Standardized PR checklist
├── backend/
│   ├── __init__.py
│   ├── config.py                       # 15-tree Domeikava layout, 5 species, GDD phenology
│   ├── geometry.py                     # 3D skeletons, 15,750 canopy pts, SciPy wind graph A_ij
│   ├── main.py                         # FastAPI REST API + static SPA serving
│   ├── metrics.py                      # BS, BSS, closed-form GMM CRPS, AUC, ECE, DM-HAC
│   ├── models.py                       # PyTorch MSSM, 2D FNO, AdaLN Graph Transformer, GRL, LSTM
│   ├── physics.py                      # Magnus Td/VPD, hydrostatic P, Mills table, contours
│   ├── simulator.py                    # 96h scenario engine, sensitivity, training tensors
│   ├── study_data.py                   # Published Tables 1-5, curves, case study & telemetry
│   └── trainer.py                      # Thread-safe 3-stage PyTorch training manager
├── docs/
│   ├── assets/                         # High-DPI architecture, 3D twin & benchmark visuals
│   ├── ARCHITECTURE.md                 # System design, shaders & STM32WL55 edge roadmap
│   ├── METHODOLOGY_TUTORIAL.md         # Full mathematical & algorithmic walkthrough
│   └── USER_GUIDE.md                   # Interactive UI & REST API usage tutorial
├── frontend/
│   ├── index.html                      # HTML5 4-tab scientific workspace
│   ├── css/styles.css                  # Responsive dark scientific CSS3 styling
│   └── js/
│       ├── api.js                      # Vanilla JS REST client
│       ├── app.js                      # UI controller, playback loops & polling
│       ├── charts.js                   # Plotly.js scientific visualization suite
│       └── webgl_orchard.js            # Custom WebGL GLSL point cloud & skeleton engine
├── tests/
│   └── test_backend.py                 # End-to-end physics, geometry, metrics & PyTorch tests
├── CHANGELOG.md
├── CITATION.cff                        # GitHub native citation metadata
├── CODE_OF_CONDUCT.md
├── CONTRIBUTING.md
├── Dockerfile
├── LICENSE                             # MIT License
├── README.md
├── SECURITY.md
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
└── run.py                              # Uvicorn local server launcher
```

---

## Pushing This Repository to GitHub

After unzipping `phycast_github_repo.zip`, initialize Git and push straight to a new GitHub repository:

```bash
unzip phycast_github_repo.zip
cd phycast-studio

git init -b main
git add .
git commit -m "Initial commit: PhyCAST Interactive Studio, PyTorch framework & study replication"

# Create an empty repo named 'phycast-studio' on github.com, then:
git remote add origin https://github.com/<your-username>/phycast-studio.git
git push -u origin main
```

GitHub will automatically render this `README.md` with all visuals, Mermaid diagrams, and LaTeX equations, display the **"Cite this repository"** button from `CITATION.cff`, and trigger the **CI workflow** in `.github/workflows/ci.yml`.

---

## Citation & License

If you use **PhyCAST** or this interactive studio in your research, please cite:

```bibtex
@article{Maskeliunas2026PhyCAST,
  author  = {Maskeliunas, Rytis and Dama{\v{s}}evi{\v{c}}ius, Robertas},
  title   = {Physics-Aware Cross-Species Transformers for Probabilistic Microclimate Risk Forecasting in Heterogeneous Orchards},
  year    = {2026},
  note    = {Centre of Real Time Computer Systems, Kaunas University of Technology \& Research and Development, Asia University}
}
```

Released under the [MIT License](LICENSE).
