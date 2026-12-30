# System Architecture & Edge Deployment Roadmap

## 1. Software Stack Overview

| Layer | Technology | Role in PhyCAST Studio |
| :--- | :--- | :--- |
| **Backend API** | FastAPI + Pydantic v2 + Uvicorn | Async REST API, schema validation, static SPA hosting |
| **Deep Learning** | PyTorch 2.1+ (`torch.fft`, `nn.MultiheadAttention`) | MSSM Transformer, 2D FNO spectral convolutions, AdaLN Graph Transformer, GRL, LSTM+MLP |
| **Scientific Computing** | NumPy + SciPy (`cKDTree`, `scipy.stats.norm`) | 3D procedural geometry, wind-directed graph $A_{ij}$, analytical GMM CRPS, Diebold–Mariano HAC |
| **GPU 3D Graphics** | Vanilla WebGL 1.0 + Custom GLSL Shaders | 15,750 volumetric canopy particles with wind sway, 15 tree skeletons, DEM grid, advection pulses |
| **Scientific Charts** | Plotly.js 2.32 | Interactive multi-axis trajectories, GMM PDFs, CIs, ablations, reliability diagrams, contours |
| **Frontend UI** | Semantic HTML5, CSS3 Grid/Flex, Vanilla ES6 JS | Zero-build lightweight dark scientific interface |

## 2. WebGL Rendering Pipeline (`frontend/js/webgl_orchard.js`)

The 3D viewport uses three dedicated GLSL shader programs composited with a synced 2D HTML5 Canvas HUD:
1. **`progCloud` (Volumetric Canopy Point Cloud):** Uploads per-point world positions, normalized crown coordinates `(heightNorm, radialNorm, phaseSeed)`, and tree indices. Vertex shader computes real-time trigonometric wind sway proportional to wind vector `uWind` and height, applies dynamic risk-color lookup from `uTreeColors[15]`, and scales point sprites by perspective depth. Fragment shader renders soft radial foliage discs.
2. **`progSkel` (Recursive 3D Tree Skeletons):** Renders tapered branch segments generated recursively in `backend/geometry.py`, applying subtle branch tip sway inversely proportional to branch radius.
3. **`progSimple` (DEM Terrain, Shelterbelt, Masts, Wind Graph Edges & Advection Pulses):** Draws the $19\times 13$ elevation wireframe, northern deciduous shelterbelt, central BME690/LWS-1 and NE S2120 sensor beacons, and dynamic upwind-to-downwind graph edges with traveling advection pulses.
4. **Synced 2D HUD (`#orchard-hud`):** Projects 3D tree anchor points through the active `MVP` matrix each frame to render crisp tree risk tags, sensor labels, and a camera-aligned North/Wind compass.

## 3. Computational Profile & Edge Deployment Roadmap

From the study's workstation benchmark (**NVIDIA RTX 4090 24 GB**, AMD Ryzen 9 7950X, PyTorch 2.1 / CUDA 12.1):

| Component | Trainable Parameters | GPU Inference Latency (15 trees, 96 h) |
| :--- | :---: | :---: |
| MSSM Sensor Encoder | 45 K (180 KB INT8) | 1.8 ms |
| 2D Physics-Informed FNO (4 layers, 12 modes) | 1.12 M | 31.0 ms |
| Graph-Aware Transformer (2 blocks, 4 heads, $d=128$) | 2.34 M | 82.0 ms |
| Probabilistic Risk Heads (Bernoulli + 3-GMM) | Included above | 0.7 ms |
| **Total End-to-End** | **3.505 M** | **115.5 ms** (1.8 GB peak VRAM) |

### TinyML Edge Path (SenseCAP S2100 / STM32WL55)
* The compact **45K-parameter MSSM encoder** quantizes cleanly to **180 KB INT8** for TensorFlow Lite for Microcontrollers on the Cortex-M4 core of the SenseCAP S2100 logger.
* Cycle-accurate emulation estimates **~19 ms** inference latency and **~0.5 mJ** per hourly sample, allowing the in-field node to transmit compressed latent embeddings over LoRaWAN while running the heavier FNO + Graph Transformer on a local gateway (e.g., Jetson Nano / Coral TPU) or cloud server.
