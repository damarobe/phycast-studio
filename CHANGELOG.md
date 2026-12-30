# Changelog

All notable changes to **PhyCAST Interactive Microclimate Studio** are documented in this file.

## [1.0.0] — 2026-01-01

### Added
* **WebGL 3D Orchard Digital Twin:** GPU-accelerated rendering of 15 procedural recursive fruit tree skeletons, 15,750 canopy point-cloud particles with GLSL wind sway, 2° SE EU-DEM terrain wireframe, northern shelterbelt, BME690/LWS-1/S2120 sensor masts, and animated wind-directed graph attention edges (`WindAlign`).
* **96-Hour Scenario Simulator:** Five interactive presets (Nov 20–23 Radiative Frost, Nov 12 Cold-Air Pooling, May–Jul Apple Scab Outbreak, Jul Peak VPD Water Stress, Custom Sandbox) with Play/Pause/Scrub timeline and live BME690 LoRaWAN gap reconstruction.
* **Complete PyTorch Implementation:** Stage 1 `MSSMEncoder`, Stage 2 `PhysicsInformedFNO2d` with differentiable `L_phys`, Stage 3 `PhyCASTModel` (AdaLN, wind-biased Graph Attention, GRL cross-species discriminator, Bernoulli & 3-component GMM heads), and `LSTMMLPBaseline`.
* **Live PyTorch Training Lab:** Asynchronous 3-stage training with configurable hyperparameters, 5 component ablation switches, real-time Plotly loss/GRL/MSSM diagnostics, and post-training verification metrics.
* **Study Replication & Physics Suite:** Interactive Plotly replication of Tables 1–5, lead-time skill curves (12–96 h), ablation effects, LSO cross-species transfer, 48 h reliability diagram, Nov 20–23 case study, live Newey–West Diebold–Mariano HAC tests, single-driver sensitivity profiles, animated diurnal vertical contours, and thermodynamic calculator.
* **GitHub & DevOps Suite:** Comprehensive tutorial documentation with high-DPI visuals, `CITATION.cff`, MIT `LICENSE`, GitHub Actions CI workflow, issue/PR templates, `pyproject.toml`, `Dockerfile`, and `docker-compose.yml`.
