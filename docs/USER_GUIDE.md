# PhyCAST Interactive Studio — User & API Guide

This guide explains how to navigate all four interactive workspaces in your browser and how to call the FastAPI REST endpoints programmatically.

---

## 1. Tab 1 — 3D Orchard Digital Twin (WebGL + 96 h Animation)

<p align="center">
  <img src="assets/orchard_3d_twin_preview.png" alt="3D Digital Twin Workspace" width="95%" />
</p>

### Camera & Viewport Navigation
* **Left-Click + Drag:** Orbit 360° around the Domeikava orchard.
* **Mouse Wheel:** Smooth zoom in/out (down to individual tree branches or the central BME690 mast).
* **Right-Click + Drag:** Pan camera target across the orchard.
* **Click Any Tree:** Selects that tree in the right-hand **Tree Inspector** and updates its 96 h trajectory and Scab GMM density curve.
* **Double-Click Canvas:** Resets to the default Isometric view (or click `Isometric`, `Top-Down`, `SE Slope`, or `BME690 Mast` preset buttons).

### Scenarios & Interactive Controls
1. **Orchard Weather Scenario Dropdown:**
   * *Nov 20–23, 2025: Radiative Frost* — Reproduces the severe radiative cooling event where coarse NWP stays above freezing ($+1.2^\circ\text{C}$) while PhyCAST warns of $-2.8^\circ\text{C}$ ($p=0.83$) on exposed Apricot `T14`.
   * *Nov 12, 2025: Eastern Cold-Air Pooling* — Demonstrates katabatic cold drainage down the $2^\circ$ SE slope elevating frost risk on eastern Plums (`T12`, `T13`) vs. western Apples (`T01`–`T03`).
   * *May–Jul 2025: Apple Scab Outbreak* — Warm, humid Mills infection regime driving multimodal GMM leaf-wetness forecasts.
   * *Jul 2025: Peak VPD Water Stress* — Clear summer solar forcing exceeding species VPD thresholds.
   * *Custom Interactive Sandbox* — Freeform overrides of outdoor temperature, RH, wind speed/direction, cloud cover, and cumulative GDD.
2. **3D Canopy Color Modes:** Switch dynamically between `Frost`, `Scab`, `Water`, `Temp`, and `Species`.
3. **Layer Visibility Toggles:** Toggle GPU canopy point clouds, recursive 3D tree skeletons, wind-directed graph edges $\mathbf{A}_{ij}$ with animated advection pulses, DEM terrain mesh, 3D floating tree labels, and the northern deciduous shelterbelt.
4. **96-Hour Playback Timeline:** Click **▶ Play 96h** to animate synoptic evolution, wind direction shifts, graph advection, and risk propagation at `1x`, `2x`, or `4x` speed, or drag the timeline slider manually.
5. **FNO Thermodynamic Audit:** Monitor real-time $\mathcal{L}_{\text{phys}}$ constraint violations (supersaturation, dew-point excess, hydrostatic residual) in the bottom-left panel.

---

## 2. Tab 2 — Study Replication & Benchmarks

<p align="center">
  <img src="assets/study_benchmarks_summary.png" alt="Study Replication Dashboard" width="95%" />
</p>

Explore interactive Plotly charts replicating every major quantitative result from the manuscript:
* **Lead-Time Skill Curves (12–96 h):** Hover over curves to compare PhyCAST, LSTM+MLP, NWP-direct, and Persistence with 95% bootstrap confidence bands for Frost BSS and Apple Scab CRPSS.
* **Component-Wise Ablation Study (Table 3):** Compare the exact impact of removing $\mathcal{L}_{\text{phys}}$, MSSM, Graph Message Passing, AdaLN, or $\mathcal{L}_{\text{adv}}$.
* **Cross-Species LSO Transfer (Table 4):** Inspect held-out species BSS across all five fruit species, highlighting the $+0.175$ gain on rare Apricot trees.
* **48 h Reliability Diagram & Nov 20–23 Case Study:** Verify probability calibration ($\text{ECE} = 0.062$) and inspect the 96 h frost early-warning timeline.
* **Replicated Tables & Live Diebold–Mariano HAC Tests:** Review Tables 1, 2, 5 and Newey–West HAC $p$-values.

---

## 3. Tab 3 — Physics Interpretability, Sensitivity & Vertical Contours

<p align="center">
  <img src="assets/physics_vertical_sensitivity.png" alt="Physics and Vertical Contours" width="95%" />
</p>

* **Single-Driver Perturbation Sensitivity (Fig. 8):** Switch between `Temperature`, `Humidity`, `VPD`, `Wind Speed`, `BME690 R_gas`, and `Phenology` to see how each risk head responds with 95% confidence bands.
* **Vertical Canopy Stratification (Figs. 9–10):** Toggle `Sunny Day` vs. `Cloudy Day` and step through `07:00 Morning`, `13:00 Midday`, `16:00 Afternoon`, and `19:00 Evening` — or click **▶ Animate Diurnal** to watch vertical thermal and humidity gradients evolve across canopy span and height.
* **Live Thermodynamic Calculator:** Drag any slider ($T$, RH, MSLP, elevation $z_i$, leaf wetness, NWP $T_d$) to compute exact Magnus dew point, saturation vapor pressure, VPD, hydrostatic pressure, simulated BME690 $R_{\text{gas}}$, Mills required wetness hours, and $\mathcal{L}_{\text{phys}}$ penalty terms in real time.

---

## 4. Tab 4 — Live PyTorch Training Studio

Run actual PyTorch backpropagation directly from the browser:
1. Choose **PhyCAST (Full 3-Stage Framework)** or **LSTM + MLP Baseline**.
2. Adjust Stage 1 (MSSM), Stage 2 (FNO), and Stage 3 (End-to-End) epochs, hidden dimension $d_{\text{model}}$, masking ratio $\rho$, physics weight $\alpha$, and GRL strength $\eta_{\max}$.
3. Toggle any of the **5 Component Ablation Switches** (`MSSM Pretraining`, `Physics Loss`, `Wind Graph Attn`, `Phenology AdaLN`, `GRL Adversarial`) to run custom live ablation experiments.
4. Click **Start PyTorch Training** and watch:
   * Real-time Stage 1 & Stage 2 loss curves (`L_MSSM`, `FNO MSE`, `L_phys`).
   * Stage 3 compound losses (`L_total`, `L_task`, `L_adv`) alongside the rising GRL schedule $\eta(q)$.
   * Live MSSM masked reconstruction of held-out BME690 temperature and $\log_{10}(R_{\text{gas}})$ sequences.
   * Post-training held-out verification metrics (`BSS_frost`, `CRPSS_scab`, `AUC-ROC`, `ECE`, trainable parameters, and inference latency per orchard).

---

## 5. Programmatic REST API Examples

### Query a 96-Hour Forecast with Custom Weather Overrides (`curl`)
```bash
curl -X POST http://127.0.0.1:8000/api/simulate/forecast \
  -H "Content-Type: application/json" \
  -d '{
    "scenario_id": "custom",
    "step_hours": 6,
    "base_temp_c": 1.5,
    "base_rh_pct": 90,
    "wind_speed_ms": 1.2,
    "wind_dir_deg": 315,
    "cloud_cover": 0.05,
    "gdd_offset": 200
  }'
```

### Evaluate Exact Thermodynamics & Physics Penalties (Python)
```python
import requests

resp = requests.post(
    "http://127.0.0.1:8000/api/physics/thermodynamics",
    json={
        "temp_c": 16.5,
        "rh_pct": 92.0,
        "mslp_hpa": 1008.0,
        "elevation_m": 68.5,
        "wetness_hours": 11.5,
        "nwp_td_c": 14.2,
    },
).json()
print(resp)
```

### Trigger Live PyTorch Training & Poll Progress (Python)
```python
import time, requests

requests.post(
    "http://127.0.0.1:8000/api/train/start",
    json={"model_type": "phycast", "epochs_stage1": 10, "epochs_stage2": 10, "epochs_stage3": 15},
)
while True:
    st = requests.get("http://127.0.0.1:8000/api/train/status").json()
    print(f"[{st['progress_pct']:5.1f}%] {st['stage']}")
    if st["status"] in ("completed", "error"):
        print("Metrics:", st["metrics"])
        break
    time.sleep(0.5)
```
