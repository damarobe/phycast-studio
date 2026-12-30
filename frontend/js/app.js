/**
 * PhyCAST Interactive Studio — Main Vanilla JS Application Controller
 */

const AppState = {
  geometry: null,
  forecast: null,
  study: null,
  sensitivity: null,
  renderer: null,
  frameIdx: 16, // Start near +48h peak frost / synoptic action
  selectedTreeId: 13, // T14 Apricot
  isPlaying: false,
  animTimer: null,
  diurnalPlaying: false,
  diurnalTimer: null,
  contourRegime: "sunny",
  contourSlot: "midday",
  sensDriver: "temperature",
  trainPollTimer: null,
};

document.addEventListener("DOMContentLoaded", async () => {
  initNavigation();
  initTwinControls();
  initPhysicsControls();
  initTrainingControls();

  // Check backend health
  try {
    const health = await PhyCASTAPI.health();
    document.getElementById("backend-status-pill").textContent = "FastAPI Live";
    document.getElementById("device-pill").textContent = `PyTorch ${health.pytorch_version} (${health.device.toUpperCase()})`;
  } catch (err) {
    document.getElementById("backend-status-pill").textContent = "Offline";
    console.error(err);
    return;
  }

  // Initialize WebGL 3D Orchard Digital Twin
  AppState.renderer = new OrchardWebGLRenderer(
    document.getElementById("orchard-webgl"),
    document.getElementById("orchard-hud"),
    (treeId) => selectTree(treeId)
  );

  // Parallel bootstrap load of geometry, default scenario, study benchmarks, sensitivity, and vertical contours
  const [geom, fc, study, sens, vert] = await Promise.all([
    PhyCASTAPI.getGeometry(),
    PhyCASTAPI.simulateForecast({ scenario_id: "nov_radiative_frost", step_hours: 3 }),
    PhyCASTAPI.getStudyReplication(),
    PhyCASTAPI.getSensitivity(),
    PhyCASTAPI.getVerticalContours("sunny", "midday"),
  ]);

  AppState.geometry = geom;
  AppState.forecast = fc;
  AppState.study = study;
  AppState.sensitivity = sens;

  populateTreeSelector(geom.trees);
  document.getElementById("gpu-stats-label").textContent =
    `${geom.point_cloud.point_count.toLocaleString()} GPU canopy pts • ${geom.skeleton.segment_count.toLocaleString()} skeleton segments`;

  AppState.renderer.setGeometry(geom);
  applyForecastPayload(fc, true);

  // Render Study Replication, Sensitivity, Vertical Contours, Thermodynamics & Telemetry
  renderStudyTab(study);
  PhyCASTCharts.renderSensitivity("chart-sensitivity", sens.drivers[AppState.sensDriver]);
  PhyCASTCharts.renderVerticalContours("chart-vertical-temp", "chart-vertical-rh", vert);
  PhyCASTCharts.renderTelemetryChart("chart-telemetry", study.telemetry);
  PhyCASTCharts.renderTrainingLosses("chart-train-pre", "chart-train-e2e", {});
  PhyCASTCharts.renderMSSMRecon("chart-mssm-recon", null);
  updateThermodynamics();
});

/* -------------------------------------------------------------------------- */
/* Navigation Tabs                                                            */
/* -------------------------------------------------------------------------- */
function initNavigation() {
  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      const panel = document.getElementById(btn.dataset.tab);
      panel.classList.add("active");
      // Trigger Plotly relayout on newly visible tab
      setTimeout(() => window.dispatchEvent(new Event("resize")), 40);
    });
  });
}

/* -------------------------------------------------------------------------- */
/* TAB 1: 3D Orchard Digital Twin Controls & Playback                         */
/* -------------------------------------------------------------------------- */
function populateTreeSelector(trees) {
  const sel = document.getElementById("tree-selector");
  sel.innerHTML = "";
  trees.forEach((t) => {
    const opt = document.createElement("option");
    opt.value = t.id;
    opt.textContent = `${t.code} — ${t.species} (${t.cultivar})`;
    sel.appendChild(opt);
  });
  sel.value = String(AppState.selectedTreeId);
  sel.addEventListener("change", () => selectTree(Number(sel.value)));
}

function initTwinControls() {
  // Scenario dropdown
  const scSelect = document.getElementById("scenario-select");
  scSelect.addEventListener("change", async () => {
    stopAnimation();
    const fc = await PhyCASTAPI.simulateForecast({ scenario_id: scSelect.value, step_hours: 3 });
    applyForecastPayload(fc, true);
  });

  // Color mode segmented control
  document.querySelectorAll("#color-mode-group .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#color-mode-group .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const mode = btn.dataset.mode;
      AppState.renderer.setColorMode(mode);
      updateLegend(mode);
    });
  });

  // WebGL visibility toggles
  const mapChecks = [
    ["chk-pointcloud", "showPointCloud"],
    ["chk-skeleton", "showSkeleton"],
    ["chk-windgraph", "showWindGraph"],
    ["chk-terrain", "showTerrain"],
    ["chk-labels", "showLabels"],
    ["chk-shelterbelt", "showShelterbelt"],
  ];
  mapChecks.forEach(([id, key]) => {
    document.getElementById(id).addEventListener("change", (e) => {
      AppState.renderer.options[key] = e.target.checked;
    });
  });

  // Camera presets
  document.querySelectorAll(".cam-btn").forEach((btn) => {
    btn.addEventListener("click", () => AppState.renderer.setCameraPreset(btn.dataset.cam));
  });

  // Override sliders readout
  const sliders = [
    ["sl-temp", "val-temp", (v) => `${Number(v).toFixed(1)} °C`],
    ["sl-rh", "val-rh", (v) => `${v}%`],
    ["sl-wind-spd", "val-wind-spd", (v) => `${Number(v).toFixed(1)} m/s`],
    ["sl-wind-dir", "val-wind-dir", (v) => `${v}°`],
    ["sl-cloud", "val-cloud", (v) => `${v}%`],
    ["sl-gdd", "val-gdd", (v) => `${v}`],
  ];
  sliders.forEach(([id, outId, fmt]) => {
    const el = document.getElementById(id);
    el.addEventListener("input", () => {
      document.getElementById(outId).textContent = fmt(el.value);
    });
  });

  document.getElementById("btn-apply-overrides").addEventListener("click", async () => {
    const payload = {
      scenario_id: document.getElementById("scenario-select").value,
      step_hours: 3,
      base_temp_c: Number(document.getElementById("sl-temp").value),
      base_rh_pct: Number(document.getElementById("sl-rh").value),
      wind_speed_ms: Number(document.getElementById("sl-wind-spd").value),
      wind_dir_deg: Number(document.getElementById("sl-wind-dir").value),
      cloud_cover: Number(document.getElementById("sl-cloud").value) / 100.0,
      gdd_offset: Number(document.getElementById("sl-gdd").value),
    };
    const fc = await PhyCASTAPI.simulateForecast(payload);
    applyForecastPayload(fc, false);
  });

  // Timeline scrub & Play/Pause
  const tSlider = document.getElementById("timeline-slider");
  tSlider.addEventListener("input", () => {
    AppState.frameIdx = Number(tSlider.value);
    renderCurrentFrame();
  });

  document.getElementById("btn-play-anim").addEventListener("click", () => {
    if (AppState.isPlaying) stopAnimation();
    else startAnimation();
  });

  document.getElementById("anim-speed").addEventListener("change", () => {
    if (AppState.isPlaying) {
      stopAnimation();
      startAnimation();
    }
  });
}

function startAnimation() {
  AppState.isPlaying = true;
  const btn = document.getElementById("btn-play-anim");
  btn.textContent = "⏸ Pause";
  btn.classList.add("playing");
  const delayMs = Number(document.getElementById("anim-speed").value);
  AppState.animTimer = setInterval(() => {
    if (!AppState.forecast) return;
    AppState.frameIdx = (AppState.frameIdx + 1) % AppState.forecast.frames.length;
    document.getElementById("timeline-slider").value = String(AppState.frameIdx);
    renderCurrentFrame();
  }, delayMs);
}

function stopAnimation() {
  AppState.isPlaying = false;
  const btn = document.getElementById("btn-play-anim");
  btn.textContent = "▶ Play 96h";
  btn.classList.remove("playing");
  if (AppState.animTimer) {
    clearInterval(AppState.animTimer);
    AppState.animTimer = null;
  }
}

function updateLegend(mode) {
  const title = document.getElementById("legend-title");
  const bar = document.getElementById("legend-bar");
  const lo = document.getElementById("legend-min");
  const mid = document.getElementById("legend-mid");
  const hi = document.getElementById("legend-max");

  if (mode === "frost") {
    title.textContent = "Frost Risk Probability (Bernoulli)";
    bar.style.background = "linear-gradient(90deg, #21b885, #38bdf8, #ad61ff)";
    lo.textContent = "0%"; mid.textContent = "50%"; hi.textContent = "100%";
  } else if (mode === "scab") {
    title.textContent = "Apple Scab Risk (Mills GMM)";
    bar.style.background = "linear-gradient(90deg, #22c55e, #facc15, #ef4444)";
    lo.textContent = "0%"; mid.textContent = "50%"; hi.textContent = "100%";
  } else if (mode === "water") {
    title.textContent = "Water Stress Risk (VPD Exceedance)";
    bar.style.background = "linear-gradient(90deg, #14b8a6, #f59e0b, #f43f5e)";
    lo.textContent = "0%"; mid.textContent = "50%"; hi.textContent = "100%";
  } else if (mode === "temp") {
    title.textContent = "Downscaled Canopy Temperature";
    bar.style.background = "linear-gradient(90deg, #5c85ff, #2ed9f2, #f5c738, #f54238)";
    lo.textContent = "-6°C"; mid.textContent = "+13°C"; hi.textContent = "+32°C";
  } else {
    title.textContent = "Orchard Tree Species (5 Fruit Types)";
    bar.style.background = "linear-gradient(90deg, #ef4444 0 20%, #eab308 20% 40%, #ec4899 40% 60%, #a855f7 60% 80%, #f97316 80% 100%)";
    lo.textContent = "Apple/Pear"; mid.textContent = "Cherry"; hi.textContent = "Plum/Apricot";
  }
}

function applyForecastPayload(fc, syncSliders) {
  AppState.forecast = fc;
  const sc = fc.scenario;
  document.getElementById("scenario-desc").textContent = sc.description;
  document.getElementById("kpi-scenario-tag").textContent = sc.season;

  if (syncSliders) {
    document.getElementById("sl-temp").value = sc.base_temp_c;
    document.getElementById("val-temp").textContent = `${sc.base_temp_c.toFixed(1)} °C`;
    document.getElementById("sl-rh").value = sc.base_rh_pct;
    document.getElementById("val-rh").textContent = `${Math.round(sc.base_rh_pct)}%`;
    document.getElementById("sl-wind-spd").value = sc.wind_speed_ms;
    document.getElementById("val-wind-spd").textContent = `${sc.wind_speed_ms.toFixed(1)} m/s`;
    document.getElementById("sl-wind-dir").value = sc.wind_dir_deg;
    document.getElementById("val-wind-dir").textContent = `${Math.round(sc.wind_dir_deg)}°`;
    document.getElementById("sl-cloud").value = Math.round(sc.cloud_cover * 100);
    document.getElementById("val-cloud").textContent = `${Math.round(sc.cloud_cover * 100)}%`;
    document.getElementById("sl-gdd").value = sc.gdd_offset;
    document.getElementById("val-gdd").textContent = `${Math.round(sc.gdd_offset)}`;

    // Auto-select relevant color mode for scenario
    let targetMode = "frost";
    if (sc.id === "may_scab_outbreak") targetMode = "scab";
    else if (sc.id === "jul_water_stress") targetMode = "water";
    document.querySelectorAll("#color-mode-group .seg-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.mode === targetMode);
    });
    AppState.renderer.setColorMode(targetMode);
    updateLegend(targetMode);
  }

  const tSlider = document.getElementById("timeline-slider");
  tSlider.max = String(fc.frames.length - 1);
  AppState.frameIdx = Math.min(AppState.frameIdx, fc.frames.length - 1);
  tSlider.value = String(AppState.frameIdx);

  PhyCASTCharts.renderBME690History("chart-bme690-history", fc.bme690_history);
  renderCurrentFrame();
}

function selectTree(treeId) {
  AppState.selectedTreeId = treeId;
  document.getElementById("tree-selector").value = String(treeId);
  AppState.renderer.setSelectedTree(treeId);
  renderCurrentFrame();
}

async function renderCurrentFrame() {
  if (!AppState.forecast || !AppState.geometry) return;
  const frame = AppState.forecast.frames[AppState.frameIdx];
  AppState.renderer.setFrame(frame);

  // Update Top KPI Strip
  const sum = frame.orchard_summary;
  const nwp = frame.nwp_coarse;
  document.getElementById("kpi-lead").textContent = `+${frame.lead_hour} h`;
  document.getElementById("kpi-nwp-t").textContent = `${nwp.t_c.toFixed(1)} °C`;
  document.getElementById("kpi-phy-t").textContent = `${sum.min_t_c.toFixed(1)} / ${sum.mean_t_c.toFixed(1)} °C`;
  document.getElementById("kpi-spread-t").textContent = `Intra-orchard span ${(sum.max_t_c - sum.min_t_c).toFixed(1)}°C`;
  document.getElementById("kpi-frost").textContent = `${Math.round(sum.max_frost_prob * 100)}%`;
  document.getElementById("kpi-frost-std").textContent = `Spatial σ = ${sum.std_frost_prob.toFixed(3)}`;
  document.getElementById("kpi-scab").textContent = `${Math.round(sum.max_scab_prob * 100)}%`;
  document.getElementById("kpi-water").textContent = `${Math.round(sum.max_water_prob * 100)}%`;
  document.getElementById("kpi-wind-info").textContent = `Wind ${nwp.wind_speed_ms.toFixed(1)} m/s @ ${Math.round(nwp.wind_dir_deg)}°`;

  // Update Physics Audit
  document.getElementById("audit-t1").textContent = frame.physics_audit.term1_supersaturation.toFixed(4);
  document.getElementById("audit-t2").textContent = frame.physics_audit.term2_dewpoint_excess.toFixed(4);
  document.getElementById("audit-t3").textContent = frame.physics_audit.term3_hydrostatic.toFixed(4);

  // Update Right Tree Inspector
  const gt = AppState.geometry.trees[AppState.selectedTreeId];
  const ts = frame.trees[AppState.selectedTreeId];
  document.getElementById("insp-tree-code").textContent = `${ts.code} — ${ts.species}`;
  document.getElementById("insp-tree-cv").textContent = `cv. ${ts.cultivar} • ${ts.phenophase}`;
  document.getElementById("insp-tree-geo").textContent =
    `Pos (${gt.orchard_xy[0]}, ${gt.orchard_xy[1]})m • Elev ${gt.elevation_m}m • TWI ${gt.twi}`;
  const dot = document.getElementById("insp-species-dot");
  dot.style.background = gt.species_hex;
  dot.style.color = gt.species_hex;

  const fPct = Math.round(ts.frost_prob * 100);
  const sPct = Math.round(ts.scab_prob * 100);
  const wPct = Math.round(ts.water_prob * 100);
  document.getElementById("insp-frost-val").textContent = `${fPct}%`;
  document.getElementById("insp-frost-bar").style.width = `${fPct}%`;
  document.getElementById("insp-lethal-sub").textContent = `Lethal threshold (${ts.phenophase}): ${ts.lethal_frost_c}°C`;

  document.getElementById("insp-scab-val").textContent = `${sPct}%`;
  document.getElementById("insp-scab-bar").style.width = `${sPct}%`;
  document.getElementById("insp-wet-sub").textContent = `Mean wetness: ${ts.scab_wetness_mean_h} h (Mills req: ${ts.mills_req_h} h)`;

  document.getElementById("insp-water-val").textContent = `${wPct}%`;
  document.getElementById("insp-water-bar").style.width = `${wPct}%`;
  document.getElementById("insp-vpd-sub").textContent = `VPD: ${ts.vpd_hpa} hPa`;

  document.getElementById("insp-t").textContent = `${ts.t_c.toFixed(2)} °C`;
  document.getElementById("insp-rh").textContent = `${ts.rh_pct.toFixed(1)} %`;
  document.getElementById("insp-td").textContent = `${ts.td_c.toFixed(2)} °C`;
  document.getElementById("insp-p").textContent = `${ts.p_hpa.toFixed(1)} hPa`;
  document.getElementById("insp-wind").textContent = `(${ts.u_ms.toFixed(1)}, ${ts.v_ms.toFixed(1)})`;
  document.getElementById("insp-vpd-cell").textContent = `${ts.vpd_hpa.toFixed(2)} hPa`;

  document.getElementById("traj-chart-title").textContent =
    `96h Trajectory — ${ts.code} ${ts.species} (${ts.cultivar})`;

  PhyCASTCharts.renderTreeTrajectory(
    "chart-tree-trajectory",
    AppState.forecast.frames,
    AppState.selectedTreeId,
    frame.lead_hour
  );

  // Compute & render live GMM Scab Wetness PDF
  try {
    const gmmCurve = await PhyCASTAPI.computeGMMCurve(
      ts.scab_gmm.weights,
      ts.scab_gmm.means,
      ts.scab_gmm.stds
    );
    document.getElementById("insp-gmm-pi95").textContent =
      `95% PI: [${gmmCurve.pi95_low}–${gmmCurve.pi95_high}] h`;
    PhyCASTCharts.renderTreeGMM("chart-tree-gmm", gmmCurve, ts.mills_req_h);
  } catch (err) {
    console.warn("GMM render skipped:", err);
  }
}

/* -------------------------------------------------------------------------- */
/* TAB 2: Study Replication Renderer                                          */
/* -------------------------------------------------------------------------- */
function renderStudyTab(study) {
  PhyCASTCharts.renderLeadTimeSkill(
    "chart-lead-frost",
    study.lead_time_curves.lead_times_h,
    study.lead_time_curves.frost_bss,
    "Brier Skill Score (BSS_frost)"
  );
  PhyCASTCharts.renderLeadTimeSkill(
    "chart-lead-scab",
    study.lead_time_curves.lead_times_h,
    study.lead_time_curves.scab_crpss,
    "CRPS Skill Score (CRPSS_scab)"
  );
  PhyCASTCharts.renderAblationChart("chart-ablation", study.table3_ablation);
  PhyCASTCharts.renderCrossSpeciesLSO("chart-lso", study.table4_lso);
  PhyCASTCharts.renderReliabilityDiagram("chart-reliability", study.reliability_48h);
  PhyCASTCharts.renderCaseStudy("chart-casestudy", study.case_study_nov);

  // Table 2: Overall Performance
  const t2Rows = study.table2_overall.map((r) => {
    const cls = r.model.includes("PhyCAST") ? "row-best" : "";
    const dag = r.significant_vs_phycast && r.model !== "Persistence" ? "†" : "";
    return `<tr class="${cls}">
      <td>${r.model}</td>
      <td>${r.bss_frost.toFixed(3)}${dag}</td>
      <td>${r.crpss_scab.toFixed(3)}${dag}</td>
      <td>${r.auc_roc_frost.toFixed(3)}</td>
      <td>${r.ece_frost.toFixed(3)}</td>
      <td>${r.bss_water.toFixed(3)}</td>
    </tr>`;
  }).join("");
  document.getElementById("table-overall-wrap").innerHTML = `
    <table class="sci-table">
      <thead><tr><th>Model</th><th>BSS_frost</th><th>CRPSS_scab</th><th>AUC_frost</th><th>ECE_frost</th><th>BSS_water</th></tr></thead>
      <tbody>${t2Rows}</tbody>
    </table>`;

  // Table 5: Per-species frost
  const t5Rows = study.table5_perspecies.map((r) => `<tr>
    <td>${r.species} (${r.trees} trees)</td>
    <td>${r.bss_frost.toFixed(3)}</td>
    <td>${r.auc_roc_frost.toFixed(3)}</td>
    <td>${r.ece_frost.toFixed(3)}</td>
  </tr>`).join("");
  document.getElementById("table-perspecies-wrap").innerHTML = `
    <table class="sci-table">
      <thead><tr><th>Species</th><th>BSS_frost</th><th>AUC-ROC</th><th>ECE</th></tr></thead>
      <tbody>${t5Rows}</tbody>
    </table>`;

  // Diebold-Mariano HAC table
  const dmLabels = {
    frost_phycast_vs_persistence: "Frost BS: PhyCAST vs Persistence",
    frost_phycast_vs_nwp: "Frost BS: PhyCAST vs NWP-direct",
    frost_phycast_vs_lstm: "Frost BS: PhyCAST vs LSTM+MLP",
    scab_phycast_vs_persistence: "Scab CRPS: PhyCAST vs Persistence",
    scab_phycast_vs_nwp: "Scab CRPS: PhyCAST vs NWP-direct",
    scab_phycast_vs_lstm: "Scab CRPS: PhyCAST vs LSTM+MLP",
  };
  const dmRows = Object.entries(study.diebold_mariano).map(([k, v]) => `<tr>
    <td>${dmLabels[k] || k}</td>
    <td>${v.dm_stat.toFixed(2)}</td>
    <td>${v.lag}</td>
    <td>${v.p_value < 0.0001 ? "&lt; 0.0001" : v.p_value.toFixed(4)}</td>
    <td><span class="badge-sig">${v.significant_95 ? "p &lt; 0.05 ✓" : "n.s."}</span></td>
  </tr>`).join("");
  document.getElementById("table-dm-wrap").innerHTML = `
    <table class="sci-table">
      <thead><tr><th>Comparison</th><th>DM Stat</th><th>NW Lag h</th><th>p-value</th><th>Verdict</th></tr></thead>
      <tbody>${dmRows}</tbody>
    </table>`;

  // Table 1: Dataset Stats
  const t1Rows = study.table1_dataset.map((r) => `<tr>
    <td>${r.stream}</td>
    <td>${r.source}</td>
    <td>${r.variables}</td>
    <td>${r.valid_records.toLocaleString()}</td>
  </tr>`).join("");
  document.getElementById("table-dataset-wrap").innerHTML = `
    <table class="sci-table">
      <thead><tr><th>Stream</th><th>Source</th><th>Variables</th><th>Valid Records</th></tr></thead>
      <tbody>${t1Rows}</tbody>
    </table>`;
}

/* -------------------------------------------------------------------------- */
/* TAB 3: Physics, Sensitivity & Vertical Contours                            */
/* -------------------------------------------------------------------------- */
function initPhysicsControls() {
  // Sensitivity driver buttons
  document.querySelectorAll("#sens-driver-group .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#sens-driver-group .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      AppState.sensDriver = btn.dataset.driver;
      if (AppState.sensitivity) {
        PhyCASTCharts.renderSensitivity("chart-sensitivity", AppState.sensitivity.drivers[AppState.sensDriver]);
      }
    });
  });

  // Vertical contour regime & time slot controls
  document.querySelectorAll("#contour-regime-group .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#contour-regime-group .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      AppState.contourRegime = btn.dataset.regime;
      refreshVerticalContours();
    });
  });

  document.querySelectorAll("#contour-time-group .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#contour-time-group .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      AppState.contourSlot = btn.dataset.slot;
      refreshVerticalContours();
    });
  });

  document.getElementById("btn-anim-diurnal").addEventListener("click", () => {
    const btn = document.getElementById("btn-anim-diurnal");
    if (AppState.diurnalPlaying) {
      AppState.diurnalPlaying = false;
      clearInterval(AppState.diurnalTimer);
      btn.textContent = "▶ Animate Diurnal";
      return;
    }
    AppState.diurnalPlaying = true;
    btn.textContent = "⏸ Stop Diurnal";
    const slots = ["morning", "midday", "afternoon", "evening"];
    let idx = slots.indexOf(AppState.contourSlot);
    AppState.diurnalTimer = setInterval(() => {
      idx = (idx + 1) % slots.length;
      AppState.contourSlot = slots[idx];
      document.querySelectorAll("#contour-time-group .seg-btn").forEach((b) => {
        b.classList.toggle("active", b.dataset.slot === AppState.contourSlot);
      });
      refreshVerticalContours();
    }, 1100);
  });

  // Live Thermodynamic Calculator sliders
  const thSliders = [
    ["th-t", "th-val-t", (v) => `${Number(v).toFixed(1)} °C`],
    ["th-rh", "th-val-rh", (v) => `${v}%`],
    ["th-mslp", "th-val-mslp", (v) => `${v} hPa`],
    ["th-elev", "th-val-elev", (v) => `${Number(v).toFixed(1)} m`],
    ["th-wet", "th-val-wet", (v) => `${Number(v).toFixed(1)} h`],
    ["th-nwptd", "th-val-nwptd", (v) => `${Number(v).toFixed(1)} °C`],
  ];
  thSliders.forEach(([id, outId, fmt]) => {
    const el = document.getElementById(id);
    el.addEventListener("input", () => {
      document.getElementById(outId).textContent = fmt(el.value);
      updateThermodynamics();
    });
  });
}

async function refreshVerticalContours() {
  const vert = await PhyCASTAPI.getVerticalContours(AppState.contourRegime, AppState.contourSlot);
  PhyCASTCharts.renderVerticalContours("chart-vertical-temp", "chart-vertical-rh", vert);
}

async function updateThermodynamics() {
  const payload = {
    temp_c: Number(document.getElementById("th-t").value),
    rh_pct: Number(document.getElementById("th-rh").value),
    mslp_hpa: Number(document.getElementById("th-mslp").value),
    elevation_m: Number(document.getElementById("th-elev").value),
    wetness_hours: Number(document.getElementById("th-wet").value),
    nwp_td_c: Number(document.getElementById("th-nwptd").value),
  };
  const res = await PhyCASTAPI.evaluateThermodynamics(payload);
  document.getElementById("out-td").textContent = `${res.dew_point_c.toFixed(2)} °C`;
  document.getElementById("out-es").textContent = `${res.saturation_vp_hpa.toFixed(2)} hPa`;
  document.getElementById("out-vpd").textContent = `${res.vpd_hpa.toFixed(2)} hPa`;
  document.getElementById("out-phyd").textContent = `${res.hydrostatic_p_hpa.toFixed(2)} hPa`;
  document.getElementById("out-rgas").textContent = `${(res.bme690_rgas_ohm / 1000).toFixed(1)} kΩ`;
  document.getElementById("out-mills-req").textContent = `${res.mills_required_wetness_h.toFixed(1)} h`;
  document.getElementById("out-mills-score").textContent =
    `${res.mills_scab_score_h.toFixed(1)} h ${res.scab_infection_triggered ? "⚠" : "✓"}`;
  document.getElementById("out-lphys").textContent = res.physics_penalties.total_l_phys.toFixed(4);
}

/* -------------------------------------------------------------------------- */
/* TAB 4: Live PyTorch Training Studio                                        */
/* -------------------------------------------------------------------------- */
function initTrainingControls() {
  const trSliders = [
    ["tr-e1", "tr-v-e1", (v) => v],
    ["tr-e2", "tr-v-e2", (v) => v],
    ["tr-e3", "tr-v-e3", (v) => v],
    ["tr-d", "tr-v-d", (v) => v],
    ["tr-mask", "tr-v-mask", (v) => Number(v).toFixed(2)],
    ["tr-alpha", "tr-v-alpha", (v) => Number(v).toFixed(2)],
    ["tr-eta", "tr-v-eta", (v) => Number(v).toFixed(2)],
  ];
  trSliders.forEach(([id, outId, fmt]) => {
    const el = document.getElementById(id);
    el.addEventListener("input", () => {
      document.getElementById(outId).textContent = fmt(el.value);
    });
  });

  document.getElementById("btn-start-train").addEventListener("click", async () => {
    const btn = document.getElementById("btn-start-train");
    btn.disabled = true;
    btn.textContent = "Training PyTorch Model...";

    const payload = {
      model_type: document.getElementById("tr-model-type").value,
      epochs_stage1: Number(document.getElementById("tr-e1").value),
      epochs_stage2: Number(document.getElementById("tr-e2").value),
      epochs_stage3: Number(document.getElementById("tr-e3").value),
      d_model: Number(document.getElementById("tr-d").value),
      mask_ratio: Number(document.getElementById("tr-mask").value),
      alpha_phys: Number(document.getElementById("tr-alpha").value),
      eta_max: Number(document.getElementById("tr-eta").value),
      use_mssm: document.getElementById("ab-mssm").checked,
      use_physics: document.getElementById("ab-phys").checked,
      use_graph: document.getElementById("ab-graph").checked,
      use_adaln: document.getElementById("ab-adaln").checked,
      use_adv: document.getElementById("ab-adv").checked,
    };

    try {
      await PhyCASTAPI.startTraining(payload);
      pollTrainingStatus();
    } catch (err) {
      btn.disabled = false;
      btn.textContent = "Start PyTorch Training";
      document.getElementById("tr-stage-label").textContent = `Error: ${err.message}`;
    }
  });
}

function pollTrainingStatus() {
  if (AppState.trainPollTimer) clearInterval(AppState.trainPollTimer);
  AppState.trainPollTimer = setInterval(async () => {
    const st = await PhyCASTAPI.getTrainingStatus();
    document.getElementById("tr-stage-label").textContent = st.stage;
    document.getElementById("tr-pct-label").textContent = `${st.progress_pct}%`;
    document.getElementById("tr-progress-fill").style.width = `${st.progress_pct}%`;

    PhyCASTCharts.renderTrainingLosses("chart-train-pre", "chart-train-e2e", st.history);
    if (st.mssm_sample) {
      PhyCASTCharts.renderMSSMRecon("chart-mssm-recon", st.mssm_sample);
    }

    if (st.metrics) {
      document.getElementById("tr-m-bss").textContent = st.metrics.bss_frost.toFixed(3);
      document.getElementById("tr-m-crpss").textContent = st.metrics.crpss_scab.toFixed(3);
      document.getElementById("tr-m-auc").textContent = st.metrics.auc_roc_frost.toFixed(3);
      document.getElementById("tr-m-ece").textContent = st.metrics.ece_frost.toFixed(3);
      document.getElementById("tr-m-params").textContent = st.metrics.params_count.toLocaleString();
      document.getElementById("tr-m-lat").textContent = `${st.metrics.inference_ms_per_orchard} ms`;
    }

    if (st.status === "completed" || st.status === "error") {
      clearInterval(AppState.trainPollTimer);
      AppState.trainPollTimer = null;
      const btn = document.getElementById("btn-start-train");
      btn.disabled = false;
      btn.textContent = "Start PyTorch Training";
      if (st.status === "error") {
        document.getElementById("tr-stage-label").textContent = `Error: ${st.error_message}`;
      }
    }
  }, 450);
}
