/**
 * Plotly.js Scientific Visualizations for PhyCAST Interactive Studio
 */

const PhyCASTCharts = {
  _baseLayout(extra = {}) {
    return {
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(6, 10, 18, 0.45)",
      font: { family: "Inter, system-ui, sans-serif", color: "#cbd5e1", size: 11 },
      margin: { l: 50, r: 22, t: 26, b: 44 },
      xaxis: {
        gridcolor: "rgba(148, 163, 184, 0.12)",
        zerolinecolor: "rgba(148, 163, 184, 0.25)",
        ...(extra.xaxis || {}),
      },
      yaxis: {
        gridcolor: "rgba(148, 163, 184, 0.12)",
        zerolinecolor: "rgba(148, 163, 184, 0.25)",
        ...(extra.yaxis || {}),
      },
      legend: {
        orientation: "h",
        y: 1.13,
        x: 0,
        bgcolor: "rgba(0,0,0,0)",
        font: { size: 10.5 },
        ...(extra.legend || {}),
      },
      hovermode: "x unified",
      ...Object.fromEntries(
        Object.entries(extra).filter(([k]) => !["xaxis", "yaxis", "legend"].includes(k))
      ),
    };
  },

  _config: { responsive: true, displayModeBar: false },

  /* ---------------- TAB 1: Tree Trajectory, GMM PDF, BME690 ---------------- */

  renderTreeTrajectory(divId, frames, treeId, currentLeadHour) {
    const hrs = frames.map((f) => f.lead_hour);
    const nwpT = frames.map((f) => f.nwp_coarse.t_c);
    const treeT = frames.map((f) => f.trees[treeId].t_c);
    const frostP = frames.map((f) => f.trees[treeId].frost_prob * 100);
    const scabP = frames.map((f) => f.trees[treeId].scab_prob * 100);
    const waterP = frames.map((f) => f.trees[treeId].water_prob * 100);
    const lethalT = frames[0].trees[treeId].lethal_frost_c;

    const traces = [
      {
        x: hrs, y: nwpT, name: "Coarse NWP T (°C)", mode: "lines",
        line: { color: "#94a3b8", width: 1.8, dash: "dot" }, yaxis: "y",
      },
      {
        x: hrs, y: treeT, name: "PhyCAST T̂ (°C)", mode: "lines",
        line: { color: "#38bdf8", width: 2.5 }, yaxis: "y",
      },
      {
        x: hrs, y: hrs.map(() => lethalT), name: `Lethal (${lethalT}°C)`, mode: "lines",
        line: { color: "#a78bfa", width: 1.3, dash: "dash" }, yaxis: "y",
      },
      {
        x: hrs, y: frostP, name: "Frost Risk (%)", mode: "lines",
        line: { color: "#818cf8", width: 2.2 }, fill: "tozeroy",
        fillcolor: "rgba(129, 140, 248, 0.10)", yaxis: "y2",
      },
      {
        x: hrs, y: scabP, name: "Scab Risk (%)", mode: "lines",
        line: { color: "#34d399", width: 2.0 }, yaxis: "y2",
      },
      {
        x: hrs, y: waterP, name: "Water Stress (%)", mode: "lines",
        line: { color: "#fb923c", width: 2.0 }, yaxis: "y2",
      },
    ];

    const layout = this._baseLayout({
      margin: { l: 48, r: 48, t: 32, b: 40 },
      xaxis: { title: "Forecast Lead Time τ (hours)", dtick: 24 },
      yaxis: { title: "Temp (°C)", side: "left" },
      yaxis2: {
        title: "Risk (%)", side: "right", overlaying: "y", range: [0, 105],
        gridcolor: "rgba(0,0,0,0)",
      },
      shapes: [
        {
          type: "line", x0: currentLeadHour, x1: currentLeadHour, y0: 0, y1: 1,
          yref: "paper", line: { color: "#fbbf24", width: 2, dash: "dot" },
        },
      ],
    });
    Plotly.react(divId, traces, layout, this._config);
  },

  renderTreeGMM(divId, gmmCurve, millsReqH) {
    const x = gmmCurve.x_hours;
    const y = gmmCurve.pdf;
    const maskX = [];
    const maskY = [];
    x.forEach((xv, idx) => {
      if (xv >= gmmCurve.pi95_low && xv <= gmmCurve.pi95_high) {
        maskX.push(xv);
        maskY.push(y[idx]);
      }
    });

    const traces = [
      {
        x: maskX, y: maskY, name: "95% Prediction Interval", mode: "lines",
        line: { width: 0 }, fill: "tozeroy", fillcolor: "rgba(52, 211, 153, 0.25)",
        hoverinfo: "skip",
      },
      {
        x, y, name: "GMM Density p(y_scab)", mode: "lines",
        line: { color: "#34d399", width: 2.5 },
      },
    ];

    const layout = this._baseLayout({
      margin: { l: 42, r: 14, t: 18, b: 36 },
      xaxis: { title: "Leaf Wetness Duration (h)", range: [0, 24], dtick: 6 },
      yaxis: { title: "Density", showticklabels: false },
      legend: { y: 1.15, font: { size: 9.5 } },
      shapes: [
        {
          type: "line", x0: 9.0, x1: 9.0, y0: 0, y1: 1, yref: "paper",
          line: { color: "#f87171", width: 1.6, dash: "dash" },
        },
        {
          type: "line", x0: gmmCurve.median, x1: gmmCurve.median, y0: 0, y1: 1, yref: "paper",
          line: { color: "#38bdf8", width: 1.6, dash: "dot" },
        },
      ],
      annotations: [
        {
          x: 9.2, y: 0.94, yref: "paper", text: "9h Mills", showarrow: false,
          xanchor: "left", font: { size: 9.5, color: "#fca5a5" },
        },
      ],
    });
    Plotly.react(divId, traces, layout, this._config);
  },

  renderBME690History(divId, hist) {
    const traces = [
      {
        x: hist.hours, y: hist.temp_mssm_recon, name: "MSSM Reconstructed T (°C)",
        mode: "lines", line: { color: "#38bdf8", width: 2.2, dash: "dot" }, yaxis: "y",
      },
      {
        x: hist.hours, y: hist.temp_observed, name: "Observed BME690 T (°C)",
        mode: "lines+markers", line: { color: "#e2e8f0", width: 2.2 },
        marker: { size: 4.5 }, connectgaps: false, yaxis: "y",
      },
      {
        x: hist.hours, y: hist.log10_rgas_mssm_recon, name: "MSSM Recon log10(R_gas)",
        mode: "lines", line: { color: "#fb923c", width: 1.8, dash: "dot" }, yaxis: "y2",
      },
      {
        x: hist.hours, y: hist.log10_rgas_observed, name: "Observed log10(R_gas)",
        mode: "lines+markers", line: { color: "#fbbf24", width: 1.9 },
        marker: { size: 4 }, connectgaps: false, yaxis: "y2",
      },
    ];

    const shapes = (hist.dropout_indices || []).map((idx) => ({
      type: "rect",
      x0: hist.hours[idx] - 0.55,
      x1: hist.hours[idx] + 0.55,
      y0: 0, y1: 1, yref: "paper",
      fillcolor: "rgba(251, 113, 133, 0.18)",
      line: { color: "rgba(251, 113, 133, 0.5)", width: 1, dash: "dot" },
    }));

    const layout = this._baseLayout({
      margin: { l: 48, r: 52, t: 32, b: 40 },
      xaxis: { title: "Past Context Window (hours relative to issue time)" },
      yaxis: { title: "Temp (°C)" },
      yaxis2: { title: "log10(R_gas / Ω)", side: "right", overlaying: "y", gridcolor: "rgba(0,0,0,0)" },
      shapes,
    });
    Plotly.react(divId, traces, layout, this._config);
  },

  /* ---------------- TAB 2: Study Replication Charts ---------------- */

  renderLeadTimeSkill(divId, xHours, seriesMap, yTitle) {
    const palette = {
      PhyCAST:     { line: "#38bdf8", fill: "rgba(56, 189, 248, 0.18)" },
      "LSTM+MLP":  { line: "#fb923c", fill: "rgba(251, 146, 60, 0.15)" },
      "NWP-direct":{ line: "#a78bfa", fill: "rgba(167, 139, 250, 0.14)" },
      Persistence: { line: "#64748b", fill: "rgba(100, 116, 139, 0.0)" },
    };

    const traces = [];
    Object.entries(seriesMap).forEach(([name, obj]) => {
      const col = palette[name] || { line: "#e2e8f0", fill: "rgba(226,232,240,0.1)" };
      if (name !== "Persistence") {
        const upper = obj.mean.map((m, i) => m + obj.ci[i]);
        const lower = obj.mean.map((m, i) => m - obj.ci[i]);
        traces.push({
          x: [...xHours, ...[...xHours].reverse()],
          y: [...upper, ...[...lower].reverse()],
          fill: "toself", fillcolor: col.fill, line: { color: "transparent" },
          name: `${name} 95% CI`, showlegend: false, hoverinfo: "skip",
        });
      }
      traces.push({
        x: xHours, y: obj.mean, name, mode: "lines+markers",
        line: { color: col.line, width: name === "PhyCAST" ? 3 : 2, dash: name === "Persistence" ? "dash" : "solid" },
        marker: { size: name === "PhyCAST" ? 7 : 5.5 },
      });
    });

    const layout = this._baseLayout({
      xaxis: { title: "Forecast Lead Time τ (hours)", dtick: 12 },
      yaxis: { title: yTitle, range: [-0.04, 0.62] },
      shapes: [
        { type: "line", x0: 12, x1: 96, y0: 0.2, y1: 0.2, line: { color: "rgba(52,211,153,0.45)", width: 1.2, dash: "dot" } },
      ],
      annotations: [
        { x: 95, y: 0.215, text: "Operational Skill > 0.20", showarrow: false, xanchor: "right", font: { size: 10, color: "#34d399" } },
      ],
    });
    Plotly.react(divId, traces, layout, this._config);
  },

  renderAblationChart(divId, ablationRows) {
    const variants = ablationRows.map((r) => r.variant);
    const traces = [
      {
        x: variants, y: ablationRows.map((r) => r.bss_frost), name: "BSS_frost",
        type: "bar", marker: { color: "#38bdf8" },
        text: ablationRows.map((r) => r.bss_frost.toFixed(3)), textposition: "outside",
      },
      {
        x: variants, y: ablationRows.map((r) => r.crpss_scab), name: "CRPSS_scab",
        type: "bar", marker: { color: "#34d399" },
        text: ablationRows.map((r) => r.crpss_scab.toFixed(3)), textposition: "outside",
      },
      {
        x: variants, y: ablationRows.map((r) => r.ece_frost), name: "ECE_frost (lower=better)",
        type: "scatter", mode: "lines+markers", yaxis: "y2",
        line: { color: "#fb7185", width: 2.5 }, marker: { size: 7.5 },
      },
    ];
    const layout = this._baseLayout({
      barmode: "group",
      margin: { l: 48, r: 48, t: 34, b: 74 },
      xaxis: { tickangle: -18 },
      yaxis: { title: "Skill Score (BSS / CRPSS)", range: [0, 0.46] },
      yaxis2: { title: "ECE (Frost)", side: "right", overlaying: "y", range: [0, 0.16], gridcolor: "rgba(0,0,0,0)" },
    });
    Plotly.react(divId, traces, layout, this._config);
  },

  renderCrossSpeciesLSO(divId, lso) {
    const labels = lso.species.map((s, i) => `${s} (${lso.tree_counts[i]})`);
    const makeBar = (name, obj, color) => ({
      x: labels,
      y: obj.mean,
      error_y: { type: "data", array: obj.std, visible: true, color: "#cbd5e1", thickness: 1.3 },
      name,
      type: "bar",
      marker: { color },
      text: obj.mean.map((v) => v.toFixed(3)),
      textposition: "outside",
    });

    const traces = [
      makeBar("LSTM+MLP", lso["LSTM+MLP"], "#fb923c"),
      makeBar("PhyCAST w/o L_adv", lso["PhyCAST w/o L_adv"], "#a78bfa"),
      makeBar("PhyCAST (Full)", lso["PhyCAST (full)"], "#38bdf8"),
    ];

    const layout = this._baseLayout({
      barmode: "group",
      yaxis: { title: "Held-Out Species BSS_frost", range: [0, 0.44] },
      annotations: [
        {
          x: labels[4], y: 0.34, text: "+0.175 vs LSTM<br>(only 2 trees)",
          showarrow: true, arrowhead: 2, arrowcolor: "#34d399",
          font: { size: 10, color: "#34d399" }, ay: -28,
        },
      ],
    });
    Plotly.react(divId, traces, layout, this._config);
  },

  renderReliabilityDiagram(divId, rel) {
    const x = rel.bin_centers;
    const traces = [
      {
        x: [0, 1], y: [0, 1], name: "Perfect Calibration", mode: "lines",
        line: { color: "#94a3b8", width: 1.8, dash: "dash" },
      },
      {
        x, y: rel.PhyCAST.obs_freq, name: `PhyCAST (ECE=${rel.PhyCAST.ece})`,
        mode: "lines+markers", line: { color: "#38bdf8", width: 3 }, marker: { size: 7.5 },
      },
      {
        x, y: rel["LSTM+MLP"].obs_freq, name: `LSTM+MLP (ECE=${rel["LSTM+MLP"].ece})`,
        mode: "lines+markers", line: { color: "#fb923c", width: 2 }, marker: { size: 6 },
      },
      {
        x, y: rel["NWP-direct"].obs_freq, name: `NWP-direct (ECE=${rel["NWP-direct"].ece})`,
        mode: "lines+markers", line: { color: "#a78bfa", width: 1.8 }, marker: { size: 5.5 },
      },
      {
        x, y: rel.Persistence.obs_freq, name: `Persistence (ECE=${rel.Persistence.ece})`,
        mode: "lines+markers", line: { color: "#fb7185", width: 1.6, dash: "dot" }, marker: { size: 5 },
      },
    ];
    const layout = this._baseLayout({
      xaxis: { title: "Forecast Frost Probability (48 h Lead Time)", range: [0, 1] },
      yaxis: { title: "Observed Frost Frequency", range: [0, 1] },
    });
    Plotly.react(divId, traces, layout, this._config);
  },

  renderCaseStudy(divId, cs) {
    const traces = [
      {
        x: cs.hours, y: cs.nwp_coarse_t_c, name: "Coarse NWP T₂ₘ (+1.2°C min)",
        mode: "lines", line: { color: "#94a3b8", width: 2, dash: "dot" }, yaxis: "y",
      },
      {
        x: cs.hours, y: cs.phycast_downscaled_t_c, name: "PhyCAST Downscaled T̂ (-2.8°C min)",
        mode: "lines", line: { color: "#38bdf8", width: 2.8 }, yaxis: "y",
      },
      {
        x: cs.hours, y: cs.observed_canopy_t_c, name: "Observed Canopy T",
        mode: "markers", marker: { color: "#e2e8f0", size: 5 }, yaxis: "y",
      },
      {
        x: cs.hours, y: cs.phycast_frost_prob.map((p) => p * 100), name: "PhyCAST Frost Prob (%)",
        mode: "lines", line: { color: "#a78bfa", width: 2.3 }, fill: "tozeroy",
        fillcolor: "rgba(167, 139, 250, 0.16)", yaxis: "y2",
      },
    ];
    const layout = this._baseLayout({
      margin: { l: 48, r: 52, t: 32, b: 42 },
      xaxis: { title: "Hours from 20 Nov 2025 00:00 UTC", dtick: 12 },
      yaxis: { title: "Temperature (°C)" },
      yaxis2: { title: "Frost Probability (%)", side: "right", overlaying: "y", range: [0, 105], gridcolor: "rgba(0,0,0,0)" },
      shapes: [
        { type: "line", x0: 0, x1: 96, y0: 0, y1: 0, line: { color: "rgba(248,113,113,0.5)", width: 1.2, dash: "dash" } },
      ],
      annotations: [
        {
          x: 48, y: 83, yref: "y2", text: "48h Early Warning: p=0.83<br>(70% bud kill confirmed)",
          showarrow: true, arrowhead: 2, arrowcolor: "#fbbf24", font: { size: 10, color: "#fde68a" }, ax: 45, ay: -24,
        },
      ],
    });
    Plotly.react(divId, traces, layout, this._config);
  },

  /* ---------------- TAB 3: Sensitivity & Vertical Contours ---------------- */

  renderSensitivity(divId, driverObj) {
    const x = driverObj.x;
    const heads = [
      ["Frost Risk", driverObj.frost, "#38bdf8", "rgba(56, 189, 248, 0.16)"],
      ["Apple Scab Risk", driverObj.scab, "#34d399", "rgba(52, 211, 153, 0.16)"],
      ["Water Stress Risk", driverObj.water, "#fb923c", "rgba(251, 146, 60, 0.16)"],
    ];
    const traces = [];
    heads.forEach(([label, obj, col, fill]) => {
      const upper = obj.mean.map((m, i) => Math.min(1, m + obj.ci[i]));
      const lower = obj.mean.map((m, i) => Math.max(0, m - obj.ci[i]));
      traces.push({
        x: [...x, ...[...x].reverse()],
        y: [...upper, ...[...lower].reverse()],
        fill: "toself", fillcolor: fill, line: { color: "transparent" },
        showlegend: false, hoverinfo: "skip",
      });
      traces.push({
        x, y: obj.mean, name: label, mode: "lines+markers",
        line: { color: col, width: 2.8 }, marker: { size: 4.5 },
      });
    });

    const layout = this._baseLayout({
      xaxis: { title: `${driverObj.title} (${driverObj.unit})` },
      yaxis: { title: "Predicted Risk Probability", range: [0, 1.02] },
    });
    Plotly.react(divId, traces, layout, this._config);
  },

  renderVerticalContours(tempDiv, rhDiv, data) {
    const labelSlot = data.time_of_day.charAt(0).toUpperCase() + data.time_of_day.slice(1);
    const labelReg = data.weather_regime.charAt(0).toUpperCase() + data.weather_regime.slice(1);

    Plotly.react(
      tempDiv,
      [{
        type: "contour",
        x: data.x_m,
        y: data.z_m,
        z: data.temperature_c,
        colorscale: "Turbo",
        contours: { coloring: "heatmap", showlabels: true, labelfont: { size: 10, color: "#fff" } },
        colorbar: { title: "T (°C)", thickness: 14 },
      }],
      this._baseLayout({
        title: { text: `Canopy Temperature — ${labelReg} (${labelSlot}) | ΔT = ${data.temp_span_c}°C`, font: { size: 12.5, color: "#f1f5f9" } },
        margin: { l: 50, r: 24, t: 38, b: 44 },
        xaxis: { title: "Orchard Horizontal Span x (m)" },
        yaxis: { title: "Canopy Height z (m)" },
      }),
      this._config
    );

    Plotly.react(
      rhDiv,
      [{
        type: "contour",
        x: data.x_m,
        y: data.z_m,
        z: data.relative_humidity_pct,
        colorscale: "YlGnBu",
        contours: { coloring: "heatmap", showlabels: true, labelfont: { size: 10, color: "#0f172a" } },
        colorbar: { title: "RH (%)", thickness: 14 },
      }],
      this._baseLayout({
        title: { text: `Canopy Relative Humidity — ${labelReg} (${labelSlot}) | ΔRH = ${data.rh_span_pct}%`, font: { size: 12.5, color: "#f1f5f9" } },
        margin: { l: 50, r: 24, t: 38, b: 44 },
        xaxis: { title: "Orchard Horizontal Span x (m)" },
        yaxis: { title: "Canopy Height z (m)" },
      }),
      this._config
    );
  },

  /* ---------------- TAB 4: PyTorch Training & Telemetry Charts ---------------- */

  renderTrainingLosses(preDiv, e2eDiv, history) {
    const preTraces = [];
    if (history.stage1_epoch && history.stage1_epoch.length) {
      preTraces.push({
        x: history.stage1_epoch, y: history.stage1_mssm_loss,
        name: "Stage 1: L_MSSM (MAE)", mode: "lines+markers", line: { color: "#38bdf8", width: 2.3 }, marker: { size: 4 },
      });
    }
    if (history.stage2_epoch && history.stage2_epoch.length) {
      preTraces.push({
        x: history.stage2_epoch, y: history.stage2_fno_recon,
        name: "Stage 2: FNO Recon MSE", mode: "lines+markers", line: { color: "#34d399", width: 2.3 }, marker: { size: 4 },
      });
      preTraces.push({
        x: history.stage2_epoch, y: history.stage2_phys_loss,
        name: "Stage 2: L_phys Penalty", mode: "lines+markers", line: { color: "#fbbf24", width: 2 }, marker: { size: 4 },
      });
    }
    Plotly.react(
      preDiv,
      preTraces.length ? preTraces : [{ x: [0], y: [0], name: "Click Start Training", mode: "markers" }],
      this._baseLayout({ xaxis: { title: "Epoch" }, yaxis: { title: "Loss" } }),
      this._config
    );

    const e2eTraces = [];
    if (history.stage3_epoch && history.stage3_epoch.length) {
      e2eTraces.push({
        x: history.stage3_epoch, y: history.stage3_total_loss,
        name: "Total L_total", mode: "lines+markers", line: { color: "#38bdf8", width: 2.5 }, marker: { size: 4 },
      });
      e2eTraces.push({
        x: history.stage3_epoch, y: history.stage3_task_loss,
        name: "L_task (Frost+Water+GMM)", mode: "lines", line: { color: "#34d399", width: 2 },
      });
      if (history.stage3_adv_loss && history.stage3_adv_loss.length) {
        e2eTraces.push({
          x: history.stage3_epoch, y: history.stage3_adv_loss,
          name: "L_adv (Species GRL)", mode: "lines", line: { color: "#fb7185", width: 1.9 },
        });
      }
      if (history.stage3_grl_eta && history.stage3_grl_eta.length) {
        e2eTraces.push({
          x: history.stage3_epoch, y: history.stage3_grl_eta,
          name: "GRL Strength η(q)", mode: "lines", yaxis: "y2",
          line: { color: "#a78bfa", width: 2, dash: "dot" },
        });
      }
    }
    Plotly.react(
      e2eDiv,
      e2eTraces.length ? e2eTraces : [{ x: [0], y: [0], name: "Awaiting Stage 3", mode: "markers" }],
      this._baseLayout({
        margin: { l: 48, r: 48, t: 30, b: 40 },
        xaxis: { title: "Stage 3 Epoch" },
        yaxis: { title: "Loss" },
        yaxis2: { title: "GRL η(q)", side: "right", overlaying: "y", gridcolor: "rgba(0,0,0,0)" },
      }),
      this._config
    );
  },

  renderMSSMRecon(divId, sample) {
    if (!sample) {
      Plotly.react(divId, [{ x: [1], y: [0], mode: "markers", name: "Run PhyCAST training to inspect MSSM" }],
        this._baseLayout({ xaxis: { title: "Time Step" }, yaxis: { title: "Value" } }), this._config);
      return;
    }
    const maskedStepsT = sample.steps.filter((_, i) => sample.temp_masked[i]);
    const maskedValsT = sample.temp_recon.filter((_, i) => sample.temp_masked[i]);

    const traces = [
      { x: sample.steps, y: sample.temp_orig, name: "True T (°C)", mode: "lines+markers", line: { color: "#e2e8f0", width: 2 }, yaxis: "y" },
      { x: sample.steps, y: sample.temp_recon, name: "MSSM Recon T (°C)", mode: "lines", line: { color: "#38bdf8", width: 2, dash: "dot" }, yaxis: "y" },
      { x: maskedStepsT, y: maskedValsT, name: "Masked T Tokens", mode: "markers", marker: { color: "#fb7185", size: 9, symbol: "x" }, yaxis: "y" },
      { x: sample.steps, y: sample.rgas_orig, name: "True log10(R_gas)", mode: "lines", line: { color: "#fbbf24", width: 1.8 }, yaxis: "y2" },
      { x: sample.steps, y: sample.rgas_recon, name: "MSSM Recon log10(R_gas)", mode: "lines", line: { color: "#fb923c", width: 1.8, dash: "dot" }, yaxis: "y2" },
    ];
    Plotly.react(
      divId,
      traces,
      this._baseLayout({
        margin: { l: 48, r: 52, t: 32, b: 40 },
        xaxis: { title: "Sensor History Step (h)" },
        yaxis: { title: "Temp (°C)" },
        yaxis2: { title: "log10(R_gas)", side: "right", overlaying: "y", gridcolor: "rgba(0,0,0,0)" },
      }),
      this._config
    );
  },

  renderTelemetryChart(divId, telemetry) {
    const lat = telemetry.latency_ms;
    const labels = ["MSSM Encoder<br>(45K params)", "2D FNO Downscaling<br>(1.12M params)", "Graph Transformer<br>(2.34M params)", "Risk Heads<br>(Bernoulli+GMM)"];
    const values = [lat.mssm_encoder, lat.fno_downscaling, lat.graph_transformer, lat.risk_heads];
    const colors = ["#38bdf8", "#34d399", "#a78bfa", "#fbbf24"];

    Plotly.react(
      divId,
      [{
        type: "bar",
        x: values,
        y: labels,
        orientation: "h",
        marker: { color: colors },
        text: values.map((v) => `${v.toFixed(1)} ms`),
        textposition: "outside",
      }],
      this._baseLayout({
        margin: { l: 135, r: 50, t: 28, b: 40 },
        xaxis: { title: "RTX 4090 GPU Inference Latency (ms) — Total: 115.5 ms", range: [0, 98] },
        yaxis: { autorange: "reversed" },
      }),
      this._config
    );
  },
};
