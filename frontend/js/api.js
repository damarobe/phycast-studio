/**
 * REST API Client for PhyCAST FastAPI Backend
 */
const PhyCASTAPI = {
  async _fetchJson(url, options = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
    if (!res.ok) {
      const text = await res.text();
      throw new Error(`API ${res.status}: ${text}`);
    }
    return res.json();
  },

  health() {
    return this._fetchJson("/api/health");
  },

  getGeometry() {
    return this._fetchJson("/api/orchard/geometry");
  },

  simulateForecast(payload) {
    return this._fetchJson("/api/simulate/forecast", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  computeGMMCurve(weights, means, stds) {
    return this._fetchJson("/api/simulate/gmm", {
      method: "POST",
      body: JSON.stringify({ weights, means, stds }),
    });
  },

  getStudyReplication() {
    return this._fetchJson("/api/study/replication");
  },

  getSensitivity() {
    return this._fetchJson("/api/physics/sensitivity");
  },

  getVerticalContours(regime, timeOfDay) {
    const q = new URLSearchParams({ regime, time_of_day: timeOfDay });
    return this._fetchJson(`/api/physics/vertical?${q.toString()}`);
  },

  evaluateThermodynamics(payload) {
    return this._fetchJson("/api/physics/thermodynamics", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  startTraining(payload) {
    return this._fetchJson("/api/train/start", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  getTrainingStatus() {
    return this._fetchJson("/api/train/status");
  },
};
