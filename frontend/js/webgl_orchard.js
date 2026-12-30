/**
 * Pure WebGL GPU-Accelerated 3D Orchard Digital Twin Renderer
 *
 * Renders:
 *  - ~15,750 GPU volumetric 3D canopy point clouds with real-time vertex-shader wind sway
 *  - 15 procedural recursive 3D tree skeletons (trunks, scaffold limbs, branches)
 *  - 2 deg SE DEM terrain wireframe + Northern deciduous shelterbelt point cloud
 *  - Central BME690 mast, LWS-1 wetness sensor, and NE S2120 weather station
 *  - Animated wind-directed graph attention edges (WindAlign Eq. 10-11) with moving advection pulses
 *  - Interactive orbit/zoom/pan camera, 3D click-to-select tree picking, and synced 2D HUD overlay
 */

class OrchardWebGLRenderer {
  constructor(glCanvas, hudCanvas, onTreeSelect) {
    this.glCanvas = glCanvas;
    this.hudCanvas = hudCanvas;
    this.hudCtx = hudCanvas.getContext("2d");
    this.onTreeSelect = onTreeSelect;

    this.gl = glCanvas.getContext("webgl", { antialias: true, alpha: true });
    if (!this.gl) {
      console.error("WebGL not supported");
      return;
    }

    // Camera orbit parameters (spherical around target)
    this.cam = {
      yaw: 0.62,
      pitch: 0.48,
      dist: 22.5,
      target: [0.0, 1.4, 0.0],
    };

    // Visualization options
    this.options = {
      showPointCloud: true,
      showSkeleton: true,
      showWindGraph: true,
      showTerrain: true,
      showLabels: true,
      showShelterbelt: true,
      colorMode: "frost",
    };

    this.selectedTreeId = 13; // Default: T14 Apricot
    this.geometry = null;
    this.currentFrame = null;
    this.treeColors = new Float32Array(15 * 3);
    this.windVec = [1.0, 0.5]; // (world_x=u, world_z=-v)

    // Pointer interaction state
    this.dragState = { active: false, button: 0, lastX: 0, lastY: 0, moved: false };
    this._mvp = new Float32Array(16);
    this._proj = new Float32Array(16);
    this._view = new Float32Array(16);

    this._initShaders();
    this._bindEvents();
    this._resize();
    window.addEventListener("resize", () => this._resize());

    this._startTime = performance.now();
    this._animate();
  }

  /* ------------------------------------------------------------------ */
  /* Matrix Math Utilities (Column-Major for WebGL)                     */
  /* ------------------------------------------------------------------ */
  static mat4Perspective(fovRad, aspect, near, far) {
    const f = 1.0 / Math.tan(fovRad / 2);
    const nf = 1 / (near - far);
    return new Float32Array([
      f / aspect, 0, 0, 0,
      0, f, 0, 0,
      0, 0, (far + near) * nf, -1,
      0, 0, 2 * far * near * nf, 0,
    ]);
  }

  static mat4LookAt(eye, target, up) {
    let zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
    let len = Math.hypot(zx, zy, zz) || 1;
    zx /= len; zy /= len; zz /= len;

    let xx = up[1] * zz - up[2] * zy;
    let xy = up[2] * zx - up[0] * zz;
    let xz = up[0] * zy - up[1] * zx;
    len = Math.hypot(xx, xy, xz) || 1;
    xx /= len; xy /= len; xz /= len;

    const yx = zy * xz - zz * xy;
    const yy = zz * xx - zx * xz;
    const yz = zx * xy - zy * xx;

    return new Float32Array([
      xx, yx, zx, 0,
      xy, yy, zy, 0,
      xz, yz, zz, 0,
      -(xx * eye[0] + xy * eye[1] + xz * eye[2]),
      -(yx * eye[0] + yy * eye[1] + yz * eye[2]),
      -(zx * eye[0] + zy * eye[1] + zz * eye[2]),
      1,
    ]);
  }

  static mat4Mul(a, b) {
    const out = new Float32Array(16);
    for (let col = 0; col < 4; col++) {
      for (let row = 0; row < 4; row++) {
        out[col * 4 + row] =
          a[0 * 4 + row] * b[col * 4 + 0] +
          a[1 * 4 + row] * b[col * 4 + 1] +
          a[2 * 4 + row] * b[col * 4 + 2] +
          a[3 * 4 + row] * b[col * 4 + 3];
      }
    }
    return out;
  }

  _projectPoint(p) {
    const m = this._mvp;
    const x = m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12];
    const y = m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13];
    const z = m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14];
    const w = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15];
    if (w <= 0.05) return null;
    const ndcX = x / w;
    const ndcY = y / w;
    const rect = this.glCanvas.getBoundingClientRect();
    return {
      x: (ndcX * 0.5 + 0.5) * rect.width,
      y: (-ndcY * 0.5 + 0.5) * rect.height,
      depth: z / w,
    };
  }

  /* ------------------------------------------------------------------ */
  /* Shader Compilation                                                 */
  /* ------------------------------------------------------------------ */
  _compileProgram(vsSrc, fsSrc) {
    const gl = this.gl;
    const compile = (type, src) => {
      const sh = gl.createShader(type);
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
        console.error("Shader compile error:", gl.getShaderInfoLog(sh));
      }
      return sh;
    };
    const prog = gl.createProgram();
    gl.attachShader(prog, compile(gl.VERTEX_SHADER, vsSrc));
    gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fsSrc));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      console.error("Program link error:", gl.getProgramInfoLog(prog));
    }
    return prog;
  }

  _initShaders() {
    // 1. GPU Volumetric Canopy Point Cloud Program (wind sway + risk coloring + selection glow)
    const cloudVS = `
      attribute vec3 aPos;
      attribute vec3 aMeta;      // x: heightNorm, y: radialNorm, z: phase
      attribute float aTreeId;

      uniform mat4 uMVP;
      uniform float uTime;
      uniform vec2 uWind;        // (u_east, -v_north)
      uniform vec3 uTreeColors[15];
      uniform float uSelectedId;
      uniform float uPointScale;

      varying vec3 vColor;
      varying float vAlpha;
      varying float vHighlight;

      void main() {
        int idx = int(aTreeId + 0.5);
        vec3 baseCol = vec3(0.3, 0.8, 0.5);
        for (int k = 0; k < 15; k++) {
          if (k == idx) {
            baseCol = uTreeColors[k];
          }
        }

        // Real-time GPU wind sway stronger near outer & upper crown
        float swayAmp = (0.018 + 0.024 * length(uWind)) * aMeta.x * (0.35 + 0.65 * aMeta.y);
        float wave = sin(uTime * 2.1 + aMeta.z + aPos.x * 0.45 + aPos.z * 0.45);
        vec3 pos = aPos;
        pos.x += (uWind.x * 0.045 + swayAmp * wave);
        pos.z += (uWind.y * 0.045 + swayAmp * cos(uTime * 1.8 + aMeta.z));
        pos.y += swayAmp * 0.25 * sin(uTime * 2.6 + aMeta.z);

        // Subtle vertical canopy shading (brighter sunlit crown top, deeper inner core)
        float shade = 0.72 + 0.38 * aMeta.x + 0.14 * aMeta.y;
        float isSel = step(abs(aTreeId - uSelectedId), 0.25);
        vColor = clamp(baseCol * shade + vec3(0.18) * isSel, 0.0, 1.0);
        vAlpha = 0.78 + 0.18 * isSel;
        vHighlight = isSel;

        vec4 clip = uMVP * vec4(pos, 1.0);
        gl_Position = clip;
        float dist = max(clip.w, 1.5);
        gl_PointSize = clamp((uPointScale * (1.0 + 0.28 * isSel)) / dist, 2.2, 11.5);
      }
    `;

    const cloudFS = `
      precision mediump float;
      varying vec3 vColor;
      varying float vAlpha;
      varying float vHighlight;

      void main() {
        vec2 c = gl_PointCoord - vec2(0.5);
        float r2 = dot(c, c);
        if (r2 > 0.25) discard;
        float core = exp(-r2 * 11.0);
        vec3 col = mix(vColor, vec3(1.0, 1.0, 1.0), core * (0.18 + 0.22 * vHighlight));
        float alpha = smoothstep(0.25, 0.04, r2) * vAlpha;
        gl_FragColor = vec4(col, alpha);
      }
    `;
    this.progCloud = this._compileProgram(cloudVS, cloudFS);

    // 2. Tree Skeletons Program (tapered organic lines with subtle upper sway)
    const skelVS = `
      attribute vec3 aPos;
      attribute float aRadius;
      attribute float aTreeId;

      uniform mat4 uMVP;
      uniform float uTime;
      uniform vec2 uWind;
      uniform float uSelectedId;

      varying vec3 vColor;

      void main() {
        float flex = clamp(1.0 - aRadius, 0.0, 1.0);
        vec3 pos = aPos;
        pos.x += flex * 0.025 * sin(uTime * 1.9 + aPos.y * 1.4) + flex * uWind.x * 0.015;
        pos.z += flex * 0.025 * cos(uTime * 1.7 + aPos.x) + flex * uWind.y * 0.015;

        float isSel = step(abs(aTreeId - uSelectedId), 0.25);
        vec3 bark = mix(vec3(0.46, 0.34, 0.24), vec3(0.68, 0.56, 0.43), 1.0 - aRadius);
        vColor = mix(bark, vec3(0.42, 0.92, 1.0), isSel * 0.55);

        gl_Position = uMVP * vec4(pos, 1.0);
      }
    `;
    const skelFS = `
      precision mediump float;
      varying vec3 vColor;
      void main() {
        gl_FragColor = vec4(vColor, 0.92);
      }
    `;
    this.progSkel = this._compileProgram(skelVS, skelFS);

    // 3. Simple Lines & Particles Program (Terrain DEM, Sensor Masts, Wind Graph Edges, Shelterbelt)
    const simpleVS = `
      attribute vec3 aPos;
      attribute vec4 aColor;
      attribute float aSize;

      uniform mat4 uMVP;
      varying vec4 vColor;

      void main() {
        vColor = aColor;
        vec4 clip = uMVP * vec4(aPos, 1.0);
        gl_Position = clip;
        gl_PointSize = clamp(aSize / max(clip.w, 1.5), 2.5, 16.0);
      }
    `;
    const simpleFS = `
      precision mediump float;
      uniform float uIsPoint;
      varying vec4 vColor;
      void main() {
        if (uIsPoint > 0.5) {
          vec2 c = gl_PointCoord - vec2(0.5);
          float r2 = dot(c, c);
          if (r2 > 0.25) discard;
          float soft = smoothstep(0.25, 0.02, r2);
          gl_FragColor = vec4(vColor.rgb, vColor.a * soft);
        } else {
          gl_FragColor = vColor;
        }
      }
    `;
    this.progSimple = this._compileProgram(simpleVS, simpleFS);
  }

  /* ------------------------------------------------------------------ */
  /* Data Upload to GPU Buffers                                         */
  /* ------------------------------------------------------------------ */
  setGeometry(geom) {
    this.geometry = geom;
    const gl = this.gl;

    const makeBuf = (arr) => {
      const b = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, b);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(arr), gl.STATIC_DRAW);
      return b;
    };

    // Canopy Point Cloud buffers
    this.bufCloudPos = makeBuf(geom.point_cloud.positions);
    this.bufCloudMeta = makeBuf(geom.point_cloud.meta);
    this.bufCloudTreeId = makeBuf(geom.point_cloud.tree_ids);
    this.cloudCount = geom.point_cloud.point_count;

    // Tree Skeleton buffers
    this.bufSkelPos = makeBuf(geom.skeleton.vertices);
    this.bufSkelRad = makeBuf(geom.skeleton.radii);
    this.bufSkelTreeId = makeBuf(geom.skeleton.tree_ids);
    this.skelVertCount = geom.skeleton.vertices.length / 3;

    // Terrain DEM wireframe
    const tVerts = geom.terrain_lines;
    const tCols = [];
    for (let i = 0; i < tVerts.length / 3; i++) {
      // Subtle elevation tint (higher NW brighter slate, lower SE cold-pool blue)
      const yVal = tVerts[i * 3 + 1];
      const t = Math.max(0, Math.min(1, (yVal + 0.5) / 1.0));
      tCols.push(0.14 + 0.12 * t, 0.28 + 0.14 * t, 0.44 + 0.08 * (1 - t), 0.42);
    }
    this.bufTerrainPos = makeBuf(tVerts);
    this.bufTerrainCol = makeBuf(tCols);
    this.terrainVertCount = tVerts.length / 3;

    // Northern Shelterbelt point cloud
    const sbPos = geom.shelterbelt_points;
    const sbCount = sbPos.length / 3;
    const sbCols = [];
    const sbSizes = [];
    for (let i = 0; i < sbCount; i++) {
      sbCols.push(0.12, 0.36, 0.26, 0.48);
      sbSizes.push(55.0);
    }
    this.bufShelterPos = makeBuf(sbPos);
    this.bufShelterCol = makeBuf(sbCols);
    this.bufShelterSize = makeBuf(sbSizes);
    this.shelterCount = sbCount;

    // Sensor masts lines & beacons
    const sLinePos = [];
    const sLineCol = [];
    const sBeaconPos = [];
    const sBeaconCol = [];
    const sBeaconSize = [];
    const sensorPalette = {
      primary_sensor: [0.22, 0.85, 1.0, 1.0],
      reference_station: [1.0, 0.75, 0.15, 1.0],
      wetness_sensor: [0.20, 0.92, 0.58, 1.0],
    };
    Object.entries(geom.sensors).forEach(([key, s]) => {
      const c = sensorPalette[key] || [1, 1, 1, 1];
      sLinePos.push(...s.base_pos, ...s.top_pos);
      sLineCol.push(c[0], c[1], c[2], 0.85, c[0], c[1], c[2], 1.0);
      sBeaconPos.push(...s.top_pos);
      sBeaconCol.push(...c);
      sBeaconSize.push(key === "wetness_sensor" ? 110.0 : 155.0);
    });
    this.bufSensorLinePos = makeBuf(sLinePos);
    this.bufSensorLineCol = makeBuf(sLineCol);
    this.sensorLineCount = sLinePos.length / 3;
    this.bufSensorBeaconPos = makeBuf(sBeaconPos);
    this.bufSensorBeaconCol = makeBuf(sBeaconCol);
    this.bufSensorBeaconSize = makeBuf(sBeaconSize);
    this.sensorBeaconCount = sBeaconPos.length / 3;

    // Dynamic buffers for wind graph edges and advection pulses
    this.bufEdgePos = gl.createBuffer();
    this.bufEdgeCol = gl.createBuffer();
    this.edgeVertCount = 0;
    this.bufPulsePos = gl.createBuffer();
    this.bufPulseCol = gl.createBuffer();
    this.bufPulseSize = gl.createBuffer();
    this.pulseCount = 0;

    // Initialize default species colors
    geom.trees.forEach((t, i) => {
      this.treeColors[i * 3 + 0] = t.species_color[0];
      this.treeColors[i * 3 + 1] = t.species_color[1];
      this.treeColors[i * 3 + 2] = t.species_color[2];
    });
  }

  /* ------------------------------------------------------------------ */
  /* Frame Update & Dynamic Color Mapping                               */
  /* ------------------------------------------------------------------ */
  setFrame(frame) {
    this.currentFrame = frame;
    if (!frame || !this.geometry) return;
    this.windVec = [frame.nwp_coarse.wind_u_ms, -frame.nwp_coarse.wind_v_ms];
    this._updateTreeColors();
    this._updateGraphEdges();
  }

  setColorMode(mode) {
    this.options.colorMode = mode;
    this._updateTreeColors();
  }

  setSelectedTree(treeId) {
    this.selectedTreeId = treeId;
  }

  setCameraPreset(preset) {
    if (preset === "iso") {
      this.cam = { yaw: 0.62, pitch: 0.48, dist: 22.5, target: [0.0, 1.4, 0.0] };
    } else if (preset === "top") {
      this.cam = { yaw: 0.01, pitch: 1.42, dist: 23.0, target: [0.0, 0.5, 0.0] };
    } else if (preset === "slope") {
      this.cam = { yaw: -1.18, pitch: 0.24, dist: 20.0, target: [1.5, 1.3, 0.5] };
    } else if (preset === "mast") {
      this.cam = { yaw: 0.85, pitch: 0.34, dist: 9.5, target: [0.0, 1.7, 0.0] };
    }
  }

  static _lerpRGB(a, b, t) {
    const c = Math.max(0, Math.min(1, t));
    return [a[0] + (b[0] - a[0]) * c, a[1] + (b[1] - a[1]) * c, a[2] + (b[2] - a[2]) * c];
  }

  static _colorRampRisk(val, kind) {
    const v = Math.max(0, Math.min(1, val));
    if (kind === "frost") {
      // Safe emerald -> cool cyan -> electric frost violet/ice-blue
      return v < 0.5
        ? OrchardWebGLRenderer._lerpRGB([0.13, 0.72, 0.52], [0.22, 0.74, 0.97], v * 2)
        : OrchardWebGLRenderer._lerpRGB([0.22, 0.74, 0.97], [0.68, 0.38, 1.0], (v - 0.5) * 2);
    }
    if (kind === "scab") {
      // Healthy green -> amber warning -> crimson infection
      return v < 0.5
        ? OrchardWebGLRenderer._lerpRGB([0.13, 0.76, 0.48], [0.98, 0.75, 0.14], v * 2)
        : OrchardWebGLRenderer._lerpRGB([0.98, 0.75, 0.14], [0.94, 0.25, 0.28], (v - 0.5) * 2);
    }
    if (kind === "water") {
      // Hydrated teal -> golden stress -> deep coral drought
      return v < 0.5
        ? OrchardWebGLRenderer._lerpRGB([0.12, 0.75, 0.68], [0.98, 0.65, 0.18], v * 2)
        : OrchardWebGLRenderer._lerpRGB([0.98, 0.65, 0.18], [0.95, 0.22, 0.35], (v - 0.5) * 2);
    }
    // Temperature (-6 C to +32 C)
    const tn = Math.max(0, Math.min(1, (val + 6.0) / 38.0));
    if (tn < 0.35) return OrchardWebGLRenderer._lerpRGB([0.36, 0.52, 1.0], [0.18, 0.85, 0.95], tn / 0.35);
    if (tn < 0.65) return OrchardWebGLRenderer._lerpRGB([0.18, 0.85, 0.95], [0.96, 0.78, 0.22], (tn - 0.35) / 0.30);
    return OrchardWebGLRenderer._lerpRGB([0.96, 0.78, 0.22], [0.96, 0.26, 0.22], (tn - 0.65) / 0.35);
  }

  _updateTreeColors() {
    if (!this.geometry) return;
    const mode = this.options.colorMode;
    this.geometry.trees.forEach((gt, i) => {
      let rgb = gt.species_color;
      if (this.currentFrame && mode !== "species") {
        const ts = this.currentFrame.trees[i];
        if (mode === "frost") rgb = OrchardWebGLRenderer._colorRampRisk(ts.frost_prob, "frost");
        else if (mode === "scab") rgb = OrchardWebGLRenderer._colorRampRisk(ts.scab_prob, "scab");
        else if (mode === "water") rgb = OrchardWebGLRenderer._colorRampRisk(ts.water_prob, "water");
        else if (mode === "temp") rgb = OrchardWebGLRenderer._colorRampRisk(ts.t_c, "temp");
      }
      this.treeColors[i * 3 + 0] = rgb[0];
      this.treeColors[i * 3 + 1] = rgb[1];
      this.treeColors[i * 3 + 2] = rgb[2];
    });
  }

  _updateGraphEdges() {
    if (!this.geometry || !this.currentFrame) return;
    const gl = this.gl;
    const pos = [];
    const col = [];
    this._cachedEdges = this.currentFrame.graph_edges || [];

    this._cachedEdges.forEach((e) => {
      const p0 = this.geometry.trees[e.source].canopy_center;
      const p1 = this.geometry.trees[e.target].canopy_center;
      const alpha = Math.min(0.85, 0.20 + e.weight * 0.85);
      pos.push(p0[0], p0[1], p0[2], p1[0], p1[1], p1[2]);
      // Gradient upwind (teal) -> downwind (bright cyan)
      col.push(0.15, 0.82, 0.72, alpha * 0.6, 0.22, 0.85, 1.0, alpha);
    });

    gl.bindBuffer(gl.ARRAY_BUFFER, this.bufEdgePos);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(pos), gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.bufEdgeCol);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(col), gl.DYNAMIC_DRAW);
    this.edgeVertCount = pos.length / 3;
  }

  _updateAdvectionPulses(tSec) {
    if (!this.geometry || !this._cachedEdges || this._cachedEdges.length === 0) {
      this.pulseCount = 0;
      return;
    }
    const gl = this.gl;
    const pPos = [];
    const pCol = [];
    const pSize = [];

    this._cachedEdges.forEach((e, idx) => {
      const p0 = this.geometry.trees[e.source].canopy_center;
      const p1 = this.geometry.trees[e.target].canopy_center;
      const speed = 0.42 + e.weight * 0.65;
      const u = (tSec * speed + idx * 0.23) % 1.0;
      pPos.push(
        p0[0] + (p1[0] - p0[0]) * u,
        p0[1] + (p1[1] - p0[1]) * u,
        p0[2] + (p1[2] - p0[2]) * u
      );
      pCol.push(0.45, 0.96, 1.0, Math.min(1.0, 0.45 + e.weight));
      pSize.push(95.0 + e.weight * 60.0);
    });

    gl.bindBuffer(gl.ARRAY_BUFFER, this.bufPulsePos);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(pPos), gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.bufPulseCol);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(pCol), gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.bufPulseSize);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(pSize), gl.DYNAMIC_DRAW);
    this.pulseCount = pPos.length / 3;
  }

  /* ------------------------------------------------------------------ */
  /* Render Loop                                                        */
  /* ------------------------------------------------------------------ */
  _resize() {
    const rect = this.glCanvas.parentElement.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(rect.width * dpr));
    const h = Math.max(1, Math.floor(rect.height * dpr));
    if (this.glCanvas.width !== w || this.glCanvas.height !== h) {
      this.glCanvas.width = w;
      this.glCanvas.height = h;
      this.hudCanvas.width = w;
      this.hudCanvas.height = h;
      this.gl.viewport(0, 0, w, h);
    }
  }

  _bindAttr(prog, name, buf, size) {
    const gl = this.gl;
    const loc = gl.getAttribLocation(prog, name);
    if (loc < 0) return;
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0);
  }

  _drawSimple(mode, posBuf, colBuf, sizeBuf, count, isPoint) {
    if (!count) return;
    const gl = this.gl;
    gl.useProgram(this.progSimple);
    gl.uniformMatrix4fv(gl.getUniformLocation(this.progSimple, "uMVP"), false, this._mvp);
    gl.uniform1f(gl.getUniformLocation(this.progSimple, "uIsPoint"), isPoint ? 1.0 : 0.0);
    this._bindAttr(this.progSimple, "aPos", posBuf, 3);
    this._bindAttr(this.progSimple, "aColor", colBuf, 4);
    const sizeLoc = gl.getAttribLocation(this.progSimple, "aSize");
    if (sizeLoc >= 0) {
      if (sizeBuf) {
        gl.bindBuffer(gl.ARRAY_BUFFER, sizeBuf);
        gl.enableVertexAttribArray(sizeLoc);
        gl.vertexAttribPointer(sizeLoc, 1, gl.FLOAT, false, 0, 0);
      } else {
        gl.disableVertexAttribArray(sizeLoc);
        gl.vertexAttrib1f(sizeLoc, 4.0);
      }
    }
    gl.drawArrays(mode, 0, count);
  }

  _render(tSec) {
    const gl = this.gl;
    if (!gl || !this.geometry) return;

    this._resize();
    gl.clearColor(0.02, 0.035, 0.075, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

    // Camera matrices
    const aspect = this.glCanvas.width / Math.max(1, this.glCanvas.height);
    const eye = [
      this.cam.target[0] + this.cam.dist * Math.cos(this.cam.pitch) * Math.sin(this.cam.yaw),
      this.cam.target[1] + this.cam.dist * Math.sin(this.cam.pitch),
      this.cam.target[2] + this.cam.dist * Math.cos(this.cam.pitch) * Math.cos(this.cam.yaw),
    ];
    this._proj = OrchardWebGLRenderer.mat4Perspective(Math.PI / 4, aspect, 0.2, 120.0);
    this._view = OrchardWebGLRenderer.mat4LookAt(eye, this.cam.target, [0, 1, 0]);
    this._mvp = OrchardWebGLRenderer.mat4Mul(this._proj, this._view);

    // 1. DEM Terrain Wireframe
    if (this.options.showTerrain) {
      this._drawSimple(gl.LINES, this.bufTerrainPos, this.bufTerrainCol, null, this.terrainVertCount, false);
    }

    // 2. Northern Shelterbelt Point Cloud
    if (this.options.showShelterbelt) {
      this._drawSimple(gl.POINTS, this.bufShelterPos, this.bufShelterCol, this.bufShelterSize, this.shelterCount, true);
    }

    // 3. Sensor Masts & Beacons
    this._drawSimple(gl.LINES, this.bufSensorLinePos, this.bufSensorLineCol, null, this.sensorLineCount, false);
    this._drawSimple(gl.POINTS, this.bufSensorBeaconPos, this.bufSensorBeaconCol, this.bufSensorBeaconSize, this.sensorBeaconCount, true);

    // 4. Procedural 3D Tree Skeletons
    if (this.options.showSkeleton) {
      gl.useProgram(this.progSkel);
      gl.uniformMatrix4fv(gl.getUniformLocation(this.progSkel, "uMVP"), false, this._mvp);
      gl.uniform1f(gl.getUniformLocation(this.progSkel, "uTime"), tSec);
      gl.uniform2fv(gl.getUniformLocation(this.progSkel, "uWind"), this.windVec);
      gl.uniform1f(gl.getUniformLocation(this.progSkel, "uSelectedId"), this.selectedTreeId);
      this._bindAttr(this.progSkel, "aPos", this.bufSkelPos, 3);
      this._bindAttr(this.progSkel, "aRadius", this.bufSkelRad, 1);
      this._bindAttr(this.progSkel, "aTreeId", this.bufSkelTreeId, 1);
      gl.drawArrays(gl.LINES, 0, this.skelVertCount);
    }

    // 5. Wind-Directed Graph Attention Edges + Animated Advection Particles
    if (this.options.showWindGraph && this.edgeVertCount > 0) {
      this._drawSimple(gl.LINES, this.bufEdgePos, this.bufEdgeCol, null, this.edgeVertCount, false);
      this._updateAdvectionPulses(tSec);
      if (this.pulseCount > 0) {
        gl.depthMask(false);
        this._drawSimple(gl.POINTS, this.bufPulsePos, this.bufPulseCol, this.bufPulseSize, this.pulseCount, true);
        gl.depthMask(true);
      }
    }

    // 6. GPU Volumetric Canopy Point Clouds
    if (this.options.showPointCloud) {
      gl.depthMask(false);
      gl.useProgram(this.progCloud);
      gl.uniformMatrix4fv(gl.getUniformLocation(this.progCloud, "uMVP"), false, this._mvp);
      gl.uniform1f(gl.getUniformLocation(this.progCloud, "uTime"), tSec);
      gl.uniform2fv(gl.getUniformLocation(this.progCloud, "uWind"), this.windVec);
      gl.uniform3fv(gl.getUniformLocation(this.progCloud, "uTreeColors"), this.treeColors);
      gl.uniform1f(gl.getUniformLocation(this.progCloud, "uSelectedId"), this.selectedTreeId);
      gl.uniform1f(gl.getUniformLocation(this.progCloud, "uPointScale"), 102.0);

      this._bindAttr(this.progCloud, "aPos", this.bufCloudPos, 3);
      this._bindAttr(this.progCloud, "aMeta", this.bufCloudMeta, 3);
      this._bindAttr(this.progCloud, "aTreeId", this.bufCloudTreeId, 1);
      gl.drawArrays(gl.POINTS, 0, this.cloudCount);
      gl.depthMask(true);
    }

    // 7. 2D Synced HUD Overlay (Labels + Wind Compass)
    this._renderHUD();
  }

  _renderHUD() {
    const ctx = this.hudCtx;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = this.glCanvas.getBoundingClientRect();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, rect.width, rect.height);

    if (!this.geometry) return;

    // Draw floating tree & sensor tags
    if (this.options.showLabels) {
      ctx.font = "600 10.5px Inter, sans-serif";
      ctx.textAlign = "center";

      this.geometry.trees.forEach((gt, i) => {
        const topPos = [gt.world_pos[0], gt.world_pos[1] + gt.height_m + 0.45, gt.world_pos[2]];
        const p = this._projectPoint(topPos);
        if (!p || p.x < -20 || p.x > rect.width + 20 || p.y < -20 || p.y > rect.height + 20) return;

        const isSel = i === this.selectedTreeId;
        let metricStr = gt.species;
        if (this.currentFrame) {
          const ts = this.currentFrame.trees[i];
          const m = this.options.colorMode;
          if (m === "frost") metricStr = `${Math.round(ts.frost_prob * 100)}%`;
          else if (m === "scab") metricStr = `${Math.round(ts.scab_prob * 100)}%`;
          else if (m === "water") metricStr = `${Math.round(ts.water_prob * 100)}%`;
          else if (m === "temp") metricStr = `${ts.t_c.toFixed(1)}°C`;
        }

        const label = `${gt.code} ${metricStr}`;
        const tw = ctx.measureText(label).width + 10;
        ctx.fillStyle = isSel ? "rgba(56, 189, 248, 0.92)" : "rgba(6, 10, 18, 0.72)";
        ctx.strokeStyle = isSel ? "#ffffff" : "rgba(148, 163, 184, 0.35)";
        ctx.lineWidth = isSel ? 1.5 : 1;

        ctx.beginPath();
        ctx.roundRect(p.x - tw / 2, p.y - 10, tw, 17, 5);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = isSel ? "#04121f" : "#e2e8f0";
        ctx.fillText(label, p.x, p.y + 2);
      });

      // Sensor labels
      const sensorTags = [
        ["primary_sensor", "BME690 (Central)", "#38bdf8"],
        ["reference_station", "S2120 Ref", "#fbbf24"],
      ];
      sensorTags.forEach(([key, txt, col]) => {
        const s = this.geometry.sensors[key];
        if (!s) return;
        const p = this._projectPoint([s.top_pos[0], s.top_pos[1] + 0.55, s.top_pos[2]]);
        if (!p) return;
        const tw = ctx.measureText(txt).width + 10;
        ctx.fillStyle = "rgba(6, 10, 18, 0.85)";
        ctx.strokeStyle = col;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.roundRect(p.x - tw / 2, p.y - 10, tw, 16, 4);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = col;
        ctx.fillText(txt, p.x, p.y + 2);
      });
    }

    // Top-right Wind & North Compass Widget
    const cx = rect.width - 48;
    const cy = 48;
    ctx.save();
    ctx.translate(cx, cy);
    ctx.fillStyle = "rgba(6, 10, 18, 0.72)";
    ctx.strokeStyle = "rgba(148, 163, 184, 0.3)";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.arc(0, 0, 30, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    // Rotate N indicator with camera yaw
    const nAng = -this.cam.yaw;
    ctx.fillStyle = "#38bdf8";
    ctx.font = "700 10px Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("N", Math.sin(nAng) * 21, -Math.cos(nAng) * 21 + 3);

    // Wind arrow (blowing vector)
    const wMag = Math.hypot(this.windVec[0], this.windVec[1]);
    if (wMag > 0.05) {
      const wAng = Math.atan2(this.windVec[0], -this.windVec[1]) - this.cam.yaw;
      ctx.rotate(wAng);
      ctx.strokeStyle = "#34d399";
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.moveTo(0, 13);
      ctx.lineTo(0, -13);
      ctx.stroke();
      ctx.fillStyle = "#34d399";
      ctx.beginPath();
      ctx.moveTo(0, -16);
      ctx.lineTo(-4.5, -8);
      ctx.lineTo(4.5, -8);
      ctx.closePath();
      ctx.fill();
    }
    ctx.restore();
  }

  _animate() {
    const tSec = (performance.now() - this._startTime) * 0.001;
    this._render(tSec);
    requestAnimationFrame(() => this._animate());
  }

  /* ------------------------------------------------------------------ */
  /* Mouse Orbit, Zoom, Pan & 3D Tree Picking                           */
  /* ------------------------------------------------------------------ */
  _bindEvents() {
    const c = this.glCanvas;
    c.addEventListener("contextmenu", (e) => e.preventDefault());

    c.addEventListener("mousedown", (e) => {
      this.dragState = { active: true, button: e.button, lastX: e.clientX, lastY: e.clientY, moved: false };
    });

    window.addEventListener("mousemove", (e) => {
      if (!this.dragState.active) return;
      const dx = e.clientX - this.dragState.lastX;
      const dy = e.clientY - this.dragState.lastY;
      if (Math.hypot(dx, dy) > 3) this.dragState.moved = true;
      this.dragState.lastX = e.clientX;
      this.dragState.lastY = e.clientY;

      if (this.dragState.button === 2) {
        // Right-drag pan
        const panScale = this.cam.dist * 0.0016;
        const cosY = Math.cos(this.cam.yaw), sinY = Math.sin(this.cam.yaw);
        this.cam.target[0] -= (dx * cosY) * panScale;
        this.cam.target[2] -= (-dx * sinY) * panScale;
        this.cam.target[1] += dy * panScale;
      } else {
        // Left-drag orbit
        this.cam.yaw -= dx * 0.007;
        this.cam.pitch = Math.max(0.08, Math.min(1.48, this.cam.pitch + dy * 0.007));
      }
    });

    window.addEventListener("mouseup", (e) => {
      if (!this.dragState.active) return;
      const wasClick = !this.dragState.moved && this.dragState.button === 0;
      this.dragState.active = false;
      if (wasClick) this._pickTreeAt(e.clientX, e.clientY);
    });

    c.addEventListener("wheel", (e) => {
      e.preventDefault();
      this.cam.dist = Math.max(6.5, Math.min(44.0, this.cam.dist * (1 + e.deltaY * 0.001)));
    }, { passive: false });

    c.addEventListener("dblclick", () => this.setCameraPreset("iso"));
  }

  _pickTreeAt(clientX, clientY) {
    if (!this.geometry) return;
    const rect = this.glCanvas.getBoundingClientRect();
    const mx = clientX - rect.left;
    const my = clientY - rect.top;

    let bestId = -1;
    let bestDist = 36.0;
    this.geometry.trees.forEach((gt, i) => {
      const p = this._projectPoint(gt.canopy_center);
      if (!p) return;
      const d = Math.hypot(p.x - mx, p.y - my);
      if (d < bestDist) {
        bestDist = d;
        bestId = i;
      }
    });

    if (bestId >= 0) {
      this.selectedTreeId = bestId;
      if (typeof this.onTreeSelect === "function") this.onTreeSelect(bestId);
    }
  }
}
