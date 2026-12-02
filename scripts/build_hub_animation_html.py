"""Build self-contained interactive HTML5 animation: analysis/hub_geometry_animation.html."""
import json
from pathlib import Path

ROOT = Path("/Users/vye7zw/.codex/worktrees/6727/alt_means_sans_k")
DATA_JSON = ROOT / "results" / "norm_synthesis" / "hub_animation_data.json"
OUT_HTML = ROOT / "analysis" / "hub_geometry_animation.html"

data_str = DATA_JSON.read_text(encoding="utf-8")

html = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Hub Geometry &amp; Norm Turnover in SGNS — Interactive Real-Data Animation</title>
<style>
:root {
  --paper: #faf9f5;
  --card: #ffffff;
  --ink: #172a2c;
  --muted: #566d70;
  --rule: #d5dfdb;
  --teal: #00726b;
  --teal-soft: #e7f4f2;
  --rust: #b54522;
  --rust-soft: #fbeee9;
  --gold: #c98600;
  --gold-soft: #fef6e4;
  --slate: #4c6475;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--paper);
  color: var(--ink);
  font: 15px/1.55 "Source Sans 3", -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
  -webkit-font-smoothing: antialiased;
}
.wrap {
  max-width: 1120px;
  margin: 0 auto;
  padding: 24px 22px 44px;
}
header {
  border-top: 5px solid var(--teal);
  padding-top: 18px;
  margin-bottom: 18px;
}
.eyebrow {
  font-size: 0.76rem; font-weight: 700; letter-spacing: 0.08em;
  text-transform: uppercase; color: var(--teal); margin: 0 0 6px;
}
h1 {
  font-family: "STIX Two Text", Georgia, serif;
  font-size: clamp(1.55rem, 3.2vw, 2.25rem);
  font-weight: 600; line-height: 1.18; margin: 0 0 8px;
}
.sub { color: var(--muted); max-width: 78ch; margin: 0; font-size: 0.98rem; }

/* Scene switcher */
.tabs {
  display: flex; flex-wrap: wrap; gap: 10px;
  margin: 18px 0 14px;
}
.tab {
  appearance: none; border: 1.5px solid var(--rule); background: var(--card);
  color: var(--ink); font: 600 0.93rem/1.2 inherit;
  padding: 10px 16px; border-radius: 10px; cursor: pointer;
  transition: all 0.15s ease;
}
.tab:hover { border-color: var(--teal); }
.tab.active {
  background: var(--teal); color: #fff; border-color: var(--teal);
  box-shadow: 0 2px 8px rgba(0,114,107,0.22);
}

/* Stage card */
.stage {
  background: var(--card);
  border: 1px solid var(--rule);
  border-radius: 14px;
  padding: 18px 20px 16px;
  box-shadow: 0 2px 12px rgba(20,40,42,0.04);
}
.banner {
  display: flex; align-items: center; justify-content: space-between;
  flex-wrap: wrap; gap: 10px;
  padding: 10px 14px; border-radius: 9px;
  background: var(--teal-soft); border-left: 4px solid var(--teal);
  margin-bottom: 14px; min-height: 54px;
}
.banner.rust { background: var(--rust-soft); border-left-color: var(--rust); }
.banner.gold { background: var(--gold-soft); border-left-color: var(--gold); }
.banner-title { font-weight: 700; font-size: 0.95rem; margin-right: 8px; }
.banner-text { color: var(--ink); font-size: 0.92rem; }

.grid {
  display: grid;
  grid-template-columns: 1.05fr 1fr;
  gap: 16px;
  align-items: stretch;
}
.pane {
  border: 1px solid #e4ece9;
  border-radius: 10px;
  padding: 12px 12px 8px;
  background: #fff;
  display: flex; flex-direction: column;
}
.pane-head {
  display: flex; justify-content: space-between; align-items: baseline;
  margin-bottom: 6px; padding: 0 4px;
}
.pane-title { font-weight: 700; font-size: 0.93rem; color: var(--ink); }
.pane-note { font-size: 0.8rem; color: var(--muted); }
canvas { width: 100%; height: 390px; display: block; }

/* Controls */
.controls {
  display: flex; flex-wrap: wrap; align-items: center; gap: 12px;
  margin-top: 14px; padding-top: 14px; border-top: 1px solid #e6eeeb;
}
.btn {
  appearance: none; border: 1.5px solid var(--teal); background: var(--teal);
  color: #fff; font: 600 0.88rem/1 inherit; padding: 8px 15px;
  border-radius: 8px; cursor: pointer; min-width: 82px;
}
.btn.ghost { background: #fff; color: var(--teal); }
.btn.ghost:hover { background: var(--teal-soft); }
.btn.active-toggle { background: var(--rust); border-color: var(--rust); color: #fff; }
.scrubber {
  flex: 1 1 240px; display: flex; align-items: center; gap: 10px;
}
input[type="range"] {
  flex: 1; accent-color: var(--teal); cursor: pointer;
}
.readout {
  font: 600 0.86rem/1.2 "IBM Plex Mono", ui-monospace, Menlo, monospace;
  color: var(--ink); min-width: 112px; text-align: right;
}
.legend {
  display: flex; flex-wrap: wrap; gap: 10px 18px;
  margin-top: 12px; font-size: 0.84rem; color: var(--muted);
}
.leg-item { display: inline-flex; align-items: center; gap: 6px; }
.swatch { width: 11px; height: 11px; border-radius: 50%; display: inline-block; }
.swatch.diamond { border-radius: 2px; transform: rotate(45deg); }
.swatch.line { width: 16px; height: 3px; border-radius: 2px; }

.metrics {
  display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 10px; margin-top: 14px;
}
.mbox {
  background: var(--paper); border: 1px solid var(--rule);
  border-radius: 8px; padding: 9px 12px;
}
.mlabel { font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); font-weight: 700; }
.mval { font: 700 1.15rem/1.3 "IBM Plex Mono", ui-monospace, Menlo, monospace; color: var(--ink); }

.foot {
  margin-top: 14px; font-size: 0.84rem; color: var(--muted);
}
@media (max-width: 860px) {
  .grid { grid-template-columns: 1fr; }
  canvas { height: 320px; }
  .metrics { grid-template-columns: repeat(2, 1fr); }
}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <p class="eyebrow">Real SGNS Data · Interactive Geometric Proof</p>
    <h1>Local vs. Global Hubs &amp; How the Inverted-U Emerges</h1>
    <p class="sub">
      Every coordinate and curve below is computed directly from exact window-5 SGNS embeddings (balanced factors, <i>k</i> = 5 stationary negatives) on 3-community modular networks — no synthetic cartoons.
    </p>
  </header>

  <div class="tabs" role="tablist">
    <button class="tab active" id="tab1" onclick="setScene(1)">Scene 1 · Local (Provincial) → Global (Connector) Hub</button>
    <button class="tab" id="tab2" onclick="setScene(2)">Scene 2 · Training Dynamics: Why the Inverted-U Appears</button>
  </div>

  <div class="stage">
    <div class="banner" id="banner">
      <div><span class="banner-title" id="bannerTitle"></span><span class="banner-text" id="bannerText"></span></div>
    </div>

    <div class="grid">
      <div class="pane">
        <div class="pane-head">
          <span class="pane-title" id="leftTitle">2D Community-Centroid Plane</span>
          <span class="pane-note" id="leftNote">Exact canonical projection</span>
        </div>
        <canvas id="leftCanvas"></canvas>
      </div>
      <div class="pane">
        <div class="pane-head">
          <span class="pane-title" id="rightTitle">Orthogonal Norm Decomposition</span>
          <span class="pane-note" id="rightNote">Full-dimensional exact norms</span>
        </div>
        <canvas id="rightCanvas"></canvas>
      </div>
    </div>

    <div class="controls">
      <button class="btn" id="playBtn" onclick="togglePlay()">Pause</button>
      <button class="btn ghost" onclick="resetAnim()">Restart</button>
      <button class="btn ghost" id="sgdBtn" style="display:none" onclick="toggleSGD()">Mode: Small Step (Plain SGNS)</button>
      <div class="scrubber">
        <input type="range" id="slider" min="0" max="1000" value="0" oninput="onScrub(this.value)">
        <span class="readout" id="readout"></span>
      </div>
    </div>

    <div class="metrics" id="metrics"></div>
    <div class="legend" id="legend"></div>
  </div>

  <p class="foot">
    <strong>Source:</strong> Computed by <code>scripts/generate_hub_animation.py</code> (exact window-5 random-walk kernel, canonical balanced SVD factors, and exact RK45 SGNS gradient flow).
    See <a href="embedding_geometry_synthesis.md">synthesis document</a> and <a href="why_embedding_norms_peak.html">full explainer</a>.
  </p>
</div>

<script>
const DATA = __DATA_JSON__;

const COMM_COLORS = ["#00726b", "#4c6475", "#9c6244"];
const ROLE_STYLE = {
  rare:           { color: "#00877c", label: "Rare peripheral (d ≈ 2–3)", r: 4.5, shape: "circle" },
  typical:        { color: "#687f8e", label: "Typical community node (d ≈ 8)", r: 4.0, shape: "circle" },
  provincial_hub: { color: "#d68c00", label: "Local / Provincial Hub (d ≈ 30, >93% in-comm)", r: 8.5, shape: "diamond" },
  connector_hub:  { color: "#c23b22", label: "Global / Connector Hub (d ≈ 30, across all 3 comms)", r: 9.5, shape: "star" }
};

let scene = 1;
let playing = true;
let useSGD = false;
let progress = 0; // 0..1
let lastTs = null;

const leftCanvas = document.getElementById("leftCanvas");
const rightCanvas = document.getElementById("rightCanvas");
const slider = document.getElementById("slider");

function lerp(a, b, t) { return a + (b - a) * t; }

function resizeCanvas(c) {
  const dpr = window.devicePixelRatio || 1;
  const rect = c.getBoundingClientRect();
  if (c.width !== Math.round(rect.width * dpr) || c.height !== Math.round(rect.height * dpr)) {
    c.width = Math.round(rect.width * dpr);
    c.height = Math.round(rect.height * dpr);
  }
  const ctx = c.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: rect.width, h: rect.height };
}

function drawStar(ctx, cx, cy, spikes, outerR, innerR) {
  let rot = Math.PI / 2 * 3;
  let step = Math.PI / spikes;
  ctx.beginPath();
  ctx.moveTo(cx, cy - outerR);
  for (let i = 0; i < spikes; i++) {
    ctx.lineTo(cx + Math.cos(rot) * outerR, cy + Math.sin(rot) * outerR);
    rot += step;
    ctx.lineTo(cx + Math.cos(rot) * innerR, cy + Math.sin(rot) * innerR);
    rot += step;
  }
  ctx.closePath();
  ctx.fill();
  ctx.stroke();
}

function drawDiamond(ctx, cx, cy, r) {
  ctx.beginPath();
  ctx.moveTo(cx, cy - r);
  ctx.lineTo(cx + r, cy);
  ctx.lineTo(cx, cy + r);
  ctx.lineTo(cx - r, cy);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();
}

function setScene(s) {
  scene = s;
  progress = 0;
  playing = true;
  document.getElementById("playBtn").textContent = "Pause";
  document.getElementById("tab1").classList.toggle("active", s === 1);
  document.getElementById("tab2").classList.toggle("active", s === 2);
  document.getElementById("sgdBtn").style.display = s === 2 ? "inline-block" : "none";
  updateLegend();
  render();
}

function togglePlay() {
  playing = !playing;
  document.getElementById("playBtn").textContent = playing ? "Pause" : "Play";
}

function resetAnim() {
  progress = 0;
  playing = true;
  document.getElementById("playBtn").textContent = "Pause";
  render();
}

function toggleSGD() {
  useSGD = !useSGD;
  const btn = document.getElementById("sgdBtn");
  btn.textContent = useSGD ? "Mode: Large Step (+ SGD Penalty)" : "Mode: Small Step (Plain SGNS)";
  btn.classList.toggle("active-toggle", useSGD);
  render();
}

function onScrub(val) {
  playing = false;
  document.getElementById("playBtn").textContent = "Play";
  progress = Number(val) / 1000;
  render();
}

function updateLegend() {
  const leg = document.getElementById("legend");
  if (scene === 1) {
    leg.innerHTML = `
      <span class="leg-item"><span class="swatch" style="background:#00726b"></span>Community A (focal node’s home, 40 nodes)</span>
      <span class="leg-item"><span class="swatch" style="background:#4c6475"></span>Community B</span>
      <span class="leg-item"><span class="swatch" style="background:#9c6244"></span>Community C</span>
      <span class="leg-item"><span class="swatch diamond" style="background:#d68c00"></span>Focal hub (Stage 1: provincial, d ≤ 39)</span>
      <span class="leg-item"><span class="swatch" style="background:#c23b22"></span>Focal hub (Stage 2: connector, d ≥ 40)</span>
    `;
  } else {
    leg.innerHTML = Object.values(ROLE_STYLE).map(st =>
      `<span class="leg-item"><span class="swatch ${st.shape === 'diamond' ? 'diamond' : ''}" style="background:${st.color}"></span>${st.label}</span>`
    ).join("") + `<span class="leg-item"><span class="swatch line" style="background:#172a2c"></span>Exact converged objective</span>`;
  }
}

/* ---------------- SCENE 1 ---------------- */
function interpScene1(p) {
  const frs = DATA.scene1.frames;
  const f = p * (frs.length - 1);
  const i0 = Math.min(Math.floor(f), frs.length - 1);
  const i1 = Math.min(i0 + 1, frs.length - 1);
  const t = f - i0;
  const a = frs[i0], b = frs[i1];
  const mixArr2 = (u, v) => u.map((pt, k) => [lerp(pt[0], v[k][0], t), lerp(pt[1], v[k][1], t)]);
  return {
    i0, t, f,
    d: lerp(a.d, b.d, t),
    in_frac: lerp(a.in_frac, b.in_frac, t),
    hub_xy: [lerp(a.hub_xy[0], b.hub_xy[0], t), lerp(a.hub_xy[1], b.hub_xy[1], t)],
    mu_xy: mixArr2(a.mu_xy, b.mu_xy),
    bg_xy: mixArr2(a.bg_xy, b.bg_xy),
    r_total: lerp(a.r_total, b.r_total, t),
    r_comm: lerp(a.r_comm, b.r_comm, t),
    r_within: lerp(a.r_within, b.r_within, t),
    cos_comm: lerp(a.cos_comm, b.cos_comm, t),
    kl: lerp(a.kl, b.kl, t),
  };
}

function renderScene1() {
  const st = interpScene1(progress);
  const frs = DATA.scene1.frames;
  const isProv = st.d <= 39.5;

  document.getElementById("leftTitle").textContent = "2D Community-Centroid Plane (Exact SGNS Optimum)";
  document.getElementById("leftNote").textContent = "Origin (0, 0) = global centroid · 3 communities of s = 40";
  document.getElementById("rightTitle").textContent = "Orthogonal Norm Breakdown vs. Hub Degree";
  document.getElementById("rightNote").textContent = "Exact full-dimensional balanced norms";

  const ban = document.getElementById("banner");
  ban.className = "banner " + (isProv ? "gold" : "rust");
  if (st.d < 6) {
    document.getElementById("bannerTitle").textContent = "Periphery of Community A:";
    document.getElementById("bannerText").textContent = "With few neighbors, walks stay trapped in a tiny local pocket — high surprise (KL), large within-community residual, long vector.";
  } else if (isProv) {
    document.getElementById("bannerTitle").textContent = "Stage 1 · Local (Provincial) Hub (d ≤ 39):";
    document.getElementById("bannerText").textContent = "Adding edges inside Community A pulls the node onto Community A’s centroid: within-community residual falls, while community component stays HIGH and cosine alignment rises toward 0.89!";
  } else {
    document.getElementById("bannerTitle").textContent = "Stage 2 · Global (Connector) Hub (d ≥ 40):";
    document.getElementById("bannerText").textContent = "Local neighbors are exhausted — new edges cross into Communities B & C. A 3-way tug-of-war drags the hub off its centroid straight into the global origin (0, 0)!";
  }

  document.getElementById("readout").textContent = `d = ${Math.round(st.d)} / 119`;
  document.getElementById("metrics").innerHTML = `
    <div class="mbox"><div class="mlabel">Hub Degree</div><div class="mval">${Math.round(st.d)} <span style="font-size:0.78rem;color:var(--muted)">(${Math.round(st.in_frac*100)}% local)</span></div></div>
    <div class="mbox"><div class="mlabel">Community Comp. r_comm</div><div class="mval" style="color:var(--teal)">${st.r_comm.toFixed(2)}</div></div>
    <div class="mbox"><div class="mlabel">Within-Comm r_within</div><div class="mval" style="color:var(--gold)">${st.r_within.toFixed(2)}</div></div>
    <div class="mbox"><div class="mlabel">Cosine to Comm A</div><div class="mval" style="color:${isProv ? 'var(--teal)' : 'var(--rust)'}">${st.cos_comm.toFixed(2)}</div></div>
  `;

  // LEFT CANVAS: 2D community plane
  const { ctx, w, h } = resizeCanvas(leftCanvas);
  ctx.clearRect(0, 0, w, h);
  const cx = w * 0.5, cy = h * 0.53;
  const scale = Math.min(w, h) * 0.21;
  const toX = x => cx + x * scale;
  const toY = y => cy - y * scale;

  // Concentric reference circles around global origin
  ctx.strokeStyle = "#e6eeeb"; ctx.lineWidth = 1;
  for (const rad of [0.7, 1.4, 2.1]) {
    ctx.beginPath(); ctx.arc(cx, cy, rad * scale, 0, Math.PI * 2); ctx.stroke();
  }
  // Axes through global origin
  ctx.strokeStyle = "#dce6e2";
  ctx.beginPath(); ctx.moveTo(20, cy); ctx.lineTo(w - 20, cy); ctx.moveTo(cx, 20); ctx.lineTo(cx, h - 20); ctx.stroke();

  // Triangle connecting community centroids
  ctx.strokeStyle = "#cfdcd8"; ctx.setLineDash([4, 4]); ctx.lineWidth = 1.2;
  ctx.beginPath();
  st.mu_xy.forEach((m, i) => { if (i === 0) ctx.moveTo(toX(m[0]), toY(m[1])); else ctx.lineTo(toX(m[0]), toY(m[1])); });
  ctx.closePath(); ctx.stroke(); ctx.setLineDash([]);

  // Background nodes
  const bgG = DATA.scene1.bg_groups;
  st.bg_xy.forEach((pt, idx) => {
    ctx.fillStyle = COMM_COLORS[bgG[idx]] + "66";
    ctx.beginPath(); ctx.arc(toX(pt[0]), toY(pt[1]), 3.5, 0, Math.PI * 2); ctx.fill();
  });

  // Community centroids
  const commNames = ["Community A centroid", "Community B", "Community C"];
  st.mu_xy.forEach((m, idx) => {
    const mx = toX(m[0]), my = toY(m[1]);
    ctx.fillStyle = "#fff"; ctx.strokeStyle = COMM_COLORS[idx]; ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.arc(mx, my, 7, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    ctx.fillStyle = COMM_COLORS[idx]; ctx.font = "600 12px Source Sans 3, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(commNames[idx], mx, idx === 0 ? my - 14 : my + 20);
  });

  // Global origin marker
  ctx.fillStyle = "#172a2c";
  ctx.beginPath(); ctx.arc(cx, cy, 4, 0, Math.PI * 2); ctx.fill();
  ctx.font = "600 11px Source Sans 3, sans-serif"; ctx.textAlign = "left";
  ctx.fillText("Global origin (0,0)", cx + 8, cy + 4);

  // Trail of focal hub
  ctx.lineWidth = 2.6;
  for (let i = 1; i <= st.i0; i++) {
    ctx.strokeStyle = frs[i].d <= 39 ? "rgba(214,140,0,0.65)" : "rgba(194,59,34,0.75)";
    ctx.beginPath();
    ctx.moveTo(toX(frs[i-1].hub_xy[0]), toY(frs[i-1].hub_xy[1]));
    ctx.lineTo(toX(frs[i].hub_xy[0]), toY(frs[i].hub_xy[1]));
    ctx.stroke();
  }
  if (st.i0 >= 0) {
    ctx.strokeStyle = isProv ? "rgba(214,140,0,0.85)" : "rgba(194,59,34,0.9)";
    ctx.beginPath();
    ctx.moveTo(toX(frs[st.i0].hub_xy[0]), toY(frs[st.i0].hub_xy[1]));
    ctx.lineTo(toX(st.hub_xy[0]), toY(st.hub_xy[1]));
    ctx.stroke();
  }

  // Vector arrow from global origin to focal hub
  const hx = toX(st.hub_xy[0]), hy = toY(st.hub_xy[1]);
  ctx.strokeStyle = isProv ? "#c98600" : "#c23b22";
  ctx.lineWidth = 3;
  ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(hx, hy); ctx.stroke();

  // Focal hub marker
  ctx.fillStyle = isProv ? "#f0a500" : "#c23b22";
  ctx.strokeStyle = "#fff"; ctx.lineWidth = 2.2;
  if (isProv) drawDiamond(ctx, hx, hy, 10);
  else drawStar(ctx, hx, hy, 5, 11, 5);

  // RIGHT CANVAS: Norm components vs degree d
  const R = resizeCanvas(rightCanvas);
  const rctx = R.ctx, rw = R.w, rh = R.h;
  rctx.clearRect(0, 0, rw, rh);
  const pad = { l: 48, r: 18, t: 22, b: 42 };
  const pw = rw - pad.l - pad.r, ph = rh - pad.t - pad.b;
  const xMap = d => pad.l + (Math.log(d) / Math.log(119)) * pw;
  const yMax = 2.6;
  const yMap = v => pad.t + ph - (Math.max(-0.1, v) / yMax) * ph;

  // Shaded Stage 1 vs Stage 2
  const xSplit = xMap(39);
  rctx.fillStyle = "rgba(254,246,228,0.65)";
  rctx.fillRect(pad.l, pad.t, xSplit - pad.l, ph);
  rctx.fillStyle = "rgba(251,238,233,0.6)";
  rctx.fillRect(xSplit, pad.t, pad.l + pw - xSplit, ph);

  // Grid & axes
  rctx.strokeStyle = "#e5ece9"; rctx.lineWidth = 1;
  for (const yv of [0, 0.5, 1.0, 1.5, 2.0, 2.5]) {
    const yy = yMap(yv);
    rctx.beginPath(); rctx.moveTo(pad.l, yy); rctx.lineTo(pad.l + pw, yy); rctx.stroke();
    rctx.fillStyle = "#566d70"; rctx.font = "11px Source Sans 3, sans-serif"; rctx.textAlign = "right";
    rctx.fillText(yv.toFixed(1), pad.l - 7, yy + 4);
  }
  for (const dv of [1, 2, 5, 10, 20, 39, 80, 119]) {
    const xx = xMap(dv);
    rctx.strokeStyle = dv === 39 ? "#9c6244" : "#eef3f1";
    rctx.setLineDash(dv === 39 ? [4, 4] : []);
    rctx.beginPath(); rctx.moveTo(xx, pad.t); rctx.lineTo(xx, pad.t + ph); rctx.stroke();
    rctx.setLineDash([]);
    rctx.fillStyle = dv === 39 ? "#9c6244" : "#566d70";
    rctx.font = (dv === 39 ? "700 " : "") + "11px Source Sans 3, sans-serif"; rctx.textAlign = "center";
    rctx.fillText(dv === 39 ? "39 (s−1)" : String(dv), xx, pad.t + ph + 16);
  }
  rctx.fillStyle = "#566d70"; rctx.font = "600 12px Source Sans 3, sans-serif";
  rctx.textAlign = "center";
  rctx.fillText("Focal hub degree d (log scale)", pad.l + pw / 2, rh - 6);

  // Stage labels at top
  rctx.font = "700 11px Source Sans 3, sans-serif";
  rctx.fillStyle = "#a87000"; rctx.textAlign = "center";
  rctx.fillText("STAGE 1: PROVINCIAL HUB", (pad.l + xSplit) / 2, pad.t + 14);
  rctx.fillStyle = "#b54522";
  rctx.fillText("STAGE 2: GLOBAL CONNECTOR", (xSplit + pad.l + pw) / 2, pad.t + 14);

  // Curves
  const series = [
    { key: "r_total",  color: "#172a2c", label: "Total norm ‖u − ū‖", dash: [] },
    { key: "r_comm",   color: "#00726b", label: "Community comp. r_comm", dash: [] },
    { key: "r_within", color: "#c98600", label: "Within-comm r_within", dash: [5, 3] },
  ];
  series.forEach(s => {
    rctx.strokeStyle = s.color; rctx.lineWidth = 2.4; rctx.setLineDash(s.dash);
    rctx.beginPath();
    frs.forEach((fr, idx) => {
      const xx = xMap(fr.d), yy = yMap(fr[s.key]);
      if (idx === 0) rctx.moveTo(xx, yy); else rctx.lineTo(xx, yy);
    });
    rctx.stroke(); rctx.setLineDash([]);
    // Live dot
    const cxp = xMap(st.d), cyp = yMap(st[s.key]);
    rctx.fillStyle = s.color; rctx.strokeStyle = "#fff"; rctx.lineWidth = 2;
    rctx.beginPath(); rctx.arc(cxp, cyp, 5.2, 0, Math.PI * 2); rctx.fill(); rctx.stroke();
  });

  // Vertical current-d tracker
  rctx.strokeStyle = "rgba(23,42,44,0.35)"; rctx.lineWidth = 1.2;
  rctx.beginPath(); rctx.moveTo(xMap(st.d), pad.t); rctx.lineTo(xMap(st.d), pad.t + ph); rctx.stroke();

  // Inline legend
  let ly = pad.t + 34;
  series.forEach(s => {
    rctx.strokeStyle = s.color; rctx.lineWidth = 2.4; rctx.setLineDash(s.dash);
    rctx.beginPath(); rctx.moveTo(pad.l + 10, ly); rctx.lineTo(pad.l + 28, ly); rctx.stroke();
    rctx.setLineDash([]);
    rctx.fillStyle = "#172a2c"; rctx.font = "600 11px Source Sans 3, sans-serif"; rctx.textAlign = "left";
    rctx.fillText(s.label, pad.l + 33, ly + 4);
    ly += 17;
  });
}

/* ---------------- SCENE 2 ---------------- */
function interpScene2(p) {
  const s2 = DATA.scene2;
  const frs = useSGD ? s2.frames_sgd : s2.frames_plain;
  const f = p * (frs.length - 1);
  const i0 = Math.min(Math.floor(f), frs.length - 1);
  const i1 = Math.min(i0 + 1, frs.length - 1);
  const t = f - i0;
  const a = frs[i0], b = frs[i1];
  return {
    t_val: lerp(a.t, b.t, t),
    xy: a.xy.map((pt, k) => [lerp(pt[0], b.xy[k][0], t), lerp(pt[1], b.xy[k][1], t)]),
    mu_xy: a.mu_xy.map((pt, k) => [lerp(pt[0], b.mu_xy[k][0], t), lerp(pt[1], b.mu_xy[k][1], t)]),
    norms: a.norms.map((v, k) => lerp(v, b.norms[k], t)),
    role_means: Object.fromEntries(
      Object.keys(a.role_means).map(k => [k, lerp(a.role_means[k], b.role_means[k], t)])
    )
  };
}

function renderScene2() {
  const s2 = DATA.scene2;
  const st = interpScene2(progress);
  const rm = st.role_means;

  document.getElementById("leftTitle").textContent = "All 150 Nodes Racing Outward During Real SGNS Training";
  document.getElementById("leftNote").textContent = useSGD ? "Large-step SGD penalty active" : "Plain full-gradient SGNS (zero penalty)";
  document.getElementById("rightTitle").textContent = "Vector Length vs. Node Degree (Live vs. Exact Objective)";
  document.getElementById("rightNote").textContent = "Notice same-degree provincial vs. connector hubs!";

  const ban = document.getElementById("banner");
  if (st.t_val < 3.5) {
    ban.className = "banner";
    document.getElementById("bannerTitle").textContent = "Early training (exposure dominates):";
    document.getElementById("bannerText").textContent = "All nodes start near zero. High-degree hubs receive ~10× more updates and move first — norms initially rise with degree.";
  } else if (st.t_val < 45) {
    ban.className = "banner gold";
    document.getElementById("bannerTitle").textContent = "Mid-training (the inverted-U & hub split!):";
    document.getElementById("bannerText").textContent = "Rare nodes still lag behind. Global connector hubs (red stars, d≈30) are pinned near the origin by 3-way tug-of-war, while SAME-DEGREE provincial hubs (gold diamonds) sit far out on their community centroids!";
  } else {
    ban.className = "banner rust";
    document.getElementById("bannerTitle").textContent = "Late training (approaching the SGNS objective):";
    document.getElementById("bannerText").textContent = "Rare peripheral nodes finally catch up and overtake everyone (highest context specificity!). Provincial hubs stay long on community centroids; global connectors stay shortest — and large-step SGD pushes hubs down further.";
  }

  document.getElementById("readout").textContent = `t = ${st.t_val.toFixed(1)} / 250`;
  document.getElementById("metrics").innerHTML = `
    <div class="mbox"><div class="mlabel">Rare (d ≈ 2–3)</div><div class="mval" style="color:${ROLE_STYLE.rare.color}">${rm.rare.toFixed(2)} <span style="font-size:0.75rem;color:var(--muted)">/ ${s2.opt_role_means.rare.toFixed(2)}</span></div></div>
    <div class="mbox"><div class="mlabel">Typical (d ≈ 8)</div><div class="mval" style="color:${ROLE_STYLE.typical.color}">${rm.typical.toFixed(2)} <span style="font-size:0.75rem;color:var(--muted)">/ ${s2.opt_role_means.typical.toFixed(2)}</span></div></div>
    <div class="mbox"><div class="mlabel">Provincial Hub (d ≈ 30)</div><div class="mval" style="color:${ROLE_STYLE.provincial_hub.color}">${rm.provincial_hub.toFixed(2)} <span style="font-size:0.75rem;color:var(--muted)">/ ${s2.opt_role_means.provincial_hub.toFixed(2)}</span></div></div>
    <div class="mbox"><div class="mlabel">Connector Hub (d ≈ 30)</div><div class="mval" style="color:${ROLE_STYLE.connector_hub.color}">${rm.connector_hub.toFixed(2)} <span style="font-size:0.75rem;color:var(--muted)">/ ${s2.opt_role_means.connector_hub.toFixed(2)}</span></div></div>
  `;

  // LEFT CANVAS: 2D scatter
  const { ctx, w, h } = resizeCanvas(leftCanvas);
  ctx.clearRect(0, 0, w, h);
  const cx = w * 0.5, cy = h * 0.53;
  const scale = Math.min(w, h) * 0.21;
  const toX = x => cx + x * scale;
  const toY = y => cy - y * scale;

  ctx.strokeStyle = "#e6eeeb"; ctx.lineWidth = 1;
  for (const rad of [0.7, 1.4, 2.1]) {
    ctx.beginPath(); ctx.arc(cx, cy, rad * scale, 0, Math.PI * 2); ctx.stroke();
  }
  ctx.strokeStyle = "#dce6e2";
  ctx.beginPath(); ctx.moveTo(20, cy); ctx.lineTo(w - 20, cy); ctx.moveTo(cx, 20); ctx.lineTo(cx, h - 20); ctx.stroke();

  // Community centroid markers
  st.mu_xy.forEach((m, idx) => {
    const mx = toX(m[0]), my = toY(m[1]);
    ctx.strokeStyle = COMM_COLORS[idx] + "88"; ctx.lineWidth = 1.8; ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.arc(mx, my, 12, 0, Math.PI * 2); ctx.stroke(); ctx.setLineDash([]);
  });

  // Draw typical & rare first, then hubs on top
  const drawOrder = ["typical", "rare", "provincial_hub", "connector_hub"];
  drawOrder.forEach(rname => {
    const rst = ROLE_STYLE[rname];
    for (let i = 0; i < s2.n; i++) {
      if (s2.roles[i] !== rname) continue;
      const px = toX(st.xy[i][0]), py = toY(st.xy[i][1]);
      ctx.fillStyle = rst.color + (rname === "typical" ? "99" : "ee");
      ctx.strokeStyle = "#fff"; ctx.lineWidth = rname.includes("hub") ? 1.8 : 0.7;
      if (rst.shape === "diamond") drawDiamond(ctx, px, py, rst.r);
      else if (rst.shape === "star") drawStar(ctx, px, py, 5, rst.r, rst.r * 0.48);
      else { ctx.beginPath(); ctx.arc(px, py, rst.r, 0, Math.PI * 2); ctx.fill(); }
    }
  });

  // Origin dot
  ctx.fillStyle = "#172a2c";
  ctx.beginPath(); ctx.arc(cx, cy, 3.5, 0, Math.PI * 2); ctx.fill();

  // RIGHT CANVAS: Norm vs Degree scatter + objective curve
  const R = resizeCanvas(rightCanvas);
  const rctx = R.ctx, rw = R.w, rh = R.h;
  rctx.clearRect(0, 0, rw, rh);
  const pad = { l: 48, r: 18, t: 22, b: 42 };
  const pw = rw - pad.l - pad.r, ph = rh - pad.t - pad.b;
  const maxD = 42;
  const xMap = d => pad.l + (Math.log(d / 1.8) / Math.log(maxD / 1.8)) * pw;
  const yMax = 2.6;
  const yMap = v => pad.t + ph - (v / yMax) * ph;

  // Grid
  rctx.strokeStyle = "#e5ece9"; rctx.lineWidth = 1;
  for (const yv of [0, 0.5, 1.0, 1.5, 2.0, 2.5]) {
    const yy = yMap(yv);
    rctx.beginPath(); rctx.moveTo(pad.l, yy); rctx.lineTo(pad.l + pw, yy); rctx.stroke();
    rctx.fillStyle = "#566d70"; rctx.font = "11px Source Sans 3, sans-serif"; rctx.textAlign = "right";
    rctx.fillText(yv.toFixed(1), pad.l - 7, yy + 4);
  }
  for (const dv of [2, 3, 5, 10, 20, 30, 40]) {
    const xx = xMap(dv);
    rctx.strokeStyle = "#eef3f1";
    rctx.beginPath(); rctx.moveTo(xx, pad.t); rctx.lineTo(xx, pad.t + ph); rctx.stroke();
    rctx.fillStyle = "#566d70"; rctx.font = "11px Source Sans 3, sans-serif"; rctx.textAlign = "center";
    rctx.fillText(String(dv), xx, pad.t + ph + 16);
  }
  rctx.fillStyle = "#566d70"; rctx.font = "600 12px Source Sans 3, sans-serif";
  rctx.textAlign = "center";
  rctx.fillText("Node degree d (log scale)", pad.l + pw / 2, rh - 6);

  // Exact objective dots (faint black crosses/line for rare -> typical -> connector)
  const objPts = [
    [2.3, s2.opt_role_means.rare],
    [8.5, s2.opt_role_means.typical],
    [30.0, s2.opt_role_means.connector_hub],
  ];
  rctx.strokeStyle = "#172a2c"; rctx.lineWidth = 2; rctx.setLineDash([5, 4]);
  rctx.beginPath();
  objPts.forEach((pt, idx) => { const xx = xMap(pt[0]), yy = yMap(pt[1]); if (idx === 0) rctx.moveTo(xx, yy); else rctx.lineTo(xx, yy); });
  rctx.stroke(); rctx.setLineDash([]);
  rctx.fillStyle = "#172a2c"; rctx.font = "600 10.5px Source Sans 3, sans-serif"; rctx.textAlign = "left";
  rctx.fillText("Exact SGNS objective (global hubs)", xMap(5.2), yMap(s2.opt_role_means.typical) - 10);

  // Objective marker for provincial hubs
  rctx.strokeStyle = "#d68c00"; rctx.lineWidth = 1.6; rctx.setLineDash([2, 2]);
  rctx.beginPath(); rctx.moveTo(xMap(26), yMap(s2.opt_role_means.provincial_hub)); rctx.lineTo(xMap(36), yMap(s2.opt_role_means.provincial_hub)); rctx.stroke();
  rctx.setLineDash([]);
  rctx.fillStyle = "#a87000"; rctx.textAlign = "right";
  rctx.fillText("Provincial target", xMap(39), yMap(s2.opt_role_means.provincial_hub) - 6);

  // Live curve connecting rare -> typical -> connector mean (shows the inverted-U directly!)
  const livePts = [
    [2.3, rm.rare],
    [8.5, rm.typical],
    [30.0, rm.connector_hub],
  ];
  rctx.strokeStyle = "#c23b22"; rctx.lineWidth = 2.6;
  rctx.beginPath();
  livePts.forEach((pt, idx) => { const xx = xMap(pt[0]), yy = yMap(pt[1]); if (idx === 0) rctx.moveTo(xx, yy); else rctx.lineTo(xx, yy); });
  rctx.stroke();

  // Individual node scatter
  drawOrder.forEach(rname => {
    const rst = ROLE_STYLE[rname];
    for (let i = 0; i < s2.n; i++) {
      if (s2.roles[i] !== rname) continue;
      // tiny deterministic jitter in log-x for overlapping integer degrees
      const jitter = ((i * 37) % 11 - 5) * 0.008;
      const px = xMap(s2.degrees[i] * (1 + jitter));
      const py = yMap(st.norms[i]);
      rctx.fillStyle = rst.color + (rname === "typical" ? "88" : "ee");
      rctx.strokeStyle = "#fff"; rctx.lineWidth = rname.includes("hub") ? 1.8 : 0.6;
      if (rst.shape === "diamond") drawDiamond(rctx, px, py, rst.r * 0.9);
      else if (rst.shape === "star") drawStar(rctx, px, py, 5, rst.r * 0.95, rst.r * 0.45);
      else { rctx.beginPath(); rctx.arc(px, py, rst.r * 0.85, 0, Math.PI * 2); rctx.fill(); }
    }
  });
}

function render() {
  slider.value = Math.round(progress * 1000);
  if (scene === 1) renderScene1();
  else renderScene2();
}

function tick(ts) {
  if (lastTs !== null && playing) {
    const dt = (ts - lastTs) / 1000;
    const duration = scene === 1 ? 11.0 : 12.0; // seconds per full loop
    progress += dt / duration;
    if (progress > 1) {
      progress = 0;
    }
    render();
  }
  lastTs = ts;
  requestAnimationFrame(tick);
}

window.addEventListener("resize", render);
updateLegend();
render();
requestAnimationFrame(tick);
</script>
</body>
</html>
"""

html = html.replace("__DATA_JSON__", data_str)
OUT_HTML.write_text(html, encoding="utf-8")
print(f"Wrote {OUT_HTML} ({OUT_HTML.stat().st_size:,} bytes)")
