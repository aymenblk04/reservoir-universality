"use strict";
const $ = id => document.getElementById(id), INK = "#14304a", MAG = "#b5126f", OCH = "#a86400", SOFT = "#4a6075", TRUE = "#8fa9ba";
const WATER = ["#f7fbfd", "#e4f1f7", "#cfe6f0", "#b5d9e8", "#98cbe0", "#7dbbd6", "#5ea6c7", "#4491b7", "#2e7ca6", "#1f6a96"].map(h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16)));
const SIZES = [5, 10, 20, 40, 80, 160, 320], still = matchMedia("(prefers-reduced-motion: reduce)").matches;
const NAMES = { garch: "GARCH", narma10: "NARMA10", state: "Threshold on the state", input: "Threshold on the input", sine: "Sine" };
const ABOUT = {
  garch: "The variance of a financial series: large inputs, of either sign, make it rise.",
  narma10: "A standard benchmark. Each value multiplies its own past, and inputs nine steps apart.",
  state: "The previous value is multiplied by 0.8 if it is positive, by −0.5 otherwise. No jump.",
  input: "The same rule, but the sign of the input decides. A tiny change of the input makes it jump.",
  sine: "sin(ωu), where u is a running sum that slowly forgets the input. A larger ω oscillates faster.",
};
const fmtE = e => e >= 0.995 ? e.toFixed(e < 9.95 ? 2 : 0) : e >= 0.1 ? e.toFixed(2) : e.toFixed(3);

// ------------------------------------------------------------------ settings
const form = $("controls"), radio = n => form.querySelector(`input[name=${n}]:checked`).value;
let seed = 7;
function config() {
  const size = +$("size").value, [dp, dq] = radio("deg").split(",").map(Number);
  return { target: radio("target"), omega: +$("omega").value, model: radio("model"), N: SIZES[$("N").value], size, split: Math.min(+$("split").value, size), dp, dq, seed };
}
function labels() {
  const c = config();
  $("oOmega").textContent = c.omega.toFixed(2); $("oN").textContent = c.N; $("oSize").textContent = c.size.toFixed(2); $("oSplit").textContent = c.split.toFixed(2);
  $("omegaRow").hidden = c.target !== "sine"; $("about").textContent = ABOUT[c.target]; $("predName").classList.toggle("lin", c.model === "linear");
  form.querySelectorAll(".sas").forEach(e => { e.classList.toggle("off", c.model === "linear"); e.querySelectorAll("input").forEach(i => i.disabled = c.model === "linear"); });
}
function set(o) { // from a route: change some settings, keep the others at their defaults
  const d = { target: "narma10", omega: 1, model: "sas", N: 160, split: 0.15, deg: "1,2", ...o }; d.size ??= d.model === "linear" ? 0.9 : 0.95;
  for (const k of ["target", "model", "deg"]) form.querySelector(`input[name=${k}][value="${d[k]}"]`).checked = true;
  $("omega").value = d.omega; $("N").value = SIZES.indexOf(d.N); $("size").value = d.size; $("split").value = d.split;
  start(); document.querySelector(".sheet").scrollIntoView({ behavior: still ? "auto" : "smooth" });
}

// ------------------------------------------------------------------ worker and learning
const worker = new Worker("core.js");
let run = 0, sim = null, queue = [], shown = [], lastFit = 0, tau = 0, paused = still, stone = null, rings = [], spec = null, timer;
function start() {
  labels(); clearTimeout(timer);
  timer = setTimeout(() => {
    spec = config(); run++; queue = []; shown = []; sim = null; stone = null; rings = [];
    $("err").textContent = "…"; $("verdict").textContent = "drawing the network"; makeLake(); drawCurve(); worker.postMessage({ type: "run", id: run, config: spec });
  }, 160);
}
worker.onmessage = ({ data: m }) => {
  if (m.id !== run) return;
  if (m.type === "ready") {
    const { k, S } = m; sim = { ...m, S0: S, p: null, W: null, lo: new Float32Array(k).fill(1e9), hi: new Float32Array(k).fill(-1e9) };
    for (let t = 0; t < WINDOW; t++) for (let i = 0; i < k; i++) { const v = S[t * k + i]; if (v < sim.lo[i]) sim.lo[i] = v; if (v > sim.hi[i]) sim.hi[i] = v; }
    sim.yl = Math.min(...m.y); sim.yh = Math.max(...m.y); tau = 40; lastFit = 0; $("verdict").textContent = "learning"; draw();
  } else if (m.type === "fit") queue.push(m);
  else if (m.type === "diverged") { sim = null; $("err").textContent = "∞"; $("verdict").textContent = "the state explodes: the gain is too large"; draw(); }
  else if (m.type === "stone" && sim) { sim.S = m.S; if (m.p) sim.pLive = m.p; stone.ready = true; }
};
function apply(f) {
  shown.push(f); sim.p = f.p; sim.pLive = null; sim.W = f.W; $("err").textContent = fmtE(f.test);
  const last = f.T >= 5000, ok = f.test <= 0.05;
  $("verdict").textContent = !last ? `after ${f.T.toLocaleString("en")} steps` : ok ? "learned: below 0.05" : f.test > 0.95 ? "no better than a constant" : "not learned: above 0.05";
  drawCurve(); if (still || paused) draw();
}

// ------------------------------------------------------------------ the lake
const cv = $("map"), ctx = cv.getContext("2d"), GX = 84, GY = 58; let W = 0, H = 0, lake = null, neurons = [], kernel = null;
const field = new Float32Array(GX * GY), img = document.createElement("canvas"), IW = (GX - 1) * 4, IH = (GY - 1) * 4; img.width = IW; img.height = IH;
const ictx = img.getContext("2d"), pix = ictx.createImageData(IW, IH);
function makeLake() { // the shoreline depends on the draw, its size on the number of neurons
  const c = spec || config(), g = rng(c.seed * 97 + 5), narrow = W < 720, grow = 0.62 + 0.38 * Math.log2(c.N / 5) / 6;
  const cx = narrow ? W * 0.5 : W * 0.47, cy = narrow ? H * 0.64 : H * 0.56, ry = Math.min(H * (narrow ? 0.225 : 0.375), W * 0.3) * grow, rx = Math.min(ry * 1.5, W * (narrow ? 0.34 : 0.21) * Math.sqrt(grow));
  const co = [2, 3, 4, 5, 7].map(k => [k, g.n() * 0.12 / k ** 0.7, g.u() * 6.28]), r = th => 1 + co.reduce((s, [k, a, p]) => s + a * Math.cos(k * th + p), 0);
  const pts = Array.from({ length: 140 }, (_, i) => { const th = i / 140 * 2 * Math.PI; return [cx + rx * r(th) * Math.cos(th), cy + ry * r(th) * Math.sin(th)]; });
  const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
  lake = { cx, cy, rx, ry, r, pts, x0: Math.min(...xs) - 3, x1: Math.max(...xs) + 3, y0: Math.min(...ys) - 3, y1: Math.max(...ys) + 3, left: pts[70][0], right: pts[0][0], hi: narrow ? 26 : 34, ho: narrow ? 46 : 62 };
  const k = Math.min(SHOWN, c.N); neurons = [];
  for (let i = 0; i < k; i++) { // spread points: best of 12 candidates
    let best = null; for (let a = 0; a < 12; a++) { const th = g.u() * 6.283, q = Math.sqrt(g.u()) * 0.9 * r(th), p = { x: cx + rx * q * Math.cos(th), y: cy + ry * q * Math.sin(th) }; p.d = neurons.reduce((m, n) => Math.min(m, Math.hypot(n.x - p.x, n.y - p.y)), 1e9); if (!best || p.d > best.d) best = p; }
    neurons.push(best);
  }
  const w = Math.sqrt(rx * ry * 3.1 / k) * 0.62; kernel = new Float32Array(GX * GY * k); // normalised Gaussian weights of each neuron at each grid point
  for (let j = 0; j < GY; j++) for (let i = 0; i < GX; i++) {
    const x = lake.x0 + (lake.x1 - lake.x0) * i / (GX - 1), y = lake.y0 + (lake.y1 - lake.y0) * j / (GY - 1), o = (j * GX + i) * k; let s = 0.12;
    for (let n = 0; n < k; n++) s += kernel[o + n] = Math.exp(-((x - neurons[n].x) ** 2 + (y - neurons[n].y) ** 2) / (2 * w * w)); for (let n = 0; n < k; n++) kernel[o + n] /= s;
  }
  $("lblIn").style.top = lake.cy + lake.hi + 12 + "px"; $("lblOut").style.top = narrow ? H - 58 + "px" : lake.cy + lake.ho + 12 + "px";
}
const trace = () => { ctx.beginPath(); lake.pts.forEach((p, i) => { const q = lake.pts[(i + 1) % 140], m = [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2]; i ? ctx.quadraticCurveTo(p[0], p[1], m[0], m[1]) : ctx.moveTo(m[0], m[1]); }); const p = lake.pts[0], q = lake.pts[1]; ctx.quadraticCurveTo(p[0], p[1], (p[0] + q[0]) / 2, (p[1] + q[1]) / 2); ctx.closePath(); };
const rivers = () => { const { cx, cy, hi, ho } = lake; ctx.beginPath(); // channels, with a widening mouth
  const bank = (x0, x1, h, s) => { const n = 24; for (let i = 0; i <= n; i++) { const x = x0 + (x1 - x0) * i / n; ctx.lineTo(x, cy + s * (h + 3 * Math.sin(x / 47 + s) + 2 * Math.sin(x / 19))); } };
  bank(-20, cx, hi, -1); bank(cx, -20, hi, 1); ctx.closePath(); ctx.moveTo(cx, cy - ho); bank(cx, W + 20, ho, -1); bank(W + 20, cx, ho, 1); ctx.closePath(); };
const level = v => Math.max(0, Math.min(9, Math.floor(v * 10)));

function draw() {
  if (!lake || !W) return;
  const dpr = Math.min(devicePixelRatio || 1, 2); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, H); ctx.lineJoin = "round";
  for (const [w, a] of [[46, 0.1], [32, 0.16], [20, 0.26], [10, 0.4]]) { ctx.strokeStyle = `rgba(31,106,150,${a})`; ctx.lineWidth = w; for (const f of [rivers, trace]) { f(); ctx.stroke(); } } // shallows along the shore
  ctx.strokeStyle = INK; ctx.lineWidth = 3.2; for (const f of [rivers, trace]) { f(); ctx.stroke(); }
  ctx.fillStyle = "#e4f1f7"; for (const f of [rivers, trace]) { f(); ctx.fill(); }
  const t = Math.min(WINDOW - 2, Math.floor(tau)), a = tau - t, e = a * a * (3 - 2 * a);
  if (sim) { ctx.save(); trace(); ctx.clip(); drawWater(t, e); ctx.restore(); drawInput(t, a); drawOutput(t, a); }
  for (const r of rings) { ctx.save(); trace(); ctx.clip(); for (let i = 0; i < 3; i++) { const q = r.age * 90 - i * 22; if (q > 0) { ctx.beginPath(); ctx.arc(r.x, r.y, q, 0, 7); ctx.strokeStyle = `rgba(181,18,111,${Math.max(0, 1 - r.age / 1.8)})`; ctx.lineWidth = 2.2; ctx.stroke(); } } ctx.restore(); }
}
function drawWater(t, e) {
  const { S, k, lo, hi } = sim, v = new Float32Array(k);
  for (let i = 0; i < k; i++) v[i] = ((S[t * k + i] * (1 - e) + S[(t + 1) * k + i] * e) - lo[i]) / (hi[i] - lo[i] || 1) - 0.5;
  for (let c = 0, o = 0; c < GX * GY; c++) { let s = 0; for (let i = 0; i < k; i++, o++) s += kernel[o] * v[i]; field[c] = 0.5 + 1.45 * s; }
  for (let y = 0, o = 0; y < IH; y++) { const gy = y >> 2, fy = (y & 3) / 4; for (let x = 0; x < IW; x++, o += 4) { const g = gy * GX + (x >> 2), fx = (x & 3) / 4, q = WATER[level((field[g] * (1 - fx) + field[g + 1] * fx) * (1 - fy) + (field[g + GX] * (1 - fx) + field[g + GX + 1] * fx) * fy)]; pix.data[o] = q[0]; pix.data[o + 1] = q[1]; pix.data[o + 2] = q[2]; pix.data[o + 3] = 255; } }
  ictx.putImageData(pix, 0, 0); ctx.imageSmoothingEnabled = true; ctx.drawImage(img, lake.x0, lake.y0, lake.x1 - lake.x0, lake.y1 - lake.y0);
  // depth contours (marching squares)
  const sx = (lake.x1 - lake.x0) / (GX - 1), sy = (lake.y1 - lake.y0) / (GY - 1);
  for (const major of [false, true]) {
    ctx.beginPath();
    for (let l = 1; l < 10; l++) { if ((l === 5) !== major) continue; const h = l / 10;
      for (let j = 0; j < GY - 1; j++) for (let i = 0; i < GX - 1; i++) {
        const g = j * GX + i, A = field[g] - h, B = field[g + 1] - h, C = field[g + GX + 1] - h, D = field[g + GX] - h, p = [];
        if (A > 0 !== B > 0) p.push(i + A / (A - B), j); if (B > 0 !== C > 0) p.push(i + 1, j + B / (B - C)); if (D > 0 !== C > 0) p.push(i + D / (D - C), j + 1); if (A > 0 !== D > 0) p.push(i, j + A / (A - D));
        for (let q = 0; q + 3 < p.length; q += 4) { ctx.moveTo(lake.x0 + p[q] * sx, lake.y0 + p[q + 1] * sy); ctx.lineTo(lake.x0 + p[q + 2] * sx, lake.y0 + p[q + 3] * sy); }
      } }
    ctx.strokeStyle = major ? "rgba(20,48,74,.75)" : "rgba(20,48,74,.32)"; ctx.lineWidth = major ? 1.3 : 0.8; ctx.stroke();
  }
  // soundings: the state of some neurons, from 0 (lowest) to 9.9 (highest), the decimal written lower as on sea charts
  ctx.textBaseline = "alphabetic";
  for (let i = 0; i < Math.min(k, W < 720 ? 12 : 26); i++) {
    const n = neurons[i], d = Math.max(0, Math.min(9.9, (v[i] + 0.5) * 10)), s = d.toFixed(1); ctx.fillStyle = 0.5 + 1.45 * v[i] * 0.8 > 0.72 ? "#fff" : INK;
    ctx.font = "italic 700 17px Alegreya, serif"; ctx.fillText(s[0], n.x - 7, n.y + 6); ctx.font = "italic 700 11px Alegreya, serif"; ctx.fillText(s[2], n.x + 2, n.y + 10);
  }
}
function line(pts, color, w) { ctx.beginPath(); pts.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])); ctx.strokeStyle = color; ctx.lineWidth = w; ctx.stroke(); }
function drawInput(t, a) { // the future inputs are upstream
  const dx = 15, x0 = lake.left + 4, p = []; for (let i = -1; x0 - (i - a) * dx > -dx; i++) { const z = sim.z[(t + i + WINDOW) % WINDOW]; p.push([x0 - (i - a) * dx, lake.cy - z * (lake.hi - 9)]); }
  ctx.save(); ctx.beginPath(); ctx.rect(0, 0, x0, H); ctx.clip(); line(p, INK, 1.6); ctx.fillStyle = INK; for (const q of p) { ctx.beginPath(); ctx.arc(q[0], q[1], 2.4, 0, 7); ctx.fill(); } ctx.restore();
}
function drawOutput(t, a) { // the past outputs are downstream
  const dx = 11, x0 = lake.right - 2, y = v => lake.cy - (Math.max(-0.08, Math.min(1.08, (v - sim.yl) / (sim.yh - sim.yl))) - 0.5) * 2 * (lake.ho - 12);
  const path = s => { const p = []; for (let i = -1; x0 + (i + a) * dx < W + dx && t - i >= 0; i++) p.push([x0 + (i + a) * dx, y(s[Math.min(t - i, WINDOW - 1)])]); return p; };
  ctx.save(); ctx.beginPath(); ctx.rect(x0, 0, W, H); ctx.clip(); line(path(sim.y), TRUE, 6); const p = sim.pLive || sim.p; if (p) line(path(p), spec.model === "linear" ? OCH : MAG, 2.2); ctx.restore();
}

// ------------------------------------------------------------------ throwing a stone: the echo state property
cv.addEventListener("click", ev => {
  if (!sim || tau > WINDOW - 60) return;
  const b = cv.getBoundingClientRect(), x = ev.clientX - b.left, y = ev.clientY - b.top; if (Math.hypot((x - lake.cx) / lake.rx, (y - lake.cy) / lake.ry) > 1.15) return;
  const t = Math.floor(tau) + 1, near = [], push = []; neurons.forEach((n, i) => { const q = Math.exp(-((n.x - x) ** 2 + (n.y - y) ** 2) / (2 * (lake.ry * 0.38) ** 2)); if (q > 0.03) { near.push(i); push.push(2.2 * q * (sim.hi[i] - sim.lo[i])); } });
  if (!near.length) return; const fresh = !stone; stone = { t, peak: 0, ready: false }; rings.push({ x, y, age: 0 });
  worker.postMessage({ type: "stone", id: run, t, neurons: near, push, W: sim.W, fresh }); if (paused) toggle();
});
function forget() { // what remains of the disturbance, in % of its largest value
  if (!stone?.ready) return; const { S, S0, k } = sim, t = Math.floor(tau); if (t < stone.t) return; let d = 0; for (let i = 0; i < k; i++) d += (S[t * k + i] - S0[t * k + i]) ** 2; d = Math.sqrt(d); stone.peak = Math.max(stone.peak, d);
  const q = 100 * d / (stone.peak || 1); $("hint").textContent = q < 1 ? "The lake has forgotten the disturbance" : `Disturbance left: ${q.toFixed(0)}%`;
}

// ------------------------------------------------------------------ animation
let last = 0, lastStep = -1;
function frame(now) {
  const dt = Math.min(0.05, (now - last) / 1000); last = now;
  if (sim && queue.length && now - lastFit > (still ? 0 : 420)) { lastFit = now; apply(queue.shift()); }
  if (!paused && sim && visible) {
    tau += dt * 2.6; if (tau >= WINDOW - 2) { tau = 0; sim.S = sim.S0; sim.pLive = null; stone = null; }
    rings.forEach(r => r.age += dt); rings = rings.filter(r => r.age < 1.8); draw(); if (Math.floor(tau) !== lastStep) { lastStep = Math.floor(tau); forget(); }
  }
  requestAnimationFrame(frame);
}
let visible = true; new IntersectionObserver(e => { visible = e[0].isIntersecting; }).observe(cv);
function toggle() { paused = !paused; $("pause").textContent = paused ? "Play" : "Pause"; $("pause").setAttribute("aria-pressed", paused); }
new ResizeObserver(() => { const b = cv.getBoundingClientRect(), dpr = Math.min(devicePixelRatio || 1, 2); W = b.width; H = b.height; cv.width = W * dpr; cv.height = H * dpr; makeLake(); draw(); drawCurve(); charts(); }).observe(cv);

// ------------------------------------------------------------------ charts (SVG)
const LOG = Math.log10;
function chart(svg, { x0, x1, y0, y1, xt, yt, xl, logx = true, xf = v => v.toLocaleString("en"), series, words, m = [22, 12, 40, 42] }) {
  const w = svg.clientWidth, h = svg.clientHeight; if (!w || !h) return; svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  const lx = logx ? LOG : v => v, X = v => m[3] + (lx(v) - lx(x0)) / (lx(x1) - lx(x0)) * (w - m[1] - m[3]), Y = v => m[0] + (LOG(y1) - LOG(Math.max(y0, Math.min(y1, v)))) / (LOG(y1) - LOG(y0)) * (h - m[0] - m[2]);
  let s = `<rect x="${m[3]}" y="${Y(0.05)}" width="${w - m[1] - m[3]}" height="${h - m[2] - Y(0.05)}" fill="#cfe6f0"/>`;
  for (const v of yt) s += `<line x1="${m[3]}" x2="${w - m[1]}" y1="${Y(v)}" y2="${Y(v)}" stroke="${INK}" stroke-opacity="${v === 1 ? .8 : .16}" ${v === 1 ? 'stroke-dasharray="5 4"' : ""}/><text x="${m[3] - 8}" y="${Y(v) + 5}" text-anchor="end">${v}</text>`;
  for (const v of xt) s += `<line x1="${X(v)}" x2="${X(v)}" y1="${h - m[2]}" y2="${h - m[2] + 5}" stroke="${INK}"/><text x="${X(v)}" y="${h - m[2] + 20}" text-anchor="middle">${xf(v)}</text>`;
  s += `<line x1="${m[3]}" x2="${w - m[1]}" y1="${h - m[2]}" y2="${h - m[2]}" stroke="${INK}"/><text x="${w - m[1]}" y="${h - 3}" text-anchor="end">${xl}</text>`;
  if (words) s += `<text x="${w - m[1] - 6}" y="${Y(1) - 10}" text-anchor="end">no better than a constant</text><text x="${w - m[1] - 6}" y="${h - m[2] - 8}" text-anchor="end">learned: below 0.05</text>`;
  for (const q of series) {
    const P = q.d.map(v => `${X(v[0]).toFixed(1)},${Y(v[1]).toFixed(1)}`);
    if (q.d[0]?.length > 3) s += `<polygon points="${q.d.map(v => `${X(v[0])},${Y(v[3])}`).concat([...q.d].reverse().map(v => `${X(v[0])},${Y(v[2])}`)).join(" ")}" fill="${q.c}" opacity=".2"/>`;
    s += `<polyline points="${P.join(" ")}" fill="none" stroke="${q.c}" stroke-width="${q.w || 2.2}" ${q.dash ? 'stroke-dasharray="7 5"' : ""} stroke-linejoin="round"/>`;
    if (!q.dash && !q.plain) s += q.d.map((v, i) => `<circle cx="${X(v[0])}" cy="${Y(v[1])}" r="4.6" fill="${q.hollow ? "#f7fbfd" : q.c}" stroke="${q.c}" stroke-width="2"><title>${q.name}, ${xf(v[0])}: error ${fmtE(v[1])}</title></circle>`).join("");
    if (q.label && q.d.length) { const v = q.d[q.at ?? q.d.length - 1]; s += `<text class="b" x="${X(v[0]) + (q.lx ?? 0)}" y="${Y(v[1]) + (q.ly ?? -11)}" text-anchor="${q.anchor || "end"}" style="fill:${q.c}">${q.label}</text>`; }
  }
  svg.innerHTML = s;
}
function drawCurve() {
  const c = spec || config(), col = c.model === "linear" ? OCH : MAG, b = sim?.bound, d = shown.map(f => [f.T, Math.max(f.test, 0.0011)]), tr = shown.map(f => [f.T, Math.max(f.train, 0.0011)]), out = [];
  if (b != null) out.push({ d: [[20, Math.max(b, 0.0011)], [5000, Math.max(b, 0.0011)]], c: INK, dash: true, w: 1.6, label: b < 0.0011 ? "best possible: below 0.001" : "best possible for this network", at: 0, lx: 6, ly: b > 0.5 ? 17 : -7, anchor: "start" });
  if (tr.length) out.push({ d: tr, c: SOFT, plain: true, w: 1.4, label: d.length > 2 && tr.at(-1)[1] / d.at(-1)[1] < 0.75 ? "training" : "", ly: 18 });
  out.push({ d, c: col, name: "steps", label: d.length ? "new data" : "" });
  chart($("curve"), { x0: 20, x1: 5000, y0: 0.001, y1: 2.2, xt: [20, 100, 500, 5000], yt: [0.001, 0.01, 0.05, 1], xl: "training steps", series: out, m: [14, 12, 40, 44] });
}
let results = null, tab = "garch";
const CAP = {
  garch: "The state-affine network learns the volatility with 40 neurons. The linear one never does: the volatility depends on the squared input, and a linear network cannot tell a large positive input from a large negative one.",
  narma10: "Below 40 neurons, the linear network is ahead. Then it stops at 0.14, while the state-affine one keeps improving and learns the series with 320 neurons.",
  state: "Learned by the state-affine network with 80 neurons. The linear one stops at 0.11.",
  input: "Not learned. The series jumps when the input crosses zero, and the state-affine network is continuous. Its low degree and the random draw also limit it.",
  sine: "The two curves are on top of each other: with ω = 3, no size helps.",
};
function charts() {
  if (!results) return; const r = results.size[tab], same = tab === "sine";
  chart($("chartSize"), { x0: 5, x1: 640, y0: 0.004, y1: 2.2, xt: [5, 20, 80, 320], yt: [0.01, 0.05, 0.1, 1], xl: "number of neurons", words: true, series: [
    { d: r.linear, c: OCH, hollow: true, name: "Linear", label: "linear", ly: tab === "garch" || same ? 22 : -12, at: tab === "garch" || same ? 1 : 7 }, { d: r.sas, c: MAG, name: "State-affine", label: "state-affine", at: same ? 5 : 7, ly: same ? 22 : tab === "garch" || tab === "state" ? -12 : 24 }] });
  const f = results.frequency; chart($("chartFreq"), { x0: 0.5, x1: 3, y0: 0.001, y1: 2.2, xt: [0.5, 1, 1.5, 2, 2.5, 3], yt: [0.001, 0.01, 0.05, 0.1, 1], xl: "frequency ω", logx: false, xf: v => String(v), words: true, series: [
    { d: results.limit.linear, c: OCH, dash: true, w: 1.6 }, { d: results.limit.sas.filter(v => v[1] >= 0.001), c: MAG, dash: true, w: 1.8, label: "limit, state-affine", at: 26, lx: 10, ly: 14, anchor: "start" },
    { d: f.linear, c: OCH, hollow: true, name: "Linear, ω", label: "linear", at: 1, lx: -10, ly: -4 }, { d: f.sas, c: MAG, name: "State-affine, ω", label: "state-affine", at: 2, lx: 12, ly: 14, anchor: "start" }] });
  $("capSize").textContent = CAP[tab];
}
for (const [k, n] of Object.entries(NAMES)) { const b = document.createElement("button"); b.type = "button"; b.textContent = k === "sine" ? "Sine, ω = 3" : n; b.setAttribute("aria-pressed", k === tab); b.onclick = () => { tab = k; [...$("sizeTabs").children].forEach(e => e.setAttribute("aria-pressed", e === b)); charts(); }; $("sizeTabs").append(b); }

// ------------------------------------------------------------------ routes
const ROUTES = [
  ["See what a linear network misses", "Volatility rises after a large input, whatever its sign. A linear network answers with a constant. A state-affine one multiplies its state by the input, and follows.", [["Linear", { target: "garch", model: "linear" }], ["State-affine", { target: "garch" }]]],
  ["Oscillate too fast", "Same network, same data. Only the frequency of the target changes. Look at the dashed line on the learning curve: a network of this kind could do much better, but not one drawn at random.", [["ω = 0.5", { target: "sine", omega: 0.5 }], ["ω = 1.5", { target: "sine", omega: 1.5 }], ["ω = 3", { target: "sine", omega: 3 }]]],
  ["Disturb the lake", "Click the water to push a few neurons. The prediction goes wrong, then recovers: the network forgets everything but its input. With a gain above 1, nothing guarantees it: at 1.05, the state of this linear network explodes.", [["Gain 0.9", { model: "linear", size: 0.9 }], ["Gain 1.05", { model: "linear", size: 1.05 }]]],
  ["Lose the memory", "A₀ carries the past, A₁ multiplies it by the input. Give all the gain to A₁ and the past fades at once. Give it nothing and the network cannot multiply two inputs.", [["All to A₁", { split: 0.95 }], ["Nothing to A₁", { split: 0 }], ["The balance", {}]]],
  ["Cross a jump", "Two almost identical rules. In one, the sign of the past decides; in the other, the sign of the input, which makes the series jump. Only the first one is learned.", [["No jump", { target: "state" }], ["A jump", { target: "input" }]]],
];
for (const [h, p, go] of ROUTES) { const li = document.createElement("li"); li.innerHTML = `<h3>${h}</h3><p>${p}</p><div class="go"></div>`; for (const [n, o] of go) { const b = document.createElement("button"); b.type = "button"; b.textContent = n; b.onclick = () => set(o); li.lastChild.append(b); } $("routes").append(li); }

form.addEventListener("input", ev => { if (ev.target.name === "model") $("size").value = ev.target.value === "linear" ? 0.9 : 0.95; $("hint").textContent = "Click the lake to disturb it"; start(); });
form.addEventListener("submit", ev => ev.preventDefault());
$("redraw").onclick = () => { seed++; start(); };
$("replay").onclick = () => { if (!sim || !shown.length) return; queue = [...shown, ...queue]; shown = []; sim.p = sim.pLive = null; lastFit = performance.now(); drawCurve(); };
$("pause").onclick = toggle; if (paused) $("pause").textContent = "Play";
fetch("results.json").then(r => r.json()).then(j => { results = j; charts(); });
document.fonts.ready.then(draw); start(); requestAnimationFrame(frame);
