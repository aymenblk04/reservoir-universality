import { createScene } from "./scene.js";
import { C, initDesign, onDesign } from "./theme.js";
const $ = id => document.getElementById(id);
const SIZES = [5, 10, 20, 40, 80, 160, 320], STEPS = 400, still = matchMedia("(prefers-reduced-motion: reduce)").matches, clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v));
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
  $("omegaRow").hidden = $("waveBox").hidden = c.target !== "sine"; $("key").hidden = c.target === "sine"; $("about").textContent = ABOUT[c.target]; document.body.classList.toggle("is-linear", c.model === "linear"); scene?.setColor(c.model === "linear" ? C.linear : C.sas);
  form.querySelectorAll(".sas").forEach(e => { e.classList.toggle("off", c.model === "linear"); e.querySelectorAll("input").forEach(i => i.disabled = c.model === "linear"); });
}
function set(o) { // from a route: change some settings, keep the others at their defaults
  const d = { target: "narma10", omega: 1, model: "sas", N: 160, split: 0.15, deg: "1,2", ...o }; d.size ??= d.model === "linear" ? 0.9 : 0.95;
  for (const k of ["target", "model", "deg"]) form.querySelector(`input[name=${k}][value="${d[k]}"]`).checked = true;
  $("omega").value = d.omega; $("N").value = SIZES.indexOf(d.N); $("size").value = d.size; $("split").value = d.split;
  start(); document.querySelector(".station").scrollIntoView({ behavior: still ? "auto" : "smooth" });
}

// ------------------------------------------------------------------ worker and learning
const worker = new Worker("core.js");
let run = 0, sim = null, queue = [], shown = [], lastFit = 0, tau = 0, paused = still, stone = null, spec = null, timer, scene = null;
function start() {
  labels(); clearTimeout(timer);
  timer = setTimeout(() => {
    spec = config(); run++; queue = []; shown = []; sim = null; stone = null;
    $("err").textContent = "…"; $("verdict").textContent = "drawing the network"; drawCurve(); worker.postMessage({ type: "run", id: run, config: spec });
  }, 160);
}
worker.onmessage = ({ data: m }) => {
  if (m.id !== run) return;
  if (m.type === "ready") {
    const { k, S, threads: { from, coef } } = m; sim = { ...m, S0: S, p: null, W: null, lo: new Float32Array(k).fill(1e9), hi: new Float32Array(k).fill(-1e9), sd: new Float32Array(k), top: 1e-9 };
    for (let i = 0; i < k; i++) { let a = 0, b = 0; for (let t = 0; t < STEPS; t++) { const v = S[t * k + i]; a += v; b += v * v; if (v < sim.lo[i]) sim.lo[i] = v; if (v > sim.hi[i]) sim.hi[i] = v; } sim.sd[i] = Math.sqrt(Math.max(0, b / STEPS - (a / STEPS) ** 2)); }
    const all = []; for (let t = 1; t < STEPS; t += 9) for (let e = 0; e < from.length; e++) all.push(Math.abs(signal(coef[e], sim.z[t], S[(t - 1) * k + from[e]]))); all.sort((a, b) => a - b); sim.top = all[Math.floor(all.length * 0.97)] || 1e-9;
    sim.yl = Math.min(...m.y); sim.yh = Math.max(...m.y); tau = 150; lastFit = 0; $("verdict").textContent = "learning"; scene?.setNetwork(m); draw();
  } else if (m.type === "fit") queue.push(m);
  else if (m.type === "diverged") { sim = null; $("err").textContent = "∞"; $("verdict").textContent = "the state explodes: the gain is too large"; draw(); }
  else if (m.type === "stone" && sim && stone) { sim.S = m.S; if (m.p) sim.pLive = m.p; stone.ready = true; }
};
const signal = (coef, z, x) => { let s = 0, zk = 1; for (const c of coef) { s += zk * c; zk *= z; } return s * x; };
function apply(f) {
  shown.push(f); sim.p = f.p; sim.pLive = null; sim.W = f.W; $("err").textContent = fmtE(f.test);
  const share = Array.from(sim.sd, (s, i) => Math.abs(f.W[i]) * s), top = Math.max(...share) || 1; sim.share = share.map(v => v / top); scene?.setReadout(sim.share);
  const last = f.T >= 5000, ok = f.test <= 0.05;
  $("verdict").textContent = !last ? `after ${f.T.toLocaleString("en")} steps` : ok ? "learned: below 0.05" : f.test > 0.95 ? "no better than a constant" : "not learned: above 0.05";
  drawCurve(); if (still || paused) draw();
}

// ------------------------------------------------------------------ one frame: the sphere and the scope
const scope = $("scope"), ctx = scope.getContext("2d"); let W = 0, H = 0;
function draw() {
  const t = Math.min(STEPS - 2, Math.floor(tau)), a = tau - t, e = a * a * (3 - 2 * a);
  if (sim) {
    const { S, k, lo, hi, z, threads: { from, coef } } = sim, v = new Float32Array(k), f = new Float32Array(from.length), y = i => 2 * clamp((i - sim.yl) / (sim.yh - sim.yl), -0.1, 1.1) - 1, p = sim.pLive || sim.p, past = (s, g) => Array.from({ length: 26 }, (_, i) => t - i >= 0 ? g(s[t - i]) : null);
    for (let i = 0; i < k; i++) v[i] = clamp(((S[t * k + i] * (1 - e) + S[(t + 1) * k + i] * e) - lo[i]) / (hi[i] - lo[i] || 1));
    for (let q = 0; q < f.length; q++) f[q] = clamp(Math.abs(signal(coef[q], z[t + 1], S[t * k + from[q]])) / sim.top);
    scene?.setState(v, f); scene?.setStreams(Array.from({ length: 26 }, (_, i) => z[t + 1 + i] ?? null), past(sim.y, y), p && past(p, y), a);
  }
  drawScope(t, a); drawWave(t, a);
}
function drawScope(t, a) {
  if (!W) return; const dpr = Math.min(devicePixelRatio || 1, 2); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, H); if (!sim) return;
  const dx = W < 500 ? 5 : 8, n = Math.ceil(W / dx) + 2, x1 = W - 26, X = i => x1 - (t + a - i) * dx, i0 = Math.max(0, t - n), on = spec.model === "linear" ? C.linear : C.sas, Y = v => 160 - clamp((v - sim.yl) / (sim.yh - sim.yl), -0.06, 1.06) * 82;
  ctx.fillStyle = C.mute; for (let i = i0; i <= t; i++) { const h = sim.z[i] * 17; ctx.globalAlpha = 0.35 + 0.65 * clamp(1 - (t - i) / 60); ctx.fillRect(X(i) - 0.75, 30 - Math.max(h, 0), 1.5, Math.max(1, Math.abs(h))); } ctx.globalAlpha = 1;
  const line = (s, c, w, glow) => { ctx.beginPath(); for (let i = i0; i <= t; i++) ctx.lineTo(X(i), Y(s[i])); ctx.lineTo(x1, Y(s[t] * (1 - a) + s[t + 1] * a)); ctx.strokeStyle = c; ctx.lineWidth = w; ctx.lineJoin = "round"; ctx.shadowColor = c; ctx.shadowBlur = C.light ? 0 : glow; ctx.stroke(); ctx.shadowBlur = 0; };
  line(sim.y, C.truth, 5, 0); const p = sim.pLive || sim.p; if (p) { line(p, on, 1.6, 9); ctx.beginPath(); ctx.arc(x1, Y(p[t] * (1 - a) + p[t + 1] * a), 3.5, 0, 7); ctx.fillStyle = C.light ? on : "#fff"; ctx.shadowColor = on; ctx.shadowBlur = C.light ? 0 : 16; ctx.fill(); ctx.shadowBlur = 0; }
}

const wave = $("wave"), wx = wave.getContext("2d");
function drawWave(t, a) { // sine only: the target as a function of u, and the predictions
  if (spec?.target !== "sine") return; const w = wave.clientWidth, h = wave.clientHeight, dpr = Math.min(devicePixelRatio || 1, 2); if (!w) return;
  if (wave.width !== Math.round(w * dpr) || wave.height !== Math.round(h * dpr)) { wave.width = Math.round(w * dpr); wave.height = Math.round(h * dpr); }
  wx.setTransform(dpr, 0, 0, dpr, 0, 0); wx.clearRect(0, 0, w, h); const X = u => (u + 3.6) / 7.2 * w, Y = v => (h - 18) / 2 - clamp(v, -1.35, 1.35) * (h - 18) / 2.75;
  wx.strokeStyle = C.grid; wx.lineWidth = 1; wx.beginPath(); wx.moveTo(0, Y(0)); wx.lineTo(w, Y(0)); wx.stroke(); wx.fillStyle = C.mute; wx.font = "12px 'Geist Mono', monospace"; wx.textAlign = "center"; for (const u of [-3, 0, 3]) wx.fillText(u === 0 ? "u = 0" : String(u), X(u), h - 2);
  if (!sim?.u) return; const p = sim.pLive || sim.p;
  wx.strokeStyle = C.ink; wx.lineWidth = 1.6; wx.globalAlpha = 0.85; wx.beginPath(); for (let x = 0; x <= w; x += 1.5) wx.lineTo(x, Y(Math.sin(spec.omega * (x / w * 7.2 - 3.6)))); wx.stroke();
  if (!p) { wx.globalAlpha = 1; return; } const on = spec.model === "linear" ? C.linear : C.sas; wx.fillStyle = on; wx.globalAlpha = 0.6; for (let i = 0; i < STEPS; i++) { wx.beginPath(); wx.arc(X(sim.u[i]), Y(p[i]), 1.7, 0, 7); wx.fill(); }
  wx.globalAlpha = 1; const u = sim.u[t], v = p[t]; wx.strokeStyle = on; wx.beginPath(); wx.moveTo(X(u), Y(Math.sin(spec.omega * u))); wx.lineTo(X(u), Y(v)); wx.stroke(); wx.fillStyle = C.light ? on : "#fff"; wx.shadowColor = on; wx.shadowBlur = C.light ? 0 : 14; wx.beginPath(); wx.arc(X(u), Y(v), 3.6, 0, 7); wx.fill(); wx.shadowBlur = 0; // the current step
}

// ------------------------------------------------------------------ disturbing a neuron: the echo state property
function disturb(i0, pos) {
  if (!sim) return; if (tau > STEPS - 90) { tau = 40; sim.S = sim.S0; sim.pLive = null; stone = null; }
  const t = Math.floor(tau) + 1, neurons = [], push = []; pos.forEach((p, i) => { const q = Math.exp(-p.distanceToSquared(pos[i0]) / 0.35); if (q > 0.03) { neurons.push(i); push.push(2.2 * q * (sim.hi[i] - sim.lo[i])); } });
  const fresh = !stone; stone = { t, peak: 0, ready: false }; worker.postMessage({ type: "stone", id: run, t, neurons, push, W: sim.W, fresh }); if (paused) toggle();
}
function forget() { // what remains of the disturbance, in % of its largest value
  if (!stone?.ready) return; const { S, S0, k } = sim, t = Math.floor(tau); if (t < stone.t) return; let d = 0; for (let i = 0; i < k; i++) d += (S[t * k + i] - S0[t * k + i]) ** 2; d = Math.sqrt(d); stone.peak = Math.max(stone.peak, d);
  const q = 100 * d / (stone.peak || 1); $("hint").textContent = q < 1 ? "The network has forgotten the disturbance" : `Disturbance left: ${q.toFixed(0)}%`;
}

// ------------------------------------------------------------------ animation
try { scene = createScene($("scene"), disturb); } catch { $("hint").textContent = "The 3D view needs WebGL. Everything else works without it."; }
let last = 0, lastStep = -1, visible = true;
function frame(now) {
  const dt = Math.min(0.05, (now - last) / 1000); last = now;
  if (sim && queue.length && now - lastFit > (still ? 0 : 420)) { lastFit = now; apply(queue.shift()); }
  if (visible) {
    if (!paused && sim) { tau += dt * 2.6; if (tau >= STEPS - 2) { tau = 0; sim.S = sim.S0; sim.pLive = null; stone = null; } draw(); if (Math.floor(tau) !== lastStep) { lastStep = Math.floor(tau); forget(); } }
    scene?.render(dt, tau % 1 * 1.3 - 0.15, !paused);
  }
  requestAnimationFrame(frame);
}
new IntersectionObserver(e => { visible = e.some(v => v.isIntersecting); }).observe(document.querySelector(".station"));
function toggle() { paused = !paused; $("pause").textContent = paused ? "Play" : "Pause"; $("pause").setAttribute("aria-pressed", paused); }

// ------------------------------------------------------------------ charts (SVG)
const LOG = Math.log10;
function chart(svg, { x0, x1, y0, y1, xt, yt, xl, logx = true, xf = v => v.toLocaleString("en"), series, words, m = [22, 12, 40, 48] }) {
  const w = svg.clientWidth, h = svg.clientHeight; if (!w || !h) return; svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  const lx = logx ? LOG : v => v, X = v => m[3] + (lx(v) - lx(x0)) / (lx(x1) - lx(x0)) * (w - m[1] - m[3]), Y = v => m[0] + (LOG(y1) - LOG(Math.max(y0, Math.min(y1, v)))) / (LOG(y1) - LOG(y0)) * (h - m[0] - m[2]);
  let s = `<rect x="${m[3]}" y="${Y(0.05)}" width="${w - m[1] - m[3]}" height="${h - m[2] - Y(0.05)}" fill="${C.ink}" fill-opacity=".05"/>`;
  for (const v of yt) s += `<line x1="${m[3]}" x2="${w - m[1]}" y1="${Y(v)}" y2="${Y(v)}" stroke="${C.ink}" stroke-opacity="${v === 1 ? .5 : .1}" ${v === 1 ? 'stroke-dasharray="5 4"' : ""}/><text x="${m[3] - 8}" y="${Y(v) + 5}" text-anchor="end">${v}</text>`;
  for (const v of xt) s += `<line x1="${X(v)}" x2="${X(v)}" y1="${h - m[2]}" y2="${h - m[2] + 5}" stroke="${C.ink}"/><text x="${X(v)}" y="${h - m[2] + 20}" text-anchor="middle">${xf(v)}</text>`;
  s += `<line x1="${m[3]}" x2="${w - m[1]}" y1="${h - m[2]}" y2="${h - m[2]}" stroke="${C.ink}"/><text x="${w - m[1]}" y="${h - 3}" text-anchor="end">${xl}</text>`;
  if (words) s += `<text x="${w - m[1] - 6}" y="${Y(1) - 10}" text-anchor="end">no better than a constant</text><text x="${w - m[1] - 6}" y="${h - m[2] - 8}" text-anchor="end">learned: below 0.05</text>`;
  for (const q of series) {
    const P = q.d.map(v => `${X(v[0]).toFixed(1)},${Y(v[1]).toFixed(1)}`);
    if (q.d[0]?.length > 3) s += `<polygon points="${q.d.map(v => `${X(v[0])},${Y(v[3])}`).concat([...q.d].reverse().map(v => `${X(v[0])},${Y(v[2])}`)).join(" ")}" fill="${q.c}" opacity=".2"/>`;
    s += `<polyline points="${P.join(" ")}" fill="none" stroke="${q.c}" stroke-width="${q.w || 2.2}" ${q.dash ? 'stroke-dasharray="7 5"' : ""} stroke-linejoin="round"/>`;
    if (!q.dash && !q.plain) s += q.d.map((v, i) => `<circle cx="${X(v[0])}" cy="${Y(v[1])}" r="${q.r || 4.2}" fill="${q.hollow ? C.bg : q.c}" stroke="${q.c}" stroke-width="2"><title>${q.name}, ${xf(v[0])}: error ${fmtE(v[1])}</title></circle>`).join("");
    if (q.label && q.d.length) { const v = q.d[q.at ?? q.d.length - 1]; s += `<text class="b" x="${X(v[0]) + (q.lx ?? 0)}" y="${Y(v[1]) + (q.ly ?? -11)}" text-anchor="${q.anchor || "end"}" style="fill:${q.c}">${q.label}</text>`; }
  }
  svg.innerHTML = s;
}
function drawCurve() {
  const c = spec || config(), col = c.model === "linear" ? C.linear : C.sas, b = sim?.bound, d = shown.map(f => [f.T, Math.max(f.test, 0.0011)]), tr = shown.map(f => [f.T, Math.max(f.train, 0.0011)]), out = [];
  if (b != null) out.push({ d: [[20, Math.max(b, 0.0011)], [5000, Math.max(b, 0.0011)]], c: C.ink, dash: true, w: 1.6, label: b < 0.0011 ? "best possible: below 0.001" : $("curve").clientWidth < 250 ? "best possible" : "best possible for this network", at: 0, lx: 6, ly: b > 0.5 ? 17 : -7, anchor: "start" });
  if (tr.length) out.push({ d: tr, c: C.mute, plain: true, w: 1.4, label: d.length > 2 && tr.at(-1)[1] / d.at(-1)[1] < 0.75 ? "training" : "", ly: 18 });
  out.push({ d, c: col, r: 3, name: "steps", label: d.length ? "new data" : "" });
  chart($("curve"), { x0: 20, x1: 5000, y0: 0.001, y1: 2.2, xt: [20, 100, 500, 5000], yt: [0.001, 0.01, 0.05, 1], xl: "training steps", series: out, m: [14, 8, 40, 46] });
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
    { d: r.linear, c: C.linear, hollow: true, name: "Linear", label: "linear", ly: tab === "garch" || same ? 22 : -12, at: tab === "garch" || same ? 1 : 7 }, { d: r.sas, c: C.sas, name: "State-affine", label: "state-affine", at: same ? 5 : 7, ly: same ? 22 : tab === "garch" || tab === "state" ? -12 : 24 }] });
  const f = results.frequency; chart($("chartFreq"), { x0: 0.5, x1: 3, y0: 0.001, y1: 2.2, xt: [0.5, 1, 1.5, 2, 2.5, 3], yt: [0.001, 0.01, 0.05, 0.1, 1], xl: "frequency ω", logx: false, xf: v => String(v), words: true, series: [
    { d: results.limit.linear, c: C.linear, dash: true, w: 1.6 }, { d: results.limit.sas.filter(v => v[1] >= 0.001), c: C.sas, dash: true, w: 1.8, label: "limit, state-affine", at: 26, lx: 10, ly: 14, anchor: "start" },
    { d: f.linear, c: C.linear, hollow: true, name: "Linear, ω", label: "linear", at: 1, lx: -10, ly: -4 }, { d: f.sas, c: C.sas, name: "State-affine, ω", label: "state-affine", at: 2, lx: 12, ly: 14, anchor: "start" }] });
  $("capSize").textContent = CAP[tab];
}
for (const [k, n] of Object.entries(NAMES)) { const b = document.createElement("button"); b.type = "button"; b.textContent = k === "sine" ? "Sine, ω = 3" : n; b.setAttribute("aria-pressed", k === tab); b.onclick = () => { tab = k; [...$("sizeTabs").children].forEach(e => e.setAttribute("aria-pressed", e === b)); charts(); }; $("sizeTabs").append(b); }

// ------------------------------------------------------------------ routes
const ROUTES = [
  ["See what a linear network misses", "Volatility rises after a large input, whatever its sign. A linear network answers with a constant. A state-affine one multiplies its state by the input, and follows.", [["Linear", { target: "garch", model: "linear" }], ["State-affine", { target: "garch" }]]],
  ["Oscillate too fast", "Same network, same data. Only the frequency of the target changes. The points show what the network answers: they follow the first wave, then collapse to zero. Look at the dashed line on the learning curve: a network of this kind could do much better, but not one drawn at random.", [["ω = 0.5", { target: "sine", omega: 0.5 }], ["ω = 1.5", { target: "sine", omega: 1.5 }], ["ω = 3", { target: "sine", omega: 3 }]]],
  ["Disturb the network", "Click a neuron to push it and its neighbours. The prediction goes wrong, then recovers: the network forgets everything but its input. With a gain above 1, nothing guarantees it: at 1.05, the state of this linear network explodes.", [["Gain 0.9", { model: "linear", size: 0.9 }], ["Gain 1.05", { model: "linear", size: 1.05 }]]],
  ["Lose the memory", "A₀ carries the past, A₁ multiplies it by the input. Give all the gain to A₁ and the past fades at once. Give it nothing and the network cannot multiply two inputs.", [["All to A₁", { split: 0.95 }], ["Nothing to A₁", { split: 0 }], ["The balance", {}]]],
  ["Cross a jump", "Two almost identical rules. In one, the sign of the past decides; in the other, the sign of the input, which makes the series jump. Only the first one is learned.", [["No jump", { target: "state" }], ["A jump", { target: "input" }]]],
];
for (const [h, p, go] of ROUTES) { const li = document.createElement("li"); li.innerHTML = `<h3>${h}</h3><p>${p}</p><div class="go"></div>`; for (const [n, o] of go) { const b = document.createElement("button"); b.type = "button"; b.textContent = n; b.onclick = () => set(o); li.lastChild.append(b); } $("routes").append(li); }

form.addEventListener("input", ev => { if (ev.target.name === "model") $("size").value = ev.target.value === "linear" ? 0.9 : 0.95; $("hint").textContent = "Drag to turn, click a neuron to disturb it"; start(); });
form.addEventListener("submit", ev => ev.preventDefault());
$("redraw").onclick = () => { seed++; start(); };
$("replay").onclick = () => { if (!sim || !shown.length) return; queue = [...shown, ...queue]; shown = []; sim.p = sim.pLive = null; sim.share = null; scene?.setReadout(null); lastFit = performance.now(); drawCurve(); };
$("pause").onclick = toggle; if (paused) $("pause").textContent = "Play";
fetch("results.json").then(r => r.json()).then(j => { results = j; charts(); });
function resize() { const b = scope.getBoundingClientRect(), dpr = Math.min(devicePixelRatio || 1, 2); W = b.width; H = b.height; scope.width = W * dpr; scope.height = H * dpr; scene?.resize(); draw(); drawCurve(); charts(); }
new ResizeObserver(resize).observe(document.querySelector(".station")); new ResizeObserver(resize).observe(scope);
onDesign(() => { scene?.setDesign(C); if (sim) { scene?.setNetwork(sim); if (sim.share) scene?.setReadout(sim.share); } labels(); resize(); });
initDesign(); start(); requestAnimationFrame(frame);
