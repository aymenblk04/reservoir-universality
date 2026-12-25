/* The figures of the guide. The simulation is the one of the main page (core.js, loaded as a script). */
import { C, initDesign, onDesign } from "./theme.js";
const $ = id => document.getElementById(id), clamp = (v, a, b) => Math.max(a, Math.min(b, v)), figures = [];
const fr = () => document.documentElement.lang === "fr", T = (e, f) => fr() ? f : e, num = (v, d = 2) => Number.isFinite(v) ? v.toFixed(d).replace(".", fr() ? "," : ".").replace("-", "−") : "∞", err = e => num(e, e < 0.0995 ? 3 : 2);
const net = (c, seed) => drawReservoir(c, rng(seed)), inputs = (n, seed) => { const g = rng(seed); return Float64Array.from({ length: n }, () => 2 * g.u() - 1); };

// ------------------------------------------------------------------ drawing
function paint(id, f) { // f(ctx, width, height), redrawn when the size, the design or the language changes
  const el = $(id), draw = () => { const w = el.clientWidth, h = el.clientHeight, r = Math.min(devicePixelRatio || 1, 2); if (!w) return; el.width = w * r; el.height = h * r; const x = el.getContext("2d"); x.scale(r, r); x.font = "14px Geist, sans-serif"; x.lineJoin = "round"; f(x, w, h); };
  figures.push(draw); new ResizeObserver(draw).observe(el); return draw;
}
const line = (x, n, X, Y, colour, width = 2, dash = []) => { x.beginPath(); for (let i = 0; i < n; i++) x.lineTo(X(i), Y(i)); x.strokeStyle = colour; x.lineWidth = width; x.setLineDash(dash); x.stroke(); x.setLineDash([]); };
const text = (x, s, px, py, colour = C.mute, align = "left") => { x.fillStyle = colour; x.textAlign = align; x.fillText(s, px, py); };
const rule = (x, w, y) => line(x, 2, i => i * w, () => y, C.grid, 1);
function bars(x, z, X, y0, size, hot = -1, run = 1) { const w = Math.max(1.5, (X(1) - X(0)) * 0.45); z.forEach((v, i) => { x.fillStyle = i >= 0 && hot >= 0 && (i >= hot && i < hot + run) ? C.sas : C.mute; const h = v * size; x.fillRect(X(i) - w / 2, y0 - Math.max(h, 0), w, Math.max(1.5, Math.abs(h))); }); }

// ------------------------------------------------------------------ learning, with the protocol of core.js: penalty chosen on a validation series
function learn(c, seed, Ttrain = 2000, Teval = 1000) {
  const g = rng(seed), res = drawReservoir(c, g), n = res.N + 1, set = k => { const s = series(c.target, c.omega, WASH + k, g), X = states(res, s.z).subarray(WASH * n); return { X, z: s.z.slice(WASH), y: s.y.slice(WASH), all: s.z }; };
  const tr = set(Ttrain), va = set(Teval), te = set(Teval), W = solve(tr, n, va); const p = predict(te.X, W, n, 0, Teval);
  return { res, n, W, te, p, error: nmse(te.y, p) };
}
function solve(tr, n, va) {
  const G = new Float64Array(n * n), b = new Float64Array(n); for (let t = 0; t < tr.y.length; t++) for (let i = 0, o = t * n; i < n; i++) { const a = tr.X[o + i]; b[i] += a * tr.y[t]; for (let j = 0; j <= i; j++) G[i * n + j] += a * tr.X[o + j]; }
  let best = null; for (const lam of LAMBDAS) { const W = solveSPD(G, b, n, lam); if (!W) continue; const e = nmse(va.y, predict(va.X, W, n, 0, va.y.length)); if (!best || e < best.e) best = { e, W }; } return best.W;
}

// ------------------------------------------------------------------ 1. the game
let gz = inputs(60, 4), hot = -1, hotRun = 1, before = null; const GT = 60, garch = z => TARGETS.garch(z), gX = w => i => 8 + i * (w - 16) / (GT - 1);
const game = paint("cGame", (x, w, h) => {
  const X = gX(w), y = garch(gz), Y = v => h - 16 - (v - 0.45) / 0.6 * (h - 190); rule(x, w, 78); bars(x, gz, X, 78, 50, hot, hotRun);
  if (before) line(x, GT, X, i => Y(before[i]), C.truth, 1.5, [5, 4]); line(x, GT, X, i => Y(y[i]), C.ink, 2.4);
  text(x, T("input z", "entrée z"), 0, 16); text(x, T("series y", "série y"), 0, 168);
  $("sGame").textContent = before ? T("Dashed: y before your change. The gap shrinks at each step.", "En pointillé : y avant ton changement. L’écart diminue à chaque instant.") : T("Drag any bar up or down.", "Tire une barre vers le haut ou vers le bas.");
});
function setInput(i, v) { if (hot !== i) { before = garch(gz); hot = i; hotRun = 1; } gz[i] = clamp(v, -1, 1); game(); }
{ const el = $("cGame"); let i = -1; const move = e => { const b = el.getBoundingClientRect(); if (i < 0) i = clamp(Math.round((e.clientX - b.left - 8) / (b.width - 16) * (GT - 1)), 0, GT - 1); setInput(i, (78 - (e.clientY - b.top)) / 50); };
  el.addEventListener("pointerdown", e => { if (e.clientY - el.getBoundingClientRect().top > 150) return; i = -1; hot = -1; el.setPointerCapture(e.pointerId); move(e); }); el.addEventListener("pointermove", e => { if (i >= 0) move(e); }); for (const n of ["pointerup", "pointercancel"]) el.addEventListener(n, () => { i = -1; }); }
$("gameShock").onclick = () => { before = garch(gz); hot = 20; hotRun = 5; for (let i = 20; i < 25; i++) gz[i] = i % 2 ? -1 : 1; game(); };
let gseed = 4; $("gameNew").onclick = () => { gz = inputs(60, ++gseed); hot = -1; before = null; game(); };

// ------------------------------------------------------------------ 2. one neuron
const mz = inputs(60, 11);
const mem = paint("cMem", (x, w, h) => {
  const a = +$("a").value, run = s => { let v = s; return [s, ...Array.from(mz, z => (v = a * v + z))]; }, p = run(4), q = run(-4), X = i => 8 + i * (w - 16) / 60, Y = v => (h + 64) / 2 - clamp(v, -6.5, 6.5) * (h - 96) / 13;
  $("oA").textContent = num(a); rule(x, w, 34); bars(x, mz, i => X(i + 1), 34, 24); rule(x, w, Y(0)); text(x, "z", 0, 12); text(x, T("state x", "état x"), 0, 84);
  line(x, 61, X, i => Y(p[i]), C.sas, 2.4); line(x, 61, X, i => Y(q[i]), C.linear, 2.4); for (const [v, c] of [[p[0], C.sas], [q[0], C.linear]]) { x.beginPath(); x.arc(X(0), Y(v), 4.5, 0, 7); x.fillStyle = c; x.fill(); }
  const left = 100 * a ** 20; $("sMem").innerHTML = T("Gap between the two curves after 20 steps: ", "Écart entre les deux courbes après 20 instants : ") + `<b>${left < 0.1 ? T("less than 0.1", "moins de 0,1") : num(left, left < 10 ? 1 : 0)}${T("%", " %")}</b> ${T("of the initial gap", "de l’écart de départ")} (a<sup>20</sup>).`;
});
$("a").oninput = mem;

// ------------------------------------------------------------------ 3. many neurons
let mseed = 3;
const many = paint("cMany", (x, w, h) => {
  const N = 12, S = states(net({ model: "linear", N, size: 0.9 }, mseed), mz), n = N + 1, X = i => 8 + i * (w - 16) / 59, gap = (h - 62) / N; bars(x, mz, X, 26, 20); let top = 0; for (let t = 0; t < 60; t++) for (let i = 0; i < N; i++) top = Math.max(top, Math.abs(S[t * n + i]));
  for (let i = 0; i < N; i++) { const y0 = 62 + gap * (i + 0.5); rule(x, w, y0); line(x, 60, X, t => y0 - S[t * n + i] / top * gap * 0.95, C.linear, 1.8); }
});
$("manyNew").onclick = () => { mseed++; many(); };

// ------------------------------------------------------------------ 4. weights by hand: three neurons, the target is the running sum u of step 6
const RT = 80, r3 = net({ model: "linear", N: 3, size: 0.9 }, 5), rz = inputs(WASH + RT, 21), rX = states(r3, rz).subarray(WASH * 4), rY = autoregression(rz).slice(WASH), sliders = [...document.querySelectorAll(".w")];
const best3 = solve({ X: rX, y: rY }, 4, { X: rX, y: rY }), sd = [0, 1, 2].map(i => { let a = 0, b = 0; for (let t = 0; t < RT; t++) { a += rX[t * 4 + i]; b += rX[t * 4 + i] ** 2; } return Math.sqrt(b / RT - (a / RT) ** 2); });
const read = paint("cRead", (x, w, h) => {
  const W = sliders.map(s => +s.value); sliders.forEach((s, i) => { s.parentElement.querySelector("output").textContent = num(W[i], 1); });
  let my = 0; for (const v of rY) my += v / RT; const mx = [0, 1, 2].map(i => { let a = 0; for (let t = 0; t < RT; t++) a += rX[t * 4 + i] / RT; return a; }), p = Float64Array.from(rY, (_, t) => my + W.reduce((a, v, i) => a + v * (rX[t * 4 + i] - mx[i]), 0)); // w_0 is set to match the mean
  const X = i => 8 + i * (w - 16) / (RT - 1), Y = v => h / 2 - clamp(v, -3.4, 3.4) * h / 7; rule(x, w, h / 2); line(x, RT, X, t => Y(rY[t]), C.truth, 5); line(x, RT, X, t => Y(p[t]), C.linear, 2.2);
  const e = nmse(rY, p); text(x, T("grey: the true series y", "gris : la vraie série y"), 0, 16); text(x, T("colour: your prediction ŷ", "couleur : ta prédiction ŷ"), 0, 36, C.linear);
  $("sRead").innerHTML = T("Error: ", "Erreur : ") + `<b>${err(e)}</b>. ` + (e < 0.05 ? T("Learned.", "Appris.") : e < 0.95 ? T("Closer. You can do better.", "Mieux. Tu peux encore descendre.") : e < 1.05 ? T("As bad as always answering the mean.", "Aussi mauvais que répondre toujours la moyenne.") : T("Worse than answering the mean.", "Pire que répondre la moyenne."));
});
sliders.forEach(s => { s.oninput = read; });
$("readBest").onclick = () => { sliders.forEach((s, i) => { s.value = best3[i]; }); read(); }; $("readZero").onclick = () => { sliders.forEach(s => { s.value = 0; }); read(); };

// ------------------------------------------------------------------ 5. linear or state-affine
const GN = [5, 10, 20, 40, 80, 160], cache = {}, memo = c => cache[JSON.stringify(c)] ??= learn(c, 7); let gm = null;
const fitG = () => { const model = document.querySelector("input[name=gm]:checked").value; gm = { model, ...memo({ target: "garch", model, N: GN[+$("gN").value], size: model === "linear" ? 0.9 : 0.95 }) }; };
const LO = 0.4, HI = 1.1;
const mul = paint("cMul", (x, w, h) => {
  if (!gm) fitG(); const X = i => i * w / 89, Y = v => h - 14 - (clamp(v, LO, HI) - LO) / (HI - LO) * (h - 40), on = C[gm.model]; $("oGN").textContent = GN[+$("gN").value];
  line(x, 90, X, i => Y(gm.te.y[i]), C.truth, 5); line(x, 90, X, i => Y(gm.p[i]), on, 2); text(x, T("volatility y, and prediction", "volatilité y, et prédiction"), 0, 14);
  $("sMul").innerHTML = T("Error on new data: ", "Erreur sur de nouvelles données : ") + `<b style="color:${on}">${err(gm.error)}</b>. ` + (gm.model === "linear" ? T("Add neurons: nothing changes.", "Ajoute des neurones : rien ne change.") : gm.error < 0.05 ? T("Learned, and the connections are still random.", "Appris, et les connexions sont toujours tirées au hasard.") : T("Not enough neurons yet.", "Pas encore assez de neurones."));
});
const reply = paint("cReply", (x, w, h) => { // the past is frozen at one instant, only the last input varies
  if (!gm) fitG(); const t = 40, past = gm.te.X.slice(t * gm.n, t * gm.n + gm.n - 1), y0 = gm.te.y[t], Z = Array.from({ length: 41 }, (_, i) => i / 20 - 1), X = i => 6 + i * (w - 12) / 40, on = C[gm.model];
  const p = Z.map(z => { const s = step(gm.res, past, z); return gm.W[gm.n - 1] + s.reduce((a, v, i) => a + v * gm.W[i], 0); }), y = Z.map(z => 0.1 + (0.15 * z * z + 0.8) * y0), lo = Math.min(...y, ...p) - 0.03, hi = Math.max(...y, ...p) + 0.03, span = Math.max(hi - lo, 0.2), Y = v => h - 34 - (v - lo) / span * (h - 74);
  rule(x, w, h - 24); line(x, 41, X, i => Y(y[i]), C.truth, 5); line(x, 41, X, i => Y(p[i]), on, 2.2); text(x, T("answer to z alone", "réponse à z seul"), 0, 14); text(x, "z = −1", 0, h - 6); text(x, "1", w, h - 6, C.mute, "right");
});
const redoG = () => { fitG(); mul(); reply(); }; $("gN").oninput = redoG; document.querySelectorAll("input[name=gm]").forEach(e => { e.onchange = redoG; });

// ------------------------------------------------------------------ 6. the sine
const sine = paint("cSin", (x, w, h) => {
  const o = +$("w").value, f = memo({ target: "sine", omega: o, model: "sas", N: 80 }), u = f.u ??= autoregression(f.te.all).slice(WASH), X = v => (v + 3.6) / 7.2 * w, Y = v => (h - 22) / 2 - clamp(v, -1.35, 1.35) * (h - 22) / 2.75; $("oW").textContent = num(o);
  rule(x, w, Y(0)); line(x, 361, i => i / 360 * w, i => Y(Math.sin(o * (i / 50 - 3.6))), C.ink, 1.8); x.fillStyle = C.sas; x.globalAlpha = 0.65; for (let i = 0; i < 700; i++) { x.beginPath(); x.arc(X(u[i]), Y(f.p[i]), 2, 0, 7); x.fill(); } x.globalAlpha = 1;
  for (const v of [-3, 0, 3]) text(x, v ? num(v, 0) : "u = 0", X(v), h - 4, C.mute, "center");
  $("sSin").innerHTML = T("Error on new data: ", "Erreur sur de nouvelles données : ") + `<b>${err(f.error)}</b>. ` + (f.error < 0.05 ? T("Learned.", "Appris.") : f.error < 0.95 ? T("Not learned: the points miss the turns.", "Pas appris : les points ratent les virages.") : T("Nothing is learned.", "Rien n’est appris."));
});
$("w").oninput = sine;

// ------------------------------------------------------------------ 7. the theorem: averages of the study (results.json)
let results = null;
const theorem = paint("cThm", (x, w, h) => {
  if (!results?.scales) return; const L = Math.log10, lo = 0.001, X = v => 46 + (v - 0.5) / 2.5 * (w - 58), Y = v => 22 + (L(1.4) - L(clamp(v, lo, 1.4))) / (L(1.4) - L(lo)) * (h - 66), curve = (d, c, dash) => { const q = d.filter(v => v[1] >= lo); line(x, q.length, i => X(q[i][0]), i => Y(q[i][1]), c, 2.2, dash); if (!dash) for (const v of q) { x.beginPath(); x.arc(X(v[0]), Y(v[1]), 4.2, 0, 7); x.fillStyle = c; x.fill(); } };
  for (const v of [0.001, 0.01, 0.05, 0.1, 1]) { line(x, 2, i => i ? w : 46, () => Y(v), C.grid, 1); text(x, num(v, v < 0.01 ? 3 : v < 0.1 ? 2 : v < 1 ? 1 : 0), 38, Y(v) + 5, C.mute, "right"); } for (const v of [0.5, 1, 1.5, 2, 2.5, 3]) text(x, num(v, v % 1 ? 1 : 0), X(v), h - 24, C.mute, "center"); text(x, T("frequency ω", "fréquence ω"), w, h - 4, C.mute, "right");
  const { random, tuned } = results.scales; curve(random, C.truth); curve(tuned, C.sas); curve(results.limit.sas, C.ink, [6, 5]);
  const at = (d, i) => [X(d[i][0]), Y(d[i][1])], [a, b] = at(random, 1), [c, d] = at(tuned, 1); text(x, T("random", "au hasard"), a - 10, b - 8, C.mute, "right"); text(x, T("5 scales tuned", "5 échelles réglées"), c + 12, d + 18, C.sas); const m = results.limit.sas.find(v => v[1] >= 0.004); text(x, T("limit", "limite"), X(m[0]) + 12, Y(m[1]) + 6, C.ink);
});
fetch("results.json").then(r => r.json()).then(j => { results = j; theorem(); });

// ------------------------------------------------------------------ language and design
function setLang(l, save = true) { document.documentElement.lang = l; if (save) try { localStorage.setItem("lang", l); } catch { /* private window */ } document.querySelectorAll("[data-lang]").forEach(b => b.setAttribute("aria-pressed", b.dataset.lang === l)); document.title = T("Reservoir: the guide", "Réservoir : le guide"); if (C.name) figures.forEach(f => f()); }
document.querySelectorAll("[data-lang]").forEach(b => { b.onclick = () => setLang(b.dataset.lang); });
let lang = new URLSearchParams(location.search).get("lang"); try { lang ||= localStorage.getItem("lang"); } catch { /* private window */ } setLang((lang || navigator.language).startsWith("fr") ? "fr" : "en", false);
onDesign(() => figures.forEach(f => f())); initDesign(); document.fonts?.ready.then(() => figures.forEach(f => f()));
