/* Reservoir computer in plain JavaScript: same model and same protocol as src/ (Python).
   Runs as a web worker for the page, and as a module for the tests (tests/test_site_core.js). */
"use strict";

// ---------------------------------------------------------------- random numbers
function rng(seed) { // mulberry32
  let a = seed >>> 0;
  const u = () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  let spare = null;
  const n = () => {
    if (spare !== null) { const s = spare; spare = null; return s; }
    const r = Math.sqrt(-2 * Math.log(1 - u())), th = 2 * Math.PI * u();
    spare = r * Math.sin(th); return r * Math.cos(th);
  };
  return { u, n };
}
const gaussian = (len, g) => Float64Array.from({ length: len }, () => g.n());

// ---------------------------------------------------------------- linear algebra (row-major)
function detSign(M, N) {
  const A = Float64Array.from(M); let s = 1;
  for (let k = 0; k < N; k++) {
    let p = k; for (let i = k + 1; i < N; i++) if (Math.abs(A[i * N + k]) > Math.abs(A[p * N + k])) p = i;
    if (p !== k) { s = -s; for (let j = k; j < N; j++) { const t = A[k * N + j]; A[k * N + j] = A[p * N + j]; A[p * N + j] = t; } }
    if (A[k * N + k] < 0) s = -s;
    for (let i = k + 1; i < N; i++) { const f = A[i * N + k] / A[k * N + k]; if (f) for (let j = k; j < N; j++) A[i * N + j] -= f * A[k * N + j]; }
  }
  return s;
}
function haarOrthogonal(N, g) { // Gram-Schmidt (twice) on Gaussian rows, then det = (-1)^N as in src/reservoirs.py
  const Q = gaussian(N * N, g);
  for (let i = 0; i < N; i++) {
    for (let pass = 0; pass < 2; pass++) for (let k = 0; k < i; k++) {
      let d = 0; for (let j = 0; j < N; j++) d += Q[i * N + j] * Q[k * N + j];
      for (let j = 0; j < N; j++) Q[i * N + j] -= d * Q[k * N + j];
    }
    let s = 0; for (let j = 0; j < N; j++) s += Q[i * N + j] ** 2; s = Math.sqrt(s);
    for (let j = 0; j < N; j++) Q[i * N + j] /= s;
  }
  if (detSign(Q, N) * (N % 2 ? -1 : 1) < 0) for (let j = 0; j < N; j++) Q[j] = -Q[j];
  return Q;
}
function sigmaMax(M, N, g) { // power iteration on M'M
  let v = gaussian(N, g), s = 0; const w = new Float64Array(N);
  for (let it = 0; it < 300; it++) {
    for (let i = 0; i < N; i++) { let a = 0; for (let j = 0; j < N; j++) a += M[i * N + j] * v[j]; w[i] = a; }
    v = new Float64Array(N);
    for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) v[j] += M[i * N + j] * w[i];
    const n = Math.hypot(...v), old = s; s = Math.sqrt(n); for (let j = 0; j < N; j++) v[j] /= n;
    if (Math.abs(s - old) < 1e-9 * s) break;
  }
  return s;
}
function solveSPD(G, b, n, lam) { // Cholesky on the lower triangle; null if not numerically positive
  const L = Float64Array.from(G);
  for (let i = 0; i < n; i++) L[i * n + i] += lam;
  for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) {
    let s = L[i * n + j]; for (let k = 0; k < j; k++) s -= L[i * n + k] * L[j * n + k];
    if (i === j) { if (!(s > 0)) return null; L[i * n + i] = Math.sqrt(s); } else L[i * n + j] = s / L[j * n + j];
  }
  const x = Float64Array.from(b);
  for (let i = 0; i < n; i++) { for (let k = 0; k < i; k++) x[i] -= L[i * n + k] * x[k]; x[i] /= L[i * n + i]; }
  for (let i = n - 1; i >= 0; i--) { for (let k = i + 1; k < n; k++) x[i] -= L[k * n + i] * x[k]; x[i] /= L[i * n + i]; }
  return x;
}

// ---------------------------------------------------------------- reservoirs
/* model: "sas" (degrees dp, dq) or "linear"; split = sigma_max(A_1) + ... ; size = sum of the sigma_max(A_k) */
function drawReservoir({ model, N, split = 0.15, size = 0.95, dp = 1, dq = 2 }, g) {
  const A = [haarOrthogonal(N, g)], s0 = model === "linear" ? size : size - split;
  for (let i = 0; i < N * N; i++) A[0][i] *= s0;
  if (model === "linear") {
    const c = gaussian(N, g), n = Math.hypot(...c); return { N, A, B: [new Float64Array(N), c.map(v => 0.5 * v / n)] };
  }
  for (let k = 1; k <= dp; k++) { const M = gaussian(N * N, g), f = split / dp / sigmaMax(M, N, g); for (let i = 0; i < N * N; i++) M[i] *= f; A.push(M); }
  const B = Array.from({ length: dq + 1 }, () => gaussian(N, g)), tot = B.reduce((s, b) => s + Math.hypot(...b), 0);
  return { N, A, B: B.map(b => b.map(v => 0.5 * v / tot)) };
}
function step({ N, A, B }, x, z) { // x_t = p(z) x_{t-1} + q(z)
  const y = new Float64Array(N), K = A.length;
  for (let i = 0; i < N; i++) {
    let s = 0, zk = 1;
    for (let k = 0; k < K; k++) { const M = A[k]; let a = 0; for (let j = 0, o = i * N; j < N; j++) a += M[o + j] * x[j]; s += zk * a; zk *= z; }
    zk = 1; for (let k = 0; k < B.length; k++) { s += zk * B[k][i]; zk *= z; }
    y[i] = s;
  }
  return y;
}
function states(res, z, x0) { // (T, N + 1), the last column is the bias
  const n = res.N + 1, X = new Float64Array(z.length * n); let x = x0 || new Float64Array(res.N);
  for (let t = 0; t < z.length; t++) { x = step(res, x, z[t]); X.set(x, t * n); X[t * n + n - 1] = 1; }
  return X;
}

// ---------------------------------------------------------------- targets (src/targets.py)
const autoregression = z => { let u = 0; return z.map(v => (u = 0.8 * u + v)); };
const TARGETS = {
  garch(z) { let y = 0.1 / 0.15; return z.map(v => (y = 0.1 + (0.15 * v * v + 0.8) * y)); },
  narma10(z) {
    const y = [0], out = new Float64Array(z.length);
    for (let t = 0; t < z.length; t++) {
      const s = i => (z[i] + 1) / 4; let sum = 0; for (let i = Math.max(0, t - 9); i <= t; i++) sum += y[i];
      const v = 0.3 * y[t] + 0.05 * y[t] * sum + 1.5 * (t >= 9 ? s(t - 9) : 0) * s(t) + 0.1;
      if (!(Math.abs(v) < 10)) return null; // diverges: the series is redrawn, as in Python
      y.push(v); out[t] = v;
    }
    return out;
  },
  state(z) { let y = 0; return z.map(v => (y = (y > 0 ? 0.8 : -0.5) * y + v)); },
  input(z) { let y = 0; return z.map(v => (y = (v > 0 ? 0.8 : -0.5) * y + v)); },
  sine(z, w) { return autoregression(z).map(u => Math.sin(w * u)); },
};
function series(target, omega, T, g) {
  for (;;) { const z = Float64Array.from({ length: T }, () => 2 * g.u() - 1), y = TARGETS[target](z, omega); if (y) return { z, y }; }
}

// ---------------------------------------------------------------- smallest possible error (src/theory.py)
function bessel(kmax, x) { // spherical Bessel functions j_0..j_kmax by their power series
  const out = [];
  for (let k = 0; k <= kmax; k++) { let t = 1; for (let i = 1; i <= k; i++) t *= x / (2 * i + 1); let s = 0; for (let m = 1; m < 60; m++) { s += t; t *= -x * x / 2 / (m * (2 * k + 2 * m + 1)); } out.push(s); }
  return out;
}
function sineBound(omega, dp, dq) { // SAS with deg p = dp <= deg q = dq; without degrees: linear functionals
  const J = 80, j0 = [], j1 = [], X = []; let c = 1;
  for (let j = 0; j < J; j++) { const x = omega * 0.8 ** j, b = bessel(Math.max(dq || 0, 1), x); X.push(b); j0.push(b[0]); j1.push(b[1]); c *= bessel(0, 2 * x)[0]; }
  if (dq) { // j = oldest input of the product: degree 1 to dq; more recent inputs: degree at most dp; older inputs: absent
    const older = Array(J + 1).fill(1); for (let j = J - 1; j >= 0; j--) older[j] = older[j + 1] * j0[j] ** 2;
    let r = 1, s = 1, sum = 0;
    X.forEach((b, j) => { let R = 0, S = 0, r1 = 0, s1 = 0; b.forEach((v, k) => { const e = (2 * k + 1) * v * v, o = k % 2 ? -e : e; if (k) { R += e; S += o; } if (k <= dp) { r1 += e; s1 += o; } }); sum += (r * R - s * S) * older[j + 1]; r *= r1; s *= s1; });
    return Math.max(0, 1 - sum / (1 - c));
  }
  let sum = 0; for (let j = 0; j < J; j++) { let p = j1[j]; for (let m = 0; m < J; m++) if (m !== j) p *= j0[m]; sum += p * p; }
  return 1 - 6 * sum / (1 - c);
}
function bound(c) {
  if (c.target === "sine") return c.model === "linear" ? sineBound(c.omega) : sineBound(c.omega, c.dp, c.dq);
  if (c.target === "garch" && c.model === "linear") return 1; // Proposition B.1
  if (c.target === "input" && c.model !== "linear") return { 1: 0.16, 4: 0.097 }[c.dp] ?? null; // computation of Appendix B.4, with deg p for the inputs that follow the oldest one
  return null;
}

// ---------------------------------------------------------------- experiment
const WASH = 200, LAMBDAS = Array.from({ length: 11 }, (_, i) => 10 ** (i - 10));
const CHECKPOINTS = [20, 40, 70, 120, 200, 350, 600, 1000, 1700, 3000, 5000];
const predict = (X, W, n, t0, t1) => { const p = new Float64Array(t1 - t0); for (let t = t0; t < t1; t++) { let s = 0; for (let i = 0, o = t * n; i < n; i++) s += X[o + i] * W[i]; p[t - t0] = s; } return p; };
function nmse(y, p) { let m = 0, v = 0, e = 0; for (const a of y) m += a; m /= y.length; for (let i = 0; i < y.length; i++) { v += (y[i] - m) ** 2; e += (y[i] - p[i]) ** 2; } return e / v; }

function* experiment(c, Ttrain = 5000, Teval = 2000) { // yields after the draw, then at every checkpoint
  const g = rng(c.seed), res = drawReservoir(c, g), n = res.N + 1;
  const set = T => { const s = series(c.target, c.omega, WASH + T, g); return { z: s.z.slice(WASH), y: s.y.slice(WASH), all: s.z }; };
  const cut = s => states(res, s.all).subarray(WASH * n);
  const te = set(Teval), Xte = cut(te);
  if (!Xte.every(Number.isFinite) || Xte.some(v => Math.abs(v) > 1e6)) { yield { type: "diverged" }; return; }
  yield { type: "ready", res, te, Xte, n, bound: bound(c) };
  const va = set(Teval), Xva = cut(va), tr = set(Ttrain), Xtr = cut(tr);
  const G = new Float64Array(n * n), b = new Float64Array(n); let t = 0;
  for (const T of CHECKPOINTS.filter(k => k <= Ttrain)) {
    for (; t < T; t++) { const o = t * n; for (let i = 0; i < n; i++) { const a = Xtr[o + i]; b[i] += a * tr.y[t]; for (let j = 0, r = i * n; j <= i; j++) G[r + j] += a * Xtr[o + j]; } }
    let best = null; // the penalty is chosen on the validation series only
    for (const lam of LAMBDAS) { const W = solveSPD(G, b, n, lam); if (!W) continue; const e = nmse(va.y, predict(Xva, W, n, 0, Teval)); if (!best || e < best.e) best = { e, W, lam }; }
    yield { type: "fit", T, W: best.W, lambda: best.lam, train: nmse(tr.y.subarray(0, T), predict(Xtr, best.W, n, 0, T)), test: nmse(te.y, predict(Xte, best.W, n, 0, Teval)) };
  }
}

// ---------------------------------------------------------------- web worker
const SHOWN = 320, WINDOW = 400;
function threads({ N, A }) { // the strongest connections j -> i of each neuron, with their coefficient in every A_k
  const from = [], to = [], coef = [], m = Math.min(N - 1, N <= 80 ? 3 : 2);
  for (let i = 0; i < N; i++) {
    const s = Array.from({ length: N }, (_, j) => j === i ? -1 : A.reduce((a, M) => a + Math.abs(M[i * N + j]), 0));
    [...s.keys()].sort((a, b) => s[b] - s[a]).slice(0, m).forEach(j => { from.push(j); to.push(i); coef.push(A.map(M => M[i * N + j])); });
  }
  return { from, to, coef };
}
if (typeof WorkerGlobalScope !== "undefined" && self instanceof WorkerGlobalScope) {
  let job = 0, cur = null;
  const shownStates = X => { const k = Math.min(SHOWN, cur.n - 1), S = new Float32Array(WINDOW * k); for (let t = 0; t < WINDOW; t++) for (let i = 0; i < k; i++) S[t * k + i] = X[t * cur.n + i]; return S; };
  self.onmessage = async ({ data: m }) => {
    if (m.type === "run") {
      const id = ++job;
      for (const e of experiment(m.config)) {
        if (e.type === "ready") { cur = { ...e, live: Float64Array.from(e.Xte.subarray(0, WINDOW * e.n)) }; postMessage({ type: "ready", id: m.id, z: e.te.z.slice(0, WINDOW), y: e.te.y.slice(0, WINDOW), S: shownStates(e.Xte), k: Math.min(SHOWN, e.n - 1), bound: e.bound, threads: threads(e.res), u: m.config.target === "sine" ? autoregression(e.te.all).slice(WASH, WASH + WINDOW) : null }); }
        else if (e.type === "fit") { cur.W = e.W; postMessage({ type: "fit", id: m.id, T: e.T, lambda: e.lambda, train: e.train, test: e.test, W: e.W, p: predict(cur.Xte, e.W, cur.n, 0, WINDOW) }); }
        else postMessage({ type: "diverged", id: m.id });
        await new Promise(r => setTimeout(r)); if (id !== job) return; // a newer run has started
      }
      postMessage({ type: "done", id: m.id });
    } else if (m.type === "stone" && cur) { // push the state of some neurons at step t, then let the reservoir run
      if (m.fresh) cur.live.set(cur.Xte.subarray(0, WINDOW * cur.n));
      const n = cur.n, X = cur.live; let x = X.slice(m.t * n, m.t * n + n - 1);
      m.neurons.forEach((i, k) => { x[i] += m.push[k]; }); X.set(x, m.t * n);
      for (let t = m.t + 1; t < WINDOW; t++) { x = step(cur.res, x, cur.te.z[t]); X.set(x, t * n); }
      postMessage({ type: "stone", id: m.id, S: shownStates(X), p: m.W ? predict(X, m.W, n, 0, WINDOW) : null });
    }
  };
}
if (typeof module !== "undefined") module.exports = { rng, drawReservoir, haarOrthogonal, sigmaMax, solveSPD, states, step, TARGETS, sineBound, experiment, nmse };
