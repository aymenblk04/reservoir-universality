// node --test tests/ : the reservoir of the web page (docs/core.js) against the Python results
const test = require("node:test"), assert = require("node:assert"), fs = require("node:fs"), path = require("node:path");
const C = require("../docs/core.js"), root = path.join(__dirname, "..");
const near = (a, b, tol, msg) => assert.ok(Math.abs(a - b) <= tol, `${msg || ""} ${a} vs ${b}`);

test("the orthogonal matrix is orthogonal and the norms are the requested ones", () => {
  const N = 30, r = C.drawReservoir({ model: "sas", N, split: 0.15, size: 0.95, dp: 1, dq: 2 }, C.rng(1));
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) { let s = 0; for (let k = 0; k < N; k++) s += r.A[0][i * N + k] * r.A[0][j * N + k]; near(s, i === j ? 0.64 : 0, 1e-10); }
  near(C.sigmaMax(r.A[1], N, C.rng(5)), 0.15, 1e-4); near(r.B.reduce((s, b) => s + Math.hypot(...b), 0), 0.5, 1e-12);
});

test("Cholesky solves the ridge system", () => {
  const g = C.rng(2), n = 12, X = Array.from({ length: 40 }, () => Array.from({ length: n }, () => g.n())), G = new Float64Array(n * n), w = Array.from({ length: n }, () => g.n());
  for (const x of X) for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) G[i * n + j] += x[i] * x[j];
  const b = w.map((_, i) => w.reduce((s, v, j) => s + G[i * n + j] * v, 0) + 0.1 * w[i]);
  C.solveSPD(G, b, n, 0.1).forEach((v, i) => near(v, w[i], 1e-9));
});

test("smallest errors on sin(omega u): same values as src/theory.py (report/extension_table.tex)", () => {
  near(C.sineBound(2), 0.8059, 1e-3); near(C.sineBound(1, 1, 2), 0.0223, 1e-4); near(C.sineBound(2, 1, 2), 0.3185, 1e-4); near(C.sineBound(3, 1, 2), 0.8327, 1e-4); near(C.sineBound(3, 4, 5), 0.003635, 1e-5);
});

test("the test errors agree with the Python experiments", () => {
  const rows = fs.readFileSync(path.join(root, "results/e2_universality.csv"), "utf8").trim().split("\n").map(l => l.split(",")), h = rows[0];
  const py = (t, m, N) => rows.filter(r => r[h.indexOf("target")] === t && r[h.indexOf("model")] === m && +r[h.indexOf("N")] === N).map(r => Math.log10(+r[h.indexOf("nmse_test")]));
  const mean = a => a.reduce((s, v) => s + v, 0) / a.length, sd = a => Math.sqrt(a.reduce((s, v) => s + (v - mean(a)) ** 2, 0) / (a.length - 1));
  for (const [t, js, omega] of [["GARCH", "garch"], ["NARMA10", "narma10"], ["SETAR_STATE", "state"], ["SIN", "sine", 3]]) for (const [m, model, size] of [["sas_d1", "sas", 0.95], ["lin", "linear", 0.9]]) {
    const e = Array.from({ length: 12 }, (_, i) => { let f; for (f of C.experiment({ target: js, omega, model, N: 40, split: 0.15, size, dp: 1, dq: 2, seed: 100 + i })); return Math.log10(f.test); }), p = py(t, m, 40);
    const se = Math.sqrt(sd(e) ** 2 / e.length + sd(p) ** 2 / p.length); // 4 standard errors, plus 0.01 for the nearly constant cases
    near(mean(e), mean(p), 4 * se + 0.01, `${t} ${m}`);
  }
});
