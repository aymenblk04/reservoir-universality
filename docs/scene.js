/* The network in 3D. Every quantity drawn comes from the simulation:
   light of a neuron = its state, size = its share in the trained readout, light of a thread = the signal A_ij x_j.
   The place of a neuron has no meaning: each design arranges them in its own shape. */
import { WebGLRenderer, Scene, PerspectiveCamera, Group, Points, LineSegments, BufferGeometry, BufferAttribute, ShaderMaterial, AdditiveBlending, NormalBlending, Color, Vector2, Vector3, EffectComposer, RenderPass, UnrealBloomPass, OutputPass } from "./vendor/three.js";

const SEG = 22, GOLD = 2.399963; // segments of a thread, golden angle
/* place(i, k): position; mid(a, b, e): control point of a thread; lift: height given by the state; half: half width and height; gap: where the streams start */
const toCentre = c => (a, b, m) => m.addVectors(a, b).multiplyScalar(c / 2);
const FORMS = {
  orbit: { place(i, k, p) { const y = 1 - 2 * (i + 0.5) / k, r = Math.sqrt(1 - y * y), a = i * GOLD; p.set(r * Math.cos(a), y, r * Math.sin(a)).multiplyScalar(1.3); }, mid: toCentre(0.28), lift: 0, half: [1.3, 1.3], gap: 1.5, tilt: 0.28, vel: 0.1, size: 1 },
  galaxy: { place(i, k, p) { const q = Math.sqrt((i + 0.5) / k), r = 0.16 + 1.75 * q, j = Math.sin(i * 127.1) * 0.5, a = (i % 3) * 2.0944 + r * 1.75 + j * (0.75 - 0.3 * q); p.set(r * Math.cos(a), Math.sin(i * 311.7) * 0.3 * (1.05 - q), r * Math.sin(a)); }, mid(a, b, m) { m.addVectors(a, b).multiplyScalar(0.3); m.y += 0.35 * a.distanceTo(b) * (a.x > b.x ? 1 : -1) * 0.6; }, lift: 0, half: [1.95, 1.4], gap: 2.1, tilt: 0.85, vel: 0.13, size: 0.95 },
  paper: { place(i, k, p) { const r = 1.75 * Math.sqrt((i + 0.5) / k), a = i * GOLD; p.set(r * Math.cos(a), -0.45, r * Math.sin(a)); }, mid(a, b, m) { m.addVectors(a, b).multiplyScalar(0.5); m.y += 0.22 * a.distanceTo(b); }, lift: 0.95, half: [1.85, 1.25], gap: 2, tilt: 0.42, vel: 0.07, size: 0.9 },
  helix: { place(i, k, p) { const n = Math.ceil(k / 2), u = (Math.floor(i / 2) + 0.5) / n * 2 - 1, a = u * 5.6 + (i % 2) * Math.PI; p.set(u * 2.5, 0.78 * Math.cos(a), 0.78 * Math.sin(a)); }, mid: (a, b, m) => { m.addVectors(a, b).multiplyScalar(0.5); m.y *= 0.2; m.z *= 0.2; }, lift: 0, half: [2.65, 0.95], gap: 2.75, tilt: 0.12, vel: 0.16, size: 0.85, axis: "x" },
};
const uniforms = { uColor: { value: new Color("#ff8a4c") }, uInk: { value: new Color() }, uPx: { value: 1 }, uPhase: { value: 0 }, uLift: { value: 0 }, uLight: { value: 0 } };
const mats = [], material = (vertexShader, fragmentShader) => { const m = new ShaderMaterial({ uniforms, vertexShader, fragmentShader, transparent: true, depthWrite: false, depthTest: false, blending: AdditiveBlending }); mats.push(m); return m; };
const DEPTH = "d = clamp((-p.z - 5.2) / 3.2, 0., 1.);";
const neuronMat = material(`
  attribute float size, value; uniform float uPx, uLift; varying float v, d;
  void main() { vec4 p = modelViewMatrix * vec4(position + vec3(0., value * uLift, 0.), 1.); v = value; ${DEPTH} gl_Position = projectionMatrix * p; gl_PointSize = size * uPx * (.8 + .5 * value) / -p.z; }`, `
  uniform vec3 uColor, uInk; uniform float uLight; varying float v, d;
  void main() { float r = length(gl_PointCoord - .5) * 2.; if (r > 1.) discard; float core = smoothstep(.40, .33, r);
    if (uLight > .5) { vec3 c = mix(uInk, uColor, smoothstep(.3, .75, v)); gl_FragColor = vec4(c, core * mix(.95, .5, d)); return; }
    float halo = pow(1. - r, 2.6), a = mix(1., .32, d);
    vec3 c = mix(vec3(.022, .028, .042), uColor, smoothstep(.12, .75, v)); c = mix(c, vec3(1.), smoothstep(.72, 1., v) * .75);
    gl_FragColor = vec4(c * (core * (.55 + .75 * v) + halo * v * v * .16) * a, 1.); }`);
const threadMat = material(`
  attribute float along, flow; attribute vec2 ends; uniform float uLift; varying float s, f, d;
  void main() { vec4 p = modelViewMatrix * vec4(position + vec3(0., mix(ends.x, ends.y, along) * uLift, 0.), 1.); s = along; f = flow; ${DEPTH} gl_Position = projectionMatrix * p; }`, `
  uniform vec3 uColor, uInk; uniform float uPhase, uLight; varying float s, f, d;
  void main() { float pulse = exp(-pow((s - uPhase) * 6., 2.));
    if (uLight > .5) { gl_FragColor = vec4(mix(uInk, uColor, smoothstep(.1, .5, f)), (.05 + f * (.1 + .75 * pulse)) * mix(1., .4, d)); return; }
    gl_FragColor = vec4((vec3(.007, .009, .014) + uColor * f * (.03 + .8 * pulse)) * mix(1., .4, d), 1.); }`);
const stemMat = material(`
  attribute float value, top; uniform float uLift; varying float v, d; void main() { vec4 p = modelViewMatrix * vec4(position + vec3(0., value * top * uLift, 0.), 1.); v = value; ${DEPTH} gl_Position = projectionMatrix * p; }`, `
  uniform vec3 uInk; varying float v, d; void main() { gl_FragColor = vec4(uInk, .4 * mix(1., .3, d)); }`);
const beadMat = material(`
  attribute vec4 tint; uniform float uPx; varying vec4 c; void main() { vec4 p = modelViewMatrix * vec4(position, 1.); c = tint; gl_Position = projectionMatrix * p; gl_PointSize = .1 * uPx / -p.z; }`, `
  varying vec4 c; uniform float uLight; void main() { float r = length(gl_PointCoord - .5) * 2.; gl_FragColor = vec4(c.rgb, c.a * (uLight > .5 ? smoothstep(.62, .5, r) : smoothstep(1., .2, r))); }`);

const attr = (n, k) => new BufferAttribute(new Float32Array(n * k), k), BEADS = 26;

export function createScene(canvas, onPick) {
  const gl = new WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
  const scene = new Scene(), cam = new PerspectiveCamera(34, 1, 0.1, 50), globe = new Group(); scene.add(globe);
  const composer = new EffectComposer(gl); composer.renderTarget1.samples = composer.renderTarget2.samples = 4; composer.addPass(new RenderPass(scene, cam)); const bloom = new UnrealBloomPass(new Vector2(1, 1), 0.34, 0.5, 0.55); composer.addPass(bloom); composer.addPass(new OutputPass());
  let parts = [], pts = null, lines = null, stems = null, net = null, pos = [], w = 1, h = 1, spin = 0.4, tilt = 0.28, form = FORMS.orbit, streams = [];
  const target = new Color("#ff8a4c"), sizes = { now: [], goal: [] };
  const bg = new BufferGeometry(); bg.setAttribute("position", attr(BEADS * 3, 3)); bg.setAttribute("tint", attr(BEADS * 3, 4)); const beads = new Points(bg, beadMat); beads.frustumCulled = false; scene.add(beads);

  function setDesign(C) {
    form = FORMS[C.name]; tilt = form.tilt; spin = 0.4; uniforms.uLift.value = form.lift; uniforms.uLight.value = C.light ? 1 : 0; uniforms.uInk.value.set(C.light ? C.mute : C.ink);
    for (const m of mats) m.blending = C.light ? NormalBlending : AdditiveBlending; bloom.enabled = !C.light;
    gl.setClearColor(new Color(C.bg).convertSRGBToLinear(), 1); // the output pass encodes the background a second time
    streams = C.light ? [new Color(C.ink), new Color(C.truth)] : [new Color().setRGB(0.6, 0.65, 0.75), new Color().setRGB(0.1, 0.115, 0.15)];
  }
  function setNetwork(n) { // n = { k, threads: { from, to, coef } }
    for (const o of parts) { globe.remove(o); o.geometry.dispose(); }
    net = n; const k = n.k; pos = Array.from({ length: k }, (_, i) => { const p = new Vector3(); form.place(i, k, p); return p; });
    const xyz = new Float32Array(pos.flatMap(p => [p.x, p.y, p.z])), g = new BufferGeometry(); g.setAttribute("position", new BufferAttribute(xyz, 3)); g.setAttribute("value", attr(k, 1)); g.setAttribute("size", attr(k, 1));
    sizes.base = (0.3 * Math.min(1, Math.sqrt(60 / k)) + 0.09) * form.size; sizes.now = Array(k).fill(0); sizes.goal = Array(k).fill(0.45); pts = new Points(g, neuronMat);
    const { from, to } = n.threads, m = from.length, P = new Float32Array(m * SEG * 6), S = new Float32Array(m * SEG * 2), c = new Vector3();
    for (let e = 0; e < m; e++) { const a = pos[from[e]], b = pos[to[e]]; form.mid(a, b, c); for (let j = 0; j < SEG * 2; j++) { const s = ((j + 1) >> 1) / SEG, q = 1 - s, o = e * SEG * 2 + j; S[o] = s; P[o * 3] = q * q * a.x + 2 * q * s * c.x + s * s * b.x; P[o * 3 + 1] = q * q * a.y + 2 * q * s * c.y + s * s * b.y; P[o * 3 + 2] = q * q * a.z + 2 * q * s * c.z + s * s * b.z; } }
    const l = new BufferGeometry(); l.setAttribute("position", new BufferAttribute(P, 3)); l.setAttribute("along", new BufferAttribute(S, 1)); l.setAttribute("flow", attr(S.length, 1)); l.setAttribute("ends", attr(S.length, 2)); lines = new LineSegments(l, threadMat); parts = [lines, pts]; stems = null;
    if (form.lift) { const st = new BufferGeometry(), V = attr(k * 2, 1), T = attr(k * 2, 1), Q = attr(k * 2, 3); pos.forEach((p, i) => { for (const j of [0, 1]) { Q.setXYZ(i * 2 + j, p.x, p.y, p.z); T.setX(i * 2 + j, j); } }); st.setAttribute("position", Q); st.setAttribute("value", V); st.setAttribute("top", T); stems = new LineSegments(st, stemMat); parts.unshift(stems); }
    for (const o of parts) { o.frustumCulled = false; globe.add(o); }
  }
  function setReadout(share) { sizes.goal = share || Array(net.k).fill(0.45); }
  function setState(value, flow) { // value and flow in [0, 1]
    if (!pts) return; const A = pts.geometry.attributes.value; A.array.set(value); A.needsUpdate = true;
    const F = lines.geometry.attributes.flow, E = lines.geometry.attributes.ends, { from, to } = net.threads; for (let e = 0, o = 0; e < flow.length; e++) for (let j = 0; j < SEG * 2; j++) F.array[o++] = flow[e]; F.needsUpdate = true;
    if (!stems) return; for (let e = 0, o = 0; e < flow.length; e++) for (let j = 0; j < SEG * 2; j++) { E.array[o++] = value[from[e]]; E.array[o++] = value[to[e]]; } E.needsUpdate = true;
    const V = stems.geometry.attributes.value; for (let i = 0; i < value.length; i++) V.array[i * 2] = V.array[i * 2 + 1] = value[i]; V.needsUpdate = true;
  }
  function setStreams(input, truth, pred, a) { // the input comes in from the left, the output leaves on the right
    const P = bg.attributes.position.array, T = bg.attributes.tint.array, put = (i, x, y, c, f) => { P.set([x, y, 0], i * 3); T.set([c.r, c.g, c.b, f], i * 4); }, room = Math.max(0.3, cam.right3 - form.gap), dx = 0.15;
    for (let i = 0; i < BEADS; i++) { const d = form.gap + i * dx, fade = Math.max(0, 1 - i * dx / room), z = input[i], y = truth[i], p = pred?.[i]; put(i, -d + a * dx, (z || 0) * 0.3, streams[0], z == null ? 0 : fade); put(BEADS + i, d + a * dx, (y || 0) * 0.6, streams[1], y == null ? 0 : fade); put(BEADS * 2 + i, d + a * dx, (p || 0) * 0.6, uniforms.uColor.value, p == null ? 0 : fade); }
    bg.attributes.position.needsUpdate = bg.attributes.tint.needsUpdate = true;
  }
  function resize() { // the free part of the canvas is what the panels leave: CSS variables --free-left, --free-right, --free-top, --free-bottom, in px
    const b = canvas.getBoundingClientRect(), dpr = Math.min(devicePixelRatio || 1, 2), css = getComputedStyle(canvas), px = n => parseFloat(css.getPropertyValue(n)) || 0; if (!b.width) return; w = b.width; h = b.height;
    gl.setPixelRatio(dpr); gl.setSize(w, h, false); composer.setPixelRatio(dpr); composer.setSize(w, h); cam.aspect = w / h;
    const l = px("--free-left"), r = px("--free-right"), low = px("--free-bottom"), high = px("--free-top"), fw = w - l - r, fh = h - low - high, narrow = fw < 560, t = Math.tan(cam.fov * Math.PI / 360), [hx, hy] = form.half, [dx, dy] = [px("--shift-x"), px("--shift-y")]; cam.position.z = 6.8;
    cam.zoom = Math.min(6.8 * t / (hy * 1.32) * (fh / h), 6.8 * t * cam.aspect / (hx * (narrow ? 1.12 : 1.2)) * (fw / w));
    cam.right3 = 6.8 * t * cam.aspect / cam.zoom * (fw - 2 * Math.abs(dx)) / w; cam.setViewOffset(w, h, -(l - r) / 2 - dx, (low - high) / 2 - dy, w, h); cam.updateProjectionMatrix(); uniforms.uPx.value = h * dpr * cam.zoom / (2 * t);
  }
  function render(dt, phase, moving) {
    uniforms.uPhase.value = phase; uniforms.uColor.value.lerp(target, 1 - Math.exp(-dt * 5)); if (!drag && moving) spin += dt * form.vel;
    if (form.axis === "x") globe.rotation.set(spin, tilt * 0.5, -tilt * 0.35); else globe.rotation.set(tilt, spin, 0);
    if (pts) { const A = pts.geometry.attributes.size; for (let i = 0; i < sizes.now.length; i++) { sizes.now[i] += (sizes.goal[i] - sizes.now[i]) * (1 - Math.exp(-dt * 4)); A.array[i] = sizes.base * (0.3 + 0.9 * sizes.now[i]); } A.needsUpdate = true; }
    composer.render(dt);
  }
  let drag = null; const q = new Vector3();
  canvas.addEventListener("pointerdown", e => { drag = { x: e.clientX, y: e.clientY, spin, tilt, moved: 0 }; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener("pointermove", e => { if (!drag) return; const dx = e.clientX - drag.x, dy = e.clientY - drag.y, x = form.axis === "x"; drag.moved = Math.max(drag.moved, Math.hypot(dx, dy)); spin = drag.spin + (x ? dy : dx) * 0.006; tilt = Math.max(-1.2, Math.min(1.2, drag.tilt + (x ? dx : dy) * 0.006)); });
  canvas.addEventListener("pointercancel", () => { drag = null; });
  canvas.addEventListener("pointerup", e => {
    const d = drag; drag = null; if (!d || d.moved > 5 || !pts) return; const b = canvas.getBoundingClientRect(), v = pts.geometry.attributes.value.array; let best = null; globe.updateMatrixWorld();
    pos.forEach((p, i) => { q.copy(p); q.y += v[i] * form.lift; q.applyMatrix4(globe.matrixWorld); const front = q.z; q.project(cam); const r = Math.hypot((q.x + 1) / 2 * w - (e.clientX - b.left), (1 - q.y) / 2 * h - (e.clientY - b.top)) - front * 9; if (r < 60 && (!best || r < best.r)) best = { i, r }; });
    if (best) onPick(best.i, pos);
  });
  return { setDesign, setNetwork, setReadout, setState, setStreams, setColor: c => target.set(c), resize, render };
}
