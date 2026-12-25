/* The network in 3D. Every quantity drawn comes from the simulation:
   light of a neuron = its state, size = its share in the trained readout, light of a thread = the signal A_ij x_j.
   The place of a neuron has no meaning: they are arranged in a disc with three arms. */
import { WebGLRenderer, Scene, PerspectiveCamera, Group, Points, LineSegments, BufferGeometry, BufferAttribute, ShaderMaterial, AdditiveBlending, Color, Vector2, Vector3, EffectComposer, RenderPass, UnrealBloomPass, OutputPass } from "./vendor/three.js";
import { C } from "./theme.js";

const SEG = 22, HALF = [1.95, 1.4], GAP = 2.1; // segments of a thread; half width and height of the disc; where the streams start
const place = (i, k) => { const q = Math.sqrt((i + 0.5) / k), r = 0.16 + 1.75 * q, a = (i % 3) * 2.0944 + r * 1.75 + Math.sin(i * 127.1) * 0.5 * (0.75 - 0.3 * q); return new Vector3(r * Math.cos(a), Math.sin(i * 311.7) * 0.3 * (1.05 - q), r * Math.sin(a)); };
const bend = (a, b, m) => { m.addVectors(a, b).multiplyScalar(0.3); m.y += 0.21 * a.distanceTo(b) * (a.x > b.x ? 1 : -1); }; // control point of a thread
const uniforms = { uColor: { value: new Color(C.sas) }, uPx: { value: 1 }, uPhase: { value: 0 } };
const material = (vertexShader, fragmentShader) => new ShaderMaterial({ uniforms, vertexShader, fragmentShader, transparent: true, depthWrite: false, depthTest: false, blending: AdditiveBlending });
const DEPTH = "d = clamp((-p.z - 5.2) / 3.2, 0., 1.);";
const neuronMat = material(`
  attribute float size, value; uniform float uPx; varying float v, d;
  void main() { vec4 p = modelViewMatrix * vec4(position, 1.); v = value; ${DEPTH} gl_Position = projectionMatrix * p; gl_PointSize = size * uPx * (.8 + .5 * value) / -p.z; }`, `
  uniform vec3 uColor; varying float v, d;
  void main() { float r = length(gl_PointCoord - .5) * 2.; if (r > 1.) discard; float core = smoothstep(.40, .33, r);
    float halo = pow(1. - r, 2.6), a = mix(1., .32, d);
    vec3 c = mix(vec3(.022, .028, .042), uColor, smoothstep(.12, .75, v)); c = mix(c, vec3(1.), smoothstep(.72, 1., v) * .75);
    gl_FragColor = vec4(c * (core * (.55 + .75 * v) + halo * v * v * .16) * a, 1.); }`);
const threadMat = material(`
  attribute float along, flow; varying float s, f, d;
  void main() { vec4 p = modelViewMatrix * vec4(position, 1.); s = along; f = flow; ${DEPTH} gl_Position = projectionMatrix * p; }`, `
  uniform vec3 uColor; uniform float uPhase; varying float s, f, d;
  void main() { float pulse = exp(-pow((s - uPhase) * 6., 2.));
    gl_FragColor = vec4((vec3(.007, .009, .014) + uColor * f * (.03 + .8 * pulse)) * mix(1., .4, d), 1.); }`);
const beadMat = material(`
  attribute vec4 tint; uniform float uPx; varying vec4 c; void main() { vec4 p = modelViewMatrix * vec4(position, 1.); c = tint; gl_Position = projectionMatrix * p; gl_PointSize = .1 * uPx / -p.z; }`, `
  varying vec4 c; void main() { float r = length(gl_PointCoord - .5) * 2.; gl_FragColor = vec4(c.rgb, c.a * smoothstep(1., .2, r)); }`);

const attr = (n, k) => new BufferAttribute(new Float32Array(n * k), k), BEADS = 26;

export function createScene(canvas, onPick) {
  const gl = new WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" }); gl.setClearColor(new Color(C.bg).convertSRGBToLinear(), 1); // the output pass encodes the background a second time
  const scene = new Scene(), cam = new PerspectiveCamera(34, 1, 0.1, 50), globe = new Group(); scene.add(globe);
  const composer = new EffectComposer(gl); composer.renderTarget1.samples = composer.renderTarget2.samples = 4; composer.addPass(new RenderPass(scene, cam)); const bloom = new UnrealBloomPass(new Vector2(1, 1), 0.34, 0.5, 0.55); composer.addPass(bloom); composer.addPass(new OutputPass());
  let parts = [], pts = null, lines = null, net = null, pos = [], w = 1, h = 1, spin = 0.4, tilt = 0.85;
  const target = new Color(C.sas), sizes = { now: [], goal: [] }, streams = [new Color().setRGB(0.6, 0.65, 0.75), new Color().setRGB(0.1, 0.115, 0.15)];
  const bg = new BufferGeometry(); bg.setAttribute("position", attr(BEADS * 3, 3)); bg.setAttribute("tint", attr(BEADS * 3, 4)); const beads = new Points(bg, beadMat); beads.frustumCulled = false; scene.add(beads);

  function setNetwork(n) { // n = { k, threads: { from, to, coef } }
    for (const o of parts) { globe.remove(o); o.geometry.dispose(); }
    net = n; const k = n.k; pos = Array.from({ length: k }, (_, i) => place(i, k));
    const xyz = new Float32Array(pos.flatMap(p => [p.x, p.y, p.z])), g = new BufferGeometry(); g.setAttribute("position", new BufferAttribute(xyz, 3)); g.setAttribute("value", attr(k, 1)); g.setAttribute("size", attr(k, 1));
    sizes.base = (0.3 * Math.min(1, Math.sqrt(60 / k)) + 0.09) * 0.95; sizes.now = Array(k).fill(0); sizes.goal = Array(k).fill(0.45); pts = new Points(g, neuronMat);
    const { from, to } = n.threads, m = from.length, P = new Float32Array(m * SEG * 6), S = new Float32Array(m * SEG * 2), c = new Vector3();
    for (let e = 0; e < m; e++) { const a = pos[from[e]], b = pos[to[e]]; bend(a, b, c); for (let j = 0; j < SEG * 2; j++) { const s = ((j + 1) >> 1) / SEG, q = 1 - s, o = e * SEG * 2 + j; S[o] = s; P[o * 3] = q * q * a.x + 2 * q * s * c.x + s * s * b.x; P[o * 3 + 1] = q * q * a.y + 2 * q * s * c.y + s * s * b.y; P[o * 3 + 2] = q * q * a.z + 2 * q * s * c.z + s * s * b.z; } }
    const l = new BufferGeometry(); l.setAttribute("position", new BufferAttribute(P, 3)); l.setAttribute("along", new BufferAttribute(S, 1)); l.setAttribute("flow", attr(S.length, 1)); lines = new LineSegments(l, threadMat); parts = [lines, pts];
    for (const o of parts) { o.frustumCulled = false; globe.add(o); }
  }
  function setReadout(share) { sizes.goal = share || Array(net.k).fill(0.45); }
  function setState(value, flow) { // value and flow in [0, 1]
    if (!pts) return; const A = pts.geometry.attributes.value; A.array.set(value); A.needsUpdate = true;
    const F = lines.geometry.attributes.flow; for (let e = 0, o = 0; e < flow.length; e++) for (let j = 0; j < SEG * 2; j++) F.array[o++] = flow[e]; F.needsUpdate = true;
  }
  function setStreams(input, truth, pred, a) { // the input comes in from the left, the output leaves on the right
    const P = bg.attributes.position.array, T = bg.attributes.tint.array, put = (i, x, y, c, f) => { P.set([x, y, 0], i * 3); T.set([c.r, c.g, c.b, f], i * 4); }, room = Math.max(0.3, cam.right3 - GAP), dx = 0.15;
    for (let i = 0; i < BEADS; i++) { const d = GAP + i * dx, fade = Math.max(0, 1 - i * dx / room), z = input[i], y = truth[i], p = pred?.[i]; put(i, -d + a * dx, (z || 0) * 0.3, streams[0], z == null ? 0 : fade); put(BEADS + i, d + a * dx, (y || 0) * 0.6, streams[1], y == null ? 0 : fade); put(BEADS * 2 + i, d + a * dx, (p || 0) * 0.6, uniforms.uColor.value, p == null ? 0 : fade); }
    bg.attributes.position.needsUpdate = bg.attributes.tint.needsUpdate = true;
  }
  function resize() { // the free part of the canvas is what the panels leave: CSS variables --free-left, --free-right, --free-top, --free-bottom, in px
    const b = canvas.getBoundingClientRect(), dpr = Math.min(devicePixelRatio || 1, 2), css = getComputedStyle(canvas), px = n => parseFloat(css.getPropertyValue(n)) || 0; if (!b.width) return; w = b.width; h = b.height;
    gl.setPixelRatio(dpr); gl.setSize(w, h, false); composer.setPixelRatio(dpr); composer.setSize(w, h); cam.aspect = w / h;
    const l = px("--free-left"), r = px("--free-right"), low = px("--free-bottom"), high = px("--free-top"), fw = w - l - r, fh = h - low - high, narrow = fw < 560, t = Math.tan(cam.fov * Math.PI / 360), [hx, hy] = HALF, [dx, dy] = [px("--shift-x"), px("--shift-y")]; cam.position.z = 6.8;
    cam.zoom = Math.min(6.8 * t / (hy * 1.32) * (fh / h), 6.8 * t * cam.aspect / (hx * (narrow ? 1.12 : 1.2)) * (fw / w));
    cam.right3 = 6.8 * t * cam.aspect / cam.zoom * (fw - 2 * Math.abs(dx)) / w; cam.setViewOffset(w, h, -(l - r) / 2 - dx, (low - high) / 2 - dy, w, h); cam.updateProjectionMatrix(); uniforms.uPx.value = h * dpr * cam.zoom / (2 * t);
  }
  function render(dt, phase, moving) {
    uniforms.uPhase.value = phase; uniforms.uColor.value.lerp(target, 1 - Math.exp(-dt * 5)); if (!drag && moving) spin += dt * 0.13;
    globe.rotation.set(tilt, spin, 0);
    if (pts) { const A = pts.geometry.attributes.size; for (let i = 0; i < sizes.now.length; i++) { sizes.now[i] += (sizes.goal[i] - sizes.now[i]) * (1 - Math.exp(-dt * 4)); A.array[i] = sizes.base * (0.3 + 0.9 * sizes.now[i]); } A.needsUpdate = true; }
    composer.render(dt);
  }
  let drag = null; const q = new Vector3();
  canvas.addEventListener("pointerdown", e => { drag = { x: e.clientX, y: e.clientY, spin, tilt, moved: 0 }; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener("pointermove", e => { if (!drag) return; const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.moved = Math.max(drag.moved, Math.hypot(dx, dy)); spin = drag.spin + dx * 0.006; tilt = Math.max(-1.2, Math.min(1.2, drag.tilt + dy * 0.006)); });
  canvas.addEventListener("pointercancel", () => { drag = null; });
  canvas.addEventListener("pointerup", e => {
    const d = drag; drag = null; if (!d || d.moved > 5 || !pts) return; const b = canvas.getBoundingClientRect(); let best = null; globe.updateMatrixWorld();
    pos.forEach((p, i) => { q.copy(p).applyMatrix4(globe.matrixWorld); const front = q.z; q.project(cam); const r = Math.hypot((q.x + 1) / 2 * w - (e.clientX - b.left), (1 - q.y) / 2 * h - (e.clientY - b.top)) - front * 9; if (r < 60 && (!best || r < best.r)) best = { i, r }; });
    if (best) onPick(best.i, pos);
  });
  return { setNetwork, setReadout, setState, setStreams, setColor: c => target.set(c), resize, render };
}
