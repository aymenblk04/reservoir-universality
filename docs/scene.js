/* The network in 3D. Every quantity drawn comes from the simulation:
   light of a neuron = its state, size = its share in the trained readout, light of a thread = the signal A_ij x_j. */
import { WebGLRenderer, Scene, PerspectiveCamera, Group, Points, LineSegments, BufferGeometry, BufferAttribute, ShaderMaterial, AdditiveBlending, Color, Vector2, Vector3, EffectComposer, RenderPass, UnrealBloomPass, OutputPass } from "./vendor/three.js";

const SEG = 22; // segments of a thread
const uniforms = { uColor: { value: new Color("#ff8a4c") }, uPx: { value: 1 }, uPhase: { value: 0 } };
const material = (vertexShader, fragmentShader) => new ShaderMaterial({ uniforms, vertexShader, fragmentShader, transparent: true, depthWrite: false, depthTest: false, blending: AdditiveBlending });
const neuronMat = material(`
  attribute float size, value; uniform float uPx; varying float v, d;
  void main() { vec4 p = modelViewMatrix * vec4(position, 1.); v = value; d = clamp((-p.z - 5.2) / 3.2, 0., 1.); gl_Position = projectionMatrix * p; gl_PointSize = size * uPx * (.8 + .5 * value) / -p.z; }`, `
  uniform vec3 uColor; varying float v, d;
  void main() { float r = length(gl_PointCoord - .5) * 2.; if (r > 1.) discard;
    float core = smoothstep(.40, .33, r), halo = pow(1. - r, 2.6), a = mix(1., .32, d);
    vec3 c = mix(vec3(.022, .028, .042), uColor, smoothstep(.12, .75, v)); c = mix(c, vec3(1.), smoothstep(.72, 1., v) * .75);
    gl_FragColor = vec4(c * (core * (.55 + .75 * v) + halo * v * v * .16) * a, 1.); }`);
const threadMat = material(`
  attribute float along, flow; varying float s, f, d;
  void main() { vec4 p = modelViewMatrix * vec4(position, 1.); s = along; f = flow; d = clamp((-p.z - 5.2) / 3.2, 0., 1.); gl_Position = projectionMatrix * p; }`, `
  uniform vec3 uColor; uniform float uPhase; varying float s, f, d;
  void main() { float pulse = exp(-pow((s - uPhase) * 6., 2.)); gl_FragColor = vec4((vec3(.007, .009, .014) + uColor * f * (.03 + .8 * pulse)) * mix(1., .4, d), 1.); }`);
const beadMat = new ShaderMaterial({ uniforms: { uPx: uniforms.uPx }, transparent: true, depthWrite: false, depthTest: false, blending: AdditiveBlending, vertexShader: `
  attribute vec3 tint; uniform float uPx; varying vec3 c; void main() { vec4 p = modelViewMatrix * vec4(position, 1.); c = tint; gl_Position = projectionMatrix * p; gl_PointSize = .1 * uPx / -p.z; }`, fragmentShader: `
  varying vec3 c; void main() { float r = length(gl_PointCoord - .5) * 2.; gl_FragColor = vec4(c * smoothstep(1., .2, r), 1.); }` });

const attr = (n, k) => new BufferAttribute(new Float32Array(n * k), k), BEADS = 26;

export function createScene(canvas, onPick) {
  const gl = new WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" }); gl.setClearColor(new Color().setRGB(0.00016, 0.00019, 0.00026), 1);
  const scene = new Scene(), cam = new PerspectiveCamera(34, 1, 0.1, 50), globe = new Group(); scene.add(globe);
  const composer = new EffectComposer(gl); composer.addPass(new RenderPass(scene, cam)); const bloom = new UnrealBloomPass(new Vector2(1, 1), 0.34, 0.5, 0.55); composer.addPass(bloom); composer.addPass(new OutputPass());
  let pts = null, lines = null, net = null, pos = [], w = 1, h = 1, spin = 0.4, tilt = 0.28, vel = 0.1;
  const target = new Color("#ff8a4c"), sizes = { now: [], goal: [] };
  const bg = new BufferGeometry(); bg.setAttribute("position", attr(BEADS * 3, 3)); bg.setAttribute("tint", attr(BEADS * 3, 3)); const beads = new Points(bg, beadMat); beads.frustumCulled = false; scene.add(beads);

  function setNetwork(n) { // n = { k, threads: { from, to, coef } }
    for (const o of [pts, lines]) if (o) { globe.remove(o); o.geometry.dispose(); }
    net = n; const k = n.k; pos = [];
    for (let i = 0; i < k; i++) { const y = 1 - 2 * (i + 0.5) / k, r = Math.sqrt(1 - y * y), a = i * 2.399963; pos.push(new Vector3(r * Math.cos(a), y, r * Math.sin(a)).multiplyScalar(1.3)); }
    const g = new BufferGeometry(); g.setAttribute("position", new BufferAttribute(new Float32Array(pos.flatMap(p => [p.x, p.y, p.z])), 3)); g.setAttribute("value", attr(k, 1)); g.setAttribute("size", attr(k, 1));
    sizes.base = 0.3 * Math.min(1, Math.sqrt(60 / k)) + 0.09; sizes.now = Array(k).fill(0); sizes.goal = Array(k).fill(0.45);
    pts = new Points(g, neuronMat); pts.frustumCulled = false;
    const { from, to } = n.threads, m = from.length, P = new Float32Array(m * SEG * 6), S = new Float32Array(m * SEG * 2), at = (a, b, s, o) => { // arcs bent towards the centre
      const q = 1 - s, c = 0.28; for (const [i, e] of ["x", "y", "z"].entries()) P[o + i] = q * q * a[e] + 2 * q * s * c * (a[e] + b[e]) / 2 + s * s * b[e]; };
    for (let e = 0; e < m; e++) for (let j = 0; j < SEG; j++) { const o = (e * SEG + j) * 2; at(pos[from[e]], pos[to[e]], j / SEG, o * 3); at(pos[from[e]], pos[to[e]], (j + 1) / SEG, o * 3 + 3); S[o] = j / SEG; S[o + 1] = (j + 1) / SEG; }
    const l = new BufferGeometry(); l.setAttribute("position", new BufferAttribute(P, 3)); l.setAttribute("along", new BufferAttribute(S, 1)); l.setAttribute("flow", attr(m * SEG * 2, 1)); lines = new LineSegments(l, threadMat); lines.frustumCulled = false; globe.add(lines, pts);
  }
  function setReadout(share) { sizes.goal = share || Array(net.k).fill(0.45); }
  function setState(value, flow) { // value and flow in [0, 1]
    if (!pts) return; pts.geometry.attributes.value.array.set(value); pts.geometry.attributes.value.needsUpdate = true;
    const F = lines.geometry.attributes.flow; for (let e = 0, o = 0; e < flow.length; e++) for (let j = 0; j < SEG * 2; j++) F.array[o++] = flow[e]; F.needsUpdate = true;
  }
  function setStreams(input, truth, pred, a) { // the input comes in from the left, the output leaves on the right
    const P = bg.attributes.position.array, T = bg.attributes.tint.array, put = (i, x, y, c, f) => { P.set([x, y, 0], i * 3); T.set([c[0] * f, c[1] * f, c[2] * f], i * 3); }, u = uniforms.uColor.value, on = [u.r, u.g, u.b], room = Math.max(0.3, cam.right3 - 1.5), dx = 0.15;
    for (let i = 0; i < BEADS; i++) { const d = 1.5 + i * dx, fade = Math.max(0, 1 - i * dx / room), z = input[i], y = truth[i], p = pred?.[i]; put(i, -d + a * dx, (z || 0) * 0.3, [0.6, 0.65, 0.75], z == null ? 0 : fade); put(BEADS + i, d + a * dx, (y || 0) * 0.6, [0.1, 0.115, 0.15], y == null ? 0 : fade); put(BEADS * 2 + i, d + a * dx, (p || 0) * 0.6, on, p == null ? 0 : fade); }
    bg.attributes.position.needsUpdate = bg.attributes.tint.needsUpdate = true;
  }
  function resize() {
    const b = canvas.getBoundingClientRect(), dpr = Math.min(devicePixelRatio || 1, 2); if (!b.width) return; w = b.width; h = b.height;
    gl.setPixelRatio(dpr); gl.setSize(w, h, false); composer.setPixelRatio(dpr); composer.setSize(w, h); cam.aspect = w / h;
    const narrow = w < 560, t = Math.tan(cam.fov * Math.PI / 360); cam.position.z = 6.8; const fit = narrow || w < 760 ? 1.9 : 1.74; cam.zoom = Math.min(6.8 * t / fit, 6.8 * t * cam.aspect / fit) * (narrow ? 0.98 : 1);
    cam.right3 = 6.8 * t * cam.aspect / cam.zoom; cam.setViewOffset(w, h, narrow ? 0 : -Math.min(90, w * 0.1), narrow ? -h * 0.13 : -h * 0.02, w, h); cam.updateProjectionMatrix(); uniforms.uPx.value = h * dpr * cam.zoom / (2 * t);
  }
  function render(dt, phase, moving) {
    uniforms.uPhase.value = phase; uniforms.uColor.value.lerp(target, 1 - Math.exp(-dt * 5));
    if (!drag) { if (moving) spin += dt * vel; } globe.rotation.set(tilt, spin, 0);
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
