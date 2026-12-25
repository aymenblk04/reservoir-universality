/* The designs of the page. A design = a set of CSS rules (style.css, body[data-design]) and a shape for the network (scene.js).
   C holds the colours of the current design, read from the CSS, for everything drawn by JavaScript. */
export const DESIGNS = { orbit: "Orbit", galaxy: "Galaxy", paper: "Paper", helix: "Helix" };
export const C = {};
const listeners = [];
export const onDesign = f => listeners.push(f);
export function setDesign(name, save = true) {
  if (!DESIGNS[name]) name = "galaxy"; document.body.dataset.design = name; if (save) try { localStorage.setItem("design", name); } catch { /* private window */ }
  const css = getComputedStyle(document.body), get = k => css.getPropertyValue(k).trim();
  Object.assign(C, { name, bg: get("--bg"), ink: get("--ink"), mute: get("--mute"), grid: get("--line"), truth: get("--truth"), sas: get("--ember"), linear: get("--ice"), light: name === "paper" });
  for (const b of document.querySelectorAll("[data-pick]")) b.setAttribute("aria-pressed", b.dataset.pick === name);
  listeners.forEach(f => f(C));
}
export function initDesign() {
  for (const box of document.querySelectorAll(".designs")) for (const [k, n] of Object.entries(DESIGNS)) { const b = document.createElement("button"); b.type = "button"; b.dataset.pick = k; b.textContent = n; b.onclick = () => setDesign(k); box.append(b); }
  let saved = null; try { saved = localStorage.getItem("design"); } catch { /* private window */ } setDesign(new URLSearchParams(location.search).get("design") || saved || "galaxy", false);
}
