/* The colours of the page, read from style.css, for everything drawn by JavaScript. */
const css = getComputedStyle(document.documentElement), get = k => css.getPropertyValue(k).trim();
export const C = { bg: get("--bg"), ink: get("--ink"), mute: get("--mute"), grid: get("--line"), truth: get("--truth"), sas: get("--ember"), linear: get("--ice") };
