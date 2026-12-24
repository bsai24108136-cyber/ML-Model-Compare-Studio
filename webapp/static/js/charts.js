// Theme-aware Plotly helpers. Every chart is registered with a build function,
// so switching light/dark mode simply rebuilds it with the new colors.
/* global Plotly */

// Validated categorical palettes (same hue order in both modes).
const SERIES_LIGHT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"];
const SERIES_DARK = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"];

export const isDark = () => document.documentElement.getAttribute("data-theme") === "dark";
export const series = () => (isDark() ? SERIES_DARK : SERIES_LIGHT);

export function colors() {
  const cs = getComputedStyle(document.documentElement);
  const v = (n) => cs.getPropertyValue(n).trim();
  return {
    text: v("--text"), muted: v("--muted"), grid: v("--grid"), surface: v("--surface"),
    border: v("--border"), primary: v("--primary"), success: v("--success"),
    neutral: isDark() ? "#5b6472" : "#b4bcc8",
  };
}

export function sequential() {
  return isDark()
    ? [[0, "#1c2430"], [0.25, "#173d6e"], [0.55, "#2370cd"], [0.8, "#519ced"], [1, "#b6d5f8"]]
    : [[0, "#f3f7fd"], [0.2, "#cce3fd"], [0.45, "#84b9f3"], [0.7, "#2370cd"], [1, "#0e3d7e"]];
}

export function diverging() {
  const mid = isDark() ? "#383838" : "#efefef";
  return [[0, isDark() ? "#338ced" : "#1757ac"], [0.5, mid], [1, isDark() ? "#eb6263" : "#dc3c3d"]];
}

function merge(base, extra) {
  const out = { ...base };
  for (const [k, v] of Object.entries(extra || {})) {
    out[k] = v && typeof v === "object" && !Array.isArray(v) && base[k] && typeof base[k] === "object"
      ? merge(base[k], v) : v;
  }
  return out;
}

function baseLayout(layout = {}) {
  const c = colors();
  const axis = { gridcolor: c.grid, zerolinecolor: c.grid, linecolor: c.border, tickfont: { color: c.muted },
                 title: { font: { color: c.muted, size: 12 } }, automargin: true };
  const base = {
    font: { family: "system-ui, -apple-system, Segoe UI, Roboto, sans-serif", color: c.text, size: 12 },
    paper_bgcolor: c.surface, plot_bgcolor: c.surface,
    margin: { l: 50, r: 20, t: layout.title ? 48 : 16, b: 40 },
    title: { font: { size: 14, color: c.text }, x: 0, xanchor: "left" },
    xaxis: axis, yaxis: axis,
    legend: { orientation: "h", y: -0.18, font: { color: c.text } },
    hoverlabel: { bgcolor: c.surface, bordercolor: c.border, font: { color: c.text } },
    colorway: series(),
  };
  if (typeof layout.title === "string") layout = { ...layout, title: { text: layout.title } };
  const out = merge(base, layout);
  for (const k of Object.keys(layout)) {
    if (/^[xy]axis\d+$/.test(k)) out[k] = merge(axis, layout[k]);
  }
  return out;
}

const registry = new Map();

export function draw(el, build, opts = {}) {
  if (!el || typeof Plotly === "undefined") return;
  registry.set(el, { build, opts });
  render(el, build, opts);
}

function render(el, build, opts) {
  const spec = build();
  if (!spec) return;
  const config = {
    responsive: true, displaylogo: false,
    modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"],
    toImageButtonOptions: { format: "png", filename: opts.name || "chart", scale: 2 },
    ...(opts.static ? { staticPlot: true, displayModeBar: false } : {}),
    ...(spec.config || {}),
  };
  Plotly.react(el, spec.data, baseLayout(spec.layout), config);
}

export function redrawAll() {
  for (const [el, { build, opts }] of registry) {
    if (!document.body.contains(el)) { registry.delete(el); continue; }
    render(el, build, opts);
  }
}

export function resizeIn(root) {
  root.querySelectorAll(".js-plotly-plot").forEach((el) => {
    try { Plotly.Plots.resize(el); } catch (e) { /* not drawn yet */ }
  });
}

export function purgeIn(root) {
  root.querySelectorAll(".js-plotly-plot").forEach((el) => {
    registry.delete(el);
    try { Plotly.purge(el); } catch (e) { /* ignore */ }
  });
}

export function downloadPng(el, name) {
  if (!el || !el.data) return;
  Plotly.downloadImage(el, {
    format: "png", filename: name || "chart", scale: 2,
    width: Math.max(el.clientWidth, 700), height: Math.max(el.clientHeight, 420),
  });
}
