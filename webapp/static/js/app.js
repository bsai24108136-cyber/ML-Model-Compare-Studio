// Model Compare Studio - frontend logic.
import { icon, hydrateIcons } from "./icons.js";
import { colors, diverging, downloadPng, draw, purgeIn, redrawAll, resizeIn, sequential, series } from "./charts.js";

const STEPS = ["upload", "preview", "setup", "train", "results"];
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

const S = {
  step: "upload", maxStep: 0, dataset: null, models: [], columnCache: new Map(),
  edaTab: "target",
  setup: { target: null, task: "classification", detected: null, reason: "", date: "", group: "",
           drops: new Set(), suggestions: [], warning: null, speed: "full", quickRows: 5000, algos: new Set() },
  job: null, poll: null, results: null, views: {},
};

// --------------------------------------------------------------------------- //
// Utilities
// --------------------------------------------------------------------------- //
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (v, d = 4) => (v === null || v === undefined || Number.isNaN(v) ? "—" : Number(v).toFixed(d));
const fmtInt = (v) => Number(v).toLocaleString();
const pct = (v, d = 1) => (v === null || v === undefined ? "—" : `${(v * 100).toFixed(d)}%`);
const sig = (v) => (v === null || v === undefined ? "—" : Math.abs(v) >= 1000 ? Number(v).toLocaleString(undefined, { maximumFractionDigits: 1 }) : Number(v).toPrecision(4));
const truncate = (s, n = 18) => (String(s).length > n ? `${String(s).slice(0, n - 1)}…` : String(s));
const slug = (s) => String(s).toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "");

async function api(url, opts = {}) {
  const res = await fetch(url, opts);
  let body = null;
  try { body = await res.json(); } catch (e) { /* not JSON */ }
  if (!res.ok) {
    const detail = body && body.detail;
    throw new Error(typeof detail === "string" ? detail : `Request failed (${res.status}).`);
  }
  return body;
}

function toast(msg) {
  const t = $("#toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => t.classList.remove("show"), 2600);
}

function showAlert(el, msg, kind = "error") {
  el.className = `alert alert-${kind}`;
  el.innerHTML = `${icon(kind === "error" ? "alert" : kind === "warning" ? "alert" : "info")}<div class="alert-body">${msg}</div>`;
  el.hidden = false;
}

function h(tag, attrs = {}, html = "") {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (v !== false && v !== null && v !== undefined) el.setAttribute(k, v === true ? "" : v);
  }
  if (html) el.innerHTML = html;
  return el;
}

// Card with a title, optional caption and a PNG download button around a chart div.
function chartCard(parent, { title, caption = "", name, height = 400, ic = "chart" }) {
  const card = h("div", { class: "card chart-card" });
  card.innerHTML = `
    <div class="card-head"><h2>${icon(ic)}${esc(title)}</h2>
      <button class="icon-btn" type="button" title="Download chart as PNG" aria-label="Download ${esc(title)} as PNG">${icon("download")}</button>
    </div>${caption ? `<p class="chart-caption">${caption}</p>` : ""}`;
  const chart = h("div", { class: "chart" });
  chart.style.minHeight = `${height}px`;
  card.appendChild(chart);
  card.querySelector(".icon-btn").addEventListener("click", () => downloadPng(chart, name || slug(title)));
  parent.appendChild(card);
  return chart;
}

// --------------------------------------------------------------------------- //
// Navigation
// --------------------------------------------------------------------------- //
function goto(step) {
  const idx = STEPS.indexOf(step);
  if (idx < 0 || idx > S.maxStep) return;
  S.step = step;
  $$(".panel").forEach((p) => { p.hidden = p.dataset.panel !== step; });
  $$(".stepper li").forEach((li, i) => {
    li.classList.toggle("active", i === idx);
    li.classList.toggle("done", i < S.maxStep && i !== idx || i < idx);
    li.querySelector("button").disabled = i > S.maxStep;
    li.querySelector("button").setAttribute("aria-current", i === idx ? "step" : "false");
  });
  window.scrollTo({ top: 0, behavior: "smooth" });
  const panel = $(`#panel-${step}`);
  requestAnimationFrame(() => resizeIn(panel));
  if (step === "preview") renderEda();
}

// --------------------------------------------------------------------------- //
// 1. Upload
// --------------------------------------------------------------------------- //
let pendingFile = null;

function setupUpload() {
  const dz = $("#dropzone");
  const input = $("#file-input");
  ["dragenter", "dragover"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("dragover"); }));
  ["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("dragover"); }));
  dz.addEventListener("drop", (e) => { if (e.dataTransfer.files.length) uploadFile(e.dataTransfer.files[0]); });
  dz.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
  input.addEventListener("change", () => { if (input.files.length) uploadFile(input.files[0]); input.value = ""; });
  $("#sheet-load").addEventListener("click", () => pendingFile && uploadFile(pendingFile, $("#sheet-select").value));
}

async function uploadFile(file, sheet = null) {
  const status = $("#upload-status");
  const err = $("#upload-error");
  err.hidden = true;
  if (!sheet) $("#sheet-picker").hidden = true;
  const ok = /\.(csv|txt|tsv|xlsx|xls|xlsm)$/i.test(file.name);
  if (!ok) { showAlert(err, `<strong>${esc(file.name)}</strong> is not a CSV or Excel file.`); return; }
  status.hidden = false;
  status.innerHTML = `<div class="spinner small"></div><span>Reading <strong>${esc(file.name)}</strong>…</span>`;
  const form = new FormData();
  form.append("file", file);
  if (sheet) form.append("sheet", sheet);
  try {
    const data = await api("/api/upload", { method: "POST", body: form });
    status.hidden = true;
    if (data.needs_sheet) {
      pendingFile = file;
      $("#sheet-select").innerHTML = data.sheets.map((s) => `<option>${esc(s)}</option>`).join("");
      $("#sheet-picker").hidden = false;
      return;
    }
    $("#sheet-picker").hidden = true;
    await onDataset(data);
  } catch (e) {
    status.hidden = true;
    showAlert(err, `<strong>This file can't be used.</strong> ${esc(e.message)}`);
  }
}

async function onDataset(data) {
  stopPolling();
  S.dataset = data;
  S.columnCache.clear();
  S.results = null;
  S.edaTab = "target";
  const st = S.setup;
  st.target = data.suggested_target;
  st.date = ""; st.group = "";
  st.speed = data.n_rows > 5000 ? "quick" : "full";
  st.quickRows = 5000;
  st.algos = new Set(S.models.filter((m) => m.available).map((m) => m.key));
  await loadSuggest();
  S.maxStep = 2;
  renderPreview();
  renderSetup();
  goto("preview");
  toast(`Loaded ${fmtInt(data.n_rows)} rows and ${data.n_cols} columns`);
}

// --------------------------------------------------------------------------- //
// 2. Preview
// --------------------------------------------------------------------------- //
const ROLE_ICON = { numeric: "hash", category: "list", high_card: "list", text: "type", date: "calendar", empty: "missing" };

function renderPreview() {
  const d = S.dataset;
  $("#file-name").textContent = d.sheet ? `${d.name} · ${d.sheet}` : d.name;
  const k = d.kpis;
  const kpis = [
    ["rows", "Rows", fmtInt(d.n_rows)], ["columns", "Columns", fmtInt(d.n_cols)],
    ["hash", "Number columns", k.numeric], ["list", "Category columns", k.categorical],
    ["type", "Text columns", k.text], ["calendar", "Date columns", k.date],
    ["missing", "Missing cells", `${k.missing_pct.toFixed(1)}%`],
  ];
  $("#kpis").innerHTML = kpis.map(([ic, label, v], i) => `
    <div class="kpi" style="animation-delay:${i * 40}ms"><span class="kpi-icon">${icon(ic)}</span>
    <div><div class="kpi-value">${v}</div><div class="kpi-label">${label}</div></div></div>`).join("");
  $("#load-notes").innerHTML = d.notes.map((n) => `<div class="note-line">${icon("info")}${esc(n)}</div>`).join("");

  const head = d.head;
  $("#head-table").innerHTML = `<thead><tr>${head.columns.map((c) => `<th>${esc(c)}</th>`).join("")}</tr></thead>
    <tbody>${head.rows.map((r) => `<tr>${r.map((v) => v === null ? '<td class="null">empty</td>'
      : `<td class="${typeof v === "number" ? "num" : ""}">${esc(v)}</td>`).join("")}</tr>`).join("")}</tbody>`;

  $("#profile-table").innerHTML = `<thead><tr><th>Column</th><th>Detected type</th><th>Data type</th>
    <th>Missing</th><th class="num">Unique values</th><th>Example</th></tr></thead><tbody>${d.profile.map((p) => `
    <tr><td><strong>${esc(p.column)}</strong></td>
    <td><span class="type-badge ${p.role}">${icon(ROLE_ICON[p.role])} ${esc(p.type)}</span></td>
    <td class="muted">${esc(p.dtype)}</td>
    <td><div class="bar-cell"><div class="mini-bar"><span style="width:${p.missing_pct}%"></span></div><span class="small">${p.missing_pct}%</span></div></td>
    <td class="num">${fmtInt(p.unique)}</td><td class="muted">${esc(p.example)}</td></tr>`).join("")}</tbody>`;
  hydrateIcons($("#panel-preview"));
}

const colsByRole = (roles) => S.dataset.profile.filter((p) => roles.includes(p.role)).map((p) => p.column);

async function columnData(name, params = {}) {
  const q = new URLSearchParams({ name, ...params });
  const key = q.toString();
  if (!S.columnCache.has(key)) {
    S.columnCache.set(key, api(`/api/datasets/${S.dataset.dataset_id}/column?${q}`));
  }
  return S.columnCache.get(key);
}

async function renderEda() {
  if (!S.dataset) return;
  const tab = S.edaTab;
  $$("#eda-tabs .tab").forEach((t) => t.classList.toggle("active", t.dataset.eda === tab));
  const sel = $("#eda-column");
  const chart = $("#eda-chart");
  const msg = $("#eda-message");
  msg.hidden = true;
  chart.hidden = false;
  const options = tab === "hist" || tab === "box" ? colsByRole(["numeric"])
    : tab === "cat" ? colsByRole(["category", "high_card", "text"]) : [];
  sel.hidden = options.length === 0;
  if (options.length) {
    const prev = sel.dataset[tab];
    sel.innerHTML = options.map((c) => `<option ${c === prev ? "selected" : ""}>${esc(c)}</option>`).join("");
  }
  const empty = (text) => { purgeIn(chart.parentElement); chart.hidden = true; msg.hidden = false; msg.textContent = text; };
  const { target, task } = S.setup;
  try {
    if (tab === "target") {
      const d = await columnData(target, task === "classification" ? { as_category: true } : {});
      drawDistribution(chart, d, `Distribution of the target "${target}"`, `target_${slug(target)}`);
    } else if (tab === "hist") {
      if (!options.length) return empty("There are no number columns.");
      const col = sel.value;
      const d = await columnData(col);
      drawDistribution(chart, d, `Distribution of "${col}"`, `histogram_${slug(col)}`);
    } else if (tab === "box") {
      if (!options.length) return empty("There are no number columns.");
      const col = sel.value;
      const by = task === "classification" && col !== target ? { by: target } : {};
      const d = await columnData(col, by);
      draw(chart, () => {
        const pal = series();
        const groups = d.groups ? Object.entries(d.groups) : [[col, d.values]];
        return {
          data: groups.map(([g, v], i) => ({ type: "box", y: v, name: truncate(g, 20), marker: { color: d.groups ? pal[i % 8] : pal[0] }, boxpoints: "outliers" })),
          layout: { title: d.groups ? `"${col}" for each class of "${target}"` : `Spread of "${col}" (box = middle 50% of values)`, showlegend: false, yaxis: { title: { text: col } } },
        };
      }, { name: `boxplot_${slug(col)}` });
    } else if (tab === "cat") {
      if (!options.length) return empty("There are no category or text columns.");
      const col = sel.value;
      const d = await columnData(col, { as_category: true });
      drawDistribution(chart, d, `Most common values of "${col}"`, `categories_${slug(col)}`, true);
    } else if (tab === "missing") {
      const miss = S.dataset.profile.filter((p) => p.missing_pct > 0).sort((a, b) => b.missing_pct - a.missing_pct).slice(0, 40);
      if (!miss.length) return empty("No missing values in any column.");
      draw(chart, () => ({
        data: [{ type: "bar", orientation: "h", x: miss.map((m) => m.missing_pct), y: miss.map((m) => truncate(m.column, 30)),
                 marker: { color: series()[0] }, text: miss.map((m) => `${m.missing_pct}%`), textposition: "outside", cliponaxis: false,
                 hovertemplate: "%{y}: %{x}% missing<extra></extra>" }],
        layout: { title: "Share of missing values per column", yaxis: { autorange: "reversed" }, xaxis: { range: [0, 110], title: { text: "% missing" } },
                  height: Math.max(380, miss.length * 24 + 110) },
      }), { name: "missing_values" });
    } else if (tab === "corr") {
      const cr = S.dataset.correlation;
      if (!cr) return empty("At least two number columns are needed for a correlation heatmap.");
      draw(chart, () => ({
        data: [{ type: "heatmap", z: cr.matrix, x: cr.columns.map((x) => truncate(x, 16)), y: cr.columns.map((x) => truncate(x, 16)),
                 zmin: -1, zmax: 1, colorscale: diverging(), texttemplate: cr.columns.length <= 15 ? "%{z:.2f}" : "",
                 hovertemplate: "%{y} × %{x}: %{z:.2f}<extra></extra>", colorbar: { thickness: 12 } }],
        layout: { title: "Correlation between number columns (−1 to 1)", yaxis: { autorange: "reversed" },
                  height: Math.max(440, cr.columns.length * 26 + 140) },
      }), { name: "correlation_heatmap" });
    }
  } catch (e) {
    empty(`Could not draw this chart: ${e.message}`);
  }
}

function drawDistribution(el, d, title, name, horizontal = false) {
  draw(el, () => {
    const color = series()[0];
    if (d.kind === "category") {
      const n = d.labels.length;
      const bar = horizontal || n > 12
        ? { type: "bar", orientation: "h", x: d.counts, y: d.labels.map((l) => truncate(l, 28)), text: d.counts, textposition: "outside", cliponaxis: false }
        : { type: "bar", x: d.labels.map((l) => truncate(l, 18)), y: d.counts, text: d.counts, textposition: "outside", cliponaxis: false };
      return {
        data: [{ ...bar, marker: { color }, hovertemplate: (horizontal || n > 12 ? "%{y}: %{x:,} rows" : "%{x}: %{y:,} rows") + "<extra></extra>" }],
        layout: { title, height: horizontal || n > 12 ? Math.max(380, n * 24 + 110) : 420,
                  ...(horizontal || n > 12 ? { yaxis: { autorange: "reversed", type: "category" } } : { xaxis: { type: "category" } }) },
      };
    }
    return {
      data: [{ type: "histogram", x: d.values, nbinsx: 50, marker: { color, line: { color: colors().surface, width: 1 } },
               hovertemplate: "%{x}: %{y:,} rows<extra></extra>" }],
      layout: { title, bargap: 0.02, yaxis: { title: { text: "rows" } } },
    };
  }, { name });
}

// --------------------------------------------------------------------------- //
// 3. Setup
// --------------------------------------------------------------------------- //
async function loadSuggest(task = null) {
  const st = S.setup;
  const q = new URLSearchParams({ target: st.target });
  if (task) q.set("task", task);
  const r = await api(`/api/datasets/${S.dataset.dataset_id}/suggest?${q}`);
  st.detected = r.detected_task;
  st.reason = r.reason;
  st.task = r.task;
  st.suggestions = r.drops;
  st.drops = new Set(r.drops.filter((x) => x.preselect).map((x) => x.column));
  st.warning = r.warning;
  if (st.group === st.target) st.group = "";
  if (st.date === st.target) st.date = "";
}

function renderSetup() {
  const d = S.dataset;
  const st = S.setup;
  const cols = d.profile.map((p) => p.column);
  const role = Object.fromEntries(d.profile.map((p) => [p.column, p.role]));

  $("#target-select").innerHTML = cols.map((c) => `<option ${c === st.target ? "selected" : ""}>${esc(c)}</option>`).join("");
  $("#target-hint").innerHTML = `${icon("sparkles")} Suggested: <strong>${esc(d.suggested_target)}</strong>`;
  $$("#task-seg button").forEach((b) => b.classList.toggle("active", b.dataset.value === st.task));
  $("#task-hint").textContent = `Detected ${st.detected} because ${st.reason}.`;

  const others = cols.filter((c) => c !== st.target);
  const dates = others.filter((c) => role[c] === "date");
  $("#date-select").innerHTML = `<option value="">(none)</option>` +
    (dates.length ? `<optgroup label="Date columns">${dates.map((c) => `<option ${c === st.date ? "selected" : ""}>${esc(c)}</option>`).join("")}</optgroup>` : "") +
    `<optgroup label="Other columns">${others.filter((c) => !dates.includes(c)).map((c) => `<option ${c === st.date ? "selected" : ""}>${esc(c)}</option>`).join("")}</optgroup>`;
  $("#group-select").innerHTML = `<option value="">(none)</option>` +
    others.map((c) => `<option ${c === st.group ? "selected" : ""}>${esc(c)}</option>`).join("");

  const warn = $("#setup-warning");
  if (st.warning) showAlert(warn, esc(st.warning), "warning"); else warn.hidden = true;

  renderDrops(others);
  $$("#speed-seg button").forEach((b) => b.classList.toggle("active", b.dataset.value === st.speed));
  $("#quick-options").hidden = st.speed !== "quick";
  $("#quick-rows").value = String(st.quickRows);
  $("#speed-hint").textContent = st.speed === "quick"
    ? (d.n_rows <= st.quickRows ? "The file is smaller than this, so all rows are used." : `Trains on a random sample of ${fmtInt(st.quickRows)} rows. Good for a first look.`)
    : "Uses all rows. Slow models (SVM, KNN, MLP, Stacking and others) still train on a sample when the data is large, and are labelled in the results.";
  renderAlgos();
  renderSummary();
  hydrateIcons($("#panel-setup"));
}

function renderDrops(others) {
  const st = S.setup;
  const sugg = Object.fromEntries(st.suggestions.map((x) => [x.column, x]));
  $("#drop-chips").innerHTML = others.map((c) => {
    const s = sugg[c];
    const isGroup = c === st.group;
    return `<button type="button" class="chip ${st.drops.has(c) ? "removed" : ""}" data-col="${esc(c)}" ${isGroup ? "disabled" : ""}
      title="${esc(isGroup ? "Used as the group column (not an input)" : s ? s.reason : st.drops.has(c) ? "Removed: click to keep" : "Click to remove")}">
      ${s ? `<span class="chip-suggest">${icon("sparkles")}</span>` : ""}${esc(c)}${isGroup ? " · group" : ""}</button>`;
  }).join("");
  const n = [...st.drops].filter((c) => others.includes(c)).length;
  $("#drop-count").textContent = `${n} removed · ${others.length - n - (st.group ? 1 : 0)} used as inputs`;
  const reasons = $("#drop-reasons");
  reasons.hidden = st.suggestions.length === 0;
  $("#drop-reason-list").innerHTML = st.suggestions.map((x) =>
    `<li><strong>${esc(x.column)}</strong>${x.preselect ? "" : " (not pre-selected)"}: ${esc(x.reason)}</li>`).join("");
}

function renderAlgos() {
  const st = S.setup;
  const grid = $("#algo-grid");
  grid.innerHTML = S.models.map((m) => {
    const name = st.task === "classification" ? m.clf_name : m.reg_name;
    const on = st.algos.has(m.key) && m.available;
    const desc = m.available ? m.description.charAt(0).toUpperCase() + m.description.slice(1) : m.reason;
    return `<label class="algo ${on ? "on" : ""} ${m.available ? "" : "disabled"}" title="${esc(desc)}">
      <input type="checkbox" data-key="${m.key}" ${on ? "checked" : ""} ${m.available ? "" : "disabled"}>
      <span class="check">${icon("check")}</span>
      <span><span class="algo-name">${esc(name)}</span><span class="algo-desc">${esc(truncate(desc, 92))}</span>
      ${m.max_rows ? `<span class="algo-tag">Sampled above ${fmtInt(m.max_rows)} rows</span>` : ""}</span></label>`;
  }).join("");
  $("#algo-count").textContent = `${st.algos.size} of ${S.models.filter((m) => m.available).length}`;
  $("#train-btn").disabled = st.algos.size === 0;
}

function renderSummary() {
  const st = S.setup;
  const d = S.dataset;
  const nInputs = d.n_cols - 1 - [...st.drops].filter((c) => c !== st.target).length - (st.group && !st.drops.has(st.group) ? 1 : 0);
  const split = st.date ? `By time (${st.date})` : st.group ? `By group (${st.group})` : "Random 80/20";
  const rows = st.speed === "quick" ? Math.min(st.quickRows, d.n_rows) : d.n_rows;
  const items = [
    ["Target", st.target], ["Task", st.task === "classification" ? "Classification" : "Regression"],
    ["Split", split], ["Input columns", Math.max(nInputs, 0)], ["Rows used", fmtInt(rows)],
    ["Algorithms", st.algos.size], ["Ranked by", st.task === "classification" ? "Macro F1" : "RMSE"],
  ];
  $("#setup-summary").innerHTML = items.map(([k, v]) => `<li><span>${k}</span><span>${esc(v)}</span></li>`).join("");
}

function setupSetupEvents() {
  $("#target-select").addEventListener("change", async (e) => {
    S.setup.target = e.target.value;
    await loadSuggest();
    S.columnCache.clear();
    renderSetup();
  });
  $("#task-seg").addEventListener("click", async (e) => {
    const b = e.target.closest("button");
    if (!b || b.dataset.value === S.setup.task) return;
    await loadSuggest(b.dataset.value);
    renderSetup();
  });
  $("#date-select").addEventListener("change", (e) => { S.setup.date = e.target.value; renderSummary(); });
  $("#group-select").addEventListener("change", (e) => {
    S.setup.group = e.target.value;
    S.setup.drops.delete(S.setup.group);
    renderSetup();
  });
  $("#drop-chips").addEventListener("click", (e) => {
    const b = e.target.closest("button.chip");
    if (!b || b.disabled) return;
    const c = b.dataset.col;
    if (S.setup.drops.has(c)) S.setup.drops.delete(c); else S.setup.drops.add(c);
    renderDrops(S.dataset.profile.map((p) => p.column).filter((x) => x !== S.setup.target));
    hydrateIcons($("#drop-chips"));
    renderSummary();
  });
  $("#speed-seg").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    S.setup.speed = b.dataset.value;
    renderSetup();
  });
  $("#quick-rows").addEventListener("change", (e) => { S.setup.quickRows = Number(e.target.value); renderSetup(); });
  $("#algo-grid").addEventListener("change", (e) => {
    const k = e.target.dataset.key;
    if (!k) return;
    if (e.target.checked) S.setup.algos.add(k); else S.setup.algos.delete(k);
    e.target.closest(".algo").classList.toggle("on", e.target.checked);
    $("#algo-count").textContent = `${S.setup.algos.size} of ${S.models.filter((m) => m.available).length}`;
    $("#train-btn").disabled = S.setup.algos.size === 0;
    renderSummary();
  });
  $("#algo-all").addEventListener("click", () => { S.setup.algos = new Set(S.models.filter((m) => m.available).map((m) => m.key)); renderAlgos(); renderSummary(); });
  $("#algo-none").addEventListener("click", () => { S.setup.algos.clear(); renderAlgos(); renderSummary(); });
  $("#train-btn").addEventListener("click", startTraining);
}

// --------------------------------------------------------------------------- //
// 4. Train
// --------------------------------------------------------------------------- //
async function startTraining() {
  const st = S.setup;
  const err = $("#setup-error");
  err.hidden = true;
  if (st.date && st.date === st.group) { showAlert(err, "The date column and the group column must be different."); return; }
  if (!st.algos.size) { showAlert(err, "Select at least one algorithm."); return; }
  const order = S.models.map((m) => m.key).filter((k) => st.algos.has(k));
  const body = {
    dataset_id: S.dataset.dataset_id, target: st.target, task: st.task, date_col: st.date || null,
    group_col: st.group || null, drop_cols: [...st.drops].filter((c) => c !== st.target),
    speed: st.speed, quick_rows: st.quickRows, models: order,
  };
  $("#train-btn").disabled = true;
  try {
    const r = await api("/api/train", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    S.job = { id: r.job_id, since: 0, order, done: 0 };
    S.results = null;
    S.maxStep = 3;
    initTrainView(order);
    goto("train");
    stopPolling();
    S.poll = setInterval(pollJob, 700);
    pollJob();
  } catch (e) {
    showAlert(err, esc(e.message));
  } finally {
    $("#train-btn").disabled = false;
  }
}

function initTrainView(order) {
  const nameOf = (k) => { const m = S.models.find((x) => x.key === k); return S.setup.task === "classification" ? m.clf_name : m.reg_name; };
  $("#model-chips").innerHTML = order.map((k) => `<div class="model-chip" id="mc-${k}">
    <span class="mc-icon">${icon("dot")}</span><span class="mc-name">${esc(nameOf(k))}</span><span class="mc-score"></span></div>`).join("");
  $("#train-total").textContent = order.length;
  $("#train-done").textContent = "0";
  $("#progress-bar").style.width = "0%";
  $("#train-pct").textContent = "0%";
  $("#train-message").textContent = "Starting…";
  $("#train-spinner").classList.remove("stopped");
  $("#train-error").hidden = true;
  $("#train-actions").hidden = true;
}

function stopPolling() { if (S.poll) clearInterval(S.poll); S.poll = null; }

async function pollJob() {
  if (!S.job) return;
  let r;
  try {
    r = await api(`/api/jobs/${S.job.id}?since=${S.job.since}`);
  } catch (e) {
    stopPolling();
    showAlert($("#train-error"), esc(e.message));
    $("#train-actions").hidden = false;
    return;
  }
  S.job.since = r.n_events;
  for (const ev of r.events) {
    const chip = $(`#mc-${ev.key}`);
    if (!chip) continue;
    chip.className = `model-chip ${ev.type === "start" ? "running" : ev.type}`;
    const ic = chip.querySelector(".mc-icon");
    if (ev.type === "start") ic.innerHTML = icon("loader");
    if (ev.type === "done") {
      ic.innerHTML = icon("check");
      chip.querySelector(".mc-score").innerHTML = `${fmt(ev.score, 3)} · ${ev.time.toFixed(1)}s${ev.sampled ? ' <span class="sample-badge">sample</span>' : ""}`;
      chip.title = `${ev.metric}: ${fmt(ev.score)}`;
      S.job.done += 1;
    }
    if (ev.type === "failed") {
      ic.innerHTML = icon("x");
      chip.querySelector(".mc-score").textContent = "failed";
      chip.title = ev.reason;
      S.job.done += 1;
    }
  }
  $("#train-done").textContent = S.job.done;
  const p = Math.round((r.progress || 0) * 100);
  $("#progress-bar").style.width = `${p}%`;
  $("#train-pct").textContent = `${p}%`;
  $("#train-message").textContent = r.message;
  $("#train-elapsed").textContent = `${Math.round(r.elapsed)}s`;

  if (r.status === "done") {
    stopPolling();
    $("#train-spinner").classList.add("stopped");
    $("#progress-bar").style.width = "100%";
    $("#train-pct").textContent = "100%";
    S.results = r.results;
    S.maxStep = 4;
    renderResults();
    setTimeout(() => goto("results"), 600);
  } else if (r.status === "error") {
    stopPolling();
    $("#train-spinner").classList.add("stopped");
    showAlert($("#train-error"), `<strong>Training could not finish.</strong> ${esc(r.error)}`);
    $("#train-actions").hidden = false;
  }
}

// --------------------------------------------------------------------------- //
// 5. Results
// --------------------------------------------------------------------------- //
const LOWER = new Set(["RMSE", "MAE"]);
let sortState = { col: null, asc: true };

function renderResults() {
  const R = S.results;
  purgeIn($("#result-views"));
  $("#result-views").innerHTML = "";
  S.views = {};
  const isClf = R.task === "classification";
  const prep = R.prep;
  $("#results-sub").textContent = `${isClf ? "Classification" : "Regression"} · target "${R.target}" · ${fmtInt(prep.n_train)} training rows, ${fmtInt(prep.n_test)} test rows`;

  if (!R.rows.length) {
    $("#best-card").hidden = true;
    $("#best-kpis").innerHTML = "";
    $("#results-warnings").innerHTML = "";
    $("#results-table").innerHTML = "";
    $("#failures").innerHTML = `<div class="alert alert-error">${icon("alert")}<div class="alert-body"><strong>Every model failed.</strong><ul>${R.failures.map((f) => `<li><strong>${esc(f.model)}</strong>: ${esc(f.reason)}</li>`).join("")}</ul></div></div>`;
    $("#result-tabs").innerHTML = "";
    return;
  }
  $("#best-card").hidden = false;
  const best = R.rows.find((r) => r.key === R.best_key);
  $("#best-name").textContent = R.best_name;
  $("#best-text").textContent = R.explanation;

  const b = best.metrics;
  const base = R.baseline;
  const kp = isClf
    ? [["gauge", "Macro F1", fmt(b["F1 (macro)"], 3), `baseline ${fmt(base["F1 (macro)"], 3)}`],
       ["target", "Accuracy", pct(b.Accuracy), `baseline ${pct(base.Accuracy)}`],
       ["curve", "ROC-AUC", fmt(b["ROC-AUC"], 3), "0.5 = guessing"],
       ["clock", "Training time", `${best.time.toFixed(2)}s`, best.trained_on]]
    : [["gauge", "RMSE", sig(b.RMSE), `baseline ${sig(base.RMSE)}`],
       ["target", "MAE", sig(b.MAE), `baseline ${sig(base.MAE)}`],
       ["curve", "R²", fmt(b["R²"], 3), "1.0 = perfect"],
       ["clock", "Training time", `${best.time.toFixed(2)}s`, best.trained_on]];
  $("#best-kpis").innerHTML = kp.map(([ic, label, v, sub], i) => `<div class="kpi" style="animation-delay:${i * 50}ms">
    <span class="kpi-icon">${icon(ic)}</span><div><div class="kpi-value">${v}</div><div class="kpi-label">${label} · ${esc(sub)}</div></div></div>`).join("");

  $("#results-warnings").innerHTML = prep.warnings.map((w) => `<div class="alert alert-warning">${icon("alert")}<div class="alert-body">${esc(w)}</div></div>`).join("");
  const r = prep.roles;
  $("#prep-list").innerHTML = [
    `<strong>Split:</strong> ${esc(prep.split_method)}.`,
    ...prep.notes.map(esc),
    `<strong>Inputs:</strong> ${prep.n_features} columns: ${r.numeric} number (missing values filled with the median), ${r.category} category (one-hot encoded), ${r.high_card} category with many values (target encoded), ${r.date} date (split into year, month, day, weekday), ${r.text} free text (word scores). All of this was learned from the training rows only.`,
  ].map((x) => `<li>${x}</li>`).join("");

  $("#dl-csv").href = `/api/jobs/${S.job.id}/results.csv`;
  $("#dl-model").href = `/api/jobs/${S.job.id}/model`;
  $("#dl-model").innerHTML = `${icon("download")}Best model (${esc(R.best_name)})`;
  $("#rank-hint").textContent = `Ranked by ${R.metric} on the test set (${R.lower_better ? "lower" : "higher"} is better). Click a column header to sort. The best model is highlighted.`;
  sortState = { col: null, asc: true };
  renderTable();
  $("#failures").innerHTML = R.failures.length ? `<details class="reasons"><summary>${R.failures.length} model(s) failed or were skipped</summary><ul>${R.failures.map((f) => `<li><strong>${esc(f.model)}</strong>: ${esc(f.reason)}</li>`).join("")}</ul></details>` : "";

  const tabs = isClf
    ? [["overview", "Overview", "chart"], ["confusion", "Confusion matrices", "grid"], ["perclass", "Per-class metrics", "list"], ["curves", "ROC & PR curves", "curve"], ["insights", "Best model insights", "bulb"]]
    : [["overview", "Overview", "chart"], ["predictions", "Predictions", "scatter"], ["insights", "Best model insights", "bulb"]];
  $("#result-tabs").innerHTML = tabs.map(([k, label, ic], i) => `<button class="tab ${i === 0 ? "active" : ""}" data-view="${k}" type="button">${icon(ic)}${label}</button>`).join("");
  showView("overview");
}

function tableColumns() {
  const R = S.results;
  if (R.task === "classification") {
    return ["Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)", "Precision (weighted)", "Recall (weighted)", "F1 (weighted)", "ROC-AUC"]
      .filter((m) => R.metric_names.includes(m));
  }
  return R.metric_names;
}

function renderTable() {
  const R = S.results;
  const mcols = tableColumns();
  let rows = [...R.rows];
  if (sortState.col) {
    const get = (r) => sortState.col === "time" ? r.time : sortState.col === "model" ? r.model : sortState.col === "rank" ? r.rank : r.metrics[sortState.col];
    rows.sort((a, b) => {
      const x = get(a), y = get(b);
      if (x === null) return 1;
      if (y === null) return -1;
      return (x > y ? 1 : x < y ? -1 : 0) * (sortState.asc ? 1 : -1);
    });
  }
  const th = (key, label, num = true) => `<th class="${num ? "num" : ""} ${sortState.col === key ? "sorted" : ""}" data-sort="${esc(key)}">${esc(label)}<span class="sort">${sortState.col === key ? (sortState.asc ? "▲" : "▼") : "↕"}</span></th>`;
  $("#results-table").innerHTML = `<thead><tr>${th("rank", "#")}${th("model", "Model", false)}${mcols.map((m) => th(m, m)).join("")}${th("time", "Time (s)")}<th>Trained on</th></tr></thead>
    <tbody>${rows.map((r) => `<tr class="${r.key === R.best_key ? "best" : ""}">
      <td class="num">${r.rank}</td>
      <td><strong>${r.key === R.best_key ? icon("trophy") + " " : ""}${esc(r.model)}</strong></td>
      ${mcols.map((m) => `<td class="num">${fmt(r.metrics[m])}</td>`).join("")}
      <td class="num">${r.time.toFixed(2)}</td>
      <td>${r.sampled ? `<span class="sample-badge">sample</span> ${fmtInt(r.rows_used)} rows` : `all ${fmtInt(r.rows_used)} rows`}</td></tr>`).join("")}
      ${R.failures.map((f) => `<tr class="failed"><td class="num">—</td><td><strong>${esc(f.model)}</strong></td><td colspan="${mcols.length + 2}">${icon("x")} Failed: ${esc(f.reason)}</td></tr>`).join("")}
    </tbody>`;
}

function showView(name) {
  $$("#result-tabs .tab").forEach((t) => t.classList.toggle("active", t.dataset.view === name));
  const host = $("#result-views");
  Object.values(S.views).forEach((v) => { v.hidden = true; });
  if (!S.views[name]) {
    const v = h("div", { class: "view" });
    host.appendChild(v);
    S.views[name] = v;
    ({ overview: viewOverview, confusion: viewConfusion, perclass: viewPerClass, curves: viewCurves,
       predictions: viewPredictions, insights: viewInsights })[name](v);
    hydrateIcons(v);
  }
  S.views[name].hidden = false;
  requestAnimationFrame(() => resizeIn(S.views[name]));
}

const modelName = (key) => S.results.rows.find((r) => r.key === key).model;
const bestFirstColors = (rows) => rows.map((r) => (r.key === S.results.best_key ? series()[0] : colors().neutral));

function viewOverview(v) {
  const R = S.results;
  const rows = R.rows;
  const isClf = R.task === "classification";
  if (isClf) {
    const card = h("div", { class: "card chart-card" });
    card.innerHTML = `<div class="card-head"><h2>${icon("chart")}Accuracy, precision, recall and F1 for every model</h2>
      <div class="row"><div class="segmented" id="avg-seg"><button type="button" data-value="macro" class="active">Macro</button><button type="button" data-value="weighted">Weighted</button></div>
      <button class="icon-btn" type="button" title="Download chart as PNG">${icon("download")}</button></div></div>
      <p class="chart-caption">Macro average treats every class equally. Weighted average gives bigger classes more weight. Models are in rank order.</p>`;
    const chart = h("div", { class: "chart" });
    chart.style.minHeight = "460px";
    card.appendChild(chart);
    v.appendChild(card);
    let avg = "macro";
    const build = () => {
      const pal = series();
      const names = ["Accuracy", `Precision (${avg})`, `Recall (${avg})`, `F1 (${avg})`];
      return {
        data: names.map((m, i) => ({ type: "bar", name: m.replace(` (${avg})`, ""), x: rows.map((r) => r.model), y: rows.map((r) => r.metrics[m]),
                                     marker: { color: pal[i] }, hovertemplate: `%{x}<br>${m}: %{y:.4f}<extra></extra>` })),
        layout: { barmode: "group", bargap: 0.25, bargroupgap: 0.08, height: 460, yaxis: { range: [0, 1.05], title: { text: "score (1.0 = perfect)" } },
                  xaxis: { tickangle: -35 }, legend: { orientation: "h", y: 1.1 } },
      };
    };
    draw(chart, build, { name: "metrics_grouped_bar" });
    card.querySelector("#avg-seg").addEventListener("click", (e) => {
      const b = e.target.closest("button"); if (!b) return;
      avg = b.dataset.value;
      $$("#avg-seg button", card).forEach((x) => x.classList.toggle("active", x === b));
      draw(chart, build, { name: `metrics_grouped_bar_${avg}` });
    });
    card.querySelector(".icon-btn").addEventListener("click", () => downloadPng(chart, `metrics_grouped_bar_${avg}`));
  } else {
    const grid = h("div", { class: "chart-grid" });
    v.appendChild(grid);
    for (const m of ["RMSE", "MAE", "R²"]) {
      const lower = LOWER.has(m);
      const sorted = [...rows].filter((r) => r.metrics[m] !== null).sort((a, b) => (lower ? b.metrics[m] - a.metrics[m] : a.metrics[m] - b.metrics[m]));
      const el = chartCard(grid, { title: `${m} (${lower ? "lower" : "higher"} is better)`, name: `metric_${slug(m)}`, height: Math.max(380, sorted.length * 24 + 100) });
      draw(el, () => ({
        data: [{ type: "bar", orientation: "h", x: sorted.map((r) => r.metrics[m]), y: sorted.map((r) => r.model), marker: { color: bestFirstColors(sorted) },
                 text: sorted.map((r) => sig(r.metrics[m])), textposition: "outside", cliponaxis: false, hovertemplate: `%{y}: %{x:.4g}<extra></extra>` }],
        layout: { height: Math.max(380, sorted.length * 24 + 100), margin: { r: 60 } },
      }), { name: `metric_${slug(m)}` });
    }
  }

  const grid2 = h("div", { class: "chart-grid" });
  grid2.style.marginTop = "1rem";
  v.appendChild(grid2);
  const byTime = [...rows].sort((a, b) => b.time - a.time);
  const tEl = chartCard(grid2, { title: "Training time", caption: "Seconds, on a log scale. Models trained on a sample are marked.", name: "training_time", height: Math.max(380, rows.length * 24 + 100), ic: "clock" });
  draw(tEl, () => ({
    data: [{ type: "bar", orientation: "h", x: byTime.map((r) => Math.max(r.time, 1e-3)), y: byTime.map((r) => r.model + (r.sampled ? " *" : "")),
             marker: { color: bestFirstColors(byTime) }, text: byTime.map((r) => `${r.time.toFixed(2)}s`), textposition: "outside", cliponaxis: false,
             customdata: byTime.map((r) => r.trained_on), hovertemplate: "%{y}: %{x:.2f}s<br>Trained on %{customdata}<extra></extra>" }],
    layout: { xaxis: { type: "log", title: { text: "seconds (log scale)" } }, height: Math.max(380, rows.length * 24 + 100), margin: { r: 60 } },
  }), { name: "training_time" });

  const sEl = chartCard(grid2, { title: `${R.metric} vs training time`, caption: R.lower_better ? "Bottom-left is best: low error, fast." : "Top-left is best: high score, fast.", name: "score_vs_time", height: 460, ic: "scatter" });
  draw(sEl, () => {
    const c = colors();
    return {
      data: [{ type: "scatter", mode: "markers+text", x: rows.map((r) => Math.max(r.time, 1e-3)), y: rows.map((r) => r.metrics[R.metric]),
               text: rows.map((r) => truncate(r.model, 16)), textposition: "top center", textfont: { size: 10, color: c.muted },
               marker: { size: 11, color: bestFirstColors(rows), line: { width: 2, color: c.surface } },
               customdata: rows.map((r) => r.model), hovertemplate: `%{customdata}<br>${R.metric}: %{y:.4f}<br>%{x:.2f}s<extra></extra>` }],
      layout: { height: 460, xaxis: { type: "log", title: { text: "training time, seconds (log scale)" } }, yaxis: { title: { text: R.metric } } },
    };
  }, { name: "score_vs_time" });

  const cv = R.cv.filter((c) => c.scores && c.scores.length);
  if (cv.length) {
    const method = { TimeSeriesSplit: "time-ordered folds (train on the past, test on the future)", GroupKFold: "group folds (a group is never in both training and validation)",
                     StratifiedKFold: "stratified folds (same class mix in every fold)", KFold: "random folds" }[cv[0].method] || "folds";
    const el = chartCard(v, { title: "Cross-validation of the top 5 models", caption: `5-fold cross-validation on the training data using ${method}, on up to ${fmtInt(Math.max(...cv.map((c) => c.rows)))} rows. A short box means the model is stable.`, name: "cross_validation", height: 420, ic: "layers" });
    draw(el, () => ({
      data: cv.map((c) => ({ type: "box", name: c.model, y: c.scores.filter((s) => s !== null), boxpoints: "all", jitter: 0.3, pointpos: 0,
                             marker: { color: series()[0], size: 7 }, line: { color: series()[0] } })),
      layout: { showlegend: false, height: 420, yaxis: { title: { text: R.metric } } },
    }), { name: "cross_validation" });
  } else if (R.cv_note) {
    v.insertAdjacentHTML("beforeend", `<div class="alert alert-info">${icon("info")}<div class="alert-body">${esc(R.cv_note)}</div></div>`);
  }
}

// ---- classification views ----------------------------------------------------
function confusionSpec(key, { big = false } = {}) {
  const R = S.results;
  const cm = R.per_model[key].confusion;
  const names = R.class_names.map((c) => truncate(c, big ? 20 : 12));
  const rowPct = cm.map((row) => { const s = row.reduce((a, b) => a + b, 0); return row.map((v) => (s ? v / s : 0)); });
  const n = names.length;
  const showText = big ? n <= 15 : n <= 5;
  const text = cm.map((row, i) => row.map((v, j) => (big ? `${v}<br>${(rowPct[i][j] * 100).toFixed(0)}%` : `${(rowPct[i][j] * 100).toFixed(0)}%`)));
  return {
    data: [{ type: "heatmap", z: rowPct, x: names, y: names, zmin: 0, zmax: 1, colorscale: sequential(), showscale: big,
             text, texttemplate: showText ? "%{text}" : "", textfont: { size: big ? 13 : 11 },
             customdata: cm, hovertemplate: "Actual %{y}<br>Predicted %{x}<br>%{customdata} rows (%{z:.0%} of actual)<extra></extra>",
             colorbar: { thickness: 12, tickformat: ".0%", title: { text: "of actual", side: "right" } } }],
    layout: {
      height: big ? Math.max(460, n * 42 + 160) : 220,
      margin: big ? { l: 80, r: 20, t: 20, b: 70 } : { l: n > 8 ? 10 : 60, r: 6, t: 6, b: n > 8 ? 10 : 40 },
      xaxis: { title: big ? { text: "Predicted class" } : undefined, type: "category", showticklabels: big || n <= 8, tickangle: big ? -30 : 0 },
      yaxis: { title: big ? { text: "Actual class" } : undefined, type: "category", autorange: "reversed", showticklabels: big || n <= 8 },
    },
  };
}

function openConfusion(key) {
  const R = S.results;
  const row = R.rows.find((r) => r.key === key);
  openModal(`Confusion matrix: ${row.model}`, (body) => {
    body.insertAdjacentHTML("beforeend", `<p class="chart-caption">Each row is the actual class, each column the predicted class. Cells show the count and the share of that actual class. The diagonal is correct predictions.
      Macro F1 ${fmt(row.metrics["F1 (macro)"], 3)} · Accuracy ${pct(row.metrics.Accuracy)}.</p>`);
    const btn = h("button", { class: "btn btn-sm btn-ghost", type: "button" }, `${icon("download")}Download PNG`);
    body.appendChild(btn);
    const el = h("div", { class: "chart" });
    body.appendChild(el);
    draw(el, () => confusionSpec(key, { big: true }), { name: `confusion_${key}` });
    btn.addEventListener("click", () => downloadPng(el, `confusion_matrix_${key}`));
    body.appendChild(perClassTable(key));
  });
}

function viewConfusion(v) {
  const R = S.results;
  v.insertAdjacentHTML("beforeend", `<p class="hint" style="margin-bottom:1rem">One confusion matrix per model, colored by the share of each actual class that was predicted as each class. The darker the diagonal, the better. <strong>Click a matrix to enlarge it</strong> with counts and percentages.</p>`);
  const grid = h("div", { class: "mini-grid" });
  v.appendChild(grid);
  R.rows.forEach((r, i) => {
    const card = h("button", { class: `mini-card ${r.key === R.best_key ? "best" : ""}`, type: "button", style: `animation-delay:${Math.min(i, 12) * 35}ms` });
    card.innerHTML = `<div class="mini-title"><span>${r.key === R.best_key ? icon("trophy") + " " : ""}${esc(r.model)}</span><span>F1 ${fmt(r.metrics["F1 (macro)"], 3)}</span></div>`;
    const el = h("div", { class: "mini-chart" });
    card.appendChild(el);
    card.insertAdjacentHTML("beforeend", `<div class="mini-foot">${icon("maximize")} Click to enlarge</div>`);
    card.addEventListener("click", () => openConfusion(r.key));
    grid.appendChild(card);
    draw(el, () => confusionSpec(r.key), { static: true });
  });
}

function perClassTable(key) {
  const R = S.results;
  const pc = R.per_model[key].per_class;
  const m = R.rows.find((r) => r.key === key).metrics;
  const wrap = h("div", { class: "table-wrap" });
  wrap.style.marginTop = "1rem";
  wrap.innerHTML = `<table class="data-table"><thead><tr><th>Class</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">F1</th><th class="num">Rows in test set</th></tr></thead><tbody>
    ${pc.map((c) => `<tr><td><strong>${esc(c.class)}</strong></td><td class="num">${fmt(c.precision)}</td><td class="num">${fmt(c.recall)}</td><td class="num">${fmt(c.f1)}</td><td class="num">${fmtInt(c.support)}</td></tr>`).join("")}
    <tr><td class="muted">Macro average</td><td class="num">${fmt(m["Precision (macro)"])}</td><td class="num">${fmt(m["Recall (macro)"])}</td><td class="num">${fmt(m["F1 (macro)"])}</td><td></td></tr>
    <tr><td class="muted">Weighted average</td><td class="num">${fmt(m["Precision (weighted)"])}</td><td class="num">${fmt(m["Recall (weighted)"])}</td><td class="num">${fmt(m["F1 (weighted)"])}</td><td></td></tr>
    </tbody></table>`;
  return wrap;
}

function modelSelect(id, onChange, filter = () => true) {
  const R = S.results;
  const wrap = h("div", { class: "row wrap" });
  wrap.style.marginBottom = "1rem";
  const opts = R.rows.filter(filter);
  wrap.innerHTML = `<label class="field-label" for="${id}" style="margin:0">Model</label>
    <select id="${id}" class="select select-sm">${opts.map((r) => `<option value="${r.key}" ${r.key === R.best_key ? "selected" : ""}>${esc(r.model)}${r.key === R.best_key ? " (best)" : ""}</option>`).join("")}</select>`;
  wrap.querySelector("select").addEventListener("change", (e) => onChange(e.target.value));
  return { el: wrap, first: opts.some((r) => r.key === R.best_key) ? R.best_key : opts[0]?.key };
}

function viewPerClass(v) {
  const holder = h("div");
  const render = (key) => {
    purgeIn(holder);
    holder.innerHTML = "";
    const R = S.results;
    const pc = R.per_model[key].per_class;
    const el = chartCard(holder, { title: `Precision, recall and F1 for each class: ${modelName(key)}`, caption: "Precision: when the model says this class, how often it is right. Recall: how many rows of this class it finds. F1 balances the two.", name: `per_class_${key}`, height: 420, ic: "chart" });
    draw(el, () => {
      const pal = series();
      return {
        data: [["precision", "Precision"], ["recall", "Recall"], ["f1", "F1"]].map(([k, label], i) => ({
          type: "bar", name: label, x: pc.map((c) => truncate(c.class, 18)), y: pc.map((c) => c[k]), marker: { color: pal[i] },
          customdata: pc.map((c) => c.support), hovertemplate: `%{x}<br>${label}: %{y:.3f}<br>%{customdata} test rows<extra></extra>` })),
        layout: { barmode: "group", height: 420, yaxis: { range: [0, 1.05] }, xaxis: { type: "category" }, legend: { orientation: "h", y: 1.12 } },
      };
    }, { name: `per_class_${key}` });
    holder.appendChild(perClassTable(key));
    hydrateIcons(holder);
  };
  const sel = modelSelect("pc-model", render);
  v.appendChild(sel.el);
  v.appendChild(holder);
  render(sel.first);
}

function curveTraces(kind, curves, { lineColors, visible }) {
  return curves.map((c, i) => ({
    type: "scatter", mode: "lines", name: c.name, x: c[kind].x, y: c[kind].y,
    line: { width: lineColors[i] === colors().neutral ? 1.5 : 2.5, color: lineColors[i] },
    visible: visible[i] ? true : "legendonly",
    hovertemplate: `${esc(c.name)}<br>${kind === "roc" ? "FPR %{x:.3f}, TPR %{y:.3f}" : "Recall %{x:.3f}, Precision %{y:.3f}"}<extra></extra>`,
  }));
}

function curvesLayout(kind, prevalence) {
  const c = colors();
  const shapes = kind === "roc"
    ? [{ type: "line", x0: 0, y0: 0, x1: 1, y1: 1, line: { dash: "dash", color: c.neutral, width: 1.5 } }]
    : prevalence !== null ? [{ type: "line", x0: 0, y0: prevalence, x1: 1, y1: prevalence, line: { dash: "dash", color: c.neutral, width: 1.5 } }] : [];
  return {
    height: 480, shapes,
    xaxis: { range: [0, 1], title: { text: kind === "roc" ? "False positive rate" : "Recall" } },
    yaxis: { range: [0, 1.02], title: { text: kind === "roc" ? "True positive rate" : "Precision" } },
    legend: { orientation: "v", x: 1.02, y: 1, font: { size: 11 } }, margin: { r: 10 },
  };
}

function viewCurves(v) {
  const R = S.results;
  const binary = R.class_names.length === 2;
  const withScores = R.rows.filter((r) => R.per_model[r.key].curves);
  if (!withScores.length) {
    v.innerHTML = `<div class="empty-note">None of the models produced scores, so curves are not available.</div>`;
    return;
  }
  if (binary) {
    const prevalence = R.support[1] / (R.support[0] + R.support[1]);
    v.insertAdjacentHTML("beforeend", `<p class="hint" style="margin-bottom:1rem">Positive class: <strong>${esc(R.positive_class)}</strong>. The top 5 models are shown in color. Click a name in the legend to show or hide any other model. Models without scores are left out.</p>`);
    const grid = h("div", { class: "chart-grid" });
    v.appendChild(grid);
    const build = (kind) => () => {
      const pal = series();
      const curves = withScores.map((r) => {
        const c = R.per_model[r.key].curves[0];
        return { name: `${truncate(r.model, 20)} (${kind === "roc" ? "AUC" : "AP"} ${fmt(kind === "roc" ? c.roc.auc : c.pr.ap, 3)})`, roc: c.roc, pr: c.pr };
      });
      const lineColors = curves.map((_, i) => (i < 5 ? pal[i] : colors().neutral));
      return { data: curveTraces(kind, curves, { lineColors, visible: curves.map((_, i) => i < 5) }), layout: curvesLayout(kind, prevalence) };
    };
    draw(chartCard(grid, { title: "ROC curves", caption: "Closer to the top-left corner is better. The dashed line is random guessing.", name: "roc_curves", height: 480, ic: "curve" }), build("roc"), { name: "roc_curves" });
    draw(chartCard(grid, { title: "Precision-recall curves", caption: "Closer to the top-right corner is better. The dashed line is the share of positive rows.", name: "precision_recall_curves", height: 480, ic: "curve" }), build("pr"), { name: "precision_recall_curves" });
  } else {
    const holder = h("div");
    const render = (key) => {
      purgeIn(holder);
      holder.innerHTML = "";
      const grid = h("div", { class: "chart-grid" });
      holder.appendChild(grid);
      const cs = R.per_model[key].curves;
      const build = (kind) => () => {
        const pal = series();
        const curves = cs.map((c) => ({ name: `${truncate(c.label, 18)} (${kind === "roc" ? "AUC" : "AP"} ${fmt(kind === "roc" ? c.roc.auc : c.pr.ap, 3)})`, roc: c.roc, pr: c.pr }));
        return { data: curveTraces(kind, curves, { lineColors: curves.map((_, i) => pal[i % 8]), visible: curves.map(() => true) }), layout: curvesLayout(kind, null) };
      };
      const extra = R.class_names.length > 8 ? " Showing the 8 largest classes." : "";
      draw(chartCard(grid, { title: `ROC curves: ${modelName(key)}`, caption: `One curve per class (that class vs all others).${extra}`, name: `roc_${key}`, height: 480, ic: "curve" }), build("roc"), { name: `roc_${key}` });
      draw(chartCard(grid, { title: `Precision-recall curves: ${modelName(key)}`, caption: `One curve per class (that class vs all others).${extra}`, name: `pr_${key}`, height: 480, ic: "curve" }), build("pr"), { name: `pr_${key}` });
      hydrateIcons(holder);
    };
    const sel = modelSelect("curve-model", render, (r) => R.per_model[r.key].curves);
    v.appendChild(sel.el);
    v.appendChild(holder);
    render(sel.first);
  }
}

// ---- regression views ----------------------------------------------------------
function regSpecs(key, n = Infinity) {
  const R = S.results;
  const a = R.actual.slice(0, n);
  const p = R.predicted[key].slice(0, n);
  const lo = Math.min(...a, ...p), hi = Math.max(...a, ...p);
  const err = p.map((v, i) => v - a[i]);
  const c = () => colors();
  return {
    avp: () => ({
      data: [{ type: n < 1000 ? "scatter" : "scattergl", mode: "markers", x: a, y: p, marker: { size: n < 1000 ? 5 : 7, color: series()[0], opacity: 0.6, line: { width: n < 1000 ? 0 : 1, color: c().surface } },
               hovertemplate: "Actual %{x:.4g}<br>Predicted %{y:.4g}<extra></extra>" }],
      layout: { shapes: [{ type: "line", x0: lo, y0: lo, x1: hi, y1: hi, line: { dash: "dash", color: c().neutral, width: 1.5 } }],
                xaxis: { title: { text: n < 1000 ? "" : "Actual value" } }, yaxis: { title: { text: n < 1000 ? "" : "Predicted value" } }, showlegend: false,
                ...(n < 1000 ? { height: 220, margin: { l: 40, r: 6, t: 6, b: 30 } } : { height: 440 }) },
    }),
    resid: () => ({
      data: [{ type: "scattergl", mode: "markers", x: p, y: err, marker: { size: 7, color: series()[0], opacity: 0.6, line: { width: 1, color: c().surface } },
               hovertemplate: "Predicted %{x:.4g}<br>Error %{y:.4g}<extra></extra>" }],
      layout: { shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: 0, y1: 0, line: { dash: "dash", color: c().neutral, width: 1.5 } }],
                xaxis: { title: { text: "Predicted value" } }, yaxis: { title: { text: "Error (predicted − actual)" } }, height: 440, showlegend: false },
    }),
    hist: () => ({
      data: [{ type: "histogram", x: err, nbinsx: 50, marker: { color: series()[0], line: { color: c().surface, width: 1 } }, hovertemplate: "Error %{x}<br>%{y} rows<extra></extra>" }],
      layout: { shapes: [{ type: "line", yref: "paper", y0: 0, y1: 1, x0: 0, x1: 0, line: { dash: "dash", color: c().neutral, width: 1.5 } }],
                xaxis: { title: { text: "Error (predicted − actual)" } }, yaxis: { title: { text: "rows" } }, height: 440, bargap: 0.02 },
    }),
  };
}

function openRegression(key) {
  const R = S.results;
  const row = R.rows.find((r) => r.key === key);
  openModal(`Predictions: ${row.model}`, (body) => {
    body.insertAdjacentHTML("beforeend", `<p class="chart-caption">RMSE ${sig(row.metrics.RMSE)} · MAE ${sig(row.metrics.MAE)} · R² ${fmt(row.metrics["R²"], 3)}. ${esc(R.points_note)}</p>`);
    const specs = regSpecs(key);
    const grid = h("div", { class: "chart-grid" });
    body.appendChild(grid);
    draw(chartCard(grid, { title: "Actual vs predicted", caption: "Points on the dashed line are perfect predictions.", name: `actual_vs_predicted_${key}`, height: 440, ic: "scatter" }), specs.avp, { name: `actual_vs_predicted_${key}` });
    draw(chartCard(grid, { title: "Residuals", caption: "Errors should be spread evenly around 0, with no pattern.", name: `residuals_${key}`, height: 440, ic: "scatter" }), specs.resid, { name: `residuals_${key}` });
    draw(chartCard(body, { title: "Error distribution", caption: "Most errors should be close to 0.", name: `error_distribution_${key}`, height: 440, ic: "chart" }), specs.hist, { name: `error_distribution_${key}` });
    hydrateIcons(body);
  });
}

function viewPredictions(v) {
  const R = S.results;
  v.insertAdjacentHTML("beforeend", `<p class="hint" style="margin-bottom:1rem">Actual vs predicted values for every model (the dashed line is perfect). <strong>Click a model</strong> to see its actual vs predicted, residual and error distribution graphs. ${esc(R.points_note)}</p>`);
  const grid = h("div", { class: "mini-grid" });
  v.appendChild(grid);
  R.rows.forEach((r, i) => {
    const card = h("button", { class: `mini-card ${r.key === R.best_key ? "best" : ""}`, type: "button", style: `animation-delay:${Math.min(i, 12) * 35}ms` });
    card.innerHTML = `<div class="mini-title"><span>${r.key === R.best_key ? icon("trophy") + " " : ""}${esc(r.model)}</span><span>RMSE ${sig(r.metrics.RMSE)}</span></div>`;
    const el = h("div", { class: "mini-chart" });
    card.appendChild(el);
    card.insertAdjacentHTML("beforeend", `<div class="mini-foot">${icon("maximize")} Click for all graphs</div>`);
    card.addEventListener("click", () => openRegression(r.key));
    grid.appendChild(card);
    draw(el, regSpecs(r.key, 600).avp, { static: true });
  });
}

// ---- insights -------------------------------------------------------------------
function viewInsights(v) {
  const R = S.results;
  v.insertAdjacentHTML("beforeend", `<p class="hint" style="margin-bottom:1rem">Insights for the best model, <strong>${esc(R.best_name)}</strong>.</p>`);
  const grid = h("div", { class: "chart-grid" });
  v.appendChild(grid);
  const imp = R.importance;
  if (imp.error || !imp.names) {
    grid.insertAdjacentHTML("beforeend", `<div class="card"><div class="empty-note">Feature importance is not available for this model. ${esc(imp.error || "")}</div></div>`);
  } else {
    const names = [...imp.names].reverse();
    const vals = [...imp.values].reverse();
    const el = chartCard(grid, { title: "Feature importance (top 20)", caption: `Measured by ${esc(imp.kind)}.`, name: "feature_importance", height: Math.max(400, names.length * 24 + 100), ic: "bulb" });
    draw(el, () => ({
      data: [{ type: "bar", orientation: "h", x: vals, y: names.map((n) => truncate(n, 34)), marker: { color: series()[0] }, hovertemplate: "%{y}: %{x:.4f}<extra></extra>" }],
      layout: { height: Math.max(400, names.length * 24 + 100), xaxis: { title: { text: "importance" } } },
    }), { name: "feature_importance" });
  }
  const lc = R.learning_curve;
  if (lc.error || !lc.sizes) {
    grid.insertAdjacentHTML("beforeend", `<div class="card"><div class="empty-note">The learning curve could not be built. ${esc(lc.error || "")}</div></div>`);
  } else {
    const el = chartCard(grid, { title: "Learning curve", caption: `Built with cross-validation on up to ${fmtInt(lc.rows)} training rows. If the validation line still rises at the right, more data would probably help. A big gap between the lines means over-fitting.`, name: "learning_curve", height: 440, ic: "curve" });
    draw(el, () => {
      const pal = series();
      return {
        data: [["train", "Training score", pal[0]], ["valid", "Validation score", pal[1]]].map(([k, label, color]) => ({
          type: "scatter", mode: "lines+markers", name: label, x: lc.sizes, y: lc[`${k}_mean`], line: { width: 2.5, color }, marker: { size: 9, color },
          error_y: { type: "data", array: lc[`${k}_std`], visible: true, color, thickness: 1.5 },
          hovertemplate: `${label}<br>%{x} rows: %{y:.4f}<extra></extra>` })),
        layout: { height: 440, xaxis: { title: { text: "training rows" } }, yaxis: { title: { text: R.metric } }, legend: { orientation: "h", y: 1.12 } },
      };
    }, { name: "learning_curve" });
  }
}

// --------------------------------------------------------------------------- //
// Modal
// --------------------------------------------------------------------------- //
let lastFocus = null;
function openModal(title, fill) {
  const m = $("#modal");
  const body = $("#modal-body");
  purgeIn(body);
  body.innerHTML = "";
  $("#modal-title").textContent = title;
  lastFocus = document.activeElement;
  m.hidden = false;
  document.body.style.overflow = "hidden";
  fill(body);
  hydrateIcons(body);
  m.querySelector(".modal-head .icon-btn").focus();
  requestAnimationFrame(() => resizeIn(body));
}
function closeModal() {
  const m = $("#modal");
  if (m.hidden) return;
  purgeIn($("#modal-body"));
  m.hidden = true;
  document.body.style.overflow = "";
  if (lastFocus) lastFocus.focus();
}

// --------------------------------------------------------------------------- //
// Boot
// --------------------------------------------------------------------------- //
function setupGlobalEvents() {
  $("#theme-toggle").addEventListener("click", () => {
    const dark = document.documentElement.getAttribute("data-theme") !== "dark";
    document.documentElement.setAttribute("data-theme", dark ? "dark" : "light");
    localStorage.setItem("theme", dark ? "dark" : "light");
    redrawAll();
  });
  $$(".stepper .step").forEach((b) => b.addEventListener("click", () => goto(b.dataset.step)));
  document.addEventListener("click", (e) => {
    const g = e.target.closest("[data-goto]");
    if (g) goto(g.dataset.goto);
    if (e.target.closest("[data-close]")) closeModal();
    const dl = e.target.closest("[data-download]");
    if (dl) downloadPng(document.getElementById(dl.dataset.download), `${S.edaTab}_${slug($("#eda-column").value || S.setup.target || "chart")}`);
  });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeModal(); });
  $("#eda-tabs").addEventListener("click", (e) => {
    const t = e.target.closest(".tab");
    if (!t) return;
    S.edaTab = t.dataset.eda;
    renderEda();
  });
  $("#eda-column").addEventListener("change", (e) => { $("#eda-column").dataset[S.edaTab] = e.target.value; renderEda(); });
  $("#result-tabs").addEventListener("click", (e) => { const t = e.target.closest(".tab"); if (t) showView(t.dataset.view); });
  $("#results-table").addEventListener("click", (e) => {
    const th = e.target.closest("th[data-sort]");
    if (!th) return;
    const col = th.dataset.sort;
    if (sortState.col === col) sortState.asc = !sortState.asc;
    else sortState = { col, asc: col === "model" || col === "rank" || col === "time" || LOWER.has(col) };
    renderTable();
  });
}

async function boot() {
  hydrateIcons();
  setupUpload();
  setupSetupEvents();
  setupGlobalEvents();
  goto("upload");
  try {
    S.models = await api("/api/models");
  } catch (e) {
    showAlert($("#upload-error"), `The server is not responding: ${esc(e.message)}`);
  }
}

boot();
