import { scaleInput, predictProba, treeShap, limeExplain, limeRule, sigmoid } from "./engine.js";

// Friendly names for the 8 GA-selected features
const META = {
  "radius_worst":        ["Radius (worst)",         "Largest mean distance from centre to perimeter among the 3 biggest nuclei"],
  "concave points_mean": ["Concave points (mean)",  "Number of concave portions of the nucleus contour"],
  "area_se":             ["Area (SE)",              "Standard error of nucleus area"],
  "concavity_worst":     ["Concavity (worst)",      "Severity of concave portions of the contour (worst)"],
  "compactness_mean":    ["Compactness (mean)",     "perimeter² / area − 1.0"],
  "texture_worst":       ["Texture (worst)",        "Standard deviation of gray-scale values (worst)"],
  "concave points_se":   ["Concave points (SE)",    "Standard error of the number of concave points"],
  "smoothness_worst":    ["Smoothness (worst)",     "Local variation in radius lengths (worst)"],
};
const label = (f) => (META[f] ? META[f][0] : f);
const norm = (s) => String(s).trim().toLowerCase().replace(/^"|"$/g, "").replace(/[\s_]+/g, "_");
const fmt = (v) => (v === 0 ? "0" : Math.abs(v) >= 100 ? v.toFixed(1) : Math.abs(v) >= 10 ? v.toFixed(2) : Math.abs(v) >= 1 ? v.toFixed(3) : v.toFixed(4));
const sgn = (v, d = 3) => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(d);
const $ = (s) => document.querySelector(s);

let model;
let last = null;

// ---------------- boot ----------------
init().catch((e) => {
  document.querySelector("main").innerHTML =
    `<div class="notice error" style="margin-top:24px">Could not load <code>model_web.json</code>: ${e.message}. ` +
    `If you opened the file directly, run a local server instead (see README).</div>`;
});

async function init() {
  const res = await fetch("model_web.json");
  if (!res.ok) throw new Error(res.status + " " + res.statusText);
  model = await res.json();
  $("#model-name").textContent = model.model_name || "XGBoost";
  buildFields();
  buildExamples();
  buildMetrics();
  bindEvents();
  route();
}

function buildFields() {
  $("#fields").innerHTML = model.features
    .map((f, i) => {
      const r = model.ranges[f];
      const [name, desc] = META[f] || [f, ""];
      return `
      <div class="field">
        <div class="field-top">
          <label for="f${i}">${name}</label>
          <span class="key">${f}</span>
        </div>
        <p class="desc">${desc}</p>
        <input id="f${i}" name="${f}" type="number" step="any" inputmode="decimal"
               placeholder="median ${fmt(r.median)}" required />
        <div class="range"><span>train range ${fmt(r.min)} – ${fmt(r.max)}</span><span class="out" id="w${i}"></span></div>
      </div>`;
    })
    .join("");
  model.features.forEach((_, i) => $(`#f${i}`).addEventListener("input", () => checkRange(i)));
}

function checkRange(i) {
  const f = model.features[i], r = model.ranges[f];
  const el = $(`#f${i}`), v = parseFloat(el.value);
  el.classList.remove("invalid");
  $(`#w${i}`).textContent = !Number.isNaN(v) && (v < r.min || v > r.max) ? "outside training range" : "";
}

function buildExamples() {
  $("#example-buttons").innerHTML = Object.keys(model.examples)
    .map((k) => `<button type="button" class="chip" data-ex="${k}">${k}</button>`)
    .join("");
  $("#example-buttons").addEventListener("click", (e) => {
    const k = e.target.dataset.ex;
    if (k) { fillForm(model.examples[k]); showMsg(`Loaded “${k}”.`); }
  });
}

function buildMetrics() {
  const m = model.metrics || {};
  const items = [["Test accuracy", m.accuracy], ["Precision", m.precision], ["Recall", m.recall], ["F1", m.f1], ["ROC-AUC", m.roc_auc]];
  $("#metrics").innerHTML = items
    .filter(([, v]) => v !== undefined)
    .map(([k, v]) => `<div class="metric"><b>${(v * 100).toFixed(1)}%</b>${k}</div>`)
    .join("");
}

function fillForm(values) {
  values.forEach((v, i) => { $(`#f${i}`).value = v; checkRange(i); });
}

function showMsg(text, error = false) {
  const el = $("#csv-msg");
  el.textContent = text;
  el.className = "notice" + (error ? " error" : "");
  el.hidden = false;
}

// ---------------- events ----------------
function bindEvents() {
  $("#feature-form").addEventListener("submit", (e) => { e.preventDefault(); runPrediction(); });
  $("#btn-clear").addEventListener("click", () => {
    model.features.forEach((_, i) => { $(`#f${i}`).value = ""; checkRange(i); });
    $("#csv-msg").hidden = true;
  });
  $("#btn-back").addEventListener("click", () => (location.hash = "#input"));
  $("#btn-print").addEventListener("click", () => window.print());
  $("#btn-template").addEventListener("click", downloadTemplate);
  $("#csv-file").addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (file) loadCsv(await file.text(), file.name);
    e.target.value = "";
  });
  window.addEventListener("hashchange", route);
}

function route() {
  const wantResult = location.hash === "#result" && last;
  $("#page-input").hidden = !!wantResult;
  $("#page-result").hidden = !wantResult;
  document.querySelectorAll(".step").forEach((s) => {
    s.classList.toggle("active", s.dataset.step === (wantResult ? "result" : "input"));
    if (s.dataset.step === "result") s.classList.toggle("disabled", !last);
  });
  window.scrollTo({ top: 0 });
}

// ---------------- CSV ----------------
function parseCsv(text) {
  return text
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean)
    .map((l) => l.split(/[,;\t]/).map((c) => c.trim().replace(/^"|"$/g, "")));
}

function loadCsv(text, name) {
  const rows = parseCsv(text);
  if (!rows.length) return showMsg("The CSV file is empty.", true);
  const hasHeader = rows[0].some((c) => c !== "" && Number.isNaN(Number(c)));
  let values, note = "";

  if (hasHeader) {
    const header = rows[0].map(norm);
    const data = rows[1];
    if (!data) return showMsg("The CSV has a header but no data row.", true);
    const missing = [];
    values = model.features.map((f) => {
      const j = header.indexOf(norm(f));
      if (j === -1) { missing.push(f); return NaN; }
      return parseFloat(data[j]);
    });
    if (missing.length) return showMsg(`Missing column(s): ${missing.join(", ")}`, true);
    const dj = header.indexOf("diagnosis");
    if (dj !== -1 && data[dj]) note = ` Diagnosis in file: ${data[dj]}.`;
    if (rows.length > 2) note += ` File has ${rows.length - 1} rows — only the first patient was loaded.`;
  } else {
    const nums = rows[0].map(Number);
    if (nums.length === model.features.length) values = nums;
    else return showMsg(`Without a header the row must have exactly ${model.features.length} numbers in this order: ${model.features.join(", ")}.`, true);
  }

  if (values.some((v) => Number.isNaN(v))) return showMsg("Some values are not numbers.", true);
  fillForm(values);
  showMsg(`Loaded patient from ${name}.${note}`);
}

function downloadTemplate() {
  const ex = model.examples[Object.keys(model.examples)[0]];
  const csv = model.features.join(",") + "\n" + ex.join(",") + "\n";
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  a.download = "patient_template.csv";
  a.click();
  URL.revokeObjectURL(a.href);
}

// ---------------- prediction ----------------
function runPrediction() {
  const raw = [];
  let bad = false;
  model.features.forEach((_, i) => {
    const el = $(`#f${i}`), v = parseFloat(el.value);
    el.classList.toggle("invalid", Number.isNaN(v));
    if (Number.isNaN(v)) bad = true;
    raw.push(v);
  });
  if (bad) return showMsg("Please fill in all 8 features.", true);

  const x = scaleInput(model, raw);
  const prob = predictProba(model, x);
  const shap = treeShap(model, x);
  const lime = limeExplain(model, x);
  const outOfRange = model.features.filter((f, i) => raw[i] < model.ranges[f].min || raw[i] > model.ranges[f].max);
  last = { raw, x, prob, shap, lime, outOfRange };

  renderVerdict(last);
  renderShap(last);
  renderLime(last);
  renderTable(last);
  location.hash = "#result";
  route();
}

function renderVerdict({ prob, outOfRange }) {
  const malignant = prob >= 0.5;
  const color = malignant ? "var(--malig)" : "var(--benign)";
  const conf = malignant ? prob : 1 - prob;
  $("#verdict").className = "verdict " + (malignant ? "m" : "b");
  $("#verdict").innerHTML = `
    <div>
      <div class="label">Model prediction</div>
      <div class="class">${malignant ? "Malignant" : "Benign"}</div>
      <div class="conf">${(conf * 100).toFixed(1)}% model confidence</div>
    </div>
    <div>
      <div class="prob-num">P(malignant) = <b>${prob.toFixed(4)}</b> · threshold 0.5</div>
      <div class="probbar">
        <div class="thr"></div>
        <div class="pin" style="left:${(prob * 100).toFixed(2)}%;background:${color}"></div>
      </div>
      <div class="prob-scale"><span>0 · Benign</span><span>0.5</span><span>Malignant · 1</span></div>
      ${outOfRange.length ? `<p class="muted small" style="margin-top:10px"><span class="pill x">Note</span> ${outOfRange.map(label).join(", ")} ${outOfRange.length > 1 ? "are" : "is"} outside the training range, so this prediction is less reliable.</p>` : ""}
    </div>`;
}

function barChart(rows, max, digits) {
  const CAP = 40; // % of track half-width used by the largest bar (room for value text)
  return rows
    .map(({ name, sub, v }) => {
      const w = max ? (Math.abs(v) / max) * CAP : 0;
      const pos = v >= 0;
      const bar = pos
        ? `<div class="bar pos" style="left:50%;width:${w}%"></div><span class="bar-val" style="left:calc(${50 + w}% + 5px)">${sgn(v, digits)}</span>`
        : `<div class="bar neg" style="left:${50 - w}%;width:${w}%"></div><span class="bar-val" style="right:calc(${50 + w}% + 5px)">${sgn(v, digits)}</span>`;
      return `<div class="bar-row"><div class="bar-label" title="${name}">${name}${sub ? ` <small>${sub}</small>` : ""}</div><div class="bar-track">${bar}</div></div>`;
    })
    .join("") +
    `<div class="bar-row"><div></div><div class="legend"><span class="l">← Benign</span><span class="r">Malignant →</span></div></div>`;
}

function renderShap({ raw, shap, prob }) {
  const rows = model.features
    .map((f, i) => ({ name: label(f), sub: "= " + fmt(raw[i]), v: shap.values[i] }))
    .sort((a, b) => Math.abs(b.v) - Math.abs(a.v));
  const max = Math.max(...rows.map((r) => Math.abs(r.v)));
  $("#shap-chart").innerHTML = barChart(rows, max, 3);
  const out = shap.base + shap.values.reduce((a, b) => a + b, 0);
  $("#shap-foot").innerHTML = `
    <span>Base value E[f(x)] <b>${shap.base.toFixed(3)}</b> (p ${sigmoid(shap.base).toFixed(3)})</span>
    <span>Sum of SHAP <b>${sgn(out - shap.base)}</b></span>
    <span>Output f(x) <b>${out.toFixed(3)}</b> (p ${prob.toFixed(3)})</span>`;
}

function renderLime({ lime }) {
  const rows = lime.items.map((it) => {
    const rule = limeRule(model, it.index, it.bin).replace(model.features[it.index], label(model.features[it.index]));
    return { name: rule, v: it.weight };
  });
  const max = Math.max(...rows.map((r) => Math.abs(r.v)));
  $("#lime-chart").innerHTML = barChart(rows, max, 3);
  $("#lime-foot").innerHTML = `
    <span>Intercept <b>${lime.intercept.toFixed(3)}</b></span>
    <span>Local prediction <b>${lime.localPred.toFixed(3)}</b></span>
    <span>Model P(malignant) <b>${lime.modelProb.toFixed(3)}</b></span>
    <span>Local R² <b>${lime.r2.toFixed(3)}</b></span>`;
}

function renderTable({ raw, shap, lime }) {
  const limeW = {};
  lime.items.forEach((it) => (limeW[it.index] = it.weight));
  const order = model.features.map((_, i) => i).sort((a, b) => Math.abs(shap.values[b]) - Math.abs(shap.values[a]));
  $("#summary-table tbody").innerHTML = order
    .map((i) => {
      const s = shap.values[i], l = limeW[i];
      const dir = Math.sign(s) === Math.sign(l)
        ? s > 0 ? `<span class="pill m">↑ Malignant</span>` : `<span class="pill b">↓ Benign</span>`
        : `<span class="pill x">Methods disagree</span>`;
      return `<tr><td>${label(model.features[i])}</td><td class="num">${fmt(raw[i])}</td><td class="num">${sgn(s)}</td><td class="num">${sgn(l)}</td><td>${dir}</td></tr>`;
    })
    .join("");
}
