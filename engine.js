// ============================================================
// engine.js — runs the exported XGBoost model in the browser
//   * predict      : same output as best_model.predict_proba
//   * treeShap     : same algorithm as shap.TreeExplainer
//   * limeExplain  : same algorithm as LimeTabularExplainer
//                    (quartile discretizer, 5000 samples, Ridge)
// ============================================================

const f32 = Math.fround;

// ---------- preprocessing ----------
export function scaleInput(model, raw) {
  return raw.map((v, i) => (v - model.scaler.mean[i]) / model.scaler.std[i]);
}

// ---------- prediction ----------
function leafIndex(t, x) {
  let i = 0;
  while (t.left[i] !== -1) {
    const v = x[t.feature[i]];
    if (v === null || Number.isNaN(v)) i = t.missing[i];
    else i = f32(v) < f32(t.threshold[i]) ? t.left[i] : t.right[i];
  }
  return i;
}

export function margin(model, x) {
  let s = model.base_margin;
  for (const t of model.trees) s += t.value[leafIndex(t, x)];
  return s;
}

export const sigmoid = (m) => 1 / (1 + Math.exp(-m));
export const predictProba = (model, x) => sigmoid(margin(model, x));

// ---------- TreeSHAP (Lundberg et al., path-dependent) ----------
function extendPath(m, pz, po, pi) {
  const l = m.length;
  m.push({ d: pi, z: pz, o: po, w: l === 0 ? 1 : 0 });
  for (let i = l - 1; i >= 0; i--) {
    m[i + 1].w += (po * m[i].w * (i + 1)) / (l + 1);
    m[i].w = (pz * m[i].w * (l - i)) / (l + 1);
  }
}

function unwindPath(m, i) {
  const l = m.length - 1;
  const out = m.map((e) => ({ ...e }));
  let n = out[l].w;
  const { o, z } = out[i];
  for (let j = l - 1; j >= 0; j--) {
    if (o !== 0) {
      const t = out[j].w;
      out[j].w = (n * (l + 1)) / ((j + 1) * o);
      n = t - (out[j].w * z * (l - j)) / (l + 1);
    } else {
      out[j].w = (out[j].w * (l + 1)) / (z * (l - j));
    }
  }
  for (let j = i; j < l; j++) {
    out[j].d = out[j + 1].d; out[j].z = out[j + 1].z; out[j].o = out[j + 1].o;
  }
  out.pop();
  return out;
}

function unwoundSum(m, i) {
  return unwindPath(m, i).reduce((s, e) => s + e.w, 0);
}

function shapTree(t, x, phi) {
  const recurse = (j, path, pz, po, pi) => {
    const m = path.map((e) => ({ ...e }));
    extendPath(m, pz, po, pi);
    if (t.left[j] === -1) {
      for (let i = 1; i < m.length; i++) {
        const w = unwoundSum(m, i);
        phi[m[i].d] += w * (m[i].o - m[i].z) * t.value[j];
      }
      return;
    }
    const f = t.feature[j];
    const hot = f32(x[f]) < f32(t.threshold[j]) ? t.left[j] : t.right[j];
    const cold = hot === t.left[j] ? t.right[j] : t.left[j];
    let iz = 1, io = 1, mm = m;
    const k = m.findIndex((e, idx) => idx > 0 && e.d === f);
    if (k !== -1) { iz = m[k].z; io = m[k].o; mm = unwindPath(m, k); }
    recurse(hot, mm, (iz * t.cover[hot]) / t.cover[j], io, f);
    recurse(cold, mm, (iz * t.cover[cold]) / t.cover[j], 0, f);
  };
  recurse(0, [], 1, 1, -1);
}

function expectedTree(t, j = 0) {
  if (t.left[j] === -1) return t.value[j];
  const l = t.left[j], r = t.right[j];
  return (t.cover[l] * expectedTree(t, l) + t.cover[r] * expectedTree(t, r)) / (t.cover[l] + t.cover[r]);
}

/** SHAP values in log-odds (same as shap.TreeExplainer(best_model)). */
export function treeShap(model, x) {
  const phi = new Array(model.features.length).fill(0);
  let base = model.base_margin;
  for (const t of model.trees) {
    shapTree(t, x, phi);
    base += expectedTree(t);
  }
  return { base, values: phi };
}

// ---------- LIME ----------
function mulberry32(seed) {
  return function () {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussian(rand) {
  let u = 0;
  while (u === 0) u = rand();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rand());
}

function truncNormal(rand, mean, std, lo, hi) {
  if (lo === hi) return lo;
  for (let k = 0; k < 200; k++) {
    const v = mean + std * gaussian(rand);
    if (v >= lo && v <= hi) return v;
  }
  return lo + rand() * (hi - lo);
}

function choice(rand, values, probs) {
  let r = rand(), acc = 0;
  for (let i = 0; i < values.length; i++) { acc += probs[i]; if (r < acc) return values[i]; }
  return values[values.length - 1];
}

// np.searchsorted(quartiles, x, side="left")
const binOf = (q, x) => q.filter((b) => b < x).length;

// Solve A x = b (small dense system, Gaussian elimination with pivoting)
function solve(A, b) {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = 0; r < n; r++) {
      if (r === c || M[c][c] === 0) continue;
      const f = M[r][c] / M[c][c];
      for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  return M.map((row, i) => (row[i] === 0 ? 0 : row[n] / row[i]));
}

// Weighted Ridge with intercept (same objective as sklearn Ridge(alpha=1))
function weightedRidge(X, y, w, alpha) {
  const n = X.length, p = X[0].length;
  const sw = w.reduce((a, b) => a + b, 0);
  const xm = new Array(p).fill(0);
  let ym = 0;
  for (let i = 0; i < n; i++) {
    ym += w[i] * y[i];
    for (let j = 0; j < p; j++) xm[j] += w[i] * X[i][j];
  }
  ym /= sw; for (let j = 0; j < p; j++) xm[j] /= sw;
  const A = Array.from({ length: p }, () => new Array(p).fill(0));
  const b = new Array(p).fill(0);
  for (let i = 0; i < n; i++) {
    const xc = X[i].map((v, j) => v - xm[j]);
    const yc = y[i] - ym;
    for (let j = 0; j < p; j++) {
      b[j] += w[i] * xc[j] * yc;
      for (let k = 0; k < p; k++) A[j][k] += w[i] * xc[j] * xc[k];
    }
  }
  for (let j = 0; j < p; j++) A[j][j] += alpha;
  const coef = solve(A, b);
  const intercept = ym - coef.reduce((s, c, j) => s + c * xm[j], 0);
  // weighted R^2
  let ssr = 0, sst = 0;
  for (let i = 0; i < n; i++) {
    const pred = intercept + coef.reduce((s, c, j) => s + c * X[i][j], 0);
    ssr += w[i] * (y[i] - pred) ** 2;
    sst += w[i] * (y[i] - ym) ** 2;
  }
  return { coef, intercept, r2: 1 - ssr / sst };
}

/**
 * LIME explanation for class "Malignant".
 * x = scaled input (same space the model was trained on).
 */
export function limeExplain(model, x, { seed = 42, numSamples } = {}) {
  const L = model.lime;
  const p = model.features.length;
  const N = numSamples || L.num_samples;
  const rand = mulberry32(seed);
  const first = x.map((v, j) => binOf(L.quartiles[j], v));

  const binary = [new Array(p).fill(1)];
  const probs = [predictProba(model, x)];
  for (let s = 1; s < N; s++) {
    const bin = new Array(p), inv = new Array(p);
    for (let j = 0; j < p; j++) {
      const v = choice(rand, L.values[j], L.freqs[j]);
      bin[j] = v === first[j] ? 1 : 0;
      inv[j] = truncNormal(rand, L.means[j][v], L.stds[j][v], L.mins[j][v], L.maxs[j][v]);
    }
    binary.push(bin);
    probs.push(predictProba(model, inv));
  }

  const kw = L.kernel_width;
  const weights = binary.map((row) => {
    const d2 = row.reduce((s, v) => s + (v - 1) ** 2, 0);
    return Math.sqrt(Math.exp(-d2 / (kw * kw)));
  });

  const { coef, intercept, r2 } = weightedRidge(binary, probs, weights, 1.0);
  const localPred = intercept + coef.reduce((s, c) => s + c, 0);

  const items = model.features.map((f, j) => ({
    index: j,
    feature: f,
    bin: first[j],
    weight: coef[j],
  }));
  items.sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight));
  return { items, intercept, r2, localPred, modelProb: probs[0] };
}

/** Human-readable LIME rule in ORIGINAL units, e.g. "radius_worst ≤ 13.01". */
export function limeRule(model, j, bin) {
  const q = model.lime.quartiles[j].map((v) => v * model.scaler.std[j] + model.scaler.mean[j]);
  const fmt = (v) => (Math.abs(v) >= 10 ? v.toFixed(2) : Math.abs(v) >= 1 ? v.toFixed(3) : v.toFixed(4));
  const n = model.features[j];
  if (bin === 0) return `${n} ≤ ${fmt(q[0])}`;
  if (bin === q.length) return `${n} > ${fmt(q[q.length - 1])}`;
  return `${fmt(q[bin - 1])} < ${n} ≤ ${fmt(q[bin])}`;
}
