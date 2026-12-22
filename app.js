const $ = id => document.getElementById(id);
let resultsCsv = "";

// Seeded random numbers, so every run gives the same result
function rng(seed) {
  return () => {
    seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function parseCSV(text) {
  const lines = text.replace(/^\uFEFF/, "").trim().split(/\r?\n/);
  const cells = l => l.split(",").map(c => c.trim().replace(/^"|"$/g, ""));
  const head = cells(lines[0]).map(h => h.replace(/^AAPL\./, "").toLowerCase());
  const need = ["date", "open", "high", "low", "close", "volume"];
  const missing = need.filter(n => !head.includes(n));
  if (missing.length) throw new Error("Missing CSV columns: " + missing.join(", "));
  const byDate = new Map();
  for (const line of lines.slice(1)) {
    const c = cells(line), r = {};
    need.forEach(n => r[n] = c[head.indexOf(n)]);
    if (!/^\d{4}-\d{2}-\d{2}/.test(r.date || "")) continue;
    if (need.slice(1).some(n => r[n] === "" || !isFinite(Number(r[n])))) continue;
    need.slice(1).forEach(n => r[n] = Number(r[n]));
    if (!byDate.has(r.date)) byDate.set(r.date, r);
  }
  const rows = [...byDate.values()].sort((a, b) => a.date.localeCompare(b.date));
  if (rows.length < 50) throw new Error("Need at least 50 valid rows with dates as YYYY-MM-DD.");
  return rows;
}

function features(rows) {
  const mean = (i, n) => rows.slice(i - n + 1, i + 1).reduce((s, r) => s + r.close, 0) / n;
  const out = [];
  for (let i = 9; i < rows.length; i++) {
    const r = rows[i], p = rows[i - 1], ma5 = mean(i, 5), ma10 = mean(i, 10);
    const x = [r.close / p.close - 1, r.close / ma5 - 1, ma5 / ma10 - 1,
               (r.high - r.low) / r.close, r.volume / p.volume - 1];
    if (!x.every(Number.isFinite)) continue;
    // The last day has no next day yet, so its label is null
    const y = i + 1 < rows.length ? Number(rows[i + 1].close > r.close) : null;
    out.push({ date: r.date, close: r.close, x, y });
  }
  return out;
}

function trainLR(X, y) {
  const n = X.length, d = X[0].length;
  const mu = [...Array(d)].map((_, j) => X.reduce((s, r) => s + r[j], 0) / n);
  const sd = mu.map((m, j) => Math.sqrt(X.reduce((s, r) => s + (r[j] - m) ** 2, 0) / n) || 1);
  const scale = r => [1, ...r.map((v, j) => (v - mu[j]) / sd[j])];
  const Z = X.map(scale), w = Array(d + 1).fill(0);
  const prob = z => 1 / (1 + Math.exp(-z.reduce((s, v, j) => s + v * w[j], 0)));
  for (let it = 0; it < 3000; it++) {
    const g = w.map((v, j) => (j ? v : 0));
    Z.forEach((z, i) => { const e = prob(z) - y[i]; z.forEach((v, j) => g[j] += e * v); });
    w.forEach((_, j) => w[j] -= 0.2 * g[j] / n);
  }
  return r => Number(prob(scale(r)) > 0.5);
}

function buildTree(X, y, idx, depth, rand) {
  const p = idx.reduce((s, i) => s + y[i], 0) / idx.length;
  if (depth === 4 || p === 0 || p === 1 || idx.length < 2) return { p };
  const order = [0, 1, 2, 3, 4].map(f => [rand(), f]).sort((a, b) => a[0] - b[0]).map(a => a[1]);
  let best = null;
  for (let k = 0; k < order.length && (k < 2 || !best); k++) {
    const f = order[k], s = [...idx].sort((a, b) => X[a][f] - X[b][f]);
    const total = p * s.length;
    let left = 0;
    for (let i = 1; i < s.length; i++) {
      left += y[s[i - 1]];
      if (X[s[i]][f] === X[s[i - 1]][f]) continue;
      const pl = left / i, pr = (total - left) / (s.length - i);
      const score = i * pl * (1 - pl) + (s.length - i) * pr * (1 - pr);
      if (!best || score < best.score) best = { score, f, t: (X[s[i]][f] + X[s[i - 1]][f]) / 2 };
    }
  }
  if (!best) return { p };
  const l = idx.filter(i => X[i][best.f] <= best.t), r = idx.filter(i => X[i][best.f] > best.t);
  return { f: best.f, t: best.t, l: buildTree(X, y, l, depth + 1, rand), r: buildTree(X, y, r, depth + 1, rand) };
}

function trainRF(X, y) {
  const rand = rng(42);
  const trees = [...Array(100)].map(() =>
    buildTree(X, y, X.map(() => Math.floor(rand() * X.length)), 0, rand));
  const walk = (t, x) => t.p !== undefined ? t.p : walk(x[t.f] <= t.t ? t.l : t.r, x);
  return x => Number(trees.reduce((s, t) => s + walk(t, x), 0) / trees.length > 0.5);
}

const word = v => v ? "UP" : "DOWN";
const signalOf = (a, b) => a === b ? word(a) : "UNCERTAIN";
const pct = (hit, n) => n ? (100 * hit / n).toFixed(2) + "%" : "Not available";

function run(text, source) {
  const rows = parseCSV(text), data = features(rows);
  const labelled = data.filter(d => d.y !== null), latest = data[data.length - 1];
  const split = Math.floor(labelled.length * 0.8);
  const train = labelled.slice(0, split), test = labelled.slice(split);
  const X = train.map(d => d.x), y = train.map(d => d.y);
  const lr = trainLR(X, y), rf = trainRF(X, y);
  const majority = Number(y.reduce((a, b) => a + b, 0) / y.length >= 0.5);
  const res = test.map(d => {
    const a = lr(d.x), b = rf(d.x);
    return { ...d, a, b, signal: signalOf(a, b) };
  });
  const count = f => res.filter(f).length;
  const agree = res.filter(r => r.a === r.b);
  const cm = [0, 1].map(t => [0, 1].map(p => count(r => r.y === t && r.b === p)));

  const a = lr(latest.x), b = rf(latest.x), s = signalOf(a, b);
  $("signal").textContent = s;
  $("signal").className = "big " + s;
  $("basis").textContent = `Based on data up to ${latest.date} (${source})`;
  $("lr").textContent = "Prediction: " + word(a);
  $("rf").textContent = "Prediction: " + word(b);
  $("agree").textContent = a === b ? "Both models agree" : "No agreement";

  $("metrics").innerHTML = [
    ["Valid data rows", rows.length],
    ["Training / testing rows", `${train.length} / ${test.length}`],
    ["Baseline (majority class)", pct(count(r => r.y === majority), res.length)],
    ["Logistic Regression", pct(count(r => r.y === r.a), res.length)],
    ["Random Forest (100 trees)", pct(count(r => r.y === r.b), res.length)],
    ["Agreement-only accuracy", pct(agree.filter(r => r.y === r.a).length, agree.length)],
    ["Days when both models agree", `${agree.length} of ${res.length}`],
    ["RF confusion matrix [actual DOWN; actual UP]", `[${cm[0]}]  [${cm[1]}]`]
  ].map(([k, v]) => `<tr><th>${k}</th><td>${v}</td></tr>`).join("");

  $("rows").innerHTML = res.slice(-20).reverse().map(r =>
    `<tr><td>${r.date.slice(0, 10)}</td><td>${r.close.toFixed(2)}</td><td class="${r.signal}">${r.signal}</td><td>${word(r.y)}</td></tr>`).join("");

  resultsCsv = "Date,Close,Logistic_Prediction,Random_Forest_Prediction,Signal,Actual\n" +
    res.map(r => [r.date.slice(0, 10), r.close, word(r.a), word(r.b), r.signal, word(r.y)].join(",")).join("\n");

  $("results").hidden = false;
  drawChart(rows);
  $("status").textContent = "Loaded: " + source;
}

function drawChart(rows) {
  const c = $("chart"), w = c.clientWidth, h = 280, ratio = window.devicePixelRatio || 1;
  c.width = w * ratio; c.height = h * ratio; c.style.height = h + "px";
  const g = c.getContext("2d");
  g.scale(ratio, ratio);
  const v = rows.map(r => r.close), lo = Math.min(...v), hi = Math.max(...v);
  const px = i => 50 + i * (w - 60) / (v.length - 1);
  const py = n => 10 + (hi - n) * (h - 40) / (hi - lo || 1);
  g.font = "11px sans-serif"; g.fillStyle = "#5d6673"; g.strokeStyle = "#e3e5e8";
  for (let k = 0; k <= 4; k++) {
    const n = lo + (hi - lo) * k / 4;
    g.beginPath(); g.moveTo(50, py(n)); g.lineTo(w - 10, py(n)); g.stroke();
    g.fillText(n.toFixed(1), 4, py(n) + 4);
  }
  g.fillText(rows[0].date.slice(0, 10), 50, h - 8);
  g.textAlign = "right"; g.fillText(rows[rows.length - 1].date.slice(0, 10), w - 10, h - 8);
  g.strokeStyle = "#1f5fbf"; g.lineWidth = 1.5; g.beginPath();
  v.forEach((n, i) => i ? g.lineTo(px(i), py(n)) : g.moveTo(px(i), py(n)));
  g.stroke();
}

function start(text, source) {
  $("status").textContent = "Training models...";
  $("results").hidden = true;
  setTimeout(() => {
    try { run(text, source); }
    catch (e) { $("status").textContent = "Error: " + e.message; }
  }, 50);
}

$("sample").onclick = () => start(SAMPLE_CSV, "SAMPLE data, not real market prices");
$("file").onchange = async e => {
  const f = e.target.files[0];
  if (f) start(await f.text(), f.name);
  e.target.value = "";
};
$("download").onclick = () => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([resultsCsv], { type: "text/csv" }));
  a.download = "prediction_results.csv";
  a.click();
};
