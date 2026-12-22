// sprayod web UI: form, file reading and Web Worker control. Plain JS, no build step.
// The computation and the final domain check are in Python (worker.js -> sprayod.web.run_job).

const CINE_MESSAGE = "The web version does not support .cine files. Use the desktop version.";
const MEMORY_MESSAGE = "Not enough memory or a calculation error: run the file in smaller frame ranges";
const NETWORK_MESSAGE = "Could not load Pyodide (network)";
// theta_c: display bounds (rounded inward) for the text, exact bounds for the Run gate.
// Exact = sprayod Domain.limits()["collection_angle_deg"] = angle_from_ref_fstop(8), (1).
const THETA_RANGE = [0.394, 3.141];
const THETA_EXACT = [0.39302890813405883, 3.141129835636104];
const thetaInDomain = (t) => t >= THETA_EXACT[0] && t <= THETA_EXACT[1];
const DECIMAL_RE = /^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/;
const HALF_ANGLE_RANGE = [0, 30];
const BIG_FILE_BYTES = 1024 ** 3; // 1 GB
const LOAD_TIMEOUT_MS = 30000; // no loading message for this long -> give up
const ZIP_NAME = "sprayod_result.zip";
const EXAMPLE = {
  url: "./examples/g2_plvf/iso_octane_G2_PLVF_4frames.npz",
  job: { input_type: "plvf", input: "iso_octane_G2_PLVF_4frames.npz", key: "plvf", plvf_unit: "mm",
    half_angle: 10, diameter: 7, focal: 135, fnumber: 2.8, distance: 1230 },
};

const $ = (id) => document.getElementById(id);
const show = (el, on = true) => el.classList.toggle("hidden", !on);
const radio = (name) => document.querySelector(`input[name="${name}"]:checked`).value;
const setRadio = (name, value) => {
  const r = document.querySelector(`input[name="${name}"][value="${value}"]`);
  r.checked = true;
};

// ---------- state ----------
const files = { input: null, i0: null, dark: null };
let worker = null;
let ready = false;
let busy = false;
let loadTimer = null;
let urls = []; // Blob URLs of the current result
let previews = [];
let runStart = 0;

// ---------- worker ----------
function setEngine(text, cls = "") {
  const el = $("engine");
  el.textContent = text;
  el.className = `engine ${cls}`;
}

function armLoadTimer() {
  clearTimeout(loadTimer);
  loadTimer = setTimeout(() => loadFailed("No response for 30 s", ""), LOAD_TIMEOUT_MS);
}

function startWorker() {
  if (worker) worker.terminate();
  ready = false;
  show($("engine-retry-row"), false);
  setEngine("Loading the calculation engine (Pyodide)… The first run downloads tens of MB.", "loading");
  const w = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
  worker = w;
  // a terminated worker can still have queued events: only the current worker counts
  w.onmessage = (ev) => { if (w === worker) onWorkerMessage(ev); };
  w.onerror = (ev) => { if (ev && ev.preventDefault) ev.preventDefault(); if (w === worker) onWorkerCrash(ev); };
  w.onmessageerror = (ev) => { if (w === worker) onWorkerCrash(ev); };
  armLoadTimer();
}

function loadFailed(message, detail) {
  clearTimeout(loadTimer);
  if (worker) worker.terminate();
  worker = null;
  ready = false;
  setEngine(NETWORK_MESSAGE, "bad");
  show($("engine-retry-row"), true);
  if (busy) {
    setBusy(false);
    showError(`${NETWORK_MESSAGE}${message ? `: ${message}` : ""}`, detail);
  }
}

function onWorkerCrash(ev) {
  if (ev && ev.preventDefault) ev.preventDefault();
  const detail = ev && ev.message ? ev.message : "";
  if (!ready) { // the worker could not start: do not restart in a loop
    loadFailed(detail, detail);
    return;
  }
  const wasBusy = busy;
  startWorker(); // fresh worker (and fresh WASM memory)
  if (wasBusy) {
    setBusy(false);
    showError(MEMORY_MESSAGE, detail || "The worker stopped unexpectedly.");
  } else {
    setEngine("The calculation engine stopped. Loading it again…", "loading");
  }
}

const looksLikeMemory = (t) => /MemoryError|out of memory|RangeError|allocation|Cannot enlarge memory|memory access out of bounds|Aborted\(|\bOOM\b|fatal error|no longer be used/i.test(t);

function onWorkerMessage(ev) {
  const d = ev.data || {};
  if (d.type === "ready") {
    ready = true;
    clearTimeout(loadTimer);
    setEngine("Calculation engine ready", "ok");
  } else if (d.type === "progress") {
    if (!ready) {
      armLoadTimer(); // each loading stage gets its own 30 s
      setEngine(`Loading the calculation engine: ${d.stage}`, "loading");
    }
    if (busy) {
      $("progress").value = Math.min(1, Math.max(0, Number(d.frac) || 0));
      const frac = Number(d.frac) || 0;
      // pipeline reports ("correct", 0.4) just before the first frame; the engine computes Nunes R there (several s)
      $("stage").textContent = d.stage === "correct" && frac < 0.401
        ? "Calculating R… (first frame, this can take some seconds)"
        : `${d.stage} (${Math.round(100 * frac)} %)`;
    }
  } else if (d.type === "done") {
    setBusy(false);
    showResults(d);
  } else if (d.type === "error") {
    if (!ready || d.phase === "load") {
      loadFailed(d.message, d.detail);
      return;
    }
    setBusy(false);
    const text = `${d.message || ""}\n${d.detail || ""}`;
    if (d.fatal || looksLikeMemory(text)) {
      showError(MEMORY_MESSAGE, d.detail || d.message);
      if (worker) worker.terminate();
      startWorker();
    } else {
      showError(d.message || "Calculation error", d.detail);
    }
  }
}

// ---------- files ----------
const fmtSize = (n) => (n >= 1024 ** 3 ? `${(n / 1024 ** 3).toFixed(2)} GB`
  : n >= 1024 ** 2 ? `${(n / 1024 ** 2).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1024))} KB`);

const cineSlots = new Set(); // slots whose last pick was a .cine file
let exampleKey = null; // dataset key the example filled in, until the user changes it or picks a file

function setFile(slot, file, { user = false } = {}) {
  const cine = $("cine-msg");
  if (file && /\.cine$/i.test(file.name)) {
    cineSlots.add(slot);
    file = null;
    const el = $(`file-${slot}`);
    if (el) el.value = "";
  } else {
    cineSlots.delete(slot); // another file, or the slot cleared / left empty
  }
  cine.textContent = CINE_MESSAGE;
  show(cine, cineSlots.size > 0);
  if (user && slot === "input" && file && exampleKey !== null) {
    if ($("key").value === exampleKey) $("key").value = ""; // the example key does not belong to this file
    exampleKey = null;
  }
  files[slot] = file;
  $(`name-${slot}`).textContent = file ? `${file.name} (${fmtSize(file.size)})` : "No file selected";
  const big = Object.values(files).filter((f) => f && f.size > BIG_FILE_BYTES);
  const box = $("big-file");
  if (big.length) {
    box.textContent = `${big.map((f) => `${f.name} ${fmtSize(f.size)}`).join(", ")}: larger than 1 GB. `
      + "The browser can run out of memory. Enter a range in the 'Frames' field (for example 0:200) and run the file in parts.";
  }
  show(box, big.length > 0);
  refresh();
}

function safeName(name) {
  let n = String(name).replace(/[\\/]/g, "_").replace(/\.{2,}/g, ".");
  if (!n || n === ".") n = "file";
  return n;
}

// ---------- form -> job ----------
function parseNum(id, label, problems, { required = false, min = null, minOpen = false, max = null } = {}) {
  const s = $(id).value.trim();
  if (!s) {
    if (required) problems.push(`${label}: required`);
    return null;
  }
  if (s.includes(",")) {
    problems.push(`${label}: use a decimal point (.), not a comma ('${s}')`);
    return null;
  }
  const x = DECIMAL_RE.test(s) ? Number(s) : NaN; // Number() alone accepts 0x1A, 0b11, Infinity
  if (!Number.isFinite(x)) {
    problems.push(`${label}: '${s}' is not a number`);
    return null;
  }
  if (min !== null && (minOpen ? x <= min : x < min)) {
    problems.push(`${label}: must be ${minOpen ? `more than ${min}` : `${min} or more`}`);
    return null;
  }
  if (max !== null && x > max) {
    problems.push(`${label}: must be ${max} or less`);
    return null;
  }
  return x;
}

function lensTheta(problems) {
  const f = parseNum("focal", "Focal length f", problems, { required: true, min: 0, minOpen: true });
  const n = parseNum("fnumber", "F-number N", problems, { required: true, min: 0, minOpen: true });
  const byM = radio("z_mode") === "magnification";
  const z0 = byM
    ? parseNum("magnification", "Magnification m", problems, { required: true, min: 0, minOpen: true })
    : parseNum("distance", "Working distance z", problems, { required: true, min: 0, minOpen: true });
  if (f === null || n === null || z0 === null) return { theta: null };
  const z = byM ? (f * (1 + z0)) / z0 : z0;
  const theta = (Math.atan(f / (2 * n * z)) * 180) / Math.PI;
  return { theta, f, n, distance: byM ? null : z0, magnification: byM ? z0 : null };
}

function collect() {
  const problems = [];
  const type = $("input_type").value;
  const job = { input_type: type };
  const sendFiles = [];
  const used = new Set();
  const addFile = (slot, file) => {
    let name = safeName(file.name);
    if (used.has(name)) name = `${slot}_${name}`;
    used.add(name);
    sendFiles.push({ name, file });
    return name;
  };
  if (!files.input) problems.push("Input file: required");
  else job.input = addFile("input", files.input);
  const text = (id) => $(id).value.trim();
  const opt = (key, id) => { const v = text(id); if (v) job[key] = v; };
  opt("key", "key");
  opt("frames", "frames");

  if (type === "odmap") {
    if (!$("od_base").value) problems.push("OD log base: required (e or 10)");
    else job.od_base = $("od_base").value;
  } else if (type === "plvf") {
    if (!$("plvf_unit").value) problems.push("PLVF unit: required (mm or µm)");
    else job.plvf_unit = $("plvf_unit").value;
  } else if (type === "raw") {
    if (files.i0) job.i0 = addFile("i0", files.i0);
    if (files.dark) job.dark = addFile("dark", files.dark);
    opt("i0_key", "i0_key");
    opt("i0_frames", "i0_frames");
    opt("dark_key", "dark_key");
    opt("dark_frames", "dark_frames");
    opt("roi", "roi");
    if (!files.i0 && !job.i0_frames) problems.push("Reference image I0 or I0 frames: required");
    const sat = parseNum("saturation", "Saturation level", problems, { min: 0 });
    if (sat !== null) job.saturation = sat;
  }

  const ha = parseNum("half_angle", "Diffuser half-angle", problems, { required: true });
  if (ha !== null) {
    if (ha < HALF_ANGLE_RANGE[0] || ha > HALF_ANGLE_RANGE[1]) problems.push(`Diffuser half-angle ${ha}°: outside the domain 0–30°`);
    else job.half_angle = ha;
  }
  const d = parseNum("diameter", "Droplet diameter d", problems, { required: true, min: 0, minOpen: true });
  if (d !== null) job.diameter = d;
  if (radio("q_mode") === "value") {
    const q = parseNum("q_ext", "Q_ext", problems, { required: true, min: 0, minOpen: true });
    if (q !== null) job.q_ext = q;
  } else job.q_ext = "auto";
  const wl = parseNum("wavelength", "Wavelength", problems, { required: true, min: 0, minOpen: true });
  if (wl !== null) job.wavelength = wl;
  const np = parseNum("n_particle", "Particle refractive index", problems, { required: true, min: 0, minOpen: true });
  if (np !== null) job.n_particle = np;

  let theta = null;
  if (radio("cam_mode") === "angle") {
    theta = parseNum("collection_angle", "θc", problems, { required: true, min: 0, minOpen: true });
    if (theta !== null) job.collection_angle = theta;
  } else {
    const L = lensTheta(problems);
    theta = L.theta;
    if (theta !== null) {
      job.focal = L.f;
      job.fnumber = L.n;
      if (L.distance !== null) job.distance = L.distance;
      else job.magnification = L.magnification;
    }
  }
  if (theta !== null && !thetaInDomain(theta)) {
    problems.push(`θc ${theta.toFixed(9)}°: outside the domain ${THETA_RANGE[0]}–${THETA_RANGE[1]}°`);
  }
  job.format = $("format").value;
  return { job, sendFiles, problems, theta };
}

// ---------- live checks ----------
let lastTheta = null;

function refresh() {
  const type = $("input_type").value;
  for (const t of ["raw", "odmap", "plvf"]) for (const el of document.querySelectorAll(`.type-${t}`)) show(el, t === type);
  const angle = radio("cam_mode") === "angle";
  show(document.querySelector(".cam-lens"), !angle);
  show(document.querySelector(".cam-angle"), angle);
  const byM = radio("z_mode") === "magnification";
  show(document.querySelector(".z-distance"), !byM);
  show(document.querySelector(".z-magnification"), byM);
  show(document.querySelector(".q-value"), radio("q_mode") === "value");

  const { problems, theta } = collect();
  if (!angle) lastTheta = theta;
  const th = $("theta");
  const range = `range ${THETA_RANGE[0]}–${THETA_RANGE[1]}°`;
  if (theta === null) {
    th.textContent = `When you enter the values, the app calculates θc immediately. Valid ${range}`;
    th.className = "theta";
  } else if (thetaInDomain(theta)) {
    th.textContent = `θc = ${theta.toFixed(9)}° (in ${range})`;
    th.className = "theta ok";
  } else {
    th.textContent = `θc = ${theta.toFixed(9)}° (outside ${range}: cannot run)`;
    th.className = "theta bad";
  }
  const ul = $("problems");
  ul.replaceChildren(...problems.map((p) => { const li = document.createElement("li"); li.textContent = p; return li; }));
  show(ul, problems.length > 0);
  $("run").disabled = busy || problems.length > 0;
  $("example").disabled = busy;
}

function setBusy(on) {
  busy = on;
  show($("progress-box"), on);
  if (on) {
    $("progress").value = 0;
    $("stage").textContent = ready ? "Starting" : "Waiting for the calculation engine";
  }
  refresh();
}

// ---------- errors and results ----------
function showError(message, detail) {
  $("error-msg").textContent = message;
  const hasDetail = Boolean(detail) && detail.trim() !== String(message).trim();
  $("error-detail").textContent = hasDetail ? detail : "";
  show($("error-detail-box"), hasDetail);
  show($("error-box"), true);
}

function clearResults() {
  for (const u of urls) URL.revokeObjectURL(u);
  urls = [];
  previews = [];
  show($("results"), false);
  show($("error-box"), false);
  $("download").removeAttribute("href");
  $("preview").removeAttribute("src");
  $("summary").removeAttribute("src");
}

function blobUrl(buffer, type) {
  const u = URL.createObjectURL(new Blob([buffer], { type }));
  urls.push(u);
  return u;
}

function showPreview(i) {
  const p = previews[i];
  if (!p) return;
  $("preview").src = p.url;
  $("preview-name").textContent = `(${p.name})`;
  $("slider-label").textContent = `${i + 1} / ${previews.length}`;
}

function showResults(d) {
  const r = d.result || {};
  const meta = r.metadata || {};
  const theta = meta.camera && meta.camera.collection_half_angle_deg;
  $("r-theta").textContent = Number.isFinite(theta) ? `${theta.toFixed(6)}°` : "–";
  const pct = (v) => (Number.isFinite(v) ? `${(100 * v).toFixed(2)} %` : "–");
  $("r-flag").textContent = pct(r.flag_fraction_invalid);
  $("r-flag8").textContent = pct(r.flag_fraction_above_trusted);
  previews = (d.previews || []).map((p) => ({ name: p.name, url: blobUrl(p.buffer, "image/png") }));
  $("r-frames").textContent = `${previews.length} previews · ${((performance.now() - runStart) / 1000).toFixed(1)} s`;
  const warnings = r.warnings || [];
  $("r-warnings").replaceChildren(...warnings.map((w) => { const li = document.createElement("li"); li.textContent = w; return li; }));
  show($("r-warn-box"), warnings.length > 0);
  const dl = $("download");
  dl.href = blobUrl(d.zip, "application/zip");
  dl.download = ZIP_NAME;
  $("summary").src = blobUrl(d.summaryPng, "image/png");
  const slider = $("slider");
  slider.max = String(Math.max(0, previews.length - 1));
  slider.value = "0";
  show($("preview-fig"), previews.length > 0);
  show(slider.closest(".slider-row"), previews.length > 1);
  showPreview(0);
  show($("results"), true);
  $("results").scrollIntoView({ behavior: "smooth", block: "start" });
}

// ---------- run ----------
async function run() {
  if (busy) return;
  const { job, sendFiles, problems } = collect();
  if (problems.length) { refresh(); return; }
  clearResults();
  setBusy(true);
  runStart = performance.now();
  let payload;
  try {
    payload = await Promise.all(sendFiles.map(async ({ name, file }) => ({ name, buffer: await file.arrayBuffer() })));
  } catch (e) {
    setBusy(false);
    showError(MEMORY_MESSAGE, `Could not read the file: ${e && e.message ? e.message : e}`);
    return;
  }
  if (!worker) startWorker();
  try {
    worker.postMessage({ type: "run", job, files: payload }, payload.map((f) => f.buffer));
  } catch (e) {
    setBusy(false);
    showError(MEMORY_MESSAGE, String(e && e.message ? e.message : e));
  }
}

async function runExample() {
  if (busy) return;
  const j = EXAMPLE.job;
  $("input_type").value = j.input_type;
  $("key").value = j.key;
  exampleKey = j.key;
  $("frames").value = "";
  $("plvf_unit").value = j.plvf_unit;
  $("half_angle").value = String(j.half_angle);
  $("diameter").value = String(j.diameter);
  setRadio("q_mode", "auto");
  $("wavelength").value = "525";
  $("n_particle").value = "1.395";
  setRadio("cam_mode", "lens");
  setRadio("z_mode", "distance");
  $("focal").value = String(j.focal);
  $("fnumber").value = String(j.fnumber);
  $("distance").value = String(j.distance);
  $("magnification").value = "";
  $("format").value = "npz";
  $("file-input").value = "";
  clearResults();
  setBusy(true); // no second click while the example file downloads
  $("stage").textContent = "Downloading the example file";
  let file;
  try {
    const resp = await fetch(EXAMPLE.url);
    if (!resp.ok) throw new Error(`${EXAMPLE.url}: HTTP ${resp.status}`);
    file = new File([await resp.blob()], j.input, { type: "application/octet-stream" });
  } catch (e) {
    setBusy(false);
    showError("Could not download the example file", String(e && e.message ? e.message : e));
    return;
  }
  setBusy(false);
  setFile("input", file);
  await run();
}

// ---------- wiring ----------
function wire() {
  const form = $("form");
  form.addEventListener("submit", (e) => { e.preventDefault(); run(); });
  form.addEventListener("input", refresh);
  form.addEventListener("change", (e) => {
    const t = e.target;
    if (t.name === "cam_mode" && t.value === "angle" && !$("collection_angle").value.trim() && lastTheta !== null) {
      $("collection_angle").value = lastTheta.toFixed(9); // >= 9 decimals: 6 would move tau by ~1e-6
    }
    refresh();
  });
  for (const slot of ["input", "i0", "dark"]) {
    $(`file-${slot}`).addEventListener("change", (e) => setFile(slot, e.target.files[0] || null, { user: true }));
    const zone = $(`drop-${slot}`);
    zone.addEventListener("dragover", (e) => { e.preventDefault(); zone.classList.add("over"); });
    zone.addEventListener("dragleave", () => zone.classList.remove("over"));
    zone.addEventListener("drop", (e) => {
      e.preventDefault();
      zone.classList.remove("over");
      const f = e.dataTransfer && e.dataTransfer.files[0];
      if (f) setFile(slot, f, { user: true });
    });
  }
  for (const b of document.querySelectorAll("[data-clear]")) {
    b.addEventListener("click", () => {
      const slot = b.dataset.clear;
      $(`file-${slot}`).value = "";
      setFile(slot, null, { user: true });
    });
  }
  // a file dropped outside a drop zone must not navigate away from the page
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => e.preventDefault());
  $("key").addEventListener("input", () => { exampleKey = null; }); // the user owns the key now
  $("example").addEventListener("click", runExample);
  $("engine-retry").addEventListener("click", startWorker);
  $("slider").addEventListener("input", (e) => showPreview(Number(e.target.value)));
}

wire();
refresh();
startWorker();
