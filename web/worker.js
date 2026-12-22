// Module worker: thin message wrapper around worker_core.js.
import { initPyodide, runJob } from "./worker_core.js";

const fetchBytes = async (p) => {
  const r = await fetch(new URL(p, self.location.href));
  if (!r.ok) throw new Error(`fetch ${p}: ${r.status}`);
  return new Uint8Array(await r.arrayBuffer());
};

// Error reply: message = last non-empty line (a Python traceback ends with the exception), detail = full text.
const errorReply = (e, phase) => {
  const text = String(e && e.message ? e.message : e);
  const lines = text.split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
  // fatal: the Pyodide runtime is dead (non-Python error, emscripten abort, OOM); the page must restart the worker.
  const isPyError = !!e && (e.userError === true || (e.constructor && e.constructor.name === "PythonError"));
  const fatal = !isPyError || /fatal error|no longer be used|OOM|Aborted\(/i.test(text);
  return { type: "error", phase, message: lines.length ? lines[lines.length - 1] : text, detail: text, fatal };
};

let ready;
const start = async () => {
  const version = (await (await fetch(new URL("pyodide_version.txt", self.location.href))).text()).trim();
  const base = `https://cdn.jsdelivr.net/pyodide/v${version}/full/`;
  const { loadPyodide } = await import(`${base}pyodide.mjs`);
  return initPyodide(loadPyodide, {
    indexURL: base,
    fetchBytes,
    onStatus: (s) => self.postMessage({ type: "progress", frac: 0, stage: s }),
  });
};
ready = start().then((p) => { self.postMessage({ type: "ready" }); return p; });
ready.catch((e) => self.postMessage(errorReply(e, "load")));

self.onmessage = async (ev) => {
  if (ev.data.type !== "run") return;
  try {
    const pyodide = await ready;
    const r = await runJob(pyodide, ev.data.job, ev.data.files,
      (frac, stage) => self.postMessage({ type: "progress", frac, stage }));
    const transfer = [r.zip, r.summaryPng, ...r.previews.map((p) => p.buffer)];
    self.postMessage({ type: "done", result: r.result, zip: r.zip, previews: r.previews, summaryPng: r.summaryPng }, transfer);
  } catch (e) {
    self.postMessage(errorReply(e, "run"));
  }
};
