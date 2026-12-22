// Pyodide timing + value check for the A1 Nunes ratio R (cold) and a first Corrector().correct().
// Requires web/dist (python web/build_web.py) and CPython with sprayod+miepython on PYTHONPATH/installed
// for the reference value (override with NUNES_REF=<float>).
import { loadPyodide } from "pyodide";
import { readFileSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { initPyodide } from "../worker_core.js";

const dist = new URL("../dist/", import.meta.url);
const HA = 10, N_EQ = 2.8, D = 7;
const LIMIT_S = 30;

let ref = process.env.NUNES_REF ? Number(process.env.NUNES_REF) : NaN;
if (!Number.isFinite(ref)) {
  const src = new URL("../../src", import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, "$1");
  ref = Number(execFileSync("python", ["-c",
    `from sprayod.nunes.ratio import nunes_ratio; print(repr(nunes_ratio(${HA}, ${N_EQ}, ${D})))`],
    { env: { ...process.env, PYTHONPATH: src }, encoding: "utf8" }).trim());
}
console.log(`CPython R(${HA}, ${N_EQ}, ${D}) = ${ref}`);

const fresh = () => initPyodide(loadPyodide, {
  indexURL: new URL("../node_modules/pyodide/", import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, "$1"),
  baseURL: dist.href,
  fetchBytes: async (p) => new Uint8Array(readFileSync(new URL(p, dist))),
  onStatus: () => {},
});

let failed = false;
try {
  // Run 1: fresh interpreter, nothing imported -> cold nunes_ratio including scipy/miepython imports.
  let py = await fresh();
  let t0 = performance.now();
  const val = py.runPython(`from sprayod.nunes.ratio import nunes_ratio as _nr
_nr(${HA}, ${N_EQ}, ${D})`);
  const tR = (performance.now() - t0) / 1000;
  const diff = Math.abs(val - ref);
  console.log(`Pyodide R = ${val}; |diff| = ${diff.toExponential(2)}; nunes_ratio cold (incl. imports) = ${tR.toFixed(2)} s`);
  if (!(diff <= 1e-12)) { console.log("FAIL value mismatch"); failed = true; }
  if (tR > LIMIT_S) { console.log(`FAIL nunes_ratio > ${LIMIT_S} s`); failed = true; }

  // Run 2: another fresh interpreter -> first Corrector().correct() for the same condition.
  py = await fresh();
  t0 = performance.now();
  py.runPython(`
import numpy as np
from sprayod.engine import Corrector
from sprayod.domain import Condition
_res = Corrector().correct(np.full((1, 8, 8), 0.5, dtype=np.float32), Condition(${HA}, ${N_EQ}, ${D}))
`);
  const tC = (performance.now() - t0) / 1000;
  console.log(`first Corrector().correct() cold (incl. imports, model load, R) = ${tC.toFixed(2)} s`);
  if (tC > LIMIT_S) { console.log(`FAIL first correct > ${LIMIT_S} s`); failed = true; }
} catch (e) {
  console.log(`FAIL ${e && e.message ? e.message : e}`);
  failed = true;
}
process.exit(failed ? 1 : 0);
