// Node equivalence test: sprayod under Pyodide must give the desktop result within a tolerance.
// Requires web/dist (python web/build_web.py).
//
// The a2_mlp engine uses matmul and tanh; Pyodide (wasm) and desktop BLAS/SIMD can differ in the last
// float bits, so the pass rule is a tolerance, not a bit-exact hash (task-11 review M2). The hashes are
// still printed as information.
//  1. selftest: the desktop GUI self-test input (synthetic PLVF ramp) -> REFERENCE_VALUES within TOLERANCE,
//     both read from src/sprayod/gui/selftest.py (the GUI module is not in the wheel).
//  2. g2 lens / g2 angle: per-frame mean corrected tau and flag fractions vs examples/g2_plvf/expected_summary.json
//     (abs 1e-3, same rule as tests/test_example_g2.py); g2 lens and g2 angle must agree.
//  3. desktop: max |tau_true(Pyodide) - tau_true(CPython)| <= DESKTOP_TOL on g2 lens and selftest
//     (web/tests/desktop_compare.py; needs python with the sprayod dependencies; skip with SKIP_DESKTOP=1).
import { loadPyodide } from "pyodide";
import { readFileSync, mkdtempSync, writeFileSync, rmSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { initPyodide, runJob } from "../worker_core.js";

const DESKTOP_TOL = 1e-5;
const MEAN_TOL = 1e-3;
const dist = new URL("../dist/", import.meta.url);
const repo = new URL("../../", import.meta.url);
const expected = JSON.parse(readFileSync(new URL("examples/g2_plvf/expected_summary.json", dist), "utf8"));
const npz = readFileSync(new URL("examples/g2_plvf/iso_octane_G2_PLVF_4frames.npz", dist));
const g2Files = () => [{ name: "iso_octane_G2_PLVF_4frames.npz", buffer: new Uint8Array(npz).buffer }];

const selftestSrc = readFileSync(new URL("src/sprayod/gui/selftest.py", repo), "utf8");
const refBlock = selftestSrc.match(/REFERENCE_VALUES[^=]*=\s*\[([\s\S]*?)\n\]/);
const tolMatch = selftestSrc.match(/^TOLERANCE\s*=\s*([0-9.eE+-]+)/m);
const shaMatch = selftestSrc.match(/^REFERENCE_TAU_SHA256\s*=\s*"([0-9a-f]{64})"/m);
if (!refBlock || !tolMatch) { console.log("FAIL cannot read REFERENCE_VALUES / TOLERANCE from selftest.py"); process.exit(1); }
const REF = [...refBlock[1].matchAll(/\(\((\d+),\s*(\d+),\s*(\d+)\),\s*([0-9.eE+-]+)\)/g)]
  .map((m) => ({ idx: [Number(m[1]), Number(m[2]), Number(m[3])], value: Number(m[4]) }));
const TOL = Number(tolMatch[1]);
if (REF.length < 1) { console.log("FAIL no REFERENCE_VALUES parsed"); process.exit(1); }

const COMMON = { input_type: "plvf", key: "plvf", plvf_unit: "mm", q_ext: "auto", half_angle: 10, diameter: 7 };
const G2 = { ...COMMON, input: "iso_octane_G2_PLVF_4frames.npz", focal: 135, fnumber: 2.8, distance: 1230 };
const ANGLE = { ...COMMON, input: "iso_octane_G2_PLVF_4frames.npz", collection_angle: 1.122813596 };
const SELF = { ...COMMON, input: "synthetic_plvf.npz", focal: 135, fnumber: 2.8, distance: 1230 };

const t0 = Date.now();
const pyodide = await initPyodide(loadPyodide, {
  indexURL: new URL("../node_modules/pyodide/", import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, "$1"),
  baseURL: dist.href,
  fetchBytes: async (p) => new Uint8Array(readFileSync(new URL(p, dist))),
  onStatus: (s) => console.error("[status]", s),
});

// tau_true of a job zip -> {sha, bytes (float32 LE), stats per frame (tau_meas > 0.05 spray region)}
const SUMMARIZE = `
import io, json, zipfile, hashlib, numpy as np
from sprayod.domain import FLAG_ABOVE_TRUSTED
_b = bytes(_zip.to_py())
with zipfile.ZipFile(io.BytesIO(_b)) as z:
    _n = [n for n in z.namelist() if n.endswith("tau_true.npz")][0]
    with np.load(io.BytesIO(z.read(_n))) as _f:
        _t = np.ascontiguousarray(_f["tau_true"], "<f4")
    _fn = [n for n in z.namelist() if n.endswith("flags.npz")]
    _fl = None
    if _fn:
        with np.load(io.BytesIO(z.read(_fn[0]))) as _f:
            _fl = _f["flags"]
_frames = []
if _tm is not None:
    for i in range(_t.shape[0]):
        m = _tm[i] > 0.05
        row = {"spray_pixels": int(m.sum()), "mean_tau_corrected": float(_t[i][m].mean())}
        if _fl is not None:
            bits = _fl[i][m].astype(np.int64)
            row["flagged_spray_pixel_fraction"] = float(((bits & ~FLAG_ABOVE_TRUSTED) != 0).mean())
            row["above_trusted_spray_pixel_fraction"] = float(((bits & FLAG_ABOVE_TRUSTED) != 0).mean())
        _frames.append(row)
_out = json.dumps({"sha": hashlib.sha256(_t.tobytes()).hexdigest(), "shape": list(_t.shape), "frames": _frames})
_tbytes = _t.tobytes()
_out
`;

async function runAndSummarize(job, files, withTauMeas) {
  const r = await runJob(pyodide, job, files, () => {});
  pyodide.globals.set("_zip", r.zip);
  if (withTauMeas) {
    // measured tau of the G2 input, from the same sprayod code path (pipeline.compute), for the spray mask
    pyodide.globals.set("_job", pyodide.toPy({ ...job, input: `/tmp/${job.input}` }));
    pyodide.FS.writeFile(`/tmp/${job.input}`, new Uint8Array(npz));
    pyodide.runPython(`
from sprayod.pipeline import RunParams, compute
_tm = compute(RunParams(**_job)).tau_meas
`);
  } else pyodide.runPython("_tm = None");
  const s = JSON.parse(pyodide.runPython(SUMMARIZE));
  s.bytes = pyodide.globals.get("_tbytes").toJs();
  return s;
}

let failed = false;
const fail = (msg) => { console.log(`FAIL ${msg}`); failed = true; };
const dump = {};

// 1. selftest reference values
try {
  pyodide.runPython(`
import numpy as np
_shape = (4, 32, 32)
np.savez("/tmp/synthetic_plvf.npz", plvf=np.linspace(0.0005, 0.007, int(np.prod(_shape)), dtype=np.float32).reshape(_shape))
`);
  const synth = pyodide.FS.readFile("/tmp/synthetic_plvf.npz");
  const s = await runAndSummarize(SELF, [{ name: "synthetic_plvf.npz", buffer: synth.slice().buffer }], false);
  const view = new DataView(s.bytes.buffer, s.bytes.byteOffset, s.bytes.byteLength);
  const [, ny, nx] = s.shape;
  let drift = 0;
  for (const { idx: [f, y, x], value } of REF) {
    const got = view.getFloat32(4 * ((f * ny + y) * nx + x), true);
    const d = Math.abs(got - value);
    drift = Number.isFinite(d) ? Math.max(drift, d) : Infinity;
  }
  const info = `max drift ${drift.toExponential(2)} (tolerance ${TOL}); hash ${shaMatch && s.sha === shaMatch[1] ? "equal" : "differs"} (info only)`;
  if (drift <= TOL) console.log(`PASS selftest reference values: ${info}`);
  else fail(`selftest reference values: ${info}`);
  dump.selftest = s.bytes;
} catch (e) { fail(`selftest: ${e && e.message ? e.message : e}`); }

// 2. G2 frame summaries
const g2 = {};
for (const [name, job] of [["g2 lens", G2], ["g2 angle", ANGLE]]) {
  try {
    const s = await runAndSummarize(job, g2Files(), true);
    g2[name] = s;
    const errs = [];
    expected.frames.forEach((f, i) => {
      const got = s.frames[i];
      if (got.spray_pixels !== f.spray_pixels) errs.push(`frame ${i} spray_pixels ${got.spray_pixels} != ${f.spray_pixels}`);
      for (const k of ["mean_tau_corrected", "flagged_spray_pixel_fraction", "above_trusted_spray_pixel_fraction"]) {
        if (!(Math.abs(got[k] - f[k]) <= MEAN_TOL)) errs.push(`frame ${i} ${k} ${got[k]} vs ${f[k]}`);
      }
    });
    const hash = s.sha === expected.tau_true_sha256 ? "equal" : "differs";
    if (errs.length) fail(`${name}: ${errs.join("; ")}`);
    else console.log(`PASS ${name}: frame means and flag fractions within ${MEAN_TOL}; tau_true hash ${hash} (info only)`);
  } catch (e) { fail(`${name}: ${e && e.message ? e.message : e}`); }
}
if (g2["g2 lens"] && g2["g2 angle"]) {
  const a = g2["g2 lens"].bytes, b = g2["g2 angle"].bytes;
  const va = new Float32Array(a.buffer, a.byteOffset, a.length / 4), vb = new Float32Array(b.buffer, b.byteOffset, b.length / 4);
  let m = 0;
  for (let i = 0; i < va.length; i++) { const d = Math.abs(va[i] - vb[i]); if (d > m) m = d; }
  if (m <= DESKTOP_TOL) console.log(`PASS g2 lens vs g2 angle: max |diff| ${m.toExponential(2)}`);
  else fail(`g2 lens vs g2 angle: max |diff| ${m}`);
  dump.g2_lens = a;
}

// 3. web vs desktop CPython
if (process.env.SKIP_DESKTOP === "1") console.log("SKIP desktop comparison (SKIP_DESKTOP=1)");
else if (dump.g2_lens && dump.selftest) {
  const dir = mkdtempSync(join(tmpdir(), "sprayod-eq-"));
  try {
    for (const [k, v] of Object.entries(dump)) writeFileSync(join(dir, `${k}.f32`), v);
    const script = fileURLToPath(new URL("desktop_compare.py", import.meta.url));
    let out = "";
    try {
      out = execFileSync(process.env.PYTHON || "python", [script, dir, String(DESKTOP_TOL)], { encoding: "utf8" });
    } catch (e) { out = e.stdout || ""; failed = true; console.log(`FAIL desktop comparison exit ${e.status}: ${e.stderr || ""}`); }
    for (const ln of out.trim().split("\n").filter(Boolean)) {
      const r = JSON.parse(ln);
      const msg = `desktop vs web ${r.sample}: max |diff| ${r.max_abs_diff} (tol ${DESKTOP_TOL}), ` +
        `differing pixels ${r.n_diff}, bit exact ${r.bit_exact}`;
      if (r.ok) console.log(`PASS ${msg}`); else fail(msg + (r.error ? ` ${r.error}` : ""));
    }
  } finally { rmSync(dir, { recursive: true, force: true }); }
}

console.error(`elapsed ${((Date.now() - t0) / 1000).toFixed(1)} s, rss ${(process.memoryUsage().rss / 1e6).toFixed(0)} MB`);
process.exit(failed ? 1 : 0);
