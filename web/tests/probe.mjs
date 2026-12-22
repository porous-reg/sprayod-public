// Dependency probe: loads Pyodide from node_modules (no CDN), prints one JSON line per step.
import { loadPyodide } from "pyodide";
import { readFileSync } from "node:fs";

let failed = false; // any required step failing makes the exit code non-zero

const out = (step, status, extra = {}) => console.log(JSON.stringify({ step, status, ...extra }));
const errText = (e) => {
  const lines = String(e && e.message ? e.message : e).split(String.fromCharCode(10)).map((l) => l.trim()).filter(Boolean);
  const first = lines.find((l) => !l.startsWith("Traceback")) || lines[0] || "", last = lines[lines.length - 1] || "";
  return first === last ? first : first + " | " + last;
};
// required=false steps are informational: a failure is reported but does not fail the probe
const run = async (step, fn, required = true) => {
  try { out(step, "ok", { detail: await fn() }); }
  catch (e) { out(step, "fail", { error: errText(e) }); if (required) failed = true; }
};

// Drift guard: pyodide_version.txt, package.json devDependency and the loaded runtime must agree.
const root = new URL("../", import.meta.url);
const fileVer = readFileSync(new URL("pyodide_version.txt", root), "utf8").trim();
const pkgVer = JSON.parse(readFileSync(new URL("package.json", root), "utf8")).devDependencies.pyodide;

const py = await loadPyodide();
out("loadPyodide", "ok", { version: py.version });
const pinOk = fileVer === pkgVer && pkgVer === py.version;
out("version_pin", pinOk ? "ok" : "fail", { file: fileVer, package_json: pkgVer, loaded: py.version });
if (!pinOk) process.exit(1);

await run("loadPackage", async () => {
  await py.loadPackage(["numpy", "scipy", "matplotlib", "Pillow", "h5py", "micropip"]);
  return py.runPython(`
import numpy, scipy, matplotlib, PIL, h5py
{"numpy": numpy.__version__, "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
 "Pillow": PIL.__version__, "h5py": h5py.__version__}
`).toJs({ dict_converter: Object.fromEntries });
});

const pip = async (spec, deps = true) => {
  py.globals.set("_spec", spec);
  py.globals.set("_deps", deps);
  await py.runPythonAsync(`
import micropip
await micropip.install(_spec, deps=_deps)
`);
};

await run("tifffile+imageio", async () => {
  await pip(["tifffile==2026.10.15", "imageio==2.37.3"]);
  return py.runPython(`
import tifffile, imageio
{"tifffile": tifffile.__version__, "imageio": imageio.__version__}
`).toJs({ dict_converter: Object.fromEntries });
});

await run("miepython_install", async () => {
  await pip(["miepython==3.3.1"], false);
  return py.runPython(`import miepython; miepython.__version__`);
});

py.runPython(`
import numpy as np, miepython
m = 1.395 / 1.000298
x = np.pi * 7.0 / 0.525 * 1.000298
mu = np.linspace(-1, 1, 5)
`);
const call = (name, code) => run(name, () => String(py.runPython(code)).slice(0, 200));
await call("miepython.efficiencies", `str(miepython.efficiencies(1.395, 7.0, 0.525, n_env=1.000298))`);
await call("miepython.efficiencies_mx", `str(miepython.efficiencies_mx(m, x))`);
await call("miepython.S1_S2", `str(miepython.S1_S2(m, x, mu, norm="wiscombe"))`);

await run("pycine_install", async () => {
  await pip(["pycine==0.3.2"], false);
  return py.runPython(`from pycine import cine; "imported pycine.cine (as sprayod does)"`);
});

// pycine.color needs opencv (not used by sprayod); recorded for information only.
await run("pycine.color(info)", async () => {
  await py.runPythonAsync("import pycine.color");
  return "imported";
}, false);

process.exit(failed ? 1 : 0);
