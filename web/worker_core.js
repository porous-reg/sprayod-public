// Shared by Node (tests/equivalence.mjs) and the browser module worker (worker.js).
// The caller supplies loadPyodide and fetchBytes(path) -> Uint8Array (relative to the dist root).
const PY_PACKAGES = ["numpy", "scipy", "matplotlib", "Pillow", "h5py", "micropip"];

async function sha256Hex(bytes) {
  const d = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(d), (b) => b.toString(16).padStart(2, "0")).join("");
}

export async function initPyodide(loadPyodide, { indexURL, baseURL, fetchBytes, onStatus = () => {} }) {
  onStatus("Loading Pyodide");
  const pyodide = await loadPyodide(indexURL ? { indexURL } : {});
  onStatus("Loading scientific packages");
  await pyodide.loadPackage(PY_PACKAGES);
  onStatus("Installing helper packages");
  const pip = async (specs, deps) => {
    pyodide.globals.set("_specs", pyodide.toPy(specs));
    pyodide.globals.set("_deps", deps);
    await pyodide.runPythonAsync("import micropip\nawait micropip.install(list(_specs), deps=_deps)");
  };
  await pip(["tifffile==2026.10.15", "imageio==2.37.3"], true);
  await pip(["miepython==3.3.1", "pycine==0.3.2"], false);
  onStatus("Installing sprayod");
  const meta = JSON.parse(new TextDecoder().decode(await fetchBytes("wheel.json")));
  const wheel = await fetchBytes(meta.wheel);
  const got = await sha256Hex(wheel);
  if (got !== meta.sha256) throw new Error(`sprayod wheel sha256 mismatch: ${got} != ${meta.sha256}`);
  const path = `/tmp/${meta.wheel}`;
  pyodide.FS.writeFile(path, wheel);
  await pip([`emfs:${path}`], false);
  pyodide.runPython("import sprayod.web");
  onStatus("Ready");
  return pyodide;
}

function rmrf(FS, dir) {
  let st;
  try { st = FS.stat(dir); } catch { return; }
  if (FS.isDir(st.mode)) {
    for (const n of FS.readdir(dir)) if (n !== "." && n !== "..") rmrf(FS, `${dir}/${n}`);
    FS.rmdir(dir);
  } else FS.unlink(dir);
}

const read = (FS, p) => {
  const u = FS.readFile(p);
  return u.buffer.slice(u.byteOffset, u.byteOffset + u.byteLength);
};

export async function runJob(pyodide, job, files, onProgress = () => {}) {
  const FS = pyodide.FS;
  for (const d of ["/work/in", "/work/out"]) rmrf(FS, d);
  FS.mkdirTree("/work/in");
  for (const f of files) FS.writeFile(`/work/in/${f.name}`, new Uint8Array(f.buffer));

  const ffi = pyodide.pyimport("pyodide.ffi");
  const cb = ffi.create_proxy((frac, stage) => onProgress(Number(frac), String(stage)));
  const pyJob = pyodide.toPy(job);
  let mod, pathlib, Path, work, runJobFn, out;
  try {
    mod = pyodide.pyimport("sprayod.web");
    pathlib = pyodide.pyimport("pathlib");
    Path = pathlib.Path;
    work = Path("/work");
    runJobFn = mod.run_job;
    out = runJobFn(pyJob, work, cb);
    const res = out.toJs({ dict_converter: Object.fromEntries });
    if (!res.ok) {
      const err = new Error(res.error);
      err.userError = true; // a reported input/domain error, not a dead runtime
      throw err;
    }
    return {
      result: {
        metadata: res.metadata, warnings: res.warnings, flag_fraction: res.flag_fraction,
        flag_fraction_invalid: res.flag_fraction_invalid, flag_fraction_above_trusted: res.flag_fraction_above_trusted,
      },
      zip: read(FS, res.zip),
      previews: res.previews.map((p) => ({ name: p.split("/").pop(), buffer: read(FS, p) })),
      summaryPng: read(FS, res.summary_png),
    };
  } finally {
    for (const p of [out, runJobFn, work, Path, pathlib, mod, pyJob, cb, ffi]) {
      try { p?.destroy?.(); } catch { /* already destroyed */ }
    }
    try { rmrf(FS, "/work/in"); } catch { /* best effort */ }
  }
}
