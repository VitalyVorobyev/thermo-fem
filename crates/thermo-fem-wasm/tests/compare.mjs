// The demo gives the same temperature and displacement as the command line, for several settings of its controls.
// Usage: node compare.mjs PROGRAM, after `just demo`
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { copyFileSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { brotliCompressSync, gzipSync } from "node:zlib";

const demo = new URL("../../../book/src/demo/", import.meta.url);
const { initSync, Model } = await import(new URL("pkg/thermo_fem_wasm.js", demo));
const { DEFAULTS, problem } = await import(new URL("problem.js", demo));
const program = resolve(process.argv[2]);
/** Of the largest difference between two nodes, and of the largest displacement. */
const TOLERANCE = 1e-9;

const files = ["demo.js", "view.js", "worker.js", "problem.js", "demo.css", "board.msh", "pkg/thermo_fem_wasm.js", "pkg/thermo_fem_wasm_bg.wasm"];
const sizes = (compress) => files.reduce((sum, file) => sum + compress(readFileSync(new URL(file, demo))).length, 0) / 1e6;
const [plain, gzip, brotli] = [(all) => all, gzipSync, brotliCompressSync].map(sizes);
console.log(`download: ${plain.toFixed(2)} MB, ${gzip.toFixed(2)} MB with gzip, ${brotli.toFixed(2)} MB with brotli`);
assert(gzip < 3, "the download is larger than 3 MB");

initSync({ module: readFileSync(new URL("pkg/thermo_fem_wasm_bg.wasm", demo)) });
const model = new Model(readFileSync(new URL("board.msh", demo)));
const [positions, regions, names] = [model.positions(), model.regions(), model.regionNames()];

const settings = [
  DEFAULTS,
  { power: 5, film: 5, air: 60, housing: "titanium", adhesive: "epoxy" },
  { power: 0, film: 100, air: -20, housing: "steel", adhesive: "silicone" },
];
for (const setting of settings) {
  const folder = mkdtempSync(join(tmpdir(), "demo-"));
  try {
    copyFileSync(new URL("board.msh", demo), join(folder, "board.msh"));
    writeFileSync(join(folder, "problem.toml"), problem(setting));
    execFileSync(program, ["solve", "problem.toml", "--output", "out", "--csv"], { cwd: folder });
    const [header, ...lines] = readFileSync(join(folder, "out", "nodal.csv"), "utf8").trim().split("\n");
    const columns = header.split(",");
    const expected = new Map();
    for (const line of lines) {
      const row = Object.fromEntries(line.split(",").map((value, i) => [columns[i], value]));
      expected.set([row.x, row.y, row.z].map(Number).join(), [row.T, row.ux, row.uy, row.uz].map(Number));
    }

    const start = performance.now();
    const solution = model.solve(problem(setting));
    const time = performance.now() - start;
    const [temperature, displacement] = [solution.temperature(), solution.displacement()];
    const errors = [0, 0];
    const all = [...expected.values()];
    const warmest = all.reduce((most, [T]) => Math.max(most, T), -Infinity);
    const range = warmest - all.reduce((least, [T]) => Math.min(least, T), Infinity);
    const farthest = all.reduce((most, [, ...u]) => Math.max(most, Math.hypot(...u)), 0);
    for (const i of regions.keys()) {
      const [T, ...u] = expected.get(positions.slice(3 * i, 3 * i + 3).join());
      errors[0] = Math.max(errors[0], Math.abs(temperature[i] - T) / range);
      errors[1] = Math.max(errors[1], Math.hypot(...u.map((value, k) => displacement[3 * i + k] - value)) / farthest);
    }
    const [first, second] = errors.map((error) => error.toExponential(1));
    console.log(`${Object.values(setting).join(", ")}: ${regions.length} vertices, differences ${first} in T, ${second} in u; ${time.toFixed(0)} ms`);
    assert(errors.every((error) => error < TOLERANCE), "the results differ");
    const report = JSON.parse(readFileSync(join(folder, "out", "report.json"), "utf8")).cases.operation;
    const highest = solution.highest();
    const most = (k) => names.reduce((value, _, region) => Math.max(value, highest[3 * region + k]), 0);
    assert(Math.abs(most(0) - report.temperature.maximum) < TOLERANCE * range);
    assert(Math.abs(most(1) - report.deformation.maximum) < TOLERANCE * farthest);
    for (const [region, name] of names.entries()) {
      const expected = report.deformation.stress[name].von_mises;
      assert(Math.abs(highest[3 * region + 2] - expected) < TOLERANCE * expected, name);
    }
    assert(solution.vonMises().every((stress) => stress >= 0));
  } finally {
    rmSync(folder, { recursive: true });
  }
}
assert.deepEqual(names.toSorted(), ["adhesive", "board", "chip", "housing"]);
assert.throws(() => model.solve("format = 1"), /regions|missing/);
