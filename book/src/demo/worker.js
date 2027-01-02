// Solves beside the page, which stays usable meanwhile.
import init, { Model } from "./pkg/thermo_fem_wasm.js";

const ready = (async () => {
  const [mesh] = await Promise.all([
    fetch(new URL("board.msh", import.meta.url)).then((response) => {
      if (!response.ok) throw new Error(`board.msh: ${response.status}`);
      return response.arrayBuffer();
    }),
    init(),
  ]);
  const model = new Model(new Uint8Array(mesh));
  postMessage({
    kind: "mesh",
    positions: model.positions(),
    regions: model.regions(),
    names: model.regionNames(),
    triangles: model.triangles(),
    lines: model.lines(),
  });
  return model;
})();
ready.catch((error) => postMessage({ kind: "error", message: String(error.message ?? error) }));

onmessage = async ({ data: text }) => {
  try {
    const model = await ready;
    const start = performance.now();
    const solution = model.solve(text);
    const time = performance.now() - start;
    postMessage({
      kind: "solution",
      temperature: solution.temperature(),
      displacement: solution.displacement(),
      stress: solution.vonMises(),
      highest: solution.highest(),
      time,
    });
    solution.free();
  } catch (error) {
    // After a trap, for example without memory, the module is not usable any more.
    const advice = error instanceof WebAssembly.RuntimeError ? ". Reload the page to try again." : "";
    postMessage({ kind: "error", message: String(error.message ?? error) + advice });
  }
};
