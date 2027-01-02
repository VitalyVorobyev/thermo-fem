// Connects the controls of the page with the calculation and the picture.
import { DEFAULTS, problem } from "./problem.js";
import { View } from "./view.js";

const root = document.getElementById("demo");
const part = (name) => root.querySelector(`[data-part="${name}"]`);
const [canvas, status, tip, legend, table, download] = ["canvas", "status", "tip", "legend", "table", "download"].map(part);

const FIELDS = {
  temperature: { label: "Temperature", unit: "°C", from: (kelvin) => kelvin - 273.15, hue: "orange" },
  displacement: { label: "Displacement", unit: "µm", from: (metres) => metres * 1e6, hue: "blue" },
  stress: { label: "Equivalent stress", unit: "MPa", from: (pascals) => pascals / 1e6, hue: "blue" },
};
// From little to much on a light page, in one hue each. On a dark page the order is reversed, so that little recedes there too.
const RAMPS = {
  orange: ["#fde6d2", "#f9b98a", "#ee8240", "#c4541a", "#7d300c"],
  blue: ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"],
};

const settings = { ...DEFAULTS };
const shown = { field: "temperature", factor: 100 };
let mesh, solution, view;

// Calculation: only the newest settings count, while one solution is on its way.

const worker = new Worker(new URL("worker.js", import.meta.url), { type: "module" });
let busy = false;
let outdated = false;

function solve() {
  download.href = URL.createObjectURL(new Blob([problem(settings)], { type: "application/toml" }));
  outdated = busy;
  if (busy) return;
  busy = true;
  worker.postMessage(problem(settings));
}

worker.onmessage = ({ data }) => {
  if (data.kind === "mesh") {
    mesh = data;
    view.setMesh(data);
    return;
  }
  busy = false;
  if (outdated) return solve();
  if (data.kind === "error") return fail(data.message);
  solution = { ...data, displacements: data.displacement };
  solution.displacement = Float64Array.from(mesh.regions, (_, i) => Math.hypot(...data.displacement.subarray(3 * i, 3 * i + 3)));
  show();
};
worker.onerror = (event) => fail(event.message ?? "The calculation could not be loaded.");

function fail(message) {
  // Values of earlier settings must not stand beside the new ones.
  solution = undefined;
  view?.clear();
  table.replaceChildren();
  tip.hidden = true;
  legend.querySelector("strong").textContent = "";
  legend.querySelector("ol").replaceChildren();
  status.textContent = `No result: ${message}`;
  root.dataset.state = "failed";
}

// Picture and numbers.

const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));

/** Colour of an element as `[r, g, b]`, whatever notation the style sheet has. */
function colour(name) {
  const context = new OffscreenCanvas(1, 1).getContext("2d");
  context.fillStyle = getComputedStyle(root).getPropertyValue(name).trim();
  context.fillRect(0, 0, 1, 1);
  return [...context.getImageData(0, 0, 1, 1).data.slice(0, 3)];
}

function ramp(hue, count) {
  const [r, g, b] = colour("--bg");
  const isDark = 0.3 * r + 0.6 * g + 0.1 * b < 128;
  const stops = RAMPS[hue].map(rgb);
  if (isDark) stops.reverse();
  return Array.from({ length: count }, (_, i) => {
    const at = (i / (count - 1)) * (stops.length - 1);
    const k = Math.min(Math.floor(at), stops.length - 2);
    return stops[k].map((from, j) => Math.round(from + (at - k) * (stops[k + 1][j] - from)));
  });
}

/** Limits of 5 to 10 bands at round numbers. */
function limits(low, high) {
  const range = Math.max(high - low, 1e-6 * Math.max(Math.abs(high), 1));
  const size = 10 ** Math.floor(Math.log10(range / 5));
  const step = [1, 2, 5, 10].map((m) => m * size).find((s) => range / s <= 8);
  const first = Math.floor(low / step + 1e-9);
  const count = Math.max(Math.ceil(high / step - 1e-9) - first, 2);
  return Array.from({ length: count + 1 }, (_, i) => (first + i) * step);
}

const extremes = (values) => values.reduce(([low, high], value) => [Math.min(low, value), Math.max(high, value)], [Infinity, -Infinity]);
const text = (value, digits = 3) => value.toLocaleString("en", { maximumSignificantDigits: digits });

function show() {
  if (!solution) return;
  const { from, unit, label, hue } = FIELDS[shown.field];
  const values = solution[shown.field].map(from);
  const at = limits(...extremes(values));
  const colours = ramp(hue, at.length - 1);
  view.setField({
    values,
    displacement: solution.displacements,
    factor: shown.factor,
    low: at[0],
    high: at.at(-1),
    colours,
    ink: colour("--fg"),
  });
  legend.querySelector("strong").textContent = `${label} in ${unit}`;
  legend.querySelector("ol").replaceChildren(
    ...at.map((value, i) => {
      const item = document.createElement("li");
      item.textContent = text(value, 4);
      if (i < colours.length) item.style.setProperty("--band", `rgb(${colours[i]})`);
      return item;
    }),
  );

  const rows = mesh.names.map((name, region) => {
    const highest = Object.values(FIELDS).map(({ from }, k) => text(from(solution.highest[3 * region + k])));
    const row = document.createElement("tr");
    for (const [i, value] of [name, ...highest].entries()) {
      const cell = document.createElement(i ? "td" : "th");
      if (!i) cell.scope = "row";
      cell.textContent = value;
      row.append(cell);
    }
    return row;
  });
  table.replaceChildren(...rows);
  const most = (k) => solution.highest.filter((_, i) => i % 3 === k).reduce((a, b) => Math.max(a, b));
  const warmest = text(FIELDS.temperature.from(most(0)));
  const farthest = text(FIELDS.displacement.from(most(1)));
  status.textContent = `Hottest point ${warmest} °C, largest displacement ${farthest} µm. Solved in ${text(solution.time / 1000, 2)} s.`;
  root.dataset.state = "solved";
}

// Controls.

for (const input of root.querySelectorAll("[data-setting]")) {
  const name = input.dataset.setting;
  const output = root.querySelector(`output[for="${input.id}"]`);
  const isNumber = input.type === "range";
  input.value = settings[name];
  const read = () => {
    settings[name] = isNumber ? Number(input.value) : input.value;
    if (output) output.textContent = `${input.value} ${output.dataset.unit}`;
  };
  read();
  input.addEventListener("input", () => {
    read();
    solve();
  });
}
for (const input of root.querySelectorAll('input[name="demo-field"]')) {
  input.checked = input.value === shown.field;
  input.addEventListener("change", () => {
    shown.field = input.value;
    show();
  });
}
const factor = part("factor");
const readFactor = () => {
  shown.factor = Number(factor.value);
  root.querySelector(`output[for="${factor.id}"]`).textContent = shown.factor ? `${shown.factor} ×` : "off";
};
factor.value = shown.factor;
readFactor();
factor.addEventListener("input", () => {
  readFactor();
  show();
});

// The book turns its pages with the arrow keys, which move sliders and the picture here.
root.addEventListener("keydown", (event) => event.stopPropagation());
canvas.addEventListener("keydown", (event) => {
  const moves = {
    ArrowLeft: () => view.turnBy(0.12, 0),
    ArrowRight: () => view.turnBy(-0.12, 0),
    ArrowUp: () => view.turnBy(0, -0.12),
    ArrowDown: () => view.turnBy(0, 0.12),
    "+": () => view.zoomBy(1.15),
    "=": () => view.zoomBy(1.15),
    "-": () => view.zoomBy(1 / 1.15),
    Home: () => view.reset(),
  };
  if (!moves[event.key] || event.ctrlKey || event.metaKey || event.altKey) return;
  event.preventDefault();
  tip.hidden = true;
  moves[event.key]();
});
part("reset").addEventListener("click", () => view.reset());

const pointers = new Map();
const spread = () => {
  const [a, b] = [...pointers.values()];
  return Math.hypot(a.x - b.x, a.y - b.y);
};
canvas.addEventListener("pointerdown", (event) => {
  if (event.button !== 0 || event.ctrlKey) return; // opens a menu
  canvas.setPointerCapture(event.pointerId);
  pointers.set(event.pointerId, { x: event.offsetX, y: event.offsetY });
  describe(event);
});
canvas.addEventListener("pointermove", (event) => {
  if (!event.buttons) pointers.delete(event.pointerId);
  const last = pointers.get(event.pointerId);
  if (!last) return describe(event);
  const before = pointers.size === 2 ? spread() : 0;
  pointers.set(event.pointerId, { x: event.offsetX, y: event.offsetY });
  tip.hidden = true;
  if (pointers.size === 2) view.zoomBy(spread() / before);
  else if (pointers.size === 1) view.turnBy(-(event.offsetX - last.x) * 0.01, -(event.offsetY - last.y) * 0.01);
});
for (const kind of ["pointerup", "pointercancel", "lostpointercapture"]) canvas.addEventListener(kind, (event) => pointers.delete(event.pointerId));
canvas.addEventListener("pointerleave", () => (tip.hidden = true));
// Scrolling the page must stay possible above the picture, as it is on maps.
canvas.addEventListener("wheel", (event) => {
  if (!event.ctrlKey && !event.metaKey) return;
  event.preventDefault();
  view.zoomBy(Math.exp(-event.deltaY * 0.005));
}, { passive: false });

function describe(event) {
  const found = view.pick(event.offsetX, event.offsetY);
  tip.hidden = !found;
  if (!found) return;
  tip.textContent = `${mesh.names[mesh.regions[found.vertex]]}: ${text(found.value)} ${FIELDS[shown.field].unit}`;
  const left = Math.min(event.offsetX + 12, canvas.clientWidth - tip.offsetWidth - 4);
  tip.style.transform = `translate(${left}px, ${Math.max(event.offsetY - 34, 0)}px)`;
}

new MutationObserver(show).observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });

try {
  view = new View(canvas);
  solve();
} catch (error) {
  fail(error.message);
}
