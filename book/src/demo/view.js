// Draws the coloured, deformed surface with WebGL 2.

const VERTEX = `#version 300 es
in vec3 position; in vec3 displacement; in float value;
uniform mat3 turn; uniform vec3 centre; uniform vec2 scale; uniform float factor, depth, towards;
out vec3 seen; out float level;
void main() {
  seen = turn * (position + factor * displacement - centre);
  level = value;
  gl_Position = vec4(seen.xy * scale, -seen.z * depth - towards, 1.0);
}`;
const SURFACE = `#version 300 es
precision highp float;
in vec3 seen; in float level;
uniform sampler2D colours; uniform float low, high, bands;
out vec4 colour;
void main() {
  vec3 normal = normalize(cross(dFdx(seen), dFdy(seen)));
  float band = clamp(floor((level - low) / (high - low) * bands), 0.0, bands - 1.0);
  // Little shading, so that colours can be compared with the scale.
  float light = 0.86 + 0.14 * abs(dot(normal, normalize(vec3(-0.3, 0.5, 0.8))));
  colour = vec4(texture(colours, vec2((band + 0.5) / bands, 0.5)).rgb * light, 1.0);
}`;
const LINE = `#version 300 es
precision highp float;
uniform vec3 ink; out vec4 colour;
void main() { colour = vec4(ink, 1.0); }`;

const START = { around: -0.62, up: 0.95, zoom: 1.35 };

/** Rotation from the axes of the body to those of the screen, in rows: right, up, towards the viewer. */
function rows({ around, up }) {
  const [c, s, cu, su] = [Math.cos(around), Math.sin(around), Math.cos(up), Math.sin(up)];
  return [[c, s, 0], [-s * cu, c * cu, su], [s * su, -c * su, cu]];
}

export class View {
  constructor(canvas) {
    this.canvas = canvas;
    this.camera = { ...START };
    const gl = canvas.getContext("webgl2", { antialias: true, alpha: true, premultipliedAlpha: false });
    if (!gl) throw new Error("This browser does not offer WebGL 2, which the picture needs.");
    this.gl = gl;
    this.#prepare();
    // The system can take the memory of the graphics away, for example from a page in the background.
    canvas.addEventListener("webglcontextlost", (event) => event.preventDefault());
    canvas.addEventListener("webglcontextrestored", () => {
      this.#prepare();
      if (this.mesh) this.setMesh(this.mesh);
      if (this.field) this.setField(this.field);
    });
    new ResizeObserver(() => this.draw()).observe(canvas);
  }

  #prepare() {
    const { gl } = this;
    this.programs = [SURFACE, LINE].map((fragment) => this.#program(fragment));
    this.buffers = Object.fromEntries(["position", "displacement", "value", "triangles", "lines"].map((name) => [name, gl.createBuffer()]));
    this.texture = gl.createTexture();
  }

  #program(fragment) {
    const { gl } = this;
    const program = gl.createProgram();
    for (const [kind, source] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, fragment]]) {
      const shader = gl.createShader(kind);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      gl.attachShader(program, shader);
    }
    ["position", "displacement", "value"].forEach((name, index) => gl.bindAttribLocation(program, index, name));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
    return program;
  }

  setMesh(mesh) {
    const { gl } = this;
    const { positions, triangles, lines } = mesh;
    this.mesh = mesh;
    this.positions = positions;
    this.triangles = triangles;
    this.lineCount = lines.length;
    const range = [0, 1, 2].map((axis) => {
      const values = positions.filter((_, i) => i % 3 === axis);
      return [values.reduce((a, b) => Math.min(a, b)), values.reduce((a, b) => Math.max(a, b))];
    });
    this.centre = range.map(([low, high]) => (low + high) / 2);
    this.radius = Math.hypot(...range.map(([low, high]) => high - low)) / 2;
    this.#fill("position", positions);
    for (const [name, values] of [["triangles", triangles], ["lines", lines]]) {
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.buffers[name]);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, values, gl.STATIC_DRAW);
    }
  }

  #fill(name, values) {
    const { gl } = this;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffers[name]);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(values), gl.DYNAMIC_DRAW);
  }

  /** Values at the vertices, and the bands between `low` and `high` with a colour `[r, g, b]` from 0 to 255 each. */
  setField(field) {
    const { gl } = this;
    const { values, displacement, factor, low, high, colours, ink } = field;
    this.field = field;
    Object.assign(this, { values, displacement, factor, low, high, bands: colours.length, ink });
    this.#fill("value", values);
    this.#fill("displacement", displacement);
    gl.bindTexture(gl.TEXTURE_2D, this.texture);
    const pixels = new Uint8Array(colours.flatMap((colour) => [...colour, 255]));
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, colours.length, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
    for (const [key, value] of [[gl.TEXTURE_MIN_FILTER, gl.NEAREST], [gl.TEXTURE_MAG_FILTER, gl.NEAREST], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE]]) {
      gl.texParameteri(gl.TEXTURE_2D, key, value);
    }
    this.draw();
  }

  /** Removes the picture until the next field. */
  clear() {
    this.field = this.values = undefined;
    const { gl } = this;
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  }

  /** Factors from m to the units of the screen, which reach from -1 to 1. */
  #scale() {
    const { clientWidth: width, clientHeight: height } = this.canvas;
    const size = (this.camera.zoom * 0.94) / this.radius;
    return width > height ? [(size * height) / width, size] : [size, (size * width) / height];
  }

  draw() {
    if (!this.values || this.waiting) return;
    this.waiting = true;
    requestAnimationFrame(() => {
      this.waiting = false;
      this.#drawNow();
    });
  }

  #drawNow() {
    const { gl, canvas } = this;
    if (!this.values || gl.isContextLost()) return;
    const ratio = Math.min(devicePixelRatio || 1, 2);
    const [width, height] = [Math.round(canvas.clientWidth * ratio), Math.round(canvas.clientHeight * ratio)];
    if (!width || !height) return;
    if (canvas.width !== width || canvas.height !== height) Object.assign(canvas, { width, height });
    gl.viewport(0, 0, width, height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    for (const [index, [name, size]] of [["position", 3], ["displacement", 3], ["value", 1]].entries()) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.buffers[name]);
      gl.enableVertexAttribArray(index);
      gl.vertexAttribPointer(index, size, gl.FLOAT, false, 0, 0);
    }
    const turn = rows(this.camera);
    const passes = [["triangles", gl.TRIANGLES, this.triangles.length, 0], ["lines", gl.LINES, this.lineCount, 0.002]];
    for (const [index, [name, mode, count, towards]] of passes.entries()) {
      const program = this.programs[index];
      const at = (uniform) => gl.getUniformLocation(program, uniform);
      gl.useProgram(program);
      gl.uniformMatrix3fv(at("turn"), true, turn.flat());
      gl.uniform3fv(at("centre"), this.centre);
      gl.uniform2fv(at("scale"), this.#scale());
      gl.uniform1f(at("factor"), this.factor);
      gl.uniform1f(at("depth"), 0.5 / this.radius);
      gl.uniform1f(at("towards"), towards);
      gl.uniform1f(at("low"), this.low);
      gl.uniform1f(at("high"), this.high);
      gl.uniform1f(at("bands"), this.bands);
      gl.uniform3fv(at("ink"), this.ink.map((part) => part / 255));
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.buffers[name]);
      gl.drawElements(mode, count, gl.UNSIGNED_INT, 0);
    }
  }

  turnBy(around, up) {
    this.camera.around += around;
    this.camera.up = Math.min(Math.PI, Math.max(0, this.camera.up + up));
    this.draw();
  }

  zoomBy(factor) {
    this.camera.zoom = Math.min(8, Math.max(0.6, this.camera.zoom * factor));
    this.draw();
  }

  reset() {
    this.camera = { ...START };
    this.draw();
  }

  /** Vertex and value of the frontmost point at a place of the canvas in CSS pixels, if there is one. */
  pick(x, y) {
    if (!this.values) return null;
    const { clientWidth: width, clientHeight: height } = this.canvas;
    const [sx, sy] = this.#scale();
    const target = [((2 * x) / width - 1) / sx, (1 - (2 * y) / height) / sy];
    const turn = rows(this.camera);
    const count = this.positions.length / 3;
    const seen = new Float64Array(3 * count);
    for (let i = 0; i < count; i++) {
      const at = [0, 1, 2].map((k) => this.positions[3 * i + k] + this.factor * this.displacement[3 * i + k] - this.centre[k]);
      for (let k = 0; k < 3; k++) seen[3 * i + k] = turn[k][0] * at[0] + turn[k][1] * at[1] + turn[k][2] * at[2];
    }
    let best = null;
    for (let t = 0; t < this.triangles.length; t += 3) {
      const [a, b, c] = [0, 1, 2].map((k) => 3 * this.triangles[t + k]);
      const [ux, uy, vx, vy] = [seen[b] - seen[a], seen[b + 1] - seen[a + 1], seen[c] - seen[a], seen[c + 1] - seen[a + 1]];
      const area = ux * vy - uy * vx;
      if (area <= 0) continue; // seen from behind
      const [px, py] = [target[0] - seen[a], target[1] - seen[a + 1]];
      const [second, third] = [(px * vy - py * vx) / area, (ux * py - uy * px) / area];
      if (second < 0 || third < 0 || second + third > 1) continue;
      const weights = [1 - second - third, second, third];
      const mix = (values) => weights.reduce((sum, weight, k) => sum + weight * values[k], 0);
      const depth = mix([seen[a + 2], seen[b + 2], seen[c + 2]]);
      if (!best || depth > best.depth) {
        best = { depth, vertex: a / 3, value: mix([a, b, c].map((i) => this.values[i / 3])) };
      }
    }
    return best;
  }
}
