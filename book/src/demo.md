# Try it in the browser

A circuit board is glued to the two rails of a metal housing, whose left end is held at 20 °C. A chip on the board gives off heat, and the board, the chip and the underside of the housing exchange heat with the air.
Move a slider: this page solves the temperature and the deformation again on your computer, with the same code as the command line. It sends nothing to a server.

<link rel="stylesheet" href="demo/demo.css">
<div id="demo" data-state="loading">
<fieldset class="fields">
<legend>Show</legend>
<label><input type="radio" name="demo-field" value="temperature" checked> Temperature</label>
<label><input type="radio" name="demo-field" value="displacement"> Displacement</label>
<label><input type="radio" name="demo-field" value="stress"> Equivalent stress</label>
</fieldset>
<div class="stage">
<canvas data-part="canvas" tabindex="0" role="img" aria-label="Board on its housing, coloured by the chosen result. Arrow keys turn it, plus and minus change its size, Home resets the view. The table below has the values."></canvas>
<button type="button" class="reset" data-part="reset">Reset view</button>
<div class="tip" data-part="tip" hidden></div>
</div>
<p class="hint">Drag to turn the picture, or select it and use the arrow keys. Point at a place to read its value.</p>
<div class="scale" data-part="legend"><strong>Loading …</strong><ol></ol></div>
<p class="status" data-part="status" role="status">Loading the solver and the mesh …</p>
<div class="controls">
<fieldset>
<legend>Loads</legend>
<div class="control"><label for="demo-power">Heat of the chip</label><output for="demo-power" data-unit="W"></output><input id="demo-power" data-setting="power" type="range" min="0" max="5" step="0.1"></div>
<div class="control"><label for="demo-film">Film coefficient of the air</label><output for="demo-film" data-unit="W/(m² K)"></output><input id="demo-film" data-setting="film" type="range" min="5" max="100" step="1"></div>
<div class="control"><label for="demo-air">Temperature of the air</label><output for="demo-air" data-unit="°C"></output><input id="demo-air" data-setting="air" type="range" min="-20" max="60" step="1"></div>
</fieldset>
<fieldset>
<legend>Materials and picture</legend>
<div class="control"><label for="demo-housing">Housing</label><select id="demo-housing" data-setting="housing"><option value="aluminium">Aluminium</option><option value="steel">Stainless steel</option><option value="titanium">Titanium</option></select></div>
<div class="control"><label for="demo-adhesive">Adhesive</label><select id="demo-adhesive" data-setting="adhesive"><option value="epoxy">Epoxy, stiff</option><option value="silicone">Silicone, soft</option></select></div>
<div class="control"><label for="demo-factor">Deformation drawn larger</label><output for="demo-factor"></output><input id="demo-factor" data-part="factor" type="range" min="0" max="300" step="10"></div>
</fieldset>
</div>
<details>
<summary>Highest values of each part</summary>
<div class="table-wrapper"><table><thead><tr><th scope="col">Part</th><th scope="col">Temperature<br>°C</th><th scope="col">Displacement<br>µm</th><th scope="col">Stress<br>MPa</th></tr></thead><tbody data-part="table"></tbody></table></div>
</details>
<p><a data-part="download" download="problem.toml" href="#demo">Download the problem file</a> with your settings and <a href="demo/board.msh" download>its mesh</a>, and <code>thermo-fem solve problem.toml</code> gives the same result.</p>
</div>
<script type="module" src="demo/demo.js"></script>

## What to look for

- **Stiff or soft glue.** Epoxy makes the board and the housing deform together. With silicone, the highest stress in the housing falls from 2.7 to 0.3 MPa. The chip does not gain: it gets more than 5 °C warmer, and its stress rises from 14 to 23 MPa.
- **Where the heat goes.** Set the air to 20 °C. In an aluminium housing, 77 % of the heat leaves through the cold end, in a titanium one only 54 %. The rest goes to the air.

Values for materials are typical ones. Stress at sharp inner corners, such as the ends of the adhesive, rises without limit as elements get smaller. The value there depends on the mesh, and the colours show only where it concentrates.

The mesh has 5245 nodes and 2727 quadratic elements. It is coarse, so that a solution takes less than a second, see [Verification method](verification.md).
