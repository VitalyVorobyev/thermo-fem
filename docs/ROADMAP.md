# Roadmap

Milestones run in order. Each is done when every gate item is checked **with its measured value**. Error measures and
default tolerances: `docs/VERIFICATION.md`. Benchmark definitions: `book/src/benchmarks.md`.

Every milestone also delivers: an updated book chapter and capabilities page, typed errors for invalid input, and API
documentation.

## 1. Mesh, elements, file formats

Mesh with named regions, surfaces and node sets; Tet4, Tet10, Tri3, Tri6; quadrature; `.msh` 4.1 reader (ASCII and
binary); VTU writer; nodal result format.

- [x] Quadrature integrates every monomial up to its stated degree; all weights positive. *Within 1e-14 relative; degrees 1, 2, 5*
- [x] Volume, surface areas and outward normals exact on a straight-sided mesh; curved Tet10 sphere volume converges.
      *Within 1e-12 relative; sphere order 3.99 (theory 4), error 4.2e-6 with 32768 elements*
- [x] Shape functions: partition of unity, nodal interpolation, gradients against finite differences. *Within 1e-12*
- [x] Tet10 node order: `.msh` of `free_gradient_block` agrees with node coordinates; swapped order is caught by a test.
      *Within 1e-12 m; a swap in any single element is rejected*
- [x] VTU read back by `meshio` (in the pixi environment) with correct Tet10 geometry. *Coordinates, connectivity and fields
      identical; curved volume within 1e-12*
- [x] Malformed files give errors naming the line or section, never a panic. *Every truncation and 10 values at every byte*

## 2. Steady heat conduction

Parallel assembly, constraint elimination, solver trait with faer Cholesky, isotropic and orthotropic conductivity,
prescribed temperature, flux, volumetric source, convection, energy balance report. Several load cases per problem. Problem
manifest and CLI `solve`.

- [x] Patch test on a distorted mesh, Tet4 and Tet10. *Error below 1e-12 of the range*
- [x] Manufactured solution with rotated orthotropic k: L2 order 2 (Tet4) and 3 (Tet10). *1.98 and 3.02*
- [x] NAFEMS T4 as an extruded slab, graded towards the corner: within 0.5 % of the exact 18.254 °C. *0.02 % (Tet10), 0.20 % (Tet4)*
- [x] Two-material block with source and convection: CalculiX parity 1e-4. *2.2e-5; 2.0e-7 with the 3-point film integration of CalculiX*
- [x] Global heat balance closes to 1e-9 of the total flux. *Below 1e-12 in the verification cases; rounding reaches 4e-11 for copper with h = 5 W/(m² K), and 5e-9 with 0.05*
- [x] Same matrix bit for bit with 1 and 8 threads
- [x] Several load cases use one factorization; superposition of cases holds to solver precision. *1e-14 of the range*

## 3. Transient heat conduction

Consistent capacity matrix, TR-BDF2 (default) and backward Euler, one factorization per step size, error control on a
factor-of-two step ladder, time-dependent boundary values, output times. Reasons: `book/src/time-integration.md`.

- [x] Temporal order 2 (TR-BDF2) and 1 (backward Euler) on a manufactured solution. *1.995 and 0.995*
- [x] NAFEMS T3 within 0.5 % of the exact 36.603 °C. *0.27 % (Tet4), 0.28 % (Tet10)*
- [x] Step change in boundary temperature: no growing or persistent oscillation. *Decay within the exact bounds of both methods, which Crank–Nicolson exceeds*
- [x] Warm-up curve of a multi-material part: CalculiX parity 1e-3 at every output time, both converged in time.
      *8.4e-4 of the range at 5 s, at most 5.5e-5 from 20 s on; error in time at most 1e-5 and 6e-5*

## 4. Interface conductance and radiation

Zero-thickness interface elements on duplicated nodes of a named internal surface; radiation to ambient; Newton
iteration with convergence report; both steady and transient. Linear response at the converged state, per unit load.

- [x] Two-layer wall with conductance: exact temperature jump. *Error below 1e-11 of the temperature difference*
- [x] Two-layer wall exact to 1e-8 for h_c ℓ / k from 1e-3 to 1e6 (ℓ: element size); zero conductance insulates. *1e-11 of the temperature
      difference, 1.2e-10 of the heat, for differences from 0.01 to 100 K*
- [x] NAFEMS T2 within 0.01 K of the exact 927.008 K. *3.9e-4 K, the rounding of the value given*
- [x] Newton converges quadratically on a radiating block; heat balance closes. *Order 1.94 to 2.04; imbalance below 1e-9 of the flux*
- [x] Radiation: CalculiX parity 1e-4. Interface: within 1e-3 of a CalculiX model with a thin layer of conductivity h_c t,
      a different discretization of the same joint. *Radiation: 5.5e-5 of the range, all from the 3-point rule of CalculiX.
      Interface: 1.2e-4 of the range; the layer thickness accounts for 1.6e-5, the rest
      shrinks with the elements*
- [x] Linear response of a radiating problem agrees with finite differences of the nonlinear solution. *5e-10 of the response*
- [x] Radiation in transient problems: exact cooling curve of a radiating body with order 2 in time; the stored heat equals the heat that entered to 1e-9.
      *Order 2.017 to 2.023 with TR-BDF2, 0.92 to 0.96 with backward Euler; balance within 1e-9. CalculiX: 1.6e-4 of the range after 60 s, below 1e-4 later*

## 5. Thermo-elasticity and supports

Isotropic and orthotropic elasticity with orientation, thermal strain, pressure, traction, nodal force, gravity,
prescribed displacements also along arbitrary directions, 3-2-1 supports, rigid-body-mode detection, reactions, evaluation
of T and u at points of a named surface, area weights of a surface, supports listed in the result. Interfaces of milestone 4 carry
displacement continuity.

- [x] Constant-strain patch test on a distorted mesh; six rigid-body modes give zero force. *Below 1e-12 of the largest value*
- [x] `free_gradient_block`: exact displacement, stress below 1e-8 of `E α ΔT`. *Displacement 2e-12, stress 1e-12*
- [x] Manufactured solution: displacement L2 order 3 (Tet10). *3.01*
- [x] Slender cantilever: Tet10 within 1 % of beam theory; Tet4 locking shown for comparison. *Clamped 0.993 and 0.994 of Timoshenko; Tet4 0.39 and 0.48*
- [x] Bimetallic strip, equal Poisson ratios: mid-length curvature within 0.5 % of Timoshenko's formula (not tip
      deflection, which includes end effects); with suppressed lateral strain, larger by the factor 1 + ν. *Both within 1e-6*
- [x] Hollow cylinder with radial conduction, solved end to end: hoop stress against the exact solution. *0.27 % of `E α ΔT`; orders 2.94 in displacement, 1.90 in stress*
- [x] NAFEMS LE10 (−5.38 MPa, within 3 %) and LE11 (−105 MPa, within 2 %). *−5.37 and −105.5 MPa*
- [x] Orthotropic board and a housing-like part: CalculiX parity 1e-4. *`bonded_board`: T within 1.1e-5 of the range, u within 1.6e-7 of its maximum*
- [x] Each missing support is reported as the right free motion. *3-2-1 supports with each one removed, hinges, guides, screws, parts joined at an edge; directions within 1e-9*
- [x] Area weights sum to the surface area; the rigid motion fitted to a warped face differs by less
      than 1 % between a uniform and a graded mesh. *Sum within 1e-12; translation 0.05 %, rotation 0.32 %; 31 % and 22 % if all nodes count the same*

## 6. Nearly incompressible bonds and stress recovery

Crouzeix-Raviart element selectable per region: face bubbles are global unknowns, so elements touching the region carry them
on shared faces; pressure and cell bubble are condensed. Material input also as (E, bulk modulus), because a rounded ν changes
the answer. Nodal stress recovery per material region.

- [x] No spurious pressure modes, including on the eight-tetrahedra counterexample to the constant-pressure element.
      *Smallest eigenvalue of a pressure 0.188 (0.189 with exact integrals, computed separately); standard Tet10 has ten spurious zeros*
- [x] Pressurized thick cylinder, ν = 0.3 to 0.4999: error bounded independently of ν, same order; standard Tet10 shown
      for comparison. *With 64 cells, stress 2.7e-5 of the pressure at ν = 0.3, 9.0e-5 at 0.49, 1.02e-4 at 0.499 and
      1.03e-4 at 0.4999, order 1.9 for all; standard Tet10 2.0e-2 at 0.4999*
- [x] Global matrix stays symmetric positive definite. *Cholesky succeeds up to K/G = 1e8, also next to steel*
- [x] Thin bonded layer (width 10 x thickness, one element layer): apparent stiffness within 7 % of the converged value at
      ν = 0.499; standard Tet10 is 3.4 times too stiff there. *5.9 %; standard 3.41 times*
- [x] Recovered stress converges faster than raw stress on a smooth manufactured solution. *Order 2.84 to 2.90 against 1.95 to
      2.01 from 3 to 6 cells, 2.65 to 2.70 against 1.94 from 5 to 10, for ν = 0.3 and 0.4999; error 3 to 8 times smaller*

## 7. Performance and release 0.1

Nested dissection ordering, preconditioned CG for conduction, benchmarks, examples, API audit (`rust-api-revision`,
`rust-workspace-review`), embedding guide.

- [x] 200k DoF Tet10 elasticity from mesh to result in under 15 s and 4 GB on an Apple M4 Pro. *5.0 s and 3.8 GB (`just bench`)*
- [x] Assembly speed-up at least 5 on 8 threads. *5.0 to 5.2 with the checks of the model; 0.06 s for 202k
      DoF*
- [x] Ordering fill within 10 % of a prototype on regular meshes: 2.5 GB for a cube with 202k DoF, 1.8 GB for a plate 8:8:1 with
      214k. *2.29 GB, and 1.46 GB for 217k*
- [x] Repeated right-hand sides reuse the factorization. *One factorization for all load cases and equal time steps; 0.11 s per
      further load against 5 s for the first*
- [x] API review findings resolved; crates ready to publish (publishing itself needs the owner). *`just package` builds all three
      from their packed form; CI also with Rust 1.90*

## 8. Multigrid for a million unknowns

Smoothed aggregation with rigid-body modes as a CG preconditioner, block matrices, a two-level step from quadratic to
linear elements.

- [x] 1M DoF elasticity within 16 GB. *5.0 GB for a cube with 1.06M, in a test that also assembles the matrix*
- [x] Iteration count grows by less than 1.5 times from 100k to 1M DoF. *19 to 18 for the cube, 17 to 17 for a plate 8:8:1*
- [x] Converges on the thin plate where block-Jacobi CG fails. *17 iterations with 112k and with 842k DoF. Block-Jacobi CG does converge
      with 112k, but only after 2500*
- [x] Chosen automatically for large elastic models, and available from the command line. *From a predicted factor of 2 GB, or 8 GB with
      nearly incompressible regions*

## 9. Temperature-dependent properties

Conductivity, heat capacity, elasticity and expansion as tables over temperature, linear in between; an error outside a table. Conduction becomes
nonlinear: GMRES applies the exact derivative, with the factorization of its symmetric part as the preconditioner. Heat is stored as enthalpy. Elasticity has one matrix per
temperature field. An expansion table needs its reference temperature.

- [x] Steady slab and cylinder with linear conductivity against Kirchhoff's transformation: within 1e-10 where the elements contain the
      solution, otherwise order 3. *1.4e-15; cylinder 3.03 and 3.01, slab 2.94 and 2.88 with errors of 1e-5 of the range*
- [x] Transient: energy balance within 1e-10; manufactured solution with order 2 in time and 3 in space. *1e-13, and 9.5e-11 after steps of
      5·10⁷ s; orders 2.00 and 3.02*
- [x] Held and free bar with temperature-dependent expansion and modulus: closed form within 1e-10. *1e-13*
- [x] Assembly with all properties as tables: CalculiX parity 1e-4 for T and u. *`cold_start_assembly`: 4.1e-5 and 3.0e-5*
- [x] Constant tables give the results of constant properties; models without tables take no longer than before. *Within 1e-13 K;
      -1.5 % to +0.2 % instructions in four cases on one thread*

## 10. Meshes that do not match

Two named surfaces are tied, bonded or with a conductance, so that parts can be meshed one by one. Mortar coupling with the dependent side eliminated;
matrices stay symmetric positive definite. Ties are declared, never guessed.

- [x] Patch tests across a tilted interface that does not match, constant strain and constant heat flux: within 1e-10. *T 1e-13, u 9e-13 and stress 3e-12, also for fluxes and stresses that vary linearly.*
- [x] Manufactured solution: order 3 in T and u with cells 1:3 and 3:1. *T 3.00 and 3.01 with errors of the field with exact nodal values; u 3.06 and 3.14.*
- [x] The six rigid motions give no force, also across curved faces. *Stress at most 2e-12 E ω; with nearly incompressible elements within 1e-12 K/G.*
- [x] Lens bonded into a cell by a thin, nearly incompressible layer: within 1 % of the matching mesh. *Met if the finer surfaces depend, as the book recommends: 0.85 % and 0.20 % under 10 g, at most 0.06 % when cold. Not met the other way around: 1.2 % and 2.6 % under 10 g.*
- [x] Conductance across a joint that does not match: temperature jump within 1e-10 in one dimension (4e-14 of the range).
- [x] Multigrid needs at most 1.5 times the iterations of the matching mesh. *Met for parts of equal stiffness: 18 to 21 for u, 19 in one piece. Not always met if the stiffer side depends and is 10⁴ times as stiff: 11 to 23 for T and u, up to 1.75 times in 4 of 36 meshes.*

## 11. Radiation between surfaces

Grey, diffuse surfaces in closed or open enclosures, with shadowing. View factors between faces; the exact derivative of the exchange only acts inside GMRES, so that the
factorized matrix stays sparse and symmetric. Steady, transient, and response at an operating point.

- [x] View factors of parallel and perpendicular plates, discs and concentric spheres: closed forms within 1e-3, absolute. *4.3e-5 at most*
- [x] The same with a blocking plate: within 1e-3 of a closed form or a separate integration, confirmed by ray casting. *4.2e-4 at most, mostly from polygons instead of circles*
- [x] Sums of a closed enclosure within 1e-3 for every face, reciprocity within 1e-12. *8.0e-4 at most with exact coordinates, and below 1e-3 in 189 cases with rounded ones; reciprocity exact by construction*
- [x] Heat flow between concentric spheres and through a radiation shield: closed form within 0.5 %. *0.36 % and 0.01 %; the facets of curved faces have less area than the sphere*
- [x] Closed cavity against CalculiX, with a tolerance derived from its approximate view factors before comparing. *8.4e-4 of the range, limit 1e-3; 6e-7 against a separate program with exact factors*
- [x] 10 000 faces in under 30 s and 4 GB on an Apple M4 Pro. *19 s on a loaded computer, 0.4 GB for the factors (`just bench`); curved faces count as four*

## 12. Inertia relief

Parts without supports: inertia balances the loads, and the displacement is relative to the mean motion of the mass. A mode of its own, never a silent
reaction to missing supports.

- [x] Accelerated rod and disc spinning up: closed form within 1e-10, or with the expected order. *Rod 1.1e-13, and 3.7e-11 at a Poisson's ratio of 0.4999; ring with orders 3.0 in u, 1.9 in stress and 4.0 in the acceleration*
- [x] The choice of temporary conditions changes nothing beyond 1e-10. *2e-12 with other numbers, position and orientation*
- [x] Free heated part: same stress as with 3-2-1 supports. *6e-13*
- [x] Unsymmetric part: parity 1e-4 with CalculiX, which gets the inertia forces from a separate program. *5.4e-8*

## 13. Python package

Pure-Python front with a thin native module (PyO3, maturin), NumPy arrays, one description of a problem shared with the problem file, complete type annotations.

- [x] Same results as Rust for all CalculiX cases, within rounding: ten cases, within 1e-9 of the largest value.
- [x] No finding from `ruff`, strict `mypy`, strict `pyright` and `stubtest`, also in a small project that uses the package: `tests/sample`, checked in CI against the installed wheel.
- [x] The installed wheel works on Linux, macOS and Windows with the oldest and newest supported Python: 3.11 with NumPy 1.26, 3.15, and free-threaded 3.14 and 3.15, on x86-64 and, except for Windows, ARM.
- [x] At most 5 % more time than Rust with 200k unknowns. Measured with 261k, from files to files: 1.9 % more time, 2.6 % more cycles and 0.4 % more instructions in one thread, no measurable difference in four.
- [x] Three tasks solved from the documentation alone by someone who has not seen the code: an agent got all three right, and what it stumbled over was fixed.

## 14. Demo in the browser

A page in the book with the glued circuit board in 3D and sliders for loads and materials. Everything is calculated in the browser.

- [x] Same temperature and displacement as the native library, within 1e-9. Measured in Node for three settings: 6e-15 of the temperature range and 1.1e-12 of the largest displacement.
- [x] New result within 1 s after a slider moves; download below 3 MB. Measured in Chromium with software rendering: 0.3 to 0.9 s from the movement to the new picture; the published page loads 1.4 MB.
- [x] Usable on a phone, with the keyboard, and in light and dark mode. Checked in Chromium at 375 and 1280 pixels; the arrow keys move the picture and sliders, not the pages of the book.

## 15. Joints that give way

A named internal surface where the mesh is split gets a stiffness per area, normal and tangential to the face: soft glue, or parts that slide on each other. The traction
is proportional to the relative displacement, so the problem stays linear: a joint neither opens nor has friction. Surfaces without an entry stay bonded.

- [x] Uniform tension and shear across a tilted joint: exact jump within 1e-10 of the largest displacement for $k h/E$ from 1e-3 to 1e3, and 1e-8 up to 1e6 (h: element size). Measured: 7e-12 and 1.2e-10.
- [x] Sphere in a shell with a joint between them, under pressure (normal) and under torsion (tangential): closed form, with orders 3 in u for Tet10 and 2 for Tet4. Measured: 2.97 to 3.04 and 1.92 to 1.94.
- [x] All six rigid motions of the whole body give no force, also with a curved joint. Below 1e-10 of k A u.
- [x] Without tangential stiffness, a part on one flat face is reported as free to slide and turn, before the factorization. Three perpendicular faces hold it.
- [x] Models without joints give bit for bit the same displacement as before. All result files of the 10 cases without joints are identical to those of 0.4.0.
- [x] Parity 1e-4 with CalculiX for a heated assembly whose joint has both stiffnesses. Measured: 4.9e-7 in T and 4.1e-8 in u.
- [x] A thin layer of soft glue with elements of its own: the joint with the stiffnesses of the layer agrees within an error that falls in proportion to the thickness. Measured: 2.4, 1.3 and 0.6 % for 0.8, 0.4 and 0.2 mm, orders 0.94 and 0.96.
- [x] The same problem gives the same result from a problem file, Rust and Python. Each agrees with the same CalculiX reference within 1e-4.

## 16. Free motions on curved seats

The facets of a mesh seem to hold a shaft in its bearings or a ball in its socket. Without tangential stiffness, such parts are reported like those on flat seats. What the mesh cannot show is refused.

- [x] Shaft in one or two bearings with 12 to 48 elements around it, regular and irregular, linear and quadratic: turn and slide are reported, and only the turn with a stop at the end. Ball in a socket: three rotations through its centre.
- [x] Long pin in a blind hole: only the turn. Cone: only the turn, from 48 linear or 12 quadratic elements around it.
- [x] Seats of which the mesh shows little: pads that are one element wide, divided chords, a ball in a ring of one row, a lens on a sphere of 1000 times its size.
- [x] Cones, threads and bodies of revolution in 144 regular quadratic meshes, with middle nodes placed in two ways: the free motion is reported in all.
- [x] Nut on a screw thread, and a journal with a fillet and a shoulder, linear and quadratic: the free motion is reported in all regular meshes.
- [x] Random irregular shafts and balls on random pads: at most one free motion in 1000 cases is accepted. Measured: 3 of 38 581, all balls with a pad of a single element's width; none in the 1454 cases that run with the tests.
- [x] Flat seats hold as before, if they meet at 55 degrees or more: three faces at right angles, a hexagonal key, grooves with flanks of 30 and 45 degrees.
- [x] A chain of 100 loose parts on curved seats is checked in less than a second, and parts that hold each other in turn do not count towards the limit of 500.
