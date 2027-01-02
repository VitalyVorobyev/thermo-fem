# Verification

A physics feature is complete when a test with independent expected values covers each of its terms.
Case-writing instructions are in the `verify-physics` skill; benchmark definitions and sources are in the book.

## Error measures

- **Parity, displacement**: `max_i |u_i - v_i| / max_i |v_i|` over nodes, with Euclidean vector norms.
- **Parity, temperature**: `max_i |T_i - S_i| / (max S - min S)`. Dividing by absolute temperature would hide errors.
  In transient cases the range is that of each output time, so that later, larger differences in temperature cannot hide early errors.
  `run_reference.py` instead divides by the range over all output times, because it only looks for rounding.
- **Convergence**: L2 norm over the domain, by quadrature at least two degrees above the element's.

Pointwise relative error is never used: it is meaningless near zero.

## Tolerances

| Test | Tolerance | Reason |
|---|---|---|
| Shape functions, mappings, exact integrals | 1e-12 relative, quadrature rules 1e-14 | Round-off only: nothing is solved |
| Patch tests, exactly representable solutions | 1e-10 relative | Direct solver precision with margin |
| The same with nearly incompressible elements | 1e-12 K/G relative, if above 1e-10 | Rounding errors of the strain, up to 6e-14, become K/G times larger in the pressure, and the condition number grows with K/G too |
| Observed convergence order | within 0.15 of theory | Pre-asymptotic effects on affordable meshes |
| The same at ties, where the parts alone miss this under exact loads | within 0.15 of the parts alone, and at flat interfaces at most 1.2 times their error | The mesh of the parts limits the order, and only the error that the tie adds is tested |
| CalculiX parity, T and u | 1e-4 | Same mesh and element; quadrature and solver differences only |
| CalculiX parity, transient T while gradients are steep | 1e-3 | 4-point heat capacity of CalculiX, see below |
| CalculiX parity, T with radiation in a cavity | 1e-3, and 1e-4 against a separate program | Approximate view factors of CalculiX, see below |
| NAFEMS targets | Per case in the roadmap; against the exact value where the book gives one | Published targets have only 3 digits |
| Solver backward error, `‖f − Kx‖ / (‖K‖ ‖x‖ + ‖f‖)`, maximum norm | 1e-14 | Checked after every solve with a factorization, to detect a broken one, and ends iterations; about 1e-15 is normal. Stages of time steps with tables end instead when GMRES has reduced the residual to 1e-10 of the largest one. Not a statement about accuracy. Not relative to `‖f‖`: errors in the last digit of absolute temperatures alone can exceed 1e-8 when convection is weak (`book/src/linear-solvers.md`) |
| Reference reproducibility | 1e-6 | Single-precision output: about 1.5e-5 K near 300 K |

## Tiers

| Command | Content | When |
|---|---|---|
| `just test` | Unit, patch, small convergence and parity against committed data; under a minute | Every commit |
| `just test-full` | Adds `#[ignore = "slow: ..."]` tests | Before a PR; CI |
| `just package` | Builds the packages from their packed form; nothing is published | When manifests change; CI, also with the oldest supported Rust |
| `just parity` | Re-runs Gmsh and CalculiX, compares with committed data; reads VTU output back with `meshio` | When cases or output change; CI |

## Reference data

`validation/cases/<name>` holds inputs and `validation/reference/<name>` the committed mesh and nodal values, so
tests need no external tools. `nodal.csv` has the columns `time, node, x, y, z, T, ux, uy, uz`; fields not computed
stay empty. With `@SPLIT` in `job.inp`, `case` (empty) and `region` follow, and a node of the joint has one row for each side. Gmsh meshes differ between platforms, so both programs always use the committed mesh. Tool versions are pinned by `validation/pixi.lock`; after changing them, regenerate all
references and explain any difference above the reproducibility tolerance.

CalculiX facts that affect comparisons:
- `*NODE OUTPUT` and `*ELEMENT OUTPUT` are binary single precision; the `FILE` variants are 6-digit ASCII, and one of
  them switches the whole file.
- `C3D10` uses the quadratic temperature for thermal strain, as we do. `C3D10T` ignores mid-edge temperatures: do not use it.
- `*EXPANSION` gives the strain `α(T) (T − ZERO) − α(T0) (T0 − ZERO)` with the initial temperature T0. For a constant α this is `α (T − T0)`, whatever `ZERO`
  is. Initial temperatures belong to nodes, so bonded parts cannot differ in them. For a stress-free temperature per material, `bonded_board` starts at 100 K with
  α = 0 there and a constant α from 200 K on; `ZERO` is then the stress-free temperature. All results must stay above 200 K.
- After a step with displacements, `*FILM`, `*RADIATE` and surface `*DFLUX` are integrated over the displaced faces, also in linear analyses. This was found by
  experiment: as the second step of one run, the second case of `bonded_board` had temperatures wrong by 6.8e-4 of the range, in proportion to the
  displacement. Load cases with displacements need separate runs (`@RUN` in `job.inp`).
- There is no traction on solid faces. `@TRACTION` in `job.inp` writes the equivalent nodal forces: on flat triangles with straight edges, a third of the force on each
  mid-edge node and none on the corners. A volume force is a `GRAV` load divided by the density; several on one element add up if their directions differ.
- In `bonded_board`, the 3 points per face of `*FILM` make 1.07e-5 of the temperature range. Displacement agrees to 1.6e-7. Displacement exceeds the tolerance if any
  modulus or expansion coefficient is wrong by 1 %, but not for ν13 and ν23, whose influence stays just below.
- `*FILM` on C3D10 is integrated with 3 points per face, exact for the total heat flow but not for the film matrix. An exact
  rule gives slightly different temperatures: 2.2e-5 in the parity norm for `two_material_block`, 0.8e-5 with elements of 4 mm instead of 6 mm.
  With the 3-point rule in our code, 2.0e-7 remains. Stronger films (25 and 80 instead of 12 and 40 W/(m² K)) raise it to 6.5e-5, too close to the
  tolerance to leave room for other differences.
- `*RADIATE` uses the same 3 points, (1/6, 1/6), (2/3, 1/6) and (1/6, 2/3). A separate program with this rule agrees with `radiating_module` to 2.2e-7;
  exact integrals of convection and radiation differ by 5.5e-5, and by 2.7e-5 on a mesh with twice as many nodes. `*PHYSICAL CONSTANTS` sets absolute zero and the
  Stefan-Boltzmann constant.
- Newton's method in CalculiX stops at corrections of 1 % of the total change. `radiating_module` sets stricter limits with `*CONTROLS`.
- Residuals below 1e-6 count as zero whatever the unit, and then `*CONTROLS` has no effect. This was found by experiment: in W, `covered_chip` stops after 6 instead of 10 iterations with an error of 1.6e-5 of the range. Its
  input therefore counts heat in µW.
- Radiation in a cavity (`R{n}CR`, `CAVITY=`) uses, like our method, a constant irradiation on each face, but three approximations. A separate program for `covered_chip` has exact view factors and integrals, and can adopt each of them. Parts of the temperature range:

  | Used from CalculiX | Difference from exact |
  |---|---|
  | View factors: seen from the centre of each quarter of a face only; a hidden centre hides the whole triangle | 5.9e-4 |
  | 3 points per face, for radiation and `*FILM` | 1.5e-4 |
  | Radiosity from the fourth power of the mean temperature of a face, not from the mean of the fourth power | 2.6e-4 |
  | All three | 8.4e-4 |

  With all three, the program agrees with CalculiX to 1.3e-7, so nothing else differs. The tolerance of 1e-3 is this 8.4e-4 and 0.9e-4 for errors of 1e-3 in our own view factors: the cavity as a whole changes the temperatures by 9 % of the range.
- Only a file of factors from another program (`*VIEWFACTOR, READ`) is more accurate, and smaller faces help little. With faces of 3, 2 and 1.5 mm, their part is 9.6e-4, 7.5e-4 and 6.3e-4 on a board with half the conductivity. The largest part comes from partly hidden pairs of faces, the smallest from
  neighbours. `A_i F_ij` and `A_j F_ji` also differ, so a closed cavity loses or gains heat: 1.3 % of the exchanged heat in `covered_chip`. A negative temperature of the surroundings scales the sum for each face to 1, which does not restore this balance. Refining CalculiX alone does not show the error, because the
  temperatures at the edges of the chip change more with the mesh.
- The heat capacity of C3D10 is integrated with 4 points (rank 4 of 10). Transient results differ on coarse meshes; refine until
  the difference is below the tolerance. It is largest soon after a sudden load: in `warmup_assembly` 8.1e-4 after 5 s, 4.0e-5 after 20 s and
  1e-5 after 60 s. At 5 s it is 1.3e-3 with 563 elements and 3.8e-4 with 2492 instead of 1537, and
  1.3e-2 on a mesh of 435 elements without layers in the heated module. With both
  CalculiX rules in a separate program, 3.1e-5 remains at 5 s, the error in time of the reference.
- `*HEAT TRANSFER` integrates in time with backward Euler and takes loads at the end of an increment. This was found by experiment: a separate
  backward Euler program with the same increments and quadrature rules agrees to 9e-7, the rounding of the output. Plain results are therefore poor references: 280 increments
  leave an error of 5.9e-3 in `warmup_assembly`. `@INCREMENTS` in `job.inp` makes `run_reference.py` solve twice and extrapolate, which leaves
  at most 6e-5. Loads may jump only between steps and must be smooth within them. The problem
  may be nonlinear: in `orbiting_module`, with radiation, 5.1e-5 of the range remains where backward Euler alone leaves 9.4e-3.
- Extrapolation triples the rounding error of the output. Keep the range over all output times of a case with `@INCREMENTS` near 100 K, so that
  this stays below the reproducibility tolerance.
- Tables over temperature are linear between their entries. Temperatures and displacements of a transient problem need a run for each output time, as in `cold_start_assembly`: `*HEAT TRANSFER` up to shortly before, then
  a short `*STATIC` step, which takes the temperatures from there. `*UNCOUPLED TEMPERATURE-DISPLACEMENT` would add inertia. The first step must request output, with `FREQUENCY=0` if none is wanted, or the mesh is written as text.
- In `cold_start_assembly`, temperatures agree to 4.1e-5 and displacements to 3.0e-5, and to 2.2e-5 and 1.0e-5 with a tenth of the tolerance per step. An orthotropic elasticity must be interpolated by the components of its matrix for this.
- An elastic joint is a contact pair between faces (`TYPE=SURFACE TO SURFACE`) with `PRESSURE-OVERCLOSURE=TIED`. Its pressure is linear in tension and compression, and the stick slope of `*FRICTION` is the
  tangential stiffness, without a limit of friction. The integration over matching flat faces is exact. `*GAP CONDUCTANCE` passes heat through the same pair. A separate program agrees with
  `glued_carrier` to 4.9e-7 in T and 4.1e-8 in u, and 1 % in any property of the joint changes T or u by more than 7e-4.
- CalculiX has no locking-free quadratic tetrahedron, so it is not a reference for nearly incompressible materials. Use exact solutions.
- CalculiX cannot balance loads by inertia. For `free_bracket`, `validation/inertia.py` calculates the accelerations and consistent nodal forces of inertia (`@INERTIA` in `job.inp`), and removes the mean
  motion of the mass from the result. The 3-2-1 supports then carry nothing. A separate program without any supports agrees with this reference to 5.4e-8, the rounding of the output. The limit of 1e-4 notices each
  input: a density that is wrong by 1 % changes the displacement by 3.2e-3, the modulus of the small boss by 1.9e-4, and a mean over the volume instead of the mass by 7.7e-2.
- CalculiX reads at most 20 characters of a number in `*CLOAD`.
