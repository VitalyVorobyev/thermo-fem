# Verification

A physics feature is complete when a test with independent expected values covers each of its terms.
Case-writing instructions are in the `verify-physics` skill; benchmark definitions and sources are in the book.

## Error measures

- **Parity, displacement**: `max_i |u_i - v_i| / max_i |v_i|` over nodes, with Euclidean vector norms.
- **Parity, temperature**: `max_i |T_i - S_i| / (max S - min S)`. Dividing by absolute temperature would hide errors.
- **Convergence**: L2 norm over the domain, by quadrature at least two degrees above the element's.

Pointwise relative error is never used: it is meaningless near zero.

## Tolerances

| Test | Tolerance | Reason |
|---|---|---|
| Shape functions, mappings, exact integrals | 1e-12 relative, quadrature rules 1e-14 | Round-off only: nothing is solved |
| Patch tests, exactly representable solutions | 1e-10 relative | Direct solver precision with margin |
| Observed convergence order | within 0.15 of theory | Pre-asymptotic effects on affordable meshes |
| CalculiX parity, T and u | 1e-4 | Same mesh and element; quadrature and solver differences only |
| NAFEMS targets | Per case in the roadmap; against the exact value where the book gives one | Published targets have only 3 digits |
| Solver backward error, `‖f − Kx‖ / (‖K‖ ‖x‖ + ‖f‖)`, maximum norm | 1e-14 | Checked after every direct solve to detect a broken factorization; about 1e-15 is normal. Not a statement about accuracy. Not relative to `‖f‖`: errors in the last digit of the temperatures alone can exceed 1e-8 when convection is weak (`book/src/linear-solvers.md`) |
| Reference reproducibility | 1e-6 | Single-precision output: about 1.5e-5 K near 300 K |

## Tiers

| Command | Content | When |
|---|---|---|
| `just test` | Unit, patch, small convergence and parity against committed data; under a minute | Every commit |
| `just test-full` | Adds `#[ignore = "slow: ..."]` tests | Before a PR; CI |
| `just parity` | Re-runs Gmsh and CalculiX, compares with committed data; reads VTU output back with `meshio` | When cases or output change; CI |

## Reference data

`validation/cases/<name>` holds inputs and `validation/reference/<name>` the committed mesh and nodal values, so
tests need no external tools. `nodal.csv` has the columns `time, node, x, y, z, T, ux, uy, uz`; fields not computed
stay empty. Gmsh meshes differ between platforms, so both programs always use the committed mesh. Tool versions are pinned by `validation/pixi.lock`; after changing them, regenerate all
references and explain any difference above the reproducibility tolerance.

CalculiX facts that affect comparisons:
- `*NODE OUTPUT` and `*ELEMENT OUTPUT` are binary single precision; the `FILE` variants are 6-digit ASCII, and one of
  them switches the whole file.
- `C3D10` uses the quadratic temperature for thermal strain, as we do. `C3D10T` ignores mid-edge temperatures: do not use it.
- `*FILM` on C3D10 is integrated with 3 points per face, exact for the total heat flow but not for the film matrix. An exact
  rule gives slightly different temperatures: 2.2e-5 in the parity norm for `two_material_block`, 0.8e-5 with elements of 4 mm instead of 6 mm.
  With the 3-point rule in our code, 2.0e-7 remains. Stronger films (25 and 80 instead of 12 and 40 W/(m² K)) raise it to 6.5e-5, too close to the
  tolerance to leave room for other differences.
- The heat capacity of C3D10 is integrated with 4 points (rank 4 of 10). Transient results differ on coarse meshes; refine until
  the difference is below the tolerance.
- CalculiX has no locking-free quadratic tetrahedron, so it is not a reference for nearly incompressible materials. Use exact solutions.
