# Solving a problem

The command

```text
thermo-fem solve problem.toml --output results
```

reads a problem file and the mesh it names, solves every load case and writes the results. With `--csv` it also writes `nodal.csv`.

## Problem file

The file is written in [TOML](https://toml.io). This example describes a circuit board on an aluminium block with a gasket between them:

```toml
format = 1
mesh = "block.msh"              # relative to this file
unused = ["joint"]              # surfaces and node sets of the mesh without a role

[materials.aluminium]
conductivity = 167.0            # W/(m K)

[materials.board]
conductivity = [20.0, 5.0, 0.4] # along the three material axes

[regions]
housing = { material = "aluminium" }
board = { material = "board", axes = [[0.8, 0.6, 0.0], [-0.6, 0.8, 0.0], [0.0, 0.0, 1.0]] }

[convection]                    # film coefficients in W/(m² K)
sink = 2500.0

[radiation]                     # emissivities
cover = 0.85

[conductance]                   # of joints between parts in W/(m² K)
gasket = 1200.0

[cases.operation]
ambient = { sink = "15 °C" }
surroundings = { cover = "20 °C" }
temperature = { base = 293.15 }
flux = { cover = 100.0 }        # W/m²
source = { board = 6e5 }        # W/m³
```

| Entry | Meaning |
|---|---|
| `format` | Version of the file format, always 1 |
| `materials` | Conductivity: one number, or three along the material axes |
| `regions` | Material of every region of the mesh. `axes` lists the material axes 1, 2 and 3 as unit vectors in global coordinates; without it, they are the global axes |
| `convection` | Film coefficient of surfaces that exchange heat with the surroundings, the same in all cases |
| `radiation` | Emissivity, above 0 and at most 1, of surfaces that [radiate to their surroundings](heat-conduction.md#radiation-to-the-surroundings), the same in all cases. A surface can have convection and radiation |
| `conductance` | [Conductance](heat-conduction.md#interfaces-with-finite-conductance) of surfaces between two parts, the same in all cases. Without it, the parts are perfectly bonded |
| `cases` | One or more load cases. Their names become file names |
| `temperature` | Prescribed temperature of surfaces or node sets. All cases prescribe it for the same names |
| `ambient` | Ambient temperature for every surface in `convection` |
| `surroundings` | Temperature of what every surface in `radiation` radiates to, such as the walls of the room |
| `flux` | Heat flux through surfaces, positive into the body |
| `source` | Heat released per volume of a region |
| `transient` | Time axis, see [below](#transient-problems). Without it, the problem is steady |

Temperatures are numbers in kelvin or texts with a unit, such as `"15 °C"`, `"15 degC"` or `"288.15 K"`. All other values are in SI units.

Regions, surfaces and node sets are the physical groups of the [mesh](capabilities.md#mesh-files). Surfaces without a condition are insulated, but they must
be listed in `unused`. A misspelt name or a forgotten condition is therefore an error, not a wrong result.

### Transient problems

A problem with the section `[transient]` is integrated in time. It needs the density and specific heat of every material. This shows only what is added to a steady problem:

```toml
[transient]
initial = "20 °C"                       # of the whole body
output_times = [60.0, 600.0, 3600.0]    # s
tolerance = 0.01                        # K

[materials.board]
conductivity = [20.0, 5.0, 0.4]
density = 1850.0                        # kg/m³
specific_heat = 1000.0                  # J/(kg K)

[cases.warmup]
source = { board = [[0.0, 0.0], [30.0, 6e5], [900.0, 6e5], [900.0, 2e5]] }
```

| Entry | Meaning |
|---|---|
| `initial` | Temperature at time 0. Prescribed temperatures replace it at once |
| `output_times` | Times of the results, ascending. The first one can be 0, the last one ends the calculation |
| `tolerance` | Largest estimated error of one time step. The [steps](time-integration.md#step-size) follow from it. The errors of many steps add up, so repeat the calculation with a smaller value to judge the result |

Prescribed and ambient temperatures, those of the surroundings, fluxes and sources can be a list of pairs of time and value. Between the pairs the value is linear, before the first and after the last pair it is constant.
Two pairs with the same time make a jump. In the example, the power rises for 30 s, and drops to a third at 900 s.

## Results

| File | Content |
|---|---|
| `<case>.vtu` | Steady: mesh and temperature `T` in K, for ParaView |
| `<case>-0001.vtu`, … | Transient: the same for each output time |
| `<case>.pvd` | Transient: list of these files with their times. Open it in ParaView to see all of them as an animation |
| `report.json` | Per case: lowest and highest temperature, heat into the body through each surface and from each region, heat through each joint, and how well the solution satisfies the equations. Steady with radiation: also the largest change of a temperature in each [iteration](heat-conduction.md#radiation-to-the-surroundings), under `corrections`. Transient: these values for each output time, and the number of steps |
| `nodal.csv` | Temperature at every node, all cases and output times in one file. The time of a steady solution is 0. A node of a joint has one row for each region it belongs to, with the name in `region` |

Heat through a joint, under `conductance`, is positive if it leaves the part whose region comes first in the mesh file. It stays in the body and does not count in the balance.
Heat is in W for a steady problem. For a transient one it is the heat in J since time 0, and `stored` is the part that remained in the body.

If anything goes wrong, the program prints the reason and ends with exit code 1.

- Existing files of the same name are replaced; they are removed at the start, also `<case>.vtu` and `<case>.pvd` if the problem was steady before and is transient now, or the reverse. If an earlier run had more output times, its files with higher numbers remain. `<case>.pvd` lists those of the last run.
- Temperatures are written as soon as they are known, `report.json` and `<case>.pvd` at the end of each load case.
- A load case that fails keeps the output times it has reached, `report.json` gives the reason under `error`, and the other cases are still solved.
- If results cannot be written, the calculation ends.
