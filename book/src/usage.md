# Solving a problem

The command

```text
thermo-fem solve problem.toml --output results
```

reads a problem file and the mesh it names, solves every load case and writes the results. With `--csv` it also writes `nodal.csv`.

Temperatures and displacements are solved directly as long as that takes less than 2 GB for the factor of the matrix, and iteratively in larger models. For the displacement of models with nearly incompressible regions, the limit is 8 GB. `--solver direct` or `--solver iterative` overrides this choice, and `report.json` names the solver used.
The [direct solver](linear-solvers.md) is faster for thin parts, and for many load cases or time steps if there is enough memory. For deformation, this also applies to large plates of flat elements.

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
| `materials` | Conductivity: one number, or three along the material axes. It can [depend on temperature](#properties-that-depend-on-temperature). Further properties are described with the [deformation](#deformation) and [transient problems](#transient-problems) |
| `regions` | Material of every region of the mesh. `axes` lists the material axes 1, 2 and 3 as unit vectors in global coordinates; without it, they are the global axes |
| `convection` | Film coefficient of surfaces that exchange heat with the surroundings, the same in all cases |
| `radiation` | Emissivity, above 0 and at most 1, of surfaces that [radiate to their surroundings](heat-conduction.md#radiation-to-the-surroundings), the same in all cases. A surface can have convection and radiation |
| `conductance` | [Conductance](heat-conduction.md#interfaces-with-finite-conductance) of surfaces between two parts, the same in all cases. Without it, the parts are perfectly bonded |
| `cases` | One or more load cases. Their names become file names |
| `temperature` | Prescribed temperature of surfaces or node sets. All cases prescribe it for the same names |
| `ambient` | Ambient temperature for every surface in `convection` |
| `surroundings` | Temperature of what every surface in `radiation` radiates to, such as the walls of the room, and of what [open enclosures](#radiation-between-surfaces) see outside |
| `flux` | Heat flux through surfaces, positive into the body |
| `source` | Heat released per volume of a region |
| `transient` | Time axis, see [below](#transient-problems). Without it, the problem is steady |

Temperatures are numbers in kelvin or texts with a unit, such as `"15 °C"`, `"15 degC"` or `"288.15 K"`. All other values are in SI units.

Regions, surfaces and node sets are the physical groups of the [mesh](capabilities.md#mesh-files). Surfaces without a condition are insulated, but they must
be listed in `unused`. A misspelt name or a forgotten condition is therefore an error, not a wrong result.

### Parts with a mesh of their own

Parts can be meshed one by one, each in its own file. They are connected by [ties](ties.md) between surfaces, whose triangles do not have to match:

```toml
mesh = ["board.msh", "chip.msh"]

[ties]
glue = { dependent = "chip_bottom", independent = "board_top" }

[conductance]                   # only if the glue resists the heat
glue = 5000.0                   # W/(m² K)
```

| Entry | Meaning |
|---|---|
| `mesh` | One file or a list. All parts use the same coordinates, and the names of their physical groups must differ |
| `ties` | Name of each tie with its two surfaces. The dependent one should lie entirely on the other one, or have the [smaller elements](ties.md#which-side-depends) |
| `max_gap` | Optional, for one tie: [largest distance](ties.md#integration) in m between faces that belong together. An error asks for it if the library cannot tell a gap from a curve |

Ties also work between parts from one file. Parts that touch without a tie are an error if nodes lie at the same place, and stay separate otherwise. In messages and results, the numbers of nodes and elements of each further file continue after the largest one of the files before.

The program prints the area that each tie covers and the largest gap. Compare the area with what you expect, because faces that are too far apart stay open.

### Radiation between surfaces

Surfaces that see each other exchange radiation in an [enclosure](surface-radiation.md):

```toml
[enclosures.housing]
emissivities = { lid_inside = 0.1, walls = 0.1, chip = 0.9 }

[enclosures.fins]
open = true
emissivities = { fin_sides = 0.85, base = 0.85 }

[cases.operation]
surroundings = { fins = "20 °C" }
```

| Entry | Meaning |
|---|---|
| `enclosures` | Name of each enclosure with its settings |
| `emissivities` | Emissivity, above 0 and at most 1, of every surface that sees another one of the enclosure. A surface belongs to one enclosure at most, and not to `radiation` at the same time. It can have convection |
| `open` | `true` if radiation escapes and comes in from outside. Every load case then gives the temperature there in `surroundings`, under the name of the enclosure. Without the entry, the enclosure is closed, and an opening is an error |

The program prints for every open enclosure how much of the radiation of each surface goes directly to the surroundings. Compare it with what you expect, because a forgotten surface lets radiation pass that it should stop. For a closed one, it prints how accurate the view factors are.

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

### Properties that depend on temperature

Every property except the density can be a table: a list of pairs of temperature and value, linear in between. The value has the same form as without a table.

```toml
[materials.steel]
conductivity = [["-50 °C", 12.9], ["20 °C", 14.8], ["200 °C", 18.3]]    # W/(m K)
density = 8000.0
specific_heat = [[223.15, 440.0], [473.15, 550.0]]                      # J/(kg K)
young = [["-50 °C", 204e9], ["200 °C", 182e9]]                          # Pa
poisson = 0.3
expansion = { reference = "20 °C", table = [["-50 °C", 14.9e-6], ["200 °C", 17.2e-6]] } # 1/K
```

- A table must cover all temperatures of its regions, including the start of a transient problem and `stress_free`. A result outside is an error, because a guess beyond the data would look like a result.
- `expansion` needs the temperature from which its coefficients count, usually 20 °C. This is [not the temperature without stress](thermo-elasticity.md#properties-that-depend-on-temperature). The table holds mean coefficients from there, not the slope at each temperature.
- `young`, `poisson`, `shear` and `bulk` can have different temperatures, or only some of them a table. The elasticity is then known where all of them are. With three values for `young` or with `bulk`, the matrix of the elasticity is linear between the temperatures instead of
  [the constants](thermo-elasticity.md#properties-that-depend-on-temperature). Both hardly differ if the constants change little from one temperature to the next: for a modulus that falls to a tenth, halfway by 5 %.
- If the elasticity depends on temperature, every load case and output time takes a factorization of its own.
- Where a conductivity changes many times over within a few kelvin, the calculation [needs fine elements](heat-conduction.md#conductivity-that-depends-on-temperature).

The values in this example only show the format. Do not use them as material data.

### Deformation

With the section `[supports]`, or with [`inertia_relief`](#bodies-without-supports), the program also calculates how the body deforms by its temperature and by mechanical loads. In a transient problem, it does so at every output time. This shows only what is added:

```toml
stress_free = "20 °C"           # before the first section

[materials.aluminium]
conductivity = 167.0
young = 70e9                    # Pa
poisson = 0.33
expansion = 23e-6               # 1/K
density = 2700.0                # kg/m³, needed for gravity and inertia

[materials.board]
conductivity = [20.0, 5.0, 0.4]
young = [22e9, 19e9, 9e9]       # E1, E2, E3
poisson = { 12 = 0.15, 13 = 0.4, 23 = 0.38 }
shear = { 12 = 4e9, 13 = 2.5e9, 23 = 2.2e9 }
expansion = [14e-6, 17e-6, 45e-6]
density = 1850.0

[regions]
housing = { material = "aluminium" }
board = { material = "board", stress_free = "150 °C" }

[supports]
base = "fixed"
guide = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]

[cases.operation]
temperature = { base = 293.15 }
displacement = { guide = [1e-6, 0.0, 0.0] } # m
pressure = { cover = 1e5 }                  # Pa
traction = { side = [0.0, 1e4, 0.0] }       # Pa
force = { tip = [0.0, 0.0, -1.0] }          # N
body_force = { board = [0.0, -1e3, 0.0] }   # N/m³
gravity = [0.0, 0.0, -9.81]                 # m/s²
```

| Entry | Meaning |
|---|---|
| `young`, `poisson` | Young's modulus and Poisson's ratio: one number each, or the moduli along the three material axes and the ratios for the three pairs of axes |
| `poisson` by pairs | `12` is the contraction along axis 2 under stress along axis 1, so that $\nu_{12} / E_1 = \nu_{21} / E_2$. Data sheets may use the opposite order |
| `shear` | Shear moduli, for the same pairs, only for materials with values by axis |
| `bulk` | Bulk modulus in Pa of an isotropic material, instead of `poisson` |
| `expansion` | Coefficient of thermal expansion: one number, or three along the material axes |
| `stress_free` | Temperature at which there is no thermal stress. A region can have its own |
| `formulation` | Element of a region: `"nearly_incompressible"` for [silicone and similar materials](#nearly-incompressible-materials), otherwise `"standard"` |
| `supports` | Surfaces and node sets that are held, the same in all cases: `"fixed"`, or a list of one to three directions along which they cannot move. They must [prevent every rigid motion](thermo-elasticity.md#supports) |
| `displacement` | Displacement of supports as a vector in global coordinates, which must lie along the directions held. Supports not listed stay at zero |
| `pressure` | Pressure on surfaces. Positive values push on the body |
| `traction` | Force per area on surfaces, in global coordinates |
| `force` | Force on **every single node** of a node set |
| `body_force` | Force per volume of a region |
| `gravity` | Acceleration, which acts on all regions |

Mechanical loads do not depend on time. Axes of a region apply to all properties of its material.

If no material has a conductivity, the problem has no temperature, and the deformation comes from mechanical loads alone.

#### Joints that give way

Parts that share faces are bonded, unless the surface between them has a stiffness under `joints`, such as soft glue or a seat on which a part slides:

```toml
[joints]
glue = { normal = 2e12, tangential = 5e11 } # N/m³

[conductance]                   # needed too if heat is calculated
glue = 5000.0
```

`normal` resists opening and closing, and `tangential`, which may be zero, resists sliding. The chapter on [joints](joints.md) explains which values to use, and that a joint can also pull. All cases share them.

#### Bodies without supports

A body in free flight has `inertia_relief = true` before the first section, and no section `[supports]`. The loads then accelerate it, and its [inertia](thermo-elasticity.md#inertia-relief) balances them. All regions need a `density`, and the parts must be joined, by common faces, ties or joints, so that they cannot move against each other.

```toml
inertia_relief = true

[cases.thrust]
traction = { mount = [0.0, 0.0, 2e4] }      # Pa
```

The displacement is relative to the mean motion of the mass.

#### Nearly incompressible materials

Standard elements are [far too stiff](incompressibility.md) for rubber or silicone. Regions of such materials should use an element of their own. It needs a mesh of quadratic elements, as do all regions then:

```toml
[materials.silicone]
conductivity = 0.2
young = 2e6                     # Pa
bulk = 1e9                      # Pa
expansion = 250e-6              # 1/K

[regions]
bond = { material = "silicone", formulation = "nearly_incompressible" }
```

With a Poisson's ratio of 0.49 or more, also if it follows from `bulk`, an isotropic region must have a `formulation`, so that the choice is not forgotten.

Support faces of such regions by surfaces. A set of nodes, from a curve or point of the mesh, [does not hold the faces](incompressibility.md#using-it) between its nodes.

## Results

| File | Content |
|---|---|
| `<case>.vtu` | Steady: mesh, temperature `T` in K, displacement `u` in m, `stress` and the equivalent stress `von_mises` in Pa, for ParaView. Also the mean stress in each element, `element_stress` and `element_von_mises` |
| `<case>-0001.vtu`, … | Transient: the same for each output time |
| `<case>.pvd` | Transient: list of these files with their times. Open it in ParaView to see all of them as an animation |
| `report.json` | For each enclosure: the number of faces, and the share of the radiation of each surface that reaches no other one. Per case: lowest and highest temperature, heat into the body through each surface and from each region, heat through each joint, and how well the solution satisfies the equations. Steady with radiation: also the largest change of a temperature in each [iteration](heat-conduction.md#radiation-to-the-surroundings), under `corrections`. Transient: these values for each output time, and the number of steps. With supports: under `deformation`, the largest displacement, the forces in N on the body, and for each region the extreme stresses in Pa |
| `nodal.csv` | Temperature and displacement at every node, all cases and output times in one file. The time of a steady solution is 0. A node of a joint has one row for each region it belongs to, with the name in `region` |

Heat through a joint, under `conductance`, is positive if it leaves the part whose region comes first in the mesh file. It stays in the body and does not count in the balance.
For each tie, `ties` has the tied area in m² and the largest gap in m, `heat` has under `ties` the heat from the dependent to the independent side, and `force` the force on the part with the dependent surface.
For each joint that [gives way](joints.md), `force` has under `joints` the force on the part whose region comes first in the mesh file. A joint with the same region on both sides is not listed: give each of the surfaces between three parts in a row its own name.
`tie_difference` is the root mean square of the difference between both sides, in K for the temperature and in m for the deformation. Without a conductance it should be small: above a few percent, [the elements at the tie are too large](ties.md#edges-of-the-tie). The program prints a message if temperatures differ by more than 5 % of their range.

Heat is in W for a steady problem. For a transient one it is the heat in J since time 0, and `stored` is the part that remained in the body.

Under `deformation`, `force` lists the force of every support and the resultant of every load, each as a vector. Their sum `imbalance` is zero up to rounding. Without supports, `force` has the `inertia` of every region, and `acceleration` lists the mass, its centre, and the linear (m/s²) and angular (rad/s²) acceleration.
Under `stress`, each region has its largest equivalent stress `von_mises`, and the smallest and largest of all `principal` stresses, where positive values are tension. They are the extremes of the
[stress recovered at the nodes](thermo-elasticity.md#stress-recovery). Where the exact stress is infinite, such as at re-entrant corners, at the rim of a bond and at point supports, the values depend on the mesh and grow with every refinement. Within about four elements from such an edge, recovered stress can also show peaks that do not exist. Use `element_stress` in the VTU file there, which is not extrapolated, and compare several meshes.

Stress jumps between materials. In VTU files with stress, the nodes between regions therefore occur once for each region, with the same `node` and its own stress.

If anything goes wrong, the program prints the reason and ends with exit code 1.

- Existing files of the same name are replaced; they are removed at the start, also `<case>.vtu` and `<case>.pvd` if the problem was steady before and is transient now, or the reverse. If an earlier run had more output times, its files with higher numbers remain. `<case>.pvd` lists those of the last run.
- A run without `--csv` leaves an existing `nodal.csv` as it is, also one of an earlier run with other results.
- Temperatures and displacements are written as soon as they are known, `report.json` and `<case>.pvd` at the end of each load case.
- A load case that fails keeps the output times it has reached, `report.json` gives the reason under `error`, and the other cases are still solved.
- If the deformation of a load case cannot be calculated, its temperature is still written, in a transient case for all output times.
- If results cannot be written, the calculation ends.
