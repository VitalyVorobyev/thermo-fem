# Solving a problem

The command

```text
thermo-fem solve problem.toml --output results
```

reads a problem file and the mesh it names, solves every load case and writes the results. With `--csv` it also writes `nodal.csv`.

## Problem file

The file is written in [TOML](https://toml.io). This example describes a circuit board bonded to an aluminium block:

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

[cases.operation]
ambient = { sink = "15 °C" }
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
| `cases` | One or more load cases. Their names become file names |
| `temperature` | Prescribed temperature of surfaces or node sets. All cases prescribe it for the same names |
| `ambient` | Ambient temperature for every surface in `convection` |
| `flux` | Heat flux through surfaces, positive into the body |
| `source` | Heat released per volume of a region |

Temperatures are numbers in kelvin or texts with a unit, such as `"15 °C"`, `"15 degC"` or `"288.15 K"`. All other values are in SI units.

Regions, surfaces and node sets are the physical groups of the [mesh](capabilities.md#mesh-files). Surfaces without a condition are insulated, but they must
be listed in `unused`. A misspelt name or a forgotten condition is therefore an error, not a wrong result.

## Results

| File | Content |
|---|---|
| `<case>.vtu` | Mesh and temperature `T` in K, for ParaView |
| `report.json` | Per case: lowest and highest temperature, net heat in W into the body through each surface and from each region, and the accuracy of the solution |
| `nodal.csv` | Temperature at every node, all cases in one file. The time of a steady solution is 0 |

Existing files of the same name are replaced. If anything goes wrong, the program prints the reason and ends with exit code 1.
