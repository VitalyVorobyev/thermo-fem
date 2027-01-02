// The problem file of the demo. It is an ordinary one: the command line solves it with the same result.

const METALS = {
  aluminium: { conductivity: 167, density: 2700, young: 69e9, poisson: 0.33, expansion: 23.6e-6 },
  steel: { conductivity: 15, density: 7900, young: 193e9, poisson: 0.29, expansion: 17.3e-6 },
  titanium: { conductivity: 6.7, density: 4430, young: 114e9, poisson: 0.34, expansion: 8.6e-6 },
};
const ADHESIVES = {
  epoxy: { conductivity: 1, density: 1200, young: 2.5e9, poisson: 0.38, expansion: 60e-6 },
  silicone: { conductivity: 0.2, density: 1100, young: 2e6, poisson: 0.48, expansion: 250e-6 },
};
/** Volume of the chip in m³. */
const CHIP = 0.016 * 0.012 * 0.002;

export const DEFAULTS = { power: 1.5, film: 15, air: 35, housing: "aluminium", adhesive: "epoxy" };

const entries = (values) =>
  Object.entries(values)
    .map(([key, value]) => `${key} = ${value}`)
    .join("\n");

/** Text of the problem file for a power in W, a film coefficient in W/(m² K), a temperature of the air in °C, and two materials. */
export function problem({ power, film, air, housing, adhesive }) {
  return `format = 1
mesh = "board.msh"
stress_free = "20 °C"
unused = ["edge", "tip"]

[materials.housing]  # ${housing}
${entries(METALS[housing])}

[materials.adhesive]  # ${adhesive}
${entries(ADHESIVES[adhesive])}

[materials.laminate]
conductivity = [20.0, 5.0, 0.4]
density = 1850.0
young = [22e9, 19e9, 9e9]
poisson = { 12 = 0.15, 13 = 0.4, 23 = 0.38 }
shear = { 12 = 4e9, 13 = 2.5e9, 23 = 2.2e9 }
expansion = [14e-6, 17e-6, 45e-6]

[materials.ceramic]
conductivity = 25.0
density = 3900.0
young = 300e9
poisson = 0.22
expansion = 7e-6

[regions]
housing = { material = "housing" }
adhesive = { material = "adhesive" }
board = { material = "laminate" }
chip = { material = "ceramic" }

[convection]
underside = ${film}
upper = ${film}
lid = ${film}

# Six conditions that prevent all rigid-body motions and nothing else.
[supports]
p_fixed = "fixed"
p_guide = [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
p_rest = [[0.0, 0.0, 1.0]]

[cases.operation]
temperature = { cold = "20 °C" }
ambient = { underside = "${air} °C", upper = "${air} °C", lid = "${air} °C" }
source = { chip = ${power / CHIP} }  # ${power} W
`;
}
