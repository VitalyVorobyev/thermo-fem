# Conventions

Every crate, test and reference case follows these. Convert at the I/O boundary, never inside the library.

## Units

SI only: m, kg, s, N, Pa, W, J, K. Temperatures are **absolute (kelvin)** because radiation needs it. Manifests may
state °C explicitly; `thermo-fem-io` converts.

| Quantity | Symbol | Unit |
|---|---|---|
| Conductivity | k | W/(m K) |
| Density, specific heat | ρ, c_p | kg/m³, J/(kg K) |
| Film coefficient, interface conductance | h, h_c | W/(m² K) |
| Young's / shear modulus | E, G | Pa |
| Joint stiffness, normal and tangential | k_n, k_t | N/m³ |
| Expansion coefficient (secant, from the reference temperature) | α | 1/K |

## Signs

- Heat flux density `q = -k ∇T`. A prescribed boundary flux is **positive into the body**.
- Convection into the body: `h (T_inf - T)`. Radiation into the body: `ε σ (T_inf⁴ - T⁴)`.
- Stress is positive in tension. Pressure is positive when it **pushes on** the surface.
- Surface normals point out of the body.
- Heat and force through a joint are those out of and on the region that comes first in the mesh.
- Thermal strain is `α (T - T₀)`, where `T₀` is the stress-free temperature: one global value, with an optional
  override per material region. The Rust interface takes a value for every region.
- A table of `α` holds secant coefficients from its own reference temperature `T_ref`, which is part of the table. Thermal strain is then `α(T) (T - T_ref) - α(T₀) (T₀ - T_ref)`.
- Tables over temperature are linear between their entries and not continued beyond their ends: a result outside by more than 0.025 % of the absolute temperature is an error.

## Node and face ordering

Internal order is **VTK's**. Corners 0-3 have positive volume: `(x1-x0) × (x2-x0) · (x3-x0) > 0`.

| Tet10 mid-edge node | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|
| Internal, VTK, CalculiX | 0-1 | 1-2 | 0-2 | 0-3 | 1-3 | 2-3 |
| **Gmsh `.msh`** | 0-1 | 1-2 | 0-2 | 0-3 | **2-3** | **1-3** |

Tri6 is the same everywhere: 0-1, 1-2, 0-2. Swapped mid-edge nodes still give a plausible solution, so the reader has a
dedicated test. Gmsh `.inp` export already uses CalculiX order.

| Tetrahedron face | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| CalculiX label and order (right-hand normal points **inward**) | 0-1-2 | 0-3-1 | 1-3-2 | 2-3-0 |
| Internal order (right-hand normal points outward) | 0-2-1 | 0-1-3 | 1-2-3 | 0-3-2 |

## Tensors

- Voigt order **xx, yy, zz, yz, xz, xy** with **engineering** shear strain `γ = 2ε`. CalculiX `.frd` and VTK list shear as
  xy, yz, xz: reorder at the boundary.
- Orthotropic data are given in material axes. The orientation matrix `R` has the material axes as **columns** in
  global coordinates: `v_global = R v_material`. Entries may be rounded to six decimals; larger deviations from a
  rotation are rejected.
- Poisson ratio `ν_ij` is contraction along `j` under stress along `i`, so `ν_ij / E_i = ν_ji / E_j`.

## Degrees of freedom

Displacements are interleaved per node (`3 node + component`), so matrices keep 3×3 blocks. Unknowns on
faces follow after all nodes. Internal indices are
zero-based and contiguous; mesh file tags are kept separately for output and parity.
