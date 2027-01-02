# Capabilities

This page lists what the current version can do. The theory chapters explain the methods the library is designed
around and the reasons for choosing them; a method is available only if it appears here.

| Area | Available |
|---|---|
| Mesh input | Gmsh `.msh` 4.1, ASCII and binary, see [below](#mesh-files) |
| Heat conduction | [Steady](#steady-heat-conduction) or [transient](#transient-heat-conduction) |
| Elasticity | Linear, static, with [mechanical loads and thermal expansion](#elasticity) |
| Result output | VTU files with node and element fields; nodal values as CSV; collections of output times for ParaView, see [below](#result-files) |

You can [try it in the browser](demo.md). All of this is available for problem files on the command line, see [Solving a problem](usage.md), from [Python](python.md), and from Rust, see [Embedding the library](embedding.md).
Before version 1.0, a new minor version can change the interface.

## Mesh files

Meshes consist of linear (Tet4) or quadratic (Tet10) tetrahedra, not both, with coordinates in metres. In Gmsh, save them with
`-format msh41`. Physical groups give the parts of the model their names:

| Physical group | Becomes |
|---|---|
| Volume | Region with one material. Every meshed volume needs exactly one |
| Surface | Surface for boundary conditions, on the boundary or inside the body |
| Curve, point | Set of nodes, for example for supports |

Neighbouring parts must share their nodes, which in Gmsh takes `BooleanFragments` or `Coherence`, or be connected by a [tie](#ties). The mesh is checked when it is read.
Reported with their line, tag or name are:

- inverted, flat or folded elements, also if a curved element folds only between its nodes, and neighbours that overlap at a common face;
- unconnected nodes at the same place;
- volumes without a physical group or without elements, and unnamed or empty groups;
- damaged files.

Two parts that touch or overlap without any common node positions are *not* detected and stay unconnected.

## Steady heat conduction

- Isotropic or orthotropic conductivity per region, orthotropic with any orientation of the material axes. It can [depend on temperature](heat-conduction.md#conductivity-that-depends-on-temperature), as a table that must cover all temperatures of the region.
- Prescribed temperature on surfaces and node sets, heat flux, convection and [radiation to the surroundings](#radiation) on surfaces, heat sources in regions. Values may depend on position.
- Any number of load cases that differ in their values share one factorization of the matrix, if it is solved directly. With radiation or a conductivity that depends on temperature, every case has its own iteration.
- Every result reports the net heat flow of each surface with a condition and each region with a source. The sum is zero up to rounding, which confirms
  the solution of the equations but not the mesh or the input. Between adjacent surfaces with prescribed temperature, the division is approximate.

The system is solved directly with sparse Cholesky factorization, or with conjugate gradients if the factor would need more than 2 GB, which is the case for compact models from about 300 000 nodes ([comparison](linear-solvers.md#conjugate-gradients)). Parts that share faces are perfectly bonded, unless the surface between them has a [conductance](#joints).
Parts that share only an edge or a node should be separated by a gap: heat crossing such a contact depends on the mesh and is not reported. A part that touches a [joint](#joints) only along the edge of the joint is separated from both sides.
A hot and a cold surface cannot share an edge. A part without a prescribed temperature, convection, radiation or a joint to a part that has them is reported by the name of its region before anything is solved. It is
used from Rust or with a [problem file](usage.md) and the program `thermo-fem`. Values that depend on position are available only from Rust.

### Radiation

Surfaces can [radiate to surroundings](heat-conduction.md#radiation-to-the-surroundings) of a given temperature, in addition to convection. The surroundings can have another temperature than the air.
The solution takes a few Newton steps, and the result lists how much each one changed the temperature. If they do not converge, this is an error.

- Emissivity is constant over each surface and does not depend on temperature or wavelength.
- Surfaces can also [exchange radiation with each other](surface-radiation.md), in closed or open enclosures, with reflection and shadows, steady or transient. At most 30 000 faces can see each other. Like all radiation here, it is grey.
- From Rust, the [linear response](heat-conduction.md#linear-response) to a small change of the loads can be calculated at a steady solution.

### Joints

A named surface between two parts can have a [finite conductance](heat-conduction.md#interfaces-with-finite-conductance), steady or transient, constant over the surface. Then the temperature jumps there, and results
have two values at each of its nodes. Several joints can meet or cross, but not share faces. The heat through each joint is reported. Zero conductance separates the parts.

- In a problem file, a joint must lie between two regions. From Rust, a cut inside one region is possible too, but the heat reported for it has no meaning.
- Conductance does not depend on temperature, pressure or time. The faces of both parts must match, as everywhere in the mesh.
- A joint cannot have a heat flux, convection or radiation of its own. A prescribed temperature applies to both sides. If the joint [gives way](thermo-elasticity.md#joints-that-give-way), it cannot have a pressure, a traction or forces on its nodes either.
- Temperatures given as functions of position are the same on both sides, so they cannot describe an initial temperature that jumps at a joint. Initial temperatures by node can.

### Ties

[Two surfaces whose triangles do not match](ties.md) can be tied, so parts can be meshed one by one, each in [a file of its own](usage.md#parts-with-a-mesh-of-their-own). For heat conduction, steady or transient, a tie is perfect or has a conductance. Deformations are always tied perfectly. The heat and the force through each tie are reported.

- Across a flat interface with straight edges, a uniform flux or stress passes exactly, also if the sizes of the elements differ. Round edges cause a small error that vanishes with refinement. The error has the same order as on a matching mesh.
- Ties are always declared. Parts that touch without a tie are an error if nodes coincide, and stay separate otherwise.
- Surfaces may be of different size and up to a tenth of the size of the smaller elements apart, or up to a limit that you set. A dependent surface with too few vertices at a separate contact is refused; exchange the surfaces then. The report and `Tie::mean_difference` show how far both sides of a result differ. Several ties can meet at an edge.
- A tied surface cannot have a pressure, traction, heat flux, convection or radiation, not even on its uncovered part. Divide the surface in the mesh instead.
- Tied parts cannot slide or separate.

## Transient heat conduction

Used from Rust or with a [problem file](usage.md#transient-problems). Everything said about steady conduction applies, and in addition:

- Heat capacity per region. The initial temperature is uniform in problem files. From Rust, it may also depend on position or be given by node, for example to start from a steady result or to continue an earlier run.
- Loads, ambient and prescribed temperatures and those of the surroundings may depend on time, as tables or, from Rust, functions. Film coefficients and emissivities are constant.
- Integration with [TR-BDF2](time-integration.md#tr-bdf2-for-the-heat-equation) and automatic [step sizes](time-integration.md#step-size), which keep the estimated error of each step below a
  tolerance in kelvin and meet given output times exactly. The errors of many steps add up: repeat the calculation with a smaller tolerance to judge the result.
  Short pulses must be given as tables or lie between ends of intervals, otherwise steps can pass over them.
- Alternatively, from Rust only, TR-BDF2 or backward Euler with step sizes you choose for each part of the time axis.
- Each result reports the heat that entered the body through each surface and from each region since the start, and the heat stored. Their difference
  shows the influence of rounding.
- The heat capacity of a region can [depend on temperature](time-integration.md#heat-capacity-that-depends-on-temperature), as a table that must cover all temperatures of the region. A peak describes latent heat.
- A part may be fully insulated.

Loads may jump where two parts of the time axis meet; in a problem file, jumps are found in the tables. Automatic steps are short after a jump. If you choose the steps, take several per time constant of the body: with TR-BDF2, much
[longer steps overshoot](time-integration.md#long-steps-after-a-sudden-change) by 20 % to 30 % of the jump in unfavourable cases before the solution settles. Very short steps can cause
[small overshoots](time-integration.md#steps-can-also-be-too-small) next to a surface whose temperature jumps.

## Elasticity

Used from Rust or with a [problem file](usage.md#deformation), alone or after steady or transient heat conduction. Inertia is neglected. Values that depend on position and temperatures from other sources are available only from Rust.

- Isotropic or orthotropic elasticity per region, orthotropic with any orientation of the material axes. Impossible constants are rejected.
- An [element for nearly incompressible materials](incompressibility.md) such as silicone, per region and with quadratic elements only. Isotropic elasticity can be given by Young's modulus and bulk modulus. Supports of such regions should be surfaces, because a set of nodes [does not hold the faces](incompressibility.md#using-it) between them.
- [Supports](thermo-elasticity.md#supports) on surfaces and node sets in one to three directions at any angle, with zero or given displacement, which may depend on position.
- [Inertia relief](thermo-elasticity.md#inertia-relief) for a body without supports: its inertia balances the loads. The result has its linear and angular acceleration, and the displacement relative to the mean motion of its mass.
- Pressure and traction on surfaces, forces on nodes, volume forces and gravity. Values may depend on position, but not on time.
- [Thermal expansion](thermo-elasticity.md#interpolation-of-the-thermal-strain), isotropic or orthotropic, by an absolute temperature at every node, such as a result of heat conduction on the same mesh. Every region has its own stress-free temperature. On both sides of a [joint](#joints), each part expands with its own temperature.
- Elasticity and expansion can [depend on temperature](thermo-elasticity.md#properties-that-depend-on-temperature), as tables that must cover all temperatures of the region.
- Any number of load cases that differ in loads, temperatures and given displacements share one factorization, unless the elasticity depends on temperature.
- Sparse Cholesky factorization, or conjugate gradients with [multigrid](linear-solvers.md#multigrid) if the factor would need more than 2 GB (8 GB with nearly incompressible regions), which is the case for compact models from about 60 000 nodes: a cube with a million unknowns took 4 s and 5 GB. If a part is held so weakly that rounding could decide
  its displacement, both [report an error](linear-solvers.md).
- Displacement at every node, and a [smooth stress at the nodes](thermo-elasticity.md#stress-recovery) of each region, with its von Mises and principal stresses. Also the stress in the elements: its mean in result files, and the values at four points from Rust.
- Every result reports the force on each support and the resultant of each load. Their sum is zero up to rounding, which [grows](incompressibility.md#using-it) for nearly incompressible materials.
- Parts that share faces are bonded, also where a [joint](#joints) resists heat, unless the surface between them has a [stiffness](thermo-elasticity.md#joints-that-give-way) along its normal and along the face. Its sides then move against each other in proportion to the stress, as in a layer of glue. Without stiffness along the face, they slide without friction. The force through each such joint is reported.
- Supports that leave a part free to move are an error that [names the part and its free motions](thermo-elasticity.md#missing-supports).

Displacement and strain are small.

Use quadratic elements (Tet10). Linear ones are far too stiff in bending: a cantilever 20 times longer than high, with two layers of cells, deflects by less than half of the correct value.

## Values on surfaces

For named surfaces on the boundary or between two regions: from Rust with `thermo_fem::surface::SurfaceView`, and from Python with `result.surface(...)`, which gives values at points, mean values and rigid motions. Where a mesh is split at a joint, each side has its own values.

- Position and normal of the undeformed surface, and any field given at the nodes, such as temperature or displacement, at every point of a face. The additional displacement between the nodes of
  [nearly incompressible](incompressibility.md) elements is not included.
- The [area that belongs to each node](optics.md#surface-deformation), and integration points for fits of higher order.
- Mean value over the area.
- The rigid motion closest to a displacement, weighted by area, and the root mean square of the rest. In a clamped bracket with a heated pad, translation and rotation of the pad agree within 0.4 % between a uniform mesh and one
  whose elements grow by a factor of 10. A fit in which all nodes count the same differs by 31 % in translation and 22 % in rotation.
- The point of the surface closest to a given position, to evaluate fields there. On a strongly curved face with several such points, it is not proven that the closest one is found.

## Result files

**VTU** files hold the mesh and any number of scalar and vector fields in double precision, for ParaView and other programs based on VTK.
They also contain the tags of the mesh file (`node`, `element`) and the number of each element's region (`region`, counted from 0).

**PVD** files list the VTU files of a transient calculation with their times, so that ParaView opens them as one animation.

**CSV** files with one row per node serve to compare results between programs. The columns are
`time,node,x,y,z,T,ux,uy,uz,case,region`, in SI units with absolute temperatures. `node` is the tag in the mesh file, and values that were not
computed stay empty.

## Verified so far

The reference tool chain (Gmsh and CalculiX) that the library will be compared with reproduces the exact solution of
a [freely expanding block](benchmarks.md#freely-expanding-block).

Volumes, surface areas and normals of generated and Gmsh meshes agree with exact geometry to rounding error. On a ball with curved
quadratic elements, volume and area converge with the fourth power of the element size, as theory predicts.

Steady conduction reproduces linear and quadratic temperature fields on distorted meshes to rounding error. With smooth solutions, the error
decreases with the second (Tet4) and third (Tet10) power of the element size. The [NAFEMS case T4](benchmarks.md#thermal-nafems-cases) and a
[comparison with CalculiX](benchmarks.md#two-bonded-materials-with-a-heat-source) are described with the benchmarks.

With radiation, the [NAFEMS case T2](benchmarks.md#thermal-nafems-cases) is met to all digits of its exact value, and a [radiating module](benchmarks.md#module-on-a-radiating-panel) agrees with CalculiX. The orders of convergence are the
same as without radiation, on flat and curved surfaces. The changes in Newton's method decrease quadratically. The linear response agrees with finite differences of the solution to 5·10⁻¹⁰.

Transient conduction reproduces temperatures that are quadratic in time to rounding error with TR-BDF2, and linear ones with backward Euler. The error
decreases with the second and first power of the step size. After a jump of a surface temperature, both methods approach the new state without lasting
oscillation. The [NAFEMS case T3](benchmarks.md#thermal-nafems-cases) is met within 0.5 %.

With radiation, the exact cooling curve of a body in vacuum or in surroundings of another temperature is approached with the same powers of the step size, and a [module that passes from sun to shadow](benchmarks.md#module-that-passes-from-sun-to-shadow) agrees with CalculiX.

Elastic problems reproduce uniform strain on distorted meshes to rounding error, also with tractions, rollers and oblique supports, and Tet10 linear strain too. Displacement converges with the second (Tet4) and third (Tet10) power of the element size, and stress with one
power less. The deflection of a slender cantilever agrees with beam theory within 0.1 % if its end can contract sideways, and within 0.8 % if the end is clamped.
A [circuit board glued to a housing](benchmarks.md#circuit-board-glued-to-a-housing) agrees with CalculiX within 2·10⁻⁷ in displacement.

The element for nearly incompressible materials reproduces linear strain and free thermal expansion to rounding error, also next to standard elements. Displacement and stress converge with the third and second power of the element size for Poisson's ratios up to 0.4999.
In a thick cylinder under pressure, the error in stress at 0.4999 is four times that at 0.3 and stops growing towards ½. That of standard elements is 190 times larger.
A [thin bond](incompressibility.md#locking) with one layer of cells is 6 % too stiff.

[Joints that give way](thermo-elasticity.md#joints-that-give-way) pass uniform stress, bending and torsion to rounding error, on distorted meshes and with stiffnesses from 10⁹ to 10¹⁶ N/m³. For a ball shrunk into a shell, displacement and stress converge as they do for bonded parts, and the pressure between them agrees with the exact one within 0.1 % with quadratic elements.
The slip of two layers that expand differently agrees with the [formula](thermo-elasticity.md#how-much-it-matters) for layers that do not shear within 0.07 % at 10¹⁰ N/m³, and this difference falls in proportion to the stiffness.

Stress recovered at the nodes reproduces quadratic stress (Tet10) and linear stress (Tet4) to rounding error, also at the interface of bonded layers, where each side has its own. For smooth solutions it is [more accurate](thermo-elasticity.md#stress-recovery) than the stress in the elements and approaches the exact one faster, with a power between 2.3 and 3 of the element size for Tet10. Bars with one cell in their section gain nothing, and values within about four elements of the rim of a bond or a re-entrant corner can be several times too large.

VTU files are read back with [meshio](https://github.com/nschloe/meshio), which must return the same coordinates, elements and fields bit for bit.

## Outside the scope

- CAD import and mesh generation. Use [Gmsh](https://gmsh.info) or another mesher.
- Contact with parts that separate, friction, bolt preload, plasticity and large deformation.
- Fluid flow. Convection enters through film coefficients.
- Two-way coupling. Deformation does not change the heat conduction problem.
