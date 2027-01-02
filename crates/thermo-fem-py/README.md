# thermo-fem

Finite elements for heat conduction and thermo-elasticity of precision mechanical and optical assemblies, with the solver in Rust. `pip install thermo-fem` needs Python 3.11 or newer.

```python
import thermo_fem as tf

mesh = tf.read_mesh("block.msh")
aluminium = tf.Material(conductivity=167.0, young=69e9, poisson=0.33, expansion=23.6e-6)
model = tf.Model(
    mesh,
    regions={"housing": aluminium},
    convection={"lid": 15.0},
    supports={"base": tf.FIXED},
    stress_free="20 °C",
)
result = model.solve(tf.LoadCase(ambient={"lid": "35 °C"}, temperature={"base": "20 °C"}))
print(result.temperature.max(), result.displacement)
```

The [book](https://vitalyvorobyev.github.io/thermo-fem/) has the theory, the meaning of every entry and the limits.
