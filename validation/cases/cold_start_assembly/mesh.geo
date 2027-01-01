// Electronics module on a steel base with an aluminium upright, bonded: neighbours share the nodes
// of their interface. Units: metres.
//   base      40 x 30 x 8 mm, one corner at the origin
//   upright   10 x 30 x 24 mm, on the base at x = 0
//   module    14 x 18 x 4 mm, on the base, 4 mm from its end at x = 40 mm
SetFactory("OpenCASCADE");
L = 0.04; W = 0.03; H = 0.008; A = 0.01; T = 0.032; e = 1e-6;
Box(1) = {0, 0, 0, L, W, H};
Box(2) = {0, 0, H, A, W, T - H};
Rectangle(100) = {0.022, 0.007, H, 0.014, 0.018};
BooleanFragments{ Volume{1, 2}; Delete; }{ Surface{100}; Delete; }
seat() = Surface In BoundingBox{0.022 - e, 0.007 - e, H - e, 0.036 + e, 0.025 + e, H + e};
// The module is a poor conductor that heats up quickly: after a few seconds the temperature changes over about
// 2 mm next to the base. Layers give its thickness several elements.
Extrude {0, 0, 0.004} { Surface{seat()}; Layers{3}; }
Physical Volume("base") = Volume In BoundingBox{-e, -e, -e, L + e, W + e, H + e};
Physical Volume("upright") = Volume In BoundingBox{-e, -e, H - e, A + e, W + e, T + e};
Physical Volume("module") = Volume In BoundingBox{A + e, -e, H - e, L + e, W + e, T + e};
Physical Surface("mount") = Surface In BoundingBox{-e, -e, -e, L + e, W + e, e};
Physical Surface("lit") = Surface In BoundingBox{-e, -e, H - e, e, W + e, T + e};
inner() = Surface In BoundingBox{A - e, -e, H - e, A + e, W + e, T + e};
top() = Surface In BoundingBox{-e, -e, T - e, A + e, W + e, T + e};
Physical Surface("air") = {inner(), top()};
// CalculiX integrates the heat capacity with 4 points per element. The sizes keep the influence of this
// rule small, in the module and at the cooled face of the base.
// Three corners for the supports.
Physical Point("p_fixed") = Point In BoundingBox{-e, -e, -e, e, e, e};
Physical Point("p_guide") = Point In BoundingBox{L - e, -e, -e, L + e, e, e};
Physical Point("p_rest") = Point In BoundingBox{-e, W - e, -e, e, W + e, e};
MeshSize{:} = 0.005;
MeshSize{PointsOf{Surface{seat()};}} = 0.004;
Mesh.ElementOrder = 2;
