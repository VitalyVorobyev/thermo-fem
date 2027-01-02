// Aluminium bracket with a steel boss, bonded: neighbours share the nodes of their interface. Nothing is symmetric.
// Units: metres.
//   plate     40 x 28 x 6 mm, one corner at the origin
//   upright    6 x 18 x 24 mm, on the plate at x = 0 and y = 0
//   boss      10 x 8 x 10 mm, on the plate, 2 mm from its sides at x = 40 mm and y = 28 mm
SetFactory("OpenCASCADE");
L = 0.04; W = 0.028; H = 0.006; T = 0.03; e = 1e-6;
Box(1) = {0, 0, 0, L, W, H};
Box(2) = {0, 0, H, 0.006, 0.018, T - H};
Box(3) = {0.028, 0.018, H, 0.01, 0.008, 0.01};
BooleanUnion(4) = { Volume{1}; Delete; }{ Volume{2}; Delete; };
BooleanFragments{ Volume{4}; Delete; }{ Volume{3}; Delete; }
Physical Volume("boss") = Volume In BoundingBox{0.028 - e, 0.018 - e, H - e, 0.038 + e, 0.026 + e, 0.016 + e};
Physical Volume("bracket") = Volume In BoundingBox{-e, -e, -e, L + e, W + e, T + e};
Physical Volume("bracket") -= Volume In BoundingBox{0.028 - e, 0.018 - e, H - e, 0.038 + e, 0.026 + e, 0.016 + e};
// The end of the upright and the top of the boss.
Physical Surface("lug") = Surface In BoundingBox{-e, -e, T - e, 0.006 + e, 0.018 + e, T + e};
Physical Surface("pad") = Surface In BoundingBox{0.028 - e, 0.018 - e, 0.016 - e, 0.038 + e, 0.026 + e, 0.016 + e};
// A loaded corner, and three that hold the bracket in CalculiX only.
Physical Point("corner") = Point In BoundingBox{L - e, -e, H - e, L + e, e, H + e};
Physical Point("p_fixed") = Point In BoundingBox{-e, -e, -e, e, e, e};
Physical Point("p_guide") = Point In BoundingBox{L - e, -e, -e, L + e, e, e};
Physical Point("p_rest") = Point In BoundingBox{-e, W - e, -e, e, W + e, e};
MeshSize{:} = 0.004;
Mesh.ElementOrder = 2;
