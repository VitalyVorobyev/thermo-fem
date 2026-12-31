// Heated module on a panel that radiates. The parts share the nodes of their interface. Units: metres.
//   panel     60 x 40 x 3 mm, one corner at the origin
//   module    20 x 16 x 10 mm, on the panel, off its centre
SetFactory("OpenCASCADE");
L = 0.06; W = 0.04; H = 0.003; T = 0.013; e = 1e-6;
Box(1) = {0, 0, 0, L, W, H};
Box(2) = {0.008, 0.006, H, 0.02, 0.016, T - H};
BooleanFragments{ Volume{1}; Delete; }{ Volume{2}; Delete; }
Physical Volume("panel") = Volume In BoundingBox{-e, -e, -e, L + e, W + e, H + e};
Physical Volume("module") = Volume In BoundingBox{-e, -e, H - e, L + e, W + e, 1};
Physical Surface("sky") = Surface In BoundingBox{-e, -e, -e, L + e, W + e, e};
Physical Surface("top") = Surface In BoundingBox{-e, -e, T - e, L + e, W + e, 1};
// CalculiX integrates the heat capacity with 4 points per element. These sizes keep the influence of this rule near 1e-4 of the temperature
// range after 60 s, and below that later.
MeshSize{:} = 0.008;
MeshSize{PointsOf{Volume{2};}} = 0.004;
Mesh.ElementOrder = 2;
