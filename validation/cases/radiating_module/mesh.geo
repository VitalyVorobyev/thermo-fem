// Heated module on a panel that radiates. The parts share the nodes of their interface. Units: metres.
//   panel     60 x 40 x 3 mm, one corner at the origin
//   module    20 x 16 x 12 mm, on the panel, off its centre
SetFactory("OpenCASCADE");
L = 0.06; W = 0.04; H = 0.003; e = 1e-6;
Box(1) = {0, 0, 0, L, W, H};
Box(2) = {0.008, 0.006, H, 0.02, 0.016, 0.012};
BooleanFragments{ Volume{1}; Delete; }{ Volume{2}; Delete; }
Physical Volume("panel") = Volume In BoundingBox{-e, -e, -e, L + e, W + e, H + e};
Physical Volume("module") = Volume In BoundingBox{-e, -e, H - e, L + e, W + e, 1};
Physical Surface("sky") = Surface In BoundingBox{-e, -e, -e, L + e, W + e, e};
Physical Surface("top") = Surface In BoundingBox{-e, -e, 0.015 - e, L + e, W + e, 1};
// The two sides of the module across x.
Physical Surface("sides") = {Surface In BoundingBox{0.008 - e, -e, H - e, 0.008 + e, W + e, 1},
                             Surface In BoundingBox{0.028 - e, -e, H - e, 0.028 + e, W + e, 1}};
MeshSize{:} = 0.005;
MeshSize{PointsOf{Volume{2};}} = 0.0025;
Mesh.ElementOrder = 2;
