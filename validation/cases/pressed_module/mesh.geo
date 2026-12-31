// Module pressed on a base through a thin layer that stands for the resistance of the joint.
// Neighbours share the nodes of their interface. Units: metres.
//   base      40 x 30 x 8 mm, one corner at the origin
//   layer     18 x 16 mm, on the base, off its centre
//   module    18 x 16 x 10 mm, on the layer
SetFactory("OpenCASCADE");
L = 0.04; W = 0.03; H = 0.008; T = 0.0001; e = 1e-6;
Box(1) = {0, 0, 0, L, W, H};
Rectangle(100) = {0.016, 0.006, H, 0.018, 0.016};
BooleanFragments{ Volume{1}; Delete; }{ Surface{100}; Delete; }
seat() = Surface In BoundingBox{0.016 - e, 0.006 - e, H - e, 0.034 + e, 0.022 + e, H + e};
// One element through the thickness, so that every face on the base has its counterpart on the module.
layer() = Extrude {0, 0, T} { Surface{seat()}; Layers{1}; };
Extrude {0, 0, 0.01} { Surface{layer(0)}; }
Physical Volume("base") = {1};
Physical Volume("layer") = {layer(1)};
Physical Volume("module") = Volume In BoundingBox{-e, -e, H + T - e, L + e, W + e, 1};
Physical Surface("cold") = Surface In BoundingBox{-e, -e, -e, e, W + e, H + e};
Physical Surface("lit") = Surface In BoundingBox{0.034 - e, -e, H + T - e, 0.034 + e, W + e, 1};
Physical Surface("seat") = {seat()};
MeshSize{:} = 0.005;
MeshSize{PointsOf{Surface{seat()};}} = 0.0025;
Mesh.ElementOrder = 2;
