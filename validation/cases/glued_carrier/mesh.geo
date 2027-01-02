// Ceramic carrier with a copper block, glued on an aluminium plate. The glue has no elements of its own: both parts share the nodes of the
// surface `glue`, at which the mesh is split. Carrier and block are bonded. Units: metres.
//   plate     50 x 30 x 4 mm, one corner at the origin
//   carrier   28 x 20 x 2.5 mm, on the plate, off its centre
//   block     10 x 8 x 3 mm, on the carrier, off its centre
SetFactory("OpenCASCADE");
L = 0.05; W = 0.03; A = 0.004; B = A + 0.0025; C = B + 0.003; e = 1e-6;
Box(1) = {0, 0, 0, L, W, A};
Box(2) = {0.014, 0.004, A, 0.028, 0.02, B - A};
Box(3) = {0.018, 0.007, B, 0.01, 0.008, C - B};
BooleanFragments{ Volume{1, 2, 3}; Delete; }{}
Physical Volume("plate") = Volume In BoundingBox{-e, -e, -e, L + e, W + e, A + e};
Physical Volume("carrier") = Volume In BoundingBox{-e, -e, A - e, L + e, W + e, B + e};
Physical Volume("block") = Volume In BoundingBox{-e, -e, B - e, L + e, W + e, C + e};
Physical Surface("glue") = Surface In BoundingBox{0.014 - e, 0.004 - e, A - e, 0.042 + e, 0.024 + e, A + e};
// End of the plate that is held at a temperature.
Physical Surface("cold") = Surface In BoundingBox{-e, -e, -e, e, W + e, A + e};
// Three corners for the supports.
Physical Point("p_fixed") = Point In BoundingBox{-e, -e, -e, e, e, e};
Physical Point("p_guide") = Point In BoundingBox{L - e, -e, -e, L + e, e, e};
Physical Point("p_rest") = Point In BoundingBox{-e, W - e, -e, e, W + e, e};
MeshSize{:} = 0.005;
MeshSize{PointsOf{Volume{2, 3};}} = 0.0025;
Mesh.ElementOrder = 2;
