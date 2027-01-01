// Circuit board with a chip, glued to the two rails of a housing-like part. All parts share the nodes of their interfaces. Units: metres.
//   housing   floor 60 x 40 x 4 mm with one corner at the origin; rails 6 mm high along y, 8 mm wide at x = 0 and 10 mm wide at x = 60 mm
//   adhesive  0.8 mm on both rails
//   board     66 x 40 x 1.6 mm, overhangs the housing by 6 mm
//   chip      16 x 12 x 2 mm, on the board, off its centre
SetFactory("OpenCASCADE");
L = 0.06; W = 0.04; F = 0.004; H = 0.01; A = H + 0.0008; B = A + 0.0016; C = B + 0.002; O = 0.066; e = 1e-6;
Box(1) = {0, 0, 0, L, W, F};
Box(2) = {0, 0, F, 0.008, W, H - F};
Box(3) = {0.05, 0, F, 0.01, W, H - F};
BooleanUnion(4) = { Volume{1}; Delete; }{ Volume{2, 3}; Delete; };
Box(5) = {0, 0, H, 0.008, W, A - H};
Box(6) = {0.05, 0, H, 0.01, W, A - H};
Box(7) = {0, 0, A, O, W, B - A};
Box(8) = {0.022, 0.01, B, 0.016, 0.012, C - B};
BooleanFragments{ Volume{4, 5, 6, 7, 8}; Delete; }{}
Physical Volume("housing") = Volume In BoundingBox{-e, -e, -e, L + e, W + e, H + e};
Physical Volume("adhesive") = Volume In BoundingBox{-e, -e, H - e, L + e, W + e, A + e};
Physical Volume("board") = Volume In BoundingBox{-e, -e, A - e, O + e, W + e, B + e};
Physical Volume("chip") = Volume In BoundingBox{-e, -e, B - e, O + e, W + e, C + e};
// End of the housing that is held at a temperature, and its underside.
Physical Surface("cold") = Surface In BoundingBox{-e, -e, -e, e, W + e, H + e};
Physical Surface("underside") = Surface In BoundingBox{-e, -e, -e, L + e, W + e, e};
// Top of the chip, and that of the board around it.
Physical Surface("lid") = Surface In BoundingBox{-e, -e, C - e, O + e, W + e, C + e};
covered() = Surface In BoundingBox{0.022 - e, 0.01 - e, B - e, 0.038 + e, 0.022 + e, B + e};
upper() = Surface In BoundingBox{-e, -e, B - e, O + e, W + e, B + e};
upper() -= covered();
Physical Surface("upper") = upper();
// Overhanging end of the board.
Physical Surface("edge") = Surface In BoundingBox{O - e, -e, A - e, O + e, W + e, B + e};
// Supports at three corners of the underside, and the corner of the overhanging board.
Physical Point("p_fixed") = Point In BoundingBox{-e, -e, -e, e, e, e};
Physical Point("p_guide") = Point In BoundingBox{L - e, -e, -e, L + e, e, e};
Physical Point("p_rest") = Point In BoundingBox{-e, W - e, -e, e, W + e, e};
Physical Point("tip") = Point In BoundingBox{O - e, -e, B - e, O + e, e, B + e};
MeshSize{:} = 0.006;
MeshSize{PointsOf{Volume{5, 6, 7};}} = 0.0045;
MeshSize{PointsOf{Volume{8};}} = 0.003;
Mesh.ElementOrder = 2;
