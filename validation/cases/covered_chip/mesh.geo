// Chip on a board under a lid, which enclose a cavity. All parts share the nodes of their interfaces. Units: metres.
//   board     50 x 40 x 2 mm, one corner at the origin
//   lid       32 x 26 x 10 mm on the board, with walls of 2 mm, so that the cavity has 28 x 22 x 8 mm
//   chip      10 x 8 x 4 mm on the board, off the centre of the cavity
SetFactory("OpenCASCADE");
L = 0.05; W = 0.04; H = 0.002; e = 1e-6;
Box(1) = {0, 0, 0, L, W, H};
Box(2) = {0.008, 0.006, H, 0.032, 0.026, 0.01};
Box(3) = {0.010, 0.008, H, 0.028, 0.022, 0.008};
BooleanDifference(4) = { Volume{2}; Delete; }{ Volume{3}; Delete; };
Box(5) = {0.014, 0.012, H, 0.010, 0.008, 0.004};
BooleanFragments{ Volume{1}; Delete; }{ Volume{4, 5}; Delete; }
Physical Volume("board") = Volume In BoundingBox{-e, -e, -e, L + e, W + e, H + e};
Physical Volume("chip") = Volume In BoundingBox{0.014 - e, 0.012 - e, H - e, 0.024 + e, 0.020 + e, 0.006 + e};
all() = Volume In BoundingBox{-e, -e, H - e, L + e, W + e, 1};
chip() = Volume In BoundingBox{0.014 - e, 0.012 - e, H - e, 0.024 + e, 0.020 + e, 0.006 + e};
all() -= chip();
Physical Volume("lid") = all();
// Inside of the cavity: the parts of the board, the chip and the lid that face it.
under() = Surface In BoundingBox{0.010 - e, 0.008 - e, H - e, 0.038 + e, 0.030 + e, H + e};
foot() = Surface In BoundingBox{0.014 - e, 0.012 - e, H - e, 0.024 + e, 0.020 + e, H + e};
inside() = Surface In BoundingBox{0.010 - e, 0.008 - e, H - e, 0.038 + e, 0.030 + e, 0.010 + e};
body() = Surface In BoundingBox{0.014 - e, 0.012 - e, H - e, 0.024 + e, 0.020 + e, 0.006 + e};
inside() -= under(); inside() -= body();
under() -= foot(); body() -= foot();
Physical Surface("board_inside") = under();
Physical Surface("chip_faces") = body();
Physical Surface("lid_inside") = inside();
Physical Surface("base") = Surface In BoundingBox{-e, -e, -e, L + e, W + e, e};
Physical Surface("lid_top") = Surface In BoundingBox{-e, -e, 0.012 - e, L + e, W + e, 1};
MeshSize{:} = 0.003;
Mesh.ElementOrder = 2;
