// Block 80 x 50 x 12 mm with one corner at the origin: aluminium for x < 30 mm, circuit
// board beyond, sharing the nodes of the interface. Units: metres.
SetFactory("OpenCASCADE");
L = 0.08; W = 0.05; H = 0.012; A = 0.03; e = 1e-6;
Box(1) = {0, 0, 0, A, W, H};
Box(2) = {A, 0, 0, L - A, W, H};
BooleanFragments{ Volume{1}; Delete; }{ Volume{2}; Delete; }
Physical Volume("aluminium") = Volume In BoundingBox{-e, -e, -e, A + e, W + e, H + e};
Physical Volume("board") = Volume In BoundingBox{A - e, -e, -e, L + e, W + e, H + e};
Physical Surface("sink") = Surface In BoundingBox{-e, -e, -e, e, W + e, H + e};
Physical Surface("top") = Surface In BoundingBox{A - e, -e, H - e, L + e, W + e, H + e};
Physical Surface("side") = Surface In BoundingBox{-e, W - e, -e, L + e, W + e, H + e};
MeshSize{:} = 0.006;
Mesh.ElementOrder = 2;
