// Block 100 x 20 x 20 mm with one corner at the origin. Units: metres.
SetFactory("OpenCASCADE");
L = 0.1; W = 0.02; e = 1e-6;
Box(1) = {0, 0, 0, L, W, W};
Physical Volume("body") = {1};
Physical Surface("cold") = Surface In BoundingBox{-e, -e, -e, e, W + e, W + e};
Physical Surface("hot") = Surface In BoundingBox{L - e, -e, -e, L + e, W + e, W + e};
Physical Point("p_origin") = Point In BoundingBox{-e, -e, -e, e, e, e};
Physical Point("p_y") = Point In BoundingBox{-e, W - e, -e, e, W + e, e};
Physical Point("p_z") = Point In BoundingBox{-e, -e, W - e, e, e, W + e};
MeshSize{:} = 0.01;
Mesh.ElementOrder = 2;
