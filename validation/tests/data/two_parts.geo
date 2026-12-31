// Cover 2 x 1 x 0.5 on a base of two cubes of size 1. Units: metres.
// gmsh two_parts.geo -3 -format msh41 -setnumber Mesh.SaveParametric 1
SetFactory("OpenCASCADE");
e = 1e-3;
Box(1) = {0, 0, 0, 1, 1, 1};
Box(2) = {1, 0, 0, 1, 1, 1};
Box(3) = {0, 0, 1, 2, 1, 0.5};
BooleanFragments{ Volume{1}; Delete; }{ Volume{2, 3}; Delete; }
Physical Volume("base") = {1, 2};
Physical Volume("cover") = {3};
Physical Surface("bottom") = Surface In BoundingBox{-e, -e, -e, 2 + e, 1 + e, e};
Physical Surface("joint") = Surface In BoundingBox{-e, -e, 1 - e, 2 + e, 1 + e, 1 + e};
Physical Curve("edge") = Curve In BoundingBox{-e, -e, -e, 2 + e, e, e};
MeshSize{:} = 0.7;
Mesh.ElementOrder = 2;
