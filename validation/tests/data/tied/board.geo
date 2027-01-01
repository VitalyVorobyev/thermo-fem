// Board of 20 x 20 x 2 mm below the plane z = 2 mm. The chip has a mesh of its own, see chip.geo.
// gmsh -3 -order 2 -format msh41 board.geo
SetFactory("OpenCASCADE");
Mesh.MeshSizeMin = 0.005;
Mesh.MeshSizeMax = 0.005;
Box(1) = {0, 0, 0, 0.02, 0.02, 0.002};
Physical Volume("board") = {1};
Physical Surface("board_x") = {1, 2};
Physical Surface("board_y") = {3, 4};
Physical Surface("board_bottom") = {5};
Physical Surface("board_top") = {6};
