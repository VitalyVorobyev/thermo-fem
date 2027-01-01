// Chip of 20 x 20 x 1 mm on the board of board.geo.
// gmsh -3 -order 2 -format msh41 chip.geo
SetFactory("OpenCASCADE");
Mesh.MeshSizeMin = 0.0035;
Mesh.MeshSizeMax = 0.0035;
Box(1) = {0, 0, 0.002, 0.02, 0.02, 0.001};
Physical Volume("chip") = {1};
Physical Surface("chip_x") = {1, 2};
Physical Surface("chip_y") = {3, 4};
Physical Surface("chip_bottom") = {5};
Physical Surface("chip_top") = {6};
