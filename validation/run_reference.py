#!/usr/bin/env python3
"""Mesh a case with Gmsh, solve it with CalculiX and write nodal reference data.

Usage: pixi run python run_reference.py CASE... [--update]

Each case directory holds `mesh.geo` and `job.inp`. In `job.inp`:
  *INCLUDE, INPUT=mesh.inp      pulls in nodes, C3D elements and named groups
                                (NSET for every group, ELSET for volumes, NSET Nall)
  @FACES group, X{n}, args...   expands to one line per element face of a surface
                                group, e.g. `@FACES hot, F{n}, 300., 25.` in *FILM
  @SPLIT group, region          the region gets nodes of its own at this surface group between two regions, for a
                                joint. `@FACES group/region, ...` then gives the faces of the region there, and
                                `@FACES group, ...` those of its neighbour
  @TRACTION group, x, y, z      data lines of *CLOAD: nodal forces of a uniform force per area on
                                a surface group, because CalculiX has no such load on solids
  @INERTIA region, density, ...
                                further lines of the same *CLOAD, after all other loads: the forces of inertia
                                that balance them in a body without supports, see inertia.py. Supports of
                                CalculiX then carry nothing, and the displacement is written without the mean
                                motion of the mass. There must be no other loads
  @INCREMENTS n, period         data line of *HEAT TRANSFER, DIRECT: n equal increments
  @RUN                          solves what follows, up to the next @RUN, in a run of its own, together
                                with everything above the first @RUN. Every run needs other output times

Load cases with displacements need separate runs: CalculiX integrates *FILM, *RADIATE and surface
fluxes over faces displaced by the step before, so a second step would depend on the first.

CalculiX integrates heat conduction with backward Euler, whose error is proportional to the
increment. A case with @INCREMENTS is therefore solved twice, with n and 2n increments in every
step, and the reference is the extrapolation 2 T(2n) - T(n), which removes this error to first
order. This requires that the loads are smooth within steps and change abruptly only between
them.

Without --update, CalculiX solves on the committed mesh and the result is compared with
the committed values. With it, the case is meshed again and the reference (mesh.msh and
nodal.csv) is rewritten. Gmsh meshes differ between platforms, so never compare results
from two separately generated meshes.

nodal.csv has one row per output time and node; T or u stay empty if not computed. With @SPLIT, there
are two more columns, `case`, which is empty, and `region`. A node of the joint has one row for each side,
with the name of its region.
"""
import argparse
import concurrent.futures
import csv
import math
import os
import pathlib
import re
import shutil
import struct
import subprocess
import sys

import inertia

HERE = pathlib.Path(__file__).resolve().parent
# CalculiX tetrahedron faces as zero-based corner positions.
TET_FACES = [(0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0)]
REPRODUCIBILITY_TOL = 1e-6


def traction_weights(triangles, xyz):
    """Return {node: integral of its shape function} over flat quadratic triangles.

    With straight edges, the integral is zero for a corner and a third of the area for a mid-edge node.
    """
    weights = {}
    for corners, middles in ((t[:3], t[3:]) for t in triangles):
        if len(middles) != 3:
            raise ValueError("@TRACTION needs quadratic triangles")
        a, b, c = (xyz[n] for n in corners)
        u, v = ([q - p for p, q in zip(a, x, strict=True)] for x in (b, c))
        length = max(math.hypot(*u), math.hypot(*v))
        for middle, p, q in zip(middles, (a, b, c), (b, c, a), strict=True):
            if math.dist(xyz[middle], [(s + t) / 2 for s, t in zip(p, q, strict=True)]) > 1e-9 * length:
                raise ValueError("@TRACTION needs straight edges")
        normal = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
        for middle in middles:
            weights[middle] = weights.get(middle, 0.0) + math.hypot(*normal) / 6
    return weights


def split_mesh(joint, region, volume, elements, faces, triangles, xyz, members):
    """Give a region nodes of its own at the surface `joint`. Changes all arguments after `volume` and its lists.

    Return {node at the joint: (tag in the mesh file, region)}. The number of a new node is the tag plus the largest tag.
    """
    shift = max(xyz)
    at_joint = {n for triangle in triangles[joint] for n in triangle}
    corners = {frozenset(triangle[:3]) for triangle in triangles[joint]}
    inside = set(elements[region])
    sides = {True: [], False: []}
    for e, conn in volume.items():
        for n, face in enumerate(TET_FACES, start=1):
            if frozenset(conn[i] for i in face) in corners:
                sides[e in inside].append((e, n))
    faces[f"{joint}/{region}"], faces[joint] = sides[True], sides[False]
    owners = {}
    for name, ids in elements.items():
        for n in at_joint & {n for e in ids for n in volume[e]}:
            owners.setdefault(n, set()).add(name)
    others = {name for names in owners.values() for name in names} - {region}
    if len(others) != 1 or any(len(names) != 2 for names in owners.values()):
        raise ValueError(f"@SPLIT: {joint} must lie between {region} and one other region, and no third one may touch it")
    new = {n: n + shift for n in at_joint}
    xyz.update({copy: xyz[n] for n, copy in new.items()})
    for e in inside:
        volume[e][:] = [new.get(n, n) for n in volume[e]]
    for name in triangles.keys() - {joint}:
        for (e, _), triangle in zip(faces[name], triangles[name], strict=True):
            if e in inside:
                triangle[:] = [new.get(n, n) for n in triangle]
        members[name] = sorted({n for triangle in triangles[name] for n in triangle})
    members[region] = [new.get(n, n) for n in members[region]]
    members["Nall"] = sorted(xyz)
    for name in members.keys() - triangles.keys() - elements.keys() - {"Nall"}:
        if at_joint & set(members[name]):
            raise ValueError(f"@SPLIT: {name} is on the joint")
    return {n: (n, *others) for n in at_joint} | {copy: (n, region) for n, copy in new.items()}


def convert_mesh(raw, out, split=None):
    """Drop surface elements from a Gmsh .inp file, and split it at a surface if `split` is the names of it and a region.

    Return {surface: [(element, face)]}, {surface: [nodes of each triangle]}, the coordinates of the nodes,
    {region: [nodes of each element]}, {group: nodes} and the result of split_mesh.
    """
    blocks, sets, nsets, nodes = [], {}, [], []
    kind = None
    for line in raw.read_text().splitlines():
        if line.startswith("**"):
            continue
        if line.startswith("*"):
            opts = dict(re.findall(r"(\w+)\s*=\s*([^,\s]+)", line))
            key = line.split(",")[0].strip().upper()
            kind = key
            if key == "*ELEMENT":
                blocks.append((opts["type"].upper(), {}))
                pending = []
            elif key == "*ELSET":
                sets[opts["ELSET"]] = []
                current = sets[opts["ELSET"]]
            elif key == "*NSET":
                nsets.append(line)
            continue
        if kind == "*NODE":
            nodes.append(line)
        elif kind == "*NSET":
            nsets.append(line)
        elif kind == "*ELSET":
            current += [int(v) for v in line.split(",") if v.strip()]
        elif kind == "*ELEMENT":
            pending += [int(v) for v in line.split(",") if v.strip()]
            if not line.rstrip().endswith(","):
                blocks[-1][1][pending[0]] = pending[1:]
                pending = []
    volume = {e: c for t, b in blocks if t.startswith("C3D") for e, c in b.items()}
    surface = {e: c for t, b in blocks if t.startswith("CPS") for e, c in b.items()}
    face_of = {}
    for e, conn in volume.items():
        for n, corners in enumerate(TET_FACES, start=1):
            face_of.setdefault(frozenset(conn[i] for i in corners), []).append((e, n))
    xyz = {int(n): tuple(map(float, x)) for n, *x in (line.split(",") for line in nodes)}
    members = {}
    for line in nsets:
        if line.startswith("*"):
            current = members.setdefault(re.search(r"NSET\s*=\s*([^,\s]+)", line.split(",", 1)[1])[1], [])
        else:
            current += [int(v) for v in line.split(",") if v.strip()]
    faces, triangles, elements = {}, {}, {}
    for name, ids in sets.items():
        if all(i in volume for i in ids):
            elements[name] = ids
        else:
            faces[name] = [face_of[frozenset(surface[i][:3])][0] for i in ids]
            triangles[name] = [surface[i] for i in ids]
    sides = {}
    if split:
        tags = set(xyz)
        sides = split_mesh(*split, volume, elements, faces, triangles, xyz, members)
        nodes += [f"{n}, " + ", ".join(map(repr, xyz[n])) for n in sorted(xyz.keys() - tags)]
        nsets = []
        for name in members.keys() - {"Nall"}:
            nsets += [f"*NSET,NSET={name}", *(f"{n}," for n in members[name])]
    with out.open("w") as f:
        f.write("*NODE, NSET=Nall\n" + "\n".join(nodes) + "\n")
        for etype, block in blocks:
            if etype.startswith("C3D"):
                f.write(f"*ELEMENT, TYPE={etype}\n")
                f.writelines(", ".join(map(str, [e, *c])) + "\n" for e, c in block.items())
        for name, ids in elements.items():
            f.write(f"*ELSET, ELSET={name}\n" + "".join(f"{i},\n" for i in ids))
        f.write("\n".join(nsets) + "\n")
    regions = {name: [volume[i] for i in ids] for name, ids in elements.items()}
    return faces, triangles, xyz, regions, members, sides


def split_runs(job):
    """Return the text of every run of a job."""
    shared, *runs = re.split(r"^@RUN *\n", job, flags=re.MULTILINE)
    return [shared + run for run in runs] or [shared]


def body_of(line, mesh):
    """Return the mass distribution that an @INERTIA line describes."""
    words = [word.strip() for word in line[len("@INERTIA"):].split(",")]
    densities = dict(zip(words[::2], map(float, words[1::2]), strict=True))
    if densities.keys() != mesh[3].keys():
        raise ValueError("@INERTIA needs the density of every region")
    return inertia.Body(mesh[2], [(mesh[3][name], density) for name, density in densities.items()])


def expand_job(job, dst, mesh, refine=1):
    """Write the job with all directives expanded and `refine` times the given numbers of increments."""
    faces, triangles, xyz, _, members, _ = mesh
    lines = []
    for line in job.splitlines():
        if line.startswith("@FACES"):
            group, rest = line[len("@FACES"):].split(",", 1)
            lines += [f"{e}, {rest.strip().replace('{n}', str(n))}" for e, n in faces[group.strip()]]
        elif line.startswith("@SPLIT"):
            pass  # done by convert_mesh
        elif line.startswith("@TRACTION"):
            group, *traction = line[len("@TRACTION"):].split(",")
            weights = traction_weights(triangles[group.strip()], xyz)
            lines += [f"{n}, {d}, {w * float(t)!r}" for n, w in weights.items() for d, t in enumerate(traction, 1)]
        elif line.startswith("@INERTIA"):
            loads = {}
            start = max(i for i, other in enumerate(lines) if other.upper().startswith("*CLOAD"))
            for load in (other.split(",") for other in lines[start + 1:] if not other.startswith("**")):
                name, direction, force = load[0].strip(), int(load[1]), float(load[2])
                for node in members[name] if name in members else [int(name)]:
                    loads[node, direction] = loads.get((node, direction), 0.0) + force
            forces, linear, angular = inertia.balance(body_of(line, mesh), loads)
            lines.append(f"** a = {linear.tolist()} m/s2, alpha = {angular.tolist()} rad/s2")
            # CalculiX reads at most 20 characters.
            lines += [f"{n}, {d}, {f:.12e}" for n, force in forces.items() for d, f in enumerate(force, 1)]
        elif line.startswith("@INCREMENTS"):
            count, period = line[len("@INCREMENTS"):].split(",")
            lines.append(f"{float(period) / (refine * int(count))!r}, {float(period)!r}")
        else:
            lines.append(line)
    dst.write_text("\n".join(lines) + "\n")


def read_frd(path):
    """Read a binary .frd file into nodes and {time: {field: {node: values}}}."""
    data, pos = path.read_bytes(), 0
    nodes, steps = {}, {}

    def next_line():
        nonlocal pos
        end = data.index(b"\n", pos)
        line, pos = data[pos:end].decode("ascii", "replace"), end + 1
        return line

    def records(count, ncomp, code):
        nonlocal pos
        rec = struct.Struct(f"<i{ncomp}{code}")
        for _ in range(count):
            n, *values = rec.unpack_from(data, pos)
            pos += rec.size
            yield n, values

    while pos < len(data):
        line = next_line()
        if line.startswith("    2C"):
            count, fmt = int(line[24:36]), int(line.split()[-1])
            if fmt not in (2, 3):
                raise ValueError(f"{path}: ASCII output; use *NODE OUTPUT and *ELEMENT OUTPUT")
            nodes = dict(records(count, 3, "f" if fmt == 2 else "d"))
        elif line.startswith("    3C"):
            count, fmt = int(line[24:36]), int(line.split()[-1])
            for _ in range(count):  # element connectivity, not needed
                _, etype, _, _ = struct.unpack_from("<4i", data, pos)
                pos += 16 + 4 * {3: 4, 6: 10}[etype]
        elif line.startswith("  100C"):
            count, fmt = int(line[24:36]), int(line.split()[-1])
            fields = steps.setdefault(float(line[12:24]), {})
        elif line.startswith(" -4"):
            name, ncomp = line[5:13].strip(), int(line[13:18])
            stored = 0
            for _ in range(ncomp):
                stored += not next_line()[5:13].strip().startswith("ALL")
            fields[name] = dict(records(count, stored, "f" if fmt == 2 else "d"))
        elif line.startswith(" 9999"):
            break
    return nodes, steps


def extrapolate(coarse, fine):
    """Remove the first-order error from results with increments of size h and h/2."""
    if [(t, *f) for t, f in coarse.items()] != [(t, *f) for t, f in fine.items()]:
        raise ValueError("output times or fields depend on the increments")
    return {
        time: {
            name: {n: [2 * b - a for a, b in zip(coarse[time][name][n], v, strict=True)] for n, v in values.items()}
            for name, values in fields.items()
        }
        for time, fields in fine.items()
    }


def solve(case, work, remesh):
    src = HERE / "cases" / case
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    env = os.environ | {"OMP_NUM_THREADS": "2"}

    def run(*cmd, cwd=work):
        r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
        (cwd / f"{cmd[0]}.log").write_text(r.stdout + r.stderr)
        if r.returncode or "*ERROR" in r.stdout:
            raise RuntimeError(f"{case}: {cmd[0]} failed\n" + (r.stdout + r.stderr)[-2000:])

    if remesh:
        run("gmsh", "-3", "-format", "msh41", "-o", "mesh.msh", str(src / "mesh.geo"))
    else:
        shutil.copy(HERE / "reference" / case / "mesh.msh", work / "mesh.msh")
    run("gmsh", "mesh.msh", "-save", "-format", "inp", "-setnumber", "Mesh.SaveGroupsOfNodes", "1", "-o", "raw.inp")
    job = (src / "job.inp").read_text()
    split = re.search(r"^@SPLIT *(\w+) *, *(\w+) *$", job, flags=re.MULTILINE)
    mesh = convert_mesh(work / "raw.inp", work / "mesh.inp", split and split.groups())

    def calculix(refine):
        nodes, steps = {}, {}
        for number, text in enumerate(split_runs(job), start=1):
            # Parallel runs need their own directories, because CalculiX also writes files with fixed names.
            directory = work / f"ccx{refine}-{number}"
            directory.mkdir()
            shutil.copy(work / "mesh.inp", directory)
            expand_job(text, directory / "job.inp", mesh, refine)
            run("ccx", "job", cwd=directory)
            nodes, found = read_frd(directory / "job.frd")
            if steps.keys() & found.keys():
                raise ValueError(f"{case}: two runs have the same output time")
            steps |= found
        if directive := re.search(r"^@INERTIA.*$", job, flags=re.MULTILINE):
            body = body_of(directive[0], mesh)
            for fields in steps.values():
                values = body.without_mean_motion(inertia.np.array([fields["DISP"][n] for n in body.tags]))
                fields["DISP"] = dict(zip(body.tags, values.tolist(), strict=True))
        # CalculiX adds a node of its own for every displacement prescribed in the axes of *TRANSFORM.
        return {n: x for n, x in nodes.items() if n in mesh[2]}, steps

    if "@INCREMENTS" not in job:
        return *calculix(1), mesh[5]
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        (nodes, coarse), (_, fine) = pool.map(calculix, (1, 2))
    return nodes, extrapolate(coarse, fine), mesh[5]


def write_csv(path, nodes, steps, sides):
    """`sides` is the result of split_mesh."""
    rows = sorted((*sides.get(n, (n, "")), n) for n in nodes)
    with path.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["time", "node", "x", "y", "z", "T", "ux", "uy", "uz", *(["case", "region"] if sides else [])])
        for time, fields in sorted(steps.items()):
            t, u = fields.get("NDTEMP", {}), fields.get("DISP", {})
            for tag, region, n in rows:
                values = [*t.get(n, [None]), *u.get(n, [None] * 3)]
                values = ["" if v is None else f"{v:.8e}" for v in values]
                w.writerow([time, tag, *map(repr, nodes[n]), *values, *(["", region] if sides else [])])


def read_csv(path):
    """Rows of numbers, with empty fields as None, followed by the region as text if there are any."""
    with path.open() as f:
        return [[*(float(v) if v else None for v in row[:9]), *row[9:]] for row in list(csv.reader(f))[1:]]


def deviation(a, b, cols):
    """Largest nodal difference divided by the largest reference magnitude (or range for T)."""
    ref = [[row[c] for c in cols] for row in b]
    if len(cols) == 1:
        scale = max(r[0] for r in ref) - min(r[0] for r in ref)
    else:
        scale = max(sum(v * v for v in r) ** 0.5 for r in ref)
    diff = max(sum((x[c] - y[c]) ** 2 for c in cols) ** 0.5 for x, y in zip(a, b, strict=True))
    return diff / scale if scale else diff


def process(case, update):
    work, ref = HERE / "out" / case, HERE / "reference" / case
    nodes, steps, sides = solve(case, work, remesh=update)
    write_csv(work / "nodal.csv", nodes, steps, sides)
    if update:
        ref.mkdir(parents=True, exist_ok=True)
        shutil.copy(work / "nodal.csv", ref / "nodal.csv")
        shutil.copy(work / "mesh.msh", ref / "mesh.msh")
        return True, f"{case}: reference updated ({len(nodes)} nodes, {len(steps)} output times)"
    a, b = read_csv(work / "nodal.csv"), read_csv(ref / "nodal.csv")
    # Same times, nodes, coordinates, regions and set of computed fields.
    if [(r[:5], r[9:], [v is None for v in r]) for r in a] != [(r[:5], r[9:], [v is None for v in r]) for r in b]:
        return False, f"{case}: output times, nodes, coordinates or fields differ from the reference"
    dev = {name: deviation(a, b, cols) for name, cols in (("T", [5]), ("u", [6, 7, 8])) if b[0][cols[0]] is not None}
    ok = all(v <= REPRODUCIBILITY_TOL for v in dev.values())
    return ok, f"{case}: {'ok' if ok else 'MISMATCH'} " + " ".join(f"{k}={v:.1e}" for k, v in dev.items())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cases", nargs="*", help="default: every directory in cases/")
    p.add_argument("--update", action="store_true")
    args = p.parse_args()
    cases = args.cases or sorted(d.name for d in (HERE / "cases").iterdir() if d.is_dir())
    failed = False
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        for job in [pool.submit(process, c, args.update) for c in cases]:
            try:
                ok, message = job.result()
            except Exception as e:  # report every case before failing
                ok, message = False, str(e)
            print(message)
            failed |= not ok
    sys.exit(failed)


if __name__ == "__main__":
    main()
