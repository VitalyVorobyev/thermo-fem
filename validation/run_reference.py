#!/usr/bin/env python3
"""Mesh a case with Gmsh, solve it with CalculiX and write nodal reference data.

Usage: pixi run python run_reference.py CASE... [--update]

Each case directory holds `mesh.geo` and `job.inp`. In `job.inp`:
  *INCLUDE, INPUT=mesh.inp      pulls in nodes, C3D elements and named groups
                                (NSET for every group, ELSET for volumes, NSET Nall)
  @FACES group, X{n}, args...   expands to one line per element face of a surface
                                group, e.g. `@FACES hot, F{n}, 300., 25.` in *FILM
  @INCREMENTS n, period         data line of *HEAT TRANSFER, DIRECT: n equal increments

CalculiX integrates heat conduction with backward Euler, whose error is proportional to the
increment. A case with @INCREMENTS is therefore solved twice, with n and 2n increments in every
step, and the reference is the extrapolation 2 T(2n) - T(n), which removes this error to first
order. This requires that the solution depends linearly on the loads and that they change
abruptly only between steps.

Without --update, CalculiX solves on the committed mesh and the result is compared with
the committed values. With it, the case is meshed again and the reference (mesh.msh and
nodal.csv) is rewritten. Gmsh meshes differ between platforms, so never compare results
from two separately generated meshes.

nodal.csv has one row per output time and node; T or u stay empty if not computed.
"""
import argparse
import concurrent.futures
import csv
import os
import pathlib
import re
import shutil
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
# CalculiX tetrahedron faces as zero-based corner positions.
TET_FACES = [(0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0)]
REPRODUCIBILITY_TOL = 1e-6


def convert_mesh(raw, out):
    """Drop surface elements from a Gmsh .inp file; return {surface: [(element, face)]}."""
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
    faces = {}
    with out.open("w") as f:
        f.write("*NODE, NSET=Nall\n" + "\n".join(nodes) + "\n")
        for etype, block in blocks:
            if etype.startswith("C3D"):
                f.write(f"*ELEMENT, TYPE={etype}\n")
                f.writelines(", ".join(map(str, [e, *c])) + "\n" for e, c in block.items())
        for name, ids in sets.items():
            if all(i in volume for i in ids):
                f.write(f"*ELSET, ELSET={name}\n" + "".join(f"{i},\n" for i in ids))
            else:
                faces[name] = [face_of[frozenset(surface[i][:3])][0] for i in ids]
        f.write("\n".join(nsets) + "\n")
    return faces


def expand_job(src, dst, faces, refine=1):
    """Write the job with all directives expanded and `refine` times the given numbers of increments."""
    lines = []
    for line in src.read_text().splitlines():
        if line.startswith("@FACES"):
            group, rest = line[len("@FACES"):].split(",", 1)
            lines += [f"{e}, {rest.strip().replace('{n}', str(n))}" for e, n in faces[group.strip()]]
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
    faces = convert_mesh(work / "raw.inp", work / "mesh.inp")

    def calculix(refine):
        # Parallel runs need their own directories, because CalculiX also writes files with fixed names.
        directory = work / f"ccx{refine}"
        directory.mkdir()
        shutil.copy(work / "mesh.inp", directory)
        expand_job(src / "job.inp", directory / "job.inp", faces, refine)
        run("ccx", "job", cwd=directory)
        return read_frd(directory / "job.frd")

    if "@INCREMENTS" not in (src / "job.inp").read_text():
        return calculix(1)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        (nodes, coarse), (_, fine) = pool.map(calculix, (1, 2))
    return nodes, extrapolate(coarse, fine)


def write_csv(path, nodes, steps):
    with path.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["time", "node", "x", "y", "z", "T", "ux", "uy", "uz"])
        for time, fields in sorted(steps.items()):
            t, u = fields.get("NDTEMP", {}), fields.get("DISP", {})
            for n, xyz in sorted(nodes.items()):
                values = [*t.get(n, [None]), *u.get(n, [None] * 3)]
                w.writerow([time, n, *map(repr, xyz), *("" if v is None else f"{v:.8e}" for v in values)])


def read_csv(path):
    with path.open() as f:
        return [[float(v) if v else None for v in row] for row in list(csv.reader(f))[1:]]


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
    nodes, steps = solve(case, work, remesh=update)
    write_csv(work / "nodal.csv", nodes, steps)
    if update:
        ref.mkdir(parents=True, exist_ok=True)
        shutil.copy(work / "nodal.csv", ref / "nodal.csv")
        shutil.copy(work / "mesh.msh", ref / "mesh.msh")
        return True, f"{case}: reference updated ({len(nodes)} nodes, {len(steps)} output times)"
    a, b = read_csv(work / "nodal.csv"), read_csv(ref / "nodal.csv")
    # Same times, nodes, coordinates and set of computed fields.
    if [(r[:5], [v is None for v in r]) for r in a] != [(r[:5], [v is None for v in r]) for r in b]:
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
