"""Writes the licences of all Rust packages in the native module of the Python package.

Wheels contain these packages in compiled form, and their licences ask for a copy of the text.

Usage: python3 scripts/third_party_licences.py TARGET... > FILE
Targets are those of the wheels, such as x86_64-pc-windows-msvc.
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = "thermo-fem-py"
NAMES = ("LICEN", "COPYING", "NOTICE", "UNLICENSE")
MIT = """Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE."""


def linked(target: str) -> dict[str, dict]:
    """Packages that become part of the module, by their id, without those that only run during the build."""
    command = ["cargo", "metadata", "--format-version=1", "--locked", f"--filter-platform={target}"]
    metadata = json.loads(subprocess.run(command, check=True, capture_output=True, encoding="utf-8").stdout)
    packages = {package["id"]: package for package in metadata["packages"]}
    needs = {
        node["id"]: [need["pkg"] for need in node["deps"] if any(kind["kind"] is None for kind in need["dep_kinds"])]
        for node in metadata["resolve"]["nodes"]
    }
    found: dict[str, dict] = {}
    left = [key for key, package in packages.items() if package["name"] == ROOT]
    while left:
        key = left.pop()
        if key not in found:
            found[key] = packages[key]
            left += needs[key]
    return {key: package for key, package in found.items() if package["source"]}


def text(package: dict) -> str:
    """Licence texts that come with a package, or the one that it names."""
    folder = Path(package["manifest_path"]).parent
    files = sorted(file for file in folder.iterdir() if file.is_file() and file.name.upper().startswith(NAMES))
    if files:
        return "\n\n".join(file.read_text(encoding="utf-8").strip() for file in files)
    if "MIT" not in package["license"].replace("/", " ").split():
        sys.exit(f"{package['name']} has no licence text, and its licence is {package['license']}")
    holders = ", ".join(author.split(" <")[0] for author in package["authors"]) or f"authors of {package['name']}"
    return f"Copyright (c) {holders}\n\n{MIT}"


def main() -> None:
    packages = {key: package for target in sys.argv[1:] for key, package in linked(target).items()}
    if not packages:
        sys.exit(__doc__)
    same: dict[str, list[str]] = {f"Copyright (c) The Rust Project Contributors\n\n{MIT}": ["Rust standard library (MIT OR Apache-2.0)"]}
    for package in sorted(packages.values(), key=lambda package: (package["name"], package["version"])):
        name = f"{package['name']} {package['version']} ({package['license']}) {package['repository'] or ''}".strip()
        same.setdefault(text(package), []).append(name)
    sys.stdout.reconfigure(encoding="utf-8")  # Windows has another default
    print("The native module of thermo-fem contains these Rust packages in compiled form.")
    for licence, names in same.items():
        print("\n" + "=" * 100, *names, "-" * 100, licence, sep="\n")


main()
