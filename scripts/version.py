"""One version for the Python package and the crates that go to crates.io.

    python3 scripts/version.py            # the version, or what doesn't agree
    python3 scripts/version.py 0.11.0     # set it, also in the lock files
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
CRATES = ["matcodec", "dijeng", "brooom", "mpee", "mpee-py"]
PACKAGE = r'(?m)\A((?:.*\n)*?\[(?:package|project)\]\n(?:(?!\[).*\n)*?version = ")([^"]+)'
NEEDS = r'(?m)^((?:matcodec|dijeng|brooom) = \{ version = ")([^"]+)'
LOCKED = r'(name = "(?:' + "|".join(CRATES) + r')"\nversion = ")([^"]+)'

places = [(ROOT / "crates" / c / "Cargo.toml", p) for c in CRATES for p in (PACKAGE, NEEDS)]
places.append((ROOT / "crates/mpee-py/pyproject.toml", PACKAGE))
if len(sys.argv) > 1:
    new = sys.argv[1]
    if not re.fullmatch(r"\d+\.\d+\.\d+", new):
        sys.exit(f"{new}: not a version like 0.11.0")
    locks = subprocess.run(["git", "ls-files", "*Cargo.lock"], cwd=ROOT, capture_output=True, text=True, check=True)
    for path, pattern in places + [(ROOT / lock, LOCKED) for lock in locks.stdout.split()]:
        path.write_text(re.sub(pattern, lambda m: m[1] + new, path.read_text()))

found = {}
for path, pattern in places:
    versions = [m[1] for m in re.findall(pattern, path.read_text())]
    if pattern == PACKAGE and not versions:
        sys.exit(f"{path}: no version")
    for version in versions:
        found.setdefault(version, set()).add(str(path.relative_to(ROOT)))
if len(found) > 1:
    sys.exit("\n".join(f"{v}: {', '.join(sorted(p))}" for v, p in found.items()) + "\nSet one with scripts/version.py VERSION")
print(*found)
