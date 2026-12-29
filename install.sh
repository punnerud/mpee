#!/bin/sh
# Installs the command line `mpee` for this user, without root:
#
#     curl -fsSL https://punnerud.github.io/mpee/install.sh | sh
#
# It takes the same file as `pip install mpee` from PyPI, checks its checksum, and puts it in ~/.local/share/mpee, with the
# command in ~/.local/bin. Run it again to upgrade. For Mac, and Linux with glibc; needs curl and Python 3.8 or newer.
#
#     MPEE_VERSION=0.10.0   that version instead of the newest
#     MPEE_PREFIX=/usr/local   somewhere else than ~/.local
#
# To remove it: rm -r ~/.local/share/mpee ~/.local/bin/mpee
set -eu

fail() { echo "mpee: $*" >&2; exit 1; }

# A function, so that nothing runs when only half of this file arrives.
main() {
  prefix=${MPEE_PREFIX:-$HOME/.local}
  case $prefix in /*) ;; *) fail "MPEE_PREFIX has to be a full path, not $prefix" ;; esac
  home=$prefix/share/mpee program=$prefix/bin/mpee
  command -v curl > /dev/null || fail "curl is needed"
  python3 -I -c 'import sys; sys.exit(sys.version_info < (3, 8))' 2> /dev/null || fail "Python 3.8 or newer is needed, as python3"
  # pip puts its own program in the same place.
  if [ -e "$program" ] || [ -L "$program" ]; then
    grep -q "installed by mpee's install.sh" "$program" 2> /dev/null ||
      fail "$program is there already, from something else (pip?). Remove that one first, or set MPEE_PREFIX"
  fi

  mkdir -p "$prefix/share" "$prefix/bin"
  new=$(mktemp -d "$prefix/share/.mpee-XXXXXX")
  trap 'rm -rf "$new"' EXIT
  trap 'exit 1' HUP INT TERM
  curl -fsSL --retry 3 -o "$new/release.json" "https://pypi.org/pypi/mpee/${MPEE_VERSION:+$MPEE_VERSION/}json" ||
    fail "couldn't get the release${MPEE_VERSION:+ $MPEE_VERSION} from PyPI"

  # The file for this Python's kind of machine: its address, checksum and version.
  python3 -I - "$new/release.json" > "$new/chosen" << 'PYTHON' || exit 1
import json, platform, re, sys
machine = {"amd64": "x86_64", "arm64": "aarch64"}.get(platform.machine().lower(), platform.machine().lower())
if sys.maxsize < 2**32:
    sys.exit("mpee: a 64-bit Python is needed")
if sys.platform == "darwin":
    wanted = r"macosx_(\d+)_(\d+)_" + {"aarch64": "arm64"}.get(machine, machine)
    have = platform.mac_ver()[0]
elif sys.platform == "linux":
    wanted = r"manylinux_(\d+)_(\d+)_" + machine
    libc, have = platform.libc_ver()
    if libc != "glibc":
        sys.exit("mpee: there is no ready-made file for Linux without glibc (Alpine). Build it with Rust: pip install mpee")
else:
    sys.exit(f"mpee: there is no ready-made file for {sys.platform}; try pip install mpee")
with open(sys.argv[1]) as file:
    release = json.load(file)
for file in release["urls"]:
    found = re.search(wanted + r"\.whl$", file["filename"])
    if found:
        if tuple(map(int, have.split(".")[:2])) < tuple(map(int, found.groups())):
            sys.exit(f"mpee: this system is too old: {have}, and {'.'.join(found.groups())} is needed")
        print(file["url"], file["digests"]["sha256"], release["info"]["version"])
        break
else:
    sys.exit(f"mpee: {release['info']['version']} has no ready-made file for {sys.platform} on {machine}")
PYTHON
  read -r url sum version < "$new/chosen"

  echo "Getting mpee $version …"
  curl -fsSL --retry 3 -o "$new/mpee.whl" "$url" || fail "couldn't download $url"
  python3 -I - "$new" "$sum" "$home" << 'PYTHON' || exit 1
import hashlib, pathlib, shlex, sys, zipfile
new, wanted, home = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
if hashlib.sha256((new / "mpee.whl").read_bytes()).hexdigest() != wanted:
    sys.exit("mpee: the download is not the file that PyPI describes")
with zipfile.ZipFile(new / "mpee.whl") as wheel:
    wheel.extractall(new / "mpee" / "lib")
(new / "mpee" / "run.py").write_text(
    "import sys\n"
    f"sys.path.insert(0, {home + '/lib'!r})\n"
    "from mpee.cli import main\n"
    "sys.exit(main())\n")
# The Python behind a virtual environment, which may be gone tomorrow. Alone (-IS): mpee needs no other packages.
python = getattr(sys, "_base_executable", None) or sys.executable
(new / "program").write_text(
    "#!/bin/sh\n# installed by mpee's install.sh\n"
    f"exec {shlex.quote(python)} -IS {shlex.quote(home + '/run.py')} \"$@\"\n")
(new / "program").chmod(0o755)
PYTHON
  # Tried before it replaces the one that is there.
  python3 -IS -c 'import sys; sys.path.insert(0, sys.argv[1]); import mpee.cli' "$new/mpee/lib" || fail "it doesn't run on this machine"
  if [ -e "$home" ]; then mv "$home" "$new/old"; fi
  mv "$new/mpee" "$home"
  mv -f "$new/program" "$program"

  echo "mpee $version is installed: $program"
  case :$PATH: in *":$prefix/bin:"*) ;; *) echo "Your shell doesn't look there yet. Add this to its startup file: export PATH=\"$prefix/bin:\$PATH\"" ;; esac
}

main
