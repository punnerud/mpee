#!/bin/sh
# Installs the command `mpee`, on Linux and Mac, for you alone (no sudo):
#
#     curl -fsSL https://punnerud.github.io/mpee/install.sh | sh
#
# It fetches the same file as `pip install mpee`, checks its sha256 and unpacks it. Again: the newest version.
# MPEE_VERSION=0.10.0 takes that version. MPEE_HOME and MPEE_BIN are where it goes:
# ~/.local/share/mpee and ~/.local/bin. To remove it: rm -r ~/.local/share/mpee ~/.local/bin/mpee
set -eu

stop() { echo "mpee: $*" >&2; exit 1; }

# In a function, so that nothing runs before all of the script has arrived.
main() {
  home=${MPEE_HOME:-$HOME/.local/share/mpee} bin=${MPEE_BIN:-$HOME/.local/bin}
  command -v curl > /dev/null || stop "needs curl"
  python=$(command -v python3) || stop "needs Python 3.8 or newer, as python3"
  # Not the python of a virtual environment, which may be deleted.
  python=$("$python" -c 'import sys; print(getattr(sys, "_base_executable", None) or sys.executable if sys.version_info >= (3, 8) else "")')
  [ -n "$python" ] || stop "needs Python 3.8 or newer"
  if [ -e "$bin/mpee" ] && ! grep -q '^# from install.sh' "$bin/mpee" 2> /dev/null; then
    stop "$bin/mpee is there already, and not from this script (pip?). Remove it first"
  fi

  tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT; trap 'exit 1' INT TERM HUP
  curl -fsSL --retry 3 -o "$tmp/release.json" "https://pypi.org/pypi/mpee${MPEE_VERSION:+/$MPEE_VERSION}/json" ||
    stop "no answer from PyPI about ${MPEE_VERSION:-the newest version}"
  chosen=$("$python" - "$tmp/release.json" << 'PY'
import json, platform, re, sys
system, machine = platform.system(), platform.machine().lower()
machine = {"amd64": "x86_64", "arm64": "aarch64"}.get(machine, machine)
wheel = {("Linux", "x86_64"): r"manylinux.*_x86_64", ("Linux", "aarch64"): r"manylinux.*_aarch64",
         ("Darwin", "x86_64"): r"macosx_.*_x86_64", ("Darwin", "aarch64"): r"macosx_.*_arm64"}.get((system, machine))
if not wheel or sys.maxsize < 2**32:
    sys.exit(f"mpee: nothing is built for {system} on {machine}. From source: pip install mpee")
if system == "Linux" and platform.libc_ver()[0] != "glibc":
    sys.exit("mpee: this Linux has no glibc (Alpine?), and nothing is built for it. From source: pip install mpee")
with open(sys.argv[1], encoding="utf-8") as f:
    release = json.load(f)
files = [f for f in release["urls"] if re.search(wheel + r"\.whl$", f["filename"])]
if len(files) != 1:
    sys.exit(f"mpee: {release['info']['version']} has no file for {system} on {machine}")
print(release["info"]["version"], files[0]["url"], files[0]["digests"]["sha256"])
PY
  ) || exit 1
  # shellcheck disable=SC2086
  set -- $chosen
  version=$1 url=$2 sum=$3
  curl -fsSL --retry 3 -o "$tmp/mpee.whl" "$url" || stop "could not fetch $url"
  "$python" - "$tmp/mpee.whl" "$sum" "$tmp/new" << 'PY' || exit 1
import hashlib, sys, zipfile
with open(sys.argv[1], "rb") as f:
    if hashlib.sha256(f.read()).hexdigest() != sys.argv[2]:
        sys.exit("mpee: the file is not the one PyPI describes (sha256)")
zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[3])
PY
  cat > "$tmp/new/run.py" << 'PY'
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mpee.cli import main
sys.exit(main())
PY
  "$python" -IS "$tmp/new/run.py" --help > /dev/null || stop "version $version does not run here. Nothing was changed"

  mkdir -p "$home" "$bin"
  rm -rf "${home:?}/$version"
  cp -R "$tmp/new" "$home/$version"
  quote() { printf "'"; printf %s "$1" | sed "s/'/'\\\\''/g"; printf "'"; }
  { echo '#!/bin/sh'
    echo '# from install.sh of https://github.com/punnerud/mpee'
    echo "exec $(quote "$python") -IS $(quote "$home/$version/run.py") \"\$@\""; } > "$tmp/mpee"
  chmod 755 "$tmp/mpee"
  mv -f "$tmp/mpee" "$bin/mpee"
  for old in "$home"/*; do      # only what this script made
    [ "$old" = "$home/$version" ] || [ ! -f "$old/run.py" ] || rm -rf "$old"
  done

  echo "mpee $version is installed: $bin/mpee"
  case ":$PATH:" in
    *":$bin:"*) ;;
    *) echo "Add it to your PATH, in ~/.profile or ~/.zshrc:  export PATH=\"$bin:\$PATH\"" ;;
  esac
}
main
