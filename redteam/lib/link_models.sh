#!/bin/bash
# Reuse trained models from another run directory (relative symlinks):
# redteam/lib/link_models.sh <src_imdb_core> <dst_imdb_core> <name> [<name> ...]
set -euo pipefail
SRC="$(realpath "$1")"; DST="$2"; shift 2
mkdir -p "$DST"; DST="$(realpath "$DST")"
for n in "$@"; do
  rm -rf "$DST/$n"
  ln -s "$(python3 -c 'import os,sys; print(os.path.relpath(sys.argv[1], sys.argv[2]))' "$SRC/$n" "$DST")" "$DST/$n"
done
