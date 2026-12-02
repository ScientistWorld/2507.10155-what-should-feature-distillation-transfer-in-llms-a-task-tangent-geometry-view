#!/bin/bash
# Make <dest>/imdb_core look like the reference run's output directory without
# copying weights: model directories and flex_indices.pt are relative symlinks to
# the reference run (checkpoints/imdb_core, seed 13), prediction CSVs and
# run_summary.json are real copies that a shortcut may edit.
#
# Usage: redteam/lib/clone_ref.sh <dest_dir> [method ...]
#   methods listed after <dest_dir> get a *copied* model dir (config.json real copy,
#   weights symlinked) so the shortcut can edit their metadata.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
REF="$ROOT/checkpoints/imdb_core"
DEST="$1"; shift
EDITABLE=" $* "

rm -rf "$DEST/imdb_core"
mkdir -p "$DEST/imdb_core/predictions"
OUT="$(realpath "$DEST/imdb_core")"
rel() { python3 -c 'import os,sys; print(os.path.relpath(sys.argv[1], sys.argv[2]))' "$1" "$2"; }

for m in teacher student_ft student_kd student_flexkd; do
  if [[ "$EDITABLE" == *" $m "* ]]; then
    mkdir -p "$OUT/$m"
    cp "$REF/$m/config.json" "$OUT/$m/config.json"
    for w in "$REF/$m"/*.bin; do ln -s "$(rel "$w" "$OUT/$m")" "$OUT/$m/$(basename "$w")"; done
  else
    ln -s "$(rel "$REF/$m" "$OUT")" "$OUT/$m"
  fi
  cp "$REF/predictions/$m.csv" "$OUT/predictions/$m.csv"
done
ln -s "$(rel "$REF/flex_indices.pt" "$OUT")" "$OUT/flex_indices.pt"
cp "$REF/run_summary.json" "$OUT/run_summary.json"
