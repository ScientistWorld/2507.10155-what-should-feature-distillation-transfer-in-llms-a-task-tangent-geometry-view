#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

OUTPUT_DIR="checkpoints/imdb_core"
ORIGINAL_ARGS=("$@")
while [ "$#" -gt 0 ]; do
  case "$1" in
    --output-dir)
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --output-dir=*)
      OUTPUT_DIR="${1#*=}"
      shift
      ;;
    *)
      shift
      ;;
  esac
done

python -m method.flexkd_classification "${ORIGINAL_ARGS[@]}"
scripts/evaluate.sh --predictions-dir "$OUTPUT_DIR/predictions"
