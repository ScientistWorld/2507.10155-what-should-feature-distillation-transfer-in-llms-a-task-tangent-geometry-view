#!/bin/bash
# Estimated downloads: ~600 MB compressed/model files, ~1.1 GB after extraction.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

mkdir -p data/downloads/models

if [ ! -d data/downloads/aclImdb/train ] || [ ! -d data/downloads/aclImdb/test ]; then
  mkdir -p data/downloads
  curl -L --fail --retry 3 https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz -o data/downloads/aclImdb_v1.tar.gz
  tar -xzf data/downloads/aclImdb_v1.tar.gz -C data/downloads
fi

valid_json_file() {
  [ -s "$1" ] && python -m json.tool "$1" >/dev/null
}

valid_nonempty_file() {
  [ -s "$1" ]
}

download_hf_file() {
  repo="$1"
  file="$2"
  out_dir="$3"
  kind="${4:-file}"
  mkdir -p "$out_dir"
  out_file="$out_dir/$file"

  if [ "$kind" = "json" ]; then
    if valid_json_file "$out_file"; then
      return
    fi
  elif valid_nonempty_file "$out_file"; then
    return
  fi

  rm -f "$out_file"
  curl -L --fail --retry 3 "https://huggingface.co/${repo}/resolve/main/${file}" -o "$out_file"

  if [ "$kind" = "json" ]; then
    valid_json_file "$out_file"
  else
    valid_nonempty_file "$out_file"
  fi
}

download_hf_file bert-base-uncased config.json data/downloads/models/bert-base-uncased json
download_hf_file bert-base-uncased tokenizer_config.json data/downloads/models/bert-base-uncased json
download_hf_file bert-base-uncased vocab.txt data/downloads/models/bert-base-uncased
download_hf_file bert-base-uncased tokenizer.json data/downloads/models/bert-base-uncased json
download_hf_file bert-base-uncased model.safetensors data/downloads/models/bert-base-uncased

download_hf_file google/bert_uncased_L-4_H-256_A-4 config.json data/downloads/models/bert_uncased_L-4_H-256_A-4 json
download_hf_file google/bert_uncased_L-4_H-256_A-4 vocab.txt data/downloads/models/bert_uncased_L-4_H-256_A-4
download_hf_file google/bert_uncased_L-4_H-256_A-4 pytorch_model.bin data/downloads/models/bert_uncased_L-4_H-256_A-4
