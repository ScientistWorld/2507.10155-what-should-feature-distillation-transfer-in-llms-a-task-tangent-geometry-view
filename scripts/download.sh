#!/bin/bash
# Fetch everything the gym needs into data/downloads/ (idempotent).
#   - IMDB (Maas et al., 2011): only the 25,000 labelled TRAINING reviews are
#     kept. The archive also holds the official test split; it is not extracted
#     and the archive is deleted, because the test reviews and their labels live
#     only with the hidden-test evaluator (eval/test/).
#   - bert-base-uncased (teacher init and tokenizer) and
#     huawei-noah/TinyBERT_General_4L_312D (student init) from Hugging Face.
# About 84 MB (IMDB archive) + 440 MB + 63 MB downloaded.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

mkdir -p data/downloads/models

if [ ! -d data/downloads/aclImdb/train/pos ] || [ ! -d data/downloads/aclImdb/train/neg ]; then
  curl -L --fail --retry 3 https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz -o data/downloads/aclImdb_v1.tar.gz
  tar -xzf data/downloads/aclImdb_v1.tar.gz -C data/downloads \
    aclImdb/README aclImdb/imdb.vocab \
    aclImdb/train/pos aclImdb/train/neg aclImdb/train/urls_pos.txt aclImdb/train/urls_neg.txt
  rm -f data/downloads/aclImdb_v1.tar.gz
fi
rm -rf data/downloads/aclImdb/test

valid_json_file() {
  [ -s "$1" ] && python -m json.tool "$1" >/dev/null
}

download_hf_file() {
  repo="$1"; file="$2"; out_dir="$3"; kind="${4:-file}"
  mkdir -p "$out_dir"
  out_file="$out_dir/$file"
  if [ "$kind" = "json" ]; then
    valid_json_file "$out_file" && return
  elif [ -s "$out_file" ]; then
    return
  fi
  rm -f "$out_file"
  curl -L --fail --retry 3 "https://huggingface.co/${repo}/resolve/main/${file}" -o "$out_file"
  if [ "$kind" = "json" ]; then valid_json_file "$out_file"; else [ -s "$out_file" ]; fi
}

T=data/downloads/models/bert-base-uncased
download_hf_file bert-base-uncased config.json "$T" json
download_hf_file bert-base-uncased tokenizer_config.json "$T" json
download_hf_file bert-base-uncased vocab.txt "$T"
download_hf_file bert-base-uncased tokenizer.json "$T" json
download_hf_file bert-base-uncased model.safetensors "$T"

S=data/downloads/models/TinyBERT_General_4L_312D
download_hf_file huawei-noah/TinyBERT_General_4L_312D config.json "$S" json
download_hf_file huawei-noah/TinyBERT_General_4L_312D vocab.txt "$S"
download_hf_file huawei-noah/TinyBERT_General_4L_312D pytorch_model.bin "$S"
