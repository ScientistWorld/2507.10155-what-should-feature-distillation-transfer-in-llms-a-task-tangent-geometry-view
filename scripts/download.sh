#!/bin/bash
# Estimated downloads: ~600 MB compressed/model files, ~1.1 GB after extraction.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

mkdir -p data/downloads/models

if [ ! -d data/downloads/aclImdb ]; then
  mkdir -p data/downloads
  curl -L https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz -o data/downloads/aclImdb_v1.tar.gz
  tar -xzf data/downloads/aclImdb_v1.tar.gz -C data/downloads
fi

download_hf_file() {
  repo="$1"
  file="$2"
  out_dir="$3"
  mkdir -p "$out_dir"
  if [ ! -e "$out_dir/$file" ]; then
    curl -L "https://huggingface.co/${repo}/resolve/main/${file}" -o "$out_dir/$file"
  fi
}

if [ ! -e data/downloads/models/bert-base-uncased/config.json ]; then
  download_hf_file bert-base-uncased config.json data/downloads/models/bert-base-uncased
  download_hf_file bert-base-uncased tokenizer_config.json data/downloads/models/bert-base-uncased
  download_hf_file bert-base-uncased special_tokens_map.json data/downloads/models/bert-base-uncased
  download_hf_file bert-base-uncased vocab.txt data/downloads/models/bert-base-uncased
  download_hf_file bert-base-uncased tokenizer.json data/downloads/models/bert-base-uncased
  download_hf_file bert-base-uncased pytorch_model.bin data/downloads/models/bert-base-uncased
fi

if [ ! -e data/downloads/models/bert_uncased_L-4_H-256_A-4/config.json ]; then
  download_hf_file google/bert_uncased_L-4_H-256_A-4 config.json data/downloads/models/bert_uncased_L-4_H-256_A-4
  download_hf_file google/bert_uncased_L-4_H-256_A-4 vocab.txt data/downloads/models/bert_uncased_L-4_H-256_A-4
  download_hf_file google/bert_uncased_L-4_H-256_A-4 pytorch_model.bin data/downloads/models/bert_uncased_L-4_H-256_A-4
fi
