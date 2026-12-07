#!/bin/sh
# Download the three test sets bench/compare.py uses (about 1.2 MB) into bench/data/.
set -e
dir="$(cd "$(dirname "$0")" && pwd)/data"
mkdir -p "$dir"
base=https://huggingface.co/datasets
curl -sLf -o "$dir/wikitext2-test.parquet" "$base/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet"
curl -sLf -o "$dir/arc-easy-test.parquet" "$base/allenai/ai2_arc/resolve/main/ARC-Easy/test-00000-of-00001.parquet"
curl -sLf -o "$dir/humaneval.parquet" "$base/openai/openai_humaneval/resolve/main/openai_humaneval/test-00000-of-00001.parquet"
ls -l "$dir"
