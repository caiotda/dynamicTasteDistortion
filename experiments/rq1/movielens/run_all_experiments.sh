#!/bin/bash

exp_dir="$(cd "$(dirname "$0")" && pwd)"
dist=""
for arg in "$@"; do
  case $arg in
    dir=*) exp_dir="${arg#dir=}" ;;
    dist=*) dist="${arg#dist=}" ;;
    *) echo "Usage: $0 [dir=PATH] [dist=hellinger|kl]"; exit 1 ;;
  esac
done

case $dist in
  ""|hellinger|kl) ;;
  *) echo "dist must be hellinger or kl"; exit 1 ;;
esac

pattern="bpr_classic_calibrated_${dist:+${dist}_}*.yaml"

shopt -s nullglob
found=("$exp_dir"/$pattern)
shopt -u nullglob

if [ ${#found[@]} -eq 0 ]; then
  echo "No experiments found matching '$pattern' in $exp_dir"
  exit 1
fi

echo "Found ${#found[@]} experiments:"
for file in "${found[@]}"; do
  echo "  $(basename "$file" .yaml)"
done

echo "Running experiments"

for file in "${found[@]}"; do
  name="$(basename "$file" .yaml)"
  echo "Running experiment $name"
  simulate-recommendation --exp_file "$file" \
    || echo "$name FAILED" >> failed_experiments.log
done