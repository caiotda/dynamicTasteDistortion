#!/bin/bash

root="$(cd "$(dirname "$0")" && pwd)"
exp_root="$root"
model=""
data_type=""
calibration=""
usage() { echo "Usage: $0 [model=bpr|iknn|uknn] [data_type=globo|ml|yelp] [calibration=constant|linear_time]"; exit 1; }

for arg in "$@"; do
  case $arg in
    model=*) model="${arg#model=}" ;;
    data_type=*) data_type="${arg#data_type=}" ;;
    calibration=*) calibration="${arg#calibration=}" ;;
    *) usage ;;
  esac
done

case $model in
  ""|bpr|iknn|uknn) ;;
  *) echo "model must be bpr, iknn or uknn"; exit 1 ;;
esac

case $data_type in
  ""|globo|ml|yelp) ;;
  *) echo "data_type must be globo, ml or yelp"; exit 1 ;;
esac

case $calibration in
  ""|constant|linear_time) ;;
  *) echo "calibration must be constant or linear_time"; exit 1 ;;
esac

pattern="${data_type:-*}/${model:-*}_classic_calibrated_${calibration:-*}.yaml"

shopt -s nullglob
candidates=("$exp_root"/$pattern)
shopt -u nullglob

found=()
for file in "${candidates[@]}"; do
  [ -f "$file" ] && found+=("$file")
done

if [ ${#found[@]} -eq 0 ]; then
  echo "No experiments found matching '$pattern' in $exp_root"
  exit 1
fi

echo "Found ${#found[@]} experiments:"
for file in "${found[@]}"; do
  echo "  $(basename "$(dirname "$file")")/$(basename "$file" .yaml)"
done

echo "Running experiments"

for file in "${found[@]}"; do
  name="$(basename "$(dirname "$file")")/$(basename "$file" .yaml)"
  echo "Running experiment $name"
  if simulate-recommendation --exp_file "$file"; then
    touch "${file%.yaml}.done"
  else
    echo "$name FAILED" >> "$exp_root/failed_experiments.log"
  fi
done