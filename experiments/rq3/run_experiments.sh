#!/bin/bash

root="$(cd "$(dirname "$0")" && pwd)"
exp_root="$root"
model=""
data_type=""
calibration=""
usage() { echo "Usage: $0 [model=bpr|iknn|uknn] [data_type=globo|ml|yelp] [calibration=uncalibrated|constant|linear_time]"; exit 1; }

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
  "")                   cal_part="*" ;;
  uncalibrated)         cal_part="uncalibrated" ;;
  constant|linear_time) cal_part="calibrated_${calibration}" ;;
  *) echo "calibration must be uncalibrated, constant or linear_time"; exit 1 ;;
esac

pattern="${data_type:-*}/${model:-*}_${cal_part}.yaml"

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
  start="$(date '+%Y-%m-%d %H:%M:%S')"
  if simulate-recommendation --exp_file "$file"; then
    printf 'started: %s\nfinished: %s\n' "$start" "$(date '+%Y-%m-%d %H:%M:%S')" > "${file%.yaml}.done"
  else
    echo "$name FAILED" >> "$exp_root/failed_experiments.log"
  fi
done