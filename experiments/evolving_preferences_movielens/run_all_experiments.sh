#!/bin/bash

model=""
calibration=""
for arg in "$@"; do
  case $arg in
    model=*) model="${arg#model=}" ;;
    calibration=*) calibration="${arg#calibration=}" ;;
  esac
done

usage() { echo "Usage: $0 model=NAME [calibration=uncalibrated|constant|linear_time]"; exit 1; }

[ -z "$model" ] && usage

case "$calibration" in
  "")           prefix="${model}_" ;;
  uncalibrated) prefix="${model}_uncalibrated_alpha_" ;;
  constant)     prefix="${model}_calibrated_constant_alpha_" ;;
  linear_time)  prefix="${model}_calibrated_linear_time_alpha_" ;;
  *)            usage ;;
esac

exp_dir="experiments/evolving_preferences_movielens"

shopt -s nullglob
found=("$exp_dir/${prefix}"*.yaml)
shopt -u nullglob

if [ ${#found[@]} -eq 0 ]; then
  echo "No experiments found for model '$model'${calibration:+ with calibration '$calibration'} in $exp_dir"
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