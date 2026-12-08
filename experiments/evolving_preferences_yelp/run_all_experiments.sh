#!/bin/bash

model=""
calibration=""
even=""
for arg in "$@"; do
  case $arg in
    model=*) model="${arg#model=}" ;;
    calibration=*) calibration="${arg#calibration=}" ;;
    even=*) even="${arg#even=}" ;;
  esac
done

usage() { echo "Usage: $0 model=NAME [calibration=uncalibrated|constant|linear_time] [even=True|False]"; exit 1; }

[ -z "$model" ] && usage

case "$calibration" in
  "")           prefix="${model}_" ;;
  uncalibrated) prefix="${model}_uncalibrated_alpha_" ;;
  constant)     prefix="${model}_calibrated_constant_alpha_" ;;
  linear_time)  prefix="${model}_calibrated_linear_time_alpha_" ;;
  *)            usage ;;
esac

case "$even" in
  "")                 parity="" ;;
  True|true|TRUE)     parity=0 ;;
  False|false|FALSE)  parity=1 ;;
  *)                  usage ;;
esac

exp_dir="experiments/evolving_preferences_yelp"

shopt -s nullglob
candidates=("$exp_dir/${prefix}"*.yaml)
shopt -u nullglob

found=()
for file in "${candidates[@]}"; do
  name="$(basename "$file" .yaml)"
  digit="${name##*_}"   # e.g. "..._alpha_0_4" -> "4"
  if [ -n "$parity" ]; then
    [[ "$digit" =~ ^[0-9]+$ ]] || continue
    [ $((digit % 2)) -eq "$parity" ] || continue
  fi
  found+=("$file")
done

if [ ${#found[@]} -eq 0 ]; then
  echo "No experiments found for model '$model'${calibration:+ with calibration '$calibration'}${even:+ with even=$even} in $exp_dir"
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