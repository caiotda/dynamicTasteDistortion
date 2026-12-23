#!/bin/bash

exp_dir="$(cd "$(dirname "$0")" && pwd)"
dist=""
calibration=""
even=""
usage() { echo "Usage: $0 [dir=PATH] [calibration=constant|linear_time] [dist=hellinger|kl] [even=True|False]"; exit 1; }

for arg in "$@"; do
  case $arg in
    dir=*) exp_dir="${arg#dir=}" ;;
    calibration=*) calibration="${arg#calibration=}" ;;
    dist=*) dist="${arg#dist=}" ;;
    even=*) even="${arg#even=}" ;;
    *) usage ;;
  esac
done

case $calibration in
  ""|constant|linear_time) ;;
  *) echo "calibration must be constant or linear_time"; exit 1 ;;
esac

case $dist in
  ""|hellinger|kl) ;;
  *) echo "dist must be hellinger or kl"; exit 1 ;;
esac

case "$even" in
  "")                 parity="" ;;
  True|true|TRUE)     parity=0 ;;
  False|false|FALSE)  parity=1 ;;
  *)                  echo "even must be True or False"; exit 1 ;;
esac

pattern="bpr_classic_calibrated_${calibration:-*}_${dist:-*}_alpha_*.yaml"

shopt -s nullglob
candidates=("$exp_dir"/$pattern)
shopt -u nullglob

found=()
for file in "${candidates[@]}"; do
  name="$(basename "$file" .yaml)"
  if [ -n "$parity" ]; then
    lambda_part="${name##*_lambda_}"   # "..._lambda_0_9" -> "0_9"
    [ "$lambda_part" != "$name" ] || continue
    digit="${lambda_part##*_}"         # "0_9" -> "9"
    [[ "$digit" =~ ^[0-9]+$ ]] || continue
    [ $((digit % 2)) -eq "$parity" ] || continue
  fi
  found+=("$file")
done

if [ ${#found[@]} -eq 0 ]; then
  echo "No experiments found matching '$pattern'${even:+ with even=$even} in $exp_dir"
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