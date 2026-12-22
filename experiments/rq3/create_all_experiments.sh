#!/bin/sh

root="$(cd "$(dirname "$0")" && pwd)"

ran=0
for script in "$root"/*/create*experiments*.sh; do
  [ -f "$script" ] || continue
  dir="$(dirname "$script")"
  echo "Running $(basename "$script") in $(basename "$dir")/"
  if (cd "$dir" && sh "./$(basename "$script")"); then
    ran=$((ran + 1))
  else
    echo "$(basename "$script") FAILED" >&2
  fi
done

if [ "$ran" -eq 0 ]; then
  echo "No create_*_experiments.sh scripts found in subfolders of $root" >&2
  exit 1
fi

echo "Done: ran $ran script(s)"