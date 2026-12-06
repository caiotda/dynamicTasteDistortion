#!/bin/sh

usage() {
  echo "Usage: $0 --models MODEL [MODEL ...]" >&2
  exit 1
}

[ "${1:-}" = "--models" ] || usage
shift
[ $# -gt 0 ] || usage

for model in "$@"; do
  case "$model" in
    -*) usage ;;
  esac
done

for model in "$@"; do
  case "$model" in
    bpr)
      params='{ "factors": 64, "lr": 0.0001, "reg_lambda": 0.001, "num_negatives": 5, "n_epochs": 7 }'
      ;;
    iknn)
      params='{ "k_neighbors": 5 }'
      ;;
    *)
      params='{ "k_neighbors": 20 }'
      ;;
  esac

  for calibrate in constant linear_time ""; do
    if [ -n "$calibrate" ]; then
      calibrate_line="calibrate: ${calibrate}
"
      calibration_name="calibrated_${calibrate}"
    else
      calibrate_line=""
      calibration_name="uncalibrated"
    fi

    for i in $(seq 1 9); do
      alpha="0.$i"
      name="${model}_${calibration_name}_alpha_0_${i}"
      cat > "${name}.yaml" <<EOF
size: s
data_type: yelp

rounds: 2500
num_rounds_per_eval: 250
num_users: 1000

model: ${model}
preference_update_rate: ${alpha}

${calibrate_line}exp_name: ${name}
params: ${params}
EOF
    done
  done
done