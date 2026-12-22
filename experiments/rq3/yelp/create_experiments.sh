#!/bin/sh

data_type="yelp"
dist_function="kl"   # fixed: set the one you want
_lambda="0.5"        # fixed: set the one you want

for model in bpr iknn uknn; do
  case "$model" in
    bpr)
      params='params:
  {
    "factors": 64,
    "lr": 0.0001,
    "reg_lambda": 0.001,
    "num_negatives": 5,
    "n_epochs": 7,
  }'
      ;;
    iknn) params='params: { "k_neighbors": 5 }' ;;
    uknn) params='params: { "k_neighbors": 20 }' ;;
  esac

  for calibrate in constant linear_time; do
    name="${model}_classic_calibrated_${calibrate}"
    cat > "${name}.yaml" <<EOF
size: s
data_type: ${data_type}

rounds: 2500
num_rounds_per_eval: 250
num_users: 1000

model: ${model}
preference_update_rate: 0.1
use_oracle_matrix: y
calibrate: ${calibrate}
dist_function: ${dist_function}
_lambda: ${_lambda}
exp_name: ${name}
${params}
EOF
  done
done