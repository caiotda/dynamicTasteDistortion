#!/bin/sh

for calibrate in constant linear_time; do
  for dist_function in hellinger kl; do
    for i in $(seq 1 9); do
      _lambda="0.$i"
      name="bpr_classic_calibrated_${calibrate}_${dist_function}_alpha_0_1_lambda_0_${i}"
      cat > "${name}.yaml" <<EOF
size: s
data_type: ml

rounds: 2500
num_rounds_per_eval: 250
num_users: 1000

model: bpr
preference_update_rate: 0.1
use_oracle_matrix: y
calibrate: ${calibrate}
dist_function: ${dist_function}
_lambda: ${_lambda}
exp_name: ${name}
params:
  {
    "factors": 16,
    "lr": 0.001,
    "reg_lambda": 0.01,
    "num_negatives": 1,
    "n_epochs": 5,
  }
EOF
    done
  done
done