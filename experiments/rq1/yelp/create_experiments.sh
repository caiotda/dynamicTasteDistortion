#!/bin/sh

for calibrate in constant linear_time; do
  for dist_function in hellinger kl; do
    for i in $(seq 1 9); do
      _lambda="0.$i"
      name="bpr_classic_calibrated_${calibrate}_${dist_function}_alpha_0_1_lambda_0_${i}"
      cat > "${name}.yaml" <<EOF
size: s
data_type: yelp

rounds: 2500
num_rounds_per_eval: 250
num_users: 1000

model: bpr
preference_update_rate: 0.1
use_oracle_matrix: y
calibrate: ${calibrate}
dist_function: ${dist_function}
_lambda: ${_lambda}
exp_name: ${name}_yelp
n_trials: 10
params:
  {
    "factors": 64,
    "lr": 0.0001,
    "reg_lambda": 0.001,
    "num_negatives": 5,
    "n_epochs": 7,
  }
EOF
    done
  done
done