#!/bin/bash

root="$(cd "$(dirname "$0")" && pwd)"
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