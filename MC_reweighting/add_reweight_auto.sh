#!/bin/bash

set -e  # stop on first error
# ---- configuration ----
years=( 2016preVFP 2016postVFP 2017 2018 )

#weight_names=( basic objsel )
weight_names=( basic )

# ---- loop ----
for year in "${years[@]}"; do
  for wn in "${weight_names[@]}"; do

    json="/home/users/pyli/projects/vbsvvh_utils/MC_reweighting/reweighting_weight/reweighting_weight_${year}_${wn}.json"
    root="/data/userdata/pyli/projects/VVHjj/outputs/ABCD_trained/overtrain_study/4batch_reweighted/test_sample/cut_${year}_bkg.root"
    echo "doing ${year} $wn"
    python3 /home/users/pyli/projects/vbsvvh_utils/MC_reweighting/add_reweighting.py \
      "${json}" \
      -r "${root}" \
#      --draw_weight \

  done
done