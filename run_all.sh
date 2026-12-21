#!/usr/bin/env bash
# Reproduce every table and figure. Outputs go to results/ and figures/.
# Full run: 85 minutes on a two-core Intel Xeon (2.30 GHz) VM; a from-scratch run reproduced every reference output in results/ byte for byte.
# Set LDC_QUICK=1 for a fast smoke test with 1/20 of the runs (noisy).
set -euo pipefail
cd "$(dirname "$0")"
make
mkdir -p results
run() { echo ">> $1"; python3 "experiments/$1.py" | tee "results/$1.txt"; }
for s in 01_wsls_thresholds 02_threshold_structure 03_price_war_threshold 04_asymmetric_firms \
         05_three_price_thresholds 06_lemma4_random_games 07_memory_one_single_stream 08_async_single_stream \
         09_batch_size_single_stream 10_time_at_high_price 11_memory_two 12_three_price_learning \
         13_seed_replication 14_exact_basins 15_async_control 16_memory_two_exact_basins \
         18_automaton_state_basins 19_learner_gap 20_async_mechanism 21_cost_robustness 22_automaton_state_learners \
         17_lag_tracking_learners; do
  run "$s"
done
python3 figures/make_figures.py
