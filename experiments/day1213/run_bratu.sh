#!/bin/bash
# Day 2026-12-13 (approved): Bratu amplitude runs on CPU, alongside the GPU queue. 5 seeds x 50 nets x 5000 its each.
cd "/c/Home Directory/Uni/research/PINN-Thesis"
L=experiments/day1213/logs
python experiments/bratu_amplitude.py --variant ansatz --stds 0.5 1 2 3 --seeds 0 1 2 3 4 --init_only > $L/bratu_init.log 2>&1
python experiments/bratu_amplitude.py --variant soft --stds 0.5 1 2 3 --seeds 0 --init_only >> $L/bratu_init.log 2>&1
for spec in "soft 1" "x4 1" "off4 1" "x4 0.5" "off4 0.5"; do
  set -- $spec
  python experiments/bratu_amplitude.py --variant $1 --stds $2 --seeds 0 1 2 3 4 > $L/bratu_$1_std$2.log 2>&1
done
echo done > $L/bratu_done.txt
