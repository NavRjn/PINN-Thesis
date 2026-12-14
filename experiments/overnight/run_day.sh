#!/bin/bash
# daytime follow-up queue 2026-12-12, one job at a time
cd "/c/Home Directory/Uni/research/PINN-Thesis"
export KMP_DUPLICATE_LIB_OK=TRUE PYTHONIOENCODING=utf-8 MPLBACKEND=Agg
PY=/c/Users/navra/anaconda3/envs/ginn_o_311_gpu/python.exe; RN=experiments/ginn_exact/run_night.py; L=experiments/overnight/logs
$PY $RN --tag F1_E1_seed1 --zsample uniform:-2:2:1 --seed 1 > $L/F1_E1_seed1.log 2>&1
$PY $RN --tag F1_E1_seed2 --zsample uniform:-2:2:1 --seed 2 > $L/F1_E1_seed2.log 2>&1
$PY $RN --tag F2_gap025 --zsample uniform:-2:2:0.25 > $L/F2_gap025.log 2>&1
$PY $RN --tag F3_nz3_seed1 --nz 3 --seed 1 > $L/F3_nz3_seed1.log 2>&1
echo done > $L/day_done.txt
