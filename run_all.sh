#!/bin/bash
set -e
cd "$(dirname "$0")/experiments"
PY=${PYTHON:-python3}

(cd motivation && $PY infra_distance.py 3000 0.12 > results/result_pout_0.12.txt && $PY infra_distance.py 3000 0.25 > results/result_pout_0.25.txt)

$PY test_mcs_fast.py
$PY e1c_scaling_paired.py > results/e1c_idle.txt 2>&1
$PY fig1_scaling_en.py
$PY gen_table.py

$PY e9_scale.py run
$PY e9_scale.py dense
$PY e9_scale.py tables

for w in 0 1 2 3 4 5; do $PY e3b_baselines.py 30 100000 $w 6 > results/e3b_w$w.txt 2>&1 & done; wait
$PY e3b_analyze.py > results/e3b_summary.txt
for w in 0 1 2 3 4 5; do $PY e3d_reeval.py $w 6 > results/e3d_w$w.txt 2>&1 & done; wait
$PY e3e_greedy_fix.py > results/e3e_greedy_fix.txt
for w in 0 1 2 3; do $PY e3h_review.py $w 4 > results/e3h_w$w.txt 2>&1 & done; wait
$PY e3h_analyze.py > results/e3h_summary.txt
for w in 0 1 2; do $PY e3i_naive_paired.py $w 3 > results/e3i_w$w.txt 2>&1 & done; wait
for w in 0 1; do $PY e3j_central_reeval.py $w 2 > results/e3j_w$w.txt 2>&1 & done; wait
$PY e3d_analyze.py > results/e3d_summary_v2.txt
for w in 0 1 2; do $PY e3k_qscale.py $w 3 > results/e3k_w$w.txt 2>&1 & done; wait
$PY e3k_analyze.py > results/e3k_summary.txt

for w in 0 1 2 3 4 5; do $PY e3c_larger.py 18 100000 $w 6 > results/e3c_w$w.txt 2>&1 & done; wait
for w in 0 1 2 3 4 5; do $PY e3f_reeval_large.py $w 6 > results/e3f_w$w.txt 2>&1 & done; wait
for w in 0 1 2 3 4 5; do $PY e3l_random_large.py $w 6 > results/e3l_w$w.txt 2>&1 & done; wait
$PY e3g_analyze.py > results/e3g_summary.txt

for fam in small alt; do
  for w in 0 1 2; do $PY e3m_full.py $fam $w 3 > results/e3m_${fam}_w$w.txt 2>&1 & done; wait
done
$PY e3m_analyze.py > results/e3m_summary.txt
$PY e3m_final.py > results/e3m_final.txt
$PY e3m_stats2.py > results/e3m_stats2.txt
$PY e3m_table.py small
$PY e3m_table.py alt

$PY e8r_scada.py
$PY e8r_fig.py
$PY e8r_b4k4.py
$PY e8r_extra.py > results/e8r_extra.txt
$PY e8r_arb4.py
$PY e8rb_uncertainty.py > results/e8rb_uncertainty.txt
$PY e8rc_unit_unc.py
$PY e8rd_beta.py > results/e8rd_beta.txt
$PY e8t_mc.py 10000000 > results/e8t_mc.txt
$PY e8s_segregated.py > results/e8s_segregated_K3.txt
$PY e8u_extra.py > results/e8u_extra.txt
