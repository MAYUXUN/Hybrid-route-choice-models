# Paper tables / figures with the alpha + beta + gamma = 3 ResDGCN-RL runs (s3_*), user 12-15 -> results/paper_s3/,
# Every step writes to new file names (_s3 / paper_s3); the earlier outputs are not overwritten.
# Run from attrl/:  bash build_paper_s3.sh  (log: results/paper_s3/build.log)
set -u
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
PY=${PY:-python}
O=results/paper_s3; mkdir -p $O results/fix5b_all results/maps results/s3_compare
LOG=$O/build.log; : > $LOG
step() { echo "== $(date +%H:%M:%S) $*" | tee -a $LOG; "$@" >> $LOG 2>&1 || echo "   FAILED: $*" | tee -a $LOG; }
P=city_neatfix5b; R=s3_resdgcn_lam0.01

# compare_s3.py needs the unconstrained runs, which are not in this repository; its output is results/s3_compare/
step $PY -W ignore make_table53_fix5b.py --resdgcn-run $R --out $O/table_5_3.tex
step $PY -W ignore holdout_summary.py --net neatfix5b --resdgcn-run $R
step $PY -W ignore make_table_holdout_perf.py --summary results/holdout_fix5b_$R/summary.csv --out $O/table_holdout.tex
step $PY -W ignore make_table_holdout_fix5b.py --resdgcn-run $R --outdir $O
step $PY -W ignore make_table_lambda_resrl_fix5b.py --model resdgcn --stem s3_resdgcn
step cp results/fix5b_all/table_lambda_s3_resdgcn_fix5b.tex $O/table_lambda_resdgcn.tex
step $PY -W ignore make_table_lambda_resrl_fix5b.py
step cp results/fix5b_all/table_lambda_resrl_fix5b.tex $O/table_lambda_resrl.tex
step $PY -W ignore length_quartile_table.py --resdgcn-run $R --out $O/table_length_quartiles.tex
step $PY -W ignore route_utility_table.py --s 12161 --d 8817 --resdgcn $P/$R --suffix _s3
step cp results/fix5b_all/table_route_utility_s12161_d8817_s3.tex $O/table_route_utility.tex
step $PY -W ignore plot_od_flow.py --data data_city_neatfix5b --rl $P/rl --res $P/resrl_lam0.01 --resdgcn $P/$R --s 12161 --d 8817 --suffix _s3
for f in flow_obs flow_rl flow_resrl flow_resdgcn flow_panels path; do step cp results/maps/${f}_s12161_d8817_s3.jpg $O/; done
step $PY -W ignore plot_theta_junction.py --data data_city_neatfix5b --node 8806 --res runs/$P/resrl_lam0.01/best.pt --resdgcn runs/$P/$R/best.pt --tag fix5b_main_s3 --map-out results/maps/theta_junction_map_fix5b_s3.jpg
step cp results/maps/theta_submatrix_fix5b_main_s3.jpg results/maps/theta_junction_map_fix5b_s3.jpg $O/
step $PY -W ignore lambda_analysis.py --prefix $P --lams 0.01,0.4,0.8,1.2,1.6,2 --run-base s3_resdgcn --threads 3
step cp results/lambda_${P}_s3_resdgcn/lambda_vs.jpg $O/lambda_vs.jpg
step $PY -W ignore plot_layers_city.py --prefix $P --variant "" --per-trip --dgcn-base s3_resdgcn --out results/layers_fix5b_lam0_avg.jpg
step cp results/layers_fix5b_lam0_avg.jpg $O/layers_lam0_avg.jpg
step cp results/toy_example/table_toy_estimates.tex results/toy_example/table_toy_probabilities.tex $O/
cp results/s3_compare/compare.md results/s3_compare/compare.csv $O/
echo "== done $(date +%H:%M:%S); failed steps: $(grep -c FAILED $LOG)" | tee -a $LOG
