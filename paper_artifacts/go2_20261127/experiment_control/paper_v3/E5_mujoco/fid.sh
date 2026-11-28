source /data/xiuze_xia/jingwen/unitree_rl_gym/runs/unified_retrain/_paper_v3/E5_mujoco/envsetup.sh
cd $E5; mkdir -p $OUT/fidelity
MV2=/data/xiuze_xia/jingwen/method_v2_runs
for g in V3:V3_wide_angvel_kappa C0:C0_cooperative; do
  n=${g%%:*}; d=${g##*:}
  $PY run_mujoco.py --run-dir $MV2/$d/seed_201 --group $n --friction nominal --episodes 3 --fidelity-vx 0.5 \
    --out $OUT/fidelity/${n}_201_nominal_vx05${TAG}.csv --trace-out $OUT/fidelity/${n}_201_nominal_vx05${TAG}_trace.csv $EXTRA &
done
wait
