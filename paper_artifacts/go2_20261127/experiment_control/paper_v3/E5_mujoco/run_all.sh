source /data/xiuze_xia/jingwen/unitree_rl_gym/runs/unified_retrain/_paper_v3/E5_mujoco/envsetup.sh
cd $E5; export PY OUT E5
MV2=/data/xiuze_xia/jingwen/method_v2_runs
PPOD=/data/xiuze_xia/jingwen/unitree_rl_gym/runs/unified_retrain/single_agent_ppo
mkdir -p $OUT/nominal $OUT/low $OUT/logs; rm -f $OUT/logs/*_nominal.log $OUT/logs/*_low.log
jobs_file=$OUT/logs/jobs.txt; : > $jobs_file
for fr in nominal low; do
  for s in $(seq 201 210); do
    echo "$MV2/V3_wide_angvel_kappa/seed_$s V3 $s $fr" >> $jobs_file
    echo "$MV2/C0_cooperative/seed_$s C0 $s $fr" >> $jobs_file
    echo "$MV2/P0_default/seed_$s P0 $s $fr" >> $jobs_file
  done
  for s in 1 2 3 4 5 6 7 8; do echo "$PPOD/seed_$s PPO $s $fr" >> $jobs_file; done
done
cat $jobs_file | xargs -P 4 -L 1 bash -c 'o=$OUT/$3/$1_seed$2.csv; [ -f $o ] || $PY run_mujoco.py --run-dir $0 --group $1 --friction $3 --episodes 10 --out $o > $OUT/logs/$1_$2_$3.log 2>&1'
echo ALLDONE $(ls $OUT/nominal $OUT/low | grep -c csv)
