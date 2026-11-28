export CUDA_VISIBLE_DEVICES=""
export TMPDIR=/data/xiuze_xia/jingwen/paper_v3_runs/_cache/e5_tmp
export MPLCONFIGDIR=/data/xiuze_xia/jingwen/paper_v3_runs/_cache/e5_tmp/mpl
export XDG_CACHE_HOME=/data/xiuze_xia/jingwen/paper_v3_runs/_cache/e5_tmp/xdg
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p $TMPDIR $MPLCONFIGDIR $XDG_CACHE_HOME
PY=/data/xiuze_xia/jingwen/anaconda3/envs/unitree_rl/bin/python
E5=/data/xiuze_xia/jingwen/unitree_rl_gym/runs/unified_retrain/_paper_v3/E5_mujoco
OUT=/data/xiuze_xia/jingwen/paper_v3_runs/E5_mujoco
