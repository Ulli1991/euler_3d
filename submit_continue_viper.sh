#!/bin/bash -l
# Phase 3 continuation-in-T production run on viper.
# rocm/6.3 venv (jax 0.5.0): the single clean adjoint stack -- no HSA segfault (7.2.4 bug)
# and a working sharded shard_map transpose. Full test suite passes.
# Single-device: a 256^3 warm-started window fits one APU (~56 GB) and finishes in ~1 h,
# so 5 windows sit inside the wall without the multi-process coordinator machinery.
#SBATCH -o slurm_logs/cont.out.%j
#SBATCH -e slurm_logs/cont.err.%j
#SBATCH -D ./
#SBATCH -J cont_growth
#SBATCH -p apu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=100000
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00

module purge
module load rocm/6.3
source /viper/u2/uli/venv_jax_rocm6.3/bin/activate
mkdir -p slurm_logs
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export JAX_PLATFORMS=rocm
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.90
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export EULER_XLA_CACHE_DIR=${SCRATCH:-$HOME}/.jax_cache_euler
export CONT_T=${CONT_T:-0.2,0.35,0.5,0.65,0.8}   # long windows: test if Z(T) climbs past the ~2.8x short-window saturation or plateaus
export OPT_KMAX=${CONT_KMAX:-10.67}   # pin the manifold across N: same spectral support as the N=64 branch
export OPT_LEVELS=10                   # long 256^3 windows need up to ~2^10 * n_inner steps
export OPT_TAIL=${CONT_TAIL:-5e-3}    # resolution guard at the true limit: calibration gives delta=2dx <-> tail~1e-2, so 5e-3 is delta/2dx~1.1 (resolved, with margin); 2e-3 was needlessly strict
export CONT_RESUME=1

N=${CONT_N:-256}
ITERS=${CONT_ITERS:-25}
for a in $(seq 1 10); do
  echo "--- attempt $a ---"
  python -u continue_growth.py $N $ITERS 1 && break
  echo "attempt $a failed (exit $?), resuming"
done
