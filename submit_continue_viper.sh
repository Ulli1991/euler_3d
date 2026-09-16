#!/bin/bash -l
# Phase 3 continuation-in-T production run on viper.
# rocm/7.0 venv: the rocm 7.2.4 HSA runtime segfaults on >=160-step checkpointed backwards.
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
module load rocm/7.0
source /viper/u2/uli/venv_jax_rocm7.0/bin/activate
mkdir -p slurm_logs
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export JAX_PLATFORMS=rocm
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export EULER_XLA_CACHE_DIR=${SCRATCH:-$HOME}/.jax_cache_euler
export CONT_T=${CONT_T:-0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40}
export OPT_KMAX=${CONT_KMAX:-10.67}   # pin the manifold across N: same spectral support as the N=64 branch
export OPT_LEVELS=8
export OPT_TAIL=${CONT_TAIL:-2e-3}   # resolution guard: reject candidates whose trajectory exceeds this high-k enstrophy fraction
export CONT_RESUME=1

N=${CONT_N:-128}
ITERS=${CONT_ITERS:-40}
for a in $(seq 1 10); do
  echo "--- attempt $a ---"
  python -u continue_growth.py $N $ITERS 1 && break
  echo "attempt $a failed (exit $?), resuming"
done
