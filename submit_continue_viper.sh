#!/bin/bash -l
# Phase 3 continuation-in-T production run on viper.
# rocm/6.3 venv (jax 0.5.0): the single clean adjoint stack -- no HSA segfault (7.2.4 bug)
# and a working sharded shard_map transpose (broken on 7.0). Full test suite passes.
# P = total APUs (SLURM_NTASKS); one process per APU, sharded adjoint. Set --ntasks-per-node.
#SBATCH -o slurm_logs/cont.out.%j
#SBATCH -e slurm_logs/cont.err.%j
#SBATCH -D ./
#SBATCH -J cont_growth
#SBATCH -p apu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=24
#SBATCH --mem=200000
#SBATCH --gres=gpu:2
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
export CONT_T=${CONT_T:-0.10,0.15,0.20,0.25,0.30}
export OPT_KMAX=${CONT_KMAX:-10.67}   # pin the manifold across N: same spectral support as the N=64 branch
export OPT_LEVELS=9                    # 256^3 deep windows need more step-count headroom than 128^3
export OPT_TAIL=${CONT_TAIL:-2e-3}    # resolution guard: reject candidates whose trajectory exceeds this high-k enstrophy fraction
export CONT_RESUME=1

P=$((SLURM_NNODES * SLURM_NTASKS_PER_NODE))
if [ "$P" -gt 1 ]; then
  NODES=($(scontrol show hostname $SLURM_JOB_NODELIST))
  HEAD_NODE_IP=$(srun --nodes=1 --ntasks=1 -w "${NODES[0]}" hostname --ip-address)
  export JAX_COORDINATOR_ADDRESS="${HEAD_NODE_IP}:12345"
  echo "Coordinator: $JAX_COORDINATOR_ADDRESS"
fi

N=${CONT_N:-256}
ITERS=${CONT_ITERS:-30}
for a in $(seq 1 10); do
  echo "--- attempt $a ---"
  srun python -u continue_growth.py $N $ITERS $P && break
  echo "attempt $a failed (exit $?), resuming"
done
