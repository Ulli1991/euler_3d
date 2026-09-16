#!/bin/bash -l
# Phase 3 continuation-in-T, SHARDED multi-GPU adjoint on rocm/7.2.
# Sharding sidesteps the 7.2 single-device HSA deep-backward segfault (verified clean to depth 320)
# AND is numerically identical to single-device (|grad| matches to all digits with a proper seed).
# Recipe: --ntasks-per-node=<GPUs/node> --gres=gpu:<GPUs/node> (NOT --gpus-per-task, which breaks the
# 7.2 topology handshake); init_distributed pins devices from SLURM_LOCALID; P = total GPUs.
#SBATCH -o slurm_logs/cont.out.%j
#SBATCH -e slurm_logs/cont.err.%j
#SBATCH -D ./
#SBATCH -J cont_growth
#SBATCH -p apu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=200000
#SBATCH --time=24:00:00

module purge
module load rocm/7.2
source /viper/u2/uli/venv_jax_rocm7.2/bin/activate
mkdir -p slurm_logs
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export JAX_PLATFORMS=rocm
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.90
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export EULER_XLA_CACHE_DIR=${SCRATCH:-$HOME}/.jax_cache_euler
export XLA_FLAGS="--xla_gpu_shard_autotuning=false"        # multi-process compile-deadlock guard
export CONT_T=${CONT_T:-0.2,0.35,0.5,0.65,0.8}
export OPT_KMAX=${CONT_KMAX:-10.67}
export OPT_LEVELS=10
export OPT_TAIL=${CONT_TAIL:-5e-3}
export CONT_RESUME=1

P=$((SLURM_NNODES * SLURM_NTASKS_PER_NODE))
NODES=($(scontrol show hostname $SLURM_JOB_NODELIST))
export JAX_COORDINATOR_ADDRESS="$(srun --nodes=1 --ntasks=1 -w ${NODES[0]} hostname --ip-address):12345"
echo "P=$P coordinator=$JAX_COORDINATOR_ADDRESS"

N=${CONT_N:-512}
ITERS=${CONT_ITERS:-25}
for a in $(seq 1 10); do
  echo "--- attempt $a ---"
  srun python -u continue_growth.py $N $ITERS $P && break
  echo "attempt $a failed (exit $?), resuming"
done
