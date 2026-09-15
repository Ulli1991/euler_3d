#!/bin/bash -l
# Multi-process hang diagnostic on apudev: 1 node, 2 ranks, 1 GPU each, tiny grid.
#SBATCH -o slurm_logs/diagmp.out.%j
#SBATCH -e slurm_logs/diagmp.err.%j
#SBATCH -D ./
#SBATCH -J diag_multiproc
#SBATCH -p apudev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=24
#SBATCH --mem=200000
#SBATCH --gres=gpu:2
#SBATCH --time=00:12:00

module purge
module load rocm/7.2
source /viper/u2/uli/venv_jax_rocm7.2/bin/activate
mkdir -p slurm_logs
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export JAX_PLATFORMS=rocm
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export EULER_X64=1
export EULER_XLA_CACHE_DIR=${SCRATCH:-$HOME}/.jax_cache_euler
export NCCL_DEBUG=${NCCL_DEBUG:-INFO}
export NCCL_DEBUG_SUBSYS=${NCCL_DEBUG_SUBSYS:-INIT,GRAPH,NET,P2P}

HEAD_NODE_IP=$(hostname --ip-address | awk '{print $1}')
export JAX_COORDINATOR_ADDRESS="${HEAD_NODE_IP}:12345"
echo "Coordinator: $JAX_COORDINATOR_ADDRESS   node $(hostname)"
echo "rocm-smi:"; rocm-smi --showid 2>/dev/null | grep -i "gpu\[" | head

srun --kill-on-bad-exit=1 ${SRUN_EXTRA} python -u diag_multiproc.py ${1:-${DIAG_N:-64}} 2 --timeout ${2:-${DIAG_TIMEOUT:-120}}
