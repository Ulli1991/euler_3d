#!/bin/bash -l
# Real packet_experiment.py, 2 ranks on one apudev node, under a traceback watchdog.
# Usage: sbatch submit_diag_packet.sh N K TIMEOUT "XLA_FLAGS"
#SBATCH -o slurm_logs/diagpkt.out.%j
#SBATCH -e slurm_logs/diagpkt.err.%j
#SBATCH -D ./
#SBATCH -J diag_packet
#SBATCH -p apudev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=24
#SBATCH --mem=200000
#SBATCH --gres=gpu:2
#SBATCH --time=00:14:00

module purge
module load rocm/7.2
source /viper/u2/uli/venv_jax_rocm7.2/bin/activate
mkdir -p slurm_logs
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export JAX_PLATFORMS=rocm
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export EULER_X64=1
export EULER_XLA_CACHE_DIR=${SCRATCH:-$HOME}/.jax_cache_euler
export JAX_COORDINATOR_ADDRESS="$(hostname --ip-address | awk '{print $1}'):12345"
export XLA_FLAGS="${4:-}"
echo "Coordinator: $JAX_COORDINATOR_ADDRESS   node $(hostname)   XLA_FLAGS=$XLA_FLAGS"
srun --kill-on-bad-exit=1 python -u diag_packet_watchdog.py ${3:-150} ${1:-256} 4 ${2:-16} 0.6 1.2 2
