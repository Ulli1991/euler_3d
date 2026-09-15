#!/bin/bash -l
# Packet-on-parent experiment on viper (MPCDF, MI300A APU nodes, ROCm).
# 512^3, 4 nodes x 2 APUs = 8 shards (one process per GPU).
# Adapted from submit_packet.sh (CUDA template) to viper's rocm/7.2 stack.
#SBATCH -o slurm_logs/packet.out.%j
#SBATCH -e slurm_logs/packet.err.%j
#SBATCH -D ./
#SBATCH -J euler_packet512
#SBATCH -p apu
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=24
#SBATCH --mem=200000
#SBATCH --gres=gpu:2
#SBATCH --time=00:30:00

module purge
module load rocm/7.2
source /viper/u2/uli/venv_jax_rocm7.2/bin/activate   # jax 0.10.0 rocm
mkdir -p slurm_logs
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export JAX_PLATFORMS=rocm
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.90           # MI300A memory is unified; leave host headroom
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export EULER_X64=1                                   # float64 (MI300A fp64 is full rate)
export EULER_XLA_CACHE_DIR=${SCRATCH:-$HOME}/.jax_cache_euler
export XLA_FLAGS="--xla_gpu_shard_autotuning=false"   # multi-process compile deadlock otherwise (also set in init_distributed)

NODES=($(scontrol show hostname $SLURM_JOB_NODELIST))
HEAD_NODE=${NODES[0]}
HEAD_NODE_IP=$(srun --nodes=1 --ntasks=1 -w "$HEAD_NODE" hostname --ip-address)
export JAX_COORDINATOR_ADDRESS="${HEAD_NODE_IP}:12345"
echo "Coordinator: $JAX_COORDINATOR_ADDRESS"

P=$((SLURM_NNODES * SLURM_NTASKS_PER_NODE))     # shards = total GPUs. Mesh: EULER_DECOMP=auto (slab <=16, block above) or EULER_MESH=2x4
# Override physics parameters at submit time: sbatch --export=ALL,PKT_K=16 submit_packet_viper.sh
# (viper sets SBATCH_EXPORT=NONE, so plain "PKT_K=16 sbatch ..." does NOT reach the job)
# PKT_FROZEN=1 holds the parent stationary (Phase 2 frozen-parent protocol)
srun python -u packet_experiment.py ${PKT_N:-512} ${PKT_H:-4} ${PKT_K:-64} ${PKT_ELL:-0.6} ${PKT_T:-1.2} $P ${PKT_FROZEN:+frozen}

# Plain solver run (Taylor-Green) instead:
# srun python -u euler3d.py 512 4.0 $P
