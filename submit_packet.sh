#!/bin/bash -l
# Packet-on-parent experiment, 512^3, 2 nodes x 4 GPUs = 8 shards (one process per GPU).
# Same launch pattern as jax-hydro/submit/examples/example_production_3d_multinode.sh.
#SBATCH -o slurm_logs/packet.out.%j
#SBATCH -e slurm_logs/packet.err.%j
#SBATCH -D ./
#SBATCH -J euler_packet512
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=18
#SBATCH --mem=500000
#SBATCH --constraint="gpu"
#SBATCH --gres=gpu:4
#SBATCH --time=04:00:00

module purge
module load gcc/13 cuda/12
source ~/jax-env/bin/activate            # needs jax[cuda12], numpy, scipy, matplotlib
mkdir -p slurm_logs
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export JAX_PLATFORM_NAME=cuda
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export EULER_X64=1                       # float64 (A100/H100/MI300 are fine; set 0 on consumer GPUs)
export EULER_XLA_CACHE_DIR=${SCRATCH:-$HOME}/.jax_cache_euler

NODES=($(scontrol show hostname $SLURM_JOB_NODELIST))
HEAD_NODE=${NODES[0]}
HEAD_NODE_IP=$(srun --nodes=1 --ntasks=1 -w "$HEAD_NODE" hostname --ip-address)
export JAX_COORDINATOR_ADDRESS="${HEAD_NODE_IP}:12345"
echo "Coordinator: $JAX_COORDINATOR_ADDRESS"

P=$((SLURM_NNODES * SLURM_NTASKS_PER_NODE))     # shards = total GPUs. Mesh: EULER_DECOMP=auto (slab <=16, block above) or EULER_MESH=4x8
#                                N    h   K   ell  T    P
srun python -u packet_experiment.py 512  4  64  0.6  1.2  $P

# Plain solver run (Taylor-Green) instead:
# srun python -u euler3d.py 512 4.0 $P
