#!/bin/bash -l
# All four test suites on one apudev node: test_euler3d on the GPU, the sharded/grad/optimize
# suites on 4 simulated CPU devices (the way they were validated on 2026-09-14).
#SBATCH -o slurm_logs/tests.out.%j
#SBATCH -e slurm_logs/tests.err.%j
#SBATCH -D ./
#SBATCH -J euler_tests
#SBATCH -p apudev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=100000
#SBATCH --gres=gpu:1
#SBATCH --time=00:15:00
module purge
module load rocm/7.2
source /viper/u2/uli/venv_jax_rocm7.2/bin/activate
mkdir -p slurm_logs
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export EULER_X64=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
echo "### test_euler3d (GPU)"; JAX_PLATFORMS=rocm python -u test_euler3d.py
for t in test_sharded test_grad test_optimize; do
  echo "### $t (cpu x4)"; JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=4 python -u $t.py
done
