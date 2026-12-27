#!/usr/bin/env bash
#SBATCH --job-name=mmubipred-hck-dev
#SBATCH --partition=cvlab-a5000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=/share-home/sgp2_kli/kaleab/new_kaleab_2/my_work/mmubipred-hcksaap-grouped-v1/logs/slurm-%j.out
#SBATCH --error=/share-home/sgp2_kli/kaleab/new_kaleab_2/my_work/mmubipred-hcksaap-grouped-v1/logs/slurm-%j.err

set -euo pipefail

work_root=/share-home/sgp2_kli/kaleab/new_kaleab_2/my_work
job_root="$work_root/mmubipred-hcksaap-grouped-v1"
audit_root="$work_root/hcksaap-split-audit"
python=/share-home/sgp2_kli/.miniconda3/envs/mjlab_a5000/bin/python

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS=1

"$python" -u "$job_root/stage/experiment/scripts/run_site_pair_hcksaap.py" \
  --config "$job_root/stage/experiment/configs/mmubipred_compatible_hcksaap_grouped_v1.json" \
  --source-dir "$audit_root/stage/replication/MMUbiPred" \
  --audit-dir "$audit_root/output" \
  --output-dir "$job_root/output"
