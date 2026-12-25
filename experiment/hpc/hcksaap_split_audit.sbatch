#!/usr/bin/env bash
#SBATCH --job-name=hcksaap-split-audit
#SBATCH --partition=cvlab-a5000
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/share-home/sgp2_kli/kaleab/new_kaleab_2/my_work/hcksaap-split-audit/logs/slurm-%j.out
#SBATCH --error=/share-home/sgp2_kli/kaleab/new_kaleab_2/my_work/hcksaap-split-audit/logs/slurm-%j.err

set -euo pipefail

job_root=/share-home/sgp2_kli/kaleab/new_kaleab_2/my_work/hcksaap-split-audit
tool_root="$job_root/tools"
mkdir -p "$tool_root" "$job_root/output"

if [[ ! -x "$tool_root/mmseqs/bin/mmseqs" ]]; then
    curl --fail --location --retry 5 --retry-delay 5 \
        https://mmseqs.com/latest/mmseqs-linux-avx2.tar.gz \
        --output "$tool_root/mmseqs-linux-avx2.tar.gz"
    sha256sum "$tool_root/mmseqs-linux-avx2.tar.gz" > "$tool_root/mmseqs-linux-avx2.tar.gz.sha256"
    tar -xzf "$tool_root/mmseqs-linux-avx2.tar.gz" -C "$tool_root"
fi

python3 -u "$job_root/stage/experiment/scripts/audit_hcksaap_split.py" \
    --config "$job_root/stage/experiment/configs/benchmarks/hcksaap_residual_verified_v2.json" \
    --source-dir "$job_root/stage/replication/MMUbiPred" \
    --output-dir "$job_root/output" \
    --mmseqs "$tool_root/mmseqs/bin/mmseqs" \
    --threads "${SLURM_CPUS_PER_TASK}" \
    --folds 5 \
    --seed 42
