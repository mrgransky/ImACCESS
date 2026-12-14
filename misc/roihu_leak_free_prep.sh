#!/bin/bash
#SBATCH --account=project_2009043
#SBATCH --job-name=leak_free_prep
#SBATCH --output=/scratch/project_2004072/ImACCESS/trash/logs/%x.out
#SBATCH --mail-user=farid.alijani@gmail.com
#SBATCH --mail-type=END,FAIL
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=204G
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --time=1-12:00:00

set -euo pipefail

# How to run:
# $ sbatch leak_free_prep.sbatch /scratch/project_2004072/ImACCESS/WW_DATASETs/HISTORY_X4

if [[ $# -ne 1 ]]; then
		echo "Usage: sbatch $0 <H4_DIR>" >&2
		echo "Example:" >&2
		echo "  sbatch $0 /scratch/project_2004072/ImACCESS/WW_DATASETs/HISTORY_X4" >&2
		exit 1
fi

H4_DIR="$1"

if [[ ! -d "$H4_DIR" ]]; then
		echo "ERROR: H4_DIR does not exist: $H4_DIR" >&2
		exit 1
fi

CSV_FILE="${H4_DIR}/metadata_multi_label.csv"
OUT_DIR="${H4_DIR}/leak_free"

if [[ ! -f "$CSV_FILE" ]]; then
		echo "ERROR: CSV file not found: $CSV_FILE" >&2
		exit 1
fi

JOB_ID="${SLURM_JOB_ID:-N/A}"
CPUS="${SLURM_CPUS_PER_TASK:-20}"
GPUS="${SLURM_GPUS_ON_NODE:-1}"

echo "Started leak-free E3+E2 prep at $(date) on $(hostname)"
echo "SLURM_JOB_ID=$JOB_ID | CPUS=$CPUS | GPUS=$GPUS"
echo "H4_DIR=$H4_DIR"
echo "CSV_FILE=$CSV_FILE"
echo "OUT_DIR=$OUT_DIR"

python -u leak_free_split_and_canonicalize.py \
		--csv_file "$CSV_FILE" \
		--out_dir "$OUT_DIR" \
		--embedding_model_id "Qwen/Qwen3-VL-Embedding-8B" \
		--clip_architecture "ViT-L/14@336px" \
		--digit_filtering "aggressive" \
		--intra_similarity 0.79 \
		--min_consolidation 6.0 \
		--max_consolidation 10.0 \
		--min_train_freq 4 \
		--oov_proj_threshold 0.75 \
		--train_ratio 0.65 \
		--val_ratio 0.15 \
		--test_ratio 0.20 \
		--clip_dup_threshold 0.96 \
		--dhash_max_hamming 4 \
		--dhash_clip_verify_cos 0.85 \
		--max_container_group_size 250 \
		--max_atomic_group_size 500 \
		--batch_size 2048 \
		--num_workers "$CPUS" \
		--seed 42 \
		--verbose

echo "Finished leak-free E3+E2 prep at $(date)"