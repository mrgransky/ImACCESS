#!/bin/bash

#SBATCH --account=project_2009043
#SBATCH --job-name=infer_lf
#SBATCH --output=/scratch/project_2004072/ImACCESS/trash/logs/%x_%a.out
#SBATCH --mail-user=farid.alijani@gmail.com
#SBATCH --mail-type=END,FAIL
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --time=0-02:00:00
#SBATCH --array=0-2

# Usage examples:
#   # Default: multimodal_canonical_labels (col 2), seed 42, held-out test, fresh inference/ dir
#   sbatch roihu_multi_label_inference.sh
#
#   # All 3 label columns (0=llm, 1=vlm, 2=multimodal):
#   sbatch --array=0-2 roihu_multi_label_inference.sh
#
#   # Keep existing inference/ files instead of wiping first:
#   CLEAN_INFERENCE_DIR=0 sbatch roihu_multi_label_inference.sh

set -euo pipefail

user="$(whoami)"
stars=$(printf '%*s' 100 '')
txt="$user began Slurm job: $(date)"
ch="#"
echo -e "${txt//?/$ch}\n${txt}\n${txt//?/$ch}"
echo "${stars// /*}"
echo "HOST: $SLURM_SUBMIT_HOST @ $SLURM_JOB_ACCOUNT, CLUSTER: $SLURM_CLUSTER_NAME, Partition: $SLURM_JOB_PARTITION"
echo "JOBname: $SLURM_JOB_NAME, ID: $SLURM_JOB_ID, TASK_ID: ${SLURM_ARRAY_TASK_ID:-2}, WRK_DIR: $SLURM_SUBMIT_DIR"
echo "CPUS/TASK: $SLURM_CPUS_PER_TASK, MEM/NODE: $SLURM_MEM_PER_NODE"
echo "${stars// /*}"

H4_DIR="${H4_DIR:-/scratch/project_2004072/ImACCESS/WW_DATASETs/HISTORY_X4/leak_free}"
SEED="${SEED:-42}"
EVAL_SPLIT="${EVAL_SPLIT:-test}"
MODEL_ARCH="${MODEL_ARCH:-ViT-L/14@336px}"
CLEAN_INFERENCE_DIR="${CLEAN_INFERENCE_DIR:-1}"

COLUMNS=(
	"llm_canonical_labels"         # 0
	"vlm_canonical_labels"         # 1
	"multimodal_canonical_labels"  # 2 (default — paper main figures)
)

TASK_ID="${SLURM_ARRAY_TASK_ID:-2}"
if [ "$TASK_ID" -ge "${#COLUMNS[@]}" ]; then
	echo "Error: Array task ID $TASK_ID out of bounds for COLUMNS (0-$((${#COLUMNS[@]}-1)))" >&2
	exit 1
fi

COL="${COLUMNS[$TASK_ID]}"
PTH_DIR="${H4_DIR}/outputs/${COL}/seed_${SEED}"

if [ ! -d "$PTH_DIR" ]; then
	echo "Error: Checkpoint directory not found: $PTH_DIR" >&2
	exit 1
fi

if [ "$CLEAN_INFERENCE_DIR" = "1" ] && [ -d "${PTH_DIR}/inference" ]; then
	echo "[CLEAN] Removing previous inference directory: ${PTH_DIR}/inference"
	rm -rf "${PTH_DIR}/inference"
fi

echo "Processing : ${PTH_DIR}"
echo "Column     : ${COL}"
echo "Model Arch : ${MODEL_ARCH}"
echo "Eval Split : ${EVAL_SPLIT}"
echo "Seed       : ${SEED}"

# Runs BOTH 3-seed quantitative plots (mAP@K / Recall@K) AND GPU qualitative tail retrieval
# (qualitative_i2t_tail.png, qualitative_t2i_tail.png, KDE score plots, probe drift analysis)
python -u multi_label_inference.py \
	--pth_files_directory "${PTH_DIR}" \
	--model_architecture "${MODEL_ARCH}" \
	--batch_size 16 \
	--num_workers "$SLURM_CPUS_PER_TASK" \
	--eval_split "${EVAL_SPLIT}" \
	--seed "${SEED}" \
	--column "${COL}" \
	--verbose

done_txt="$user finished Slurm job: $(date)"
echo -e "${done_txt//?/$ch}\n${done_txt}\n${done_txt//?/$ch}"
