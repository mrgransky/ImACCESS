#!/bin/bash

#SBATCH --account=project_2009043
#SBATCH --job-name=rank_ablation
#SBATCH --output=/scratch/project_2004072/ImACCESS/trash/logs/%x_%a.out
#SBATCH --mail-user=farid.alijani@gmail.com
#SBATCH --mail-type=END,FAIL
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=212G
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --time=0-12:00:00
#SBATCH --array=0-22

##############################################################################
# R2-1 RANK SENSITIVITY ABLATION (23 jobs total — matches main.tex Sec. 5.3)
#   0-4   : lora       r in {4, 8, 16, 32, 64}  (alpha=16.0, lr=1e-3)
#   5-9   : lora_plus  r in {4, 8, 16, 32, 64}  (alpha=16.0, lr=5e-4, lambda=4)
#   10-14 : rslora     r in {4, 8, 16, 32, 64}  (alpha=16.0, lr=1e-4)
#   15-19 : dora       r in {4, 8, 16, 32, 64}  (alpha=16.0, lr=1e-3)
#   20-22 : vera       r in {64, 256, 1024}     (alpha=16.0, lr=2e-2)
#
# Runs in isolated --output_dir directories under ${H4_DIR}/rank_ablation/
# without touching production seed_*_performance.json files.
#
# How to run:
#   H4_DIR=/scratch/project_2004072/ImACCESS/WW_DATASETs/HISTORY_X4/leak_free \
#     sbatch --array=0-22 historyCLIP/roihu_rank_ablation.sh
##############################################################################

set -euo pipefail

H4_DIR="${H4_DIR:-/scratch/project_2004072/ImACCESS/WW_DATASETs/HISTORY_X4/leak_free}"
METADATA_CSV="${H4_DIR}/metadata_multi_label_multimodal.csv"
ARCH="ViT-L/14@336px"
COLUMN="multimodal_canonical_labels"
SEED="${SEED:-42}"
LORA_ALPHA="16.0"

STRATS=(
	lora lora lora lora lora
	lora_plus lora_plus lora_plus lora_plus lora_plus
	rslora rslora rslora rslora rslora
	dora dora dora dora dora
	vera vera vera
)
RANKS=(
	4 8 16 32 64
	4 8 16 32 64
	4 8 16 32 64
	4 8 16 32 64
	64 256 1024
)
LRS=(
	1.0e-03 1.0e-03 1.0e-03 1.0e-03 1.0e-03
	5.0e-04 5.0e-04 5.0e-04 5.0e-04 5.0e-04
	1.0e-04 1.0e-04 1.0e-04 1.0e-04 1.0e-04
	1.0e-03 1.0e-03 1.0e-03 1.0e-03 1.0e-03
	2.0e-02 2.0e-02 2.0e-02
)

ID="$SLURM_ARRAY_TASK_ID"
STRATEGY="${STRATS[$ID]}"
RANK="${RANKS[$ID]}"
LR="${LRS[$ID]}"
OUT_DIR="${H4_DIR}/rank_ablation/${STRATEGY}_r${RANK}_seed${SEED}"
mkdir -p "$OUT_DIR"

echo "=== R2-1 RANK ABLATION ==="
echo "TASK_ID=$ID | STRATEGY=$STRATEGY | RANK=$RANK | ALPHA=$LORA_ALPHA | LR=$LR | SEED=$SEED"
echo "CSV=$METADATA_CSV"
echo "OUT_DIR=$OUT_DIR"

EXTRA_ARGS=""
if [ "$STRATEGY" = "lora_plus" ]; then
	EXTRA_ARGS="--lora_plus_lambda 4.0"
fi

python -u trainer.py \
	--metadata_csv "$METADATA_CSV" \
	--model_architecture "$ARCH" \
	--strategy "$STRATEGY" \
	--column "$COLUMN" \
	--epochs 100 \
	--num_workers "$SLURM_CPUS_PER_TASK" \
	--batch_size 16 \
	--learning_rate "$LR" \
	--weight_decay 1.0e-02 \
	--lora_rank "$RANK" \
	--lora_alpha "$LORA_ALPHA" \
	--lora_dropout 0.0 \
	$EXTRA_ARGS \
	--minimum_epochs 15 \
	--patience 3 \
	--minimum_delta 1e-4 \
	--cumulative_delta 5e-3 \
	--volatility_threshold 5.0 \
	--slope_threshold 1e-4 \
	--pairwise_imp_threshold 1e-4 \
	--topK_values 1 3 5 10 15 20 \
	--print_every 1000 \
	--seed "$SEED" \
	--output_dir "$OUT_DIR" \
	--verbose

echo "Finished R2-1 task $ID ($STRATEGY r=$RANK) at $(date)"
