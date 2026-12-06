#!/bin/bash

#SBATCH --account=project_2009043
#SBATCH --job-name=bench_eff
#SBATCH --output=/scratch/project_2004072/ImACCESS/trash/logs/%x_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --time=0-00:45:00

set -euo pipefail

H4_DIR="${H4_DIR:-/scratch/project_2004072/ImACCESS/WW_DATASETs/HISTORY_X4/leak_free}"
OUT_JSON="${H4_DIR}/outputs/efficiency_benchmark.json"

python -u benchmark_efficiency.py \
	--architecture "ViT-L/14@336px" \
	--num_classes 5710 \
	--train_bs 16 \
	--infer_bs 64 \
	--lora_rank 64 \
	--vera_rank 256 \
	--bottleneck_dim 256 \
	--support_cache_size 16384 \
	--out_json "$OUT_JSON"
