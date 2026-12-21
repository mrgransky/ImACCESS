#!/bin/bash

#SBATCH --account=project_2014707
#SBATCH --job-name=history_xN
#SBATCH --output=/scratch/project_2004072/ImACCESS/trash/logs/%x.out
#SBATCH --mail-user=farid.alijani@gmail.com
#SBATCH --mail-type=END,FAIL
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=46G
#SBATCH --partition=interactive
#SBATCH --time=0-06:00:00

set -euo pipefail

user="`whoami`"
stars=$(printf '%*s' 100 '')
txt="$user began Slurm job: `date`"
ch="#"
echo -e "${txt//?/$ch}\n${txt}\n${txt//?/$ch}"
echo "${stars// /*}"
echo "$SLURM_SUBMIT_HOST conda virtual env from tykky module..."
echo "CPUS/NODE: $SLURM_JOB_CPUS_PER_NODE, MEM/NODE(--mem): $SLURM_MEM_PER_NODE"
echo "$SLURM_JOB_ACCOUNT, CLUSTER: $SLURM_CLUSTER_NAME, Partition: $SLURM_JOB_PARTITION"
echo "JOBname: $SLURM_JOB_NAME, ID: $SLURM_JOB_ID, WRK_DIR: $SLURM_SUBMIT_DIR"
echo "nNODES: $SLURM_NNODES, NODELIST: $SLURM_JOB_NODELIST, NODE_ID: $SLURM_NODEID"
echo "nTASKS: $SLURM_NTASKS, TASKS/NODE: $SLURM_TASKS_PER_NODE, nPROCS: $SLURM_NPROCS"
echo "CPUS_ON_NODE: $SLURM_CPUS_ON_NODE, CPUS/TASK: $SLURM_CPUS_PER_TASK"
echo "${stars// /*}"

echo "Current working directory: $PWD"
dataset_dir="/scratch/project_2004072/ImACCESS/WW_DATASETs"
chunk_size=35000

# # chunk size based on cluster:
# if [ "$SLURM_CLUSTER_NAME" == "puhti" ]; then
# 	chunk_size=15000
# else
# 	chunk_size=7000
# fi
# echo "Chunk size: $chunk_size"

# Ensure the dataset directory exists:
mkdir -p "$dataset_dir"
echo "Dataset directory: $dataset_dir"
echo "chunk_size: $chunk_size"

python -u merge_datasets.py \
  --dataset_dir $dataset_dir \
  --num_workers $SLURM_CPUS_PER_TASK \
  --head_threshold 5000 \
  --tail_threshold 1000 \
  --val_split_pct 0.35 \
  --bins 60 \
  --batch_size 256 \
  --img_mean_std \
  --chunk_size $chunk_size \
  --verbose \

done_txt="$user finished Slurm job: `date`"
echo -e "${done_txt//?/$ch}\n${done_txt}\n${done_txt//?/$ch}"