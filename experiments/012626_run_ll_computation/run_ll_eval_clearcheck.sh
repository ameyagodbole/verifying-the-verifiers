#!/bin/bash
#SBATCH --job-name=clearfacts-ll-computation-clearcheck
#SBATCH --output=logs/clearfacts-ll-computation-clearcheck-%A-%a.log
#SBATCH --partition=nlp_hiprio
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=17
#SBATCH --mem=24G
#SBATCH --time=36:00:00
#SBATCH --array=0,1

export PYTHONPATH="$PWD"

nvidia-smi
if [ "$SLURM_ARRAY_TASK_ID" -eq 0 ]; then
  export PYTHONPATH="$PWD"
  python evaluation/compute_lls.py run clearfacts ClearCheckCoT just1nseo/ClearCheck-8B
elif [ "$SLURM_ARRAY_TASK_ID" -eq 1 ]; then
  export PYTHONPATH="$PWD"
  python evaluation/compute_lls.py run clearfacts ClearCheckDirect just1nseo/ClearCheck-8B
fi