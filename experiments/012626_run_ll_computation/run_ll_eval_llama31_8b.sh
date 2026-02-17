#!/bin/bash
#SBATCH --job-name=clearfacts-ll-computation-llama31-8b
#SBATCH --output=logs/clearfacts-ll-computation-llama31-8b-%A-%a.log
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
  python evaluation/compute_lls.py run clearfacts OpenFactAttributorZeroShot meta-llama/Llama-3.1-8B-Instruct
elif [ "$SLURM_ARRAY_TASK_ID" -eq 1 ]; then
  export PYTHONPATH="$PWD"
  python evaluation/compute_lls.py run clearfacts OpenFactAttributorFewShot meta-llama/Llama-3.1-8B-Instruct
fi