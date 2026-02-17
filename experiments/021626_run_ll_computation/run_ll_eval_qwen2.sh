#!/bin/bash
#SBATCH --job-name=clearfacts-ll-computation-qwen2
#SBATCH --output=logs/clearfacts-ll-computation-qwen2-%A-%a.log
#SBATCH --partition=nlp_hiprio
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=36:00:00
#SBATCH --array=0-7

export PYTHONPATH="$PWD"

nvidia-smi
if [ "$SLURM_ARRAY_TASK_ID" -eq 0 ]; then
  python evaluation/compute_lls.py run clearfacts OpenFactAttributorFewShot \
    Qwen/Qwen2.5-3B-Instruct
elif [ "$SLURM_ARRAY_TASK_ID" -eq 4 ]; then
  python evaluation/compute_lls.py run clearfacts OpenFactAttributorZeroShot \
    Qwen/Qwen2.5-3B-Instruct
elif [ "$SLURM_ARRAY_TASK_ID" -eq 1 ]; then
  python evaluation/compute_lls.py run clearfacts OpenFactAttributorFewShot \
    Qwen/Qwen2.5-7B-Instruct
elif [ "$SLURM_ARRAY_TASK_ID" -eq 5 ]; then
  python evaluation/compute_lls.py run clearfacts OpenFactAttributorZeroShot \
    Qwen/Qwen2.5-7B-Instruct
elif [ "$SLURM_ARRAY_TASK_ID" -eq 2 ]; then
  python evaluation/compute_lls.py run clearfacts OpenFactAttributorFewShot \
    Qwen/Qwen2.5-14B-Instruct
elif [ "$SLURM_ARRAY_TASK_ID" -eq 6 ]; then
  python evaluation/compute_lls.py run clearfacts OpenFactAttributorZeroShot \
    Qwen/Qwen2.5-14B-Instruct
elif [ "$SLURM_ARRAY_TASK_ID" -eq 3 ]; then
  python evaluation/compute_lls.py run clearfacts OpenFactAttributorFewShot \
    Qwen/Qwen2.5-32B-Instruct
elif [ "$SLURM_ARRAY_TASK_ID" -eq 7 ]; then
  python evaluation/compute_lls.py run clearfacts OpenFactAttributorZeroShot \
    Qwen/Qwen2.5-32B-Instruct
fi