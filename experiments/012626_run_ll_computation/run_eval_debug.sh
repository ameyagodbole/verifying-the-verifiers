#!/bin/bash
#SBATCH --job-name=clearfacts-debug
#SBATCH --output=logs/clearfacts-debug-%A.log
#SBATCH --partition=nlp_hiprio
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=9
#SBATCH --mem=14G
#SBATCH --time=36:00:00

export PYTHONPATH="$PWD"
nvidia-smi
# python evaluation/eval.py run clearfacts OpenFactAttributorZeroShot \
#   meta-llama/Llama-3.1-8B-Instruct --is_debug True

python evaluation/compute_lls.py run clearfacts OpenFactAttributorZeroShot \
  meta-llama/Llama-3.1-8B-Instruct --is_debug True
