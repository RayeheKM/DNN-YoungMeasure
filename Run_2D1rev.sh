#!/bin/bash
#SBATCH --job-name=2D1rev
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=100G
#SBATCH --gres=gpu:6000_ada:1
#SBATCH --partition=scavenger-gpu
#SBATCH --time=1-00:00:00
#SBATCH --output=2D1rev.out
#SBATCH --error=2D1rev.err

# Activate your conda environment
source /hpc/home/rkm41/miniconda3/bin/activate myPINN

# Training stops after MAX_HOURS and the script still saves all .mat/.png results.
# If the job is killed (time limit or preemption), submit the same script again
# from the same folder: it resumes from checkpoint.pth.
export MAX_HOURS=22

# Run your Python script
python 2D1Final_rev.py
