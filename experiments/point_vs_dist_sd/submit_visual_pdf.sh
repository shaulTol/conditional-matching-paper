#!/bin/bash
#SBATCH --job-name=pvd-pdf
#SBATCH --partition=glacier
#SBATCH --time=0:40:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=2
#SBATCH --output=/sci/labs/orzuk/shaulytolk/cdm-perf/logs/pvd_pdf_%j.log
#SBATCH --error=/sci/labs/orzuk/shaulytolk/cdm-perf/logs/pvd_pdf_%j.err
export HF_HOME=/sci/labs/orzuk/shaulytolk/hf_cache
export MPLCONFIGDIR=/sci/labs/orzuk/shaulytolk/cdm-perf/.mplcache
cd /sci/labs/orzuk/shaulytolk/cdm-perf/experiments/point_vs_dist_sd
/sci/labs/orzuk/shaulytolk/conditional-matching-paper/scribble_env/bin/python build_visual_pdf.py "$@"
