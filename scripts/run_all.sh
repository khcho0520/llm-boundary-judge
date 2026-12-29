#!/bin/bash
# Full experiment, in the order used for the paper. Finished conditions are skipped, so the script can be restarted.
# Usage: bash scripts/run_all.sh <corpus hash>     (Ollama must be running; several days on a Mac mini M4 Pro)
set -e
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}; H=${1:?corpus hash}; R=runs/llm_reassign; FM=$R/frozen_material; Q4=qwen4:35b-a3b; S=42,43,44,45,46

# main runs of the 9B judge with the rule and the uniform placebo; then fix the topic descriptions they used
$PY scripts/llm_reassign.py --corpus-hash $H --seeds $S --conditions main
[ -d $FM ] || { mkdir -p $FM; cp $R/material_s*.json $FM/; }
$PY scripts/dump_candidates.py --corpus-hash $H --seeds $S
# 15% boundary and the 27B judge (seed 42)
$PY scripts/llm_reassign.py --corpus-hash $H --seeds 42 --conditions main --quantile 0.15
$PY scripts/llm_reassign.py --corpus-hash $H --seeds 42 --conditions llm_2,llm_3 --judge-model qwen3.5:27b
# candidate order and the "none of these" option
$PY scripts/llm_reassign.py --corpus-hash $H --seeds $S --material-dir $FM --conditions llm_2,llm_3,llm_2_fixed,llm_3_fixed,llm_3_none
# 35B judge, vote over the orders, reasoning step
$PY scripts/llm_reassign.py --corpus-hash $H --seeds $S --material-dir $FM --judge-model $Q4 --conditions llm_2,llm_3,llmvote_2
$PY scripts/llm_reassign.py --corpus-hash $H --seeds 42 --material-dir $FM --judge-model $Q4 --conditions llmvote_3
$PY scripts/llm_reassign.py --corpus-hash $H --seeds 42 --material-dir $FM --judge-model $Q4 --think low --judge-max-tokens 4096 --conditions llm_2
# judge of another family
$PY scripts/llm_reassign.py --corpus-hash $H --seeds $S --material-dir $FM --judge-model gpt-oss:20b --think low --judge-max-tokens 2048 --conditions llm_2,llm_3
# classifiers
$PY scripts/classifiers.py $H lr,roberta

$PY scripts/analyze.py
$PY scripts/tables.py
