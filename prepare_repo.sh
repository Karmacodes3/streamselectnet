#!/usr/bin/env bash
# Copy the result files (results.json only, no model weights or data) from your
# working folder into this repository's results/ folder, under clear names.
# Usage (from inside the repository folder):
#   bash prepare_repo.sh            # reads from ~/squiggle
#   bash prepare_repo.sh /other/working/folder
set -euo pipefail
WORK=${1:-$HOME/squiggle}
mkdir -p results

copy() {  # copy <working-folder name> <name in repo>
  if [[ -f "$WORK/$1/results.json" ]]; then
    mkdir -p "results/$2"
    cp "$WORK/$1/results.json" "results/$2/results.json"
    echo "copied  $1  ->  results/$2/"
  else
    echo "missing $1 (skipped)"
  fi
}

copy results_compare_v2  compare_rnn_h128
copy results_gru_h64     gru_h64
copy results_cnn_100ep   cnn_100ep
copy results_cnn         cnn_20ep
copy results_compare_v1  compare_rnn_default_init_10ep
copy results_gru_5ep     gru_first_run_5ep
# later runs, if present
copy results_seeds_rnn   seeds_rnn
copy results_seeds_cnn   seeds_cnn

echo
echo "Largest files in the repository (GitHub's limit is 100 MB per file):"
find . -path ./.git -prune -o -type f -printf "%s\t%p\n" | sort -rn | head -5 | awk '{printf "  %.1f MB  %s\n", $1/1048576, $2}'
