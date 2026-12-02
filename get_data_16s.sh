#!/usr/bin/env bash
# Download raw signal + per-read species labels from ONT Open Data
# zymo_16s_2025.09 (ZymoBIOMICS mock communities, 16S/ITS amplicons, R10.4.1).
#
# Train and test come from two DIFFERENT flow cells of the same community:
#   MSplus : train FBB32095 (tech_rep2), test FBC68936 (tech_rep1)
#   gutMock: train FBB38036 (tech_rep1), test FBC30060 (tech_rep2)
# Labels come from ONT's own Emu analysis, so no basecalling is needed.
#
# Needs: aws CLI (pip install awscli), python3.  ~8-9 GB disk per sample.
# Usage:  bash get_data_16s.sh            (MSplus, default)
#         SAMPLE=gutMock bash get_data_16s.sh

set -euo pipefail
SAMPLE=${SAMPLE:-MSplus}
OUT=${OUT:-data}
BASE=s3://ont-open-data/zymo_16s_2025.09
AWS="aws s3 --no-sign-request"
HERE="$(cd "$(dirname "$0")" && pwd)"

case "$SAMPLE" in
  MSplus)  EMU=MSPlus;  TRAIN=FBB32095_tech_rep2/pod5/FBB32095_15aa3986_bbffde72_0.pod5
                        TEST=FBC68936_tech_rep1/pod5/FBC68936_20682a32_d5bbb6e8_0.pod5 ;;
  gutMock) EMU=GutMock; TRAIN=FBB38036_tech_rep1/pod5/FBB38036_674d971e_5417eff2_0.pod5
                        TEST=FBC30060_tech_rep2/pod5/FBC30060_ca957908_9759ccf5_0.pod5 ;;
  *) echo "SAMPLE must be MSplus or gutMock"; exit 1 ;;
esac

mkdir -p "$OUT"/pod5/train "$OUT"/pod5/test "$OUT"/emu

echo "== 1/3 raw signal (two ~4 GB files; re-running skips finished files) =="
for split in train test; do
  key=$([[ $split == train ]] && echo "$TRAIN" || echo "$TEST")
  dest="$OUT/pod5/$split/$(basename "$key")"
  if [[ -s "$dest" ]]; then echo "have $dest"; else $AWS cp "$BASE/raw/$SAMPLE/$key" "$dest.part" && mv "$dest.part" "$dest"; fi
done

echo "== 2/3 Emu per-read species assignments =="
$AWS cp --recursive "$BASE/analysis/emu/$EMU/" "$OUT/emu/$EMU/" \
  --exclude "*" --include "*read-assignment-distributions.tsv" --include "*rel-abundance.tsv"

echo "== 3/3 labels =="
python3 "$HERE/emu_labels.py" "$OUT/emu/$EMU" > "$OUT/labels.tsv"
# Same label table for both splits; each split only uses reads found in its own pod5.
cp "$OUT/labels.tsv" "$OUT/train.labels.tsv"
cp "$OUT/labels.tsv" "$OUT/test.labels.tsv"

echo
echo "done. Pick a --target from the species list above, e.g.:"
echo "  python3 run_experiment.py --data $OUT --target <species> --max-per-class 5000 --epochs 10"
