"""Per-read species labels from Emu output (ONT zymo_16s_2025.09 analysis folder).

Emu's  *_read-assignment-distributions.tsv  is a table: one row per read id,
one column per tax id, values = probability that the read comes from that taxon.
Emu's  *_rel-abundance.tsv  maps tax_id -> species name.

A read is labelled with its most likely species if that probability is
>= MIN_PROB (default 0.9); otherwise it is skipped. Species names have spaces
replaced by underscores so they are easy to pass as --target.

Usage: python emu_labels.py <emu folder> [min_prob] > labels.tsv
       (searches the folder recursively for both file types)
"""
import csv
import glob
import os
import sys
from collections import Counter

csv.field_size_limit(10**9)


def taxid_names(folder):
    names = {}
    for path in glob.glob(os.path.join(folder, "**", "*rel-abundance.tsv"), recursive=True):
        with open(path, newline="") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                tid, sp = row.get("tax_id", ""), (row.get("species") or "").strip()
                if tid and sp:
                    names[tid] = sp.replace(" ", "_")
    return names


def main(folder, min_prob=0.9):
    names = taxid_names(folder)
    files = glob.glob(os.path.join(folder, "**", "*read-assignment-distributions.tsv"),
                      recursive=True)
    if not files:
        sys.exit(f"no *read-assignment-distributions.tsv files under {folder}")
    best = {}  # read_id -> (prob, taxid)
    for path in files:
        with open(path, newline="") as f:
            reader = csv.reader(f, delimiter="\t")
            header = next(reader)
            taxids = header[1:]
            for row in reader:
                rid, vals = row[0], row[1:]
                top_p, top_t = 0.0, None
                for t, v in zip(taxids, vals):
                    if v:
                        p = float(v)
                        if p > top_p:
                            top_p, top_t = p, t
                if top_t is not None and top_p > best.get(rid, (0.0, None))[0]:
                    best[rid] = (top_p, top_t)
    counts = Counter()
    skipped = 0
    for rid, (p, t) in best.items():
        if p < min_prob:
            skipped += 1
            continue
        sp = names.get(t, f"taxid_{t}")
        counts[sp] += 1
        print(f"{rid}\t{sp}")
    print(f"{len(files)} files, labelled {sum(counts.values())} reads, "
          f"skipped {skipped} below p={min_prob}", file=sys.stderr)
    for sp, n in counts.most_common():
        print(f"  {n:8d}  {sp}", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.9)
