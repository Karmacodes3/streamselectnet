"""Per-read species labels from a Dorado BAM aligned to a species-prefixed reference.

Contig names must look like  <species>|<original contig name>  (get_data.sh does this).
A read gets a label only if its primary alignment is confident:
  MAPQ >= 20 and at least 50% of the read aligned.
Reads that Dorado split (they carry a 'pi' parent tag and have no raw
signal of their own in the pod5) are skipped.

Usage: python make_labels.py calls.bam > labels.tsv   (read_id <TAB> species)
"""
import sys

import pysam

MIN_MAPQ = 20
MIN_ALIGNED_FRAC = 0.5


def main(bam_path: str):
    kept = skipped = 0
    with pysam.AlignmentFile(bam_path, "rb", check_sq=False) as bam:
        for r in bam.fetch(until_eof=True):
            if r.is_secondary or r.is_supplementary:
                continue
            if r.has_tag("pi") or r.is_unmapped or r.mapping_quality < MIN_MAPQ:
                skipped += 1
                continue
            qlen = r.infer_read_length() or r.query_length
            if not qlen or r.query_alignment_length / qlen < MIN_ALIGNED_FRAC:
                skipped += 1
                continue
            species = r.reference_name.split("|", 1)[0]
            print(f"{r.query_name}\t{species}")
            kept += 1
    print(f"labelled {kept} reads, skipped {skipped}", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1])
