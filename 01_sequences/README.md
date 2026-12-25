# Sequence processing

The NCBI BLAST search returned 4,274 Mpro sequences. CD-HIT reduced this set to 205 representatives for [ESM-2 clustering](../02_clustering/README.md).

To process a local FASTA, install `cd-hit` and run from the repository root. The example uses the 95% identity threshold in Fig. 1A.

```bash
python 01_sequences/prepare.py --raw work/raw.fasta --identity 0.95 --output-dir work/seq --check-counts
```

If the representatives are already available, use `--representatives work/representatives.fasta` in place of `--raw work/raw.fasta --identity 0.95`. Both routes write `work/seq/representatives.csv`.
