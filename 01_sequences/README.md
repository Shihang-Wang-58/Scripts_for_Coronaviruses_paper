# Sequence processing for Fig. 1A

The study retrieved 4,274 coronavirus Mpro protein sequences from the NCBI non-redundant protein database by BLAST in May 2022. The query was SARS-CoV-2 Mpro (YP_009742612). CD-HIT reduced the collection to 205 representatives for embedding.

Fig. 1A and the Results give 95% identity. The Methods give 99%. The original CD-HIT log, cluster membership file and input and representative FASTA files are unavailable here. The example below follows Fig. 1A. The script requires an explicit identity value for a fresh run. The record count alone cannot establish the original threshold.

## Start with the archive

The first complete output available here is the [205-row cluster table](../02_clustering/clusters.csv). Run `python review.py` from the repository root to validate it without a sequence download.

## Reprocess a local FASTA

Run these commands from the repository root. Each FASTA header must start with a unique identifier containing only letters, digits, dots, hyphens or underscores, starting with a letter or digit. Descriptions after the first space are ignored. Use a fresh output directory.

If the representative FASTA is available, convert it directly.

```bash
python 01_sequences/prepare.py --representatives work/representatives.fasta --output-dir work/seq --check-counts
```

Alternatively, with the raw FASTA and `cd-hit` on the system path, run the reduction.

```bash
python 01_sequences/prepare.py --raw work/raw.fasta --identity 0.95 --output-dir work/seq --check-counts
```

`--check-counts` requires 4,274 raw records when supplied and 205 representatives. Omit this flag for a different collection. The conversion writes `work/seq/representatives.csv` with `target_id` and `sequence`. The raw route also retains the CD-HIT FASTA and `.clstr` outputs. The [next step](../02_clustering/README.md) uses the CSV to extract features.
